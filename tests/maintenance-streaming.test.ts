import { describe, it, expect } from 'vitest';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { SQLiteStore } from '../src/core/store.js';
import { pruneDeprecated, agingPreviewOf, recomputeImportanceOf } from '../src/core/maintenance.js';
import type { ConsolidateProgress } from '../src/index.js';
import { fixedQueryProvider, hashEmbed, makeEngine, unitVector } from './helpers.js';

/**
 * WS5: maintenance jobs stream in bounded batches instead of loading the
 * corpus; consolidate additionally supports progress, cooperative abort,
 * and checkpoint/resume without duplicating merges.
 */

function cleanupDir(dir: string) {
  for (let attempt = 0; attempt < 40; attempt++) {
    try {
      rmSync(dir, { recursive: true, force: true });
      return;
    } catch {
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50);
    }
  }
}

/** 8 clusters x 3 near-identical members + 16 singletons (40 items). */
function clusterCorpus() {
  const dims = 16;
  const items: Array<{ id: string; content: string; embedding: number[] }> = [];
  const normalize = (v: number[]) => {
    const m = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
    return v.map((x) => x / m);
  };
  for (let c = 0; c < 8; c++) {
    const base = unitVector(c, dims);
    for (let m = 0; m < 3; m++) {
      const noisy = [...base];
      noisy[(c + m) % dims] += 0.03;
      items.push({ id: `c${c}-m${m}`, content: `cluster ${c} member ${m}`, embedding: normalize(noisy) });
    }
  }
  for (let s = 0; s < 16; s++) {
    items.push({ id: `single-${s}`, content: `singleton ${s}`, embedding: unitVector(9 + (s % 7), dims) });
  }
  return { dims, items };
}

async function seedClusterEngine() {
  const { dims, items } = clusterCorpus();
  const engine = makeEngine({ provider: fixedQueryProvider(unitVector(0, dims)) });
  for (const item of items) {
    await engine.mem.remember({ id: item.id, content: item.content, embedding: item.embedding });
  }
  return { engine, items };
}

describe('consolidate streaming + checkpoint/resume', () => {
  it('abort persists a checkpoint and resume finishes with the same totals as an uninterrupted run', async () => {
    const summarizer = async (texts: string[]) => texts.join(' | ');

    // Reference: uninterrupted run.
    const ref = await seedClusterEngine();
    let refResult;
    try {
      refResult = await ref.engine.mem.consolidate(summarizer, { batchSize: 5 });
      expect(refResult.clustersMerged).toBeGreaterThanOrEqual(8);
    } finally {
      ref.engine.cleanup();
    }

    // Interrupted run: abort after the first progress batch.
    const { engine } = await seedClusterEngine();
    const controller = new AbortController();
    const progressEvents: ConsolidateProgress[] = [];
    let firstRemoved = 0;
    try {
      await expect(engine.mem.consolidate(summarizer, {
        batchSize: 5,
        checkpointJob: 'test-consolidate',
        signal: controller.signal,
        onProgress: (p) => {
          progressEvents.push({ ...p });
          firstRemoved = p.memoriesRemoved;
          controller.abort();
        },
      })).rejects.toMatchObject({ name: 'AbortError' });

      expect(progressEvents.length).toBeGreaterThanOrEqual(1);
      expect(progressEvents[0].processed).toBeGreaterThan(0);

      const resumed = await engine.mem.consolidate(summarizer, {
        batchSize: 5,
        checkpointJob: 'test-consolidate',
        resume: true,
      });
      expect(firstRemoved + resumed.memoriesRemoved).toBe(refResult!.memoriesRemoved);
      expect(engine.mem.count()).toBe(40 - refResult!.memoriesRemoved + refResult!.memoriesAdded);
      // Checkpoint cleared after successful completion: a further resume
      // starts from scratch but finds nothing left to merge.
      const again = await engine.mem.consolidate(summarizer, {
        batchSize: 5,
        checkpointJob: 'test-consolidate',
        resume: true,
      });
      expect(again.memoriesRemoved).toBe(0);
    } finally {
      engine.cleanup();
    }
  });

  it('reports monotonic progress and validates batchSize', async () => {
    const { engine } = await seedClusterEngine();
    try {
      const seen: number[] = [];
      await engine.mem.consolidate(async (t) => t.join(' '), {
        batchSize: 7,
        onProgress: (p) => seen.push(p.processed),
      });
      expect(seen.length).toBeGreaterThan(1);
      for (let i = 1; i < seen.length; i++) expect(seen[i]).toBeGreaterThan(seen[i - 1]);
      await expect(engine.mem.consolidate(async (t) => t.join(' '), { batchSize: 0 })).rejects.toThrow(RangeError);
    } finally {
      engine.cleanup();
    }
  });
});

describe('streaming maintenance jobs (store level)', () => {
  const DIMS = 32;

  function seedStore(count: number) {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-ws5-'));
    const dbPath = join(dir, 'test.db');
    const store = new SQLiteStore(dbPath, 'memories', DIMS);
    const rows = [];
    for (let i = 0; i < count; i++) {
      const content = `ws5 memory ${i}`;
      rows.push({
        id: `m-${i}`,
        content,
        embedding: hashEmbed(content, DIMS),
        metadata: {},
        importance: 0.5,
        createdAt: 1_600_000_000_000 + i * 1000,
        updatedAt: 1_600_000_000_000 + i * 1000,
      });
    }
    store.insertMemories(rows);
    return { store, dir };
  }

  it('pruneDeprecated streams past one batch and deletes exactly the expired victims', () => {
    const { store, dir } = seedStore(650);
    try {
      const monthAgo = Date.now() - 40 * 86_400_000;
      // Deprecate every 3rd row long ago; every 5th recently (kept).
      for (let i = 0; i < 650; i += 3) store.setDeprecated(`m-${i}`, monthAgo);
      for (let i = 0; i < 650; i += 5) store.setDeprecated(`m-${i}`, Date.now());
      const expected = new Set<string>();
      for (let i = 0; i < 650; i += 3) if (i % 5 !== 0) expected.add(`m-${i}`);

      const dry = pruneDeprecated(store, { deprecatedTtlDays: 30, dryRun: true });
      expect(new Set(dry.ids)).toEqual(expected);
      expect(dry.deleted).toBe(0);

      const real = pruneDeprecated(store, { deprecatedTtlDays: 30 });
      expect(real.deleted).toBe(expected.size);
      expect(store.countMemories({ includeDeprecated: true })).toBe(650 - expected.size);
    } finally {
      store.close();
      cleanupDir(dir);
    }
  });

  it('agingPreviewOf streams with correct totals, cap, and oldest-first order', () => {
    const { store, dir } = seedStore(200);
    try {
      const now = 1_600_000_000_000 + 200 * 1000 + 100 * 86_400_000;
      // All 200 are >90 days old with accessSignal 0; %1 cap of 200 = 2, min 1, maxPerCycle default 50.
      const preview = agingPreviewOf(store, {}, now);
      expect(preview.totalCandidates).toBe(200);
      expect(preview.cap).toBe(2);
      expect(preview.candidates.map((m) => m.id)).toEqual(['m-0', 'm-1']);

      const wide = agingPreviewOf(store, { maxDeprecatePercent: 50, maxDeprecatePerCycle: 500 }, now);
      expect(wide.cap).toBe(100);
      expect(wide.candidates).toHaveLength(100);
      expect(wide.candidates[0].id).toBe('m-0');
      expect(wide.candidates[99].id).toBe('m-99');
    } finally {
      store.close();
      cleanupDir(dir);
    }
  });

  it('recomputeImportanceOf considers every row beyond one batch', () => {
    const { store, dir } = seedStore(620);
    try {
      const { considered } = recomputeImportanceOf(store, Date.now());
      expect(considered).toBe(620);
    } finally {
      store.close();
      cleanupDir(dir);
    }
  });
});
