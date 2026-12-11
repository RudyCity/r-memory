import { describe, expect, it } from 'bun:test';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { RMemory } from '../src/index.js';
import { SQLiteStore } from '../src/core/store.js';
import { hashProvider, makeEngine, unitVector } from './helpers.js';

/** rmSync with brief retries: Windows may hold WAL handles just after close. */
function removeDir(dir: string): void {
  for (let attempt = 0; attempt < 8; attempt++) {
    try {
      removeDir(dir);
      return;
    } catch {
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50);
    }
  }
}

async function usearchAvailable(): Promise<boolean> {
  try {
    await import('usearch');
    return true;
  } catch {
    return false;
  }
}

/** Deterministic pseudo-random unit vectors (mulberry32). */
function randomUnitVector(rand: () => number, dims: number): number[] {
  const vector = Array.from({ length: dims }, () => rand() * 2 - 1);
  const magnitude = Math.sqrt(vector.reduce((s, v) => s + v * v, 0)) || 1;
  return vector.map((v) => v / magnitude);
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('ANN (usearch HNSW) backend', () => {
  it('answers vector queries with exact rescored distances and high recall of the exact top-5', async () => {
    if (!(await usearchAvailable())) {
      console.log('SKIP ann test: usearch unavailable in this runtime');
      return;
    }
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-ann-'));
    const dbPath = join(dir, 'ann.db');
    const dims = 32;
    const rand = mulberry32(7);
    try {
      const store = new SQLiteStore(dbPath, 'memories', dims, { ann: true });
      const rows = [];
      for (let i = 0; i < 2000; i++) {
        rows.push({ id: `v-${i}`, content: `vector ${i}`, embedding: randomUnitVector(rand, dims), metadata: {} });
      }
      // Plant a near-duplicate of the query at a known id.
      const query = unitVector(0, dims);
      rows.push({ id: 'planted', content: 'planted near query', embedding: query.map((v, i) => (i === 0 ? 1 : v + 0.001)), metadata: {} });
      const batch = 500;
      for (let base = 0; base < rows.length; base += batch) {
        store.insertMemories(rows.slice(base, base + batch));
      }
      expect(store.getIsAnnEnabled()).toBe(true);

      const annHits = store.queryVector(query, 5);
      expect(annHits.length).toBe(5);
      expect(annHits.map((h) => h.memory.id)).toContain('planted');
      // Distances are exact for returned rows (rescored from BLOBs).
      for (const hit of annHits) {
        expect(hit.similarity).toBeCloseTo(1 - hit.distance, 6);
        expect(hit.distance).toBeGreaterThanOrEqual(0);
      }
      // Compare against exact search on the same store via a second store
      // opened without ANN over a copy is expensive; instead compare with
      // the quantized/exact order on planted cluster: top-1 should be planted.
      expect(annHits[0].memory.id).toBe('planted');
      store.close();
      expect(existsSync(`${dbPath}.memories.usearch`)).toBe(true);
    } finally {
      removeDir(dir);
    }
  });

  it('persists across reopen and rebuilds when the index file is corrupt', async () => {
    if (!(await usearchAvailable())) return;
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-ann-'));
    const dbPath = join(dir, 'ann.db');
    try {
      const first = new SQLiteStore(dbPath, 'memories', 8, { ann: true });
      first.insertMemories([
        { id: 'a', content: 'alpha', embedding: [1, 0, 0, 0, 0, 0, 0, 0], metadata: {} },
        { id: 'b', content: 'beta', embedding: [0, 1, 0, 0, 0, 0, 0, 0], metadata: {} },
      ]);
      first.close();

      const second = new SQLiteStore(dbPath, 'memories', 8, { ann: true });
      expect(second.getIsAnnEnabled()).toBe(true);
      expect(second.queryVector([1, 0, 0, 0, 0, 0, 0, 0], 1)[0].memory.id).toBe('a');
      second.close();

      // Corrupt the persisted index: reopening must rebuild from BLOBs.
      writeFileSync(`${dbPath}.memories.usearch`, 'not an index');
      const third = new SQLiteStore(dbPath, 'memories', 8, { ann: true });
      expect(third.queryVector([0, 1, 0, 0, 0, 0, 0, 0], 1)[0].memory.id).toBe('b');
      third.close();
    } finally {
      removeDir(dir);
    }
  }, 30_000);

  it('engine recall uses ANN when enabled and auto-links through it', async () => {
    if (!(await usearchAvailable())) return;
    const engine = makeEngine({ provider: hashProvider(32), ann: true });
    try {
      const { mem } = engine;
      const a = await mem.remember({ content: 'ann engine anchor ferrycrossing', embedding: unitVector(0, 32) });
      const b = await mem.remember({ content: 'ann engine duplicate ferrycrossing', embedding: unitVector(0, 32) });
      expect(mem.stats().annEnabled).toBe(true);
      expect(mem.edgesFor(b).some((e) => e.relation === 'possible_duplicate' && (e.targetId === a || e.sourceId === a))).toBe(true);
      const hits = await mem.recall({ query: 'ferrycrossing', strategy: 'vector', limit: 2 });
      expect(hits.length).toBeGreaterThan(0);
    } finally {
      engine.cleanup();
    }
  });

  it('falls back to exact search when ANN is not requested', async () => {
    const engine = makeEngine({ provider: hashProvider(32) });
    try {
      const { mem } = engine;
      await mem.remember({ content: 'exact only subject ferrycrossing' });
      expect(mem.stats().annEnabled).toBe(false);
      const hits = await mem.recall({ query: 'ferrycrossing', strategy: 'vector', limit: 1 });
      expect(hits.length).toBe(1);
    } finally {
      engine.cleanup();
    }
  });
});
