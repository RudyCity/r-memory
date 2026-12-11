import { describe, expect, it } from 'bun:test';
import { makeEngine, type TestEngine } from './helpers.js';
import type { RMemoryConfig } from '../src/index.js';

async function withEngine(
  fn: (engine: TestEngine) => Promise<void> | void,
  config?: Parameters<typeof makeEngine>[0],
): Promise<void> {
  const engine = makeEngine(config);
  try {
    await fn(engine);
  } finally {
    engine.cleanup();
  }
}

describe('dream contradict phase', () => {
  it('flags polarity-opposite pairs sharing tags and vocabulary', async () => {
    await withEngine(async ({ mem }) => {
      const open = await mem.remember({
        content: 'The deploy window is open on Friday for the release train',
        tags: ['deploy', 'release'],
      });
      const notOpen = await mem.remember({
        content: 'The deploy window is not open on Friday for the release train',
        tags: ['deploy', 'release'],
      });
      await mem.remember({ content: 'Completely unrelated note about gardening herbs', tags: ['garden'] });

      const report = await mem.dream();
      const phase = report.phases.find((p) => p.name === 'contradict');
      expect(phase?.status).toBe('ok');
      expect(phase?.details?.pairs).toBeGreaterThanOrEqual(1);

      const edges = mem.edgesFor(open);
      expect(edges.some((e) => e.relation === 'contradicts' && e.targetId === notOpen)).toBe(true);
      const reverse = mem.edgesFor(notOpen);
      expect(reverse.some((e) => e.relation === 'contradicts' && e.targetId === open)).toBe(true);
    });
  });

  it('does not flag near-duplicates as contradictions', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'identical statement about the harbor lights', tags: ['harbor'] });
      await mem.remember({ content: 'identical statement about the harbor lights', id: 'dup-explicit', tags: ['harbor'] });
      const report = await mem.dream();
      const phase = report.phases.find((p) => p.name === 'contradict');
      expect(phase?.details?.pairs).toBe(0);
    });
  });
});

describe('recomputeImportance', () => {
  it('pins pinned memories to 1.0 and decays cold untouched ones', async () => {
    await withEngine(async ({ mem }) => {
      const pinned = await mem.remember({ content: 'pinned critical decision record', pinned: true, importance: 0.1 });
      const cold = await mem.remember({
        content: 'cold forgotten trivia from long ago',
        importance: 0.9,
        createdAt: Date.now() - 200 * 86_400_000,
      });
      const hot = await mem.remember({ content: 'frequently consulted hot fact', importance: 0.1 });
      for (let i = 0; i < 12; i++) mem.get(hot);

      const result = mem.recomputeImportance();
      expect(result.considered).toBe(3);
      expect(mem.get(pinned)?.importance).toBe(1);
      expect(mem.get(cold)?.importance).toBeLessThan(0.35);
      expect(mem.get(hot)?.importance).toBeGreaterThan(0.35);
      expect(mem.timeline(pinned).some((e) => e.type === 'importance_recomputed')).toBe(true);
    });
  });

  it('is idempotent: a second run updates nothing', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'stable importance subject' });
      const first = mem.recomputeImportance();
      const second = mem.recomputeImportance();
      expect(first.updated).toBeGreaterThanOrEqual(0);
      expect(second.updated).toBe(0);
    });
  });
});

describe('aging + lifecycle', () => {
  it('previews capped candidates oldest-first and excludes pinned/hot ones', async () => {
    await withEngine(async ({ mem }) => {
      const now = Date.now();
      const old1 = await mem.remember({ content: 'aged memory one', createdAt: now - 200 * 86_400_000 });
      const old2 = await mem.remember({ content: 'aged memory two', createdAt: now - 150 * 86_400_000 });
      await mem.remember({ content: 'pinned aged memory', createdAt: now - 300 * 86_400_000, pinned: true });
      const hotOld = await mem.remember({ content: 'old but beloved memory', createdAt: now - 250 * 86_400_000 });
      for (let i = 0; i < 10; i++) mem.get(hotOld);
      await mem.remember({ content: 'fresh recent memory', createdAt: now - 1000 });

      const preview = mem.agingPreview({ maxAgeDays: 90, maxAccessCount: 3, maxDeprecatePercent: 100 });
      expect(preview.totalCandidates).toBe(2);
      expect(preview.candidates.map((m) => m.id)).toEqual([old1, old2]);

      const capped = mem.agingPreview({ maxAgeDays: 90, maxAccessCount: 3, maxDeprecatePercent: 100, maxDeprecatePerCycle: 1 });
      expect(capped.cap).toBe(1);
      expect(capped.candidates.map((m) => m.id)).toEqual([old1]);
    });
  });

  it('cleanup soft-deprecates only the capped set; lifecycle then prunes past TTL', async () => {
    await withEngine(async ({ mem }) => {
      const now = Date.now();
      const old = await mem.remember({ content: 'lifecycle aged candidate', createdAt: now - 200 * 86_400_000 });
      const result = mem.lifecycleCycle({ maxAgeDays: 90, maxAccessCount: 3, deprecatedTtlDays: 0 });
      expect(result.deprecatedIds).toContain(old);
      expect(result.prunedIds).toContain(old);
      expect(mem.get(old)).toBeNull();
      expect(mem.timeline(old).some((e) => e.type === 'deprecated')).toBe(true);
    });
  });

  it('aging cleanup keeps memories restorable until pruned', async () => {
    await withEngine(async ({ mem }) => {
      const old = await mem.remember({ content: 'restorable aged memory', createdAt: Date.now() - 200 * 86_400_000 });
      const cleaned = mem.agingCleanup({ maxAgeDays: 90, maxAccessCount: 3 });
      expect(cleaned.deprecatedIds).toEqual([old]);
      expect(mem.count()).toBe(0);
      expect(mem.restore(old)).toBe(true);
      expect(mem.count()).toBe(1);
    });
  });

  it('validates aging options', async () => {
    await withEngine(async ({ mem }) => {
      expect(() => mem.agingPreview({ maxAgeDays: -1 })).toThrow(RangeError);
      expect(() => mem.agingPreview({ maxDeprecatePerCycle: 0 })).toThrow(RangeError);
    });
  });
});
