import { describe, expect, it } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { RMemory } from '../src/index.js';
import type { EmbeddingProvider } from '../src/index.js';
import { hashProvider, makeEngine, type TestEngine } from './helpers.js';
import { CachedEmbeddingProvider } from '../src/embeddings/cached.js';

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

/** Cached vectors round-trip through Float32 BLOBs, so compare approximately. */
function expectVecClose(actual: number[] | undefined, expected: number[]): void {
  expect(actual).toBeDefined();
  expect(actual!.length).toBe(expected.length);
  actual!.forEach((value, i) => expect(value).toBeCloseTo(expected[i], 5));
}

/** rmSync with brief retries: Windows may hold WAL handles just after close. */
function removeDir(dir: string): void {
  for (let attempt = 0; attempt < 8; attempt++) {
    try {
      rmSync(dir, { recursive: true, force: true });
      return;
    } catch {
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50);
    }
  }
}

/** Counting wrapper so cache behavior is observable through embed calls. */
function countingProvider(base: EmbeddingProvider): EmbeddingProvider & { counts: { embedText: number; embedTexts: number } } {
  const counts = { embedText: 0, embedTexts: 0 };
  return {
    dimensions: base.dimensions,
    identity: base.identity,
    counts,
    embedText: async (text, ctx) => {
      counts.embedText++;
      return base.embedText(text, ctx);
    },
    embedTexts: async (texts, ctx) => {
      counts.embedTexts++;
      return base.embedTexts(texts, ctx);
    },
    embedImage: (image) => base.embedImage(image),
  };
}

describe('recall candidate cache', () => {
  it('serves a repeated identical recall without re-embedding', async () => {
    const provider = countingProvider(hashProvider(32));
    await withEngine(
      async ({ mem }) => {
        const id = await mem.remember({ content: 'orbital mechanics reference guide' });
        await mem.remember({ content: 'cooking pasta with basil' });
        provider.counts.embedText = 0;

        const first = await mem.recall({ query: 'orbital mechanics', limit: 2 });
        const afterFirst = provider.counts.embedText;
        const second = await mem.recall({ query: 'orbital mechanics', limit: 2 });
        expect(provider.counts.embedText).toBe(afterFirst);
        expect(second.map((h) => h.memory.id)).toEqual(first.map((h) => h.memory.id));
        expect(second[0]?.memory.id).toBe(id);

        const stats = mem.recallCacheStats();
        expect(stats.hits).toBeGreaterThanOrEqual(1);
        expect(stats.size).toBeGreaterThanOrEqual(1);
      },
      { provider },
    );
  });

  it('invalidates after writes so stale candidates never survive', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'harbor foghorn schedule' });
      const before = await mem.recall({ query: 'harbor foghorn', limit: 3 });
      expect(before.some((h) => h.memory.id === id)).toBe(true);

      mem.forget(id);
      const after = await mem.recall({ query: 'harbor foghorn', limit: 3 });
      expect(after.some((h) => h.memory.id === id)).toBe(false);

      mem.restore(id);
      const restored = await mem.recall({ query: 'harbor foghorn', limit: 3 });
      expect(restored.some((h) => h.memory.id === id)).toBe(true);

      await mem.update(id, { content: 'completely replaced topic about glaciers' });
      expect(mem.get(id)?.content).toContain('glaciers');
      expect(mem.recallCacheStats().size).toBe(0);
      const replaced = await mem.recall({ query: 'glaciers topic', limit: 1 });
      expect(replaced[0]?.memory.id).toBe(id);
    });
  });

  it('still records one recall access per returned hit on warm reads', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'volcanic ash advisories' });
      await mem.recall({ query: 'volcanic ash', limit: 1 });
      await mem.recall({ query: 'volcanic ash', limit: 1 });
      expect(mem.get(id)?.recallCount).toBe(2);
    });
  });

  it('clearRecallCache forces a fresh embedding pass', async () => {
    const provider = countingProvider(hashProvider(32));
    await withEngine(
      async ({ mem }) => {
        await mem.remember({ content: 'tide tables for the harbor' });
        provider.counts.embedText = 0;
        await mem.recall({ query: 'tide tables', limit: 1 });
        const once = provider.counts.embedText;
        mem.clearRecallCache();
        await mem.recall({ query: 'tide tables', limit: 1 });
        expect(provider.counts.embedText).toBe(once + 1);
      },
      { provider },
    );
  });

  it('can be disabled via config', async () => {
    const provider = countingProvider(hashProvider(32));
    await withEngine(
      async ({ mem }) => {
        await mem.remember({ content: 'desert botanical survey' });
        provider.counts.embedText = 0;
        await mem.recall({ query: 'desert botanical', limit: 1 });
        await mem.recall({ query: 'desert botanical', limit: 1 });
        expect(provider.counts.embedText).toBe(2);
        expect(mem.recallCacheStats().enabled).toBe(false);
        expect(mem.recallCacheStats().hits).toBe(0);
      },
      { provider, recallCache: { enabled: false } },
    );
  });
});

describe('recall explain', () => {
  it('attaches a consistent per-stage breakdown', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'Nebula rocket launch window notes', importance: 0.8, pinned: true });
      const hits = await mem.recall({ query: 'Nebula rocket launch', explain: true });
      expect(hits.length).toBeGreaterThan(0);
      const explanation = hits[0].explain;
      expect(explanation?.strategy).toBe('fusion');
      expect(explanation?.vecRank).toBeDefined();
      expect(explanation?.finalScore).toBeCloseTo(hits[0].score ?? 0, 10);
      const componentSum =
        (explanation?.vectorContribution ?? 0) +
        (explanation?.hybridContribution ?? 0) +
        (explanation?.graphContribution ?? 0) +
        (explanation?.salienceBoost ?? 0) +
        (explanation?.recencyBoost ?? 0);
      expect(componentSum).toBeCloseTo(explanation?.finalScore ?? -1, 10);
      expect(explanation?.baseScore).toBeCloseTo(
        (explanation?.vectorContribution ?? 0) + (explanation?.hybridContribution ?? 0),
        10,
      );
      expect(explanation?.salienceBoost).toBeGreaterThan(0);
    });
  });

  it('search explain reports the lexical rank', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'quasar telescope calibration log' });
      const hits = await mem.search('quasar telescope', { explain: true });
      expect(hits[0]?.explain?.strategy).toBe('fts5');
      expect(hits[0]?.explain?.lexRank).toBe(1);
      expect(hits[0]?.explain?.finalScore).toBeCloseTo(hits[0].score ?? 0, 10);
    });
  });

  it('without explain, hits carry no breakdown', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'plain recall target' });
      const hits = await mem.recall({ query: 'plain recall' });
      expect(hits[0]?.explain).toBeUndefined();
    });
  });
});

describe('persistent embedding cache', () => {
  it('memoizes texts across provider instances sharing one cache file', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-embcache-'));
    const cachePath = join(dir, 'embed-cache.db');
    try {
      const inner = countingProvider(hashProvider(16));
      const first = new CachedEmbeddingProvider(inner, cachePath, 'test-identity');
      const a = await first.embedTexts(['alpha text', 'beta text']);
      const callsAfterFirst = inner.counts.embedTexts;
      const b = await first.embedTexts(['alpha text', 'gamma text']);
      expect(inner.counts.embedTexts).toBe(callsAfterFirst + 1);
      expectVecClose(b[0], a[0]);
      first.close();

      const inner2 = countingProvider(hashProvider(16));
      const second = new CachedEmbeddingProvider(inner2, cachePath, 'test-identity');
      const c = await second.embedText('alpha text');
      expect(inner2.counts.embedText).toBe(0);
      expectVecClose(c, a[0]);
      expect(second.size()).toBe(3);
      second.close();
    } finally {
      removeDir(dir);
    }
  });

  it('engine wires embeddingCachePath and reuses it on reopen', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-embcache-'));
    const dbPath = join(dir, 'main.db');
    const cachePath = join(dir, 'embed-cache.db');
    try {
      const inner = countingProvider(hashProvider(16));
      const config = { dbPath, embeddingProvider: inner, embeddingCachePath: cachePath };
      const first = new RMemory(config);
      await first.remember({ content: 'persistent cache integration target' });
      const callsAfterRemember = inner.counts.embedText + inner.counts.embedTexts;
      first.close();

      const inner2 = countingProvider(hashProvider(16));
      const second = new RMemory({ ...config, embeddingProvider: inner2 });
      const hits = await second.recall({ query: 'persistent cache integration target' });
      // The passage embedding was cached; the query context key differs, so
      // exactly one inner batch call (the query miss) is expected - the
      // passage is never re-embedded.
      expect(hits.length).toBeGreaterThan(0);
      expect(inner2.counts.embedText).toBe(0);
      expect(inner2.counts.embedTexts).toBe(1);
      expect(callsAfterRemember).toBeGreaterThanOrEqual(1);
      second.close();
    } finally {
      removeDir(dir);
    }
  });
});
