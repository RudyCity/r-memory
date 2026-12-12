import { afterEach, describe, expect, it } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  CachedEmbeddingProvider,
  FallbackEmbeddingProvider,
  LocalSiglipEmbeddingProvider,
  LocalTextEmbeddingProvider,
  makeSurfaceProvider,
} from '../src/index.js';
import type { EmbeddingProvider } from '../src/index.js';
import { RecallCache } from '../src/core/recall-cache.js';
import { startScheduler } from '../src/server.js';
import type { RMemory } from '../src/core/engine.js';
import { hashProvider, makeEngine } from './helpers.js';

function countingProvider(dimensions = 4) {
  let disposeCalls = 0;
  const provider: EmbeddingProvider = {
    dimensions,
    identity: `counting:${dimensions}`,
    embedText: async () => new Array<number>(dimensions).fill(0.5),
    embedTexts: async (texts: string[]) => texts.map(() => new Array<number>(dimensions).fill(0.5)),
    embedImage: async () => new Array<number>(dimensions).fill(0.5),
    dispose: async () => {
      disposeCalls++;
    },
  };
  return { provider, disposeCalls: () => disposeCalls };
}

describe('provider dispose lifecycle', () => {
  it('RMemory.close() disposes the embedding provider exactly once per close', async () => {
    const { provider, disposeCalls } = countingProvider();
    const { mem, cleanup } = makeEngine({ provider });
    await mem.remember({ content: 'disposal check' });
    mem.close();
    // close() is synchronous and disposal is fire-and-forget; let it run.
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(disposeCalls()).toBe(1);
    cleanup();
  });

  it('a provider shared by two engines is disposed only after the last close', async () => {
    const { provider, disposeCalls } = countingProvider();
    const a = makeEngine({ provider });
    const b = makeEngine({ provider });
    a.mem.close();
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(disposeCalls()).toBe(0);
    b.mem.close();
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(disposeCalls()).toBe(1);
    a.cleanup();
    b.cleanup();
  });

  it('close({ disposeProvider: false }) leaves the shared session loaded', async () => {
    const { provider, disposeCalls } = countingProvider();
    const { mem, cleanup } = makeEngine({ provider });
    mem.close({ disposeProvider: false });
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(disposeCalls()).toBe(0);
    cleanup();
  });

  it('Fallback and Cached providers delegate dispose to the inner provider', async () => {
    const primary = countingProvider();
    const fallback = countingProvider();
    const wrapped = new FallbackEmbeddingProvider(primary.provider, fallback.provider);
    await wrapped.dispose();
    expect(primary.disposeCalls()).toBe(1);
    expect(fallback.disposeCalls()).toBe(1);

    const inner = countingProvider();
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-cache-test-'));
    try {
      const cached = new CachedEmbeddingProvider(inner.provider, join(dir, 'emb.db'));
      await cached.dispose();
      expect(inner.disposeCalls()).toBe(1);
      cached.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('local providers dispose safely before any model load (no download, no hang)', async () => {
    await new LocalTextEmbeddingProvider().dispose();
    await new LocalSiglipEmbeddingProvider().dispose();
  });

  it('siglip provider validates threads like the text provider', () => {
    expect(() => new LocalSiglipEmbeddingProvider({ threads: 0 })).toThrow(RangeError);
    expect(() => new LocalSiglipEmbeddingProvider({ threads: 1.5 })).toThrow(RangeError);
    expect(() => new LocalTextEmbeddingProvider({ threads: -2 })).toThrow(RangeError);
  });
});

describe('surface provider env tuning', () => {
  const saved = { ...process.env };
  afterEach(() => {
    for (const key of ['RMEM_EMBED_DEVICE', 'RMEM_EMBED_DTYPE', 'RMEM_EMBED_THREADS']) {
      if (saved[key] === undefined) delete process.env[key];
      else process.env[key] = saved[key];
    }
  });

  it('rejects unknown RMEM_EMBED_DEVICE / RMEM_EMBED_DTYPE values', () => {
    process.env.RMEM_EMBED_DEVICE = 'tpu';
    expect(() => makeSurfaceProvider('local')).toThrow(/Unknown RMEM_EMBED_DEVICE/);
    delete process.env.RMEM_EMBED_DEVICE;
    process.env.RMEM_EMBED_DTYPE = 'float64';
    expect(() => makeSurfaceProvider('siglip')).toThrow(/Unknown RMEM_EMBED_DTYPE/);
  });

  it('accepts explicit device/dtype/threads without loading a model', () => {
    process.env.RMEM_EMBED_DEVICE = 'cpu';
    process.env.RMEM_EMBED_DTYPE = 'q8';
    process.env.RMEM_EMBED_THREADS = '2';
    const provider = makeSurfaceProvider('local');
    expect(provider.identity).toContain(':cpu:q8:');
  });
});

describe('recall cache hygiene', () => {
  it('sweeps expired entries on set() without a re-query of the stale key', () => {
    const cache = new RecallCache({ ttlMs: 0, maxEntries: 100 });
    const empty = { vectorHits: [], lexicalHits: [] };
    cache.set('stale', empty);
    // ttlMs=0 means the entry is already expired; the next set() reaps it.
    cache.set('fresh', empty);
    expect(cache.stats().size).toBe(1);
    expect(cache.get('stale')).toBeUndefined();
  });
});

describe('scheduler overlap guard', () => {
  it('never runs the same job concurrently even when a tick overruns its interval', async () => {
    let active = 0;
    let maxActive = 0;
    const mem = {
      lifecycleCycle: async () => {},
      dream: async () => {},
      extractQueueRun: async () => {
        active++;
        maxActive = Math.max(maxActive, active);
        await new Promise((resolve) => setTimeout(resolve, 60));
        active--;
      },
    } as unknown as RMemory;
    const stop = startScheduler(mem, { extractMs: 10, extractBudget: 1 });
    await new Promise((resolve) => setTimeout(resolve, 200));
    stop();
    expect(maxActive).toBe(1);
  });
});

describe('query embedding memoization', () => {
  it('embeds the same query text once across different recall scopes/limits', async () => {
    let embedCalls = 0;
    const base = hashProvider(32);
    const provider: EmbeddingProvider = {
      ...base,
      embedText: async (text, context) => {
        embedCalls++;
        return base.embedText(text, context);
      },
    };
    const { mem, cleanup } = makeEngine({ provider, recallCache: { maxEntries: 4 } });
    try {
      await mem.remember({ content: 'memoized query subject ferrycrossing dawn' });
      const before = embedCalls;
      await mem.recall({ query: 'ferrycrossing dawn', limit: 5 });
      await mem.recall({ query: 'ferrycrossing dawn', limit: 2 });
      await mem.recall({ query: 'ferrycrossing dawn', limit: 9, strategy: 'vector' });
      expect(embedCalls - before).toBe(1);
      await mem.recall({ query: 'a different query altogether', limit: 5 });
      expect(embedCalls - before).toBe(2);
    } finally {
      cleanup();
    }
  });
});

describe('rememberMany batched embedding', () => {
  it('embeds all rows in one embedTexts pass and still recalls them', async () => {
    let embedTextCalls = 0;
    let embedTextsCalls: number[] = [];
    const base = hashProvider(32);
    const provider: EmbeddingProvider = {
      ...base,
      embedText: async (text, context) => {
        embedTextCalls++;
        return base.embedText(text, context);
      },
      embedTexts: async (texts, context) => {
        embedTextsCalls.push(texts.length);
        return base.embedTexts(texts, context);
      },
    };
    const { mem, cleanup } = makeEngine({ provider });
    try {
      const inputs = Array.from({ length: 12 }, (_, i) => ({ content: `batch embed subject number ${i} harbor`, autoLink: false }));
      const ids = await mem.rememberMany(inputs, { autoLink: false });
      expect(ids.length).toBe(12);
      // One batched pass of 12, zero single embeds for the batch rows.
      expect(embedTextsCalls).toEqual([12]);
      expect(embedTextCalls).toBe(0);
      const hits = await mem.recall({ query: 'harbor batch embed', limit: 3 });
      expect(hits.length).toBeGreaterThan(0);
      // Rows with explicit embeddings skip the batched pass entirely.
      embedTextsCalls = [];
      await mem.rememberMany([{ content: 'pre-embedded row', embedding: new Array(32).fill(0.1), autoLink: false }], { autoLink: false });
      expect(embedTextsCalls).toEqual([]);
    } finally {
      cleanup();
    }
  });
});

describe('hash provider sanity (dispose is optional)', () => {
  it('engines over providers without dispose still close cleanly', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider() });
    await mem.remember({ content: 'no dispose here' });
    expect(() => mem.close()).not.toThrow();
    cleanup();
  });
});
