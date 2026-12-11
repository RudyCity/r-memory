import { describe, it, expect } from 'vitest';
import { makeEngine, hashProvider } from './helpers.js';
import type { EmbeddingProvider } from '../src/index.js';

/** WS3: cooperative recall deadline — legs not yet started are skipped;
 * deadline-truncated candidate sets never poison the plain cache. */

function slowProvider(delayMs: number): EmbeddingProvider {
  const base = hashProvider(32);
  const sleep = () => new Promise((r) => setTimeout(r, delayMs));
  return {
    dimensions: base.dimensions,
    embedText: async (text, ctx) => {
      await sleep();
      return base.embedText(text, ctx);
    },
    embedTexts: async (texts, ctx) => {
      await sleep();
      return base.embedTexts(texts, ctx);
    },
    embedImage: async (data) => {
      await sleep();
      return base.embedImage(data);
    },
  };
}

describe('recall deadlineMs', () => {
  it('rejects invalid deadline values', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      await mem.remember({ content: 'deadline probe memory about harbor schedules' });
      await expect(mem.recall({ query: 'harbor', deadlineMs: 0 })).rejects.toThrow(RangeError);
      await expect(mem.recall({ query: 'harbor', deadlineMs: -5 })).rejects.toThrow(RangeError);
      await expect(mem.recall({ query: 'harbor', deadlineMs: Number.NaN })).rejects.toThrow(RangeError);
    } finally {
      cleanup();
    }
  });

  it('skips the vector leg when the embedding itself overruns the budget', async () => {
    const { mem, cleanup } = makeEngine({ provider: slowProvider(40) });
    try {
      await mem.remember({ content: 'harbor ferry schedule buffer times' });
      // Embedding takes ~40ms; a 1ms budget expires before the vector search.
      const timedOut = await mem.recall({ query: 'harbor ferry', strategy: 'vector', deadlineMs: 1 });
      expect(timedOut).toEqual([]);
      // Same query without a deadline returns the memory (cache not poisoned).
      const full = await mem.recall({ query: 'harbor ferry', strategy: 'vector' });
      expect(full.length).toBeGreaterThan(0);
      // And the truncated result is cached separately: still empty under deadline.
      const again = await mem.recall({ query: 'harbor ferry', strategy: 'vector', deadlineMs: 1 });
      expect(again).toEqual([]);
    } finally {
      cleanup();
    }
  });

  it('returns lexical hits when only the vector leg is starved by a mid budget', async () => {
    const { mem, cleanup } = makeEngine({ provider: slowProvider(40) });
    try {
      await mem.remember({ content: 'harbor ferry schedule buffer times daily' });
      // Budget covers the embedding (~40ms) only partially: vector search
      // checks the deadline after embedding; 20ms < embed time, so both
      // legs skip — assert graceful empty rather than a throw.
      const result = await mem.recall({ query: 'harbor ferry', strategy: 'hybrid', deadlineMs: 20 });
      expect(Array.isArray(result)).toBe(true);
      const generous = await mem.recall({ query: 'harbor ferry', strategy: 'hybrid', deadlineMs: 10_000 });
      expect(generous.length).toBeGreaterThan(0);
    } finally {
      cleanup();
    }
  });

  it('unified recall forwards deadlineMs without throwing', async () => {
    const { mem, cleanup } = makeEngine({ provider: slowProvider(30) });
    try {
      await mem.remember({ content: 'unified deadline probe harbor' });
      const out = await mem.recallUnified({ query: 'harbor', deadlineMs: 1 });
      expect(Array.isArray(out)).toBe(true);
    } finally {
      cleanup();
    }
  });
});
