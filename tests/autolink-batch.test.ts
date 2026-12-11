import { describe, expect, it } from 'bun:test';
import { fixedQueryProvider, makeEngine, unitVector, type TestEngine } from './helpers.js';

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

// Provider whose embed* are never used (all embeddings are precomputed).
const noEmbedProvider = fixedQueryProvider([1, 0, 0, 0]);

describe('auto-link controls', () => {
  it('single remember with autoLink:false creates no neighbour edges', async () => {
    await withEngine(async ({ mem }) => {
      const a = await mem.remember({ content: 'first copy', embedding: [1, 0, 0, 0] });
      const b = await mem.remember({ content: 'second copy', embedding: [1, 0, 0, 0], autoLink: false });
      expect(mem.edgesFor(b)).toEqual([]);
      expect(mem.edgesFor(a).some((e) => e.relation === 'possible_duplicate')).toBe(false);
      void a;
    }, { provider: noEmbedProvider });
  });

  it('rememberMany default links within the batch only, not against the corpus', async () => {
    await withEngine(async ({ mem }) => {
      const existing = await mem.remember({ content: 'preexisting identical', embedding: [1, 0, 0, 0] });
      const ids = await mem.rememberMany([
        { content: 'batch copy one', embedding: [1, 0, 0, 0] },
        { content: 'batch copy two', embedding: [1, 0, 0, 0] },
        { content: 'batch unrelated', embedding: [0, 1, 0, 0] },
      ]);
      // Intra-batch duplicates are linked.
      const batchEdges = mem.edgesFor(ids[0]);
      expect(batchEdges.some((e) => e.relation === 'possible_duplicate' && (e.targetId === ids[1] || e.sourceId === ids[1]))).toBe(true);
      // The pre-existing corpus item is NOT linked by default batch mode.
      expect(mem.edgesFor(existing).some((e) => e.targetId === ids[0] || e.sourceId === ids[0])).toBe(false);
    }, { provider: noEmbedProvider });
  });

  it('rememberMany autoLink:false links nothing; autoLink:true links the corpus', async () => {
    await withEngine(async ({ mem }) => {
      const existing = await mem.remember({ content: 'corpus anchor', embedding: [1, 0, 0, 0] });
      const [off] = await mem.rememberMany([{ content: 'bulk copy off', embedding: [1, 0, 0, 0] }], { autoLink: false });
      expect(mem.edgesFor(off)).toEqual([]);

      const [on] = await mem.rememberMany([{ content: 'bulk copy on', embedding: [1, 0, 0, 0] }], { autoLink: true });
      expect(mem.edgesFor(on).some((e) => e.relation === 'possible_duplicate' && (e.targetId === existing || e.sourceId === existing))).toBe(true);
    }, { provider: noEmbedProvider });
  });

  it('autoLinkSimilar rebuilds edges after a no-link import', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'anchor text here', embedding: [1, 0, 0, 0] });
      const [imported] = await mem.rememberMany([{ content: 'imported copy text', embedding: [1, 0, 0, 0] }], { autoLink: false });
      expect(mem.edgesFor(imported)).toEqual([]);

      const result = mem.autoLinkSimilar();
      expect(result.edgesAdded).toBeGreaterThanOrEqual(1);
      expect(mem.edgesFor(imported).some((e) => e.relation === 'possible_duplicate')).toBe(true);

      const again = mem.autoLinkSimilar();
      expect(again.edgesAdded).toBe(0);
    }, { provider: noEmbedProvider });
  });

  it('rememberMany rejects unknown autoLink modes and oversized batch-mode batches', async () => {
    await withEngine(async ({ mem }) => {
      await expect(mem.rememberMany([{ content: 'x one' }], { autoLink: 'bogus' as never })).rejects.toThrow(TypeError);
      const many = Array.from({ length: 2001 }, (_, i) => ({ content: `bulk ${i}`, embedding: unitVector(0, 4) }));
      await expect(mem.rememberMany(many)).rejects.toThrow(RangeError);
      expect(mem.count()).toBe(0);
    }, { provider: noEmbedProvider });
  });
});
