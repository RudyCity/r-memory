import { describe, expect, it } from 'bun:test';
import { fixedQueryProvider, makeEngine, unitVector } from './helpers.js';
import { cosineDistance } from '../src/core/scoring.js';
import { normalizeVector } from '../src/embeddings/shared.js';

/** Deterministic PRNG so the corpus is identical on every run. */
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

describe('consolidate top-k equivalence with the original pairwise scan', () => {
  it('produces the same merge counts as the reference scan on a seeded corpus', async () => {
    const dims = 16;
    const rand = mulberry32(42);
    interface Item { id: string; content: string; vector: number[] }
    const items: Item[] = [];
    // 8 clusters of 3: base vector plus small noise copies (within 0.15).
    for (let cluster = 0; cluster < 8; cluster++) {
      const base = unitVector(cluster, dims);
      for (let member = 0; member < 3; member++) {
        const noisy = base.map((v, i) => v + (i === (cluster + member) % dims ? (rand() - 0.5) * 0.06 : 0));
        items.push({ id: `c${cluster}-m${member}`, content: `cluster ${cluster} member ${member}`, vector: normalizeVector(noisy) });
      }
    }
    // 20 extra items reusing the remaining axes (some will cluster too;
    // that is fine - engine and reference scan must agree either way).
    for (let s = 0; s < 20; s++) {
      items.push({ id: `single-${s}`, content: `singleton ${s}`, vector: unitVector(8 + (s % 8), dims) });
    }

    // Reference implementation: the pre-top-k pairwise scan.
    const threshold = 0.15;
    const maxNeighbors = 30;
    const visited = new Set<string>();
    let expectedClusters = 0;
    let expectedRemoved = 0;
    for (let i = 0; i < items.length; i++) {
      const seed = items[i];
      if (visited.has(seed.id)) continue;
      const cluster: Array<{ id: string; distance: number }> = [{ id: seed.id, distance: 0 }];
      for (let j = i + 1; j < items.length; j++) {
        if (visited.has(items[j].id)) continue;
        const distance = cosineDistance(seed.vector, items[j].vector);
        if (distance <= threshold) cluster.push({ id: items[j].id, distance });
      }
      const limited = cluster.sort((a, b) => a.distance - b.distance).slice(0, maxNeighbors);
      if (limited.length <= 1) {
        visited.add(seed.id);
        continue;
      }
      expectedClusters++;
      expectedRemoved += limited.length;
      for (const member of limited) visited.add(member.id);
    }
    expect(expectedClusters).toBeGreaterThanOrEqual(8);

    const { mem, cleanup } = makeEngine({ provider: fixedQueryProvider(unitVector(0, dims)) });
    try {
      for (const item of items) {
        await mem.remember({ id: item.id, content: item.content, embedding: item.vector });
      }
      const result = await mem.consolidate(async (texts) => texts.join(' | '), { threshold, maxNeighbors });
      expect(result.clustersMerged).toBe(expectedClusters);
      expect(result.memoriesRemoved).toBe(expectedRemoved);
      expect(result.memoriesAdded).toBe(expectedClusters);
      expect(mem.count()).toBe(items.length - expectedRemoved + expectedClusters);
    } finally {
      cleanup();
    }
  });
});
