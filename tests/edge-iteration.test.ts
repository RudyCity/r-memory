import { describe, it, expect } from 'vitest';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { SQLiteStore } from '../src/core/store.js';
import { runDream, contradictionsOf } from '../src/core/maintenance.js';
import { hashEmbed } from './helpers.js';

/**
 * WS5: streaming edge iteration replaces MAX_LIMIT edge materialization
 * in dream backlinks/dedup and contradictionsOf; the contradiction
 * detector's tag-posting blocking is exact-preserving.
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

function seedStore() {
  const dir = mkdtempSync(join(tmpdir(), 'rmemory-edges-'));
  const dbPath = join(dir, 'test.db');
  const store = new SQLiteStore(dbPath, 'memories', 32);
  return { store, dir, dbPath };
}

const key = (e: { sourceId: string; targetId: string; relation: string }) => `${e.sourceId}|${e.targetId}|${e.relation}`;

describe('edge iteration (store)', () => {
  it('iterateEdges covers the same set as listAllEdges, in PK order, across batches', () => {
    const { store, dir } = seedStore();
    try {
      const relations = ['similar_to', 'possible_duplicate', 'contradicts', 'derived_from'] as const;
      for (let i = 0; i < 250; i++) {
        store.addEdge(`src-${i % 25}`, `dst-${i}`, relations[i % relations.length]);
      }
      const iterated = [...store.iterateEdges(7)];
      expect(iterated).toHaveLength(250);
      expect(new Set(iterated.map(key))).toEqual(new Set(store.listAllEdges(10_000).map(key)));
      const sorted = [...iterated].sort((a, b) => key(a).localeCompare(key(b)));
      expect(iterated.map(key)).toEqual(sorted.map(key));
      expect(store.hasEdge('src-0', 'dst-0', 'similar_to')).toBe(true);
      expect(store.hasEdge('src-0', 'dst-0', 'contradicts')).toBe(false);
      expect(() => [...store.iterateEdges(0)]).toThrow(RangeError);
    } finally {
      store.close();
      cleanupDir(dir);
    }
  });

  it('dream backlinks adds reverses once (streaming, idempotent)', async () => {
    const { store, dir } = seedStore();
    try {
      store.insertMemories([
        { id: 'a', content: 'alpha memory', embedding: hashEmbed('alpha memory', 32), metadata: {} },
        { id: 'b', content: 'beta memory', embedding: hashEmbed('beta memory', 32), metadata: {} },
      ]);
      store.addEdge('a', 'b', 'similar_to');
      const first = await runDream(store);
      const backlinks = first.phases.find((p) => p.name === 'backlinks');
      expect(backlinks?.details?.added).toBe(1);
      expect(store.hasEdge('b', 'a', 'similar_to')).toBe(true);

      const second = await runDream(store);
      expect(second.phases.find((p) => p.name === 'backlinks')?.details?.added).toBe(0);
      expect(store.listAllEdges(100)).toHaveLength(2);
      expect(second.phases.find((p) => p.name === 'dedup')?.details?.possibleDuplicates).toBe(0);

      // contradictionsOf streams edges too.
      store.addEdge('a', 'b', 'contradicts');
      store.addEdge('b', 'a', 'contradicts');
      const pairs = contradictionsOf(store);
      expect(pairs).toHaveLength(1);
      expect(pairs[0].aId).toBe('a');
    } finally {
      store.close();
      cleanupDir(dir);
    }
  });
});
