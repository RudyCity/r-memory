import { describe, it, expect } from 'vitest';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Database } from 'bun:sqlite';
import * as sqliteVec from 'sqlite-vec';
import { SQLiteStore, SCHEMA_VERSION } from '../src/core/store.js';
import { makeEngine, unitVector, type TestEngine } from './helpers.js';

/**
 * WS3 gate: int8-quantized candidate generation + exact float32 rescoring.
 * Quality is measured, not asserted from speed: recall@10 of the
 * quantized ranking against the exact float ranking on the same corpus
 * must stay >= 0.95, and with candidateK >= corpus size the rescore must
 * reproduce the exact ranking precisely.
 */

const DIMS = 64;
const CLUSTERS = 30;
const PER_CLUSTER = 20;

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t ^= t >>> 15;
    t = Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalize(v: number[]): number[] {
  const m = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
  return v.map((x) => x / m);
}

interface Corpus {
  rows: Array<{ id: string; content: string; embedding: number[]; metadata: Record<string, unknown> }>;
  queries: number[][];
}

function buildCorpus(): Corpus {
  const rand = mulberry32(1234);
  const rows: Corpus['rows'] = [];
  const queries: number[][] = [];
  for (let c = 0; c < CLUSTERS; c++) {
    const center = unitVector(c % DIMS, DIMS);
    // Query = center with small noise on two axes.
    const q = [...center];
    q[(c + 7) % DIMS] += 0.05;
    queries.push(normalize(q));
    for (let m = 0; m < PER_CLUSTER; m++) {
      const v = [...center];
      v[(c + m) % DIMS] += (rand() - 0.5) * 0.08;
      v[(c + m + 3) % DIMS] += (rand() - 0.5) * 0.08;
      rows.push({ id: `c${c}-m${m}`, content: `cluster ${c} member ${m}`, embedding: normalize(v), metadata: { cluster: c } });
    }
  }
  return { rows, queries };
}

/** Raw connections need the vec0 module loaded to touch virtual tables. */
function openRaw(dbPath: string): Database {
  const db = new Database(dbPath);
  db.loadExtension(sqliteVec.getLoadablePath());
  return db;
}

function cleanupDir(dir: string) {
  for (let attempt = 0; attempt < 40; attempt++) {
    try {
      rmSync(dir, { recursive: true, force: true });
      return;
    } catch {
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50);
    }
  }
  try {
    rmSync(dir, { recursive: true, force: true });
  } catch {
    /* orphaned temp dir from a leaked handle */
  }
}

function recallAtK(exactIds: string[], approxIds: string[], k: number): number {
  const exact = new Set(exactIds.slice(0, k));
  if (exact.size === 0) return 1;
  const approx = new Set(approxIds.slice(0, k));
  let hit = 0;
  for (const id of exact) if (approx.has(id)) hit++;
  return hit / exact.size;
}

function seedStore() {
  const dir = mkdtempSync(join(tmpdir(), 'rmemory-q-'));
  const dbPath = join(dir, 'test.db');
  const store = new SQLiteStore(dbPath, 'memories', DIMS);
  const { rows, queries } = buildCorpus();
  store.insertMemories(rows);
  return { store, dir, dbPath, rows, queries };
}

describe('quantized vector search (store)', () => {
  it('schema is v9 (through v8) and the shadow index is populated on write', () => {
    expect(SCHEMA_VERSION).toBe(9);
    const { store, dir, dbPath, rows } = seedStore();
    try {
      const counts = store.verifyCounts();
      if (!store.getIsVectorExtensionLoaded()) {
        // bun:sqlite builds without extension loading (macOS CI) cannot
        // maintain vec0 indexes: counts report null and JS search is used.
        expect(counts.quantizedVectorRows).toBeNull();
        expect(counts.vectorRows).toBeNull();
        return;
      }
      expect(counts.quantizedVectorRows).toBe(rows.length);
      expect(counts.vectorRows).toBe(rows.length);
      const raw = openRaw(dbPath);
      try {
        const qsize = raw.query('SELECT LENGTH(embedding) AS n FROM vec_quantized_memories_memories WHERE rowid = 1').get() as { n: number };
        const fsize = raw.query('SELECT LENGTH(embedding) AS n FROM vec_memories_memories WHERE rowid = 1').get() as { n: number };
        expect(qsize.n).toBe(DIMS); // 1 byte/dim
        expect(fsize.n).toBe(DIMS * 4); // float32
      } finally {
        raw.close();
      }
    } finally {
      store.close();
      cleanupDir(dir);
    }
  });

  it('recall@10 >= 0.95 vs exact ranking (default candidates)', () => {
    const { store, dir, queries } = seedStore();
    try {
      let total = 0;
      for (const q of queries) {
        const exact = store.queryVector(q, 10).map((r) => r.memory.id);
        const approx = store.queryVectorQuantized(q, 10).map((r) => r.memory.id);
        total += recallAtK(exact, approx, 10);
      }
      const avg = total / queries.length;
      expect(avg).toBeGreaterThanOrEqual(0.95);
    } finally {
      store.close();
      cleanupDir(dir);
    }
  });

  it('candidateK >= corpus size reproduces the exact ranking with exact distances', () => {
    const { store, dir, queries } = seedStore();
    try {
      for (const q of queries.slice(0, 5)) {
        const exact = store.queryVector(q, 10);
        const approx = store.queryVectorQuantized(q, 10, {}, { candidateK: 10_000 });
        expect(approx.map((r) => r.memory.id)).toEqual(exact.map((r) => r.memory.id));
        approx.forEach((r, i) => expect(r.distance).toBeCloseTo(exact[i].distance, 6));
      }
    } finally {
      store.close();
      cleanupDir(dir);
    }
  });

  it('respects scope filters and deprecated exclusion, update and hard-delete', () => {
    const { store, dir, queries } = seedStore();
    try {
      const q = queries[3];
      const scoped = store.queryVectorQuantized(q, 10, { filter: { cluster: 3 } }).map((r) => r.memory.id);
      expect(scoped.length).toBeGreaterThan(0);
      expect(scoped.every((id) => id.startsWith('c3-'))).toBe(true);

      // Embedding update moves the row in both indexes.
      const target = 'c3-m0';
      const farAway = unitVector(40, DIMS);
      expect(store.updateMemory(target, { embedding: farAway })).toBe(true);
      const after = store.queryVectorQuantized(q, PER_CLUSTER).map((r) => r.memory.id);
      expect(after).not.toContain(target);
      const atNew = store.queryVectorQuantized(farAway, 5).map((r) => r.memory.id);
      expect(atNew[0]).toBe(target);

      // Hard delete removes the row from the shadow index.
      expect(store.deleteMemory(target)).toBe(true);
      const gone = store.queryVectorQuantized(farAway, 5).map((r) => r.memory.id);
      expect(gone).not.toContain(target);
    } finally {
      store.close();
      cleanupDir(dir);
    }
  });

  it('falls back to exact JS search when the vec extension is disabled', () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-q-fallback-'));
    const dbPath = join(dir, 'test.db');
    const store = new SQLiteStore(dbPath, 'memories', DIMS, { disableNativeVector: true });
    try {
      const { rows, queries } = buildCorpus();
      store.insertMemories(rows);
      const q = queries[0];
      expect(store.queryVectorQuantized(q, 10).map((r) => r.memory.id))
        .toEqual(store.queryVector(q, 10).map((r) => r.memory.id));
    } finally {
      store.close();
      cleanupDir(dir);
    }
  });

  it('migrates a v7-shaped database to v8 losslessly (shadow backfilled)', () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-q-v8-'));
    const dbPath = join(dir, 'test.db');
    try {
      let store = new SQLiteStore(dbPath, 'memories', DIMS);
      const { rows } = buildCorpus();
      store.insertMemories(rows.slice(0, 40));
      const loaded = store.getIsVectorExtensionLoaded();
      store.close();
      // Downgrading the schema version and dropping the shadow table
      // needs raw vec0 access; skip where extension loading is unavailable.
      if (!loaded) return;

      const raw = openRaw(dbPath);
      raw.prepare('UPDATE rmemory_schema_versions SET version=7 WHERE collection=?').run('memories');
      raw.exec('DROP TABLE vec_quantized_memories_memories');
      raw.close();

      store = new SQLiteStore(dbPath, 'memories', DIMS);
      expect(store.verifyCounts().quantizedVectorRows).toBe(40);
      expect(store.countMemories()).toBe(40);
      const hits = store.queryVectorQuantized(rows[0].embedding, 5);
      expect(hits.length).toBe(5);
      expect(hits[0].memory.id).toBe(rows[0].id);
      store.close();
    } finally {
      cleanupDir(dir);
    }
  });
});

describe('quantized recall option (engine)', () => {
  async function seedEngine(): Promise<{ engine: TestEngine; queries: number[][] }> {
    const dims = DIMS;
    const engine = makeEngine({
      provider: {
        dimensions: dims,
        embedText: async () => unitVector(0, dims),
        embedTexts: async (texts: string[]) => texts.map(() => unitVector(0, dims)),
        // Binary recall queries carry a raw float32 vector; echo it back.
        embedImage: async (data) => {
          const bytes = data instanceof Uint8Array ? data : new Uint8Array(data as ArrayBuffer);
          return Array.from(new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)));
        },
      },
      recallCache: { enabled: false },
    });
    const { rows, queries } = buildCorpus();
    for (const row of rows) {
      await engine.mem.remember({ id: row.id, content: row.content, embedding: row.embedding, metadata: row.metadata });
    }
    return { engine, queries };
  }

  it('recall({quantized:true, strategy:"vector"}) keeps recall@10 >= 0.95 vs exact', async () => {
    const { engine, queries } = await seedEngine();
    try {
      let total = 0;
      for (const q of queries) {
        const queryBytes = Buffer.from(new Float32Array(q).buffer);
        const exact = await engine.mem.recall({ query: queryBytes, limit: 10, strategy: 'vector' });
        const approx = await engine.mem.recall({ query: queryBytes, limit: 10, strategy: 'vector', quantized: true });
        total += recallAtK(exact.map((r) => r.memory!.id), approx.map((r) => r.memory!.id), 10);
      }
      expect(total / queries.length).toBeGreaterThanOrEqual(0.95);
    } finally {
      engine.cleanup();
    }
  }, 30_000);
});
