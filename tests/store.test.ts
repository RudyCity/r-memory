import { afterEach, describe, expect, it } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import * as sqliteVec from 'sqlite-vec';
import { SQLiteStore, type MemoryInsert } from '../src/core/store.js';
import { cosineDistance } from '../src/core/scoring.js';
import { openDatabase } from '../src/database/driver.js';

const dirs: string[] = [];
function tempDb(): string {
  const dir = mkdtempSync(join(tmpdir(), 'rmemory-store-'));
  dirs.push(dir);
  return join(dir, 'test.db');
}
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function row(id: string, embedding: number[], extra: Partial<MemoryInsert> = {}): MemoryInsert {
  return { id, content: `content-${id}`, embedding, metadata: {}, ...extra };
}

/** Native vec0 fixtures need extension loading, which some bun:sqlite
 * builds lack (macOS CI: "does not support dynamic extension loading").
 * Returns false when the fixture cannot be created on this platform. */
function vecLoadable(raw: ReturnType<typeof openDatabase>): boolean {
  try {
    raw.loadExtension(sqliteVec.getLoadablePath());
    return true;
  } catch {
    return false;
  }
}

describe('SQLiteStore hardening', () => {
  it('updates stable ID, vector, metadata, tags and FTS without duplicate memory', () => {
    const store = new SQLiteStore(tempDb(), 'memories', 4);
    try {
      store.insertMemory(row('a', [1, 0, 0, 0], { content: 'first version', metadata: { v: 1 }, tags: ['old'] }));
      store.insertMemory(row('a', [0, 1, 0, 0], { content: 'second version', metadata: { v: 2 }, tags: ['new'] }));
      expect(store.countMemories({})).toBe(1);
      const memory = store.getMemory('a', { withEmbedding: true });
      expect(memory?.content).toBe('second version');
      expect(memory?.metadata).toEqual({ v: 2 });
      expect(memory?.tags).toEqual(['new']);
      expect(memory?.embedding).toEqual([0, 1, 0, 0]);
      expect(store.queryVector([0, 1, 0, 0], 5, {})[0].memory.id).toBe('a');
      expect(store.queryLexical('second', 5, {})[0]?.memory.id).toBe('a');
      expect(store.queryLexical('first', 5, {})).toEqual([]);
    } finally {
      store.close();
    }
  });

  it('rejects hostile collection names and invalid embedding dimensions', () => {
    expect(() => new SQLiteStore(tempDb(), 'bad-name', 4)).toThrow(TypeError);
    expect(() => new SQLiteStore(tempDb(), 'x; DROP TABLE y', 4)).toThrow(TypeError);
    expect(() => new SQLiteStore(tempDb(), 'ok', 0)).toThrow(RangeError);
    expect(() => new SQLiteStore(tempDb(), 'ok', 8193)).toThrow(RangeError);
    expect(() => new SQLiteStore(tempDb(), 'ok', 1.5)).toThrow(RangeError);
  });

  it('binds metadata query paths and rejects hostile keys and values everywhere', () => {
    const store = new SQLiteStore(tempDb(), 'memories', 4);
    try {
      store.insertMemory(row('a', [1, 0, 0, 0], { metadata: { session: 's1' } }));
      const hostile = { 'x) OR 1=1 --': 'y' };
      expect(() => store.queryVector([1, 0, 0, 0], 5, { filter: hostile })).toThrow(TypeError);
      expect(() => store.queryLexical('content', 5, { filter: hostile })).toThrow(TypeError);
      expect(() => store.listMemories({ filter: hostile })).toThrow(TypeError);
      expect(() => store.countMemories({ filter: hostile })).toThrow(TypeError);
      expect(() => store.queryVector([1, 0, 0, 0], 5, { filter: { nested: { deep: true } } })).toThrow(TypeError);
      expect(store.queryVector([1, 0, 0, 0], 5, { filter: { session: 's1' } })[0].memory.id).toBe('a');
      expect(store.queryVector([1, 0, 0, 0], 5, { filter: { session: "s1' OR '1'='1" } })).toEqual([]);
    } finally {
      store.close();
    }
  });

  it('lexical search tokenizes hostile input instead of injecting FTS syntax', () => {
    const store = new SQLiteStore(tempDb(), 'memories', 4);
    try {
      store.insertMemory(row('a', [1, 0, 0, 0], { content: 'hello world memory' }));
      expect(() => store.queryLexical('x" OR *; DROP TABLE memories_memories; --', 5, {})).not.toThrow();
      expect(store.countMemories({})).toBe(1);
    } finally {
      store.close();
    }
  });

  it('rejects invalid vectors without corrupting the DB and insertMemories is atomic', () => {
    const store = new SQLiteStore(tempDb(), 'memories', 4);
    try {
      expect(() => store.insertMemory(row('bad', [1, Number.NaN, 0, 0]))).toThrow(RangeError);
      expect(() => store.insertMemory(row('bad', [1, 0]))).toThrow(RangeError);
      expect(store.countMemories({})).toBe(0);
      expect(() =>
        store.insertMemories([row('good', [1, 0, 0, 0]), row('bad', [1, 0])]),
      ).toThrow(RangeError);
      expect(store.countMemories({})).toBe(0);
    } finally {
      store.close();
    }
  });

  it('rolls back an upsert when writing its vec row fails', () => {
    const store = new SQLiteStore(tempDb(), 'rollback', 4);
    try {
      if (!store.getIsVectorExtensionLoaded()) return;
      (store as unknown as { db: { exec(sql: string): void } }).db.exec('DROP TABLE vec_memories_rollback');
      expect(() => store.insertMemory(row('a', [1, 0, 0, 0]))).toThrow();
      expect(store.countMemories({})).toBe(0);
    } finally {
      store.close();
    }
  });

  it('supports 80 repeated upserts with stable ID and latest revision', () => {
    const store = new SQLiteStore(tempDb(), 'memories', 4);
    try {
      for (let i = 0; i < 80; i++) {
        store.insertMemory(row('same', [1, 0, 0, 0], { content: `revision-${i}` }));
      }
      expect(store.countMemories({})).toBe(1);
      expect(store.getMemory('same')?.content).toBe('revision-79');
    } finally {
      store.close();
    }
  });

  it('filtered vector query finds matches beyond the top-k window', () => {
    const store = new SQLiteStore(tempDb(), 'memories', 4);
    try {
      for (let i = 0; i < 10; i++) {
        store.insertMemory(row(`m${i}`, [1, i * 0.01, 0, 0], { metadata: { kind: i < 8 ? 'common' : 'rare' } }));
      }
      const hits = store.queryVector([1, 0, 0, 0], 2, { filter: { kind: 'rare' } });
      expect(hits.map((h) => h.memory.id).sort()).toEqual(['m8', 'm9']);
    } finally {
      store.close();
    }
  });

  it('native vec distances are cosine, matching the fallback exactly', () => {
    const pathNative = tempDb();
    const pathFallback = tempDb();
    const native = new SQLiteStore(pathNative, 'memories', 4);
    const fallback = new SQLiteStore(pathFallback, 'memories', 4, { disableNativeVector: true });
    try {
      const rows = [
        row('a', [2, 0, 0, 0]),
        row('b', [0, 3, 0, 0]),
        row('c', [1, 1, 0, 0]),
      ];
      native.insertMemories(rows);
      fallback.insertMemories(rows);
      const query = [1, 0.2, 0, 0];
      const nativeHits = native.queryVector(query, 3, {});
      const fallbackHits = fallback.queryVector(query, 3, {});
      expect(fallbackHits.map((h) => h.memory.id)).toEqual(nativeHits.map((h) => h.memory.id));
      for (let i = 0; i < 3; i++) {
        expect(Math.abs(nativeHits[i].distance - fallbackHits[i].distance)).toBeLessThan(1e-6);
      }
      // Independently computed cosine distance for the top hit.
      const top = nativeHits[0];
      const expected = cosineDistance(query, top.memory.id === 'a' ? [2, 0, 0, 0] : top.memory.id === 'b' ? [0, 3, 0, 0] : [1, 1, 0, 0]);
      expect(Math.abs(top.distance - expected)).toBeLessThan(1e-6);
    } finally {
      native.close();
      fallback.close();
    }
  });

  it('fallback mode without sqlite-vec ranks cosine and supports cache', () => {
    const store = new SQLiteStore(tempDb(), 'memories', 4, { disableNativeVector: true });
    try {
      expect(store.getIsVectorExtensionLoaded()).toBe(false);
      store.insertMemories([row('a', [1, 0, 0, 0]), row('b', [0, 1, 0, 0])]);
      expect(store.queryVector([0.9, 0.1, 0, 0], 2, {})[0].memory.id).toBe('a');
      store.setCache('hello', 'world', [1, 0, 0, 0], 3600);
      expect(store.getCache([1, 0, 0, 0], 0.05)).toBe('world');
    } finally {
      store.close();
    }
  });

  it('cache lookup skips an expired nearest neighbour and reaps expired rows', () => {
    const store = new SQLiteStore(tempDb(), 'memories', 4);
    try {
      store.setCache('near expired', 'near-response', [1, 0, 0, 0], 0);
      store.setCache('far fresh', 'far-response', [0.9, 0.4359, 0, 0], 3600);
      expect(store.getCache([1, 0, 0, 0], 0.2)).toBe('far-response');
      // The expired row was reaped during lookup.
      expect(store.deleteExpiredCache()).toBe(0);
    } finally {
      store.close();
    }
  });

  it('updates semantic cache value and vector for the same query', () => {
    const store = new SQLiteStore(tempDb(), 'memories', 4);
    try {
      store.setCache('q', 'first', [1, 0, 0, 0], 3600);
      store.setCache('q', 'second', [0, 1, 0, 0], 3600);
      expect(store.getCache([0, 1, 0, 0], 0.01)).toBe('second');
      expect(store.getCache([1, 0, 0, 0], 0.01)).toBeNull();
    } finally {
      store.close();
    }
  });

  it('getAllWithEmbeddings returns embeddings in one filtered pass', () => {
    const store = new SQLiteStore(tempDb(), 'memories', 4);
    try {
      store.insertMemories([
        row('a', [1, 0, 0, 0], { metadata: { session: 'keep' } }),
        row('b', [0, 1, 0, 0], { metadata: { session: 'drop' } }),
      ]);
      const all = store.getAllWithEmbeddings({ session: 'keep' });
      expect(all.length).toBe(1);
      expect(all[0].id).toBe('a');
      expect(all[0].embedding).toEqual([1, 0, 0, 0]);
    } finally {
      store.close();
    }
  });

  it('refuses to reopen a collection with different dimensions', () => {
    const path = tempDb();
    const first = new SQLiteStore(path, 'memories', 4);
    const loaded = first.getIsVectorExtensionLoaded();
    first.insertMemory(row('a', [1, 0, 0, 0]));
    first.close();
    if (!loaded) return; // dimension guard exists on the native vec path
    expect(() => new SQLiteStore(path, 'memories', 8)).toThrow(/refusing to reopen with 8 dimensions/);
  });
});

describe('schema migration', () => {
  it('migrates a pre-v2 vec-only database, recovering embeddings into BLOBs', () => {
    const path = tempDb();
    const raw = openDatabase(path);
    if (!vecLoadable(raw)) {
      raw.close();
      return;
    }
    raw.exec(`
      CREATE TABLE memories_xk (rowid INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, content TEXT NOT NULL, metadata TEXT NOT NULL, created_at INTEGER NOT NULL);
      CREATE VIRTUAL TABLE vec_memories_xk USING vec0(rowid INTEGER PRIMARY KEY, embedding float[4]);
    `);
    raw.prepare('INSERT INTO memories_xk (rowid, id, content, metadata, created_at) VALUES (?, ?, ?, ?, ?)').run(1, 'legacy-1', 'legacy fallback memory', '{"session":"old"}', 1700000000000);
    raw.prepare('INSERT INTO vec_memories_xk (rowid, embedding) VALUES (?, ?)').run(1n, new Uint8Array(new Float32Array([1, 0, 0, 0]).buffer));
    raw.close();

    const store = new SQLiteStore(path, 'xk', 4);
    try {
      const memory = store.getMemory('legacy-1', { withEmbedding: true });
      expect(memory?.content).toBe('legacy fallback memory');
      expect(memory?.embedding).toEqual([1, 0, 0, 0]);
      expect(store.queryVector([1, 0, 0, 0], 5, {})[0]?.memory.id).toBe('legacy-1');
    } finally {
      store.close();
    }
  });

  it('migrates v2 document rows into documents/chunks and backfills tags/types', () => {
    const path = tempDb();
    const raw = openDatabase(path);
    if (!vecLoadable(raw)) {
      raw.close();
      return;
    }
    raw.exec(`
      CREATE TABLE rmemory_schema_versions (collection TEXT PRIMARY KEY, version INTEGER NOT NULL);
      INSERT INTO rmemory_schema_versions VALUES ('xd', 2);
      CREATE TABLE memories_xd (rowid INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, content TEXT NOT NULL, metadata TEXT NOT NULL, embedding BLOB, created_at INTEGER NOT NULL);
      CREATE VIRTUAL TABLE vec_memories_xd USING vec0(rowid INTEGER PRIMARY KEY, embedding float[4] distance_metric=cosine);
    `);
    const blob = (v: number[]): Uint8Array => new Uint8Array(new Float32Array(v).buffer);
    const insert = raw.prepare('INSERT INTO memories_xd (rowid, id, content, metadata, embedding, created_at) VALUES (?, ?, ?, ?, ?, ?)');
    insert.run(1, 'doc1-parent-0', 'PARENT CONTENT full context here', '{"_isParent":true,"_documentId":"doc1"}', blob([0, 0, 0, 0]), 1000);
    insert.run(2, 'doc1-child-0-0', 'child needle text', '{"_documentId":"doc1","_parentId":"doc1-parent-0"}', blob([0, 1, 0, 0]), 1000);
    insert.run(3, 'keep-1', 'ordinary memory stays', '{"tags":["keep"],"memoryType":"decision"}', blob([0, 0, 1, 0]), 2000);
    const insertVec = raw.prepare('INSERT INTO vec_memories_xd (rowid, embedding) VALUES (?, ?)');
    insertVec.run(2n, blob([0, 1, 0, 0]));
    insertVec.run(3n, blob([0, 0, 1, 0]));
    raw.close();

    const store = new SQLiteStore(path, 'xd', 4);
    try {
      expect(store.countMemories({})).toBe(1);
      const keep = store.getMemory('keep-1');
      expect(keep?.memoryType).toBe('decision');
      expect(keep?.tags).toEqual(['keep']);
      const doc = store.getDocument('doc1');
      expect(doc).not.toBeNull();
      const chunks = store.listDocumentChunks('doc1');
      expect(chunks.length).toBe(2);
      const child = chunks.find((c) => c.id === 'doc1-child-0-0');
      expect(child?.parentId).toBe('doc1-parent-0');
      expect(child?.isParent).toBe(false);
      expect(chunks.find((c) => c.id === 'doc1-parent-0')?.isParent).toBe(true);
    } finally {
      store.close();
    }
  });
});
