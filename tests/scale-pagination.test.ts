import { describe, it, expect } from 'vitest';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { SQLiteStore } from '../src/core/store.js';
import type { ListOrder } from '../src/index.js';
import { hashEmbed, makeEngine } from './helpers.js';

/**
 * Workstream 1 equivalence: cursor (keyset) pagination and streaming
 * iterators must produce exactly the same sequences as the legacy
 * offset-based list/getAll paths, across orders and filters.
 */

const DIMS = 32;
const TYPES = ['fact', 'note', 'event', 'preference'] as const;

/** 250 rows, same-ms triples (rowid tie-break), mixed type/tags/importance/pinned. */
function seedStore() {
  const dir = mkdtempSync(join(tmpdir(), 'rmemory-scale-'));
  const dbPath = join(dir, 'test.db');
  const store = new SQLiteStore(dbPath, 'memories', DIMS);
  const rows = [];
  for (let i = 0; i < 250; i++) {
    const content = `seed memory ${i} topic${i % 9}`;
    rows.push({
      id: `mem-${i}`,
      content,
      embedding: hashEmbed(content, DIMS),
      metadata: { topic: i % 9 },
      tags: [`t${i % 4}`, `common`],
      memoryType: TYPES[i % TYPES.length],
      importance: ((i * 37) % 100) / 100,
      pinned: i % 50 === 0,
      createdAt: 1_700_000_000_000 + Math.floor(i / 3) * 1000,
      updatedAt: 1_700_000_000_000 + Math.floor(i / 3) * 1000,
    });
  }
  store.insertMemories(rows);
  return { store, dir, dbPath };
}

function offsetWalkIds(store: SQLiteStore, order: ListOrder, pageSize: number, extra: Record<string, unknown> = {}): string[] {
  const ids: string[] = [];
  for (let offset = 0; ; offset += pageSize) {
    const page = store.listMemories({ ...extra, order, limit: pageSize, offset } as never);
    ids.push(...page.map((m) => m.id));
    if (page.length < pageSize) return ids;
  }
}

function cursorWalkIds(store: SQLiteStore, order: ListOrder, pageSize: number, extra: Record<string, unknown> = {}): string[] {
  const ids: string[] = [];
  let cursor: string | null = null;
  for (;;) {
    const page = store.listPageMemories({ ...extra, order } as never, { cursor, limit: pageSize });
    ids.push(...page.items.map((m) => m.id));
    if (!page.hasMore) {
      expect(page.nextCursor).toBeNull();
      return ids;
    }
    expect(page.nextCursor).toBeTruthy();
    cursor = page.nextCursor;
  }
}

describe('cursor pagination equivalence (store)', () => {
  it('matches offset walk for recent/oldest/importance at odd page sizes', () => {
    const { store, dir } = seedStore();
    try {
      for (const order of ['recent', 'oldest', 'importance'] as ListOrder[]) {
        for (const pageSize of [1, 37, 250]) {
          expect(cursorWalkIds(store, order, pageSize)).toEqual(offsetWalkIds(store, order, pageSize));
        }
      }
    } finally {
      store.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('matches offset walk under type and tag filters', () => {
    const { store, dir } = seedStore();
    try {
      expect(cursorWalkIds(store, 'recent', 7, { type: 'fact' })).toEqual(
        offsetWalkIds(store, 'recent', 7, { type: 'fact' }),
      );
      expect(cursorWalkIds(store, 'oldest', 7, { tags: ['t2'] })).toEqual(
        offsetWalkIds(store, 'oldest', 7, { tags: ['t2'] }),
      );
      expect(cursorWalkIds(store, 'recent', 7, { filter: { topic: 3 } })).toEqual(
        offsetWalkIds(store, 'recent', 7, { filter: { topic: 3 } }),
      );
    } finally {
      store.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('rejects garbage and cross-order cursors', () => {
    const { store, dir } = seedStore();
    try {
      expect(() => store.listPageMemories({}, { cursor: 'not-a-cursor' })).toThrow(TypeError);
      const recent = store.listPageMemories({ order: 'recent' }, { limit: 5 });
      expect(recent.nextCursor).toBeTruthy();
      expect(() => store.listPageMemories({ order: 'oldest' }, { cursor: recent.nextCursor, limit: 5 })).toThrow(RangeError);
      expect(() => store.listPageMemories({ order: 'importance' }, { cursor: recent.nextCursor, limit: 5 })).toThrow(RangeError);
    } finally {
      store.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('empty scope yields one empty last page', () => {
    const { store, dir } = seedStore();
    try {
      const page = store.listPageMemories({ type: 'fact', filter: { topic: 999 } }, { limit: 10 });
      expect(page.items).toEqual([]);
      expect(page.hasMore).toBe(false);
      expect(page.nextCursor).toBeNull();
    } finally {
      store.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('streaming iterators (store)', () => {
  it('iterateMemories matches the full offset list, bounded batches', () => {
    const { store, dir } = seedStore();
    try {
      const streamed = [...store.iterateMemories({ order: 'recent' }, 64)].map((m) => m.id);
      expect(streamed).toEqual(offsetWalkIds(store, 'recent', 1000));
      expect([...store.iterateMemories({ type: 'note' }, 64)].map((m) => m.id)).toEqual(
        offsetWalkIds(store, 'recent', 1000, { type: 'note' }),
      );
    } finally {
      store.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('iterateWithEmbeddings batches cover the same set as getAllWithEmbeddings', () => {
    const { store, dir } = seedStore();
    try {
      const all = store.getAllWithEmbeddings();
      const batches = [...store.iterateWithEmbeddings(undefined, 64)];
      expect(batches.length).toBe(Math.ceil(all.length / 64));
      const flat = batches.flat();
      expect(new Set(flat.map((m) => m.id))).toEqual(new Set(all.map((m) => m.id)));
      expect(flat.every((m) => Array.isArray(m.embedding) && m.embedding.length === DIMS)).toBe(true);
      const byTopic = [...store.iterateWithEmbeddings({ topic: 3 }, 64)].flat();
      expect(new Set(byTopic.map((m) => m.id))).toEqual(new Set(store.getAllWithEmbeddings({ topic: 3 }).map((m) => m.id)));
    } finally {
      store.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('iterateExportEntries matches exportRows exactly', () => {
    const { store, dir } = seedStore();
    try {
      expect([...store.iterateExportEntries({ batchSize: 64 })]).toEqual(store.exportRows());
      const withEmbeddings = [...store.iterateExportEntries({ withEmbeddings: true, batchSize: 64 })];
      expect(withEmbeddings).toEqual(store.exportRows({ withEmbeddings: true }));
      expect(withEmbeddings[0].embedding).toHaveLength(DIMS);
    } finally {
      store.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('engine listPage / streaming facade', () => {
  async function seedEngine() {
    const engine = makeEngine();
    for (let i = 0; i < 60; i++) {
      await engine.mem.remember({
        id: `e-${i}`,
        content: `engine memory ${i} common`,
        tags: [i % 2 === 0 ? 'even' : 'odd', 'common'],
        memoryType: TYPES[i % TYPES.length],
        importance: ((i * 37) % 100) / 100,
        pinned: i % 50 === 0,
        createdAt: 1_700_000_000_000 + Math.floor(i / 3) * 1000,
        room: i < 10 ? 'alpha' : undefined,
      });
    }
    // Deprecate the first three via the public forget verb.
    for (const id of ['e-0', 'e-1', 'e-2']) await engine.mem.forget(id);
    return engine;
  }

  it('listPage matches list() offset walks (default + includeDeprecated + room)', async () => {
    const engine = await seedEngine();
    try {
      const viaList = engine.mem.list({ limit: 10000 }).map((m) => m.id);
      const viaCursor: string[] = [];
      let cursor: string | null = null;
      for (;;) {
        const page = engine.mem.listPage({ cursor, limit: 7 });
        viaCursor.push(...page.items.map((m) => m.id));
        if (!page.hasMore) break;
        cursor = page.nextCursor;
      }
      expect(viaCursor).toEqual(viaList);
      expect(viaCursor).not.toContain('e-0');

      const deprecated = engine.mem.list({ limit: 10000, includeDeprecated: true }).map((m) => m.id);
      const streamed: string[] = [];
      for await (const m of engine.mem.iterateMemories({ includeDeprecated: true, batchSize: 9 })) streamed.push(m.id);
      expect(streamed).toEqual(deprecated);

      expect(engine.mem.listPage({ room: 'alpha', limit: 100 }).items.map((m) => m.id))
        .toEqual(engine.mem.list({ room: 'alpha', limit: 100 }).map((m) => m.id));
    } finally {
      engine.cleanup();
    }
  });

  it('exportJSONLStream round-trips through importJSONLStream', async () => {
    const source = await seedEngine();
    const dest = makeEngine();
    try {
      const lines: string[] = [];
      for await (const line of source.mem.exportJSONLStream({ batchSize: 9 })) lines.push(line);
      expect(lines.join('')).toBe(source.mem.exportJSONL());

      async function* lineSource() {
        for (const line of lines) yield line;
      }
      const result = await dest.mem.importJSONLStream(lineSource());
      expect(result.errors).toEqual([]);
      expect(result.imported).toBe(57); // 60 seeded - 3 forgotten (active-only export)
      expect(dest.mem.count()).toBe(57);

      const third = makeEngine();
      try {
        const oneShot = await third.mem.importJSONL(lines.join(''));
        expect(oneShot).toMatchObject({ imported: 57, errors: [] });
      } finally {
        third.cleanup();
      }
    } finally {
      source.cleanup();
      dest.cleanup();
    }
  });
});
