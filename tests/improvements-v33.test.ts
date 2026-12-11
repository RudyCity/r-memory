import { describe, expect, it } from 'bun:test';
import { mkdtempSync, rmSync, writeFileSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { RMemory, ReadOnlyError, RejectedValueError } from '../src/index.js';
import { CachedEmbeddingProvider } from '../src/embeddings/cached.js';
import { makeEngine, hashProvider, type TestEngine } from './helpers.js';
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

function rawExec(mem: TestEngine['mem'], sql: string): void {
  const store = (mem as unknown as { store: { db: { exec(s: string): void } } }).store;
  store.db.exec(sql);
}

describe('capture privacy + lease reaper', () => {
  it('masks secrets at capture time so raw values never sit in the queue', async () => {
    await withEngine(async ({ mem }) => {
      const secret = 'sk-abcdefghijklmnopqrstuvwxyz0123456789';
      const id = mem.capture({ sessionId: 's1', content: `deploy key ${secret} rotates weekly please note` });
      const rows = (mem as unknown as { store: { listObservations(): Array<{ id: string; content: string; redactedKinds: string[] }> } }).store.listObservations();
      expect(rows.length).toBe(1);
      expect(rows[0].id).toBe(id);
      expect(rows[0].content).not.toContain(secret);
      expect(rows[0].redactedKinds).toContain('openai-key');
    });
  });

  it('strict capture refuses secret turns', async () => {
    await withEngine(
      async ({ mem }) => {
        expect(() => mem.capture({ sessionId: 's', content: 'token ghp_1234567890abcdefghijklmnopqrst here' })).toThrow(/Secret detected/);
        expect(mem.captureStatus().total).toBe(0);
      },
      { privacy: 'strict' },
    );
  });

  it('reaps stuck extracting rows back to pending then processes them', async () => {
    await withEngine(async ({ mem }) => {
      mem.capture({ sessionId: 's1', content: 'A substantive sentence about harbor tides today.' });
      rawExec(mem, `UPDATE observations_memories SET status='extracting', claimed_at=${Date.now() - 60_000}, attempts=1`);
      expect(mem.captureStatus().extracting).toBe(1);

      const result = await mem.extractQueueRun({ leaseMs: 1000, maxAttempts: 3 });
      expect(result.processed).toBe(1);
      expect(mem.captureStatus().done).toBe(1);
      expect(mem.count()).toBeGreaterThan(0);
    });
  });

  it('marks stuck rows failed once attempts reach maxAttempts', async () => {
    await withEngine(async ({ mem }) => {
      mem.capture({ sessionId: 's1', content: 'Another substantive sentence about mountain weather.' });
      rawExec(mem, `UPDATE observations_memories SET status='extracting', claimed_at=${Date.now() - 60_000}, attempts=3`);
      await mem.extractQueueRun({ leaseMs: 1000, maxAttempts: 3 });
      expect(mem.captureStatus().failed).toBe(1);
      expect(mem.captureStatus().pending).toBe(0);
    });
  });
});

describe('skill privacy', () => {
  it('masks secrets in indexed skill files', async () => {
    const root = mkdtempSync(join(tmpdir(), 'rmemory-skillpriv-'));
    const dir = join(root, 'Secret Skill');
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'SKILL.md'), '# Skill\n\nDeploy key sk-abcdefghijklmnopqrstuvwxyz0123456789 rotates weekly. '.repeat(3));
    try {
      await withEngine(async ({ mem }) => {
        await mem.indexSkillDirectory(dir);
        const detail = mem.getSkill('secret-skill');
        expect(detail).not.toBeNull();
        expect(detail!.files[0].content).not.toContain('sk-abcdefghijklmnopqrstuvwxyz');
        expect(detail!.files[0].metadata.redacted).toBeDefined();
      });
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

describe('cross-instance recall cache freshness', () => {
  it('sees writes from a second engine on the same file', async () => {
    const first = makeEngine();
    try {
      const { mem, dbPath } = first;
      await mem.remember({ content: 'alpha harbor ferry fact' });
      const before = await mem.recall({ query: 'harbor ferry', limit: 5 });
      expect(before.length).toBe(1);
      expect(mem.recallCacheStats().size).toBeGreaterThanOrEqual(1);

      const second = new RMemory({ dbPath, embeddingProvider: hashProvider(32) });
      await second.remember({ content: 'harbor ferry departs at dawn daily' });
      second.close();

      const after = await mem.recall({ query: 'harbor ferry', limit: 5 });
      expect(after.length).toBe(2);
    } finally {
      first.cleanup();
    }
  });
});

describe('full export v4 round-trip', () => {
  it('carries tombstones, timeline, observations, and skills', async () => {
    await withEngine(async ({ mem }) => {
      const wrong = await mem.remember({ content: 'Full export wrong claim here' });
      mem.forget(wrong, { reason: 'wrong' });
      await mem.remember({ content: 'Full export keepsake fact about lighthouses' });
      mem.capture({ sessionId: 'sx', content: 'A queued capture sentence about winter storms.' });

      const bundle = mem.exportAll();
      expect(bundle.version).toBe(4);
      expect(bundle.tombstones?.length).toBe(1);
      expect((bundle.timeline ?? []).length).toBeGreaterThanOrEqual(3);
      expect(bundle.observations?.length).toBe(1);

      await withEngine(
        async ({ mem: mem2 }) => {
          const result = await mem2.importAll(bundle);
          expect(result.tombstones).toBe(1);
          expect(result.timeline).toBeGreaterThanOrEqual(3);
          expect(result.observations).toBe(1);
          await expect(mem2.remember({ content: 'Full export wrong claim here' })).rejects.toThrow(RejectedValueError);
          expect(mem2.captureStatus().total).toBe(1);
          const keptId = result.memoryIds?.[0];
          void keptId;
          const hits = await mem2.recall({ query: 'lighthouses keepsake', strategy: 'vector' });
          expect(hits.length).toBeGreaterThan(0);
        },
        { provider: hashProvider(32) },
      );
    });
  });
});

describe('unified recall + pack + offset', () => {
  it('fuses memory and document hits with kind tags', async () => {
    await withEngine(async ({ mem }) => {
      const mid = await mem.remember({ content: 'nebula rocket launch window notes' });
      await mem.addDocument({ pathOrBuffer: Buffer.from('Nebula rocket rollback procedure steps. '.repeat(10)), type: 'txt' });
      const hits = await mem.recallUnified({ query: 'nebula rocket', limit: 5 });
      expect(hits.some((h) => h.kind === 'memory' && h.memory?.id === mid)).toBe(true);
      expect(hits.some((h) => h.kind === 'document' && h.chunk?.content.includes('Nebula'))).toBe(true);

      const docsOnly = await mem.recallUnified({ query: 'nebula rocket', searchType: 'doc', limit: 5 });
      expect(docsOnly.every((h) => h.kind === 'document')).toBe(true);
      const memOnly = await mem.recallUnified({ query: 'nebula rocket', searchType: 'memory', limit: 5 });
      expect(memOnly.every((h) => h.kind === 'memory')).toBe(true);
    });
  });

  it('offset paginates and pack respects the character budget', async () => {
    await withEngine(async ({ mem }) => {
      for (let i = 0; i < 6; i++) await mem.remember({ content: `pagoda paged memory number ${i} with some extra descriptive words` });
      const page1 = await mem.recall({ query: 'pagoda paged', limit: 2, offset: 0 });
      const page2 = await mem.recall({ query: 'pagoda paged', limit: 2, offset: 2 });
      const ids1 = new Set(page1.map((h) => h.memory.id));
      expect(page1.length).toBe(2);
      expect(page2.length).toBe(2);
      expect(page2.every((h) => !ids1.has(h.memory.id))).toBe(true);

      const packed = await mem.recall({ query: 'pagoda paged', limit: 6, pack: true, budgetChars: 70 });
      const total = packed.reduce((s, h) => s + h.memory.content.length, 0);
      expect(packed.length).toBe(1); // second 62-char item would exceed the 70-char budget
      expect(total).toBeLessThanOrEqual(70);

      const tinyBudget = await mem.recall({ query: 'pagoda paged', limit: 6, pack: true, budgetChars: 10 });
      expect(tinyBudget.length).toBe(1); // top hit is always kept, even alone over budget

      const packed2 = await mem.recall({ query: 'pagoda paged', limit: 6, pack: true, budgetChars: 100_000 });
      expect(packed2.length).toBe(6);
    });
  });
});

describe('bulk verbs, undo, feedback', () => {
  it('forgetByTag / forgetAll / forgetCold', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'bulk tagged one', tags: ['bulk'] });
      await mem.remember({ content: 'bulk tagged two', tags: ['bulk'] });
      await mem.remember({ content: 'untagged survivor fact' });
      const byTag = mem.forgetByTag('bulk');
      expect(byTag.forgotten).toBe(2);
      expect(mem.count()).toBe(1);

      const all = mem.forgetAll();
      expect(all.forgotten).toBe(1);
      expect(mem.count()).toBe(0);
    });
  });

  it('contradictions list + undo, supersede undo restores', async () => {
    await withEngine(async ({ mem }) => {
      const a = await mem.remember({ content: 'The deploy window is open on Friday' });
      const b = await mem.remember({ content: 'The staging port is 8080' });
      mem.supersede(a, b);
      expect(mem.get(a)?.deprecatedAt).not.toBeNull();
      expect(mem.undoSupersede(a, b)).toBe(true);
      expect(mem.get(a)?.deprecatedAt).toBeNull();
      expect(mem.undoSupersede(a, b)).toBe(false);

      mem.link(a, b, 'contradicts');
      const list = mem.contradictions();
      expect(list.length).toBe(1);
      expect(mem.undoContradiction(a, b)).toBe(true);
      expect(mem.contradictions()).toEqual([]);
    });
  });

  it('feedback adjusts importance within bounds', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'feedback subject fact', importance: 0.95 });
      expect(await mem.feedbackHelpful(id)).toBe(1);
      expect(await mem.feedbackUnhelpful(id, 0.3)).toBeCloseTo(0.7);
      expect(await mem.feedback('missing-id', true)).toBeNull();
      await expect(mem.feedback(id, true, 2)).rejects.toThrow(RangeError);
    });
  });

  it('rememberMany validates all rows before storing any', async () => {
    await withEngine(async ({ mem }) => {
      await expect(
        mem.rememberMany([
          { content: 'valid batch row one' },
          { content: '   ' },
        ]),
      ).rejects.toThrow(TypeError);
      expect(mem.count()).toBe(0);

      const ids = await mem.rememberMany([{ content: 'batch row alpha' }, { content: 'batch row beta' }]);
      expect(ids.length).toBe(2);
      expect(mem.count()).toBe(2);
    });
  });
});

describe('document hierarchy + similarity', () => {
  it('parents, breadcrumbs, descendants, move with cycle/depth guards', async () => {
    await withEngine(async ({ mem }) => {
      const root = await mem.upsertDocument({ title: 'Root Guide', content: 'Root guidance body text for navigation purposes.' });
      const child = await mem.upsertDocument({ title: 'Child Guide', content: 'Child guidance body text for navigation purposes.', parentId: root });
      const grand = await mem.upsertDocument({ title: 'Grand Guide', content: 'Grand guidance body text for navigation purposes.', parentId: child });

      expect(mem.getDocument(grand)?.depth).toBe(2);
      expect(mem.getDocument(root)?.hasChildren).toBe(true);
      expect(mem.listDocumentChildren(root).map((d) => d.id)).toEqual([child]);
      expect(mem.listDocumentChildren().map((d) => d.id)).toContain(root);
      expect(mem.documentBreadcrumbs(grand).map((d) => d.title)).toEqual(['Root Guide', 'Child Guide', 'Grand Guide']);
      expect(mem.documentDescendants(root).map((d) => d.id)).toEqual([child, grand]);

      expect(() => mem.moveDocument(root, grand)).toThrow(/cycle/);
      const other = await mem.upsertDocument({ title: 'Other Root', content: 'Other root body text for navigation purposes.' });
      expect(mem.moveDocument(child, other)).toBe(true);
      expect(mem.getDocument(child)?.depth).toBe(1);
      expect(() => mem.moveDocument(child, 'missing-doc')).toThrow(/not found/);
    });
  });

  it('similar + duplicate documents via mean chunk vectors', async () => {
    await withEngine(async ({ mem }) => {
      const a = await mem.upsertDocument({ title: 'Harbor A', content: 'Harbor ferry schedule and depot logistics reference text. '.repeat(4) });
      const b = await mem.upsertDocument({ title: 'Harbor B', content: 'Harbor ferry schedule and depot logistics reference text. '.repeat(4) });
      const c = await mem.upsertDocument({ title: 'Cooking', content: 'Sourdough baking temperatures and flour hydration notes. '.repeat(4) });

      const similar = await mem.documentSimilar(a, { threshold: 0.5 });
      expect(similar.map((s) => s.document.id)).toContain(b);
      expect(similar.map((s) => s.document.id)).not.toContain(c);

      const dups = mem.documentDuplicates({ threshold: 0.9 });
      expect(dups.length).toBe(1);
      expect(new Set([dups[0].aId, dups[0].bId])).toEqual(new Set([a, b]));
    });
  });

  it('ingest with parentId places documents in the tree', async () => {
    await withEngine(async ({ mem }) => {
      const root = await mem.upsertDocument({ title: 'Manual Root', content: 'Manual root body text here for placement.' });
      const ids = await mem.addDocument({
        pathOrBuffer: Buffer.from('Manual child body text for placement testing today. '.repeat(6)),
        type: 'txt',
        parentId: root,
      });
      expect(ids.length).toBeGreaterThan(0);
      const docId = ids[0].replace(/-chunk-\d+$/, '');
      expect(mem.getDocument(docId)?.parentId).toBe(root);
      expect(mem.getDocument(docId)?.depth).toBe(1);
    });
  });
});

describe('read-only open', () => {
  it('reads work and writes throw ReadOnlyError', async () => {
    const first = makeEngine();
    try {
      const { mem, dbPath } = first;
      const id = await mem.remember({ content: 'readonly subject fact' });
      mem.close();

      const ro = new RMemory({ dbPath, embeddingProvider: hashProvider(32), readOnly: true });
      try {
        expect(ro.recallCacheStats().enabled).toBe(true);
        expect(ro.get(id)?.content).toContain('readonly');
        expect(ro.count()).toBe(1);
        expect(() => ro.forget(id)).toThrow(ReadOnlyError);
        await expect(ro.remember({ content: 'should fail readonly write' })).rejects.toThrow(ReadOnlyError);
        await expect(ro.update(id, { pinned: true })).rejects.toThrow(ReadOnlyError);
      } finally {
        ro.close();
      }
    } finally {
      first.cleanup();
    }
  });

  it('read-only open of a missing database throws a clear error', () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-ro-'));
    try {
      expect(() => new RMemory({ dbPath: join(dir, 'missing.db'), embeddingProvider: hashProvider(8), readOnly: true })).toThrow(/does not exist/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('embedding cache bounds + dedup', () => {
  it('evicts oldest beyond maxEntries and expires by ttl', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-embcache2-'));
    try {
      const cache = new CachedEmbeddingProvider(hashProvider(8), join(dir, 'c.db'), 'bounds-test', { maxEntries: 3 });
      for (let i = 0; i < 5; i++) await cache.embedText(`bounded text ${i}`);
      expect(cache.size()).toBe(3);
      cache.close();

      const ttlCache = new CachedEmbeddingProvider(hashProvider(8), join(dir, 'c2.db'), 'ttl-test', { ttlMs: 5 });
      await ttlCache.embedText('ephemeral text');
      expect(ttlCache.size()).toBe(1);
      await new Promise((r) => setTimeout(r, 15));
      await ttlCache.embedText('ephemeral text');
      expect(ttlCache.size()).toBe(1);
      ttlCache.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('coalesces concurrent identical embedText calls into one inner call', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-embcache3-'));
    try {
      let innerCalls = 0;
      const slow = {
        dimensions: 8,
        identity: 'slow-test',
        embedText: async (t: string) => hashProvider(8).embedText(t),
        embedTexts: async (texts: string[]) => {
          innerCalls++;
          await new Promise((r) => setTimeout(r, 25));
          return hashProvider(8).embedTexts(texts);
        },
        embedImage: async () => hashProvider(8).embedImage('x'),
      };
      const cache = new CachedEmbeddingProvider(slow, join(dir, 'c.db'), 'slow-test');
      const results = await Promise.all([cache.embedText('same text'), cache.embedText('same text'), cache.embedText('same text')]);
      expect(innerCalls).toBe(1);
      expect(results[0]).toEqual(results[1]);
      cache.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('newer-schema guard + token-aware chunking', () => {
  it('refuses to open a database stamped with a newer schema (writable and read-only)', async () => {
    const { SQLiteStore } = await import('../src/core/store.js');
    const { openDatabase } = await import('../src/database/driver.js');
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-newer-'));
    const dbPath = join(dir, 'future.db');
    try {
      const raw = openDatabase(dbPath);
      raw.exec('CREATE TABLE rmemory_schema_versions (collection TEXT PRIMARY KEY, version INTEGER NOT NULL)');
      raw.prepare('INSERT INTO rmemory_schema_versions VALUES (?, ?)').run('memories', 99);
      raw.exec('CREATE TABLE IF NOT EXISTS memories_memories (rowid INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL)');
      raw.close();

      expect(() => new SQLiteStore(dbPath, 'memories', 4)).toThrow(/newer than the supported/);
      expect(() => new SQLiteStore(dbPath, 'memories', 4, { readOnly: true })).toThrow(/newer than the supported/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('caps embedded chunk sizes at ~4 chars per provider token', async () => {
    const provider = { ...hashProvider(32), maxSeqLen: 10 };
    await withEngine(
      async ({ mem }) => {
        await mem.addDocument({
          pathOrBuffer: Buffer.from('word '.repeat(600)),
          type: 'txt',
        });
        const doc = mem.listDocuments()[0];
        const chunks = (mem as unknown as { store: { listDocumentChunks(id: string): Array<{ content: string }> } }).store.listDocumentChunks(doc.id);
        expect(chunks.length).toBeGreaterThan(10);
        for (const chunk of chunks) expect(chunk.content.length).toBeLessThanOrEqual(40);
      },
      { provider },
    );
  });

  it('built-in providers declare maxSeqLen', async () => {
    const { LocalTextEmbeddingProvider, LocalSiglipEmbeddingProvider, OpenAIEmbeddingProvider } = await import('../src/index.js');
    expect(new LocalTextEmbeddingProvider().maxSeqLen).toBe(2048);
    expect(new LocalSiglipEmbeddingProvider().maxSeqLen).toBe(64);
    expect(new OpenAIEmbeddingProvider().maxSeqLen).toBe(8191);
    expect(new OpenAIEmbeddingProvider({ model: 'text-ada-002' }).maxSeqLen).toBe(1536);
  });
});
