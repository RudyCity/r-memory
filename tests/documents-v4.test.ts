import { afterEach, describe, expect, it } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { SecretDetectedError, chunkTextDetailed, splitMarkdownSections } from '../src/index.js';
import { SQLiteStore } from '../src/core/store.js';
import { makeEngine } from './helpers.js';

const dirs: string[] = [];
function tempDb(): string {
  const dir = mkdtempSync(join(tmpdir(), 'rmemory-v4-'));
  dirs.push(dir);
  return join(dir, 'test.db');
}
afterEach(() => {
  for (const dir of dirs.splice(0)) {
    try {
      rmSync(dir, { recursive: true, force: true });
    } catch {
      /* WAL handles may linger briefly on Windows */
    }
  }
});

describe('heading-aware chunking', () => {
  it('splits markdown sections at ATX headings with offsets', () => {
    const text = 'intro line\n# Alpha\nfirst body here\n## Beta\nsecond body here';
    const sections = splitMarkdownSections(text);
    expect(sections.map((s) => s.heading)).toEqual([null, 'Alpha', 'Beta']);
    expect(text.slice(sections[1].contentStart, sections[1].end)).toContain('first body here');
  });

  it('detailed chunks carry heading and exact source spans', () => {
    const text = '# Alpha\n' + 'alpha body words here. '.repeat(30) + '\n# Beta\n' + 'beta body words here. '.repeat(30);
    const chunks = chunkTextDetailed(text, 120, 20);
    expect(chunks.length).toBeGreaterThan(1);
    for (const chunk of chunks) {
      expect(text.slice(chunk.start, chunk.end)).toBe(chunk.text);
      expect(chunk.heading === 'Alpha' || chunk.heading === 'Beta').toBe(true);
    }
    expect(chunks.some((c) => c.heading === 'Beta')).toBe(true);
  });

  it('ingested chunks persist heading + offsets that slice back to chunk text', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      const markdown = '# Setup\n' + 'install the package and run init. '.repeat(20) + '\n# Usage\n' + 'call remember then recall later. '.repeat(20);
      await mem.addDocument({ pathOrBuffer: Buffer.from(markdown), type: 'txt', chunkSize: 140, chunkOverlap: 20 });
      const doc = mem.listDocuments()[0];
      expect(doc).toBeDefined();
      const chunks = await mem.searchDocuments('install package init', { limit: 3 });
      // Headings are searchable too (chunk FTS prepends the heading).
      expect(chunks.length).toBeGreaterThan(0);
      const storedChunks = (mem as unknown as { store: SQLiteStore }).store.listDocumentChunks(doc.id);
      expect(storedChunks.length).toBeGreaterThan(1);
      for (const chunk of storedChunks) {
        expect(chunk.heading === 'Setup' || chunk.heading === 'Usage').toBe(true);
        expect(chunk.charStart).not.toBeNull();
        expect(doc.content.slice(chunk.charStart!, chunk.charEnd!)).toBe(chunk.content);
      }
    } finally {
      cleanup();
    }
  });
});

describe('document privacy', () => {
  it('masks secrets in documents by default and records redactions', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      const secret = 'sk-abcdefghijklmnopqrstuvwxyz0123456789';
      await mem.addDocument({
        pathOrBuffer: Buffer.from(`Release notes. Deploy key ${secret} must rotate weekly. `.repeat(6)),
        type: 'txt',
      });
      const doc = mem.listDocuments()[0];
      expect(doc.content).not.toContain(secret);
      expect(doc.content).toContain('[REDACTED:openai-key]');
      const redacted = doc.metadata.redacted as { kinds: string[] } | undefined;
      expect(redacted?.kinds).toContain('openai-key');
      const hits = await mem.searchDocuments('rotate weekly deploy');
      for (const hit of hits) expect(hit.chunk.content).not.toContain(secret);
    } finally {
      cleanup();
    }
  });

  it('strict privacy refuses secret documents before storing anything', async () => {
    const { mem, cleanup } = makeEngine({ privacy: 'strict' });
    try {
      await expect(
        mem.addDocument({
          pathOrBuffer: Buffer.from('token ghp_1234567890abcdefghijklmnopqrst in notes'),
          type: 'txt',
        }),
      ).rejects.toThrow(SecretDetectedError);
      expect(mem.listDocuments()).toEqual([]);
    } finally {
      cleanup();
    }
  });
});

describe('FTS over tags and type', () => {
  it('keyword search finds memories by tag word and by type word', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      const tagged = await mem.remember({ content: 'alpha beta gamma', tags: ['redtag'] });
      const decided = await mem.remember({ content: 'delta epsilon zeta', type: 'decision' });
      await mem.remember({ content: 'unrelated plain note' });

      const byTag = await mem.search('redtag');
      expect(byTag.some((h) => h.memory.id === tagged)).toBe(true);

      const byType = await mem.search('decision');
      expect(byType.some((h) => h.memory.id === decided)).toBe(true);
    } finally {
      cleanup();
    }
  });

  it('tag rename and delete keep the FTS tags in sync', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      const id = await mem.remember({ content: 'sync check content', tags: ['oldtag'] });
      mem.renameTag('oldtag', 'newtag');
      expect((await mem.search('newtag')).some((h) => h.memory.id === id)).toBe(true);
      expect((await mem.search('oldtag')).some((h) => h.memory.id === id)).toBe(false);
      mem.deleteTag('newtag');
      expect((await mem.search('newtag')).some((h) => h.memory.id === id)).toBe(false);
    } finally {
      cleanup();
    }
  });
});

describe('chunk vector index', () => {
  it('native chunk vec distances match the JS fallback exactly', () => {
    const native = new SQLiteStore(tempDb(), 'memories', 4);
    const fallback = new SQLiteStore(tempDb(), 'memories', 4, { disableNativeVector: true });
    try {
      const record = { title: 'Doc', content: 'body', metadata: {}, contentType: 'txt', createdAt: 1, updatedAt: 1 };
      const chunks = [
        { id: 'c1', chunkIndex: 0, heading: null, content: 'one', embedding: [2, 0, 0, 0], isParent: false, parentId: null },
        { id: 'c2', chunkIndex: 1, heading: null, content: 'two', embedding: [0, 3, 0, 0], isParent: false, parentId: null },
        { id: 'c3', chunkIndex: 2, heading: null, content: 'three', embedding: [1, 1, 0, 0], isParent: false, parentId: null },
        { id: 'p1', chunkIndex: 3, heading: null, content: 'parent', embedding: null, isParent: true, parentId: null },
      ];
      native.insertDocumentWithChunks({ ...record, id: 'doc-n' }, chunks);
      fallback.insertDocumentWithChunks({ ...record, id: 'doc-f' }, chunks);

      const query = [1, 0.2, 0, 0];
      const nativeHits = native.queryChunksVector(query, 3);
      const fallbackHits = fallback.queryChunksVector(query, 3);
      expect(fallbackHits.map((h) => h.chunk.id)).toEqual(nativeHits.map((h) => h.chunk.id));
      expect(nativeHits.map((h) => h.chunk.id)).not.toContain('p1');
      for (let i = 0; i < nativeHits.length; i++) {
        expect(Math.abs(nativeHits[i].distance - fallbackHits[i].distance)).toBeLessThan(1e-6);
      }
    } finally {
      native.close();
      fallback.close();
    }
  });

  it('chunk vec rows follow document deletion', () => {
    const store = new SQLiteStore(tempDb(), 'memories', 4);
    try {
      if (!store.getIsVectorExtensionLoaded()) return;
      store.insertDocumentWithChunks(
        { id: 'doc-x', title: 'X', content: 'body', metadata: {}, contentType: 'txt', createdAt: 1, updatedAt: 1 },
        [{ id: 'cx', chunkIndex: 0, heading: null, content: 'chunk text', embedding: [1, 0, 0, 0], isParent: false, parentId: null }],
      );
      expect(store.queryChunksVector([1, 0, 0, 0], 5).length).toBe(1);
      expect(store.deleteDocument('doc-x')).toBe(true);
      expect(store.queryChunksVector([1, 0, 0, 0], 5)).toEqual([]);
    } finally {
      store.close();
    }
  });
});
