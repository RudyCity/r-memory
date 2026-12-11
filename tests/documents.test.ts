import { describe, expect, it } from 'bun:test';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chunkText, chunkTextParentChild } from '../src/index.js';
import { makeEngine } from './helpers.js';

describe('chunkText hardening', () => {
  it('terminates promptly when overlap is close to chunkSize', () => {
    const text = 'word '.repeat(5000);
    const started = Date.now();
    const chunks = chunkText(text, 100, 99);
    expect(Date.now() - started).toBeLessThan(1000);
    expect(chunks.length).toBeGreaterThan(10);
  });

  it('preserves newlines so CSV rows stay intact', () => {
    const csv = 'a,b,c\n1,2,3\n4,5,6\n';
    const chunks = chunkText(csv, 12, 2);
    expect(chunks.join('\n')).toContain('1,2,3');
    expect(chunks.join('\n')).toContain('4,5,6');
  });

  it('returns no chunks for whitespace-only text and validates params', () => {
    expect(chunkText('   \n\t  ', 10, 2)).toEqual([]);
    expect(() => chunkText('abc', 0, 0)).toThrow(RangeError);
    expect(() => chunkText('abc', 10, 10)).toThrow(RangeError);
    expect(() => chunkText('abc', 10, -1)).toThrow(RangeError);
  });

  it('parent-child chunking yields parents with children', () => {
    const text = 'alpha beta gamma delta epsilon zeta eta theta '.repeat(40);
    const data = chunkTextParentChild(text, 200, 20, 80, 10);
    expect(data.length).toBeGreaterThan(0);
    for (const entry of data) {
      expect(entry.parentText.length).toBeGreaterThan(0);
      expect(entry.childChunks.length).toBeGreaterThan(0);
    }
  });
});

describe('document engine', () => {
  it('ingests flat chunks and finds them via searchDocuments', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      const ids = await mem.addDocument({
        pathOrBuffer: Buffer.from('Nebula-99 is the codename for the new rocket. ' + 'Telemetry uplink nominal. '.repeat(20)),
        type: 'txt',
        chunkSize: 100,
        chunkOverlap: 20,
      });
      expect(ids.length).toBeGreaterThan(0);
      const doc = mem.getDocument(ids[0].replace(/-chunk-\d+$/, '') as string);
      expect(doc).not.toBeNull();
      const hits = await mem.searchDocuments('Nebula-99 codename rocket');
      expect(hits.length).toBeGreaterThan(0);
      expect(hits[0].chunk.content).toContain('Nebula-99');
      expect(mem.listDocuments().length).toBe(1);
    } finally {
      cleanup();
    }
  });

  it('parent-child ingest resolves parent content and stays out of memory recall', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      const ids = await mem.addDocument({
        pathOrBuffer: Buffer.from('The aurora programme tracks solar storms. '.repeat(60)),
        type: 'txt',
        parentChild: true,
        parentChunkSize: 200,
        parentChunkOverlap: 20,
        chunkSize: 80,
        chunkOverlap: 10,
      });
      expect(ids.length).toBeGreaterThan(0);
      expect(ids.every((id) => id.includes('-child-'))).toBe(true);

      const hits = await mem.searchDocuments('aurora programme solar storms');
      expect(hits.length).toBeGreaterThan(0);
      expect(hits[0].parentContent).toContain('aurora programme');

      const memoryHits = await mem.recall({ query: 'aurora programme solar storms', limit: 10 });
      expect(memoryHits.every((h) => !h.memory.id.includes('-child-'))).toBe(true);
      expect(mem.count()).toBe(0);
    } finally {
      cleanup();
    }
  });

  it('empty document text is a no-op', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      const ids = await mem.addDocument({ pathOrBuffer: Buffer.from('   \n  '), type: 'txt' });
      expect(ids).toEqual([]);
      expect(mem.listDocuments()).toEqual([]);
    } finally {
      cleanup();
    }
  });

  it('rejects unsupported document types', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      await expect(
        mem.addDocument({ pathOrBuffer: Buffer.from('a,b\n1,2'), type: 'csv' as never }),
      ).rejects.toThrow(/Unsupported document type/);
    } finally {
      cleanup();
    }
  });

  it('ingests from a filesystem path and defaults the title to the basename', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-doc-'));
    const { mem, cleanup } = makeEngine();
    try {
      const path = join(dir, 'notes.txt');
      writeFileSync(path, 'Harbor lights guide the ferry home. '.repeat(10));
      const ids = await mem.addDocument({ pathOrBuffer: path, type: 'txt' });
      expect(ids.length).toBeGreaterThan(0);
      const doc = mem.listDocuments()[0];
      expect(doc.title).toBe('notes.txt');
    } finally {
      cleanup();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('deleteDocument removes the document and its search hits', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      const ids = await mem.addDocument({
        pathOrBuffer: Buffer.from('Quantum garden grows entangled tomatoes. '.repeat(10)),
        type: 'txt',
      });
      const docId = mem.listDocuments()[0].id;
      expect((await mem.searchDocuments('quantum garden tomatoes')).length).toBeGreaterThan(0);
      expect(mem.deleteDocument(docId)).toBe(true);
      expect(ids.length).toBeGreaterThan(0);
      expect(mem.getDocument(docId)).toBeNull();
      expect(await mem.searchDocuments('quantum garden tomatoes')).toEqual([]);
      expect(mem.deleteDocument(docId)).toBe(false);
    } finally {
      cleanup();
    }
  });
});
