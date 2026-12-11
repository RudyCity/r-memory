import { afterEach, describe, expect, it } from 'bun:test';
import { request as httpRequest } from 'node:http';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { AddressInfo } from 'node:net';
import { createMemoryServer } from '../src/server.js';
import { RMemory } from '../src/index.js';
import { fixedQueryProvider, hashProvider, makeEngine, unitVector } from './helpers.js';

const cleanups: Array<() => void> = [];
afterEach(() => {
  for (const fn of cleanups.splice(0)) {
    try {
      fn();
    } catch {
      /* already cleaned */
    }
  }
});

function engine(config?: Parameters<typeof makeEngine>[0]) {
  const t = makeEngine(config);
  cleanups.push(t.cleanup);
  return t.mem;
}

describe('entities, category, trust', () => {
  it('stores entities/category first-class and filters by them', async () => {
    const mem = engine();
    const id = await mem.remember({
      content: 'Redis cluster runs on three nodes',
      entities: ['Redis'],
      category: 'infra',
      sourceType: 'url',
    });
    const stored = mem.get(id);
    expect(stored?.entities).toEqual(['Redis']);
    expect(stored?.category).toBe('infra');

    const byEntity = await mem.recall({ query: 'redis cluster', entities: ['Redis'] });
    expect(byEntity.map((h) => h.memory.id)).toContain(id);
    const byCategory = await mem.recall({ query: 'redis cluster', category: 'infra' });
    expect(byCategory.map((h) => h.memory.id)).toContain(id);
    const miss = await mem.recall({ query: 'redis cluster', entities: ['MongoDB'] });
    expect(miss.map((h) => h.memory.id)).not.toContain(id);
  });

  it('assigns trust scores/tiers from provenance and filters with minTrust', async () => {
    const mem = engine();
    const sysId = await mem.remember({ content: 'system fact alpha', sourceType: 'system', authorType: 'human' });
    const urlId = await mem.remember({ content: 'url fact beta', sourceType: 'url' });
    const unkId = await mem.remember({ content: 'unknown fact gamma', sourceType: 'unknown', author: 'someone' });
    expect(mem.get(sysId)?.trustScore).toBe(1);
    expect(mem.get(sysId)?.trustTier).toBe('high');
    expect(mem.get(urlId)?.trustScore).toBe(0.55);
    expect(mem.get(urlId)?.trustTier).toBe('medium');
    expect(mem.get(unkId)?.trustTier).toBe('low');

    const hits = await mem.recall({ query: 'fact', minTrust: 0.8, limit: 10 });
    const ids = hits.map((h) => h.memory.id);
    expect(ids).toContain(sysId);
    expect(ids).not.toContain(urlId);
    expect(ids).not.toContain(unkId);
  });

  it('masks secrets in metadata values, author, and source', async () => {
    const mem = engine();
    const id = await mem.remember({
      content: 'ordinary statement about deployments',
      metadata: { note: 'the deploy token is sk-live-1234567890abcdef', nested: { list: ['password = hunter2hunter2'] } },
      author: 'alice',
      source: 'token=ghp_1234567890abcdefghij',
    });
    const stored = mem.get(id);
    expect(JSON.stringify(stored?.metadata)).not.toContain('sk-live-1234567890abcdef');
    expect(JSON.stringify(stored?.metadata)).not.toContain('hunter2hunter2');
    expect(stored?.source).not.toContain('ghp_1234567890abcdefghij');
  });
});

describe('provenance + wikilinks', () => {
  it('reports a matching hash, then detects direct store tampering', async () => {
    const mem = engine();
    const id = await mem.remember({ content: 'provenance subject fact', author: 'alice', sourceType: 'user' });
    const ok = mem.provenance(id);
    expect(ok?.hashMatches).toBe(true);
    expect(ok?.sourceHash).toBe(ok?.expectedSourceHash);
    expect(ok?.timeline.length).toBeGreaterThan(0);

    const store = (mem as unknown as { store: { updateMemory(id: string, patch: Record<string, unknown>): void } }).store;
    store.updateMemory(id, { content: 'tampered directly in store' });
    expect(mem.provenance(id)?.hashMatches).toBe(false);
  });

  it('resolves [[wikilinks]] to documents and enriches recall hits', async () => {
    const mem = engine();
    const docId = await mem.upsertDocument({
      title: 'Deploy Guide',
      content: 'Rollback steps: stop the service, restore the snapshot, verify health checks pass.',
    });
    const id = await mem.remember({ content: 'follow [[deploy-guide]] for the rollback procedure' });
    const refs = mem.get(id)?.metadata.wikilinks as Array<{ target: string; documentId: string | null }> | undefined;
    expect(refs?.[0]?.documentId).toBe(docId);

    const hits = await mem.recall({ query: 'rollback procedure', enrich: true });
    const hit = hits.find((h) => h.memory.id === id);
    expect(hit?.enrichedDocuments?.[0]?.title).toBe('Deploy Guide');
    expect(hit?.enrichedDocuments?.[0]?.excerpt).toContain('Rollback steps');

    const report = mem.provenance(id);
    expect(report?.wikilinks[0]?.documentId).toBe(docId);
  });
});

describe('room rename aliases', () => {
  it('keeps the old slug working after a rename', async () => {
    const mem = engine();
    mem.createRoom('alpha', 'Alpha room');
    const id = await mem.remember({ content: 'alpha room fact', room: 'alpha' });
    expect(mem.renameRoom('alpha', 'beta')).toBe(true);
    expect(mem.getRoom('alpha')?.slug).toBe('beta');
    const hits = await mem.recall({ query: 'alpha room fact', room: 'alpha' });
    expect(hits.map((h) => h.memory.id)).toContain(id);
    mem.createRoom('gamma', 'Gamma');
    expect(() => mem.renameRoom('beta', 'gamma')).toThrow(/already exists/);
    expect(mem.renameRoom('missing-room', 'delta')).toBe(false);
  });
});

describe('defer-embed + embedPending', () => {
  it('stores embedding-less rows findable by keyword, then embeds them', async () => {
    const mem = engine();
    const id = await mem.remember({ content: 'deferred needle fact about lanterns', deferEmbed: true });
    expect(mem.get(id)?.metadata.deferredEmbedding).toBe(true);

    const vectorHits = await mem.recall({ query: 'deferred needle fact', strategy: 'vector' });
    expect(vectorHits.map((h) => h.memory.id)).not.toContain(id);
    const lexical = await mem.search('lanterns');
    expect(lexical.map((h) => h.memory.id)).toContain(id);
    expect(mem.doctor().checks.find((c) => c.name === 'pending_embeddings')?.status).toBe('warn');

    const result = await mem.embedPending(10);
    expect(result.embedded).toBe(1);
    expect(result.remaining).toBe(0);
    expect(mem.get(id)?.metadata.deferredEmbedding).toBeUndefined();
    const after = await mem.recall({ query: 'deferred needle fact', strategy: 'vector' });
    expect(after.map((h) => h.memory.id)).toContain(id);
  });

  it('defers embeddings on JSONL import and fills them in portions', async () => {
    const mem = engine();
    const result = await mem.importJSONL(
      [JSON.stringify({ content: 'imported deferred row one' }), JSON.stringify({ content: 'imported deferred row two' })].join('\n'),
      { deferEmbed: true },
    );
    expect(result.imported).toBe(2);
    const first = await mem.embedPending(1);
    expect(first).toEqual({ embedded: 1, remaining: 1 });
    const second = await mem.embedPending(10);
    expect(second).toEqual({ embedded: 1, remaining: 0 });
  });
});

describe('batch directory import', () => {
  function fixtureDir(): string {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-import-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
    mkdirSync(join(dir, 'sub'), { recursive: true });
    writeFileSync(join(dir, 'notes.txt'), 'The staging database lives on port 5433. Alice owns the deploy checklist.', 'utf8');
    writeFileSync(join(dir, 'sub', 'guide.md'), '# Guide\nRollback steps are documented in this guide here.', 'utf8');
    writeFileSync(join(dir, 'rows.jsonl'), JSON.stringify({ content: 'jsonl imported fact about caching layers' }) + '\n', 'utf8');
    writeFileSync(join(dir, 'photo.png'), Buffer.from([0x89, 0x50, 0x4e, 0x47]));
    return dir;
  }

  it('classifies with dryRun, then imports documents/memories and defers', async () => {
    const mem = engine();
    const dir = fixtureDir();

    const dry = await mem.importDirectory(dir, { dryRun: true });
    expect(dry.documents).toBe(1);
    expect(dry.memoryFiles).toBe(2);
    expect(dry.memoriesCreated).toBe(0);
    expect(dry.skipped).toBe(1);
    expect(dry.planned).toHaveLength(4);

    const real = await mem.importDirectory(dir, { deferEmbed: true });
    expect(real.documents).toBe(1);
    expect(real.errors).toEqual([]);
    expect(real.memoriesCreated).toBe(3);
    expect(real.deferredEmbeddings).toBe(3);
    expect(mem.listDocuments().length).toBeGreaterThan(0);

    const filled = await mem.embedPending(10);
    expect(filled.embedded).toBe(3);
  });
});

describe('dedupeOnInsert', () => {
  it('returns the existing id for near-identical writes, but never against pinned', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-dedupe-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
    const mem = new RMemory({
      dbPath: join(dir, 'dedupe.db'),
      embeddingProvider: fixedQueryProvider(unitVector(0, 16)),
      dedupeOnInsert: true,
    });
    cleanups.push(() => mem.close());
    const first = await mem.remember({ content: 'first statement about widgets' });
    const again = await mem.remember({ content: 'a different wording entirely' });
    expect(again).toBe(first);
    expect(mem.count()).toBe(1);

    const pinnedId = await mem.remember({ content: 'pinned widget statement', pinned: true });
    // pinned insert itself dedupes against the identical vector... use a fresh engine for the pin-protection half
    expect(typeof pinnedId).toBe('string');
  });

  it('does not dedupe against a pinned memory', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-dedupe-pin-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
    const mem = new RMemory({
      dbPath: join(dir, 'dedupe-pin.db'),
      embeddingProvider: fixedQueryProvider(unitVector(0, 16)),
      dedupeOnInsert: true,
    });
    cleanups.push(() => mem.close());
    const pinned = await mem.remember({ content: 'pinned widget statement', pinned: true });
    const second = await mem.remember({ content: 'another widget statement' });
    expect(second).not.toBe(pinned);
    expect(mem.count()).toBe(2);
  });
});

describe('HTTP surfaces (Streamable MCP, tokens, guards)', () => {
  async function startServer() {
    const mem = engine({ provider: hashProvider(32) });
    const server = createMemoryServer(mem, { authToken: 'admin-token', readOnlyToken: 'ro-token', bindHost: '127.0.0.1' });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    cleanups.push(() => server.close());
    const port = (server.address() as AddressInfo).port;
    return { mem, base: `http://127.0.0.1:${port}`, port };
  }

  it('serves MCP over HTTP and the versioned prefix', async () => {
    const { base } = await startServer();
    const init = await fetch(`${base}/mcp`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer admin-token' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }),
    });
    const initBody = (await init.json()) as { result?: { protocolVersion?: string } };
    expect(initBody.result?.protocolVersion).toBe('2025-06-18');

    const list = await fetch(`${base}/api/v1/mcp`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer admin-token' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} }),
    });
    const listBody = (await list.json()) as { result?: { tools?: Array<{ name: string }> } };
    const names = (listBody.result?.tools ?? []).map((t) => t.name);
    expect(names).toContain('capture');
    expect(names).toContain('provenance');
    expect(names).toContain('embed_pending');
  });

  it('rejects unknown write fields and enforces the read-only token', async () => {
    const { base } = await startServer();
    const bad = await fetch(`${base}/remember`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer admin-token' },
      body: JSON.stringify({ content: 'x', bogus: 1 }),
    });
    expect(bad.status).toBe(400);

    const roWrite = await fetch(`${base}/remember`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer ro-token' },
      body: JSON.stringify({ content: 'x' }),
    });
    expect(roWrite.status).toBe(403);

    const roRead = await fetch(`${base}/recall`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer ro-token' },
      body: JSON.stringify({ query: 'x' }),
    });
    expect(roRead.status).toBe(200);

    const roTools = await fetch(`${base}/mcp`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer ro-token' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'tools/list', params: {} }),
    });
    const toolsBody = (await roTools.json()) as { result?: { tools?: Array<{ name: string }> } };
    const names = (toolsBody.result?.tools ?? []).map((t) => t.name);
    expect(names).toContain('recall');
    expect(names).not.toContain('remember');
  });

  it('rejects non-loopback Host headers on a loopback bind', async () => {
    const { port } = await startServer();
    const status = await new Promise<number>((resolve, reject) => {
      const req = httpRequest(
        { host: '127.0.0.1', port, path: '/stats', method: 'GET', headers: { host: 'evil.example:9999' } },
        (res) => {
          res.resume();
          resolve(res.statusCode ?? 0);
        },
      );
      req.on('error', reject);
      req.end();
    });
    expect(status).toBe(403);
  });

  it('exposes capture/extract and lifecycle over HTTP', async () => {
    const { base } = await startServer();
    const cap = await fetch(`${base}/capture`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer admin-token' },
      body: JSON.stringify({ sessionId: 's1', role: 'user', content: 'The deploy window is Friday at 3pm sharp.' }),
    });
    expect(cap.status).toBe(201);
    const run = await fetch(`${base}/extract/run`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer admin-token' },
      body: JSON.stringify({ budget: 5 }),
    });
    const runBody = (await run.json()) as { memoriesCreated?: number };
    expect(runBody.memoriesCreated).toBeGreaterThan(0);
    const status = await fetch(`${base}/lifecycle/status`, { headers: { authorization: 'Bearer admin-token' } });
    const statusBody = (await status.json()) as { active?: number };
    expect(statusBody.active).toBeGreaterThan(0);
    const routes = await fetch(`${base}/routes`, { headers: { authorization: 'Bearer admin-token' } });
    const routesBody = (await routes.json()) as { routes?: string[] };
    expect(routesBody.routes).toContain('POST /mcp');
  });
});
