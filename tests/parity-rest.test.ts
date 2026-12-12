import { afterEach, describe, expect, it } from 'bun:test';
import { mkdtempSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { AddressInfo } from 'node:net';
import { FallbackEmbeddingProvider } from '../src/embeddings/fallback.js';
import { HashEmbeddingProvider } from '../src/embeddings/hash.js';
import { chunkCodeDetailed } from '../src/core/documents.js';
import { SQLiteStore } from '../src/core/store.js';
import { createMemoryServer } from '../src/server.js';
import { RMemory } from '../src/index.js';
import type { EmbeddingProvider } from '../src/index.js';
import { hashProvider, makeEngine, unitVector } from './helpers.js';
import { createViewerServer } from '../src/viewer.js';
import { connectAgent, detectAgents, disconnectAgent } from '../src/surfaces/agent-config.js';
import { applyUpgrade, checkForUpgrade, compareVersions } from '../src/surfaces/upgrade.js';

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

function throwingProvider(dimensions = 16): EmbeddingProvider {
  const fail = async (): Promise<never> => {
    throw new Error('model failed to load');
  };
  return {
    dimensions,
    embedText: fail,
    embedTexts: fail,
    embedImage: fail,
  };
}

describe('embedding fallback', () => {
  it('degrades to the hash fallback when the primary provider throws', async () => {
    const wrapped = new FallbackEmbeddingProvider(throwingProvider(16), new HashEmbeddingProvider(16));
    const v = await wrapped.embedText('hello world fact');
    expect(v).toHaveLength(16);
    const batch = await wrapped.embedTexts(['a fact', 'b fact']);
    expect(batch).toHaveLength(2);
  });

  it('invokes onFallback with the primary error', async () => {
    const seen: string[] = [];
    const wrapped = new FallbackEmbeddingProvider(throwingProvider(16), new HashEmbeddingProvider(16), {
      onFallback: (e) => seen.push(e instanceof Error ? e.message : String(e)),
    });
    await wrapped.embedText('x');
    expect(seen).toEqual(['model failed to load']);
  });

  it('rejects a dimension-mismatched fallback', () => {
    expect(() => new FallbackEmbeddingProvider(throwingProvider(16), new HashEmbeddingProvider(8))).toThrow(RangeError);
  });

  it('engine keeps working end-to-end with embeddingFallback: true', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-fallback-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
    const mem = new RMemory({
      dbPath: join(dir, 'fallback.db'),
      embeddingProvider: throwingProvider(32),
      embeddingFallback: true,
    });
    cleanups.push(() => mem.close());
    const id = await mem.remember({ content: 'the lantern fact survives model failure' });
    const hits = await mem.recall({ query: 'lantern fact', strategy: 'vector' });
    expect(hits.map((h) => h.memory.id)).toContain(id);
  });
});

describe('HTTP scheduler', () => {
  it('extracts queued captures on a timer', async () => {
    const t = makeEngine({ provider: hashProvider(32) });
    cleanups.push(t.cleanup);
    const server = createMemoryServer(t.mem, {
      bindHost: '127.0.0.1',
      scheduler: { extractMs: 25, extractBudget: 10 },
    });
    cleanups.push(() => server.close());
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as AddressInfo).port;

    const cap = await fetch(`http://127.0.0.1:${port}/capture`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ sessionId: 'sched', role: 'user', content: 'The scheduler fact is about amber lanterns.' }),
    });
    expect(cap.status).toBe(201);

    const deadline = Date.now() + 5000;
    let found = false;
    while (Date.now() < deadline) {
      const hits = await t.mem.search('amber lanterns');
      if (hits.length > 0) {
        found = true;
        break;
      }
      await new Promise((r) => setTimeout(r, 50));
    }
    expect(found).toBe(true);
  });
});

describe('structured JSON content', () => {
  it('stores object content as JSON with _contentType and finds it', async () => {
    const mem = engine();
    const id = await mem.remember({ content: { database: 'postgres', port: 5432, nested: { ssl: true } } });
    const stored = mem.get(id);
    expect(stored?.metadata._contentType).toBe('json');
    expect(JSON.parse(stored?.content ?? '{}')).toMatchObject({ database: 'postgres', port: 5432 });
    const hits = await mem.search('postgres');
    expect(hits.map((h) => h.memory.id)).toContain(id);
  });
});

describe('code-aware chunking', () => {
  it('splits at declarations with declaration headings and exact offsets', () => {
    const code = [
      'export function alpha() { return 1; }',
      'const beta = () => { return 2; };',
      'export class Gamma { method() { return 3; } }',
    ].join('\n');
    const chunks = chunkCodeDetailed(code, 60, 10);
    expect(chunks.length).toBeGreaterThanOrEqual(2);
    for (const chunk of chunks) {
      expect(code.slice(chunk.start, chunk.end)).toBe(chunk.text);
    }
    expect(chunks.some((c) => c.heading?.includes('alpha'))).toBe(true);
  });

  it('routes .ts files through code chunking on ingest', async () => {
    const mem = engine();
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-code-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
    const file = join(dir, 'service.ts');
    writeFileSync(file, 'export function rollBack() {\n  return restoreSnapshot();\n}\nexport function deployNow() {\n  return shipIt();\n}\n', 'utf8');
    await mem.addDocument({ pathOrBuffer: file, type: 'txt', chunkSize: 120, chunkOverlap: 20 });
    const hits = await mem.searchDocuments('rollBack restoreSnapshot');
    expect(hits.length).toBeGreaterThan(0);
    expect(hits[0].chunk.heading).toContain('rollBack');
  });
});

describe('timeline hash chain', () => {
  it('validates the chain and detects timeline tampering', async () => {
    const mem = engine();
    const id = await mem.remember({ content: 'chain subject fact' });
    await mem.update(id, { pinned: true });
    expect(mem.provenance(id)?.timelineHashChainValid).toBe(true);

    const db = (mem as unknown as { store: { db: { prepare(sql: string): { get(...a: unknown[]): unknown; run(...a: unknown[]): void }; exec(sql: string): void } } }).store.db;
    const table = (db.prepare("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'timeline_%'").get() as { name: string }).name;
    const first = db.prepare(`SELECT seq FROM ${table} WHERE memory_id = ? ORDER BY seq ASC LIMIT 1`).get(id) as { seq: number };
    db.prepare(`UPDATE ${table} SET metadata = '{"forged":true}' WHERE seq = ?`).run(first.seq);
    expect(mem.provenance(id)?.timelineHashChainValid).toBe(false);
  });
});

describe('consolidate controls', () => {
  it('honors minTrust exclusion and segment-aware summarizer input', async () => {
    const mem = engine();
    const longA = `alpha beta gamma delta epsilon zeta eta theta ${'filler words here '.repeat(30)}`;
    const longB = `alpha beta gamma delta epsilon zeta eta theta ${'filler words here '.repeat(30)}extra`;
    await mem.remember({ content: longA });
    await mem.remember({ content: longB });
    await mem.remember({ content: `${longA} sibling`, sourceType: 'unknown' });

    const seen: string[][] = [];
    const result = await mem.consolidate(
      async (texts) => {
        seen.push([...texts]);
        return texts.join(' ');
      },
      { threshold: 0.5, minTrust: 0.8, segmentChars: 200 },
    );
    expect(result.clustersMerged).toBe(1);
    expect(result.memoriesRemoved).toBe(2);
    // segment planner: long members were split before summarization
    expect(seen[0].length).toBeGreaterThan(2);
    const summaries = mem.list({ limit: 10 }).filter((m) => m.metadata._isConsolidated === true);
    expect(summaries).toHaveLength(1);
    expect(summaries[0].metadata._segmented).toBe(true);
    // low-trust sibling survived untouched
    expect(mem.count()).toBe(2);
  });

  it('decidePair can veto specific pairs', async () => {
    const mem = engine();
    await mem.remember({ content: 'one two three four five' });
    await mem.remember({ content: 'one two three four five six' });
    const result = await mem.consolidate(async (texts) => texts.join(' '), { threshold: 0.5, decidePair: () => false });
    expect(result.clustersMerged).toBe(0);
    expect(mem.count()).toBe(2);
  });
});

describe('ANN quantization option', () => {
  it('b1 quantization builds and answers queries', async () => {
    const available = await import('usearch').then(() => true).catch(() => false);
    if (!available) return;
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-annq-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
    const store = new SQLiteStore(join(dir, 'annq.db'), 'memories', 8, { ann: true, annQuantization: 'b1' });
    cleanups.push(() => store.close());
    store.insertMemories([
      { id: 'q1', content: 'alpha', embedding: unitVector(0, 8), metadata: {} },
      { id: 'q2', content: 'beta', embedding: unitVector(1, 8), metadata: {} },
    ]);
    for (let i = 0; i < 300 && !store.getIsAnnEnabled(); i++) {
      await new Promise((r) => setTimeout(r, 10));
    }
    expect(store.getIsAnnEnabled()).toBe(true);
    const hits = store.queryVector(unitVector(0, 8), 2);
    expect(hits.map((h) => h.memory.id)).toContain('q1');
  });
});

describe('file permission hardening', () => {
  it('chmods the database file to owner-only on POSIX', () => {
    if (process.platform === 'win32') return;
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-perm-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
    const dbPath = join(dir, 'perm.db');
    const store = new SQLiteStore(dbPath, 'memories', 4);
    cleanups.push(() => store.close());
    store.insertMemory({ id: 'p1', content: 'perm fact', embedding: [1, 0, 0, 0], metadata: {} });
    expect(statSync(dbPath).mode & 0o777).toBe(0o600);
  });
});

describe('viewer', () => {
  it('serves the token-guarded read-only page and APIs', async () => {
    const mem = engine({ provider: hashProvider(32) });
    await mem.remember({ content: 'viewer visible fact' });
    const server = createViewerServer(mem, { token: 'view-token' });
    cleanups.push(() => server.close());
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as AddressInfo).port;
    const base = `http://127.0.0.1:${port}`;

    expect((await fetch(`${base}/`)).status).toBe(401);
    const page = await fetch(`${base}/?token=view-token`);
    expect(page.status).toBe(200);
    expect(await page.text()).toContain('r-memory viewer');

    const stats = await fetch(`${base}/api/stats`, { headers: { 'x-rmem-token': 'view-token' } });
    expect(stats.status).toBe(200);
    const statsBody = (await stats.json()) as { memories?: number };
    expect(statsBody.memories).toBe(1);

    expect((await fetch(`${base}/api/stats`)).status).toBe(401);
  });
});

describe('agent connect/disconnect', () => {
  function tmpHome(): string {
    const home = mkdtempSync(join(tmpdir(), 'rmemory-home-'));
    cleanups.push(() => rmSync(home, { recursive: true, force: true }));
    return home;
  }

  it('wires claude-code JSON config with backup and removes only our entry', async () => {
    const home = tmpHome();
    const cfgPath = join(home, '.claude.json');
    writeFileSync(cfgPath, JSON.stringify({ theme: 'dark' }), 'utf8');
    const res = connectAgent('claude-code', { home });
    expect(res.changed).toBe(true);
    expect(res.backup).toBe(`${cfgPath}.bak`);
    const written = JSON.parse(await Bun.file(cfgPath).text()) as Record<string, unknown>;
    expect(written.theme).toBe('dark');
    expect((written.mcpServers as Record<string, unknown>)['r-memory']).toMatchObject({ command: 'r-memory-mcp' });

    const again = connectAgent('claude-code', { home });
    expect(again.changed).toBe(false);

    disconnectAgent('claude-code', { home });
    const after = JSON.parse(await Bun.file(cfgPath).text()) as Record<string, unknown>;
    expect(after.theme).toBe('dark');
    expect((after.mcpServers as Record<string, unknown>)['r-memory']).toBeUndefined();
  });

  it('creates cursor config and manages the codex TOML block idempotently', async () => {
    const home = tmpHome();
    connectAgent('cursor', { home });
    const cursor = JSON.parse(await Bun.file(join(home, '.cursor', 'mcp.json')).text()) as Record<string, unknown>;
    expect((cursor.mcpServers as Record<string, unknown>)['r-memory']).toMatchObject({ command: 'r-memory-mcp' });

    const { mkdirSync } = await import('node:fs');
    mkdirSync(join(home, '.codex'), { recursive: true });
    const tomlPath = join(home, '.codex', 'config.toml');
    writeFileSync(tomlPath, 'model = "gpt-test"\n', 'utf8');
    connectAgent('codex', { home });
    const withBlock = await Bun.file(tomlPath).text();
    expect(withBlock).toContain('model = "gpt-test"');
    expect(withBlock).toContain('[mcp_servers.r-memory]');
    expect(connectAgent('codex', { home }).changed).toBe(false);
    disconnectAgent('codex', { home });
    const stripped = await Bun.file(tomlPath).text();
    expect(stripped).toContain('model = "gpt-test"');
    expect(stripped).not.toContain('mcp_servers.r-memory');

    const detected = detectAgents(home);
    expect(detected.find((d) => d.agent === 'codex')?.configExists).toBe(true);
  });
});

describe('upgrade check', () => {
  it('compares versions and reads the latest release', async () => {
    expect(compareVersions('3.9.0', '3.8.0')).toBeGreaterThan(0);
    expect(compareVersions('v3.8.0', '3.8.0')).toBe(0);
    expect(compareVersions('3.7.9', '3.8.0')).toBeLessThan(0);
    const fakeFetch = async () => ({
      ok: true,
      status: 200,
      json: async () => ({ tag_name: 'v3.9.1', html_url: 'https://example.test/release' }),
    });
    const info = await checkForUpgrade('3.8.0', fakeFetch as never);
    expect(info.latestVersion).toBe('3.9.1');
    expect(info.updateAvailable).toBe(true);
    const same = await checkForUpgrade('3.9.1', fakeFetch as never);
    expect(same.updateAvailable).toBe(false);
  });

  it('applyUpgrade shells out to the right package manager', async () => {
    const calls: Array<[string, string[]]> = [];
    const exec = async (file: string, args: string[]) => {
      calls.push([file, args]);
    };
    await applyUpgrade(exec, true);
    await applyUpgrade(exec, false);
    expect(calls).toEqual([
      ['bun', ['add', '-g', 'r-memory@latest']],
      ['npm', ['install', '-g', 'r-memory@latest']],
    ]);
  });
});
