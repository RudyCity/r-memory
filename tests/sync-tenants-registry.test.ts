import { describe, expect, test } from 'bun:test';
import { mkdtempSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  FileSyncTransport,
  FileSyncWatermarkStore,
  HttpSyncTransport,
  MemorySyncWatermarkStore,
  RemoteSkillRegistry,
  SkillRegistry,
  generateRegistrySigningKey,
  verifyManifestSignature,
  SyncConflictError,
  TenantManager,
  TenantSuspendedError,
  QuotaExceededError,
  compareVersions,
  memoryTier,
  mmrOrder,
  syncConfigFromEnv,
} from '../src/index.js';
import { hashProvider, makeEngine, type TestEngine } from './helpers.js';
import { createMemoryServer, parseTenantTokensEnv } from '../src/server.js';
import { handleJsonRpc } from '../src/mcp.js';
import { createViewerServer } from '../src/viewer.js';

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// ------------------------------------------------------------------ memory handling

describe('mmrOrder (pure)', () => {
  test('lambda=0 is pure relevance (identity order for pre-sorted input)', () => {
    const order = mmrOrder([0.1, 0.9, 0.5], () => 0, 0);
    expect(order).toEqual([0, 1, 2]);
  });

  test('lambda=1 picks most relevant first, then the most dissimilar', () => {
    const sim = (i: number, j: number) => (Math.abs(i - j) === 1 ? 0.9 : 0.1);
    const order = mmrOrder([1, 0.9, 0.1], sim, 1);
    expect(order[0]).toBe(0);
    expect(order[1]).toBe(2);
  });

  test('compareVersions orders numeric cores and prereleases', () => {
    expect(compareVersions('1.10.0', '1.2.0')).toBeGreaterThan(0);
    expect(compareVersions('1.0.0', '1.0.0-alpha')).toBeGreaterThan(0);
    expect(compareVersions('2.0.0', '10.0.0')).toBeLessThan(0);
  });
});

describe('memoryTier', () => {
  test('pinned and heavily accessed are hot, untouched are cold', () => {
    expect(memoryTier({ pinned: true, accessCount: 0, recallCount: 0 })).toBe('hot');
    expect(memoryTier({ pinned: false, accessCount: 0, recallCount: 0 })).toBe('cold');
    expect(memoryTier({ pinned: false, accessCount: 2, recallCount: 0 })).toBe('warm');
    expect(memoryTier({ pinned: false, accessCount: 0, recallCount: 30 })).toBe('hot');
  });
});

describe('recall mmrLambda integration', () => {
  test('mmrLambda=1 diversifies near-duplicates away from the top', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(256) });
    try {
      await mem.remember({ content: 'deploy staging server alpha' });
      await mem.remember({ content: 'deploy staging server beta' });
      await mem.remember({ content: 'deploy staging server gamma' });
      const diverse = await mem.remember({ content: 'lunch menu pizza pasta salad soup' });
      const plain = await mem.recall({ query: 'deploy staging server', limit: 4 });
      const mmr = await mem.recall({ query: 'deploy staging server', limit: 4, mmrLambda: 1 });
      expect(plain.slice(0, 3).every((h) => h.memory.id !== diverse)).toBe(true);
      expect(mmr[1].memory.id).toBe(diverse);
      expect(mmr.map((h) => h.memory.id).sort()).toEqual(plain.map((h) => h.memory.id).sort());
    } finally {
      cleanup();
    }
  });

  test('mmrLambda out of range throws', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      await expect(mem.recall({ query: 'x', mmrLambda: 2 })).rejects.toThrow(RangeError);
    } finally {
      cleanup();
    }
  });
});

describe('recall strategy auto', () => {
  test('keyword-agreeing query resolves to fusion, disjoint query to vector', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(256) });
    try {
      await mem.remember({ content: 'deploy staging server friday' });
      await mem.remember({ content: 'lunch menu pizza pasta' });
      await mem.remember({ content: 'quarterly budget review notes' });

      const autoFusion = await mem.recall({ query: 'deploy staging', limit: 3, strategy: 'auto', explain: true });
      const fusion = await mem.recall({ query: 'deploy staging', limit: 3, strategy: 'fusion' });
      expect(autoFusion.map((h) => h.memory.id)).toEqual(fusion.map((h) => h.memory.id));
      expect(autoFusion[0].explain?.strategy).toBe('fusion');

      const autoVector = await mem.recall({ query: 'quantum zebra xylophone', limit: 3, strategy: 'auto', explain: true });
      const vector = await mem.recall({ query: 'quantum zebra xylophone', limit: 3, strategy: 'vector' });
      expect(autoVector.map((h) => h.memory.id)).toEqual(vector.map((h) => h.memory.id));
      if (autoVector.length > 0) expect(autoVector[0].explain?.strategy).toBe('vector');
    } finally {
      cleanup();
    }
  });
});

describe('recall rerank hook', () => {
  test('reranker order is honored; foreign ids ignored, omitted hits appended', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(256) });
    try {
      const a = await mem.remember({ content: 'deploy staging server' });
      await mem.remember({ content: 'deploy staging launch' });
      await mem.remember({ content: 'deploy staging checklist' });
      const plain = await mem.recall({ query: 'deploy staging', limit: 3 });
      const reversed = await mem.recall({
        query: 'deploy staging',
        limit: 3,
        rerank: (_q, hits) => [...hits].reverse(),
      });
      expect(reversed.map((h) => h.memory.id)).toEqual([...plain.map((h) => h.memory.id)].reverse());

      const partial = await mem.recall({
        query: 'deploy staging',
        limit: 3,
        rerank: (_q, hits) => [{ memory: { id: 'not-in-pool' } } as never, hits[2], hits[2]],
      });
      expect(partial[0].memory.id).toBe(plain[2].memory.id);
      expect(partial.map((h) => h.memory.id).sort()).toEqual(plain.map((h) => h.memory.id).sort());
      expect(plain.some((h) => h.memory.id === a)).toBe(true);
    } finally {
      cleanup();
    }
  });

  test('non-function rerank and non-array result throw TypeError', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      await mem.remember({ content: 'hello world memory' });
      await expect(mem.recall({ query: 'hello', rerank: 42 as never })).rejects.toThrow(TypeError);
      await expect(mem.recall({ query: 'hello', rerank: () => 42 as never })).rejects.toThrow(TypeError);
    } finally {
      cleanup();
    }
  });
});

// ------------------------------------------------------------------ sync

describe('delta sync', () => {
  function twoEngines(): { a: TestEngine; b: TestEngine } {
    return { a: makeEngine({ provider: hashProvider(64) }), b: makeEngine({ provider: hashProvider(64) }) };
  }

  test('export/import delta round-trips and is idempotent', async () => {
    const { a, b } = twoEngines();
    try {
      const id1 = await a.mem.remember({ content: 'deploy staging v1', tags: ['deploy'] });
      const id2 = await a.mem.remember({ content: 'team lunch friday' });
      const watermark = a.mem.syncWatermark();
      expect(watermark).toBeGreaterThan(0);

      const delta = a.mem.exportDelta({ sinceSeq: 0 });
      expect(delta.version).toBe(2);
      expect(delta.upserts[0].fieldVersions?.content).toBeGreaterThan(0);
      expect(delta.upserts.map((u) => u.entry.id).sort()).toEqual([id1, id2].sort());
      const first = await b.mem.importDelta(delta);
      expect(first.applied).toBe(2);
      expect(first.errors).toEqual([]);
      const hits = await b.mem.recall({ query: 'deploy staging' });
      expect(hits[0].memory.id).toBe(id1);

      const again = await b.mem.importDelta(delta);
      expect(again.applied).toBe(0);
      expect(again.updated).toBe(0);
      expect(again.skipped).toBe(2);
      expect(watermark).toBeLessThanOrEqual(delta.untilSeq);
    } finally {
      a.cleanup();
      b.cleanup();
    }
  });

  test('updates, soft deletes, and hard deletes propagate incrementally', async () => {
    const { a, b } = twoEngines();
    try {
      const id1 = await a.mem.remember({ content: 'deploy staging v1' });
      const id2 = await a.mem.remember({ content: 'deprecated note here' });
      const id3 = await a.mem.remember({ content: 'erase me completely' });
      await b.mem.importDelta(a.mem.exportDelta({ sinceSeq: 0 }));
      const watermark = a.mem.syncWatermark();

      await sleep(10);
      await a.mem.update(id1, { content: 'deploy staging v2' });
      a.mem.forget(id2);
      a.mem.forget(id3, { hard: true });

      const delta = a.mem.exportDelta({ sinceSeq: watermark });
      expect(delta.deletes.map((d) => d.id)).toContain(id3);
      const result = await b.mem.importDelta(delta);
      expect(result.errors).toEqual([]);
      const replaced = await b.mem.get(id1);
      expect(replaced?.content).toBe('deploy staging v2');
      const soft = b.mem.provenance(id2);
      expect(soft).not.toBeNull();
      const softDeleted = await b.mem.get(id2);
      expect(softDeleted?.deprecatedAt).not.toBeNull();
      const recallHits = await b.mem.recall({ query: 'deprecated note' });
      expect(recallHits.some((h) => h.memory.id === id2)).toBe(false);
      expect(await b.mem.get(id3)).toBeNull();
    } finally {
      a.cleanup();
      b.cleanup();
    }
  });

  test('conflict policies: newer-wins keeps later local edit, incoming-wins overwrites, error throws', async () => {
    const { a, b } = twoEngines();
    try {
      const id = await a.mem.remember({ content: 'shared base content' });
      await b.mem.importDelta(a.mem.exportDelta({ sinceSeq: 0 }));
      const watermark = a.mem.syncWatermark();

      await sleep(10);
      await b.mem.update(id, { content: 'local divergent edit' });
      await sleep(10);
      await a.mem.update(id, { content: 'remote divergent edit' });
      const delta = a.mem.exportDelta({ sinceSeq: watermark });

      // A exported after B's edit timestamp-wise? No: B edited first, A second,
      // so A's updatedAt is later; fast-forward under every policy except local-wins.
      const localWins = await b.mem.importDelta(delta, { onConflict: 'local-wins' });
      expect(localWins.conflicts).toBe(1);
      expect((await b.mem.get(id))?.content).toBe('local divergent edit');

      const incomingWins = await b.mem.importDelta(delta, { onConflict: 'incoming-wins' });
      expect(incomingWins.updated).toBe(1);
      expect((await b.mem.get(id))?.content).toBe('remote divergent edit');

      // Now make B strictly newer than the delta and ask for error mode.
      await sleep(10);
      await b.mem.update(id, { content: 'local newest edit' });
      await expect(b.mem.importDelta(delta, { onConflict: 'error' })).rejects.toThrow(SyncConflictError);
      expect((await b.mem.get(id))?.content).toBe('local newest edit');
    } finally {
      a.cleanup();
      b.cleanup();
    }
  });

  test('newer-wins skips an older incoming version', async () => {
    const { a, b } = twoEngines();
    try {
      const id = await a.mem.remember({ content: 'base version one' });
      const staleDelta = a.mem.exportDelta({ sinceSeq: 0 });
      await b.mem.importDelta(staleDelta);
      await sleep(10);
      await b.mem.update(id, { content: 'newer local version' });
      const result = await b.mem.importDelta(staleDelta);
      expect(result.conflicts).toBe(1);
      expect((await b.mem.get(id))?.content).toBe('newer local version');
    } finally {
      a.cleanup();
      b.cleanup();
    }
  });

  test('invalid watermark and delta version are rejected', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      expect(() => mem.exportDelta({ sinceSeq: -1 })).toThrow(RangeError);
      await expect(mem.importDelta({ version: 9 } as never)).rejects.toThrow(TypeError);
      await expect(
        mem.importDelta({ version: 1, exportedAt: 0, sinceSeq: 0, untilSeq: 0, upserts: [], deletes: [] }, { onConflict: 'yolo' as never }),
      ).rejects.toThrow(TypeError);
    } finally {
      cleanup();
    }
  });
});

// ------------------------------------------------------------------ tenants

describe('TenantManager', () => {
  test('tenants are isolated, quota-enforced, suspendable, persistent, deletable', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-tenants-'));
    let manager: TenantManager | null = null;
    try {
      manager = new TenantManager({ dir, embeddingProvider: hashProvider(64) });
      manager.createTenant('alpha', { quotaMaxMemories: 2 });
      manager.createTenant('beta');

      await manager.remember('alpha', { content: 'alpha secret deploy plan' });
      await manager.remember('beta', { content: 'beta lunch menu notes' });

      const alphaHits = await manager.memory('alpha').recall({ query: 'alpha secret deploy' });
      expect(alphaHits.length).toBeGreaterThan(0);
      const crossHits = await manager.memory('alpha').recall({ query: 'beta lunch menu' });
      expect(crossHits.some((h) => h.memory.content.includes('beta lunch'))).toBe(false);

      await manager.remember('alpha', { content: 'alpha second memory' });
      await expect(manager.remember('alpha', { content: 'alpha third memory' })).rejects.toThrow(QuotaExceededError);

      manager.suspendTenant('alpha');
      expect(() => manager.memory('alpha')).toThrow(TenantSuspendedError);
      await expect(manager.remember('alpha', { content: 'should not land' })).rejects.toThrow(TenantSuspendedError);
      manager.reactivateTenant('alpha');
      expect(manager.memory('alpha').stats().memories).toBe(2);

      manager.close();
      manager = new TenantManager({ dir, embeddingProvider: hashProvider(64) });
      expect(manager.listTenants().map((t) => t.slug)).toEqual(['alpha', 'beta']);
      expect(manager.getTenantRecord('alpha').quotaMaxMemories).toBe(2);
      expect(manager.memory('alpha').stats().memories).toBe(2);

      await manager.deleteTenant('beta');
      expect(manager.listTenants().map((t) => t.slug)).toEqual(['alpha']);
      expect(readdirSync(dir).some((f) => f.startsWith('beta.db'))).toBe(false);
      expect(() => manager.getTenantRecord('beta')).toThrow();
    } finally {
      manager?.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('duplicate and invalid tenant slugs are rejected', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-tenants-'));
    const manager = new TenantManager({ dir, embeddingProvider: hashProvider(32) });
    try {
      manager.createTenant('one');
      expect(() => manager.createTenant('one')).toThrow(/already exists/);
      expect(() => manager.createTenant('../escape')).toThrow(TypeError);
      expect(() => manager.createTenant('has space')).toThrow(TypeError);
      expect(() => manager.memory('nope')).toThrow();
    } finally {
      manager.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

// ------------------------------------------------------------------ registry

describe('SkillRegistry', () => {
  function setup(): { root: string; skillDir: string; cleanup: () => void } {
    const base = mkdtempSync(join(tmpdir(), 'rmemory-registry-'));
    const skillDir = join(base, 'harbor-deploy');
    mkdirSync(join(skillDir, 'scripts'), { recursive: true });
    writeFileSync(join(skillDir, 'SKILL.md'), '# Harbor Deploy\nRoll back with harbor rollback.\n');
    writeFileSync(join(skillDir, 'scripts', 'run.sh'), '#!/bin/sh\necho deploy\n');
    return { root: join(base, 'registry'), skillDir, cleanup: () => rmSync(base, { recursive: true, force: true }) };
  }

  test('publish, search, install round-trip with integrity verification', async () => {
    const { root, skillDir, cleanup } = setup();
    try {
      const registry = new SkillRegistry(root);
      const manifest = await registry.publish(skillDir, { version: '1.2.0' });
      expect(manifest.name).toBe('harbor-deploy');
      expect(manifest.description).toContain('Harbor Deploy');
      expect(manifest.files.map((f) => f.path)).toEqual(['SKILL.md', 'scripts/run.sh']);

      await expect(registry.publish(skillDir, { version: '1.2.0' })).rejects.toThrow(/already exists/);

      expect((await registry.search('harbor')).map((r) => r.name)).toEqual(['harbor-deploy']);
      expect((await registry.search('run.sh')).length).toBe(1);
      expect(await registry.versions('harbor-deploy')).toEqual(['1.2.0']);

      const target = join(root, '..', 'installed');
      const installed = await registry.install('harbor-deploy', '1.2.0', target);
      expect(installed.installedFiles).toEqual(['SKILL.md', 'scripts/run.sh']);
      expect(readFileSync(join(target, 'SKILL.md'), 'utf-8')).toContain('Harbor Deploy');

      // Tamper with the stored copy: install must refuse before writing.
      writeFileSync(join(root, 'harbor-deploy', '1.2.0', 'files', 'SKILL.md'), 'tampered\n');
      await expect(registry.install('harbor-deploy', '1.2.0', join(root, '..', 'installed2'))).rejects.toThrow(/integrity/);
    } finally {
      cleanup();
    }
  });

  test('latest skips yanked versions; yanked installs refused unless allowed', async () => {
    const { root, skillDir, cleanup } = setup();
    try {
      const registry = new SkillRegistry(root);
      await registry.publish(skillDir, { version: '1.2.0' });
      await registry.publish(skillDir, { version: '1.10.0' });
      expect((await registry.resolve('harbor-deploy', 'latest')).version).toBe('1.10.0');
      await registry.yank('harbor-deploy', '1.10.0');
      expect((await registry.resolve('harbor-deploy', 'latest')).version).toBe('1.2.0');
      await expect(registry.install('harbor-deploy', '1.10.0', join(root, '..', 'out'))).rejects.toThrow(/yanked/);
      const yanked = await registry.install('harbor-deploy', '1.10.0', join(root, '..', 'out'), { allowYanked: true });
      expect(yanked.manifest.yanked).toBe(true);
      const hits = await registry.search('harbor');
      expect(hits.find((h) => h.version === '1.2.0')?.yanked).toBe(false);
      expect(hits.find((h) => h.version === '1.10.0')?.yanked).toBe(true);
    } finally {
      cleanup();
    }
  });

  test('invalid names and versions are rejected', async () => {
    const { root, cleanup } = setup();
    try {
      const registry = new SkillRegistry(root);
      await expect(registry.versions('../escape')).rejects.toThrow(TypeError);
      await expect(registry.resolve('harbor-deploy', 'v1')).rejects.toThrow(TypeError);
    } finally {
      cleanup();
    }
  });
});

// ------------------------------------------------------------------ surfaces

describe('HTTP + MCP surfaces for sync/tenants/registry', () => {
  test('HTTP sync export/import, tenant quota, and registry routes work', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(64) });
    const tenantDir = mkdtempSync(join(tmpdir(), 'rmemory-http-tenants-'));
    const base = mkdtempSync(join(tmpdir(), 'rmemory-http-reg-'));
    const skillDir = join(base, 'demo-skill');
    mkdirSync(skillDir, { recursive: true });
    writeFileSync(join(skillDir, 'SKILL.md'), '# Demo Skill\nDoes demo things.\n');
    const tenants = new TenantManager({ dir: tenantDir, embeddingProvider: hashProvider(64) });
    const registry = new SkillRegistry(join(base, 'registry'));
    const server = createMemoryServer(mem, { tenants, registry });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;
    const baseUrl = `http://127.0.0.1:${port}`;
    try {
      await mem.remember({ content: 'http surface sync probe' });
      const exportRes = await fetch(`${baseUrl}/sync/export`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ sinceSeq: 0 }),
      });
      expect(exportRes.status).toBe(200);
      const delta = (await exportRes.json()) as { upserts: unknown[]; untilSeq: number };
      expect(delta.upserts.length).toBe(1);
      const importRes = await fetch(`${baseUrl}/sync/import`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ delta }),
      });
      const importResult = (await importRes.json()) as { applied: number; skipped: number; errors: string[] };
      expect(importResult.applied).toBe(0);
      expect(importResult.skipped).toBe(1);

      const createRes = await fetch(`${baseUrl}/tenants`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ slug: 'http-t', quotaMaxMemories: 1 }),
      });
      expect(createRes.status).toBe(201);
      const rememberRes = await fetch(`${baseUrl}/tenant/remember`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ slug: 'http-t', content: 'tenant http memory' }),
      });
      expect(rememberRes.status).toBe(201);
      const quotaRes = await fetch(`${baseUrl}/tenant/remember`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ slug: 'http-t', content: 'over quota' }),
      });
      expect(quotaRes.status).toBe(409);
      const listRes = await fetch(`${baseUrl}/tenants`);
      expect(((await listRes.json()) as Array<{ slug: string }>).map((t) => t.slug)).toEqual(['http-t']);

      const publishRes = await fetch(`${baseUrl}/registry/publish`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ dir: skillDir, version: '0.1.0' }),
      });
      expect(publishRes.status).toBe(201);
      const searchRes = await fetch(`${baseUrl}/registry/search?q=demo`);
      const hits = (await searchRes.json()) as Array<{ name: string }>;
      expect(hits.map((h) => h.name)).toEqual(['demo-skill']);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      tenants.close();
      cleanup();
      rmSync(tenantDir, { recursive: true, force: true });
      rmSync(base, { recursive: true, force: true });
    }
  });

  test('unconfigured HTTP tenant/registry routes answer 503', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(32) });
    const server = createMemoryServer(mem);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;
    try {
      const tenantsRes = await fetch(`http://127.0.0.1:${port}/tenants`);
      expect(tenantsRes.status).toBe(503);
      const registryRes = await fetch(`http://127.0.0.1:${port}/registry/search?q=x`);
      expect(registryRes.status).toBe(503);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      cleanup();
    }
  });

  test('MCP lists new tools and gates unconfigured tenant tools', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(32) });
    try {
      await mem.remember({ content: 'mcp sync probe memory' });
      const listRaw = await handleJsonRpc(mem, JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list' }));
      const tools = (listRaw?.result as { tools: Array<{ name: string }> }).tools.map((t) => t.name);
      expect(tools).toContain('sync_export');
      expect(tools).toContain('registry_search');
      expect(tools).toContain('tenant_list');

      const callRaw = await handleJsonRpc(
        mem,
        JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/call', params: { name: 'sync_export', arguments: { sinceSeq: 0 } } }),
      );
      const callResult = callRaw?.result as { content: Array<{ text: string }>; isError: boolean };
      expect(callResult.isError).toBe(false);
      // Read tools are fenced; unwrap before parsing the payload.
      const fenced = callResult.content[0].text;
      const unwrapped = fenced.replace(/^<r-memory-stored-data>\n/, '').replace(/\n<\/r-memory-stored-data>$/, '');
      expect(JSON.parse(unwrapped).upserts.length).toBe(1);

      const tenantRaw = await handleJsonRpc(
        mem,
        JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'tenant_list', arguments: {} } }),
      );
      const tenantResult = tenantRaw?.result as { content: Array<{ text: string }>; isError: boolean };
      expect(tenantResult.isError).toBe(true);
      expect(tenantResult.content[0].text).toContain('not configured');
    } finally {
      cleanup();
    }
  });
});

// ------------------------------------------------------------------ recall parity (gap #1)

describe('recall surface parity (mmr/jaccard, unified forwarding)', () => {
  async function seedCluster(mem: TestEngine['mem']): Promise<string> {
    await mem.remember({ content: 'deploy staging server alpha', tags: ['deploy'] });
    await mem.remember({ content: 'deploy staging server beta', tags: ['deploy'] });
    await mem.remember({ content: 'deploy staging server gamma', tags: ['deploy'] });
    return mem.remember({ content: 'lunch menu pizza pasta salad soup', tags: ['food'] });
  }

  test('HTTP /recall honors mmrLambda and rejects out-of-range values with 400', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(256) });
    const server = createMemoryServer(mem);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;
    const url = `http://127.0.0.1:${port}/recall`;
    try {
      const diverse = await seedCluster(mem);
      const post = (body: Record<string, unknown>) =>
        fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
      const plain = (await (await post({ query: 'deploy staging server', limit: 4 })).json()) as { results: Array<{ memory: { id: string } }> };
      const mmr = (await (await post({ query: 'deploy staging server', limit: 4, mmrLambda: 1 })).json()) as { results: Array<{ memory: { id: string } }> };
      expect(plain.results.slice(0, 3).every((h) => h.memory.id !== diverse)).toBe(true);
      expect(mmr.results[1].memory.id).toBe(diverse);
      const bad = await post({ query: 'deploy staging', mmrLambda: 7 });
      expect(bad.status).toBe(400);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      cleanup();
    }
  });

  test('MCP recall tool forwards mmrLambda and exposes it in the schema', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(256) });
    try {
      const diverse = await seedCluster(mem);
      const listRaw = await handleJsonRpc(mem, JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list' }));
      const recallTool = (listRaw?.result as { tools: Array<{ name: string; inputSchema: { properties: Record<string, unknown> } }> }).tools.find(
        (t) => t.name === 'recall',
      );
      expect(recallTool?.inputSchema.properties).toHaveProperty('mmrLambda');
      expect(recallTool?.inputSchema.properties).toHaveProperty('jaccardWeight');

      const callRaw = await handleJsonRpc(
        mem,
        JSON.stringify({
          jsonrpc: '2.0',
          id: 2,
          method: 'tools/call',
          params: { name: 'recall', arguments: { query: 'deploy staging server', limit: 4, mmrLambda: 1 } },
        }),
      );
      const result = callRaw?.result as { content: Array<{ text: string }>; isError: boolean };
      expect(result.isError).toBe(false);
      const unwrapped = result.content[0].text.replace(/^<r-memory-stored-data>\n/, '').replace(/\n<\/r-memory-stored-data>$/, '');
      const hits = JSON.parse(unwrapped) as Array<{ memory: { id: string } }>;
      expect(hits[1].memory.id).toBe(diverse);
    } finally {
      cleanup();
    }
  });

  test('recallUnified forwards mmrLambda and entities to the memory leg', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(256) });
    try {
      const diverse = await seedCluster(mem);
      const mmr = await mem.recallUnified({ query: 'deploy staging server', limit: 4, searchType: 'memory', mmrLambda: 1 });
      expect(mmr[1].memory?.id).toBe(diverse);
      const plain = await mem.recallUnified({ query: 'deploy staging server', limit: 4, searchType: 'memory' });
      expect(plain.slice(0, 3).every((h) => h.memory?.id !== diverse)).toBe(true);

      await mem.remember({ content: 'acme quarterly roadmap edi', entities: ['acme'] });
      const filtered = await mem.recallUnified({ query: 'roadmap', limit: 4, searchType: 'memory', entities: ['acme'] });
      expect(filtered.length).toBeGreaterThan(0);
      expect(filtered.every((h) => h.memory?.entities.includes('acme'))).toBe(true);
      const excluded = await mem.recallUnified({ query: 'roadmap', limit: 4, searchType: 'memory', entities: ['other-corp'] });
      expect(excluded.some((h) => h.memory?.entities.includes('acme'))).toBe(false);
    } finally {
      cleanup();
    }
  });
});

// ------------------------------------------------------------------ viewer panels (gap #3)

describe('viewer panels: sync, tenants, registry', () => {
  test('viewer APIs serve read-only sync/tenant/registry panels behind the token', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(64) });
    const tenantDir = mkdtempSync(join(tmpdir(), 'rmemory-viewer-tenants-'));
    const base = mkdtempSync(join(tmpdir(), 'rmemory-viewer-reg-'));
    const skillDir = join(base, 'demo-skill');
    mkdirSync(skillDir, { recursive: true });
    writeFileSync(join(skillDir, 'SKILL.md'), '# Demo Skill\nViewer registry probe.\n');
    const tenants = new TenantManager({ dir: tenantDir, embeddingProvider: hashProvider(64) });
    const registry = new SkillRegistry(join(base, 'registry'));
    tenants.createTenant('viewer-acme', { quotaMaxMemories: 5 });
    tenants.createTenant('viewer-suspended');
    tenants.suspendTenant('viewer-suspended');
    await tenants.remember('viewer-acme', { content: 'viewer tenant memory' });
    await registry.publish(skillDir, { version: '0.1.0' });
    await mem.remember({ content: 'viewer sync probe memory' });

    const server = createViewerServer(mem, { token: 'vsecret', tenants, registry });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;
    const baseUrl = `http://127.0.0.1:${port}`;
    const authed = (path: string) => fetch(`${baseUrl}${path}`, { headers: { 'x-rmem-token': 'vsecret' } });
    try {
      const unauthed = await fetch(`${baseUrl}/api/tenants`);
      expect(unauthed.status).toBe(401);

      const page = await (await authed('/')).text();
      expect(page).toContain('id="sync-panel"');
      expect(page).toContain('id="tenants"');
      expect(page).toContain('id="reg-q"');

      const watermark = (await (await authed('/api/sync/watermark')).json()) as { watermark: number };
      expect(watermark.watermark).toBeGreaterThan(0);
      const delta = (await (await authed('/api/sync/delta?since=0')).json()) as {
        upserts: number; deletes: number; upsertIds: string[]; truncated: boolean;
      };
      expect(delta.upserts).toBeGreaterThan(0);
      expect(delta.upsertIds.length).toBe(delta.upserts);
      expect(delta.truncated).toBe(false);

      const tenantData = (await (await authed('/api/tenants')).json()) as {
        configured: boolean;
        tenants: Array<{ slug: string; status: string; memories: number | null }>;
      };
      expect(tenantData.configured).toBe(true);
      const acme = tenantData.tenants.find((t) => t.slug === 'viewer-acme');
      expect(acme?.status).toBe('active');
      expect(acme?.memories).toBe(1);
      const suspended = tenantData.tenants.find((t) => t.slug === 'viewer-suspended');
      expect(suspended?.status).toBe('suspended');
      expect(suspended?.memories).toBeNull();

      const registryData = (await (await authed('/api/registry?q=demo')).json()) as {
        configured: boolean; results: Array<{ name: string }>;
      };
      expect(registryData.configured).toBe(true);
      expect(registryData.results.map((r) => r.name)).toEqual(['demo-skill']);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      tenants.close();
      cleanup();
      rmSync(tenantDir, { recursive: true, force: true });
      rmSync(base, { recursive: true, force: true });
    }
  });

  test('viewer without tenants/registry configured reports configured=false', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(32) });
    const server = createViewerServer(mem, { token: 'vsecret' });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;
    try {
      const headers = { 'x-rmem-token': 'vsecret' };
      const tenantsRes = (await (await fetch(`http://127.0.0.1:${port}/api/tenants`, { headers })).json()) as { configured: boolean; tenants: unknown[] };
      expect(tenantsRes.configured).toBe(false);
      expect(tenantsRes.tenants).toEqual([]);
      const registryRes = (await (await fetch(`http://127.0.0.1:${port}/api/registry?q=x`, { headers })).json()) as { configured: boolean; results: unknown[] };
      expect(registryRes.configured).toBe(false);
      expect(registryRes.results).toEqual([]);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      cleanup();
    }
  });
});

// ------------------------------------------------------------------ per-tenant tokens (gap #4)

describe('per-tenant HTTP tokens', () => {
  test('parseTenantTokensEnv parses slug:token pairs and rejects malformed input', () => {
    expect(parseTenantTokensEnv('acme:tok-a, beta:tok-b')).toEqual({ acme: 'tok-a', beta: 'tok-b' });
    expect(parseTenantTokensEnv('')).toEqual({});
    expect(() => parseTenantTokensEnv('no-colon-here')).toThrow(TypeError);
    expect(() => parseTenantTokensEnv('acme:')).toThrow(TypeError);
    expect(() => parseTenantTokensEnv('acme:same,beta:same')).toThrow(/Duplicate token/);
    expect(() => parseTenantTokensEnv('acme:x,acme:y')).toThrow(/Duplicate slug/);
  });

  test('tenant token is scoped to its own tenant; admin and readonly keep their scopes', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(64) });
    const tenantDir = mkdtempSync(join(tmpdir(), 'rmemory-tenant-tokens-'));
    const tenants = new TenantManager({ dir: tenantDir, embeddingProvider: hashProvider(64) });
    tenants.createTenant('acme');
    tenants.createTenant('beta');
    const server = createMemoryServer(mem, {
      authToken: 'admin-tok',
      readOnlyToken: 'ro-tok',
      tenants,
      tenantTokens: { acme: 'tok-acme' },
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;
    const baseUrl = `http://127.0.0.1:${port}`;
    const call = (path: string, token?: string, init: RequestInit = {}) =>
      fetch(`${baseUrl}${path}`, { ...init, headers: { 'content-type': 'application/json', ...(token ? { authorization: `Bearer ${token}` } : {}) } });
    const post = (path: string, token: string | undefined, body: Record<string, unknown>) =>
      call(path, token, { method: 'POST', body: JSON.stringify(body) });
    try {
      expect((await call('/tenants')).status).toBe(401);

      // Tenant token: filtered list, own writes/stats only, no operator or global routes.
      const acmeList = (await (await call('/tenants', 'tok-acme')).json()) as Array<{ slug: string }>;
      expect(acmeList.map((t) => t.slug)).toEqual(['acme']);
      expect((await post('/tenant/remember', 'tok-acme', { slug: 'acme', content: 'acme via token' })).status).toBe(201);
      expect((await post('/tenant/remember', 'tok-acme', { slug: 'beta', content: 'cross-tenant write' })).status).toBe(403);
      expect((await call('/tenant/stats?slug=acme', 'tok-acme')).status).toBe(200);
      expect((await call('/tenant/stats?slug=beta', 'tok-acme')).status).toBe(403);
      expect((await post('/tenant/suspend', 'tok-acme', { slug: 'acme' })).status).toBe(403);
      expect((await post('/remember', 'tok-acme', { content: 'global route' })).status).toBe(403);
      expect((await call('/stats', 'tok-acme')).status).toBe(403);

      // Admin token: operator scope intact.
      const adminList = (await (await call('/tenants', 'admin-tok')).json()) as Array<{ slug: string }>;
      expect(adminList.map((t) => t.slug)).toEqual(['acme', 'beta']);
      expect((await post('/tenant/suspend', 'admin-tok', { slug: 'beta' })).status).toBe(200);
      expect((await post('/tenant/reactivate', 'admin-tok', { slug: 'beta' })).status).toBe(200);

      // Read-only token: sees all tenants, cannot write.
      expect((await call('/tenants', 'ro-tok')).status).toBe(200);
      expect((await post('/tenant/remember', 'ro-tok', { slug: 'acme', content: 'readonly write' })).status).toBe(403);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      tenants.close();
      cleanup();
      rmSync(tenantDir, { recursive: true, force: true });
    }
  });
});

// ------------------------------------------------------------------ advanced sync: transport + scheduler + convergence

describe('advanced sync (transport, scheduler, convergence)', () => {
  test('watermark stores and env config', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-sync-state-'));
    try {
      const path = join(dir, 'state.json');
      const store = new FileSyncWatermarkStore(path);
      expect(await store.load()).toEqual({ pushedSeq: 0, pulledSeq: 0 });
      await store.save({ pushedSeq: 7, pulledSeq: 3 });
      expect(await new FileSyncWatermarkStore(path).load()).toEqual({ pushedSeq: 7, pulledSeq: 3 });
      writeFileSync(path, 'not json');
      expect(await store.load()).toEqual({ pushedSeq: 0, pulledSeq: 0 });

      expect(syncConfigFromEnv({}, 'x.db')).toBeNull();
      const fileCfg = syncConfigFromEnv({ RMEM_SYNC_DIR: '/mailbox', RMEM_SYNC_INTERVAL_MS: '5000' }, 'x.db');
      expect(fileCfg?.intervalMs).toBe(5000);
      expect(fileCfg?.transport).toBeInstanceOf(FileSyncTransport);
      const peerCfg = syncConfigFromEnv({ RMEM_SYNC_DIR: '/mailbox', RMEM_SYNC_PEER_URL: 'http://peer:8767/' }, 'x.db');
      expect(peerCfg?.transport).toBeInstanceOf(HttpSyncTransport);
      expect(peerCfg?.intervalMs).toBe(60_000);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test('file mailbox transport syncs both directions and acks applied deltas', async () => {
    const a = makeEngine({ provider: hashProvider(64) });
    const b = makeEngine({ provider: hashProvider(64) });
    const mailbox = mkdtempSync(join(tmpdir(), 'rmemory-mailbox-'));
    const transportA = new FileSyncTransport({ sendDir: join(mailbox, 'to-b'), receiveDir: join(mailbox, 'to-a') });
    const transportB = new FileSyncTransport({ sendDir: join(mailbox, 'to-a'), receiveDir: join(mailbox, 'to-b') });
    const stateA = new FileSyncWatermarkStore(join(mailbox, 'a-state.json'));
    const stateB = new FileSyncWatermarkStore(join(mailbox, 'b-state.json'));
    try {
      const id = await a.mem.remember({ content: 'file transport probe one' });
      const pushed = await a.mem.syncPushOnce(transportA, stateA);
      expect(pushed.pushed).toBe(1);
      const pulled = await b.mem.syncPullOnce(transportB, stateB);
      expect(pulled.pulled?.applied).toBe(1);
      expect((await b.mem.recall({ query: 'file transport probe' })).some((h) => h.memory.id === id)).toBe(true);

      const again = await b.mem.syncPullOnce(transportB, stateB);
      expect(again.pulled).toBeNull();

      await sleep(10);
      await b.mem.update(id, { content: 'file transport probe updated' });
      await b.mem.remember({ content: 'second file transport memory' });
      await b.mem.syncPushOnce(transportB, stateB);
      const back = await a.mem.syncPullOnce(transportA, stateA);
      expect((back.pulled?.updated ?? 0) + (back.pulled?.applied ?? 0)).toBeGreaterThanOrEqual(2);
      expect((await a.mem.get(id))?.content).toBe('file transport probe updated');
      expect(readdirSync(join(mailbox, 'to-a'))).toEqual([]);
    } finally {
      a.cleanup();
      b.cleanup();
      rmSync(mailbox, { recursive: true, force: true });
    }
  });

  test('HTTP transport pushes to and pulls from a peer server', async () => {
    const a = makeEngine({ provider: hashProvider(64) });
    const b = makeEngine({ provider: hashProvider(64) });
    const serverB = createMemoryServer(b.mem);
    await new Promise<void>((resolve) => serverB.listen(0, '127.0.0.1', resolve));
    const port = (serverB.address() as { port: number }).port;
    const transportA = new HttpSyncTransport({ baseUrl: `http://127.0.0.1:${port}` });
    const stateA = new MemorySyncWatermarkStore();
    try {
      const id = await a.mem.remember({ content: 'http transport probe memory' });
      const pushed = await a.mem.syncPushOnce(transportA, stateA);
      expect(pushed.pushed).toBe(1);
      expect((await b.mem.get(id))?.content).toBe('http transport probe memory');

      await b.mem.remember({ content: 'peer originated http memory' });
      const pulled = await a.mem.syncPullOnce(transportA, stateA);
      expect(pulled.received).toBe(1);
      expect((await a.mem.recall({ query: 'peer originated http' })).length).toBeGreaterThan(0);

      const dead = new HttpSyncTransport({ baseUrl: 'http://127.0.0.1:1' });
      await expect(dead.receive(0)).rejects.toThrow();
    } finally {
      await new Promise<void>((resolve) => serverB.close(() => resolve()));
      a.cleanup();
      b.cleanup();
    }
  });

  test('scheduler pushes automatically until stopped', async () => {
    const a = makeEngine({ provider: hashProvider(64) });
    const b = makeEngine({ provider: hashProvider(64) });
    const mailbox = mkdtempSync(join(tmpdir(), 'rmemory-sched-'));
    const transportA = new FileSyncTransport({ sendDir: join(mailbox, 'to-b'), receiveDir: join(mailbox, 'to-a') });
    const transportB = new FileSyncTransport({ sendDir: join(mailbox, 'to-a'), receiveDir: join(mailbox, 'to-b') });
    const stateA = new MemorySyncWatermarkStore();
    const stateB = new MemorySyncWatermarkStore();
    let stop: (() => void) | null = null;
    try {
      const id = await a.mem.remember({ content: 'scheduler probe memory' });
      stop = a.mem.startSync(transportA, { intervalMs: 25, watermarkStore: stateA, runImmediately: true });
      let found = false;
      for (let attempt = 0; attempt < 40 && !found; attempt++) {
        await b.mem.syncPullOnce(transportB, stateB);
        found = (await b.mem.get(id)) !== null;
        if (!found) await sleep(50);
      }
      expect(found).toBe(true);
    } finally {
      stop?.();
      a.cleanup();
      b.cleanup();
      rmSync(mailbox, { recursive: true, force: true });
    }
  });

  test('concurrent edits converge: later version wins both ways, ties break by hash in any order', async () => {
    const a = makeEngine({ provider: hashProvider(64) });
    const b = makeEngine({ provider: hashProvider(64) });
    const c = makeEngine({ provider: hashProvider(64) });
    const d = makeEngine({ provider: hashProvider(64) });
    try {
      const id = await a.mem.remember({ content: 'convergent base content' });
      const baseDelta = a.mem.exportDelta({ sinceSeq: 0 });
      await b.mem.importDelta(baseDelta);
      const watermark = a.mem.syncWatermark();

      await sleep(10);
      await a.mem.update(id, { content: 'edit alpha from a' });
      await sleep(10);
      await b.mem.update(id, { content: 'edit beta from b' });
      const deltaA = a.mem.exportDelta({ sinceSeq: watermark });
      const deltaB = b.mem.exportDelta({ sinceSeq: watermark });

      // Direct peers: the later version (b) must win on both sides.
      await b.mem.importDelta(deltaA);
      await a.mem.importDelta(deltaB);
      expect((await a.mem.get(id))?.content).toBe('edit beta from b');
      expect((await b.mem.get(id))?.content).toBe('edit beta from b');

      // Fresh importers with equalized version clocks: hash tie-break makes
      // application order irrelevant.
      const tieAt = Math.max(...deltaA.upserts.map((u) => u.entry.updatedAt), ...deltaB.upserts.map((u) => u.entry.updatedAt));
      for (const delta of [deltaA, deltaB]) {
        for (const upsert of delta.upserts) upsert.entry.updatedAt = tieAt;
      }
      await c.mem.importDelta(baseDelta);
      await c.mem.importDelta(deltaA);
      await c.mem.importDelta(deltaB);
      await d.mem.importDelta(baseDelta);
      await d.mem.importDelta(deltaB);
      await d.mem.importDelta(deltaA);
      const cContent = (await c.mem.get(id))?.content;
      const dContent = (await d.mem.get(id))?.content;
      expect(cContent).toBe(dContent);
      expect(['edit alpha from a', 'edit beta from b']).toContain(cContent);
      // Re-applying everything is a no-op (idempotent convergence).
      await c.mem.importDelta(deltaA);
      await c.mem.importDelta(deltaB);
      expect((await c.mem.get(id))?.content).toBe(cContent);
    } finally {
      a.cleanup();
      b.cleanup();
      c.cleanup();
      d.cleanup();
    }
  });
});

// ------------------------------------------------------------------ per-field CRDT merge

describe('per-field CRDT merge (v2 deltas)', () => {
  test('concurrent edits to different fields merge instead of winner-takes-all', async () => {
    const a = makeEngine({ provider: hashProvider(64) });
    const b = makeEngine({ provider: hashProvider(64) });
    try {
      const id = await a.mem.remember({ content: 'crdt base content', tags: ['base'], importance: 0.5 });
      await b.mem.importDelta(a.mem.exportDelta({ sinceSeq: 0 }));
      const watermark = a.mem.syncWatermark();

      await sleep(10);
      await a.mem.update(id, { content: 'alpha edited the content' });
      await sleep(10);
      await b.mem.update(id, { tags: ['beta-tag'], importance: 0.9 });
      const deltaA = a.mem.exportDelta({ sinceSeq: watermark });
      const deltaB = b.mem.exportDelta({ sinceSeq: watermark });

      await b.mem.importDelta(deltaA);
      await a.mem.importDelta(deltaB);

      for (const engine of [a.mem, b.mem]) {
        const merged = await engine.get(id);
        expect(merged?.content).toBe('alpha edited the content');
        expect(merged?.tags).toEqual(['beta-tag']);
        expect(merged?.importance).toBe(0.9);
      }
    } finally {
      a.cleanup();
      b.cleanup();
    }
  });

  test('same-field concurrent edits resolve to the later version on both peers', async () => {
    const a = makeEngine({ provider: hashProvider(64) });
    const b = makeEngine({ provider: hashProvider(64) });
    try {
      const id = await a.mem.remember({ content: 'same field base' });
      await b.mem.importDelta(a.mem.exportDelta({ sinceSeq: 0 }));
      const watermark = a.mem.syncWatermark();

      await sleep(10);
      await a.mem.update(id, { content: 'same field alpha' });
      await sleep(10);
      await b.mem.update(id, { content: 'same field beta' });
      const deltaA = a.mem.exportDelta({ sinceSeq: watermark });
      const deltaB = b.mem.exportDelta({ sinceSeq: watermark });

      const bResult = await b.mem.importDelta(deltaA);
      expect(bResult.conflicts).toBeGreaterThanOrEqual(1);
      await a.mem.importDelta(deltaB);
      expect((await a.mem.get(id))?.content).toBe('same field beta');
      expect((await b.mem.get(id))?.content).toBe('same field beta');
    } finally {
      a.cleanup();
      b.cleanup();
    }
  });

  test('soft-delete vs concurrent edit merges field-wise (edit kept, row stays deleted)', async () => {
    const a = makeEngine({ provider: hashProvider(64) });
    const b = makeEngine({ provider: hashProvider(64) });
    try {
      const id = await a.mem.remember({ content: 'delete me maybe not' });
      await b.mem.importDelta(a.mem.exportDelta({ sinceSeq: 0 }));
      const watermark = a.mem.syncWatermark();

      await sleep(10);
      a.mem.forget(id);
      await sleep(10);
      await b.mem.update(id, { content: 'edited while you deleted' });
      const deltaA = a.mem.exportDelta({ sinceSeq: watermark });
      const deltaB = b.mem.exportDelta({ sinceSeq: watermark });

      await b.mem.importDelta(deltaA);
      await a.mem.importDelta(deltaB);

      for (const engine of [a.mem, b.mem]) {
        const merged = await engine.get(id);
        expect(merged?.content).toBe('edited while you deleted');
        expect(merged?.deprecatedAt).not.toBeNull();
      }
    } finally {
      a.cleanup();
      b.cleanup();
    }
  });

  test('error policy throws when both peers edited the same field', async () => {
    const a = makeEngine({ provider: hashProvider(64) });
    const b = makeEngine({ provider: hashProvider(64) });
    try {
      const id = await a.mem.remember({ content: 'error policy base' });
      await b.mem.importDelta(a.mem.exportDelta({ sinceSeq: 0 }));
      const watermark = a.mem.syncWatermark();

      await sleep(10);
      await a.mem.update(id, { content: 'error policy alpha' });
      await sleep(10);
      await b.mem.update(id, { content: 'error policy beta' });
      const deltaA = a.mem.exportDelta({ sinceSeq: watermark });
      await expect(b.mem.importDelta(deltaA, { onConflict: 'error' })).rejects.toThrow(SyncConflictError);
      expect((await b.mem.get(id))?.content).toBe('error policy beta');
    } finally {
      a.cleanup();
      b.cleanup();
    }
  });

  test('v1 whole-row deltas still import through the legacy path', async () => {
    const a = makeEngine({ provider: hashProvider(64) });
    const b = makeEngine({ provider: hashProvider(64) });
    try {
      const delta = a.mem.exportDelta({ sinceSeq: 0 });
      await a.mem.remember({ content: 'legacy delta target row' });
      const legacy = a.mem.exportDelta({ sinceSeq: 0 });
      // Downgrade to a v1-shaped delta (no fieldVersions) and import.
      const v1 = {
        version: 1 as const,
        exportedAt: legacy.exportedAt,
        sinceSeq: legacy.sinceSeq,
        untilSeq: legacy.untilSeq,
        upserts: legacy.upserts.map((u) => ({ entry: u.entry, deleted: u.deleted })),
        deletes: legacy.deletes,
      };
      expect(v1.version).toBe(1);
      void delta;
      const result = await b.mem.importDelta(v1);
      expect(result.applied).toBeGreaterThan(0);
      expect((await b.mem.recall({ query: 'legacy delta target' })).length).toBeGreaterThan(0);
    } finally {
      a.cleanup();
      b.cleanup();
    }
  });
});

// ------------------------------------------------------------------ registry signing + remote transport + upload

describe('registry signing, upload, and remote install', () => {
  test('signed manifests verify; tamper and wrong keys are rejected', async () => {
    const base = mkdtempSync(join(tmpdir(), 'rmemory-reg-sign-'));
    const skillDir = join(base, 'sign-skill');
    mkdirSync(skillDir, { recursive: true });
    writeFileSync(join(skillDir, 'SKILL.md'), '# Signed Skill\n');
    const otherDir = join(base, 'unsigned-skill');
    mkdirSync(otherDir, { recursive: true });
    writeFileSync(join(otherDir, 'SKILL.md'), '# Unsigned Skill\n');
    try {
      const keys = generateRegistrySigningKey();
      const wrong = generateRegistrySigningKey();
      const registry = new SkillRegistry(join(base, 'registry'));
      const manifest = await registry.publish(skillDir, { version: '1.0.0', signingKeyPem: keys.privateKeyPem });
      expect(manifest.signature?.algo).toBe('ed25519');
      expect(manifest.signature?.keyId).toBe(keys.keyId);
      expect(verifyManifestSignature(manifest, [keys.publicKeyPem])).toBe(true);
      expect(verifyManifestSignature(manifest, [wrong.publicKeyPem])).toBe(false);
      expect(verifyManifestSignature({ ...manifest, description: 'tampered' }, [keys.publicKeyPem])).toBe(false);

      const installed = await registry.install('sign-skill', '1.0.0', join(base, 'out'), { trustedPublicKeys: [keys.publicKeyPem] });
      expect(installed.installedFiles).toEqual(['SKILL.md']);
      await expect(registry.install('sign-skill', '1.0.0', join(base, 'out2'), { trustedPublicKeys: [wrong.publicKeyPem] })).rejects.toThrow(/signature/);

      await registry.publish(otherDir, { version: '1.0.0' });
      await expect(registry.install('unsigned-skill', '1.0.0', join(base, 'out3'), { requireSignature: true })).rejects.toThrow(/unsigned/);
      // Require-signature without any trusted keys is a configuration error, not a silent pass.
      await expect(registry.install('sign-skill', '1.0.0', join(base, 'out4'), { requireSignature: true })).rejects.toThrow(/trustedPublicKeys/);
    } finally {
      rmSync(base, { recursive: true, force: true });
    }
  });

  test('HTTP upload + file download + RemoteSkillRegistry install round-trip (with signature)', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(32) });
    const base = mkdtempSync(join(tmpdir(), 'rmemory-reg-remote-'));
    const registry = new SkillRegistry(join(base, 'registry'));
    const server = createMemoryServer(mem, { registry });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;
    const baseUrl = `http://127.0.0.1:${port}`;
    const keys = generateRegistrySigningKey();
    try {
      const uploadRes = await fetch(`${baseUrl}/registry/upload`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          name: 'remote-skill',
          version: '2.0.0',
          signingKeyPem: keys.privateKeyPem,
          files: [
            { path: 'SKILL.md', contentBase64: Buffer.from('# Remote Skill\nuploaded over http\n').toString('base64') },
            { path: 'scripts/run.sh', contentBase64: Buffer.from('#!/bin/sh\necho remote\n').toString('base64') },
          ],
        }),
      });
      expect(uploadRes.status).toBe(201);
      const manifest = (await uploadRes.json()) as { name: string; signature?: { keyId: string } };
      expect(manifest.signature?.keyId).toBe(keys.keyId);

      const traversal = await fetch(`${baseUrl}/registry/file?name=remote-skill&version=2.0.0&path=${encodeURIComponent('../manifest.json')}`);
      expect(traversal.status).toBe(400);

      const remote = new RemoteSkillRegistry({ baseUrl });
      expect((await remote.search('remote')).map((r) => r.name)).toEqual(['remote-skill']);
      expect((await remote.list('remote-skill')).map((m) => m.version)).toEqual(['2.0.0']);

      const target = join(base, 'installed');
      const installed = await remote.install('remote-skill', 'latest', target, { trustedPublicKeys: [keys.publicKeyPem], requireSignature: true });
      expect(installed.installedFiles).toEqual(['SKILL.md', 'scripts/run.sh']);
      expect(readFileSync(join(target, 'SKILL.md'), 'utf-8')).toContain('uploaded over http');

      await expect(
        remote.install('remote-skill', '2.0.0', join(base, 'installed2'), { trustedPublicKeys: [generateRegistrySigningKey().publicKeyPem] }),
      ).rejects.toThrow(/signature/);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      cleanup();
      rmSync(base, { recursive: true, force: true });
    }
  });

  test('MCP registry_upload + trusted install round-trip', async () => {
    const { mem, cleanup } = makeEngine({ provider: hashProvider(32) });
    const base = mkdtempSync(join(tmpdir(), 'rmemory-reg-mcp-'));
    const registry = new SkillRegistry(join(base, 'registry'));
    const keys = generateRegistrySigningKey();
    const options = { registry };
    try {
      const uploadRaw = await handleJsonRpc(
        mem,
        JSON.stringify({
          jsonrpc: '2.0',
          id: 1,
          method: 'tools/call',
          params: {
            name: 'registry_upload',
            arguments: {
              name: 'mcp-skill',
              version: '0.3.0',
              signingKeyPem: keys.privateKeyPem,
              files: [{ path: 'SKILL.md', contentBase64: Buffer.from('# MCP Skill\n').toString('base64') }],
            },
          },
        }),
        options,
      );
      const uploadResult = uploadRaw?.result as { content: Array<{ text: string }>; isError: boolean };
      expect(uploadResult.isError).toBe(false);
      expect(JSON.parse(uploadResult.content[0].text).name).toBe('mcp-skill');

      const target = join(base, 'installed');
      const installRaw = await handleJsonRpc(
        mem,
        JSON.stringify({
          jsonrpc: '2.0',
          id: 2,
          method: 'tools/call',
          params: {
            name: 'registry_install',
            arguments: { name: 'mcp-skill', version: '0.3.0', targetDir: target, trustedPublicKeys: [keys.publicKeyPem], requireSignature: true },
          },
        }),
        options,
      );
      const installResult = installRaw?.result as { content: Array<{ text: string }>; isError: boolean };
      expect(installResult.isError).toBe(false);
      expect(readFileSync(join(target, 'SKILL.md'), 'utf-8')).toContain('MCP Skill');
    } finally {
      cleanup();
      rmSync(base, { recursive: true, force: true });
    }
  });
});
