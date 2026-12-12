import { afterEach, describe, expect, it } from 'bun:test';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { memoryTier } from '../src/core/scoring.js';
import { detectSecretKinds, maskSecrets } from '../src/core/privacy.js';
import { connectAgent, disconnectAgent } from '../src/surfaces/agent-config.js';
import { loadSurfaceConfig, parseTomlSubset, resolveSurfaceSettings } from '../src/surfaces/config-file.js';
import { sessionStartContext, userPromptContext } from '../src/surfaces/hook.js';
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

describe('privacy boundary conditions (mutation-hardening)', () => {
  it('clean text yields no kinds and zero count', () => {
    expect(detectSecretKinds('ordinary text about lanterns and gardens')).toEqual([]);
    const masked = maskSecrets('ordinary text about lanterns and gardens');
    expect(masked.kinds).toEqual([]);
    expect(masked.count).toBe(0);
    expect(masked.text).toBe('ordinary text about lanterns and gardens');
  });

  it('high-entropy gate: 32-char mixed token detected, 31-char not', () => {
    const token32 = 'Ab1'.repeat(11).slice(0, 32);
    expect(token32).toHaveLength(32);
    expect(detectSecretKinds(`value ${token32} end`)).toContain('high-entropy');
    const token31 = token32.slice(0, 31);
    expect(detectSecretKinds(`value ${token31} end`)).not.toContain('high-entropy');
    // hex digest (lowercase+digits only) stays untouched
    expect(detectSecretKinds('hash abcdef0123456789abcdef0123456789ab end')).not.toContain('high-entropy');
  });
});

describe('memory tier labels', () => {
  it('derives hot/warm/cold from pin and access signal', () => {
    expect(memoryTier({ pinned: true, accessCount: 0, recallCount: 0 })).toBe('hot');
    expect(memoryTier({ pinned: false, accessCount: 10, recallCount: 0 })).toBe('hot');
    expect(memoryTier({ pinned: false, accessCount: 1, recallCount: 0 })).toBe('warm');
    expect(memoryTier({ pinned: false, accessCount: 0, recallCount: 4 })).toBe('warm');
    expect(memoryTier({ pinned: false, accessCount: 0, recallCount: 0 })).toBe('cold');
  });

  it('populates tier on stored reads and reacts to pin/access', async () => {
    const mem = engine();
    const id = await mem.remember({ content: 'tier subject fact' });
    expect(mem.get(id)?.tier).toBe('warm'); // the get above recorded one access
    await mem.pin(id);
    expect(mem.get(id)?.tier).toBe('hot');
    const fresh = await mem.remember({ content: ' untouched tier fact' });
    const listed = mem.list({ limit: 10 }).find((m) => m.id === fresh);
    expect(listed?.tier).toBe('cold');
  });
});

describe('jaccard rerank', () => {
  it('promotes the hit with greater query-token overlap under vector strategy', async () => {
    const mem = engine({ provider: fixedQueryProvider(unitVector(0, 16)) });
    const first = await mem.remember({ content: 'alpha beta' });
    const second = await mem.remember({ content: 'alpha beta gamma delta epsilon zeta' });
    const query = 'alpha beta gamma delta epsilon zeta';
    const plain = await mem.recall({ query, strategy: 'vector', limit: 2 });
    expect(plain.map((h) => h.memory.id)).toContain(first);
    const reranked = await mem.recall({ query, strategy: 'vector', limit: 2, jaccardWeight: 5, explain: true });
    expect(reranked[0].memory.id).toBe(second);
    expect(reranked[0].explain?.jaccardBoost).toBeGreaterThan(0);
    expect(reranked[0].explain?.jaccardBoost).toBeGreaterThan(reranked[1].explain?.jaccardBoost ?? 0);
  });

  it('validates jaccardWeight and mmrLambda ranges', async () => {
    const mem = engine();
    await mem.remember({ content: 'range check fact' });
    await expect(mem.recall({ query: 'range', jaccardWeight: -1 })).rejects.toThrow(RangeError);
    await expect(mem.recall({ query: 'range', jaccardWeight: 99 })).rejects.toThrow(RangeError);
    await expect(mem.recall({ query: 'range', mmrLambda: 2 })).rejects.toThrow(RangeError);
    await expect(mem.recall({ query: 'range', mmrLambda: -0.5 })).rejects.toThrow(RangeError);
  });
});

describe('MMR diversification', () => {
  it('demotes near-duplicates when lambda is high', async () => {
    const mem = engine({ provider: hashProvider(64) });
    const a = await mem.remember({ content: 'alpha beta gamma delta epsilon zeta eta theta' });
    const b = await mem.remember({ content: 'alpha beta gamma delta epsilon zeta eta theta iota' });
    const c = await mem.remember({ content: 'alpha beta gardening tools watering cans soil' });

    const pure = await mem.recall({ query: 'alpha beta gamma', limit: 3 });
    const pureIds = pure.map((h) => h.memory.id);
    // without MMR the near-duplicate pair occupies the top ranks together
    expect(new Set(pureIds.slice(0, 2))).toEqual(new Set([a, b]));

    const diverse = await mem.recall({ query: 'alpha beta gamma', limit: 3, mmrLambda: 0.9 });
    const diverseIds = diverse.map((h) => h.memory.id);
    expect(diverseIds[0]).toBe(pureIds[0]);
    expect(diverseIds[1]).toBe(c);
    expect(diverseIds).not.toEqual(pureIds);
  });

  it('config file precedence: flag > env > toml file', () => {
    const home = mkdtempSync(join(tmpdir(), 'rmemory-cfg-'));
    cleanups.push(() => rmSync(home, { recursive: true, force: true }));
    const cfgPath = join(home, 'r-memory.toml');
    writeFileSync(
      cfgPath,
      '# comment\ndb = "file.db"\nprovider = "fake"\nann = true\n\n[server]\nhost = "0.0.0.0"\nport = 9999\n\n[recall]\nsalience_weight = 0.25\n',
      'utf8',
    );
    const loaded = loadSurfaceConfig({ RMEM_CONFIG: cfgPath }, home, home);
    expect(loaded.db).toBe('file.db');
    expect(loaded.provider).toBe('fake');
    expect(loaded.ann).toBe(true);
    expect(loaded.host).toBe('0.0.0.0');
    expect(loaded.port).toBe(9999);
    expect(loaded.recallSalienceWeight).toBe(0.25);

    const resolved = resolveSurfaceSettings({ dbPath: 'flag.db' }, { RMEM_DB: 'env.db' }, loaded);
    expect(resolved.dbPath).toBe('flag.db');
    const envWins = resolveSurfaceSettings({}, { RMEM_DB: 'env.db' }, loaded);
    expect(envWins.dbPath).toBe('env.db');
    const fileWins = resolveSurfaceSettings({}, {}, loaded);
    expect(fileWins.dbPath).toBe('file.db');
    expect(fileWins.provider).toBe('fake');
    expect(() => parseTomlSubset('not valid at all')).toThrow(/Invalid config line/);
  });

  it('connect --hooks wires Claude SessionStart/UserPromptSubmit and disconnect removes only ours', async () => {
    const home = mkdtempSync(join(tmpdir(), 'rmemory-hooks-'));
    cleanups.push(() => rmSync(home, { recursive: true, force: true }));
    const settingsPath = join(home, '.claude', 'settings.json');
    const { mkdirSync } = await import('node:fs');
    mkdirSync(join(home, '.claude'), { recursive: true });
    writeFileSync(settingsPath, JSON.stringify({ hooks: { Stop: [{ hooks: [{ type: 'command', command: 'user-own-hook' }] }] } }), 'utf8');

    const res = connectAgent('claude-code', { home, hooks: true });
    expect(res.changed).toBe(true);
    expect(res.hooksChanged).toBe(true);
    let settings = JSON.parse(await Bun.file(settingsPath).text()) as { hooks: Record<string, Array<{ hooks: Array<{ command: string }> }>> };
    expect(settings.hooks.SessionStart[0].hooks[0].command).toContain('hook claude-session-start');
    expect(settings.hooks.UserPromptSubmit[0].hooks[0].command).toContain('hook claude-user-prompt');
    expect(settings.hooks.Stop[0].hooks[0].command).toBe('user-own-hook');

    const again = connectAgent('claude-code', { home, hooks: true });
    expect(again.hooksChanged).toBe(false);

    disconnectAgent('claude-code', { home });
    settings = JSON.parse(await Bun.file(settingsPath).text()) as typeof settings;
    expect(settings.hooks.SessionStart).toBeUndefined();
    expect(settings.hooks.Stop[0].hooks[0].command).toBe('user-own-hook');
    const claudeJson = JSON.parse(await Bun.file(join(home, '.claude.json')).text()) as { mcpServers?: Record<string, unknown> };
    expect(claudeJson.mcpServers?.['r-memory']).toBeUndefined();
  });

  it('hook contexts recall project/prompt memories', async () => {
    const mem = engine({ provider: hashProvider(32) });
    await mem.remember({ content: 'deploy pipeline freeze window fact', tags: ['deploy'] });
    const start = await sessionStartContext(mem, { cwd: 'D:/work/deploy' });
    expect(start).toContain('deploy pipeline freeze');
    const prompt = await userPromptContext(mem, { prompt: 'when is the deploy freeze?' });
    expect(prompt).toContain('deploy');
    expect(await userPromptContext(mem, { prompt: '   ' })).toBe('');
  });

  it('mmrLambda 0 keeps pure relevance order', async () => {
    const mem = engine({ provider: hashProvider(64) });
    await mem.remember({ content: 'alpha beta gamma delta' });
    await mem.remember({ content: 'alpha beta gardening tools' });
    const plain = await mem.recall({ query: 'alpha beta', limit: 2 });
    const zero = await mem.recall({ query: 'alpha beta', limit: 2, mmrLambda: 0 });
    expect(zero.map((h) => h.memory.id)).toEqual(plain.map((h) => h.memory.id));
  });
});
