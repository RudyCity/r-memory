import { afterEach, describe, expect, it } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { AddressInfo } from 'node:net';
import { createViewerServer } from '../src/viewer.js';
import { llmExtractorFromEnv } from '../src/surfaces/llm-extract.js';
import { hashProvider, makeEngine } from './helpers.js';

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

describe('rooms on hits', () => {
  it('attaches room slugs to recall, search, and unified hits', async () => {
    const mem = engine();
    mem.createRoom('alpha-room', 'Alpha');
    mem.createRoom('beta-room', 'Beta');
    const id = await mem.remember({ content: 'roomed lantern fact', room: 'alpha-room' });
    mem.addToRoom('beta-room', id);
    const hits = await mem.recall({ query: 'lantern fact' });
    expect(hits.find((h) => h.memory.id === id)?.rooms).toEqual(['alpha-room', 'beta-room']);
    const found = await mem.search('lantern');
    expect(found.find((h) => h.memory.id === id)?.rooms).toEqual(['alpha-room', 'beta-room']);
    const unified = await mem.recallUnified({ query: 'lantern fact' });
    expect(unified.find((r) => r.memory?.id === id)?.rooms).toEqual(['alpha-room', 'beta-room']);
  });

  it('reports empty rooms for unroomed hits', async () => {
    const mem = engine();
    await mem.remember({ content: 'unroomed statement here' });
    const hits = await mem.recall({ query: 'unroomed statement' });
    expect(hits[0].rooms).toEqual([]);
  });
});

describe('category:title room ids', () => {
  it('accepts category:title slugs by default', async () => {
    const mem = engine();
    const room = mem.createRoom('infra:deploy', 'Deploy');
    expect(room.slug).toBe('infra:deploy');
    const id = await mem.remember({ content: 'category room fact', room: 'infra:deploy' });
    const hits = await mem.recall({ query: 'category room', room: 'infra:deploy' });
    expect(hits.map((h) => h.memory.id)).toContain(id);
    expect(hits[0].rooms).toEqual(['infra:deploy']);
  });

  it('enforces category:title when requireRoomCategoryTitle is on', async () => {
    const mem = engine({ requireRoomCategoryTitle: true });
    expect(() => mem.createRoom('plain')).toThrow(/category:title/);
    expect(() => mem.createRoom('infra:deploy')).not.toThrow();
    await expect(mem.remember({ content: 'x fact here', room: 'plain' })).rejects.toThrow(/category:title/);
    expect(() => mem.renameRoom('infra:deploy', 'plain')).toThrow(/category:title/);
  });
});

describe('skill ledger, lint, similar', () => {
  function skillDir(name: string, files: Record<string, string>): string {
    const root = mkdtempSync(join(tmpdir(), 'rmemory-skill-'));
    cleanups.push(() => rmSync(root, { recursive: true, force: true }));
    const dir = join(root, name);
    mkdirSync(dir, { recursive: true });
    for (const [rel, content] of Object.entries(files)) {
      const full = join(dir, rel);
      mkdirSync(join(full, '..'), { recursive: true });
      writeFileSync(full, content, 'utf8');
    }
    return dir;
  }

  it('ledgers index/approve/usage and lints structural problems', async () => {
    const mem = engine({ provider: hashProvider(32) });
    const deploy = skillDir('deploy-skill', {
      'SKILL.md': '# Deploy\nRollback procedure for the deploy pipeline.',
      'notes.md': 'Ship on Fridays after freeze.',
    });
    const bare = skillDir('bare-skill', {
      'notes.md': 'Some notes without an entry file.',
      'copy.md': 'Some notes without an entry file.',
      'empty.md': '   ',
    });
    const a = await mem.indexSkillDirectory(deploy);
    const b = await mem.indexSkillDirectory(bare);
    expect(a.slug).toBe('deploy-skill');

    const ledger = mem.skillLedger();
    expect(ledger.some((e) => e.slug === 'deploy-skill' && e.action === 'indexed')).toBe(true);
    mem.approveSkill('deploy-skill');
    mem.recordSkillUsage('deploy-skill');
    const actions = mem.skillLedger('deploy-skill').map((e) => e.action);
    expect(actions).toContain('approved');
    expect(actions).toContain('used');

    const issues = mem.skillLint();
    expect(issues.some((i) => i.slug === 'bare-skill' && i.kind === 'missing-entry')).toBe(true);
    expect(issues.some((i) => i.slug === 'bare-skill' && i.kind === 'empty-file')).toBe(true);
    expect(issues.some((i) => i.slug === 'bare-skill' && i.kind === 'duplicate-content')).toBe(true);
    expect(issues.some((i) => i.slug === 'deploy-skill')).toBe(false);
    expect(b.slug).toBe('bare-skill');
  });

  it('finds similar skills by slug and by text', async () => {
    const mem = engine({ provider: hashProvider(32) });
    await mem.indexSkillDirectory(skillDir('deploy-skill', {
      'SKILL.md': '# Deploy\nRollback procedure for the deploy pipeline and release freezes.',
    }));
    await mem.indexSkillDirectory(skillDir('release-skill', {
      'SKILL.md': '# Release\nDeploy pipeline rollback and release freeze procedure notes.',
    }));
    await mem.indexSkillDirectory(skillDir('cooking-skill', {
      'SKILL.md': '# Cooking\nPasta boiling times and tomato sauce seasoning.',
    }));
    const bySlug = await mem.skillSimilar('deploy-skill');
    expect(bySlug[0]?.slug).toBe('release-skill');
    const byText = await mem.skillSimilar('pasta sauce cooking times');
    expect(byText[0]?.slug).toBe('cooking-skill');
  });
});

describe('capture session timeline (viewer APIs)', () => {
  it('summarizes sessions and lists turns oldest-first', async () => {
    const mem = engine({ provider: hashProvider(32) });
    mem.capture({ sessionId: 'sess-a', role: 'user', content: 'first turn about lanterns' });
    mem.capture({ sessionId: 'sess-a', role: 'assistant', content: 'second turn about lanterns' });
    mem.capture({ sessionId: 'sess-b', role: 'user', content: 'another session entirely' });

    const sessions = mem.captureSessions();
    expect(sessions).toHaveLength(2);
    const a = sessions.find((s) => s.sessionId === 'sess-a');
    expect(a?.turns).toBe(2);
    expect(a?.pending).toBe(2);
    const turns = mem.captureSessionTurns('sess-a');
    expect(turns.map((t) => t.content)).toEqual(['first turn about lanterns', 'second turn about lanterns']);

    const server = createViewerServer(mem, { token: 'tok' });
    cleanups.push(() => server.close());
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/capture-sessions`, { headers: { 'x-rmem-token': 'tok' } });
    expect(res.status).toBe(200);
    const body = (await res.json()) as { sessions?: Array<{ sessionId: string }> };
    expect(body.sessions?.map((s) => s.sessionId)).toContain('sess-a');
    const page = await (await fetch(`http://127.0.0.1:${port}/?token=tok`)).text();
    expect(page).toContain('Capture sessions');
  });
});

describe('skip_deprecated_copies', () => {
  it('skips rows matching soft-deleted copies only when enabled', async () => {
    const mem = engine();
    const id = await mem.remember({ content: 'deprecated lantern fact' });
    mem.forget(id);
    const row = JSON.stringify({ content: 'deprecated lantern fact' });

    const skipped = await mem.importJSONL(row, { skipDeprecatedCopies: true });
    expect(skipped.imported).toBe(0);
    expect(skipped.skippedDeprecated).toBe(1);

    const without = await mem.importJSONL(row);
    expect(without.imported).toBe(1);

    const byId = await mem.importJSONL(JSON.stringify({ id, content: 'deprecated lantern fact' }), { skipDeprecatedCopies: true });
    expect(byId.skippedDeprecated).toBe(1);
  });
});

describe('extractAndRemember + LLM extractor', () => {
  it('extracts with a custom extractor and with the offline default', async () => {
    const mem = engine();
    const text = 'The staging database is on port 5433.\n\nAlice owns the deploy checklist for Fridays.';
    const custom = await mem.extractAndRemember(text, {
      extractor: async (texts) => texts.flatMap((t) => [`fact:${t.slice(0, 20)}`]),
    });
    expect(custom.memoriesCreated).toBeGreaterThan(0);
    const offline = await mem.extractAndRemember(text);
    expect(offline.memoriesCreated).toBeGreaterThan(0);
  });

  it('llmExtractorFromEnv parses chat-completion JSON arrays and requires a model', async () => {
    const prev = { ...process.env };
    try {
      delete process.env.RMEM_LLM_MODEL;
      const noModel = llmExtractorFromEnv(async () => ({ ok: true, status: 200, json: async () => ({}) }) as never);
      await expect(noModel(['text'])).rejects.toThrow(/RMEM_LLM_MODEL/);

      process.env.RMEM_LLM_MODEL = 'test-model';
      const fake = (async (_url: string, init?: { body?: string }) => {
        const body = JSON.parse(init?.body ?? '{}') as { messages?: Array<{ content?: string }> };
        const userText = body.messages?.[1]?.content ?? '';
        return {
          ok: true,
          status: 200,
          json: async () => ({
            choices: [{ message: { content: JSON.stringify([`fact about ${userText.slice(0, 12)}`]) } }],
          }),
        };
      }) as never;
      const ex = llmExtractorFromEnv(fake);
      const facts = await ex(['lanterns are bright']);
      expect(facts).toEqual(['fact about lanterns are']);
    } finally {
      for (const k of Object.keys(process.env)) {
        if (!(k in prev)) delete process.env[k];
      }
      Object.assign(process.env, prev);
    }
  });
});

describe('segment consolidation planner', () => {
  const SHARED = 'shared segment about lanterns glow brightly over the harbor water tonight';
  const uniqA = 'alpha unique rockets launch sequence after countdown reaches zero now';
  const uniqB = 'bravo unique cooking pasta recipe with basil and tomato sauce tonight';

  it('merges shared segments across memories and keeps partial sources', async () => {
    const mem = engine();
    await mem.remember({ content: `${SHARED}. ${uniqA}.` });
    await mem.remember({ content: `${SHARED}. ${uniqB}.` });
    const result = await mem.consolidate(async (texts) => texts.join(' '), {
      threshold: 0.2,
      segmentChars: 100,
      segmentPlanner: true,
    });
    expect(result.clustersMerged).toBe(1);
    // Neither source is fully consumed (unique segments remain), so none are deleted.
    expect(result.memoriesRemoved).toBe(0);
    const summaries = mem.list({ limit: 10 }).filter((m) => m.metadata._isConsolidated === true);
    expect(summaries).toHaveLength(1);
    expect(summaries[0].metadata._segmentedPlanner).toBe(true);
    expect((summaries[0].metadata._segmentProvenance as string[]).length).toBe(2);
    expect(mem.count()).toBe(3);
  });

  it('deletes sources whose every segment was consumed', async () => {
    const mem2 = engine();
    await mem2.remember({ content: `${SHARED}. ${uniqA}.` });
    await mem2.remember({ content: `${uniqA}. ${SHARED}.` });
    const result = await mem2.consolidate(async (texts) => texts.join(' '), {
      threshold: 0.2,
      segmentChars: 100,
      segmentPlanner: true,
    });
    expect(result.clustersMerged).toBeGreaterThanOrEqual(1);
    expect(result.memoriesRemoved).toBe(2);
  });

  it('requires segmentChars for the planner', async () => {
    const mem = engine();
    await mem.remember({ content: 'some fact worth merging later' });
    await mem.remember({ content: 'another fact worth merging later' });
    await expect(mem.consolidate(async (t) => t.join(' '), { segmentPlanner: true })).rejects.toThrow(/segmentChars/);
  });
});
