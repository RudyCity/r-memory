import { describe, expect, it } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { makeEngine, type TestEngine } from './helpers.js';

async function withEngine(fn: (engine: TestEngine) => Promise<void> | void): Promise<void> {
  const engine = makeEngine();
  try {
    await fn(engine);
  } finally {
    engine.cleanup();
  }
}

function rawDb(mem: TestEngine['mem']): { exec(sql: string): void; prepare(sql: string): { get(...p: never[]): unknown; run(...p: never[]): unknown } } {
  const store = (mem as unknown as { store: { db: unknown } }).store;
  return (store as { db: never }).db as never;
}

describe('doctor / verify / repair', () => {
  it('doctor reports ok on a healthy store and verify agrees', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'health check subject one' });
      await mem.remember({ content: 'health check subject two' });
      const doctor = mem.doctor();
      // Without sqlite-vec (e.g. Bun builds that cannot load extensions,
      // such as macOS CI) doctor reports 'warn' for the JS fallback by
      // design; with the extension loaded a healthy store is 'ok'.
      expect(doctor.status).toBe(mem.isVectorExtensionLoaded() ? 'ok' : 'warn');
      expect(doctor.checks.map((c) => c.name)).toContain('schema_version');
      expect(doctor.vectorExtensionLoaded).toBe(mem.isVectorExtensionLoaded());

      const verify = mem.verify();
      expect(verify.ok).toBe(true);
      expect(verify.issues).toEqual([]);
      expect(verify.integrityCheck).toEqual(['ok']);
    });
  });

  it('verify detects a missing vec row and repair restores it', async () => {
    await withEngine(async ({ mem }) => {
      if (!mem.isVectorExtensionLoaded()) return;
      const id = await mem.remember({ content: 'vec drift subject alpha' });
      await mem.remember({ content: 'vec drift subject beta' });
      void id;
      // Simulate index drift: drop one vec row directly.
      rawDb(mem).exec('DELETE FROM vec_memories_memories WHERE rowid = (SELECT MIN(rowid) FROM vec_memories_memories)');

      const broken = mem.verify();
      expect(broken.ok).toBe(false);
      expect(broken.missingVectorRows).toBe(1);

      const doctor = mem.doctor();
      expect(doctor.status).toBe('warn');

      const repaired = await mem.repair();
      expect(repaired.vecRowsAdded).toBe(1);
      expect(repaired.ftsRebuilt).toBe(true);

      const after = mem.verify();
      expect(after.ok).toBe(true);
    });
  });

  it('repair re-embeds memories whose embedding blob was nulled', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'reembed me please subject' });
      rawDb(mem).exec(`UPDATE memories_memories SET embedding = NULL WHERE id = '${id}'`);
      const before = mem.verify();
      expect(before.memoriesWithEmbeddings).toBe(0);

      const repaired = await mem.repair({ reembedMissing: true });
      expect(repaired.reembedded).toBe(1);
      expect(mem.verify().memoriesWithEmbeddings).toBe(1);
      const hits = await mem.recall({ query: 'reembed subject', strategy: 'vector' });
      expect(hits[0]?.memory.id).toBe(id);
    });
  });
});

describe('room summary', () => {
  it('builds a deterministic type-grouped summary and can save it as a document', async () => {
    await withEngine(async ({ mem }) => {
      mem.createRoom('engineering', 'Team decisions');
      await mem.remember({ content: 'We decided to adopt Redis for caching', room: 'engineering', author: 'alice' });
      await mem.remember({ content: 'The cache TTL is thirty seconds', room: 'engineering', author: 'bob', tags: ['cache'] });
      await mem.remember({ content: 'Outside the room entirely', tags: ['other'] });

      const summary = mem.roomSummary('engineering');
      expect(summary.memoryCount).toBe(2);
      expect(summary.typeCounts.decision).toBe(1);
      expect(summary.authors).toEqual(['alice', 'bob']);
      expect(summary.tagCounts).toContainEqual({ tag: 'cache', count: 1 });
      expect(summary.text).toContain('Room engineering');
      expect(summary.text).toContain('Redis');

      const docId = await mem.saveRoomSummaryDocument('engineering');
      expect(docId).toBe('room-summary-engineering');
      const doc = mem.getDocument(docId);
      expect(doc?.contentType).toBe('room-summary');
      const hits = await mem.searchDocuments('Redis caching room summary');
      expect(hits.some((h) => h.document.id === docId)).toBe(true);
    });
  });

  it('throws for unknown rooms', async () => {
    await withEngine(async ({ mem }) => {
      expect(() => mem.roomSummary('missing-room')).toThrow(/Room not found/);
    });
  });
});

describe('capture queue', () => {
  it('queues turns without embedding, dedupes, and extracts offline by default', async () => {
    await withEngine(async ({ mem }) => {
      const id1 = mem.capture({ sessionId: 's1', role: 'user', content: 'The deploy window opens on Friday morning. Please keep the staging port at 9090.' });
      const dup = mem.capture({ sessionId: 's1', role: 'user', content: 'The deploy window opens on Friday morning. Please keep the staging port at 9090.' });
      expect(dup).toBe(id1);
      expect(mem.captureStatus()).toEqual({ pending: 1, extracting: 0, done: 0, failed: 0, total: 1 });
      expect(mem.count()).toBe(0);

      const result = await mem.extractQueueRun({ budget: 5 });
      expect(result.processed).toBe(1);
      expect(result.memoriesCreated).toBe(2);
      expect(mem.captureStatus().done).toBe(1);
      expect(mem.count()).toBe(2);
      const hits = await mem.recall({ query: 'deploy window Friday', strategy: 'vector' });
      expect(hits.length).toBeGreaterThan(0);
    });
  });

  it('custom extractor failures retry then fail after maxAttempts', async () => {
    await withEngine(async ({ mem }) => {
      mem.capture({ sessionId: 's2', content: 'some turn content that will fail extraction badly' });
      let calls = 0;
      const failing = async (): Promise<string[]> => {
        calls++;
        throw new Error('extractor boom');
      };
      const first = await mem.extractQueueRun({ extractor: failing, maxAttempts: 2, onError: () => {} });
      expect(first.failed).toBe(0);
      expect(mem.captureStatus().pending).toBe(1);

      const second = await mem.extractQueueRun({ extractor: failing, maxAttempts: 2, onError: () => {} });
      expect(second.failed).toBe(1);
      expect(mem.captureStatus().failed).toBe(1);
      expect(calls).toBe(2);
    });
  });

  it('validates capture input', async () => {
    await withEngine(async ({ mem }) => {
      expect(() => mem.capture({ sessionId: '', content: 'x' })).toThrow(TypeError);
      expect(() => mem.capture({ sessionId: 's', content: '   ' })).toThrow(TypeError);
      await expect(mem.extractQueueRun({ budget: 0 })).rejects.toThrow(RangeError);
    });
  });
});

describe('skill library', () => {
  function makeSkillDir(): { dir: string; cleanup: () => void } {
    const root = mkdtempSync(join(tmpdir(), 'rmemory-skill-'));
    const dir = join(root, 'Harbor Deploy Skill');
    mkdirSync(join(dir, 'scripts'), { recursive: true });
    writeFileSync(
      join(dir, 'SKILL.md'),
      '# Harbor Deploy\n\nDeploy the harbor ferry service with zero downtime. Rollback uses the blue slot. '.repeat(4),
    );
    writeFileSync(join(dir, 'scripts', 'deploy.sh'), '#!/bin/sh\necho deploying harbor ferry blue slot\n');
    writeFileSync(join(dir, 'notes.bin'), Buffer.from([0, 1, 2, 3]));
    return {
      dir,
      cleanup: () => {
        try {
          rmSync(root, { recursive: true, force: true });
        } catch {
          /* best effort */
        }
      },
    };
  }

  it('indexes a skill directory, searches it, and keeps it out of document search', async () => {
    const { dir, cleanup } = makeSkillDir();
    try {
      await withEngine(async ({ mem }) => {
        await mem.addDocument({ pathOrBuffer: Buffer.from('Harbor ferry ordinary document about schedules. '.repeat(8)), type: 'txt' });
        const indexed = await mem.indexSkillDirectory(dir);
        expect(indexed.slug).toBe('harbor-deploy-skill');
        expect(indexed.fileCount).toBe(2);
        expect(indexed.contentHash).toMatch(/^sha256:[0-9a-f]{64}$/);
        expect(indexed.files).toContain('SKILL.md');

        expect(mem.listSkills().map((s) => s.slug)).toEqual(['harbor-deploy-skill']);
        const detail = mem.getSkill('harbor-deploy-skill');
        expect(detail?.files.length).toBe(2);
        expect(detail?.skill.contentHash).toBe(indexed.contentHash);

        const skillHits = await mem.searchSkills('harbor ferry deploy rollback');
        expect(skillHits.length).toBeGreaterThan(0);
        expect(skillHits[0].document.contentType).toBe('skill');

        const docHits = await mem.searchDocuments('harbor ferry deploy rollback');
        expect(docHits.every((h) => h.document.contentType !== 'skill')).toBe(true);
      });
    } finally {
      cleanup();
    }
  });

  it('re-indexing replaces files and updates the hash', async () => {
    const { dir, cleanup } = makeSkillDir();
    try {
      await withEngine(async ({ mem }) => {
        const first = await mem.indexSkillDirectory(dir);
        writeFileSync(join(dir, 'SKILL.md'), '# Harbor Deploy v2\n\nCompletely new instructions for the ferry deploy. '.repeat(4));
        const second = await mem.indexSkillDirectory(dir);
        expect(second.contentHash).not.toBe(first.contentHash);
        expect(mem.getSkill('harbor-deploy-skill')?.skill.contentHash).toBe(second.contentHash);
        const hits = await mem.searchSkills('ferry deploy instructions');
        expect(hits[0]?.document.content).toContain('v2');
      });
    } finally {
      cleanup();
    }
  });

  it('rejects missing skill directories', async () => {
    await withEngine(async ({ mem }) => {
      await expect(mem.indexSkillDirectory('/definitely/not/here')).rejects.toThrow(/Skill directory not found/);
    });
  });
});
