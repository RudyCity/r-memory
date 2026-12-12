import { describe, expect, it } from 'bun:test';
import { SecretDetectedError, RejectedValueError } from '../src/index.js';
import type { RMemoryConfig } from '../src/index.js';
import { fixedQueryProvider, hashProvider, makeEngine, unitVector, type TestEngine } from './helpers.js';

async function withEngine(
  fn: (engine: TestEngine) => Promise<void> | void,
  config?: Partial<RMemoryConfig> & { provider?: RMemoryConfig['embeddingProvider'] },
): Promise<void> {
  const engine = makeEngine(config);
  try {
    await fn(engine);
  } finally {
    engine.cleanup();
  }
}

describe('RMemory core behaviour', () => {
  it('remembers and recalls semantically', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'The cat sits on the mat', metadata: { kind: 'animal' } });
      const hits = await mem.recall({ query: 'cat mat', strategy: 'vector' });
      expect(hits[0]?.memory.id).toBe(id);
      // User metadata round-trips; the engine stamps its internal
      // per-field sync clocks under `_syncFields` alongside it.
      expect(hits[0].memory.metadata).toMatchObject({ kind: 'animal' });
      expect(hits[0].memory.metadata._syncFields).toBeTypeOf('object');
    });
  });

  it('supports batch text embedding through the provider', async () => {
    const provider = hashProvider(4);
    const embeddings = await provider.embedTexts(['one', 'two', 'three']);
    expect(embeddings.length).toBe(3);
    expect(embeddings.every((e) => e.length === 4)).toBe(true);
  });

  it('reports vector extension capability and stats', async () => {
    await withEngine(async ({ mem }) => {
      expect(typeof mem.isVectorExtensionLoaded()).toBe('boolean');
      const stats = mem.stats();
      expect(stats.memories).toBe(0);
      expect(stats.dimensions).toBe(32);
      expect(stats.collectionName).toBe('memories');
    });
  });

  it('validates public inputs', async () => {
    await withEngine(async ({ mem }) => {
      await expect(mem.remember({ content: '   ' })).rejects.toThrow(TypeError);
      await expect(mem.recall({ query: 'x', limit: 0 })).rejects.toThrow(RangeError);
      await expect(mem.recall({ query: 'x', limit: 2.5 })).rejects.toThrow(RangeError);
      await expect(mem.recall({ query: 'x', strategy: 'bogus' as never })).rejects.toThrow(TypeError);
      await expect(mem.recall({ query: '  ' })).rejects.toThrow(TypeError);
      await expect(mem.remember({ content: 'ok', tags: Array.from({ length: 21 }, (_, i) => `t${i}`) })).rejects.toThrow(RangeError);
      await expect(mem.remember({ content: 'ok', importance: 1.5 })).rejects.toThrow(RangeError);
      await expect(mem.remember({ content: 'ok', authorType: 'robot' as never })).rejects.toThrow(TypeError);
      await expect(mem.remember({ content: `x`.repeat(100_001) })).rejects.toThrow(RangeError);
    });
  });

  it('verbatim duplicate remember returns the existing id; explicit ids upsert', async () => {
    await withEngine(async ({ mem }) => {
      const first = await mem.remember({ content: 'same exact words' });
      const second = await mem.remember({ content: 'Same   exact WORDS' });
      expect(second).toBe(first);
      expect(mem.count()).toBe(1);

      const other = await mem.remember({ id: 'explicit-1', content: 'same exact words' });
      expect(other).toBe('explicit-1');
      expect(mem.count()).toBe(2);
      const revised = await mem.remember({ id: 'explicit-1', content: 'revised explicit words' });
      expect(revised).toBe('explicit-1');
      expect(mem.get('explicit-1')?.content).toBe('revised explicit words');
    });
  });

  it('get strips embeddings, bumps access count, and returns null for unknown ids', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'fetch me please' });
      const fetched = mem.get(id);
      expect(fetched?.embedding).toBeUndefined();
      expect(fetched?.accessCount).toBe(1);
      expect(mem.get(id)?.accessCount).toBe(2);
      expect(mem.get('missing-id')).toBeNull();
    });
  });

  it('filters by metadata, tags (ANY) and type', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'alpha fact', tags: ['red'], metadata: { session: 's1' } });
      await mem.remember({ content: 'beta fact', tags: ['blue'], type: 'decision', metadata: { session: 's2' } });
      await mem.remember({ content: 'gamma ray observation log', tags: ['red', 'blue'], metadata: { session: 's1' } });

      const byMeta = await mem.recall({ query: 'fact', strategy: 'vector', filter: { session: 's1' }, limit: 10 });
      expect(byMeta.every((h) => h.memory.metadata.session === 's1')).toBe(true);
      expect(byMeta.length).toBe(2);

      const byTag = await mem.recall({ query: 'fact', strategy: 'vector', tags: ['blue'], limit: 10 });
      expect(byTag.every((h) => h.memory.tags.includes('blue'))).toBe(true);

      const byType = await mem.recall({ query: 'fact', strategy: 'vector', type: 'decision', limit: 10 });
      expect(byType.length).toBe(1);
      expect(byType[0].memory.content).toBe('beta fact');
    });
  });

  it('hybrid RRF and fusion default both find keyword + meaning matches', async () => {
    await withEngine(async ({ mem }) => {
      const target = await mem.remember({ content: 'Nebula rocket launch window' });
      await mem.remember({ content: 'Completely unrelated cooking recipe for soup' });
      await mem.remember({ content: 'Local train timetable updates' });

      const hybrid = await mem.recall({ query: 'Nebula rocket', strategy: 'hybrid' });
      expect(hybrid[0]?.memory.id).toBe(target);

      const fusion = await mem.recall({ query: 'Nebula rocket' });
      expect(fusion[0]?.memory.id).toBe(target);
      expect(fusion[0].similarity).toBeDefined();

      const fts = await mem.recall({ query: 'Nebula', strategy: 'fts5' });
      expect(fts[0]?.memory.id).toBe(target);
    });
  });

  it('search does phrase matching with token-OR fallback', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'quasar telescope array calibration' });
      await mem.remember({ content: 'baking bread at home' });
      const phrase = await mem.search('quasar telescope');
      expect(phrase[0]?.memory.id).toBe(id);
      const fallback = await mem.search('quasar nonexistentword');
      expect(fallback.some((h) => h.memory.id === id)).toBe(true);
    });
  });

  it('recency boost ranks fresher memories first above equal vectors; decayFactor validates', async () => {
    await withEngine(
      async ({ mem }) => {
        const old = await mem.remember({
          content: 'identical topic old',
          embedding: [1, 0, 0, 0],
          createdAt: Date.now() - 20 * 86_400_000,
        });
        const fresh = await mem.remember({ content: 'identical topic fresh', embedding: [1, 0, 0, 0] });
        const hits = await mem.recall({ query: 'identical', strategy: 'vector' });
        expect(hits[0]?.memory.id).toBe(fresh);
        expect(hits.map((h) => h.memory.id)).toContain(old);

        const decayed = await mem.recall({ query: 'identical', strategy: 'vector', decayFactor: 0.5 });
        expect(decayed[0]?.memory.id).toBe(fresh);
        await expect(mem.recall({ query: 'identical', decayFactor: -1 })).rejects.toThrow(RangeError);
      },
      { provider: fixedQueryProvider([1, 0, 0, 0]) },
    );
  });

  it('semantic cache round-trips and clearCache empties it', async () => {
    await withEngine(async ({ mem }) => {
      await mem.setSemanticCache('what is the capital?', 'Paris', 3600);
      expect(await mem.getSemanticCache('what is the capital?', 0.5)).toBe('Paris');
      mem.clearCache();
      expect(await mem.getSemanticCache('what is the capital?', 0.5)).toBeNull();
    });
  });

  it('list orders and paginates; count tracks active memories', async () => {
    await withEngine(async ({ mem }) => {
      const a = await mem.remember({ content: 'first listed', importance: 0.2, createdAt: 1000 });
      const b = await mem.remember({ content: 'second listed', importance: 0.9, createdAt: 2000 });
      const c = await mem.remember({ content: 'third listed', importance: 0.5, createdAt: 3000 });
      expect(mem.count()).toBe(3);
      expect(mem.list({ order: 'recent' }).map((m) => m.id)).toEqual([c, b, a]);
      expect(mem.list({ order: 'oldest' }).map((m) => m.id)).toEqual([a, b, c]);
      expect(mem.list({ order: 'importance' })[0].id).toBe(b);
      expect(mem.list({ limit: 1, offset: 1, order: 'oldest' }).map((m) => m.id)).toEqual([b]);
    });
  });

  it('clear empties memories and the cache', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'to be cleared' });
      await mem.setSemanticCache('q', 'r', 3600);
      mem.clear();
      expect(mem.count()).toBe(0);
      expect(await mem.getSemanticCache('q', 10)).toBeNull();
    });
  });
});

describe('typing, privacy, tombstones', () => {
  it('infers memory types and stores ambiguous notes as facts', async () => {
    await withEngine(async ({ mem }) => {
      const decision = await mem.remember({ content: 'We decided to adopt event sourcing' });
      const reference = await mem.remember({ content: 'https://example.com/spec' });
      const procedure = await mem.remember({ content: 'How to rotate API keys safely' });
      const plain = await mem.remember({ content: 'The meeting room is booked' });
      const explicit = await mem.remember({ content: 'anything at all', memoryType: 'insight' });
      expect(mem.get(decision)?.memoryType).toBe('decision');
      expect(mem.get(reference)?.memoryType).toBe('reference');
      expect(mem.get(procedure)?.memoryType).toBe('procedure');
      expect(mem.get(plain)?.memoryType).toBe('fact');
      expect(mem.get(explicit)?.memoryType).toBe('insight');
      await expect(mem.remember({ content: 'x', memoryType: 'bogus' as never })).rejects.toThrow(TypeError);
    });
  });

  it('masks secrets by default and records redactions', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'deploy key sk-abcdefghijklmnopqrstuvwxyz0123456789' });
      const stored = mem.get(id);
      expect(stored?.content).not.toContain('sk-abcdefghijklmnopqrstuvwxyz');
      expect(stored?.content).toContain('[REDACTED:openai-key]');
      expect((stored?.metadata as { redacted?: { kinds: string[] } }).redacted?.kinds).toContain('openai-key');
      expect(mem.timeline(id).some((e) => e.type === 'redacted')).toBe(true);
    });
  });

  it('strict privacy mode refuses secret writes', async () => {
    await withEngine(
      async ({ mem }) => {
        await expect(mem.remember({ content: 'token ghp_1234567890abcdefghijklmnopqrst' })).rejects.toThrow(
          SecretDetectedError,
        );
        expect(mem.count()).toBe(0);
      },
      { privacy: 'strict' },
    );
  });

  it('privacy off stores content verbatim', async () => {
    await withEngine(
      async ({ mem }) => {
        const id = await mem.remember({ content: 'key sk-abcdefghijklmnopqrstuvwxyz0123456789' });
        expect(mem.get(id)?.content).toContain('sk-abcdefghijklmnopqrstuvwxyz');
      },
      { privacy: 'off' },
    );
  });

  it('forgotten-as-wrong values stay tombstoned until removed', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'The moon is made of cheese' });
      expect(mem.forget(id, { reason: 'wrong' })).toBe(true);
      await expect(mem.remember({ content: 'the MOON is made of cheese' })).rejects.toThrow(RejectedValueError);
      expect(mem.tombstones().length).toBe(1);
      expect(mem.removeTombstone('The moon is made of cheese')).toBe(true);
      const again = await mem.remember({ content: 'The moon is made of cheese' });
      expect(mem.get(again)?.content).toContain('moon');
    });
  });
});

describe('lifecycle: update, forget, restore, supersede', () => {
  it('partial update changes fields, re-embeds content, and validates', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'original wording about apples', tags: ['a'] });
      const updated = await mem.update(id, { tags: ['b'], importance: 0.8, pinned: true, metadata: { extra: 1 } });
      expect(updated?.tags).toEqual(['b']);
      expect(updated?.importance).toBe(0.8);
      expect(updated?.pinned).toBe(true);
      expect(updated?.metadata.extra).toBe(1);
      expect(updated?.content).toContain('apples');
      expect(updated?.createdAt).toBe(mem.get(id)?.createdAt);

      await mem.update(id, { content: 'replaced wording about oranges' });
      const hits = await mem.recall({ query: 'oranges', strategy: 'vector' });
      expect(hits[0]?.memory.id).toBe(id);

      expect(await mem.update('missing', { pinned: true })).toBeNull();
      await expect(mem.update(id, { importance: 2 })).rejects.toThrow(RangeError);
      expect(mem.timeline(id).some((e) => e.type === 'updated')).toBe(true);
      expect(mem.timeline(id).some((e) => e.type === 'pinned')).toBe(true);
    });
  });

  it('soft forget hides from recall/list/count but stays gettable and restorable', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'temporary fact about tides' });
      expect(mem.forget(id)).toBe(true);
      expect(mem.count()).toBe(0);
      expect(mem.list()).toEqual([]);
      expect((await mem.recall({ query: 'tides', strategy: 'vector' })).length).toBe(0);
      const fetched = mem.get(id);
      expect(fetched?.deprecatedAt).not.toBeNull();
      expect(mem.stats().deprecated).toBe(1);

      expect(mem.restore(id)).toBe(true);
      expect(mem.count()).toBe(1);
      expect(mem.restore(id)).toBe(false);
    });
  });

  it('hard forget erases the row but the timeline survives', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'erase me completely' });
      expect(mem.forget(id, { hard: true })).toBe(true);
      expect(mem.get(id)).toBeNull();
      const history = mem.timeline(id);
      expect(history.some((e) => e.type === 'created')).toBe(true);
      expect(history.some((e) => e.type === 'forgot')).toBe(true);
      expect(mem.forget(id)).toBe(false);
    });
  });

  it('supersede links and deprecates the old memory', async () => {
    await withEngine(async ({ mem }) => {
      const oldId = await mem.remember({ content: 'The staging port is 8080' });
      const newId = await mem.remember({ content: 'The staging port is now 9090' });
      expect(mem.supersede(oldId, newId)).toBe(true);
      expect(mem.get(oldId)?.deprecatedAt).not.toBeNull();
      expect(mem.edgesFor(oldId).some((e) => e.relation === 'supersedes' && e.targetId === newId)).toBe(true);
      const hits = await mem.recall({ query: 'staging port', strategy: 'vector' });
      expect(hits.every((h) => h.memory.id !== oldId)).toBe(true);
      expect(mem.link(oldId, newId, 'references')).toBe(true);
      expect(mem.link(oldId, 'missing', 'references')).toBe(false);
    });
  });

  it('auto-links near-duplicates and similar memories', async () => {
    await withEngine(
      async ({ mem }) => {
        await mem.remember({ id: 'dup-a', content: 'first copy text', embedding: [1, 0, 0, 0] });
        await mem.remember({ id: 'dup-b', content: 'second copy text', embedding: [1, 0, 0, 0] });
        await mem.remember({ id: 'sim-c', content: 'related but distinct', embedding: [0.85, 0.5268, 0, 0] });
        const edgesA = mem.edgesFor('dup-a');
        expect(
          edgesA.some(
            (e) =>
              e.relation === 'possible_duplicate' &&
              ((e.sourceId === 'dup-a' && e.targetId === 'dup-b') || (e.sourceId === 'dup-b' && e.targetId === 'dup-a')),
          ),
        ).toBe(true);
        const edgesC = mem.edgesFor('sim-c');
        expect(edgesC.some((e) => e.relation === 'similar_to')).toBe(true);
        const neighbours = mem.neighbors('dup-a', 'possible_duplicate');
        expect(neighbours[0]?.memory.id).toBe('dup-b');
      },
      { provider: fixedQueryProvider([1, 0, 0, 0]) },
    );
  });

  it('point-in-time recall reconstructs visibility windows', async () => {
    await withEngine(async ({ mem }) => {
      const t1 = Date.now() - 10_000;
      const id = await mem.remember({ content: 'fact at time one about rivers', createdAt: t1 });
      mem.forget(id);
      const deprecatedAt = mem.get(id)?.deprecatedAt ?? 0;

      const atCreation = await mem.recall({ query: 'rivers', strategy: 'vector', at: t1 + 1000 });
      expect(atCreation.some((h) => h.memory.id === id)).toBe(true);
      const afterDeprecation = await mem.recall({ query: 'rivers', strategy: 'vector', at: deprecatedAt + 1000 });
      expect(afterDeprecation.some((h) => h.memory.id === id)).toBe(false);

      const windowed = await mem.recall({ query: 'rivers', strategy: 'vector', after: t1 - 1000, before: t1 + 5000, at: t1 + 1000 });
      expect(windowed.some((h) => h.memory.id === id)).toBe(true);
    });
  });
});

describe('rooms', () => {
  it('creates rooms idempotently, attributes authors, and scopes recall', async () => {
    await withEngine(async ({ mem }) => {
      const room = mem.createRoom('Engineering', 'Team decisions');
      expect(room.slug).toBe('engineering');
      expect(mem.createRoom('engineering').slug).toBe('engineering');

      await mem.remember({ content: 'We chose Redis for caching', room: 'engineering', author: 'alice' });
      await mem.remember({ content: 'Redis cluster has three nodes', room: 'engineering', author: 'bob' });
      await mem.remember({ content: 'Redis is also a data structure server' });

      expect(mem.getRoom('engineering')?.memoryCount).toBe(2);
      const scoped = await mem.recall({ query: 'Redis caching decision', room: 'engineering' });
      expect(scoped.length).toBeGreaterThan(0);
      expect(scoped.every((h) => h.memory.content.includes('Redis'))).toBe(true);
      expect(mem.roomMemories('engineering').length).toBe(2);
      expect(mem.listRooms().length).toBe(1);

      expect(mem.updateRoom('engineering', { description: 'infra choices' })).toBe(true);
      expect(mem.getRoom('engineering')?.description).toBe('infra choices');
      expect(mem.deleteRoom('engineering')).toBe(true);
      expect(mem.count()).toBe(3); // memories survive room deletion
      expect(() => mem.createRoom('bad slug!')).toThrow(TypeError);
    });
  });
});

describe('consolidate', () => {
  it('merges duplicate pairs, keeps singletons, and records provenance edges', async () => {
    await withEngine(
      async ({ mem }) => {
        for (let i = 0; i < 10; i++) {
          await mem.remember({ id: `pair-${i}-a`, content: `pair number ${i} version alpha`, embedding: unitVector(i, 16) });
          await mem.remember({ id: `pair-${i}-b`, content: `pair number ${i} version beta`, embedding: unitVector(i, 16) });
        }
        const singleton = await mem.remember({ id: 'single', content: 'lonely unique statement', embedding: unitVector(15, 16) });

        const result = await mem.consolidate(async (texts) => `merged summary of ${texts.length} supporting statements`);
        expect(result.clustersMerged).toBeGreaterThanOrEqual(1);
        expect(result.memoriesRemoved).toBeGreaterThanOrEqual(10);
        expect(mem.get('pair-0-a')).toBeNull();
        expect(mem.get(singleton)).not.toBeNull();
        const summaryTimeline = mem.timeline('pair-0-a');
        expect(summaryTimeline.some((e) => e.type === 'consolidated')).toBe(true);
      },
      { provider: fixedQueryProvider(unitVector(0, 16)) },
    );
  });

  it('keeps sources intact when the summarizer fails', async () => {
    await withEngine(
      async ({ mem }) => {
        await mem.remember({ id: 'src-a', content: 'source one text', embedding: [1, 0, 0, 0] });
        await mem.remember({ id: 'src-b', content: 'source two text', embedding: [1, 0, 0, 0] });
        const errors: unknown[] = [];
        const result = await mem.consolidate(
          async () => {
            throw new Error('summarizer unavailable');
          },
          { onError: (e) => errors.push(e) },
        );
        expect(result.clustersMerged).toBe(0);
        expect(errors.length).toBe(1);
        expect(mem.count()).toBe(2);
      },
      { provider: fixedQueryProvider([1, 0, 0, 0]) },
    );
  });

  it('maxNeighbors=1 disables merging', async () => {
    await withEngine(
      async ({ mem }) => {
        await mem.remember({ id: 'a', content: 'dup one', embedding: [1, 0, 0, 0] });
        await mem.remember({ id: 'b', content: 'dup two', embedding: [1, 0, 0, 0] });
        const result = await mem.consolidate(async () => 'merged', { maxNeighbors: 1 });
        expect(result.clustersMerged).toBe(0);
        expect(mem.count()).toBe(2);
      },
      { provider: fixedQueryProvider([1, 0, 0, 0]) },
    );
  });

  it('consolidates 300 singletons within budget', async () => {
    await withEngine(
      async ({ mem }) => {
        for (let i = 0; i < 300; i++) {
          await mem.remember({ content: `unique${i} singleton${i} statement${i}` });
        }
        const started = Date.now();
        const result = await mem.consolidate(async (texts) => texts.join(' '));
        const elapsed = Date.now() - started;
        // Generous bound on slow CI runners (Windows GH runners measured
        // 2.2-6s under load); still catches pathological (hang-level)
        // regressions without flaking on shared runners.
        expect(elapsed).toBeLessThan(process.platform === 'win32' ? 15000 : 2000);
        expect(result.memoriesRemoved).toBeLessThan(300);
      },
      { provider: hashProvider(64) },
    );
  }, 30_000);

  it('dryRun reports planned merges without deleting or writing anything', async () => {
    await withEngine(
      async ({ mem }) => {
        for (let i = 0; i < 5; i++) {
          await mem.remember({ id: `dry-${i}-a`, content: `dry pair ${i} alpha`, embedding: unitVector(i, 16) });
          await mem.remember({ id: `dry-${i}-b`, content: `dry pair ${i} beta`, embedding: unitVector(i, 16) });
        }
        const before = mem.count();
        let summarizerCalls = 0;
        const result = await mem.consolidate(
          async (texts) => {
            summarizerCalls += 1;
            return `summary of ${texts.length}`;
          },
          { dryRun: true },
        );
        expect(result.dryRun).toBe(true);
        expect(result.clustersMerged).toBeGreaterThanOrEqual(1);
        expect(result.memoriesRemoved).toBeGreaterThanOrEqual(10);
        expect(result.memoriesAdded).toBe(0);
        expect(result.plannedClusters?.length).toBe(result.clustersMerged);
        // Nothing was written or deleted.
        expect(summarizerCalls).toBe(0);
        expect(mem.count()).toBe(before);
        expect(mem.get('dry-0-a')).not.toBeNull();
        expect(mem.timeline('dry-0-a').some((e) => e.type === 'consolidated')).toBe(false);
      },
      { provider: fixedQueryProvider(unitVector(0, 16)) },
    );
  });

  it('a real run still consolidates after a dry run', async () => {
    await withEngine(
      async ({ mem }) => {
        for (let i = 0; i < 3; i++) {
          await mem.remember({ id: `seq-${i}-a`, content: `seq pair ${i} alpha`, embedding: unitVector(i, 16) });
          await mem.remember({ id: `seq-${i}-b`, content: `seq pair ${i} beta`, embedding: unitVector(i, 16) });
        }
        const preview = await mem.consolidate(async () => 'preview', { dryRun: true });
        expect(preview.dryRun).toBe(true);
        expect(mem.count()).toBe(6);
        const real = await mem.consolidate(async (texts) => `merged ${texts.length}`);
        expect(real.dryRun).toBeUndefined();
        expect(real.memoriesRemoved).toBeGreaterThanOrEqual(6);
        expect(mem.count()).toBeLessThan(6);
      },
      { provider: fixedQueryProvider(unitVector(0, 16)) },
    );
  });
});

describe('maintenance: dream, orphans, prune', () => {
  it('dream runs phases in order, rebuilds backlinks, and compacts expired cache', async () => {
    await withEngine(
      async ({ mem }) => {
        await mem.remember({ id: 'x', content: 'link source alpha', embedding: [1, 0, 0, 0] });
        await mem.remember({ id: 'y', content: 'link target beta', embedding: [0.9, 0.4359, 0, 0] });
        await mem.setSemanticCache('stale query', 'stale answer', 0);

        const report = await mem.dream();
        expect(report.phases.map((p) => p.name)).toEqual(['lint', 'backlinks', 'dedup', 'contradict', 'orphans', 'compact', 'verify']);
        expect(report.phases.find((p) => p.name === 'contradict')?.status).toBe('ok');
        expect(report.phases.find((p) => p.name === 'compact')?.details?.expiredCacheRowsRemoved).toBe(1);
        // One-way similar edge from auto-linking gained its backlink.
        expect(mem.edgesFor('x').some((e) => e.targetId === 'y') && mem.edgesFor('y').some((e) => e.targetId === 'x')).toBe(true);
      },
      { provider: fixedQueryProvider([1, 0, 0, 0]) },
    );
  });

  it('orphans lists only edgeless low-importance unpinned memories', async () => {
    await withEngine(async ({ mem }) => {
      const orphan = await mem.remember({ content: 'forgotten minor detail', importance: 0.05 });
      await mem.remember({ content: 'pinned minor detail', importance: 0.05, pinned: true });
      await mem.remember({ content: 'important detail', importance: 0.9 });
      const found = mem.orphans();
      expect(found.map((o) => o.memory.id)).toEqual([orphan]);
      expect(found[0].score).toBeGreaterThan(0);
      expect(found[0].score).toBeLessThanOrEqual(1);
    });
  });

  it('prune hard-deletes expired soft-deletes and honors dry runs', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'prune candidate fact' });
      mem.forget(id);
      const dry = mem.prune({ deprecatedTtlDays: 30, dryRun: true });
      expect(dry.ids).toEqual([]);
      const preview = mem.prune({ deprecatedTtlDays: 0, dryRun: true });
      expect(preview.ids).toEqual([id]);
      expect(mem.get(id)).not.toBeNull();
      const done = mem.prune({ deprecatedTtlDays: 0 });
      expect(done.deleted).toBe(1);
      expect(mem.get(id)).toBeNull();
      expect(mem.timeline(id).some((e) => e.type === 'forgot')).toBe(true);
    });
  });
});

describe('export/import', () => {
  it('JSONL round-trips memories into a fresh store', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'exportable fact about harbors', tags: ['sea'], metadata: { n: 1 } });
      await mem.remember({ content: 'second exportable fact', tags: ['land'] });
      const jsonl = mem.exportJSONL();
      expect(jsonl.trim().split('\n').length).toBe(2);

      await withEngine(
        async ({ mem: mem2 }) => {
          const result = await mem2.importJSONL(jsonl);
          expect(result.imported).toBe(2);
          expect(result.errors).toEqual([]);
          const hits = await mem2.recall({ query: 'harbors', strategy: 'vector' });
          expect(hits[0]?.memory.content).toContain('harbors');
          expect(hits[0]?.memory.tags).toContain('sea');

          const again = await mem2.importJSONL(jsonl);
          expect(again.skippedDuplicates).toBe(2);
        },
        { provider: hashProvider() },
      );
    });
  });

  it('import skips tombstoned values', async () => {
    await withEngine(async ({ mem }) => {
      const id = await mem.remember({ content: 'banished wrong claim' });
      mem.forget(id, { reason: 'wrong' });
      const line = JSON.stringify({ content: 'banished wrong claim' });
      const result = await mem.importJSONL(line);
      expect(result.skippedTombstoned).toBe(1);
      expect(result.imported).toBe(0);
    });
  });

  it('full export/import carries rooms, edges, and documents', async () => {
    await withEngine(async ({ mem }) => {
      const a = await mem.remember({ content: 'full export alpha', room: 'ops', author: 'alice' });
      const b = await mem.remember({ content: 'full export beta', room: 'ops', author: 'bob' });
      mem.link(a, b, 'references');
      await mem.addDocument({ pathOrBuffer: Buffer.from('Full bundle document body text. '.repeat(8)), type: 'txt' });

      const bundle = mem.exportAll();
      expect(bundle.version).toBe(4);
      expect(bundle.memories.length).toBeGreaterThanOrEqual(2);
      expect(bundle.rooms.map((r) => r.slug)).toContain('ops');
      expect(bundle.documents.length).toBe(1);

      await withEngine(
        async ({ mem: mem2 }) => {
          const result = await mem2.importAll(bundle);
          expect(result.imported).toBeGreaterThanOrEqual(2);
          expect(result.rooms).toBe(1);
          expect(result.edges).toBeGreaterThanOrEqual(1);
          expect(result.documents).toBe(1);
          expect(mem2.getRoom('ops')?.memoryCount).toBe(2);
          const hits = await mem2.searchDocuments('bundle document body');
          expect(hits.length).toBeGreaterThan(0);
        },
        { provider: hashProvider() },
      );
    });
  });
});

describe('instance isolation', () => {
  it('separate instances on separate DBs share nothing', async () => {
    await withEngine(async ({ mem }) => {
      await mem.remember({ content: 'only in first store' });
      await withEngine(
        async ({ mem: other }) => {
          expect(other.count()).toBe(0);
          const hits = await other.recall({ query: 'first store', strategy: 'vector' });
          expect(hits).toEqual([]);
        },
        { provider: hashProvider() },
      );
    });
  });
});
