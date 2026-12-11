/**
 * Maintenance operations extracted from the engine: consolidation,
 * orphan detection, pruning, and the dream-cycle pipeline.
 * `RMemory` delegates here with its store/provider/remember deps.
 */

import type {
  AgingCleanupResult,
  AgingOptions,
  AgingPreview,
  ConsolidateOptions,
  ConsolidateResult,
  DreamOptions,
  DreamReport,
  EmbeddingProvider,
  LifecycleOptions,
  LifecycleResult,
  Memory,
  OrphanInfo,
  OrphanOptions,
  PruneOptions,
  PruneResult,
  RememberInput,
  RepairOptions,
  RepairReport,
  RoomSummary,
} from './types.js';
import { randomUUID } from 'node:crypto';
import type { SQLiteStore } from './store.js';
import {
  accessSignal,
  cosineDistance,
  hasPolarityDifference,
  jaccard,
  recomputedImportance,
  tokenSet,
} from './scoring.js';
import { normalizeVector } from '../embeddings/shared.js';
import { chunkTextDetailed } from './documents.js';

/** The engine services the extracted operations need. */
export interface EngineDeps {
  store: SQLiteStore;
  provider: EmbeddingProvider;
  remember: (input: RememberInput) => Promise<string>;
}

const MAX_LIMIT = 10000;

function assertLimit(limit: number): void {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > MAX_LIMIT) {
    throw new RangeError(`limit must be an integer between 1 and ${MAX_LIMIT}`);
  }
}


  /**
   * Clusters overlapping memories and merges each cluster via the
   * summarizer. The summary is stored before its sources are deleted, so
   * a summarizer/embedding failure never loses data. Sources get a
   * `derived_from` edge to the summary and a `consolidated` timeline
   * event before removal.
   */
  export async function consolidateMemories(deps: EngineDeps, summarizer: (texts: string[]) => Promise<string>, options: ConsolidateOptions = {}): Promise<ConsolidateResult> {
    const result: ConsolidateResult = { clustersMerged: 0, memoriesRemoved: 0, memoriesAdded: 0 };
    const threshold = options.threshold ?? 0.15;
    if (!Number.isFinite(threshold) || threshold < 0) throw new RangeError('threshold must be a finite number >= 0');
    const maxNeighbors = options.maxNeighbors ?? 30;
    assertLimit(maxNeighbors);
    const onError = options.onError ?? ((error: unknown) => console.error('Error consolidating cluster:', error));

    const dimensions = deps.provider.dimensions;
    const items = deps.store
      .getAllWithEmbeddings(options.filter)
      .filter((m): m is Memory & { embedding: number[] } => m.embedding !== undefined && m.embedding.length === dimensions)
      .map((m) => ({ memory: m, vector: normalizeVector(m.embedding as number[]) }));
    if (items.length <= 1) return result;

    const visited = new Set<string>();
    const byId = new Map(items.map((item) => [item.memory.id, item]));

    // Top-k clustering: one vector query per seed (O(N*k)) instead of a
    // pairwise scan (O(N^2)). Any memory within the distance threshold is
    // by definition among the seed's nearest neighbours, so widening k by
    // the visited count keeps results equivalent in the common case; a
    // scan fallback covers store failures.
    const clusterForSeed = (seed: (typeof items)[number]): Array<{ memory: Memory; distance: number }> => {
      const cluster: Array<{ memory: Memory; distance: number }> = [{ memory: seed.memory, distance: 0 }];
      try {
        const k = Math.min(items.length, maxNeighbors + visited.size + 1);
        const hits = deps.store.queryVector(seed.vector, k, options.filter ? { filter: options.filter } : {});
        for (const hit of hits) {
          if (hit.memory.id === seed.memory.id || visited.has(hit.memory.id)) continue;
          const candidate = byId.get(hit.memory.id);
          if (!candidate) continue;
          const distance = cosineDistance(seed.vector, candidate.vector);
          if (distance <= threshold) cluster.push({ memory: candidate.memory, distance });
        }
      } catch {
        for (const candidate of items) {
          if (candidate.memory.id === seed.memory.id || visited.has(candidate.memory.id)) continue;
          const distance = cosineDistance(seed.vector, candidate.vector);
          if (distance <= threshold) cluster.push({ memory: candidate.memory, distance });
        }
      }
      return cluster;
    };

    for (let i = 0; i < items.length; i++) {
      const seed = items[i];
      if (visited.has(seed.memory.id)) continue;

      const cluster = clusterForSeed(seed);

      const limited = cluster.sort((x, y) => x.distance - y.distance).slice(0, maxNeighbors);
      if (limited.length <= 1) {
        visited.add(seed.memory.id);
        continue;
      }

      const clusterMemories = limited.map((m) => m.memory);
      try {
        const summary = await summarizer(clusterMemories.map((m) => m.content));
        const mergedMetadata: Record<string, unknown> = {};
        for (const member of clusterMemories) Object.assign(mergedMetadata, member.metadata);
        delete mergedMetadata._parentId;
        delete mergedMetadata._documentId;
        mergedMetadata._isConsolidated = true;
        mergedMetadata._consolidatedCount = clusterMemories.length;
        mergedMetadata._sourceIds = clusterMemories.map((m) => m.id);

        const summaryId = await deps.remember({ id: randomUUID(), content: summary, metadata: mergedMetadata });
        result.memoriesAdded += 1;

        for (const member of clusterMemories) {
          visited.add(member.id);
          deps.store.addEdge(summaryId, member.id, 'derived_from');
          deps.store.appendTimeline(member.id, 'consolidated', { replacedBy: summaryId });
          deps.store.deleteMemory(member.id);
          result.memoriesRemoved += 1;
        }
        result.clustersMerged += 1;
      } catch (error) {
        clusterMemories.forEach((m) => visited.add(m.id));
        onError(error);
      }
    }

    return result;
  }

  // --------------------------------------------------------------- maintenance

  /**
   * Finds disconnected, low-importance, unpinned memories worth pruning.
   * Score in [0, 1] blends (1 - importance) with an age factor.
   */
  export function orphansOf(store: SQLiteStore, options: OrphanOptions = {}): OrphanInfo[] {
    const limit = options.limit ?? 20;
    assertLimit(limit);
    const threshold = options.importanceThreshold ?? 0.15;
    if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
      throw new RangeError('importanceThreshold must be between 0 and 1');
    }
    const candidates = store.listMemories({ limit: MAX_LIMIT });
    const counts = store.edgeCounts(candidates.map((m) => m.id));
    const now = Date.now();
    const infos: OrphanInfo[] = [];
    for (const memory of candidates) {
      const degree = counts.get(memory.id);
      if (!degree || degree.incoming + degree.outgoing > 0) continue;
      if (memory.pinned || memory.importance >= threshold) continue;
      const ageDays = Math.max(0, (now - memory.createdAt) / 86_400_000);
      const ageFactor = Math.min(1, ageDays / 30 + 0.25);
      const score = Math.min(1, Math.max(0, (1 - memory.importance) * ageFactor));
      const reasons = ['no edges', 'low importance', 'unpinned'];
      infos.push({ memory, score, reasons });
    }
    infos.sort((a, b) => b.score - a.score);
    return infos.slice(0, limit);
  }

  /**
   * Hard-deletes soft-deleted memories whose deprecation is older than
   * the TTL (default 30 days). Use `dryRun` to preview the victims.
   */
  export function pruneDeprecated(store: SQLiteStore, options: PruneOptions = {}): PruneResult {
    const ttlDays = options.deprecatedTtlDays ?? 30;
    if (!Number.isFinite(ttlDays) || ttlDays < 0) throw new RangeError('deprecatedTtlDays must be a finite number >= 0');
    const cutoff = Date.now() - ttlDays * 86_400_000;
    const victims = store
      .listMemories({ includeDeprecated: true, limit: MAX_LIMIT })
      .filter((m) => m.deprecatedAt !== null && m.deprecatedAt <= cutoff)
      .map((m) => m.id);
    if (options.dryRun === true) return { deleted: 0, ids: victims };
    for (const id of victims) {
      store.appendTimeline(id, 'forgot', { reason: 'prune', hard: true });
      store.deleteMemory(id);
    }
    return { deleted: victims.length, ids: victims };
  }

  /**
   * One-command maintenance pipeline, in canonical phase order:
   * lint -> backlinks -> dedup -> contradict -> orphans -> compact -> verify.
   * A failing phase is recorded and never aborts the others. The
   * contradict phase is fully deterministic (tag/token overlap, cosine
   * band, polarity difference) - see `findContradictions`.
   */
  export async function runDream(store: SQLiteStore, options: DreamOptions = {}): Promise<DreamReport> {
    const startedAt = Date.now();
    const phases: DreamReport['phases'] = [];
    const runPhase = (name: string, fn: () => Record<string, unknown> | 'skipped'): void => {
      try {
        const result = fn();
        if (result === 'skipped') phases.push({ name, status: 'skipped' });
        else phases.push({ name, status: 'ok', details: result });
      } catch (error) {
        phases.push({ name, status: 'error', message: error instanceof Error ? error.message : String(error) });
      }
    };

    runPhase('lint', () => {
      const all = store.listMemories({ limit: MAX_LIMIT });
      let issues = 0;
      for (const memory of all) {
        if (memory.content.trim().length < 3 || memory.importance < 0 || memory.importance > 1) issues++;
      }
      return { checked: all.length, issues };
    });

    runPhase('backlinks', () => {
      const edges = store.listAllEdges(MAX_LIMIT);
      const present = new Set(edges.map((e) => `${e.sourceId}|${e.targetId}|${e.relation}`));
      let added = 0;
      for (const edge of edges) {
        if (edge.relation !== 'similar_to' && edge.relation !== 'possible_duplicate') continue;
        const reverse = `${edge.targetId}|${edge.sourceId}|${edge.relation}`;
        if (!present.has(reverse)) {
          store.addEdge(edge.targetId, edge.sourceId, edge.relation);
          present.add(reverse);
          added++;
        }
      }
      return { added };
    });

    runPhase('dedup', () => {
      const pairs = store
        .listAllEdges(MAX_LIMIT)
        .filter((e) => e.relation === 'possible_duplicate')
        .map((e) => ({ sourceId: e.sourceId, targetId: e.targetId }));
      return { possibleDuplicates: pairs.length, sample: pairs.slice(0, 20) };
    });

    runPhase('contradict', () => {
      const pairs = findContradictions(store, options);
      for (const pair of pairs) {
        store.addEdge(pair.aId, pair.bId, 'contradicts');
        store.addEdge(pair.bId, pair.aId, 'contradicts');
      }
      return { pairs: pairs.length, sample: pairs.slice(0, 20) };
    });

    runPhase('orphans', () => {
      const found = orphansOf(store, { limit: options.orphanLimit ?? 20 });
      return { count: found.length, ids: found.map((o) => o.memory.id) };
    });

    runPhase('compact', () => ({ expiredCacheRowsRemoved: store.deleteExpiredCache() }));

    runPhase('verify', () => {
      const counts = store.verifyCounts();
      return { activeMemories: counts.activeMemories, vectorRows: counts.vectorRows, chunkVectorRows: counts.chunkVectorRows };
    });

    return { phases, startedAt, finishedAt: Date.now() };
  }

  export interface ContradictionPair {
    aId: string;
    bId: string;
    similarity: number;
    tagJaccard: number;
    tokenJaccard: number;
  }

  /**
   * Deterministic contradiction candidates (zero LLM): pairs sharing
   * substantial tag and token overlap, sitting in the cosine band below
   * near-identity, with opposite polarity (negation or antonym split).
   * A one-word negation keeps embeddings near-identical, so only
   * similarity >= 0.99 (effectively the same vector) is treated as a
   * duplicate rather than a contradiction; the polarity gate does the
   * real discrimination either way.
   */
  export function findContradictions(store: SQLiteStore, options: DreamOptions = {}): ContradictionPair[] {
    const maxMemories = options.contradictMaxMemories ?? 200;
    assertLimit(maxMemories);
    const similarityThreshold = options.contradictSimilarityThreshold ?? 0.5;
    const tagJaccardMin = options.contradictTagJaccardMin ?? 0.4;
    if (!Number.isFinite(similarityThreshold) || similarityThreshold < 0 || similarityThreshold > 1) {
      throw new RangeError('contradictSimilarityThreshold must be between 0 and 1');
    }
    if (!Number.isFinite(tagJaccardMin) || tagJaccardMin < 0 || tagJaccardMin > 1) {
      throw new RangeError('contradictTagJaccardMin must be between 0 and 1');
    }

    const dimensions = store.dimensions;
    const items = store
      .getAllWithEmbeddings()
      .filter((m) => m.embedding !== undefined && m.embedding.length === dimensions)
      .slice(0, maxMemories)
      .map((m) => ({
        memory: m,
        vector: normalizeVector(m.embedding as number[]),
        tags: new Set(m.tags.map((t) => t.toLowerCase())),
        tokens: tokenSet(m.content),
      }));

    const pairs: ContradictionPair[] = [];
    for (let i = 0; i < items.length; i++) {
      for (let j = i + 1; j < items.length; j++) {
        const a = items[i];
        const b = items[j];
        const tagJ = jaccard(a.tags, b.tags);
        if (tagJ < tagJaccardMin) continue;
        const tokenJ = jaccard(a.tokens, b.tokens);
        if (tokenJ < 0.2) continue;
        const similarity = 1 - cosineDistance(a.vector, b.vector);
        if (similarity < similarityThreshold || similarity >= 0.99) continue;
        if (!hasPolarityDifference(a.tokens, b.tokens)) continue;
        pairs.push({ aId: a.memory.id, bId: b.memory.id, similarity, tagJaccard: tagJ, tokenJaccard: tokenJ });
      }
    }
    return pairs;
  }

  /** Recomputes every active memory's importance from current signals. */
  export function recomputeImportanceOf(store: SQLiteStore, now: number = Date.now()): { updated: number; considered: number } {
    const memories = store.listMemories({ limit: MAX_LIMIT });
    const counts = store.edgeCounts(memories.map((m) => m.id));
    let updated = 0;
    for (const memory of memories) {
      const degree = counts.get(memory.id);
      const relationCount = degree ? degree.incoming + degree.outgoing : 0;
      const next = recomputedImportance(memory, relationCount, now);
      if (Math.abs(next - memory.importance) > 1e-9) {
        store.updateMemory(memory.id, { importance: next });
        store.appendTimeline(memory.id, 'importance_recomputed', { from: memory.importance, to: next });
        updated++;
      }
    }
    return { updated, considered: memories.length };
  }

  function resolveAgingOptions(options: AgingOptions): Required<AgingOptions> {
    const resolved: Required<AgingOptions> = {
      maxAgeDays: options.maxAgeDays ?? 90,
      maxAccessCount: options.maxAccessCount ?? 3,
      maxDeprecatePercent: options.maxDeprecatePercent ?? 1,
      minDeprecatePerCycle: options.minDeprecatePerCycle ?? 1,
      maxDeprecatePerCycle: options.maxDeprecatePerCycle ?? 50,
    };
    for (const [name, value] of Object.entries(resolved)) {
      if (!Number.isFinite(value) || value < 0) throw new RangeError(`${name} must be a finite number >= 0`);
    }
    if (resolved.maxDeprecatePerCycle < 1) throw new RangeError('maxDeprecatePerCycle must be at least 1');
    return resolved;
  }

  /** Aging candidates (old, rarely accessed, unpinned), capped per cycle, oldest first. */
  export function agingPreviewOf(store: SQLiteStore, options: AgingOptions = {}, now: number = Date.now()): AgingPreview {
    const resolved = resolveAgingOptions(options);
    const cutoff = now - resolved.maxAgeDays * 86_400_000;
    const active = store.listMemories({ limit: MAX_LIMIT });
    const candidates = active
      .filter(
        (m) =>
          !m.pinned &&
          m.createdAt < cutoff &&
          accessSignal(m.accessCount, m.recallCount) <= resolved.maxAccessCount,
      )
      .sort((a, b) => a.createdAt - b.createdAt);
    const rawCap = Math.round((active.length * resolved.maxDeprecatePercent) / 100);
    const cap = Math.min(
      resolved.maxDeprecatePerCycle,
      Math.max(candidates.length === 0 ? 0 : resolved.minDeprecatePerCycle, rawCap),
      Math.max(candidates.length, 0),
    );
    return { candidates: candidates.slice(0, cap), totalCandidates: candidates.length, cap };
  }

  /** Soft-deprecates the capped aging candidate set. */
  export function agingCleanupOf(store: SQLiteStore, options: AgingOptions = {}): AgingCleanupResult {
    const preview = agingPreviewOf(store, options);
    for (const memory of preview.candidates) {
      store.setDeprecated(memory.id, Date.now());
      store.appendTimeline(memory.id, 'deprecated', { reason: 'aging' });
    }
    return { deprecatedIds: preview.candidates.map((m) => m.id), preview };
  }

  /**
   * Rebuilds derivative indexes from the embedding BLOBs (source of
   * truth), and optionally re-embeds active memories that have no stored
   * embedding. Returns counts of what was fixed.
   */
  export async function repairStore(deps: EngineDeps, options: RepairOptions = {}): Promise<RepairReport> {
    const repaired = deps.store.repairIndexes();
    let reembedded = 0;
    if (options.reembedMissing === true) {
      const missing = deps.store.getAllWithEmbeddings().filter((m) => m.embedding === undefined);
      for (const memory of missing) {
        const embedding = await deps.provider.embedText(memory.content, 'passage');
        deps.store.updateMemory(memory.id, { embedding });
        reembedded++;
      }
    }
    return { ...repaired, reembedded };
  }

  const ROOM_TYPE_ORDER = ['decision', 'fact', 'procedure', 'preference', 'insight', 'event', 'reference', 'context', 'note'] as const;

  /** Deterministic room summary: counts plus a type-grouped text digest (no LLM). */
  export function buildRoomSummary(store: SQLiteStore, slug: string): RoomSummary {
    const room = store.getRoom(slug);
    if (!room) throw new Error(`Room not found: ${slug}`);
    const memories = store.listMemories({ room: slug, limit: MAX_LIMIT });

    const tagCountsMap = new Map<string, number>();
    const typeCounts: Record<string, number> = {};
    const authors = new Set<string>();
    for (const memory of memories) {
      for (const tag of memory.tags) tagCountsMap.set(tag, (tagCountsMap.get(tag) ?? 0) + 1);
      typeCounts[memory.memoryType] = (typeCounts[memory.memoryType] ?? 0) + 1;
      if (memory.author) authors.add(memory.author);
    }
    const tagCounts = [...tagCountsMap.entries()]
      .map(([tag, count]) => ({ tag, count }))
      .sort((a, b) => b.count - a.count || a.tag.localeCompare(b.tag))
      .slice(0, 10);

    const lines: string[] = [`Room ${room.slug} - ${room.title}`, `${memories.length} active memories`];
    if (tagCounts.length > 0) lines.push(`Top tags: ${tagCounts.map((t) => `${t.tag} (${t.count})`).join(', ')}`);
    for (const type of ROOM_TYPE_ORDER) {
      const group = memories.filter((m) => m.memoryType === type);
      if (group.length === 0) continue;
      lines.push('', `${type[0].toUpperCase()}${type.slice(1)} (${group.length}):`);
      for (const memory of group.slice(0, 20)) {
        const date = new Date(memory.createdAt).toISOString().slice(0, 10);
        const preview = memory.content.length > 200 ? `${memory.content.slice(0, 197)}...` : memory.content;
        lines.push(`- [${date}] ${preview}`);
      }
      if (group.length > 20) lines.push(`- ... and ${group.length - 20} more`);
    }
    return {
      room,
      memoryCount: memories.length,
      tagCounts,
      typeCounts,
      authors: [...authors].sort(),
      text: lines.join('\n'),
    };
  }

  /** Builds the room summary and stores it as a searchable document. Returns the document id. */
  export async function saveRoomSummaryDocument(deps: EngineDeps, slug: string): Promise<string> {
    const summary = buildRoomSummary(deps.store, slug);
    const docId = `room-summary-${slug}`;
    const now = Date.now();
    const detailed = chunkTextDetailed(summary.text, 800, 100);
    const embeddings = detailed.length > 0 ? await deps.provider.embedTexts(detailed.map((c) => c.text), 'passage') : [];
    deps.store.insertDocumentWithChunks(
      {
        id: docId,
        title: `Room summary: ${slug}`,
        content: summary.text,
        metadata: { room: slug, kind: 'room-summary' },
        contentType: 'room-summary',
        createdAt: now,
        updatedAt: now,
      },
      detailed.map((chunk, i) => ({
        id: `${docId}-chunk-${i}`,
        chunkIndex: i,
        heading: chunk.heading,
        content: chunk.text,
        charStart: chunk.start,
        charEnd: chunk.end,
        embedding: embeddings[i],
        isParent: false,
        parentId: null,
      })),
    );
    return docId;
  }

  /**
   * One lifecycle cycle: phase 1 soft-deprecates aged cold memories under
   * the per-cycle cap, phase 2 hard-prunes deprecated memories past TTL.
   */
  export function lifecycleCycleOf(store: SQLiteStore, options: LifecycleOptions = {}): LifecycleResult {
    const { deprecatedTtlDays = 30, ...agingOptions } = options;
    const aging = agingCleanupOf(store, agingOptions);
    const pruned = pruneDeprecated(store, { deprecatedTtlDays, dryRun: false });
    return { deprecatedIds: aging.deprecatedIds, prunedIds: pruned.ids };
  }

