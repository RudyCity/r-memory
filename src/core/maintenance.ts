/**
 * Maintenance operations extracted from the engine: consolidation,
 * orphan detection, pruning, and the dream-cycle pipeline.
 * `RMemory` delegates here with its store/provider/remember deps.
 */

import type {
  ConsolidateOptions,
  ConsolidateResult,
  DreamReport,
  EmbeddingProvider,
  Memory,
  OrphanInfo,
  OrphanOptions,
  PruneOptions,
  PruneResult,
  RememberInput,
} from './types.js';
import { randomUUID } from 'node:crypto';
import type { SQLiteStore } from './store.js';
import { cosineDistance } from './scoring.js';
import { normalizeVector } from '../embeddings/shared.js';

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

    for (let i = 0; i < items.length; i++) {
      const seed = items[i];
      if (visited.has(seed.memory.id)) continue;

      const cluster: Array<{ memory: Memory; distance: number }> = [{ memory: seed.memory, distance: 0 }];
      for (let j = i + 1; j < items.length; j++) {
        const candidate = items[j];
        if (visited.has(candidate.memory.id)) continue;
        const distance = cosineDistance(seed.vector, candidate.vector);
        if (distance <= threshold) cluster.push({ memory: candidate.memory, distance });
      }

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
   * contradict phase is reported as skipped: it needs a judgment call
   * (summarizer/judge) that this engine deliberately does not fake.
   */
  export async function runDream(store: SQLiteStore, options: { orphanLimit?: number } = {}): Promise<DreamReport> {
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

    runPhase('contradict', () => 'skipped');

    runPhase('orphans', () => {
      const found = orphansOf(store, { limit: options.orphanLimit ?? 20 });
      return { count: found.length, ids: found.map((o) => o.memory.id) };
    });

    runPhase('compact', () => ({ expiredCacheRowsRemoved: store.deleteExpiredCache() }));

    runPhase('verify', () => {
      const counts = store.verifyCounts();
      return { activeMemories: counts.activeMemories, vectorRows: counts.vectorRows };
    });

    return { phases, startedAt, finishedAt: Date.now() };
  }

  // ------------------------------------------------------------- export/import

