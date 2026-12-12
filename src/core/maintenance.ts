/**
 * Maintenance operations extracted from the engine: consolidation,
 * orphan detection, pruning, and the dream-cycle pipeline.
 * `RMemory` delegates here with its store/provider/remember deps.
 */

import type {
  AgingCleanupResult,
  EdgeRelation,
  MemoryEdge,
  Room,
  TimelineEvent,
  Tombstone,
  BulkForgetOptions,
  BulkForgetResult,
  ContradictionPairInfo,
  ForgetOptions,
  UpdateInput,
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
  RememberManyOptions,
  RepairOptions,
  RepairReport,
  RoomSummary,
  WikilinkRef,
} from './types.js';
import { randomUUID } from 'node:crypto';
import { type MemoryPatch, type SQLiteStore } from './store.js';
import {
  DUPLICATE_THRESHOLD,
  SIMILAR_THRESHOLD,
  accessSignal,
  cosineDistance,
  hasPolarityDifference,
  jaccard,
  parseSyncFieldClocks,
  recomputedImportance,
  tokenSet,
} from './scoring.js';
import { normalizeVector } from '../embeddings/shared.js';
import {
  validateAuthor,
  validateAuthorType,
  validateContent,
  validateImportance,
  validateRoomSlug,
  validateSourceType,
  validateTags,
  resolveMemoryType,
  validateEpochMs,
} from './validate.js';
import { chunkTextDetailed } from './documents.js';
import { contentValueHash, sourceHashFor, trustScoreFor } from './store-support.js';
import { validateEntities } from './recall.js';

/** Engine services the extracted partial-update operation needs. */
export interface UpdateDeps {
  store: SQLiteStore;
  provider: EmbeddingProvider;
  applyPrivacy: (text: string) => { text: string; kinds: string[] };
  assertNotTombstoned: (content: string) => void;
  invalidateRecallCache?: () => void;
  resolveWikilinks?: (content: string) => WikilinkRef[];
}

/** The engine services the extracted operations need. */
export interface EngineDeps {
  store: SQLiteStore;
  provider: EmbeddingProvider;
  remember: (input: RememberInput) => Promise<string>;
  /**
   * Embeds passage texts in one batched provider call (privacy policy
   * already applied by the engine). Lets bulk writes avoid one
   * embedding request per row (decisive for remote providers).
   */
  embedPassages?: (texts: string[]) => Promise<number[][]>;
}

/** EngineDeps plus the mutation callbacks bulk operations need. */
export interface BulkDeps extends EngineDeps {
  forget: (id: string, options?: ForgetOptions) => boolean;
  update: (id: string, patch: UpdateInput) => Promise<Memory | null>;
  invalidateRecallCache: () => void;
}

const MAX_LIMIT = 10000;

function assertLimit(limit: number): void {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > MAX_LIMIT) {
    throw new RangeError(`limit must be an integer between 1 and ${MAX_LIMIT}`);
  }
}


  function maintenanceAbortError(job: string): Error {
    const error = new Error(`${job} aborted`);
    error.name = 'AbortError';
    return error;
  }

  /**
   * Clusters overlapping memories and merges each cluster via the
   * summarizer. The summary is stored before its sources are deleted, so
   * a summarizer/embedding failure never loses data. Sources get a
   * `derived_from` edge to the summary and a `consolidated` timeline
   * event before removal.
   *
   * Streaming (WS5): seeds are paged through the corpus in rowid order
   * (`batchSize` at a time) instead of materializing every embedding;
   * per-seed clustering is one top-k vector query (O(N*k)), with k
   * widened by the count of already-skipped hits (visited this batch or
   * summaries created by this run). Deleted sources never reappear in
   * later pages; summaries are skipped via their `_isConsolidated` flag,
   * preserving the old snapshot semantics. A failed vector query marks
   * the seed visited for the rest of its batch (previously a full scan
   * fallback over the in-memory snapshot).
   *
   * With `checkpointJob` set, the last completed rowid is persisted after
   * every batch (cleared on success) and an abort persists it before
   * throwing; `resume: true` continues after it. Reprocessing at most
   * one interrupted batch is idempotent: merged sources are already
   * deleted and summaries are skipped.
   */
  export async function consolidateMemories(deps: EngineDeps, summarizer: (texts: string[]) => Promise<string>, options: ConsolidateOptions = {}): Promise<ConsolidateResult> {
    const result: ConsolidateResult = { clustersMerged: 0, memoriesRemoved: 0, memoriesAdded: 0 };
    const dryRun = options.dryRun === true;
    const plannedClusters: Array<{ memberIds: string[] }> = [];
    const threshold = options.threshold ?? 0.15;
    if (!Number.isFinite(threshold) || threshold < 0) throw new RangeError('threshold must be a finite number >= 0');
    const maxNeighbors = options.maxNeighbors ?? 30;
    assertLimit(maxNeighbors);
    const batchSize = options.batchSize ?? 500;
    assertLimit(batchSize);
    const onError = options.onError ?? ((error: unknown) => console.error('Error consolidating cluster:', error));
    const minTrust = options.minTrust;
    if (minTrust !== undefined && (typeof minTrust !== 'number' || Number.isNaN(minTrust) || minTrust < 0 || minTrust > 1)) {
      throw new RangeError('minTrust must be a number in [0, 1]');
    }
    const segmentChars = options.segmentChars;
    if (segmentChars !== undefined && (!Number.isSafeInteger(segmentChars) || segmentChars < 100)) {
      throw new RangeError('segmentChars must be an integer >= 100');
    }
    if (options.segmentPlanner === true && segmentChars === undefined) {
      throw new RangeError('segmentPlanner requires segmentChars');
    }
    const pairAllowed = (seed: Memory, candidate: Memory): boolean => {
      if (options.decidePair === undefined) return true;
      try {
        return options.decidePair(seed, candidate) !== false;
      } catch {
        return false;
      }
    };
    const segmentTexts = (content: string): string[] => {
      if (segmentChars === undefined || content.length <= segmentChars) return [content];
      const cap = segmentChars;
      const wrapWords = (text: string): string[] => {
        const pieces: string[] = [];
        let current = '';
        for (const word of text.split(/\s+/).filter((w) => w.length > 0)) {
          if (word.length > cap) {
            if (current) pieces.push(current);
            for (let i = 0; i < word.length; i += cap) pieces.push(word.slice(i, i + cap));
            current = '';
          } else if (current && current.length + 1 + word.length > cap) {
            pieces.push(current);
            current = word;
          } else {
            current = current ? `${current} ${word}` : word;
          }
        }
        if (current) pieces.push(current);
        return pieces;
      };
      const sentences = content.split(/(?<=[.!?])\s+/).map((s) => s.trim()).filter((s) => s.length > 0);
      const out: string[] = [];
      let current = '';
      const flush = (): void => {
        if (current) out.push(current);
        current = '';
      };
      for (const sentence of sentences) {
        if (sentence.length > cap) {
          flush();
          out.push(...wrapWords(sentence));
        } else if (current && current.length + 1 + sentence.length > cap) {
          flush();
          current = sentence;
        } else {
          current = current ? `${current} ${sentence}` : sentence;
        }
      }
      flush();
      return out.length > 0 ? out : [content];
    };
    const jobName = options.checkpointJob;
    const persistCheckpoint = (rowid: number) => {
      // A dry run must not persist anything, including resumable checkpoints.
      if (jobName !== undefined && !dryRun) deps.store.setMaintenanceCheckpoint(jobName, rowid);
    };

    const scope = options.filter ? { filter: options.filter } : {};
    const totalAtStart = deps.store.countMemories(scope);
    if (totalAtStart <= 1) {
      if (jobName !== undefined) deps.store.clearMaintenanceCheckpoint(jobName);
      return result;
    }

    if (options.segmentPlanner === true) {
      if (segmentChars === undefined) throw new RangeError('segmentPlanner requires segmentChars');
      // (validated again implicitly: segmentTexts uses segmentChars)
      const abortCheck = (): void => {
        if (options.signal?.aborted) throw maintenanceAbortError('Consolidate');
      };
      interface SegmentUnit { memory: Memory; segIdx: number; text: string; vector: number[] }
      const units: SegmentUnit[] = [];
      const segmentsByMemory = new Map<string, number>();
      const memoryById = new Map<string, Memory>();
      for (const batch of deps.store.iterateWithEmbeddings(options.filter, batchSize)) {
        abortCheck();
        for (const memory of batch) {
          if (memory.metadata._isConsolidated === true) continue;
          if (minTrust !== undefined && memory.trustScore < minTrust) continue;
          const segments = segmentTexts(memory.content);
          if (segments.length === 0) continue;
          let vectors: number[][];
          try {
            vectors = await deps.provider.embedTexts(segments, 'passage');
          } catch (error) {
            onError(error);
            continue;
          }
          memoryById.set(memory.id, memory);
          segmentsByMemory.set(memory.id, segments.length);
          segments.forEach((text, segIdx) => {
            units.push({ memory, segIdx, text, vector: normalizeVector(vectors[segIdx]) });
          });
          if (units.length > 50000) {
            throw new RangeError('segmentPlanner unit cap (50000) exceeded; narrow with filter');
          }
        }
      }
      const visitedUnits = new Set<number>();
      const clusters: SegmentUnit[][] = [];
      for (let i = 0; i < units.length; i++) {
        if (visitedUnits.has(i)) continue;
        abortCheck();
        const seed = units[i];
        const members: SegmentUnit[] = [seed];
        visitedUnits.add(i);
        for (let j = 0; j < units.length && members.length < maxNeighbors; j++) {
          if (j === i || visitedUnits.has(j)) continue;
          const candidate = units[j];
          if (cosineDistance(seed.vector, candidate.vector) > threshold) continue;
          if (!pairAllowed(seed.memory, candidate.memory)) continue;
          members.push(candidate);
          visitedUnits.add(j);
        }
        if (new Set(members.map((m) => m.memory.id)).size >= 2) clusters.push(members);
      }
      const consumedByMemory = new Map<string, number>();
      for (const cluster of clusters) {
        for (const unit of cluster) {
          consumedByMemory.set(unit.memory.id, (consumedByMemory.get(unit.memory.id) ?? 0) + 1);
        }
      }
      const fullyConsumed = new Set(
        [...segmentsByMemory.entries()]
          .filter(([id, total]) => (consumedByMemory.get(id) ?? 0) >= total)
          .map(([id]) => id),
      );
      if (dryRun) {
        for (const cluster of clusters) {
          plannedClusters.push({ memberIds: [...new Set(cluster.map((u) => u.memory.id))] });
        }
        result.clustersMerged = clusters.length;
        result.memoriesRemoved = fullyConsumed.size;
        result.dryRun = true;
        result.plannedClusters = plannedClusters;
        return result;
      }
      const summaries: Array<{ summaryId: string; sourceIds: string[] }> = [];
      for (const cluster of clusters) {
        abortCheck();
        try {
          const summary = await summarizer(cluster.map((u) => u.text));
          const sourceIds = [...new Set(cluster.map((u) => u.memory.id))];
          const mergedMetadata: Record<string, unknown> = {};
          for (const id of sourceIds) Object.assign(mergedMetadata, memoryById.get(id)?.metadata ?? {});
          delete mergedMetadata._parentId;
          delete mergedMetadata._documentId;
          mergedMetadata._isConsolidated = true;
          mergedMetadata._segmentedPlanner = true;
          mergedMetadata._segmentProvenance = cluster.map((u) => `${u.memory.id}#${u.segIdx}`);
          mergedMetadata._sourceIds = sourceIds;
          const summaryId = await deps.remember({ id: randomUUID(), content: summary, metadata: mergedMetadata });
          result.memoriesAdded += 1;
          result.clustersMerged += 1;
          summaries.push({ summaryId, sourceIds });
        } catch (error) {
          onError(error);
        }
      }
      for (const sourceId of fullyConsumed) {
        const covering = summaries.filter((s) => s.sourceIds.includes(sourceId));
        if (covering.length === 0) continue;
        for (const summary of covering) deps.store.addEdge(summary.summaryId, sourceId, 'derived_from');
        deps.store.appendTimeline(sourceId, 'consolidated', { replacedBy: covering[0].summaryId, segmentPlanner: true });
        deps.store.deleteMemory(sourceId);
        result.memoriesRemoved += 1;
      }
      return result;
    }

    const dimensions = deps.provider.dimensions;
    let afterRowid = 0;
    if (jobName !== undefined && options.resume === true) {
      afterRowid = deps.store.getMaintenanceCheckpoint(jobName) ?? 0;
    }
    let lastCompletedRowid = afterRowid;
    const throwIfAborted = () => {
      if (options.signal?.aborted) {
        persistCheckpoint(lastCompletedRowid);
        throw maintenanceAbortError('Consolidate');
      }
    };

    let processed = 0;
    let skippedHits = 0;
    let batchRowids: number[] = [];
    for (const batch of deps.store.iterateWithEmbeddings(options.filter, batchSize, {
      afterRowid,
      onRowids: (rowids) => {
        batchRowids = rowids;
      },
    })) {
      throwIfAborted();
      // Batch-local visited: sources deleted by a merge never reappear in
      // later pages (live queries), summaries are skipped by flag.
      const visited = new Set<string>();
      for (let i = 0; i < batch.length; i++) {
        throwIfAborted();
        const memory = batch[i];
        const rowid = batchRowids[i] ?? lastCompletedRowid;
        processed++;
        if (memory.metadata._isConsolidated === true) {
          skippedHits++;
          lastCompletedRowid = rowid;
          continue;
        }
        if (visited.has(memory.id)) {
          lastCompletedRowid = rowid;
          continue;
        }
        if (!memory.embedding || memory.embedding.length !== dimensions) {
          lastCompletedRowid = rowid;
          continue;
        }
        if (minTrust !== undefined && memory.trustScore < minTrust) {
          visited.add(memory.id);
          lastCompletedRowid = rowid;
          continue;
        }
        const seedVector = normalizeVector(memory.embedding);

        const cluster: Array<{ memory: Memory; distance: number }> = [{ memory, distance: 0 }];
        let queryFailed = false;
        try {
          const k = Math.min(totalAtStart, maxNeighbors + skippedHits + 1);
          const hits = deps.store.queryVector(seedVector, k, scope);
          for (const hit of hits) {
            const hitId = hit.memory.id;
            if (hitId === memory.id || visited.has(hitId)) continue;
            if (hit.memory.metadata._isConsolidated === true) {
              skippedHits++;
              continue;
            }
            if (minTrust !== undefined && hit.memory.trustScore < minTrust) continue;
            if (hit.distance <= threshold && pairAllowed(memory, hit.memory)) {
              cluster.push({ memory: hit.memory, distance: hit.distance });
            }
          }
        } catch (error) {
          queryFailed = true;
          onError(error);
        }
        if (queryFailed) {
          visited.add(memory.id);
          lastCompletedRowid = rowid;
          continue;
        }

        const limited = cluster.sort((x, y) => x.distance - y.distance).slice(0, maxNeighbors);
        if (limited.length <= 1) {
          visited.add(memory.id);
          lastCompletedRowid = rowid;
          continue;
        }

        const clusterMemories = limited.map((m) => m.memory);
        if (dryRun) {
          // Report the cluster without calling the summarizer or touching the store.
          for (const member of clusterMemories) visited.add(member.id);
          result.clustersMerged += 1;
          result.memoriesRemoved += clusterMemories.length;
          plannedClusters.push({ memberIds: clusterMemories.map((m) => m.id) });
          lastCompletedRowid = rowid;
          continue;
        }
        try {
          const summaryTexts = clusterMemories.flatMap((m) => segmentTexts(m.content));
          const summary = await summarizer(summaryTexts);
          const mergedMetadata: Record<string, unknown> = {};
          for (const member of clusterMemories) Object.assign(mergedMetadata, member.metadata);
          delete mergedMetadata._parentId;
          delete mergedMetadata._documentId;
          mergedMetadata._isConsolidated = true;
          mergedMetadata._consolidatedCount = clusterMemories.length;
          mergedMetadata._sourceIds = clusterMemories.map((m) => m.id);
          if (segmentChars !== undefined && summaryTexts.length > clusterMemories.length) {
            mergedMetadata._segmented = true;
            mergedMetadata._segmentCount = summaryTexts.length;
          }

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
        lastCompletedRowid = rowid;
      }
      afterRowid = batchRowids[batchRowids.length - 1] ?? afterRowid;
      persistCheckpoint(lastCompletedRowid);
      options.onProgress?.({ processed, ...result });
    }

    if (jobName !== undefined && !dryRun) deps.store.clearMaintenanceCheckpoint(jobName);
    if (dryRun) {
      result.dryRun = true;
      result.plannedClusters = plannedClusters;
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
    const now = Date.now();
    const infos: OrphanInfo[] = [];
    let batch: Memory[] = [];
    const flushBatch = () => {
      if (batch.length === 0) return;
      const counts = store.edgeCounts(batch.map((m) => m.id));
      for (const memory of batch) {
        const degree = counts.get(memory.id);
        if (!degree || degree.incoming + degree.outgoing > 0) continue;
        if (memory.pinned || memory.importance >= threshold) continue;
        const ageDays = Math.max(0, (now - memory.createdAt) / 86_400_000);
        const ageFactor = Math.min(1, ageDays / 30 + 0.25);
        const score = Math.min(1, Math.max(0, (1 - memory.importance) * ageFactor));
        const reasons = ['no edges', 'low importance', 'unpinned'];
        infos.push({ memory, score, reasons });
      }
      batch = [];
      // Bounded retention: keep only the current top-`limit` between batches.
      if (infos.length > limit * 4) {
        infos.sort((a, b) => b.score - a.score);
        infos.length = limit;
      }
    };
    for (const memory of store.iterateMemories({}, 500)) {
      batch.push(memory);
      if (batch.length >= 500) flushBatch();
    }
    flushBatch();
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
    const dryRun = options.dryRun === true;
    const ids: string[] = [];
    for (const memory of store.iterateMemories({ includeDeprecated: true }, 500)) {
      if (memory.deprecatedAt === null || memory.deprecatedAt > cutoff) continue;
      ids.push(memory.id);
      if (!dryRun) {
        store.appendTimeline(memory.id, 'forgot', { reason: 'prune', hard: true });
        store.deleteMemory(memory.id);
      }
    }
    return { deleted: dryRun ? 0 : ids.length, ids };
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
      let checked = 0;
      let issues = 0;
      for (const memory of store.iterateMemories({}, 500)) {
        checked++;
        if (memory.content.trim().length < 3 || memory.importance < 0 || memory.importance > 1) issues++;
      }
      return { checked, issues };
    });

    runPhase('backlinks', () => {
      // Streaming: per-edge existence check instead of materializing
      // every edge key. Reverse edges inserted mid-scan are seen by
      // later hasEdge checks (writes are immediate), so no duplicates.
      let added = 0;
      for (const edge of store.iterateEdges(500)) {
        if (edge.relation !== 'similar_to' && edge.relation !== 'possible_duplicate') continue;
        if (!store.hasEdge(edge.targetId, edge.sourceId, edge.relation)) {
          store.addEdge(edge.targetId, edge.sourceId, edge.relation);
          added++;
        }
      }
      return { added };
    });

    runPhase('dedup', () => {
      let possibleDuplicates = 0;
      const sample: Array<{ sourceId: string; targetId: string }> = [];
      for (const edge of store.iterateEdges(500)) {
        if (edge.relation !== 'possible_duplicate') continue;
        possibleDuplicates++;
        if (sample.length < 20) sample.push({ sourceId: edge.sourceId, targetId: edge.targetId });
      }
      return { possibleDuplicates, sample };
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
    const items: Array<{ memory: Memory; vector: number[]; tags: Set<string>; tokens: Set<string> }> = [];
    for (const batch of store.iterateWithEmbeddings(undefined, 500)) {
      for (const m of batch) {
        if (m.embedding === undefined || m.embedding.length !== dimensions) continue;
        items.push({
          memory: m,
          vector: normalizeVector(m.embedding),
          tags: new Set(m.tags.map((t) => t.toLowerCase())),
          tokens: tokenSet(m.content),
        });
        if (items.length >= maxMemories) break;
      }
      if (items.length >= maxMemories) break;
    }

    // Blocking (exact-preserving): pairs passing the tag-Jaccard gate
    // must share at least one tag, so candidate pairs come from tag
    // postings instead of the full O(N^2) cross product. Keys encode
    // i*N+j, whose numeric order is the old (i, j) loop order, so the
    // output sequence is unchanged. Worst case (one tag on everything)
    // degenerates to the old pairwise scan with a dedupe set.
    const n = items.length;
    const postings = new Map<string, number[]>();
    items.forEach((item, idx) => {
      for (const tag of item.tags) {
        const list = postings.get(tag);
        if (list) list.push(idx);
        else postings.set(tag, [idx]);
      }
    });
    const candidateKeys = new Set<number>();
    for (const list of postings.values()) {
      for (let a = 0; a < list.length; a++) {
        for (let b = a + 1; b < list.length; b++) {
          candidateKeys.add(list[a] * n + list[b]);
        }
      }
    }
    const pairs: ContradictionPair[] = [];
    for (const key of [...candidateKeys].sort((x, y) => x - y)) {
      const i = Math.floor(key / n);
      const j = key % n;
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
    return pairs;
  }

  /** Recomputes every active memory's importance from current signals. */
  export function recomputeImportanceOf(store: SQLiteStore, now: number = Date.now()): { updated: number; considered: number } {
    let updated = 0;
    let considered = 0;
    let batch: Memory[] = [];
    const flushBatch = () => {
      if (batch.length === 0) return;
      const counts = store.edgeCounts(batch.map((m) => m.id));
      for (const memory of batch) {
        considered++;
        const degree = counts.get(memory.id);
        const relationCount = degree ? degree.incoming + degree.outgoing : 0;
        const next = recomputedImportance(memory, relationCount, now);
        if (Math.abs(next - memory.importance) > 1e-9) {
          store.updateMemory(memory.id, { importance: next });
          store.appendTimeline(memory.id, 'importance_recomputed', { from: memory.importance, to: next });
          updated++;
        }
      }
      batch = [];
    };
    for (const memory of store.iterateMemories({}, 500)) {
      batch.push(memory);
      if (batch.length >= 500) flushBatch();
    }
    flushBatch();
    return { updated, considered };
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
    // Streaming equivalent of filter+sort-oldest+slice: the cap depends
    // only on the active count (known upfront), candidates are collected
    // oldest-first up to a provisional cap, and the rest are just counted.
    const activeCount = store.countMemories({});
    const rawCap = Math.round((activeCount * resolved.maxDeprecatePercent) / 100);
    const provisionalCap = Math.min(
      resolved.maxDeprecatePerCycle,
      Math.max(resolved.minDeprecatePerCycle, rawCap),
    );
    const candidates: Memory[] = [];
    let totalCandidates = 0;
    for (const memory of store.iterateMemories({ order: 'oldest' }, 500)) {
      if (
        memory.pinned ||
        memory.createdAt >= cutoff ||
        accessSignal(memory.accessCount, memory.recallCount) > resolved.maxAccessCount
      ) continue;
      totalCandidates++;
      if (candidates.length < provisionalCap) candidates.push(memory);
    }
    const cap = totalCandidates === 0 ? 0 : Math.min(provisionalCap, totalCandidates);
    return { candidates: candidates.slice(0, cap), totalCandidates, cap };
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
      for (const batch of deps.store.iterateWithEmbeddings(undefined, 500)) {
        for (const memory of batch) {
          if (memory.embedding !== undefined) continue;
          const embedding = await deps.provider.embedText(memory.content, 'passage');
          deps.store.updateMemory(memory.id, { embedding });
          reembedded++;
        }
      }
    }
    return { ...repaired, reembedded };
  }

  const ROOM_TYPE_ORDER = ['decision', 'fact', 'procedure', 'preference', 'insight', 'event', 'reference', 'context', 'note'] as const;

  /** Deterministic room summary: counts plus a type-grouped text digest (no LLM). */
  export function buildRoomSummary(store: SQLiteStore, slug: string): RoomSummary {
    const room = store.getRoom(slug);
    if (!room) throw new Error(`Room not found: ${slug}`);

    // Streaming single pass (recent order): counts for everything, but
    // only the first 20 previews per type are retained — the same items
    // the old list-then-filter produced.
    const tagCountsMap = new Map<string, number>();
    const typeCounts: Record<string, number> = {};
    const authors = new Set<string>();
    const previewsByType = new Map<string, Memory[]>();
    let memoryCount = 0;
    for (const memory of store.iterateMemories({ room: slug }, 500)) {
      memoryCount++;
      for (const tag of memory.tags) tagCountsMap.set(tag, (tagCountsMap.get(tag) ?? 0) + 1);
      typeCounts[memory.memoryType] = (typeCounts[memory.memoryType] ?? 0) + 1;
      if (memory.author) authors.add(memory.author);
      const previews = previewsByType.get(memory.memoryType) ?? [];
      if (previews.length < 20) {
        previews.push(memory);
        previewsByType.set(memory.memoryType, previews);
      }
    }
    const tagCounts = [...tagCountsMap.entries()]
      .map(([tag, count]) => ({ tag, count }))
      .sort((a, b) => b.count - a.count || a.tag.localeCompare(b.tag))
      .slice(0, 10);

    const lines: string[] = [`Room ${room.slug} - ${room.title}`, `${memoryCount} active memories`];
    if (tagCounts.length > 0) lines.push(`Top tags: ${tagCounts.map((t) => `${t.tag} (${t.count})`).join(', ')}`);
    for (const type of ROOM_TYPE_ORDER) {
      const groupCount = typeCounts[type] ?? 0;
      if (groupCount === 0) continue;
      lines.push('', `${type[0].toUpperCase()}${type.slice(1)} (${groupCount}):`);
      for (const memory of previewsByType.get(type) ?? []) {
        const date = new Date(memory.createdAt).toISOString().slice(0, 10);
        const preview = memory.content.length > 200 ? `${memory.content.slice(0, 197)}...` : memory.content;
        lines.push(`- [${date}] ${preview}`);
      }
      if (groupCount > 20) lines.push(`- ... and ${groupCount - 20} more`);
    }
    return {
      room,
      memoryCount,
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

/**
   * Stores many memories, validating every input's shape up front so a
   * malformed row fails before anything is written. Runtime policy
   * failures (strict privacy, tombstones) can still stop mid-batch.
   */
  export async function rememberManyOf(
    deps: EngineDeps,
    inputs: RememberInput[],
    options: RememberManyOptions = {},
  ): Promise<string[]> {
    if (!Array.isArray(inputs)) throw new TypeError('rememberMany expects an array of remember inputs');
    for (const input of inputs) {
      const content = validateContent(input.content);
      validateTags(input.tags);
      if (input.importance !== undefined) validateImportance(input.importance);
      if (input.author !== undefined) validateAuthor(input.author);
      if (input.authorType !== undefined) validateAuthorType(input.authorType, 'agent');
      if (input.sourceType !== undefined) validateSourceType(input.sourceType, 'user');
      resolveMemoryType(input.memoryType ?? input.type, content);
      if (input.room !== undefined) validateRoomSlug(input.room);
    }
    const mode = options.autoLink === undefined ? 'batch' : options.autoLink === true ? 'full' : options.autoLink === false ? 'none' : options.autoLink;
    if (mode !== 'batch' && mode !== 'full' && mode !== 'none') {
      throw new TypeError(`Invalid autoLink mode '${String(options.autoLink)}'. Valid values: batch, full, false`);
    }
    if (mode === 'batch' && inputs.length > 2000) {
      throw new RangeError('rememberMany batch auto-linking supports at most 2000 inputs per call; split the batch or pass autoLink: false');
    }
    // One batched embedding pass for all rows that need one (the engine
    // applies the privacy policy inside embedPassages; masking is
    // idempotent, so the per-row remember() produces identical text).
    // This turns N embedding requests into one for remote providers and
    // amortizes per-call overhead for local ones. Rows with explicit
    // embeddings/images/deferred embeds are left to the normal path.
    let precomputed: Array<number[] | undefined> | undefined;
    if (deps.embedPassages && inputs.length > 1) {
      const needEmbed: Array<{ index: number; text: string }> = [];
      inputs.forEach((input, index) => {
        if (input.embedding || input.image || input.deferEmbed === true) return;
        const text = typeof input.content === 'string' ? input.content : JSON.stringify(input.content);
        needEmbed.push({ index, text });
      });
      if (needEmbed.length > 0) {
        const embeddings = await deps.embedPassages(needEmbed.map((e) => e.text));
        precomputed = new Array<number[] | undefined>(inputs.length);
        needEmbed.forEach((entry, k) => {
          precomputed![entry.index] = embeddings[k];
        });
      }
    }
    const ids: string[] = [];
    for (let i = 0; i < inputs.length; i++) {
      const input = inputs[i];
      const embedding = precomputed?.[i];
      ids.push(await deps.remember(embedding ? { ...input, embedding, autoLink: mode === 'full' } : { ...input, autoLink: mode === 'full' }));
    }
    if (mode === 'batch' && ids.length > 1) {
      linkBatchInternally(deps, ids);
    }
    return ids;
  }

  /** Pairwise cosine linking restricted to memories inserted by one batch. */
  function linkBatchInternally(deps: EngineDeps, ids: string[]): void {
    const vectors: Array<{ id: string; vector: number[] }> = [];
    for (const id of ids) {
      const memory = deps.store.getMemory(id, { withEmbedding: true });
      if (memory?.embedding && memory.embedding.length === deps.provider.dimensions) {
        vectors.push({ id, vector: normalizeVector(memory.embedding) });
      }
    }
    for (let i = 0; i < vectors.length; i++) {
      for (let j = i + 1; j < vectors.length; j++) {
        const similarity = 1 - cosineDistance(vectors[i].vector, vectors[j].vector);
        if (similarity >= DUPLICATE_THRESHOLD) {
          deps.store.addEdge(vectors[i].id, vectors[j].id, 'possible_duplicate');
          deps.store.addEdge(vectors[j].id, vectors[i].id, 'possible_duplicate');
        } else if (similarity >= SIMILAR_THRESHOLD) {
          deps.store.addEdge(vectors[i].id, vectors[j].id, 'similar_to');
          deps.store.addEdge(vectors[j].id, vectors[i].id, 'similar_to');
        }
      }
    }
  }

  /**
   * Rebuilds cosine auto-link edges across the whole active corpus:
   * one neighbour query per memory. Opt-in maintenance for corpora
   * imported with auto-linking disabled. Returns edges added.
   */
  export function autoLinkSimilarOf(deps: EngineDeps): { edgesAdded: number; considered: number } {
    let edgesAdded = 0;
    let considered = 0;
    const existing = new Set(
      deps.store.listAllEdges(MAX_LIMIT).map((e) => `${e.sourceId}|${e.targetId}|${e.relation}`),
    );
    for (const batch of deps.store.iterateWithEmbeddings(undefined, 500)) {
      considered += batch.length;
      for (const memory of batch) {
        if (!memory.embedding) continue;
        const neighbours = deps.store.queryVector(memory.embedding, 21, {});
        for (const hit of neighbours) {
          if (hit.memory.id === memory.id || hit.similarity === undefined) continue;
          const relation = hit.similarity >= DUPLICATE_THRESHOLD ? 'possible_duplicate' : hit.similarity >= SIMILAR_THRESHOLD ? 'similar_to' : null;
          if (!relation) continue;
          const key = `${memory.id}|${hit.memory.id}|${relation}`;
          if (!existing.has(key)) {
            deps.store.addEdge(memory.id, hit.memory.id, relation);
            existing.add(key);
            edgesAdded++;
          }
        }
      }
    }
    return { edgesAdded, considered };
  }

  /** Soft-deletes (or hard-erases with `hard: true`) every active memory carrying a tag. */
  export function forgetByTagOf(deps: BulkDeps, tag: string, options: BulkForgetOptions = {}): BulkForgetResult {
    const cleaned = validateTags([tag]);
    if (cleaned.length === 0) throw new TypeError('tag must not be empty');
    const ids: string[] = [];
    for (const memory of deps.store.iterateMemories({ tags: cleaned }, 500)) {
      ids.push(memory.id);
      deps.forget(memory.id, options);
    }
    return { forgotten: ids.length, ids };
  }

  /** Deprecates aged, rarely-accessed memories (same candidate rules as aging). */
  export function forgetColdOf(deps: BulkDeps, options: AgingOptions & BulkForgetOptions = {}): BulkForgetResult {
    if (options.hard === true) {
      const preview = agingPreviewOf(deps.store, options);
      const ids = preview.candidates.map((m) => m.id);
      for (const id of ids) deps.forget(id, { hard: true, reason: options.reason });
      return { forgotten: ids.length, ids };
    }
    const result = agingCleanupOf(deps.store, options);
    if (result.deprecatedIds.length > 0) deps.invalidateRecallCache();
    return { forgotten: result.deprecatedIds.length, ids: result.deprecatedIds };
  }

  /** Soft-deletes (or hard-erases) every active memory. */
  export function forgetAllOf(deps: BulkDeps, options: BulkForgetOptions = {}): BulkForgetResult {
    const ids: string[] = [];
    for (const memory of deps.store.iterateMemories({}, 500)) {
      ids.push(memory.id);
      deps.forget(memory.id, options);
    }
    return { forgotten: ids.length, ids };
  }

  /** All contradiction pairs currently linked, with both memories resolved. */
  export function contradictionsOf(store: SQLiteStore): ContradictionPairInfo[] {
    const seen = new Set<string>();
    const out: ContradictionPairInfo[] = [];
    for (const edge of store.iterateEdges(500)) {
      if (edge.relation !== 'contradicts') continue;
      const [aId, bId] = [edge.sourceId, edge.targetId].sort();
      const key = `${aId}|${bId}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push({ aId, bId, a: store.getMemory(aId), b: store.getMemory(bId) });
    }
    return out;
  }

  /** Removes both directions of a contradiction link. */
  export function undoContradictionOf(deps: BulkDeps, aId: string, bId: string): boolean {
    const removed = deps.store.deleteEdgesBetween(aId, bId, 'contradicts');
    if (removed === 0) return false;
    deps.store.appendTimeline(aId, 'contradiction_undone', { with: bId });
    deps.invalidateRecallCache();
    return true;
  }

  /** Removes a supersedes link and restores the superseded memory. */
  export function undoSupersedeOf(deps: BulkDeps, oldId: string, newId: string): boolean {
    if (!deps.store.deleteEdge(oldId, newId, 'supersedes')) return false;
    const old = deps.store.getMemory(oldId);
    if (old && old.deprecatedAt !== null) {
      deps.store.setDeprecated(oldId, null);
      deps.store.appendTimeline(oldId, 'supersession_undone', { wasReplacedBy: newId });
    }
    deps.invalidateRecallCache();
    return true;
  }

  /** Adjusts importance by a small delta (helpful +0.1, unhelpful −0.1 by default). Returns the new importance, or null. */
  export async function feedbackOf(deps: BulkDeps, id: string, helpful: boolean, delta = 0.1): Promise<number | null> {
    if (!Number.isFinite(delta) || delta < 0 || delta > 1) throw new RangeError('delta must be between 0 and 1');
    const existing = deps.store.getMemory(id);
    if (!existing) return null;
    const next = Math.min(1, Math.max(0, existing.importance + (helpful ? delta : -delta)));
    await deps.update(id, { importance: next });
    return next;
  }

const EDGE_RELATIONS: readonly EdgeRelation[] = [
  'similar_to',
  'possible_duplicate',
  'supersedes',
  'contradicts',
  'references',
  'derived_from',
  'replies_to',
];

/** Adds a typed edge between two existing memories. */
  export function linkMemoriesOf(store: SQLiteStore, sourceId: string, targetId: string, relation: EdgeRelation): boolean {

    if (!(EDGE_RELATIONS as readonly string[]).includes(relation)) {
      throw new TypeError(`Invalid edge relation '${String(relation)}'. Valid values: ${EDGE_RELATIONS.join(', ')}`);
    }
    if (!store.getMemory(sourceId) || !store.getMemory(targetId)) return false;
    store.addEdge(sourceId, targetId, relation);
    store.appendTimeline(sourceId, 'edge_added', { targetId, relation });
    return true;
  }

  /** All edges touching a memory (either direction). */
  export function edgesForOf(store: SQLiteStore, memoryId: string): MemoryEdge[] {
    return store.listEdgesFor(memoryId);
  }

  /** Neighbours of a memory with the connected memories resolved. */
  export function neighborsOf(store: SQLiteStore, memoryId: string, relation?: EdgeRelation): Array<{ edge: MemoryEdge; memory: Memory }> {
    const out: Array<{ edge: MemoryEdge; memory: Memory }> = [];
    for (const edge of store.listEdgesFor(memoryId)) {
      if (relation !== undefined && edge.relation !== relation) continue;
      const otherId = edge.sourceId === memoryId ? edge.targetId : edge.sourceId;
      const memory = store.getMemory(otherId);
      if (memory) out.push({ edge, memory });
    }
    return out;
  }

  /** Append-only audit history for one memory (newest first); survives hard deletion. */
  export function timelineOf(store: SQLiteStore, memoryId: string, limit = 50): TimelineEvent[] {
    assertLimit(limit);
    return store.listTimeline(memoryId, limit);
  }

  /** All live tombstones. */
  export function tombstonesOf(store: SQLiteStore): Tombstone[] {
    return store.listTombstones();
  }

  /** Removes the tombstone for an exact (unnormalized) content value. */
  export function removeTombstoneOf(store: SQLiteStore, content: string): boolean {

    return store.removeTombstone(contentValueHash(content));
  }

  export function listTagsOf(store: SQLiteStore): Array<{ name: string; count: number }> {
    return store.listTags();
  }

  export function renameTagOf(store: SQLiteStore, from: string, to: string): number {

    const source = from.trim();
    const target = to.trim();
    if (!source || !target) throw new TypeError('tag names must not be empty');
    const renamed = store.renameTag(source, target);
        return renamed;
  }

  export function deleteTagOf(store: SQLiteStore, tag: string): number {

    const deleted = store.deleteTag(tag);
        return deleted;
  }

  // ---------------------------------------------------------------------- rooms

  /** Creates a room (idempotent). The slug is normalized to lowercase. */
  export function createRoomOf(store: SQLiteStore, slug: string, title?: string, description?: string | null): Room {

    const normalized = validateRoomSlug(slug);
    return store.createRoom(normalized, title ?? normalized, description ?? null);
  }

  export function getRoomOf(store: SQLiteStore, slug: string): Room | null {
    return store.getRoom(validateRoomSlug(slug));
  }

  export function listRoomsOf(store: SQLiteStore): Room[] {
    return store.listRooms();
  }

  /** Updates room title/description. Returns false when the room is unknown. */
  export function updateRoomOf(store: SQLiteStore, slug: string, patch: { title?: string; description?: string | null }): boolean {

    return store.updateRoom(validateRoomSlug(slug), patch);
  }

  /** Deletes a room and its links; the memories themselves are kept. */
  export function deleteRoomOf(store: SQLiteStore, slug: string): boolean {

    return store.deleteRoom(validateRoomSlug(slug));
  }

  /** Files an existing memory into an existing room with optional author attribution. */
  export function addToRoomOf(store: SQLiteStore, slug: string, memoryId: string, author?: string): boolean {

    const normalized = validateRoomSlug(slug);
    if (!store.getRoom(normalized)) return false;
    if (!store.getMemory(memoryId)) return false;
    store.linkMemoryToRoom(normalized, memoryId, author !== undefined ? validateAuthor(author) : null);
    return true;
  }

  export function removeFromRoomOf(store: SQLiteStore, slug: string, memoryId: string): boolean {

    const removed = store.unlinkMemoryFromRoom(validateRoomSlug(slug), memoryId);
        return removed;
  }

/**
   * Partial in-place update. Only provided fields change; content changes
   * are privacy-filtered, tombstone-checked, and re-embedded. Returns the
   * updated memory, or null when the id is unknown.
   */
  export async function updateMemoryOf(deps: UpdateDeps, id: string, input: UpdateInput): Promise<Memory | null> {

const existing = deps.store.getMemory(id, { withEmbedding: true });
    if (!existing) return null;

    const patch: MemoryPatch = {};
    const changedFields: string[] = [];
    let wikilinkRefs: WikilinkRef[] | null = null;
    let structuredJson = false;

    const maskValue = (value: unknown, depth = 0): unknown => {
      if (typeof value === 'string') return deps.applyPrivacy(value).text;
      if (Array.isArray(value)) return depth >= 5 ? value : value.map((v) => maskValue(v, depth + 1));
      if (value !== null && typeof value === 'object') {
        if (depth >= 5) return value;
        const out: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(value as Record<string, unknown>)) out[k] = maskValue(v, depth + 1);
        return out;
      }
      return value;
    };

    if (input.content !== undefined) {
      structuredJson = typeof input.content !== 'string' && input.content !== null && typeof input.content === 'object';
      const validated = validateContent(structuredJson ? JSON.stringify(input.content) : input.content);
      const processed = deps.applyPrivacy(validated).text;
      if (processed !== existing.content) {
        deps.assertNotTombstoned(processed);
        patch.content = processed;
        patch.embedding = await deps.provider.embedText(processed, 'passage');
        changedFields.push('content');
        wikilinkRefs = deps.resolveWikilinks ? deps.resolveWikilinks(processed) : null;
      }
    }
    if (input.tags !== undefined) {
      patch.tags = validateTags(input.tags).map((tag) => deps.applyPrivacy(tag).text);
      changedFields.push('tags');
    }
    if (input.metadata !== undefined || wikilinkRefs !== null) {
      const maskedIncoming = input.metadata !== undefined
        ? (maskValue(input.metadata) as Record<string, unknown>)
        : {};
      patch.metadata = { ...existing.metadata, ...maskedIncoming };
      if (wikilinkRefs !== null) patch.metadata.wikilinks = wikilinkRefs;
      if (structuredJson) patch.metadata._contentType = 'json';
      changedFields.push('metadata');
    }
    if (input.entities !== undefined) {
      patch.entities = validateEntities(input.entities);
      changedFields.push('entities');
    }
    if (input.category !== undefined) {
      if (input.category === null) {
        patch.category = null;
      } else {
        if (typeof input.category !== 'string' || input.category.trim().length === 0) {
          throw new TypeError('category must be a non-empty string or null');
        }
        if (input.category.length > 128) throw new RangeError('category must be at most 128 characters');
        patch.category = input.category.trim();
      }
      changedFields.push('category');
    }
    const typeInput = input.memoryType ?? input.type;
    if (typeInput !== undefined) {
      patch.memoryType = resolveMemoryType(typeInput, existing.content);
      changedFields.push('memoryType');
    }
    if (input.importance !== undefined) {
      patch.importance = validateImportance(input.importance);
      changedFields.push('importance');
    }
    if (input.pinned !== undefined) {
      patch.pinned = input.pinned === true;
      changedFields.push('pinned');
    }
    if (input.author !== undefined) {
      patch.author = input.author === null ? null : deps.applyPrivacy(validateAuthor(input.author)).text;
      changedFields.push('author');
    }
    if (input.authorType !== undefined) {
      patch.authorType = validateAuthorType(input.authorType, existing.authorType);
      changedFields.push('authorType');
    }
    if (input.source !== undefined) {
      patch.source = input.source === null ? null : deps.applyPrivacy(input.source).text;
      changedFields.push('source');
    }
    if (input.sourceType !== undefined) {
      patch.sourceType = validateSourceType(input.sourceType, existing.sourceType);
      changedFields.push('sourceType');
    }
    if (input.slug !== undefined) {
      patch.slug = input.slug;
      changedFields.push('slug');
    }
    if (input.validFrom !== undefined) {
      patch.validFrom = input.validFrom === null ? null : validateEpochMs(input.validFrom, 'validFrom') ?? null;
      changedFields.push('validFrom');
    }
    if (input.validUntil !== undefined) {
      patch.validUntil = input.validUntil === null ? null : validateEpochMs(input.validUntil, 'validUntil') ?? null;
      changedFields.push('validUntil');
    }

    // Provenance fields changed -> refresh trust score and tamper-evident hash.
    const provenanceTouched =
      patch.content !== undefined ||
      patch.author !== undefined ||
      patch.authorType !== undefined ||
      patch.source !== undefined ||
      patch.sourceType !== undefined ||
      patch.memoryType !== undefined ||
      patch.pinned !== undefined;
    if (provenanceTouched) {
      const finalAuthorType = patch.authorType ?? existing.authorType;
      const finalSourceType = patch.sourceType ?? existing.sourceType;
      const finalPinned = patch.pinned ?? existing.pinned;
      patch.trustScore = trustScoreFor(finalSourceType, finalAuthorType, finalPinned);
      patch.sourceHash = sourceHashFor({
        content: patch.content ?? existing.content,
        author: patch.author !== undefined ? patch.author : existing.author,
        authorType: finalAuthorType,
        source: patch.source !== undefined ? patch.source : existing.source,
        sourceType: finalSourceType,
        createdAt: existing.createdAt,
        memoryType: patch.memoryType ?? existing.memoryType,
      });
    }

    // Per-field sync clocks: stamp every changed field so delta sync can
    // merge concurrent edits field-by-field instead of whole-row.
    if (changedFields.length > 0) {
      const now = Date.now();
      const clocks = parseSyncFieldClocks(existing.metadata._syncFields);
      for (const field of changedFields) clocks[field] = now;
      patch.metadata = { ...(patch.metadata ?? existing.metadata), _syncFields: clocks };
    }

    deps.store.updateMemory(id, patch);
    if (changedFields.length > 0) {
      deps.invalidateRecallCache?.();
      deps.store.appendTimeline(id, 'updated', { fields: changedFields });
      if (input.pinned !== undefined && input.pinned !== existing.pinned) {
        deps.store.appendTimeline(id, input.pinned ? 'pinned' : 'unpinned', {});
      }
    }
    return deps.store.getMemory(id);
  }
