/**
 * Recall/search read pipeline, extracted from the engine facade.
 *
 * Candidate collection (vector + lexical store queries) is cached by the
 * in-memory recall cache; fusion scoring, boosts, strict/minScore
 * filtering, and explain assembly replay identically on warm hits.
 */

import { createHash } from 'node:crypto';
import type {
  EmbeddingProvider,
  Memory,
  QueryResult,
  RecallExplanation,
  RecallOptions,
  RecallStrategy,
  SearchOptions,
  UnifiedRecallOptions,
  UnifiedSearchResult,
} from './types.js';
import { searchDocumentChunks } from './engine-documents.js';
import type { MemoryScope, SQLiteStore } from './store.js';
import {
  FUSION_WEIGHT_HYBRID,
  FUSION_WEIGHT_VECTOR,
  RRF_K,
  applyBoosts,
  cosineDistance,
  graphBoost,
  isMemoryType,
  jaccard,
  tokenSet,
  recencyScore,
  salienceScore,
  type BoostConfig,
} from './scoring.js';
import { RecallCache, type CachedHit } from './recall-cache.js';
import { assertLimit, validateEpochMs, validateRoomSlug, validateTags } from './validate.js';

export interface RecallDeps {
  store: SQLiteStore;
  provider: EmbeddingProvider;
  boostConfig: BoostConfig;
  cache: RecallCache;
  /** SQLite data_version probe for cross-instance cache freshness (optional). */
  getDataVersion?: () => number;
  /** Memoized query-text embedding (optional; falls back to provider.embedText). */
  embedQueryText?: (text: string) => Promise<number[]>;
}

const RECALL_STRATEGIES: readonly RecallStrategy[] = ['fusion', 'vector', 'fts5', 'hybrid', 'graph', 'auto'];

/**
 * Adaptive ('auto') strategy resolution from the already-fetched legs.
 * `fusion` requires mutual agreement: the lexical #1 must appear in the
 * vector top-5 AND the vector #1 must appear in the lexical top-5. A
 * single shared id anywhere in the top-5 is too weak a signal on small
 * corpora (measured: recall@1 80.8% with the loose rule vs 98.1% for
 * pure vector on the planted-paraphrase eval, real EmbeddingGemma).
 * Anything short of mutual agreement treats the lexical leg as noise
 * for this query (paraphrase-style) and uses the vector ranking.
 */
function resolveAutoStrategy(
  isTextQuery: boolean,
  candidateSet: { vectorHits: CachedHit[]; lexicalHits: CachedHit[] },
): Exclude<RecallStrategy, 'auto'> {
  if (!isTextQuery) return 'vector';
  const { vectorHits, lexicalHits } = candidateSet;
  if (vectorHits.length === 0 || lexicalHits.length === 0) return 'vector';
  const probe = 5;
  const vectorTop = vectorHits.slice(0, probe).map((h) => h.memory.id);
  const lexicalTop = lexicalHits.slice(0, probe).map((h) => h.memory.id);
  const agreement = vectorTop.includes(lexicalTop[0]) && lexicalTop.includes(vectorTop[0]);
  return agreement ? 'fusion' : 'vector';
}

interface Candidate {
  memory: Memory;
  distance: number;
  similarity?: number;
  vecRank?: number;
  lexRank?: number;
  hybridRank?: number;
  baseScore: number;
  vectorContribution: number;
  lexicalContribution: number;
  hybridContribution: number;
  graphContribution: number;
  score: number;
}

function resolveBoosts(base: BoostConfig, options: RecallOptions): BoostConfig {
  const resolve = (value: boolean | number | undefined, configured: number): number | undefined => {
    if (value === undefined) return undefined;
    if (typeof value === 'boolean') return value ? configured : 0;
    if (typeof value !== 'number' || !Number.isFinite(value)) throw new RangeError('boost weights must be finite numbers');
    return Math.min(1, Math.max(0, value));
  };
  let salienceWeight = base.salienceWeight;
  let recencyWeight = base.recencyWeight;
  const salience = resolve(options.salience, base.salienceWeight);
  if (salience !== undefined) salienceWeight = salience;
  const recency = resolve(options.recency, base.recencyWeight);
  if (recency !== undefined) recencyWeight = recency;
  if (options.decayFactor !== undefined) {
    if (!Number.isFinite(options.decayFactor) || options.decayFactor < 0) {
      throw new RangeError('decayFactor must be a finite number >= 0');
    }
    if (options.decayFactor > 0) recencyWeight = Math.min(1, options.decayFactor);
  }
  return { salienceWeight, recencyWeight };
}

function scopeFrom(options: {
  filter?: Record<string, unknown>;
  room?: string;
  tags?: string[];
  type?: import('./types.js').MemoryType;
  memoryType?: import('./types.js').MemoryType;
  at?: number;
  after?: number;
  before?: number;
  excludeIds?: string[];
  minTrust?: number;
  entities?: string[];
  category?: string;
}): MemoryScope {
  const type = options.memoryType ?? options.type;
  if (type !== undefined && !isMemoryType(type)) throw new TypeError(`Invalid memory type '${String(type)}'`);
  if (options.minTrust !== undefined && (typeof options.minTrust !== 'number' || Number.isNaN(options.minTrust) || options.minTrust < 0 || options.minTrust > 1)) {
    throw new RangeError('minTrust must be a number in [0, 1]');
  }
  return {
    filter: options.filter,
    room: options.room !== undefined ? validateRoomSlug(options.room) : undefined,
    tags: options.tags !== undefined ? validateTags(options.tags) : undefined,
    type,
    at: validateEpochMs(options.at, 'at'),
    after: validateEpochMs(options.after, 'after'),
    before: validateEpochMs(options.before, 'before'),
    excludeIds: options.excludeIds,
    minTrust: options.minTrust,
    entities: options.entities !== undefined ? validateEntities(options.entities) : undefined,
    category: options.category,
  };
}

export function validateEntities(entities: string[]): string[] {
  if (!Array.isArray(entities)) throw new TypeError('entities must be an array of strings');
  const out: string[] = [];
  for (const e of entities) {
    if (typeof e !== 'string' || e.trim().length === 0) throw new TypeError('Each entity must be a non-empty string');
    if (e.length > 128) throw new RangeError('Each entity must be at most 128 characters');
    if (!out.includes(e)) out.push(e);
  }
  if (out.length > 32) throw new RangeError('At most 32 entities are allowed');
  return out;
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const entries = Object.entries(value as Record<string, unknown>).sort(([a], [b]) => (a < b ? -1 : 1));
  return `{${entries.map(([key, v]) => `${JSON.stringify(key)}:${stableStringify(v)}`).join(',')}}`;
}

function queryKeyMaterial(query: string | Buffer | Uint8Array): string {
  if (typeof query === 'string') return `text:${query}`;
  const hash = createHash('sha256').update(query).digest('hex');
  return `bytes:${hash}`;
}

function cacheKeyFor(
  strategy: RecallStrategy,
  limit: number,
  query: string | Buffer | Uint8Array,
  scope: MemoryScope,
  quantizedMode = '',
): string {
  const material = [
    strategy,
    quantizedMode,
    String(limit),
    queryKeyMaterial(query),
    stableStringify({
      filter: scope.filter ?? null,
      room: scope.room ?? null,
      tags: scope.tags ? [...scope.tags].sort() : null,
      type: scope.type ?? null,
      at: scope.at ?? null,
      after: scope.after ?? null,
      before: scope.before ?? null,
      excludeIds: scope.excludeIds ? [...scope.excludeIds] : null,
      includeDeprecated: scope.includeDeprecated === true,
      minTrust: scope.minTrust ?? null,
      entities: scope.entities ? [...scope.entities].sort() : null,
      category: scope.category ?? null,
    }),
  ].join('\n');
  return createHash('sha256').update(material).digest('hex');
}

function toCachedHit(hit: { memory: Memory; distance: number; similarity?: number }): CachedHit {
  return { memory: hit.memory, distance: hit.distance, similarity: hit.similarity };
}

/**
 * Maximal-marginal-relevance reordering of the candidate pool:
 * greedily picks the hit maximizing (1-lambda)*relevanceScore -
 * lambda*maxSimilarityToSelected, with relevance normalized by the
 * pool's top score and similarity from stored embeddings (missing
 * embeddings count as dissimilar). Pool is capped at 256; the tail
 * beyond the cap keeps its relative order after the selection.
 */
function mmrSelect(deps: RecallDeps, pool: QueryResult[], lambda: number): QueryResult[] {
  const cap = pool.slice(0, 256);
  if (cap.length <= 1) return pool;
  const vectors = new Map<string, number[]>();
  for (const hit of cap) {
    const stored = deps.store.getMemory(hit.memory.id, { withEmbedding: true });
    if (stored?.embedding) vectors.set(hit.memory.id, stored.embedding);
  }
  const maxScore = Math.max(1e-9, ...cap.map((h) => h.score ?? 0));
  const similarity = (a: QueryResult, b: QueryResult): number => {
    const va = vectors.get(a.memory.id);
    const vb = vectors.get(b.memory.id);
    if (!va || !vb) return 0;
    return 1 - cosineDistance(va, vb);
  };
  const selected: QueryResult[] = [];
  const remaining = [...cap];
  while (remaining.length > 0) {
    let bestIdx = 0;
    let bestValue = -Infinity;
    for (let i = 0; i < remaining.length; i++) {
      const cand = remaining[i];
      let maxSim = 0;
      for (const sel of selected) maxSim = Math.max(maxSim, similarity(cand, sel));
      const value = (1 - lambda) * ((cand.score ?? 0) / maxScore) - lambda * maxSim;
      if (value > bestValue) {
        bestValue = value;
        bestIdx = i;
      }
    }
    selected.push(remaining.splice(bestIdx, 1)[0]);
  }
  return [...selected, ...pool.slice(cap.length)];
}

/**
 * Ranked recall by meaning and/or keyword.
 *
 * Strategies: `vector` (cosine only), `fts5` (keyword only), `hybrid`
 * (vector + FTS5 via Reciprocal Rank Fusion, k=60), `fusion` (default:
 * the vector ranking weighted x1.7 fused with the hybrid ranking x1),
 * `graph` (hybrid plus a log-scaled edge-degree boost). Salience and
 * recency boosts are applied additively after fusion unless disabled.
 *
 * @throws TypeError on a blank query or invalid option shapes
 * @throws RangeError on an out-of-range limit or decayFactor
 */
export async function executeRecall(deps: RecallDeps, options: RecallOptions): Promise<QueryResult[]> {
  const limit = options.limit ?? 5;
  assertLimit(limit);
  const requestedStrategy: RecallStrategy = options.strategy ?? 'fusion';
  if (!(RECALL_STRATEGIES as readonly string[]).includes(requestedStrategy)) {
    throw new TypeError(`Invalid recall strategy '${String(requestedStrategy)}'. Valid values: ${RECALL_STRATEGIES.join(', ')}`);
  }
  // 'auto' resolves to an effective strategy after the legs are fetched;
  // the cache key below still uses the requested strategy.
  let strategy: RecallStrategy = requestedStrategy;
  const boosts = resolveBoosts(deps.boostConfig, options);
  const scope = scopeFrom(options);
  const offset = options.offset ?? 0;
  if (!Number.isSafeInteger(offset) || offset < 0) throw new RangeError('offset must be a non-negative integer');
  const totalWanted = limit + offset;
  const candidateLimit = totalWanted * 4 + 16;

  const isTextQuery = typeof options.query === 'string';
  if (isTextQuery && (options.query as string).trim().length === 0) {
    throw new TypeError('Recall query must be a non-empty string');
  }
  if (!isTextQuery && !(options.query instanceof Uint8Array)) {
    throw new TypeError('Recall query must be a string or binary image data');
  }

  const needsVector = requestedStrategy !== 'fts5';
  const needsLexical = requestedStrategy !== 'vector' && isTextQuery;
  if (options.deadlineMs !== undefined && (!Number.isFinite(options.deadlineMs) || options.deadlineMs <= 0)) {
    throw new RangeError('deadlineMs must be a finite number > 0');
  }
  const deadlineAt = options.deadlineMs !== undefined ? Date.now() + options.deadlineMs : Number.POSITIVE_INFINITY;
  const pastDeadline = () => Date.now() >= deadlineAt;
  if (deps.getDataVersion) deps.cache.syncDataVersion(deps.getDataVersion());
  // ANN (HNSW) takes precedence over the quantized shadow index when both
  // are configured: queryVector already dispatches to ANN, which has the
  // better latency/quality trade-off at scale.
  const useQuantized = options.quantized === true && !deps.store.getIsAnnEnabled();
  const quantizedMode = useQuantized ? `quantized:${options.quantizedCandidates ?? 'default'}` : '';
  // Deadline-truncated candidate sets must not poison the untruncated cache (or vice versa).
  const modeKey = quantizedMode + (options.deadlineMs !== undefined ? '|deadline' : '');
  const key = cacheKeyFor(requestedStrategy, totalWanted, options.query, scope, modeKey);

  let candidateSet = deps.cache.get(key);
  if (!candidateSet) {
    let queryEmbedding: number[] | undefined;
    if (needsVector && !pastDeadline()) {
      // Memoized embedding only without a deadline: deadline semantics are
      // wall-clock based (legs skipped once the budget expires), and an
      // instant memo hit would change which legs run under the budget.
      queryEmbedding = isTextQuery
        ? await (deps.embedQueryText && options.deadlineMs === undefined
            ? deps.embedQueryText(options.query as string)
            : deps.provider.embedText(options.query as string, 'query'))
        : await deps.provider.embedImage(options.query as Buffer | Uint8Array);
    }
    const vectorHits: CachedHit[] = needsVector && queryEmbedding && !pastDeadline()
      ? (useQuantized
          ? deps.store.queryVectorQuantized(queryEmbedding, candidateLimit, scope, { candidateK: options.quantizedCandidates })
          : deps.store.queryVector(queryEmbedding, candidateLimit, scope)).map(toCachedHit)
      : [];
    const lexicalHits: CachedHit[] = needsLexical && !pastDeadline() ? deps.store.queryLexical(options.query as string, candidateLimit, scope, 'and').map(toCachedHit) : [];
    candidateSet = { vectorHits, lexicalHits };
    // Never cache a deadline-truncated set: it is incomplete by
    // construction and would poison later identical-mode calls.
    // Also skip very large candidate sets: each cached entry retains
    // full Memory objects, so caching a limit=10000 recall (40k+
    // candidates) would pin tens of MB per entry for the TTL window.
    if (!pastDeadline() && candidateLimit <= 1024) deps.cache.set(key, candidateSet);
  }

  if (strategy === 'auto') {
    strategy = resolveAutoStrategy(isTextQuery, candidateSet);
  }

  const candidates = new Map<string, Candidate>();
  const blank = (memory: Memory, distance: number, similarity?: number): Candidate => ({
    memory,
    distance,
    similarity,
    baseScore: 0,
    vectorContribution: 0,
    lexicalContribution: 0,
    hybridContribution: 0,
    graphContribution: 0,
    score: 0,
  });
  candidateSet.vectorHits.forEach((hit, index) => {
    const cand = blank(hit.memory, hit.distance, hit.similarity);
    cand.vecRank = index + 1;
    candidates.set(hit.memory.id, cand);
  });
  candidateSet.lexicalHits.forEach((hit, index) => {
    const existing = candidates.get(hit.memory.id);
    if (existing) {
      existing.lexRank = index + 1;
    } else {
      const cand = blank(hit.memory, hit.distance);
      cand.lexRank = index + 1;
      candidates.set(hit.memory.id, cand);
    }
  });

  // Base scores per strategy, with per-leg contributions for explain.
  if (strategy === 'vector') {
    for (const cand of candidates.values()) {
      cand.baseScore = cand.similarity ?? 0;
      cand.vectorContribution = cand.baseScore;
      cand.score = cand.baseScore;
    }
  } else if (strategy === 'fts5') {
    for (const cand of candidates.values()) {
      cand.baseScore = cand.lexRank ? 1 / (RRF_K + cand.lexRank) * (RRF_K + 1) : 0;
      cand.lexicalContribution = cand.baseScore;
      cand.score = cand.baseScore;
    }
  } else {
    const hybridScoreOf = (cand: Candidate): number =>
      (cand.vecRank ? 1 / (RRF_K + cand.vecRank) : 0) + (cand.lexRank ? 1 / (RRF_K + cand.lexRank) : 0);
    if (strategy === 'hybrid' || strategy === 'graph') {
      for (const cand of candidates.values()) {
        cand.baseScore = hybridScoreOf(cand);
        cand.vectorContribution = cand.vecRank ? 1 / (RRF_K + cand.vecRank) : 0;
        cand.lexicalContribution = cand.lexRank ? 1 / (RRF_K + cand.lexRank) : 0;
        cand.score = cand.baseScore;
      }
      if (strategy === 'graph') {
        const counts = deps.store.edgeCounts([...candidates.keys()]);
        for (const cand of candidates.values()) {
          const degree = counts.get(cand.memory.id);
          if (degree) {
            cand.graphContribution = graphBoost(degree.incoming, degree.outgoing);
            cand.score += cand.graphContribution;
          }
        }
      }
    } else {
      // fusion: weighted RRF of the vector ranking (x1.7) with the hybrid ranking (x1)
      const hybridRanked = [...candidates.values()].sort((a, b) => hybridScoreOf(b) - hybridScoreOf(a));
      hybridRanked.forEach((cand, index) => {
        cand.hybridRank = index + 1;
      });
      for (const cand of candidates.values()) {
        cand.vectorContribution = cand.vecRank ? FUSION_WEIGHT_VECTOR / (RRF_K + cand.vecRank) : 0;
        cand.hybridContribution = FUSION_WEIGHT_HYBRID / (RRF_K + (cand.hybridRank ?? 1));
        cand.baseScore = cand.vectorContribution + cand.hybridContribution;
        cand.score = cand.baseScore;
      }
    }
  }

  const now = Date.now();
  const strictMin = options.strictMinScore ?? 0.5;
  if (!Number.isFinite(strictMin) || strictMin < 0 || strictMin > 1) {
    throw new RangeError('strictMinScore must be between 0 and 1');
  }
  if (options.minScore !== undefined && !Number.isFinite(options.minScore)) {
    throw new RangeError('minScore must be a finite number');
  }

  const wantExplain = options.explain === true;
  const results: QueryResult[] = [];
  for (const cand of candidates.values()) {
    if (options.strict && (cand.similarity === undefined || cand.similarity < strictMin)) continue;
    const salienceBoost = boosts.salienceWeight > 0 ? salienceScore(cand.memory) * boosts.salienceWeight : 0;
    const recencyBoost = boosts.recencyWeight > 0 ? recencyScore(cand.memory.createdAt, cand.memory.memoryType, now) * boosts.recencyWeight : 0;
    const boosted = Math.max(0, cand.score + salienceBoost + recencyBoost);
    if (options.minScore !== undefined && boosted < options.minScore) continue;
    const result: QueryResult = { memory: cand.memory, distance: cand.distance, score: boosted, similarity: cand.similarity };
    if (wantExplain) {
      const explanation: RecallExplanation = {
        strategy,
        baseScore: cand.baseScore,
        vectorContribution: cand.vectorContribution,
        lexicalContribution: cand.lexicalContribution,
        hybridContribution: cand.hybridContribution,
        graphContribution: cand.graphContribution,
        salienceBoost,
        recencyBoost,
        finalScore: boosted,
        vecRank: cand.vecRank,
        lexRank: cand.lexRank,
        hybridRank: cand.hybridRank,
        similarity: cand.similarity,
      };
      result.explain = explanation;
    }
    results.push(result);
  }
  results.sort((a, b) => (b.score ?? 0) - (a.score ?? 0) || a.distance - b.distance);

  // Optional Jaccard rerank: additive lexical-overlap boost on top of the
  // fused score (text queries only). Re-sorts when it changes anything.
  const jaccardWeight = options.jaccardWeight ?? 0;
  if (!Number.isFinite(jaccardWeight) || jaccardWeight < 0 || jaccardWeight > 10) {
    throw new RangeError('jaccardWeight must be a number in [0, 10]');
  }
  if (jaccardWeight > 0 && isTextQuery && results.length > 0) {
    const queryTokens = tokenSet(options.query as string);
    for (const hit of results) {
      const boost = jaccardWeight * jaccard(queryTokens, tokenSet(hit.memory.content));
      hit.score = (hit.score ?? 0) + boost;
      if (hit.explain) {
        hit.explain.jaccardBoost = boost;
        hit.explain.finalScore = hit.score;
      }
    }
    results.sort((a, b) => (b.score ?? 0) - (a.score ?? 0) || a.distance - b.distance);
  }
  const mmrLambda = options.mmrLambda ?? 0;
  if (!Number.isFinite(mmrLambda) || mmrLambda < 0 || mmrLambda > 1) {
    throw new RangeError('mmrLambda must be a number in [0, 1]');
  }
  const ordered = mmrLambda > 0 ? mmrSelect(deps, results, mmrLambda) : results;

  let top = ordered.slice(0, totalWanted);

  // Optional graph expansion: BFS from the top hits over typed edges.
  // Expanded hits inherit the parent score scaled by 0.75 per hop and
  // then compete with ranked hits for the final limit.
  const relatedDepth = options.relatedDepth ?? 0;
  if (!Number.isSafeInteger(relatedDepth) || relatedDepth < 0 || relatedDepth > 3) {
    throw new RangeError('relatedDepth must be an integer between 0 and 3');
  }
  if (relatedDepth > 0 && top.length > 0) {
    const visited = new Set<string>(top.map((r) => r.memory.id));
    const expanded: QueryResult[] = [];
    let frontier = top.map((r) => ({ id: r.memory.id, score: r.score ?? 0 }));
    for (let hop = 1; hop <= relatedDepth && frontier.length > 0; hop++) {
      const nextFrontier: Array<{ id: string; score: number }> = [];
      for (const node of frontier) {
        for (const edge of deps.store.listEdgesFor(node.id)) {
          if (options.relatedRelation !== undefined && edge.relation !== options.relatedRelation) continue;
          const otherId = edge.sourceId === node.id ? edge.targetId : edge.sourceId;
          if (visited.has(otherId)) continue;
          visited.add(otherId);
          const memory = deps.store.getMemory(otherId);
          if (!memory) continue;
          if (scope.at !== undefined) {
            if (memory.createdAt > scope.at) continue;
            if (memory.deprecatedAt !== null && memory.deprecatedAt <= scope.at) continue;
            if (memory.validFrom !== null && memory.validFrom > scope.at) continue;
            if (memory.validUntil !== null && memory.validUntil < scope.at) continue;
          } else if (memory.deprecatedAt !== null) {
            continue;
          }
          const score = node.score * 0.75;
          const hit: QueryResult = { memory, distance: 1, score };
          if (wantExplain) {
            hit.explain = {
              strategy,
              baseScore: score,
              vectorContribution: 0,
              lexicalContribution: 0,
              hybridContribution: 0,
              graphContribution: score,
              salienceBoost: 0,
              recencyBoost: 0,
              finalScore: score,
            };
          }
          expanded.push(hit);
          nextFrontier.push({ id: otherId, score });
        }
      }
      frontier = nextFrontier;
    }
    if (expanded.length > 0) {
      top = [...top, ...expanded].sort((a, b) => (b.score ?? 0) - (a.score ?? 0) || a.distance - b.distance).slice(0, totalWanted);
    }
  }

  // Optional caller reranker: reorders the ranked pool (post graph
  // expansion, pre pagination). Ids not present in the pool are ignored;
  // pool hits the reranker omits keep their relative order at the end.
  if (options.rerank !== undefined) {
    if (typeof options.rerank !== 'function') throw new TypeError('rerank must be a function');
    const reranked = await options.rerank(options.query, [...top]);
    if (!Array.isArray(reranked)) throw new TypeError('rerank must return an array of hits');
    const byId = new Map(top.map((h) => [h.memory.id, h]));
    const seen = new Set<string>();
    const next: QueryResult[] = [];
    for (const hit of reranked) {
      const id = hit?.memory?.id;
      if (typeof id !== 'string' || seen.has(id)) continue;
      const original = byId.get(id);
      if (!original) continue;
      seen.add(id);
      next.push(original);
    }
    for (const hit of top) {
      if (!seen.has(hit.memory.id)) next.push(hit);
    }
    top = next;
  }

  let window = top.slice(offset, offset + limit);
  if (options.pack === true) {
    const budget = options.budgetChars ?? 4000;
    if (!Number.isFinite(budget) || budget <= 0) throw new RangeError('budgetChars must be a positive number');
    const picked: QueryResult[] = [];
    let used = 0;
    for (const hit of window) {
      const len = hit.memory.content.length;
      if (picked.length === 0 || used + len <= budget) {
        picked.push(hit);
        used += len;
      }
    }
    window = picked;
  }

  deps.store.attachTagsTo(window);
  deps.store.recordAccess(window.map((r) => r.memory.id), 'recall');
  return window;
}

/**
 * Keyword-only search (FTS5 phrase match, token-OR fallback when the
 * phrase finds nothing), with the same boosts and access accounting as
 * `recall({ strategy: 'fts5' })`.
 */
export function executeSearch(deps: RecallDeps, query: string, options: SearchOptions = {}): QueryResult[] {
  if (typeof query !== 'string' || query.trim().length === 0) {
    throw new TypeError('Search query must be a non-empty string');
  }
  const limit = options.limit ?? 5;
  assertLimit(limit);
  const scope = scopeFrom(options);
  const candidateLimit = limit * 4 + 16;

  let hits = deps.store.queryLexical(query, candidateLimit, scope, 'phrase');
  if (hits.length === 0) hits = deps.store.queryLexical(query, candidateLimit, scope, 'or');

  const now = Date.now();
  const wantExplain = options.explain === true;
  const results: QueryResult[] = hits.map((hit, index) => {
    const baseScore = (RRF_K + 1) / (RRF_K + index + 1);
    const salienceBoost = deps.boostConfig.salienceWeight > 0 ? salienceScore(hit.memory) * deps.boostConfig.salienceWeight : 0;
    const recencyBoost = deps.boostConfig.recencyWeight > 0 ? recencyScore(hit.memory.createdAt, hit.memory.memoryType, now) * deps.boostConfig.recencyWeight : 0;
    const score = Math.max(0, applyBoosts(baseScore, hit.memory, deps.boostConfig, now));
    const result: QueryResult = { memory: hit.memory, distance: hit.distance, score };
    if (wantExplain) {
      result.explain = {
        strategy: 'fts5',
        baseScore,
        vectorContribution: 0,
        lexicalContribution: baseScore,
        hybridContribution: 0,
        graphContribution: 0,
        salienceBoost,
        recencyBoost,
        finalScore: score,
        lexRank: index + 1,
      };
    }
    return result;
  });
  results.sort((a, b) => (b.score ?? 0) - (a.score ?? 0) || a.distance - b.distance);
  const top = results.slice(0, limit);
  deps.store.attachTagsTo(top);
  deps.store.recordAccess(top.map((r) => r.memory.id), 'recall');
  return top;
}

/**
 * Unified memory + document recall. Each leg is ranked independently
 * (memory leg via `executeRecall` options, document leg via chunk
 * search - documents are global, so room/tag/type filters apply to the
 * memory leg only), then both rankings are fused with equal-weight RRF
 * and paginated/packed together. Access counters are recorded by the
 * memory leg for the hits it returns to this layer.
 */
export async function executeUnifiedRecall(deps: RecallDeps, options: UnifiedRecallOptions): Promise<UnifiedSearchResult[]> {
  if (typeof options.query !== 'string' || options.query.trim().length === 0) {
    throw new TypeError('Unified recall query must be a non-empty string');
  }
  const limit = options.limit ?? 5;
  assertLimit(limit);
  const offset = options.offset ?? 0;
  if (!Number.isSafeInteger(offset) || offset < 0) throw new RangeError('offset must be a non-negative integer');
  const searchType = options.searchType ?? 'all';
  if (searchType !== 'all' && searchType !== 'memory' && searchType !== 'doc') {
    throw new TypeError(`Invalid searchType '${String(searchType)}'. Valid values: all, memory, doc`);
  }
  const totalWanted = limit + offset;

  const merged: UnifiedSearchResult[] = [];
  if (searchType !== 'doc') {
    const memoryHits = await executeRecall(deps, {
      query: options.query,
      limit: totalWanted,
      offset: 0,
      strategy: options.strategy,
      room: options.room,
      tags: options.tags,
      type: options.type,
      memoryType: options.memoryType,
      filter: options.filter,
      explain: options.explain,
      deadlineMs: options.deadlineMs,
      relatedDepth: options.relatedDepth,
      relatedRelation: options.relatedRelation,
      mmrLambda: options.mmrLambda,
      jaccardWeight: options.jaccardWeight,
      minTrust: options.minTrust,
      entities: options.entities,
      category: options.category,
      enrich: options.enrich,
      excludeIds: options.excludeIds,
      at: options.at,
      after: options.after,
      before: options.before,
      strict: options.strict,
      strictMinScore: options.strictMinScore,
      minScore: options.minScore,
      salience: options.salience,
      recency: options.recency,
      decayFactor: options.decayFactor,
      quantized: options.quantized,
      quantizedCandidates: options.quantizedCandidates,
      pack: false,
    });
    memoryHits.forEach((hit, index) => {
      merged.push({
        kind: 'memory',
        score: 1 / (RRF_K + index + 1),
        distance: hit.distance,
        similarity: hit.similarity,
        memory: hit.memory,
        explain: hit.explain,
      });
    });
  }
  if (searchType !== 'memory') {
    const docHits = await searchDocumentChunks(deps.store, deps.provider, options.query, { limit: totalWanted });
    docHits.forEach((hit, index) => {
      merged.push({
        kind: 'document',
        score: 1 / (RRF_K + index + 1),
        distance: hit.distance,
        document: hit.document,
        chunk: hit.chunk,
        parentContent: hit.parentContent,
      });
    });
  }

  merged.sort((a, b) => b.score - a.score || a.distance - b.distance);
  let window = merged.slice(offset, offset + limit);
  if (options.pack === true) {
    const budget = options.budgetChars ?? 4000;
    if (!Number.isFinite(budget) || budget <= 0) throw new RangeError('budgetChars must be a positive number');
    const picked: UnifiedSearchResult[] = [];
    let used = 0;
    for (const hit of window) {
      const len = hit.kind === 'memory' ? (hit.memory?.content.length ?? 0) : (hit.chunk?.content.length ?? 0);
      if (picked.length === 0 || used + len <= budget) {
        picked.push(hit);
        used += len;
      }
    }
    window = picked;
  }
  return window;
}
