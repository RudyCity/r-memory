/**
 * Ranking mathematics: Reciprocal Rank Fusion, weighted fusion, the
 * dual-axis salience + recency boosts, per-type boosts, and pattern-based
 * memory-type inference. Everything here is pure and LLM-free - every
 * score component is explainable from stored fields.
 */

import type { Memory, MemoryType } from './types.js';

export const RRF_K = 60;
/** Fusion weight of the pure-vector ranking (benchmark-tuned plateau [1.7, 1.9]). */
export const FUSION_WEIGHT_VECTOR = 1.7;
/** Fusion weight of the hybrid ranking. */
export const FUSION_WEIGHT_HYBRID = 1.0;
/** Cosine at/above which auto-linking writes a `similar_to` edge. */
export const SIMILAR_THRESHOLD = 0.8;
/** Cosine at/above which auto-linking writes a `possible_duplicate` edge. */
export const DUPLICATE_THRESHOLD = 0.92;
/** Weight of one recall hit relative to one explicit get in access signals. */
export const RECALL_ACCESS_WEIGHT = 0.5;

export const MEMORY_TYPES: readonly MemoryType[] = [
  'fact',
  'procedure',
  'preference',
  'decision',
  'context',
  'note',
  'insight',
  'reference',
  'event',
];

export function isMemoryType(value: unknown): value is MemoryType {
  return typeof value === 'string' && (MEMORY_TYPES as readonly string[]).includes(value);
}

/** Correct cosine distance regardless of whether vectors are normalized. */
export function cosineDistance(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (!a.length || a.length !== b.length) return 1;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    if (!Number.isFinite(x) || !Number.isFinite(y)) return 1;
    dot += x * y;
    normA += x * x;
    normB += y * y;
  }
  if (normA <= 0 || normB <= 0) return 1;
  return Math.max(0, Math.min(2, 1 - dot / Math.sqrt(normA * normB)));
}

/** Access signal combining explicit gets with lighter-weighted recall hits. */
export function accessSignal(accessCount: number, recallCount: number): number {
  return accessCount + RECALL_ACCESS_WEIGHT * recallCount;
}

/** Fields that carry per-field sync version clocks (`metadata._syncFields`). */
export const SYNCED_FIELDS = [
  'content',
  'tags',
  'metadata',
  'memoryType',
  'importance',
  'pinned',
  'author',
  'authorType',
  'source',
  'sourceType',
  'slug',
  'validFrom',
  'validUntil',
  'entities',
  'category',
] as const;

export type SyncedField = (typeof SYNCED_FIELDS)[number];

/** Parses a `_syncFields` metadata value into finite non-negative clocks (invalid entries dropped). */
export function parseSyncFieldClocks(value: unknown): Record<string, number> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {};
  const out: Record<string, number> = {};
  for (const [key, clock] of Object.entries(value as Record<string, unknown>)) {
    if (typeof clock === 'number' && Number.isFinite(clock) && clock >= 0) out[key] = Math.trunc(clock);
  }
  return out;
}

export type MemoryTier = 'hot' | 'warm' | 'cold';

/**
 * Explicit lifecycle tier label derived from the access signal:
 * pinned or heavily accessed memories are `hot`, lightly accessed
 * ones `warm`, untouched ones `cold`. Purely descriptive — ranking
 * and aging keep using the underlying continuous signals.
 */
export function memoryTier(memory: Pick<Memory, 'pinned' | 'accessCount' | 'recallCount'>): MemoryTier {
  if (memory.pinned) return 'hot';
  const signal = accessSignal(memory.accessCount, memory.recallCount);
  if (signal >= 10) return 'hot';
  if (signal >= 1) return 'warm';
  return 'cold';
}

/**
 * Salience in [0, 1]: importance dominates (user-tuned signal), access
 * frequency is log-normalized secondary, pinned adds a flat +0.2 lift.
 */
export function salienceScore(memory: Pick<Memory, 'importance' | 'pinned' | 'accessCount' | 'recallCount'>): number {
  const accessFreq = Math.min(1, Math.max(0, Math.log10(Math.max(1, accessSignal(memory.accessCount, memory.recallCount))) / 3));
  const blended = memory.importance * 0.5 + accessFreq * 0.3 + (memory.pinned ? 0.2 : 0);
  return Math.min(1, Math.max(0, blended));
}

/** Per-type exponential-decay time constant tau, in days. */
export function typeTauDays(memoryType: MemoryType): number {
  switch (memoryType) {
    case 'decision':
    case 'preference':
      return 365;
    case 'insight':
      return 240;
    case 'fact':
    case 'reference':
      return 180;
    case 'event':
      return 30;
    default:
      return 90;
  }
}

/** Recency in [0, 1]: `exp(-ageDays / tau)` with the per-type tau. */
export function recencyScore(createdAt: number, memoryType: MemoryType, now: number = Date.now()): number {
  const ageDays = Math.max(0, (now - createdAt) / 86_400_000);
  return Math.exp(-ageDays / typeTauDays(memoryType));
}

export interface BoostConfig {
  salienceWeight: number;
  recencyWeight: number;
}

/** Sanitizes boost weights into [0, 1]; non-finite input falls back to the default 0.1. */
export function sanitizeBoostConfig(config: Partial<BoostConfig> | undefined): BoostConfig {
  const clean = (value: unknown): number =>
    typeof value === 'number' && Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0.1;
  return {
    salienceWeight: clean(config?.salienceWeight),
    recencyWeight: clean(config?.recencyWeight),
  };
}

/** Applies salience + recency additive boosts to a base ranking score. */
export function applyBoosts(
  baseScore: number,
  memory: Pick<Memory, 'importance' | 'pinned' | 'accessCount' | 'recallCount' | 'createdAt' | 'memoryType'>,
  config: BoostConfig,
  now: number = Date.now(),
): number {
  if (config.salienceWeight === 0 && config.recencyWeight === 0) return baseScore;
  let score = baseScore;
  if (config.salienceWeight > 0) score += salienceScore(memory) * config.salienceWeight;
  if (config.recencyWeight > 0) score += recencyScore(memory.createdAt, memory.memoryType, now) * config.recencyWeight;
  return Math.max(0, score);
}

/** Graph rerank boost: log-scaled in/out degree so hubs saturate instead of dominating. */
export function graphBoost(incoming: number, outgoing: number, densityWeight = 0.1, authorityWeight = 0.1): number {
  return Math.log1p(Math.max(0, outgoing)) * densityWeight + Math.log1p(Math.max(0, incoming)) * authorityWeight;
}

/** Word tokens of a text (lowercase, unicode letters/numbers). */
export function tokenSet(text: string): Set<string> {
  return new Set(text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []);
}

/** Jaccard similarity of two token/tag sets; 0 when either side is empty. */
export function jaccard(a: ReadonlySet<string>, b: ReadonlySet<string>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let intersection = 0;
  for (const token of a) if (b.has(token)) intersection++;
  const union = a.size + b.size - intersection;
  return union === 0 ? 0 : intersection / union;
}

/**
 * Maximal-marginal-relevance ordering of candidate indices.
 *
 * Greedy selection maximizing `(1 - lambda) * relevance - lambda *
 * maxSimilarityToSelected`, matching the `mmrLambda` recall option:
 * `lambda = 0` is pure relevance (input order by score), `lambda = 1`
 * is maximal diversity after the first (most relevant) pick. Relevance
 * is normalized by its maximum, so callers may pass raw fused scores of
 * any scale. Ties break toward higher relevance, then toward the lower
 * original index, so the result is deterministic.
 */
export function mmrOrder(
  relevance: readonly number[],
  similarity: (i: number, j: number) => number,
  lambda: number,
): number[] {
  if (!Number.isFinite(lambda) || lambda < 0 || lambda > 1) {
    throw new RangeError('mmr lambda must be a number in [0, 1]');
  }
  const n = relevance.length;
  const indices = relevance.map((_, i) => i);
  if (n <= 1 || lambda <= 0) return indices;
  const maxRel = Math.max(...relevance.map((v) => (Number.isFinite(v) ? v : 0)));
  if (maxRel <= 0) return indices;
  const relN = relevance.map((v) => Math.max(0, Number.isFinite(v) ? v : 0) / maxRel);
  const remaining = new Set(indices);
  const selected: number[] = [];
  while (remaining.size > 0) {
    let best = -1;
    let bestValue = -Infinity;
    let bestRel = -Infinity;
    for (const i of remaining) {
      // First pick is the most relevant; afterwards MMR trades relevance
      // against similarity to the already-selected set (lambda = 1 keeps
      // only the diversity term).
      const value =
        selected.length === 0
          ? relN[i]
          : (1 - lambda) * relN[i] - lambda * Math.max(...selected.map((j) => similarity(i, j)));
      if (value > bestValue || (value === bestValue && relN[i] > bestRel)) {
        best = i;
        bestValue = value;
        bestRel = relN[i];
      }
    }
    selected.push(best);
    remaining.delete(best);
  }
  return selected;
}

const NEGATION_TOKENS = new Set([
  // English
  'not', 'no', 'never', 'cannot', 'false', "don't", "doesn't", "isn't", "aren't", "can't", 'wont', "won't",
  // Indonesian
  'tidak', 'bukan', 'jangan', 'belum', 'bukanlah', 'tidaklah', 'enggan', 'mustahil',
]);
const ANTONYM_PAIRS: ReadonlyArray<readonly [string, string]> = [
  // English
  ['open', 'closed'],
  ['increase', 'decrease'],
  ['increased', 'decreased'],
  ['before', 'after'],
  ['enabled', 'disabled'],
  ['enable', 'disable'],
  ['true', 'false'],
  ['always', 'never'],
  ['start', 'stop'],
  ['started', 'stopped'],
  ['add', 'remove'],
  ['added', 'removed'],
  ['hot', 'cold'],
  ['fast', 'slow'],
  ['high', 'low'],
  ['new', 'old'],
  ['up', 'down'],
  ['accepted', 'rejected'],
  ['approved', 'rejected'],
  // Indonesian
  ['buka', 'tutup'],
  ['terbuka', 'tertutup'],
  ['naik', 'turun'],
  ['meningkat', 'menurun'],
  ['sebelum', 'sesudah'],
  ['sesudah', 'sebelum'],
  ['aktif', 'nonaktif'],
  ['diaktifkan', 'dinonaktifkan'],
  ['benar', 'salah'],
  ['selalu', 'tidak'],
  ['mulai', 'berhenti'],
  ['tambah', 'hapus'],
  ['ditambahkan', 'dihapus'],
  ['panas', 'dingin'],
  ['cepat', 'lambat'],
  ['tinggi', 'rendah'],
  ['baru', 'lama'],
  ['disetujui', 'ditolak'],
  ['aman', 'berbahaya'],
  ['berhasil', 'gagal'],
  ['lulus', 'gagal'],
];

/**
 * Polarity difference between two texts: exactly one side carries a
 * negation token, or the sides take opposite sides of a known antonym
 * pair. Used by the deterministic contradiction detector.
 */
export function hasPolarityDifference(a: ReadonlySet<string>, b: ReadonlySet<string>): boolean {
  const aNeg = [...NEGATION_TOKENS].some((t) => a.has(t));
  const bNeg = [...NEGATION_TOKENS].some((t) => b.has(t));
  if (aNeg !== bNeg) return true;
  for (const [left, right] of ANTONYM_PAIRS) {
    if ((a.has(left) && !a.has(right) && b.has(right) && !b.has(left)) ||
        (a.has(right) && !a.has(left) && b.has(left) && !b.has(right))) {
      return true;
    }
  }
  return false;
}

/**
 * Recomputed importance in [0, 1]: pinned memories are pinned at 1.0;
 * otherwise access frequency (30%), recency since last access with a
 * 30-day half-life (30%), and relationship degree (20%) blend. The
 * remaining weight is the stored baseline the blend decays from, folded
 * in here as a floor contribution of the current value is NOT used -
 * this is a pure function of current signals, so repeated recomputation
 * is idempotent.
 */
export function recomputedImportance(
  memory: Pick<Memory, 'pinned' | 'accessCount' | 'recallCount' | 'createdAt' | 'lastAccessedAt'>,
  relationCount: number,
  now: number = Date.now(),
): number {
  if (memory.pinned) return 1;
  const signal = accessSignal(memory.accessCount, memory.recallCount);
  const accessPart = Math.min(signal / 10, 1);
  const lastSeen = memory.lastAccessedAt ?? memory.createdAt;
  const idleDays = Math.max(0, (now - lastSeen) / 86_400_000);
  const recencyPart = Math.exp(-Math.LN2 * idleDays / 30);
  const relationPart = Math.min(Math.max(0, relationCount) / 5, 1);
  const blended = 0.375 * accessPart + 0.375 * recencyPart + 0.25 * relationPart;
  return Math.min(1, Math.max(0, blended));
}

function containsAny(haystack: string, needles: readonly string[]): boolean {
  return needles.some((needle) => haystack.includes(needle));
}

/**
 * Pattern-based memory-type inference (zero LLM). First match wins:
 * reference prefix -> decision -> insight -> procedure -> preference ->
 * event -> note. Ambiguous content stays `note` rather than guessing.
 */
export function inferMemoryType(content: string): MemoryType {
  const trimmed = content.trimStart();
  const firstLine = (trimmed.split('\n')[0] ?? '').trim().toLowerCase();
  const lower = content.toLowerCase();

  if (
    firstLine.startsWith('http://') ||
    firstLine.startsWith('https://') ||
    firstLine.startsWith('ref:') ||
    firstLine.startsWith('see:') ||
    firstLine.startsWith('docs:')
  ) {
    return 'reference';
  }
  if (
    containsAny(lower, ['decided to', 'chose ', 'will use', 'going with', 'we decided', 'decision:'])
  ) {
    return 'decision';
  }
  if (containsAny(lower, ['realized', 'learned', 'discovered', 'turns out', 'insight:', 'aha:'])) {
    return 'insight';
  }
  if (containsAny(lower, ['how to', 'step 1', 'steps:']) || /^\s*\d+[.)]\s/m.test(content)) {
    return 'procedure';
  }
  if (containsAny(lower, ['always ', 'never ', 'prefer', 'hate', 'i like', 'i dislike'])) {
    return 'preference';
  }
  if (
    /\d{4}-\d{2}-\d{2}/.test(lower) &&
    containsAny(lower, ['at ', ' on ', 'meeting', 'deadline', 'standup', 'stand-up', 'scheduled'])
  ) {
    return 'event';
  }
  return 'note';
}

/** The type name stored when a write gives none: inferred, with ambiguous `note` stored as `fact`. */
export function inferStoredMemoryType(content: string): MemoryType {
  const inferred = inferMemoryType(content);
  return inferred === 'note' ? 'fact' : inferred;
}
