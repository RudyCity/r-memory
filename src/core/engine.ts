/**
 * The memory engine facade.
 *
 * One class owns the write path (privacy -> tombstone -> dedup -> type
 * inference -> embed -> persist -> timeline -> auto-link) and the read
 * path (vector + lexical candidate lists -> hybrid RRF -> weighted fusion
 * -> salience/recency/type boosts). All persistence lives in
 * `SQLiteStore`; all scoring math lives in `scoring.ts`.
 */

import { randomUUID } from 'node:crypto';
import type {
  ConsolidateOptions,
  ConsolidateResult,
  DocumentIngestOptions,
  DocumentSearchResult,
  DreamReport,
  EdgeRelation,
  EmbeddingProvider,
  ForgetOptions,
  FullExport,
  ImportResult,
  ListOptions,
  Memory,
  MemoryEdge,
  OrphanInfo,
  OrphanOptions,
  PrivacyMode,
  PruneOptions,
  PruneResult,
  QueryResult,
  RecallOptions,
  RecallStrategy,
  RMemoryConfig,
  Room,
  SearchOptions,
  SourceType,
  StoreStats,
  TimelineEvent,
  Tombstone,
  UpdateInput,
} from './types.js';
import type { AuthorType, MemoryType } from './types.js';
import { SQLiteStore, contentValueHash, type MemoryPatch, type MemoryScope } from './store.js';
import {
  DUPLICATE_THRESHOLD,
  FUSION_WEIGHT_HYBRID,
  FUSION_WEIGHT_VECTOR,
  SIMILAR_THRESHOLD,
  applyBoosts,
  graphBoost,
  inferStoredMemoryType,
  isMemoryType,
  sanitizeBoostConfig,
  type BoostConfig,
} from './scoring.js';
import { detectSecretKinds, maskSecrets } from './privacy.js';
import { RejectedValueError, SecretDetectedError } from '../errors.js';
import { ingestDocument, searchDocumentChunks } from './engine-documents.js';
import { consolidateMemories, orphansOf, pruneDeprecated, runDream, type EngineDeps } from './maintenance.js';
import {
  applyFullImport,
  buildFullExport,
  exportMemoriesJSONL,
  importMemoriesJSONL,
  type PortabilityDeps,
} from './portability.js';

const MAX_LIMIT = 10000;
const MAX_CONTENT_CHARS = 100_000;
const MAX_TAGS = 20;
const MAX_TAG_CHARS = 50;
const MAX_AUTHOR_CHARS = 128;
const SOURCE_TYPES: readonly SourceType[] = ['user', 'url', 'file', 'import', 'derived', 'system', 'unknown'];
const EDGE_RELATIONS: readonly EdgeRelation[] = [
  'similar_to',
  'possible_duplicate',
  'supersedes',
  'contradicts',
  'references',
  'derived_from',
  'replies_to',
];
const RECALL_STRATEGIES: readonly RecallStrategy[] = ['fusion', 'vector', 'fts5', 'hybrid', 'graph'];

function assertLimit(limit: number): void {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > MAX_LIMIT) {
    throw new RangeError(`limit must be an integer between 1 and ${MAX_LIMIT}`);
  }
}

function validateContent(content: unknown): string {
  if (typeof content !== 'string' || content.trim().length === 0) {
    throw new TypeError('Memory content must be a non-empty string');
  }
  if (content.length > MAX_CONTENT_CHARS) {
    throw new RangeError(`content must be at most ${MAX_CONTENT_CHARS} characters`);
  }
  return content;
}

function validateTags(tags: unknown): string[] {
  if (tags === undefined || tags === null) return [];
  if (!Array.isArray(tags)) throw new TypeError('tags must be an array of strings');
  if (tags.length > MAX_TAGS) throw new RangeError(`at most ${MAX_TAGS} tags are allowed`);
  const cleaned: string[] = [];
  for (const tag of tags) {
    if (typeof tag !== 'string') throw new TypeError('tags must be strings');
    const trimmed = tag.trim();
    if (trimmed.length === 0) continue;
    if (trimmed.length > MAX_TAG_CHARS) throw new RangeError(`tags must be at most ${MAX_TAG_CHARS} characters`);
    if (!cleaned.includes(trimmed)) cleaned.push(trimmed);
  }
  return cleaned;
}

function validateImportance(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new RangeError('importance must be a finite number between 0 and 1');
  }
  return value;
}

function validateAuthor(author: unknown): string {
  if (typeof author !== 'string' || author.trim().length === 0) {
    throw new TypeError('author must not be empty');
  }
  const trimmed = author.trim();
  if (trimmed.length > MAX_AUTHOR_CHARS) throw new RangeError(`author is longer than ${MAX_AUTHOR_CHARS} characters`);
  if (/[\u0000-\u001f\u007f]/.test(trimmed)) throw new TypeError('author must not contain control characters');
  return trimmed;
}

function validateRoomSlug(slug: unknown): string {
  if (typeof slug !== 'string') throw new TypeError('room slug must be a string');
  const normalized = slug.trim().toLowerCase();
  if (!/^[a-z0-9][a-z0-9._-]{0,63}$/.test(normalized)) {
    throw new TypeError('Invalid room slug: use up to 64 chars of a-z, 0-9, dot, underscore or hyphen, starting alphanumeric');
  }
  return normalized;
}

function resolveMemoryType(explicit: unknown, content: string): MemoryType {
  if (explicit === undefined || explicit === null) return inferStoredMemoryType(content);
  if (!isMemoryType(explicit)) {
    throw new TypeError(
      `Invalid memory type '${String(explicit)}'. Valid values: fact, procedure, preference, decision, context, note, insight, reference, event`,
    );
  }
  return explicit;
}

function validateSourceType(value: unknown, fallback: SourceType): SourceType {
  if (value === undefined || value === null) return fallback;
  if (!(SOURCE_TYPES as readonly string[]).includes(value as string)) {
    throw new TypeError(`Invalid source type '${String(value)}'. Valid values: ${SOURCE_TYPES.join(', ')}`);
  }
  return value as SourceType;
}

function validateAuthorType(value: unknown, fallback: AuthorType): AuthorType {
  if (value === undefined || value === null) return fallback;
  if (value !== 'human' && value !== 'agent') {
    throw new TypeError(`Invalid author type '${String(value)}'. Valid values: human, agent`);
  }
  return value;
}

function validateEpochMs(value: unknown, name: string): number | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== 'number' || !Number.isFinite(value)) throw new RangeError(`${name} must be a finite epoch-ms number`);
  return value;
}

interface Candidate {
  memory: Memory;
  distance: number;
  similarity?: number;
  vecRank?: number;
  lexRank?: number;
  score: number;
}

export class RMemory {
  private store: SQLiteStore;
  private provider: EmbeddingProvider;
  private collectionName: string;
  private privacyMode: PrivacyMode;
  private boostConfig: BoostConfig;

  constructor(config: RMemoryConfig) {
    if (!config || !config.embeddingProvider) throw new TypeError('RMemory requires an embeddingProvider');
    this.provider = config.embeddingProvider;
    this.collectionName = config.collectionName || 'memories';
    this.privacyMode = RMemory.resolvePrivacyMode(config.privacy);
    this.boostConfig = sanitizeBoostConfig(config.recall);
    this.store = new SQLiteStore(config.dbPath, this.collectionName, this.provider.dimensions);
  }

  private static resolvePrivacyMode(privacy: RMemoryConfig['privacy']): PrivacyMode {
    const mode = typeof privacy === 'string' ? privacy : privacy?.mode ?? 'mask';
    if (mode !== 'mask' && mode !== 'strict' && mode !== 'off') {
      throw new TypeError(`Invalid privacy mode '${String(mode)}'. Valid values: mask, strict, off`);
    }
    return mode;
  }

  private engineDeps(): EngineDeps {
    return { store: this.store, provider: this.provider, remember: (input) => this.remember(input) };
  }

  private portabilityDeps(): PortabilityDeps {
    return {
      ...this.engineDeps(),
      createRoom: (slug, title, description) => this.createRoom(slug, title, description),
    };
  }

  // --------------------------------------------------------------- write path

  /** Applies the privacy policy to one text value; returns the stored form plus detected kinds. */
  private applyPrivacy(text: string): { text: string; kinds: string[] } {
    if (this.privacyMode === 'off') return { text, kinds: [] };
    const kinds = detectSecretKinds(text);
    if (kinds.length === 0) return { text, kinds: [] };
    if (this.privacyMode === 'strict') throw new SecretDetectedError(kinds);
    return { text: maskSecrets(text).text, kinds };
  }

  private assertNotTombstoned(content: string): void {
    const hash = contentValueHash(content);
    if (!this.store.hasTombstone(hash)) return;
    const tombstone = this.store.listTombstones().find((t) => t.hash === hash);
    throw new RejectedValueError(tombstone?.reason ?? null);
  }

  private ensureRoom(slugInput: string, title?: string): Room {
    const slug = validateRoomSlug(slugInput);
    return this.store.createRoom(slug, title ?? slug, null);
  }

  /**
   * Stores a memory and returns its id.
   *
   * Order of operations: validate -> privacy filter -> tombstone refusal ->
   * verbatim-duplicate short-circuit (only when no explicit id is given) ->
   * type inference -> embed -> SQLite persist -> timeline -> room link ->
   * best-effort cosine auto-linking (similar_to >= 0.80, possible_duplicate
   * >= 0.92). Auto-linking failures never fail the write.
   *
   * @throws TypeError on empty content or invalid field shapes
   * @throws RangeError on over-limit content/tags/importance
   * @throws SecretDetectedError in strict privacy mode when secrets are present
   * @throws RejectedValueError when the content was previously forgotten as wrong
   */
  async remember(input: {
    id?: string;
    content: string;
    image?: string | Buffer | Uint8Array;
    embedding?: number[];
    tags?: string[];
    metadata?: Record<string, unknown>;
    memoryType?: MemoryType;
    type?: MemoryType;
    importance?: number;
    pinned?: boolean;
    author?: string;
    authorType?: AuthorType;
    source?: string;
    sourceType?: SourceType;
    slug?: string;
    room?: string;
    validFrom?: number | null;
    validUntil?: number | null;
    createdAt?: number;
  }): Promise<string> {
    const validated = validateContent(input.content);
    const privacy = this.applyPrivacy(validated);
    const content = privacy.text;
    this.assertNotTombstoned(content);

    const tags = validateTags(input.tags).map((tag) => this.applyPrivacy(tag).text);
    const memoryType = resolveMemoryType(input.memoryType ?? input.type, content);
    const importance = input.importance === undefined ? 0.5 : validateImportance(input.importance);
    const author = input.author === undefined ? null : validateAuthor(input.author);
    const authorType = validateAuthorType(input.authorType, 'agent');
    const sourceType = validateSourceType(input.sourceType, 'user');

    const hash = contentValueHash(content);
    if (!input.id) {
      const existingId = this.store.findIdByContentHash(hash);
      if (existingId) {
        if (input.room) {
          const room = this.ensureRoom(input.room);
          this.store.linkMemoryToRoom(room.slug, existingId, author);
        }
        return existingId;
      }
    }

    const id = input.id || randomUUID();
    const metadata: Record<string, unknown> = { ...(input.metadata ?? {}) };
    if (privacy.kinds.length > 0) {
      metadata.redacted = { kinds: privacy.kinds };
    }

    let embedding: number[];
    if (input.embedding) {
      embedding = input.embedding;
    } else if (input.image) {
      embedding = await this.provider.embedImage(input.image);
      metadata._hasImage = true;
    } else {
      embedding = await this.provider.embedText(content, 'passage');
    }

    this.store.insertMemory({
      id,
      content,
      embedding,
      metadata,
      tags,
      memoryType,
      importance,
      pinned: input.pinned === true,
      author,
      authorType,
      source: input.source ?? null,
      sourceType,
      slug: input.slug ?? null,
      validFrom: input.validFrom ?? null,
      validUntil: input.validUntil ?? null,
      createdAt: input.createdAt,
    });

    this.store.appendTimeline(id, 'created', { memoryType });
    if (privacy.kinds.length > 0) this.store.appendTimeline(id, 'redacted', { kinds: privacy.kinds });

    if (input.room) {
      const room = this.ensureRoom(input.room);
      this.store.linkMemoryToRoom(room.slug, id, author);
    }

    try {
      const neighbours = this.store.queryVector(embedding, 21, {});
      for (const hit of neighbours) {
        if (hit.memory.id === id || hit.similarity === undefined) continue;
        if (hit.similarity >= DUPLICATE_THRESHOLD) {
          this.store.addEdge(id, hit.memory.id, 'possible_duplicate');
        } else if (hit.similarity >= SIMILAR_THRESHOLD) {
          this.store.addEdge(id, hit.memory.id, 'similar_to');
        }
      }
    } catch {
      /* auto-linking is best-effort and must never fail a write */
    }

    return id;
  }

  // ---------------------------------------------------------------- read path

  private resolveBoosts(options: RecallOptions): BoostConfig {
    const resolve = (value: boolean | number | undefined): number | undefined => {
      if (value === undefined) return undefined;
      if (typeof value === 'boolean') return value ? this.boostConfig.salienceWeight : 0;
      if (typeof value !== 'number' || !Number.isFinite(value)) throw new RangeError('boost weights must be finite numbers');
      return Math.min(1, Math.max(0, value));
    };
    let salienceWeight = this.boostConfig.salienceWeight;
    let recencyWeight = this.boostConfig.recencyWeight;
    const salience = resolve(options.salience);
    if (salience !== undefined) salienceWeight = salience;
    const recency = options.recency !== undefined ? resolve(options.recency) : undefined;
    if (recency !== undefined) recencyWeight = recency;
    if (options.decayFactor !== undefined) {
      if (!Number.isFinite(options.decayFactor) || options.decayFactor < 0) {
        throw new RangeError('decayFactor must be a finite number >= 0');
      }
      if (options.decayFactor > 0) recencyWeight = Math.min(1, options.decayFactor);
    }
    return { salienceWeight, recencyWeight };
  }

  private scopeFrom(options: {
    filter?: Record<string, unknown>;
    room?: string;
    tags?: string[];
    type?: MemoryType;
    memoryType?: MemoryType;
    at?: number;
    after?: number;
    before?: number;
    excludeIds?: string[];
  }): MemoryScope {
    const type = options.memoryType ?? options.type;
    if (type !== undefined && !isMemoryType(type)) throw new TypeError(`Invalid memory type '${String(type)}'`);
    return {
      filter: options.filter,
      room: options.room !== undefined ? validateRoomSlug(options.room) : undefined,
      tags: options.tags !== undefined ? validateTags(options.tags) : undefined,
      type,
      at: validateEpochMs(options.at, 'at'),
      after: validateEpochMs(options.after, 'after'),
      before: validateEpochMs(options.before, 'before'),
      excludeIds: options.excludeIds,
    };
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
  async recall(options: RecallOptions): Promise<QueryResult[]> {
    const limit = options.limit ?? 5;
    assertLimit(limit);
    const strategy: RecallStrategy = options.strategy ?? 'fusion';
    if (!(RECALL_STRATEGIES as readonly string[]).includes(strategy)) {
      throw new TypeError(`Invalid recall strategy '${String(strategy)}'. Valid values: ${RECALL_STRATEGIES.join(', ')}`);
    }
    const boosts = this.resolveBoosts(options);
    const scope = this.scopeFrom(options);
    const candidateLimit = limit * 4 + 16;

    const isTextQuery = typeof options.query === 'string';
    if (isTextQuery && (options.query as string).trim().length === 0) {
      throw new TypeError('Recall query must be a non-empty string');
    }
    if (!isTextQuery && !(options.query instanceof Uint8Array)) {
      throw new TypeError('Recall query must be a string or binary image data');
    }

    const needsVector = strategy !== 'fts5';
    const needsLexical = strategy !== 'vector' && isTextQuery;

    let queryEmbedding: number[] | undefined;
    if (needsVector) {
      queryEmbedding = isTextQuery
        ? await this.provider.embedText(options.query as string, 'query')
        : await this.provider.embedImage(options.query as Buffer | Uint8Array);
    }

    const candidates = new Map<string, Candidate>();
    if (needsVector && queryEmbedding) {
      const hits = this.store.queryVector(queryEmbedding, candidateLimit, scope);
      hits.forEach((hit, index) => {
        candidates.set(hit.memory.id, {
          memory: hit.memory,
          distance: hit.distance,
          similarity: hit.similarity,
          vecRank: index + 1,
          score: 0,
        });
      });
    }
    if (needsLexical) {
      const hits = this.store.queryLexical(options.query as string, candidateLimit, scope, 'and');
      hits.forEach((hit, index) => {
        const existing = candidates.get(hit.memory.id);
        if (existing) {
          existing.lexRank = index + 1;
        } else {
          candidates.set(hit.memory.id, { memory: hit.memory, distance: hit.distance, lexRank: index + 1, score: 0 });
        }
      });
    }

    // Base scores per strategy.
    if (strategy === 'vector') {
      for (const cand of candidates.values()) cand.score = cand.similarity ?? 0;
    } else if (strategy === 'fts5') {
      for (const cand of candidates.values()) cand.score = cand.lexRank ? 61 / (60 + cand.lexRank) : 0;
    } else {
      const hybridScore = (cand: Candidate): number =>
        (cand.vecRank ? 1 / (60 + cand.vecRank) : 0) + (cand.lexRank ? 1 / (60 + cand.lexRank) : 0);
      if (strategy === 'hybrid' || strategy === 'graph') {
        for (const cand of candidates.values()) cand.score = hybridScore(cand);
        if (strategy === 'graph') {
          const counts = this.store.edgeCounts([...candidates.keys()]);
          for (const cand of candidates.values()) {
            const degree = counts.get(cand.memory.id);
            if (degree) cand.score += graphBoost(degree.incoming, degree.outgoing);
          }
        }
      } else {
        // fusion: weighted RRF of the vector ranking (x1.7) with the hybrid ranking (x1)
        const hybridRanked = [...candidates.values()].sort((a, b) => hybridScore(b) - hybridScore(a));
        const hybridRank = new Map<string, number>();
        hybridRanked.forEach((cand, index) => hybridRank.set(cand.memory.id, index + 1));
        for (const cand of candidates.values()) {
          cand.score =
            (cand.vecRank ? FUSION_WEIGHT_VECTOR / (60 + cand.vecRank) : 0) +
            FUSION_WEIGHT_HYBRID / (60 + (hybridRank.get(cand.memory.id) ?? 1));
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

    const results: QueryResult[] = [];
    for (const cand of candidates.values()) {
      if (options.strict && (cand.similarity === undefined || cand.similarity < strictMin)) continue;
      let score = applyBoosts(cand.score, cand.memory, boosts, now);
      if (options.minScore !== undefined && score < options.minScore) continue;
      score = Math.max(0, score);
      results.push({ memory: cand.memory, distance: cand.distance, score, similarity: cand.similarity });
    }
    results.sort((a, b) => (b.score ?? 0) - (a.score ?? 0) || a.distance - b.distance);

    const top = results.slice(0, limit);
    this.store.attachTagsTo(top);
    this.store.recordAccess(top.map((r) => r.memory.id), 'recall');
    return top;
  }

  /**
   * Keyword-only search (FTS5 phrase match, token-OR fallback when the
   * phrase finds nothing), with the same boosts and access accounting as
   * `recall({ strategy: 'fts5' })`.
   */
  async search(query: string, options: SearchOptions = {}): Promise<QueryResult[]> {
    if (typeof query !== 'string' || query.trim().length === 0) {
      throw new TypeError('Search query must be a non-empty string');
    }
    const limit = options.limit ?? 5;
    assertLimit(limit);
    const scope = this.scopeFrom(options);
    const candidateLimit = limit * 4 + 16;

    let hits = this.store.queryLexical(query, candidateLimit, scope, 'phrase');
    if (hits.length === 0) hits = this.store.queryLexical(query, candidateLimit, scope, 'or');

    const now = Date.now();
    const results: QueryResult[] = hits.map((hit, index) => ({
      memory: hit.memory,
      distance: hit.distance,
      score: applyBoosts(61 / (60 + index + 1), hit.memory, this.boostConfig, now),
    }));
    results.sort((a, b) => (b.score ?? 0) - (a.score ?? 0) || a.distance - b.distance);
    const top = results.slice(0, limit);
    this.store.attachTagsTo(top);
    this.store.recordAccess(top.map((r) => r.memory.id), 'recall');
    return top;
  }

  /**
   * Fetches one memory by id (embedding stripped) and records an explicit
   * access. Deprecated memories are still returned - only rank-based reads
   * hide them. Returns null when the id is unknown.
   */
  get(id: string): Memory | null {
    const existing = this.store.getMemory(id);
    if (!existing) return null;
    this.store.recordAccess([id], 'get');
    return this.store.getMemory(id) ?? existing;
  }

  /** Lists memories (active by default) with optional room/tag/type filters. */
  list(options: ListOptions = {}): Memory[] {
    const limit = options.limit ?? 100;
    assertLimit(limit);
    return this.store.listMemories({
      filter: options.filter,
      room: options.room !== undefined ? validateRoomSlug(options.room) : undefined,
      tags: options.tags !== undefined ? validateTags(options.tags) : undefined,
      type: options.memoryType ?? options.type,
      includeDeprecated: options.includeDeprecated === true,
      order: options.order,
      limit,
      offset: options.offset ?? 0,
    });
  }

  /** Counts active memories, optionally narrowed by a metadata filter. */
  count(filter?: Record<string, unknown>): number {
    return this.store.countMemories({ filter });
  }

  /** Store-wide counters (active + deprecated memories, tags, edges, rooms, documents, cache). */
  stats(): StoreStats & { collectionName: string; dimensions: number } {
    return {
      ...this.store.stats(),
      collectionName: this.collectionName,
      dimensions: this.provider.dimensions,
    };
  }

  // ------------------------------------------------------------- mutation verbs

  /**
   * Partial in-place update. Only provided fields change; content changes
   * are privacy-filtered, tombstone-checked, and re-embedded. Returns the
   * updated memory, or null when the id is unknown.
   */
  async update(id: string, input: UpdateInput): Promise<Memory | null> {
    const existing = this.store.getMemory(id, { withEmbedding: true });
    if (!existing) return null;

    const patch: MemoryPatch = {};
    const changedFields: string[] = [];

    if (input.content !== undefined) {
      const validated = validateContent(input.content);
      const processed = this.applyPrivacy(validated).text;
      if (processed !== existing.content) {
        this.assertNotTombstoned(processed);
        patch.content = processed;
        patch.embedding = await this.provider.embedText(processed, 'passage');
        changedFields.push('content');
      }
    }
    if (input.tags !== undefined) {
      patch.tags = validateTags(input.tags).map((tag) => this.applyPrivacy(tag).text);
      changedFields.push('tags');
    }
    if (input.metadata !== undefined) {
      patch.metadata = { ...existing.metadata, ...input.metadata };
      changedFields.push('metadata');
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
      patch.author = input.author === null ? null : validateAuthor(input.author);
      changedFields.push('author');
    }
    if (input.authorType !== undefined) {
      patch.authorType = validateAuthorType(input.authorType, existing.authorType);
      changedFields.push('authorType');
    }
    if (input.source !== undefined) {
      patch.source = input.source;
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

    this.store.updateMemory(id, patch);
    if (changedFields.length > 0) {
      this.store.appendTimeline(id, 'updated', { fields: changedFields });
      if (input.pinned !== undefined && input.pinned !== existing.pinned) {
        this.store.appendTimeline(id, input.pinned ? 'pinned' : 'unpinned', {});
      }
    }
    return this.store.getMemory(id);
  }

  /** Convenience wrapper over `update(id, { pinned })`. */
  async pin(id: string, pinned = true): Promise<boolean> {
    return (await this.update(id, { pinned })) !== null;
  }

  /** Convenience wrapper over `update(id, { importance })`. */
  async setImportance(id: string, importance: number): Promise<boolean> {
    return (await this.update(id, { importance })) !== null;
  }

  /**
   * Forgets a memory. By default this is a soft delete: the memory is
   * stamped deprecated, removed from the vector index, and hidden from
   * recall/search/list, but stays restorable (`restore`) and visible to
   * point-in-time recall. Pass `{ hard: true }` to erase the row (the
   * timeline entry survives). `{ reason: 'wrong' }` additionally
   * tombstones the content so future writes of the same normalized value
   * are refused. Returns false when the id is unknown.
   */
  forget(id: string, options: ForgetOptions = {}): boolean {
    const existing = this.store.getMemory(id);
    if (!existing) return false;

    if (options.reason === 'wrong') {
      this.store.addTombstone({
        hash: contentValueHash(existing.content),
        preview: existing.content.slice(0, 120),
        reason: 'wrong',
        memoryId: id,
      });
    }

    if (options.hard === true) {
      this.store.appendTimeline(id, 'forgot', { reason: options.reason ?? null, hard: true });
      this.store.deleteMemory(id);
      return true;
    }

    if (existing.deprecatedAt === null) {
      this.store.setDeprecated(id, Date.now());
      this.store.appendTimeline(id, 'forgot', { reason: options.reason ?? null, hard: false });
    }
    return true;
  }

  /** Undoes a soft delete (`forget` without `hard`). */
  restore(id: string): boolean {
    const existing = this.store.getMemory(id);
    if (!existing || existing.deprecatedAt === null) return false;
    this.store.setDeprecated(id, null);
    this.store.appendTimeline(id, 'restored', {});
    return true;
  }

  /** Soft-deletes with a deprecation reason (supersede/consolidate lifecycle). */
  deprecate(id: string, reason?: string): boolean {
    const existing = this.store.getMemory(id);
    if (!existing || existing.deprecatedAt !== null) return false;
    this.store.setDeprecated(id, Date.now());
    this.store.appendTimeline(id, 'deprecated', { reason: reason ?? null });
    return true;
  }

  /** Links `oldId --supersedes--> newId` and soft-deprecates the old memory. */
  supersede(oldId: string, newId: string): boolean {
    const oldMemory = this.store.getMemory(oldId);
    const newMemory = this.store.getMemory(newId);
    if (!oldMemory || !newMemory) return false;
    this.store.addEdge(oldId, newId, 'supersedes');
    if (oldMemory.deprecatedAt === null) this.store.setDeprecated(oldId, Date.now());
    this.store.appendTimeline(oldId, 'superseded', { replacedBy: newId });
    return true;
  }

  /** Adds a typed edge between two existing memories. */
  link(sourceId: string, targetId: string, relation: EdgeRelation): boolean {
    if (!(EDGE_RELATIONS as readonly string[]).includes(relation)) {
      throw new TypeError(`Invalid edge relation '${String(relation)}'. Valid values: ${EDGE_RELATIONS.join(', ')}`);
    }
    if (!this.store.getMemory(sourceId) || !this.store.getMemory(targetId)) return false;
    this.store.addEdge(sourceId, targetId, relation);
    this.store.appendTimeline(sourceId, 'edge_added', { targetId, relation });
    return true;
  }

  /** All edges touching a memory (either direction). */
  edgesFor(memoryId: string): MemoryEdge[] {
    return this.store.listEdgesFor(memoryId);
  }

  /** Neighbours of a memory with the connected memories resolved. */
  neighbors(memoryId: string, relation?: EdgeRelation): Array<{ edge: MemoryEdge; memory: Memory }> {
    const out: Array<{ edge: MemoryEdge; memory: Memory }> = [];
    for (const edge of this.store.listEdgesFor(memoryId)) {
      if (relation !== undefined && edge.relation !== relation) continue;
      const otherId = edge.sourceId === memoryId ? edge.targetId : edge.sourceId;
      const memory = this.store.getMemory(otherId);
      if (memory) out.push({ edge, memory });
    }
    return out;
  }

  /** Append-only audit history for one memory (newest first); survives hard deletion. */
  timeline(memoryId: string, limit = 50): TimelineEvent[] {
    assertLimit(limit);
    return this.store.listTimeline(memoryId, limit);
  }

  /** All live tombstones. */
  tombstones(): Tombstone[] {
    return this.store.listTombstones();
  }

  /** Removes the tombstone for an exact (unnormalized) content value. */
  removeTombstone(content: string): boolean {
    return this.store.removeTombstone(contentValueHash(content));
  }

  listTags(): Array<{ name: string; count: number }> {
    return this.store.listTags();
  }

  renameTag(from: string, to: string): number {
    const source = from.trim();
    const target = to.trim();
    if (!source || !target) throw new TypeError('tag names must not be empty');
    return this.store.renameTag(source, target);
  }

  deleteTag(tag: string): number {
    return this.store.deleteTag(tag);
  }

  // ---------------------------------------------------------------------- rooms

  /** Creates a room (idempotent). The slug is normalized to lowercase. */
  createRoom(slug: string, title?: string, description?: string | null): Room {
    const normalized = validateRoomSlug(slug);
    return this.store.createRoom(normalized, title ?? normalized, description ?? null);
  }

  getRoom(slug: string): Room | null {
    return this.store.getRoom(validateRoomSlug(slug));
  }

  listRooms(): Room[] {
    return this.store.listRooms();
  }

  /** Updates room title/description. Returns false when the room is unknown. */
  updateRoom(slug: string, patch: { title?: string; description?: string | null }): boolean {
    return this.store.updateRoom(validateRoomSlug(slug), patch);
  }

  /** Deletes a room and its links; the memories themselves are kept. */
  deleteRoom(slug: string): boolean {
    return this.store.deleteRoom(validateRoomSlug(slug));
  }

  /** Files an existing memory into an existing room with optional author attribution. */
  addToRoom(slug: string, memoryId: string, author?: string): boolean {
    const normalized = validateRoomSlug(slug);
    if (!this.store.getRoom(normalized)) return false;
    if (!this.store.getMemory(memoryId)) return false;
    this.store.linkMemoryToRoom(normalized, memoryId, author !== undefined ? validateAuthor(author) : null);
    return true;
  }

  removeFromRoom(slug: string, memoryId: string): boolean {
    return this.store.unlinkMemoryFromRoom(validateRoomSlug(slug), memoryId);
  }

  /** Memories filed in a room (room-scoped list). */
  roomMemories(slug: string, options: ListOptions = {}): Memory[] {
    return this.list({ ...options, room: slug });
  }

  // ------------------------------------------------------------------ documents
  // ------------------------------------------------------------------ documents

  async addDocument(options: DocumentIngestOptions): Promise<string[]> {
    return ingestDocument(this.store, this.provider, options);
  }

  async searchDocuments(query: string, options: { limit?: number } = {}): Promise<DocumentSearchResult[]> {
    return searchDocumentChunks(this.store, this.provider, query, options);
  }

  getDocument(id: string): import('./types.js').DocumentRecord | null {
    return this.store.getDocument(id);
  }

  listDocuments(options: { limit?: number; offset?: number } = {}): import('./types.js').DocumentRecord[] {
    const limit = options.limit ?? 100;
    assertLimit(limit);
    return this.store.listDocuments(limit, options.offset ?? 0);
  }

  deleteDocument(id: string): boolean {
    return this.store.deleteDocument(id);
  }

  // ----------------------------------------------------------------- consolidate
  // ----------------------------------------------------------------- consolidate

  async consolidate(
    summarizer: (texts: string[]) => Promise<string>,
    options: ConsolidateOptions = {},
  ): Promise<ConsolidateResult> {
    return consolidateMemories(this.engineDeps(), summarizer, options);
  }

  // --------------------------------------------------------------- maintenance

  orphans(options: OrphanOptions = {}): OrphanInfo[] {
    return orphansOf(this.store, options);
  }

  prune(options: PruneOptions = {}): PruneResult {
    return pruneDeprecated(this.store, options);
  }

  async dream(options: { orphanLimit?: number } = {}): Promise<DreamReport> {
    return runDream(this.store, options);
  }

  // ------------------------------------------------------------- export/import

  exportJSONL(options: { withEmbeddings?: boolean } = {}): string {
    return exportMemoriesJSONL(this.portabilityDeps(), options);
  }

  async importJSONL(text: string): Promise<ImportResult> {
    return importMemoriesJSONL(this.portabilityDeps(), text);
  }

  exportAll(): FullExport {
    return buildFullExport(this.portabilityDeps());
  }

  async importAll(bundle: FullExport): Promise<ImportResult & { rooms: number; edges: number; documents: number }> {
    return applyFullImport(this.portabilityDeps(), bundle);
  }


  /** Semantic-cache lookup by query similarity within a distance threshold. */
  async getSemanticCache(queryText: string, threshold = 0.05): Promise<string | null> {
    const queryEmbedding = await this.provider.embedText(queryText, 'query');
    return this.store.getCache(queryEmbedding, threshold);
  }

  async setSemanticCache(queryText: string, responseText: string, ttlSeconds = 3600): Promise<void> {
    const queryEmbedding = await this.provider.embedText(queryText, 'query');
    this.store.setCache(queryText, responseText, queryEmbedding, ttlSeconds);
  }

  clearCache(): void {
    this.store.clearCache();
  }

  /** Clears memories, vectors, tags, edges, and room links (rooms, documents, timeline, and tombstones are kept). */
  clear(): void {
    this.store.clear();
  }

  /** Idempotent: safe to call more than once. */
  close(): void {
    this.store.close();
  }

  isVectorExtensionLoaded(): boolean {
    return this.store.getIsVectorExtensionLoaded();
  }
}
