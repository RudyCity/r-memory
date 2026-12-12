/**
 * The memory engine facade.
 *
 * One class owns the write path (privacy -> tombstone -> dedup -> type
 * inference -> embed -> persist -> timeline -> auto-link) and the read
 * path (vector + lexical candidate lists -> hybrid RRF -> weighted fusion
 * -> salience/recency/type boosts). All persistence lives in
 * `SQLiteStore`; all scoring math lives in `scoring.ts`.
 */

import { createHash, randomUUID } from 'node:crypto';
import type {
  AgingCleanupResult,
  AgingOptions,
  AgingPreview,
  BulkForgetOptions,
  RememberManyOptions,
  BulkForgetResult,
  CaptureStatus,
  CaptureTurnInput,
  ConsolidateOptions,
  ConsolidateResult,
  ContradictionPairInfo,
  DoctorReport,
  EmbedPendingResult,
  DocumentDuplicatePair,
  DocumentIngestOptions,
  DocumentSearchResult,
  DocumentSimilarityResult,
  DreamOptions,
  DreamReport,
  EdgeRelation,
  EmbeddingProvider,
  ExtractQueueOptions,
  ExtractQueueResult,
  ForgetOptions,
  FullExport,
  FullImportResult,
  ImportDirectoryOptions,
  ImportDirectoryResult,
  ImportResult,
  LifecycleOptions,
  LifecycleResult,
  ListOptions,
  ListPageOptions,
  ListPageResult,
  Memory,
  MemoryEdge,
  Observation,
  OrphanInfo,
  OrphanOptions,
  PrivacyMode,
  ProvenanceReport,
  PruneOptions,
  PruneResult,
  QueryResult,
  RecallCacheStats,
  RecallOptions,
  RememberInput,
  RepairOptions,
  RepairReport,
  RMemoryConfig,
  Room,
  RoomSummary,
  SkillDetail,
  SkillIndexResult,
  SkillRecord,
  SearchOptions,
  SourceType,
  StoreStats,
  TimelineEvent,
  Tombstone,
  UnifiedRecallOptions,
  UnifiedSearchResult,
  UpdateInput,
  UpsertDocumentInput,
  VerifyReport,
  WikilinkRef,
} from './types.js';
import type { AuthorType, MemoryType } from './types.js';
import { SQLiteStore, contentValueHash } from './store.js';
import {
  DUPLICATE_THRESHOLD,
  SIMILAR_THRESHOLD,
  memoryTier,
  SYNCED_FIELDS,
  sanitizeBoostConfig,
  type BoostConfig,
} from './scoring.js';
import {
  assertLimit,
  resolveMemoryType,
  validateAuthor,
  validateAuthorType,
  validateContent,
  validateImportance,
  validateRoomSlug,
  validateSourceType,
  validateTags,
} from './validate.js';
import { executeRecall, executeSearch, executeUnifiedRecall, validateEntities, type RecallDeps } from './recall.js';
import { parseWikilinks, slugifyTitle, sourceHashFor, timelineChainHash } from './store-support.js';
import { importDirectoryOf } from './batch-import.js';
import { RecallCache } from './recall-cache.js';
import { CachedEmbeddingProvider } from '../embeddings/cached.js';
import { FallbackEmbeddingProvider } from '../embeddings/fallback.js';
import { HashEmbeddingProvider } from '../embeddings/hash.js';
import { detectSecretKinds, maskSecrets } from './privacy.js';
import { ReadOnlyError, RejectedValueError, SecretDetectedError } from '../errors.js';
import {
  ingestDocument,
  listDocumentChildrenOf,
  documentBreadcrumbsOf,
  documentDescendantsOf,
  moveDocumentOf,
  documentSimilarOf,
  documentDuplicatesOf,
  searchDocumentChunks,
  upsertTextDocument,
} from './engine-documents.js';
import {
  addToRoomOf,
  agingCleanupOf,
  updateMemoryOf,
  createRoomOf,
  deleteRoomOf,
  deleteTagOf,
  edgesForOf,
  getRoomOf,
  linkMemoriesOf,
  listRoomsOf,
  listTagsOf,
  neighborsOf,
  removeFromRoomOf,
  removeTombstoneOf,
  renameTagOf,
  timelineOf,
  tombstonesOf,
  updateRoomOf,
  forgetAllOf,
  forgetByTagOf,
  forgetColdOf,
  contradictionsOf,
  feedbackOf,
  autoLinkSimilarOf,
  rememberManyOf,
  undoContradictionOf,
  undoSupersedeOf,
  type BulkDeps,
  agingPreviewOf,
  buildRoomSummary,
  consolidateMemories,
  lifecycleCycleOf,
  orphansOf,
  pruneDeprecated,
  recomputeImportanceOf,
  repairStore,
  runDream,
  saveRoomSummaryDocument,
  type EngineDeps,
} from './maintenance.js';
import { captureStatusOf, captureTurnOf, extractQueueRunOf, offlineExtract } from './capture.js';
import { getSkillOf, indexSkillDirectoryOf, listSkillsOf, lintSkillsOf, searchSkillsOf, similarSkillsOf } from './skills.js';
import {
  applyFullImport,
  buildFullExport,
  exportMemoriesJSONL,
  exportMemoriesJSONLStream,
  importMemoriesJSONL,
  importMemoriesJSONLStream,
  type PortabilityDeps,
} from './portability.js';
import {
  applySyncDelta,
  buildSyncDelta,
  startSyncScheduler,
  syncPullOnce,
  syncPushOnce,
  syncOnce,
  type SyncDeps,
  type SyncRunOptions,
  type SyncSchedulerOptions,
  type SyncTransport,
  type SyncWatermarkStore,
} from './sync.js';

/**
 * Live-engine count per user-supplied provider instance. Several engines
 * may share one provider (e.g. benchmark harnesses creating one engine
 * per sample over a single model); the provider's native session must
 * only be released when the last sharing engine closes.
 */
const providerRefCounts = new WeakMap<EmbeddingProvider, number>();

export class RMemory {
  private store: SQLiteStore;
  private provider: EmbeddingProvider;
  private rootProvider: EmbeddingProvider;
  private closedFlag = false;
  private collectionName: string;
  private privacyMode: PrivacyMode;
  private boostConfig: BoostConfig;
  private recallCache: RecallCache;
  private embeddingCache: CachedEmbeddingProvider | null = null;
  private readOnlyFlag = false;
  private captureMaxPending?: number;
  private dedupeOnInsert = false;
  private requireRoomCategoryTitle = false;
  private dedupeThreshold = 0.95;
  /** Memoized query embeddings (sha256(text) → vector), capped FIFO. Same query text under different scopes/limits embeds once. */
  private queryEmbeddingMemo = new Map<string, number[]>();

  constructor(config: RMemoryConfig) {
    if (!config || !config.embeddingProvider) throw new TypeError('RMemory requires an embeddingProvider');
    this.rootProvider = config.embeddingProvider;
    providerRefCounts.set(config.embeddingProvider, (providerRefCounts.get(config.embeddingProvider) ?? 0) + 1);
    this.provider =
      config.embeddingFallback === true
        ? new FallbackEmbeddingProvider(config.embeddingProvider, new HashEmbeddingProvider(config.embeddingProvider.dimensions))
        : config.embeddingFallback
          ? new FallbackEmbeddingProvider(config.embeddingProvider, config.embeddingFallback)
          : config.embeddingProvider;
    this.collectionName = config.collectionName || 'memories';
    this.privacyMode = RMemory.resolvePrivacyMode(config.privacy);
    this.boostConfig = sanitizeBoostConfig(config.recall);
    this.recallCache = new RecallCache(config.recallCache ?? {});
    if (config.embeddingCachePath) {
      this.embeddingCache = new CachedEmbeddingProvider(this.provider, config.embeddingCachePath, undefined, config.embeddingCache);
      this.provider = this.embeddingCache;
    }
    this.readOnlyFlag = config.readOnly === true;
    if (config.captureMaxPending !== undefined && (!Number.isSafeInteger(config.captureMaxPending) || config.captureMaxPending < 0)) {
      throw new RangeError('captureMaxPending must be a non-negative integer');
    }
    this.captureMaxPending = config.captureMaxPending;
    this.dedupeOnInsert = config.dedupeOnInsert === true;
    this.requireRoomCategoryTitle = config.requireRoomCategoryTitle === true;
    if (config.dedupeThreshold !== undefined) {
      const t = config.dedupeThreshold;
      if (typeof t !== 'number' || Number.isNaN(t) || t < 0 || t > 1) throw new RangeError('dedupeThreshold must be in [0, 1]');
      this.dedupeThreshold = t;
    }
    try {
      this.store = new SQLiteStore(config.dbPath, this.collectionName, this.provider.dimensions, {
        readOnly: this.readOnlyFlag,
        ann: config.ann ?? 'auto',
        annAutoThreshold: config.annAutoThreshold,
        annQuantization: config.annQuantization,
        secureFilePermissions: config.secureFilePermissions,
      });
    } catch (error) {
      providerRefCounts.set(this.rootProvider, Math.max(0, (providerRefCounts.get(this.rootProvider) ?? 1) - 1));
      throw error;
    }
  }

  private assertWritable(operation: string): void {
    if (this.readOnlyFlag) throw new ReadOnlyError(operation);
  }

  private static resolvePrivacyMode(privacy: RMemoryConfig['privacy']): PrivacyMode {
    const mode = typeof privacy === 'string' ? privacy : privacy?.mode ?? 'mask';
    if (mode !== 'mask' && mode !== 'strict' && mode !== 'off') {
      throw new TypeError(`Invalid privacy mode '${String(mode)}'. Valid values: mask, strict, off`);
    }
    return mode;
  }

  private engineDeps(): EngineDeps {
    return {
      store: this.store,
      provider: this.provider,
      remember: (input) => this.remember(input),
      embedPassages: (texts) => this.embedPassages(texts),
    };
  }

  /** Batched passage embedding with the privacy policy applied (same text remember() will store). */
  private async embedPassages(texts: string[]): Promise<number[][]> {
    const masked = texts.map((t) => this.applyPrivacy(t).text);
    return this.provider.embedTexts(masked, 'passage');
  }

  private bulkDeps(): BulkDeps {
    return {
      ...this.engineDeps(),
      forget: (id, options) => this.forget(id, options),
      update: (id, patch) => this.update(id, patch),
      invalidateRecallCache: () => this.invalidateRecallCache(),
    };
  }

  private portabilityDeps(): PortabilityDeps {
    return {
      ...this.engineDeps(),
      createRoom: (slug, title, description) => this.createRoom(slug, title, description),
      privacyMode: this.privacyMode,
    };
  }

  private recallDeps(): RecallDeps {
    return {
      store: this.store,
      provider: this.provider,
      boostConfig: this.boostConfig,
      cache: this.recallCache,
      getDataVersion: () => this.store.dataVersion(),
      embedQueryText: (text) => this.embedQueryText(text),
    };
  }

  /**
   * Embeds a query text with memoization: repeated recalls of the same
   * query under different scopes (e.g. room-by-room search) or limits
   * pay the model inference once. Embeddings are treated as immutable
   * downstream (encode/decode always copy), so sharing is safe.
   */
  private async embedQueryText(text: string): Promise<number[]> {
    // The memo is part of the recall cache: disabling the cache (or
    // clearing it) disables/clears memoization too.
    if (!this.recallCache.enabled) return this.provider.embedText(text, 'query');
    const key = createHash('sha256').update(text).digest('hex');
    const hit = this.queryEmbeddingMemo.get(key);
    if (hit) {
      // LRU refresh.
      this.queryEmbeddingMemo.delete(key);
      this.queryEmbeddingMemo.set(key, hit);
      return hit;
    }
    const embedding = await this.provider.embedText(text, 'query');
    this.queryEmbeddingMemo.set(key, embedding);
    while (this.queryEmbeddingMemo.size > 256) {
      const oldest = this.queryEmbeddingMemo.keys().next().value;
      if (oldest === undefined) break;
      this.queryEmbeddingMemo.delete(oldest);
    }
    return embedding;
  }

  /** Provider facade whose query-context embedText goes through the memo (passage embeds pass through). */
  private queryMemoProvider(): EmbeddingProvider {
    const inner = this.provider;
    return {
      dimensions: inner.dimensions,
      identity: inner.identity,
      maxSeqLen: inner.maxSeqLen,
      embedText: (text, context) => (context === 'query' ? this.embedQueryText(text) : inner.embedText(text, context)),
      embedTexts: (texts, context) => inner.embedTexts(texts, context),
      embedImage: (image) => inner.embedImage(image),
      dispose: () => inner.dispose?.(),
    };
  }

  private invalidateRecallCache(): void {
    this.recallCache.clear();
  }

  /** Recall candidate-cache counters (hits/misses/size). */
  recallCacheStats(): RecallCacheStats {
    return this.recallCache.stats();
  }

  /** Drops all cached recall candidate sets (and memoized query embeddings). */
  clearRecallCache(): void {
    this.recallCache.clear();
    this.queryEmbeddingMemo.clear();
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
    const tombstone = this.store.getTombstone(hash);
    if (!tombstone) return;
    throw new RejectedValueError(tombstone.reason);
  }

  private ensureRoom(slugInput: string, title?: string): Room {
    const slug = this.store.resolveRoomSlug(validateRoomSlug(slugInput));
    this.assertRoomCategoryTitle(slug);
    return this.store.createRoom(slug, title ?? slug, null);
  }

  /** Recursively masks secret-looking strings inside metadata values. */
  private maskMetadataValues(value: unknown, depth = 0): unknown {
    if (typeof value === 'string') return this.applyPrivacy(value).text;
    if (Array.isArray(value)) {
      return depth >= 5 ? value : value.map((v) => this.maskMetadataValues(v, depth + 1));
    }
    if (value !== null && typeof value === 'object') {
      if (depth >= 5) return value;
      const out: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
        out[k] = this.maskMetadataValues(v, depth + 1);
      }
      return out;
    }
    return value;
  }

  /** Resolves `[[target]]` wikilinks in content against document ids/titles/slugs. */
  private resolveWikilinks(content: string): WikilinkRef[] {
    const targets = parseWikilinks(content);
    if (targets.length === 0) return [];
    const docs = this.store.listDocumentRefs(1000);
    return targets.map((target) => {
      const wanted = slugifyTitle(target);
      const hit =
        docs.find((d) => d.id === target) ??
        docs.find((d) => slugifyTitle(d.title) === wanted) ??
        docs.find((d) => d.title === target);
      return { target, documentId: hit?.id ?? null, title: hit?.title ?? null };
    });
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
    content: string | Record<string, unknown> | unknown[];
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
    entities?: string[];
    category?: string;
    deferEmbed?: boolean;
    createdAt?: number;
    /** Cosine auto-linking against the corpus (default: true). Set false for bulk imports. */
    autoLink?: boolean;
  }): Promise<string> {
    const structuredJson = typeof input.content !== 'string' && input.content !== null && typeof input.content === 'object';
    const validated = validateContent(structuredJson ? JSON.stringify(input.content) : input.content);
    this.assertWritable('store a memory');
    const privacy = this.applyPrivacy(validated);
    const content = privacy.text;
    this.assertNotTombstoned(content);

    const tags = validateTags(input.tags).map((tag) => this.applyPrivacy(tag).text);
    const memoryType = resolveMemoryType(input.memoryType ?? input.type, content);
    const importance = input.importance === undefined ? 0.5 : validateImportance(input.importance);
    const author =
      input.author === undefined ? null : this.applyPrivacy(validateAuthor(input.author)).text;
    const authorType = validateAuthorType(input.authorType, 'agent');
    const sourceType = validateSourceType(input.sourceType, 'user');
    const source = input.source === undefined ? null : this.applyPrivacy(input.source).text;
    const entities = input.entities !== undefined ? validateEntities(input.entities) : [];
    let category: string | null = null;
    if (input.category !== undefined) {
      if (typeof input.category !== 'string' || input.category.trim().length === 0) {
        throw new TypeError('category must be a non-empty string');
      }
      if (input.category.length > 128) throw new RangeError('category must be at most 128 characters');
      category = input.category.trim();
    }

    const hash = contentValueHash(content);
    if (!input.id) {
      const existingId = this.store.findIdByContentHash(hash);
      if (existingId) {
        if (input.room) {
          const room = this.ensureRoom(input.room);
          this.store.linkMemoryToRoom(room.slug, existingId, author);
          this.invalidateRecallCache();
        }
        return existingId;
      }
    }

    const id = input.id || randomUUID();
    const metadata = this.maskMetadataValues(input.metadata ?? {}) as Record<string, unknown>;
    if (structuredJson) metadata._contentType = 'json';
    if (privacy.kinds.length > 0) {
      metadata.redacted = { kinds: privacy.kinds };
    }
    const wikilinks = this.resolveWikilinks(content);
    if (wikilinks.length > 0) {
      metadata.wikilinks = wikilinks;
    }
    // Per-field sync clocks baseline: every synced field starts at creation time.
    const clockBaseline = input.createdAt ?? Date.now();
    metadata._syncFields = {
      ...Object.fromEntries(SYNCED_FIELDS.map((f) => [f, clockBaseline])),
      deleted: 0,
    };

    const deferEmbed = input.deferEmbed === true && !input.embedding && !input.image;
    let embedding: number[] | null;
    if (deferEmbed) {
      embedding = null;
      metadata.deferredEmbedding = true;
    } else if (input.embedding) {
      embedding = input.embedding;
    } else if (input.image) {
      embedding = await this.provider.embedImage(input.image);
      metadata._hasImage = true;
    } else {
      embedding = await this.provider.embedText(content, 'passage');
    }

    if (embedding !== null && this.dedupeOnInsert && !input.id) {
      try {
        const top = this.store.queryVector(embedding, 1, {})[0];
        if (top && top.similarity !== undefined && top.similarity >= this.dedupeThreshold && !top.memory.pinned) {
          if (input.room) {
            const room = this.ensureRoom(input.room);
            this.store.linkMemoryToRoom(room.slug, top.memory.id, author);
            this.invalidateRecallCache();
          }
          this.store.appendTimeline(top.memory.id, 'deduped', { similarity: top.similarity });
          return top.memory.id;
        }
      } catch {
        /* dedupe is best-effort and must never fail a write */
      }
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
      source,
      sourceType,
      entities,
      category,
      slug: input.slug ?? null,
      validFrom: input.validFrom ?? null,
      validUntil: input.validUntil ?? null,
      createdAt: input.createdAt,
    });

    this.invalidateRecallCache();
    this.store.appendTimeline(id, 'created', { memoryType });
    if (privacy.kinds.length > 0) this.store.appendTimeline(id, 'redacted', { kinds: privacy.kinds });
    if (deferEmbed) this.store.appendTimeline(id, 'embed_deferred', {});
    if (wikilinks.length > 0) {
      this.store.appendTimeline(id, 'wikilinks', {
        count: wikilinks.length,
        documentIds: wikilinks.map((w) => w.documentId).filter((v): v is string => v !== null),
      });
    }

    if (input.room) {
      const room = this.ensureRoom(input.room);
      this.store.linkMemoryToRoom(room.slug, id, author);
    }

    if (embedding !== null && input.autoLink !== false) {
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
    }

    return id;
  }

  // ---------------------------------------------------------------- read path

  /**
   * Ranked recall by meaning and/or keyword. See `executeRecall` for strategies.
   * @throws TypeError on a blank query or invalid option shapes
   * @throws RangeError on an out-of-range limit or decayFactor
   */
  async recall(options: RecallOptions): Promise<QueryResult[]> {
    const hits = await executeRecall(this.recallDeps(), options);
    if (options.enrich === true) this.attachEnrichedDocuments(hits);
    this.attachRooms(hits);
    return hits;
  }

  /** Populates `rooms` on hits from a single batched room-membership lookup. */
  private attachRooms<T extends { memory: Memory; rooms?: string[] }>(hits: T[]): void {
    if (hits.length === 0) return;
    const roomsById = this.store.roomsForMemories(hits.map((h) => h.memory.id));
    for (const hit of hits) hit.rooms = roomsById.get(hit.memory.id) ?? [];
  }

  private assertRoomCategoryTitle(slug: string): void {
    if (this.requireRoomCategoryTitle && !/^[^:\s]+:\S+$/.test(slug)) {
      throw new TypeError(`Room id must be in category:title form, got: ${slug}`);
    }
  }

  /** Attaches wikilinked document excerpts to hits that carry resolved wikilinks. */
  private attachEnrichedDocuments(hits: QueryResult[]): void {
    for (const hit of hits) {
      const refs = hit.memory.metadata.wikilinks;
      if (!Array.isArray(refs)) continue;
      const enriched: QueryResult['enrichedDocuments'] = [];
      for (const ref of refs as WikilinkRef[]) {
        if (!ref || typeof ref !== 'object' || !ref.documentId) continue;
        const doc = this.getDocument(ref.documentId);
        if (!doc) continue;
        enriched.push({ documentId: doc.id, title: doc.title, excerpt: doc.content.slice(0, 800) });
      }
      if (enriched.length > 0) hit.enrichedDocuments = enriched;
    }
  }

  /**
   * Keyword-only search (FTS5 phrase match, token-OR fallback), same boosts as `recall({ strategy: 'fts5' })`.
   */
  async search(query: string, options: SearchOptions = {}): Promise<QueryResult[]> {
    const hits = await executeSearch(this.recallDeps(), query, options);
    this.attachRooms(hits);
    return hits;
  }

  /**
   * Fetches one memory by id (embedding stripped) and records an explicit
   * access. Deprecated memories are still returned - only rank-based reads
   * hide them. Returns null when the id is unknown.
   */
  get(id: string): Memory | null {
    const existing = this.store.getMemory(id);
    if (!existing) return null;
    const now = this.store.recordAccess([id], 'get');
    // Reflect the just-recorded access without a second fetch
    // (recordAccess is a no-op for read-only engines, so don't mutate then).
    if (!this.readOnlyFlag) {
      existing.accessCount += 1;
      existing.lastAccessedAt = now;
      existing.tier = memoryTier(existing);
    }
    return existing;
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

  /**
   * Cursor (keyset) page over the same scope/order contract as `list()`.
   * Page cost stays flat at any depth; feed `nextCursor` back in for the
   * following page. Identical result sequence to offset-walking `list()`.
   */
  listPage(options: ListPageOptions = {}): ListPageResult {
    const limit = options.limit ?? 100;
    assertLimit(limit);
    return this.store.listPageMemories(
      {
        filter: options.filter,
        room: options.room !== undefined ? validateRoomSlug(options.room) : undefined,
        tags: options.tags !== undefined ? validateTags(options.tags) : undefined,
        type: options.memoryType ?? options.type,
        includeDeprecated: options.includeDeprecated === true,
        order: options.order,
      },
      { cursor: options.cursor ?? null, limit },
    );
  }

  /**
   * Streaming iteration over a scope (one keyset page at a time);
   * peak memory stays bounded by `batchSize` at any collection size.
   */
  async *iterateMemories(options: Omit<ListOptions, 'limit' | 'offset'> & { batchSize?: number } = {}): AsyncGenerator<Memory> {
    const scope = {
      filter: options.filter,
      room: options.room !== undefined ? validateRoomSlug(options.room) : undefined,
      tags: options.tags !== undefined ? validateTags(options.tags) : undefined,
      type: options.memoryType ?? options.type,
      includeDeprecated: options.includeDeprecated === true,
      order: options.order,
    };
    for (const memory of this.store.iterateMemories(scope, options.batchSize ?? 500)) {
      yield memory;
    }
  }

  /**
   * Streaming batched embeddings scan (active memories, rowid order) for
   * maintenance jobs that must not load the whole vector set into RAM.
   */
  async *iterateWithEmbeddings(
    filter?: Record<string, unknown>,
    batchSize = 500,
    options: { afterRowid?: number; onRowids?: (rowids: number[]) => void } = {},
  ): AsyncGenerator<Memory[]> {
    for (const batch of this.store.iterateWithEmbeddings(filter, batchSize, options)) {
      yield batch;
    }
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
    this.assertWritable('update a memory');
    return updateMemoryOf(
      {
        store: this.store,
        provider: this.provider,
        applyPrivacy: (text) => this.applyPrivacy(text),
        assertNotTombstoned: (content) => this.assertNotTombstoned(content),
        invalidateRecallCache: () => this.invalidateRecallCache(),
        resolveWikilinks: (content) => this.resolveWikilinks(content),
      },
      id,
      input,
    );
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

    this.assertWritable('forget a memory');    const existing = this.store.getMemory(id);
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
      this.invalidateRecallCache();
      this.store.appendTimeline(id, 'forgot', { reason: options.reason ?? null, hard: true });
      this.store.deleteMemory(id);
      return true;
    }

    if (existing.deprecatedAt === null) {
      this.invalidateRecallCache();
      this.store.setDeprecated(id, Date.now());
      this.store.appendTimeline(id, 'forgot', { reason: options.reason ?? null, hard: false });
    }
    return true;
  }

  /** Undoes a soft delete (`forget` without `hard`). */
  restore(id: string): boolean {

    this.assertWritable('restore a memory');    const existing = this.store.getMemory(id);
    if (!existing || existing.deprecatedAt === null) return false;
    this.invalidateRecallCache();
    this.store.setDeprecated(id, null);
    this.store.appendTimeline(id, 'restored', {});
    return true;
  }

  /** Soft-deletes with a deprecation reason (supersede/consolidate lifecycle). */
  deprecate(id: string, reason?: string): boolean {

    this.assertWritable('deprecate a memory');    const existing = this.store.getMemory(id);
    if (!existing || existing.deprecatedAt !== null) return false;
    this.invalidateRecallCache();
    this.store.setDeprecated(id, Date.now());
    this.store.appendTimeline(id, 'deprecated', { reason: reason ?? null });
    return true;
  }

  /** Links `oldId --supersedes--> newId` and soft-deprecates the old memory. */
  supersede(oldId: string, newId: string): boolean {

    this.assertWritable('supersede a memory');    const oldMemory = this.store.getMemory(oldId);
    const newMemory = this.store.getMemory(newId);
    if (!oldMemory || !newMemory) return false;
    this.invalidateRecallCache();
    this.store.addEdge(oldId, newId, 'supersedes');
    if (oldMemory.deprecatedAt === null) this.store.setDeprecated(oldId, Date.now());
    this.store.appendTimeline(oldId, 'superseded', { replacedBy: newId });
    return true;
  }
  // -------------------------------------------------------------------- graph

  /** Adds a typed edge between two existing memories. */
  link(sourceId: string, targetId: string, relation: EdgeRelation): boolean {
    this.assertWritable('link memories');
    const linked = linkMemoriesOf(this.store, sourceId, targetId, relation);
    if (linked) this.invalidateRecallCache();
    return linked;
  }

  /** All edges touching a memory (either direction). */
  edgesFor(memoryId: string): MemoryEdge[] {
    return edgesForOf(this.store, memoryId);
  }

  /** Neighbours of a memory with the connected memories resolved. */
  neighbors(memoryId: string, relation?: EdgeRelation): Array<{ edge: MemoryEdge; memory: Memory }> {
    return neighborsOf(this.store, memoryId, relation);
  }

  /** Append-only audit history for one memory (newest first); survives hard deletion. */
  timeline(memoryId: string, limit = 50): TimelineEvent[] {
    return timelineOf(this.store, memoryId, limit);
  }

  /** All live tombstones. */
  tombstones(): Tombstone[] {
    return tombstonesOf(this.store);
  }

  /** Removes the tombstone for an exact (unnormalized) content value. */
  removeTombstone(content: string): boolean {
    this.assertWritable('remove a tombstone');
    return removeTombstoneOf(this.store, content);
  }

  listTags(): Array<{ name: string; count: number }> {
    return listTagsOf(this.store);
  }

  renameTag(from: string, to: string): number {
    this.assertWritable('rename a tag');
    return renameTagOf(this.store, from, to);
  }

  deleteTag(tag: string): number {
    this.assertWritable('delete a tag');
    const deleted = deleteTagOf(this.store, tag);
    if (deleted > 0) this.invalidateRecallCache();
    return deleted;
  }

  // ---------------------------------------------------------------------- rooms

  /** Creates a room (idempotent). The slug is normalized to lowercase. */
  createRoom(slug: string, title?: string, description?: string | null): Room {
    this.assertWritable('create a room');
    this.assertRoomCategoryTitle(validateRoomSlug(slug));
    return createRoomOf(this.store, slug, title, description);
  }

  getRoom(slug: string): Room | null {
    return getRoomOf(this.store, slug);
  }

  listRooms(): Room[] {
    return listRoomsOf(this.store);
  }

  /** Updates room title/description. Returns false when the room is unknown. */
  updateRoom(slug: string, patch: { title?: string; description?: string | null }): boolean {
    this.assertWritable('update a room');
    return updateRoomOf(this.store, slug, patch);
  }

  /**
   * Renames a room slug. The old slug becomes an alias that keeps
   * resolving to the room (recall/list/remember with the old slug still
   * work). Returns false when the room is unknown.
   */
  renameRoom(oldSlug: string, newSlug: string): boolean {
    this.assertWritable('rename a room');
    this.assertRoomCategoryTitle(validateRoomSlug(newSlug));
    const renamed = this.store.renameRoom(validateRoomSlug(oldSlug), validateRoomSlug(newSlug));
    if (renamed) this.invalidateRecallCache();
    return renamed;
  }

  /** Deletes a room and its links; the memories themselves are kept. */
  deleteRoom(slug: string): boolean {
    this.assertWritable('delete a room');
    return deleteRoomOf(this.store, slug);
  }

  /** Files an existing memory into an existing room with author attribution. */
  addToRoom(slug: string, memoryId: string, author?: string): boolean {
    this.assertWritable('file a memory into a room');
    const added = addToRoomOf(this.store, slug, memoryId, author);
    if (added) this.invalidateRecallCache();
    return added;
  }

  removeFromRoom(slug: string, memoryId: string): boolean {
    this.assertWritable('remove a memory from a room');
    const removed = removeFromRoomOf(this.store, slug, memoryId);
    if (removed) this.invalidateRecallCache();
    return removed;
  }

  /** Memories filed in a room (room-scoped list). */
  roomMemories(slug: string, options: ListOptions = {}): Memory[] {
    return this.list({ ...options, room: slug });
  }

  // ------------------------------------------------------------------ documents
  // ------------------------------------------------------------------ documents

  async addDocument(options: DocumentIngestOptions): Promise<string[]> {

    this.assertWritable('add a document');    return ingestDocument(this.store, this.provider, options, this.privacyMode);
  }

  async searchDocuments(query: string, options: { limit?: number } = {}): Promise<DocumentSearchResult[]> {
    return searchDocumentChunks(this.store, this.queryMemoProvider(), query, options);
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

    this.assertWritable('delete a document');    return this.store.deleteDocument(id);
  }

  // ----------------------------------------------------------------- consolidate
  // ----------------------------------------------------------------- consolidate

  async consolidate(
    summarizer: (texts: string[]) => Promise<string>,
    options: ConsolidateOptions = {},
  ): Promise<ConsolidateResult> {
    // A dry run performs no writes, so it is allowed on a read-only engine.
    if (options.dryRun !== true) this.assertWritable('consolidate memories');
    const result = await consolidateMemories(this.engineDeps(), summarizer, options);
    if (result.dryRun !== true && (result.memoriesRemoved > 0 || result.memoriesAdded > 0)) {
      this.invalidateRecallCache();
    }
    return result;
  }

  // --------------------------------------------------------------- maintenance

  orphans(options: OrphanOptions = {}): OrphanInfo[] {
    return orphansOf(this.store, options);
  }

  prune(options: PruneOptions = {}): PruneResult {

    this.assertWritable('prune memories');    const result = pruneDeprecated(this.store, options);
    if (result.deleted > 0) this.invalidateRecallCache();
    return result;
  }

  async dream(options: DreamOptions = {}): Promise<DreamReport> {

    this.assertWritable('run the dream cycle');    const report = await runDream(this.store, options);
    this.invalidateRecallCache();
    return report;
  }

  /** Recomputes every active memory's importance from access/recency/graph signals. Pinned memories go to 1.0. */
  recomputeImportance(): { updated: number; considered: number } {

    this.assertWritable('recompute importance');    const result = recomputeImportanceOf(this.store);
    if (result.updated > 0) this.invalidateRecallCache();
    return result;
  }

  /** Previews the capped set of aged, rarely-accessed memories a cleanup cycle would deprecate. */
  agingPreview(options: AgingOptions = {}): AgingPreview {
    return agingPreviewOf(this.store, options);
  }

  /** Soft-deprecates aged, rarely-accessed memories under the per-cycle cap. */
  agingCleanup(options: AgingOptions = {}): AgingCleanupResult {

    this.assertWritable('run aging cleanup');    const result = agingCleanupOf(this.store, options);
    if (result.deprecatedIds.length > 0) this.invalidateRecallCache();
    return result;
  }

  /** One lifecycle cycle: aging deprecation (capped), then TTL pruning of deprecated memories. */
  lifecycleCycle(options: LifecycleOptions = {}): LifecycleResult {

    this.assertWritable('run a lifecycle cycle');    const result = lifecycleCycleOf(this.store, options);
    if (result.deprecatedIds.length > 0 || result.prunedIds.length > 0) this.invalidateRecallCache();
    return result;
  }

  /** Health report: schema, index sync, FTS, integrity, cache - each check ok/warn/error. */
  doctor(): DoctorReport {
    return this.store.doctorReport();
  }

  /** Strict verification: integrity_check plus vec/FTS drift counts. */
  verify(): VerifyReport {
    return this.store.verifyReport();
  }

  /**
   * Rebuilds derivative indexes (vec0 + FTS) from the stored embedding
   * BLOBs and reaps expired cache rows. With `reembedMissing`, active
   * memories that have no stored embedding are embedded and backfilled.
   */
  async repair(options: RepairOptions = {}): Promise<RepairReport> {

    this.assertWritable('repair indexes');    const result = await repairStore(this.engineDeps(), options);
    if (result.reembedded > 0 || result.vecRowsAdded > 0 || result.chunkVecRowsAdded > 0) {
      this.invalidateRecallCache();
    }
    return result;
  }

  /** Deterministic text summary of a room's memories, grouped by type (no LLM). */
  roomSummary(slug: string): RoomSummary {
    return buildRoomSummary(this.store, validateRoomSlug(slug));
  }

  /** Builds the room summary and stores it as a searchable document. Returns the document id. */
  async saveRoomSummaryDocument(slug: string): Promise<string> {

    this.assertWritable('save a room summary document');    return saveRoomSummaryDocument(this.engineDeps(), validateRoomSlug(slug));
  }

  /**
   * Queues a raw conversation turn for deferred extraction (no embedding,
   * no LLM). Identical content in the same session returns the existing
   * observation id. Process later with `extractQueueRun()`.
   */
  capture(input: CaptureTurnInput): string {
    this.assertWritable('capture a turn');
    return captureTurnOf(this.store, input, this.privacyMode, this.captureMaxPending);
  }

  /** Capture-queue counters by status. */
  captureStatus(): CaptureStatus {
    return captureStatusOf(this.store);
  }

  /** Capture sessions with turn counts and time bounds, most recent first. */
  captureSessions(): import('./types.js').CaptureSessionSummary[] {
    return this.store.listCaptureSessions();
  }

  /** Turns of one capture session, oldest first (viewer session timeline). */
  captureSessionTurns(sessionId: string, limit = 200): Observation[] {
    return this.store.listSessionTurns(sessionId, limit);
  }

  /**
   * Extracts queued turns into memories under a budget. Default extractor
   * is offline sentence splitting; pass `extractor` to customize (e.g. an
   * LLM-backed fact extractor). Failures retry until `maxAttempts`.
   */
  async extractQueueRun(options: ExtractQueueOptions = {}): Promise<ExtractQueueResult> {

    this.assertWritable('extract queued turns');    const result = await extractQueueRunOf(this.engineDeps(), options);
    if (result.memoriesCreated > 0) this.invalidateRecallCache();
    return result;
  }

  /**
   * Indexes a skill directory (text files such as SKILL.md) into the
   * document engine under content_type='skill'. Re-indexing replaces the
   * skill's previous documents and records a new content hash.
   */
  async indexSkillDirectory(dirPath: string): Promise<SkillIndexResult> {
    this.assertWritable('index a skill directory');
    return indexSkillDirectoryOf({ store: this.store, provider: this.provider, privacyMode: this.privacyMode }, dirPath);
  }

  /** All indexed skills. */
  listSkills(): SkillRecord[] {
    return listSkillsOf(this.store);
  }

  /** One indexed skill with its file documents, or null when unknown. */
  getSkill(slug: string): SkillDetail | null {
    return getSkillOf(this.store, slug);
  }

  /** Semantic + keyword search restricted to indexed skill files. */
  async searchSkills(query: string, options: { limit?: number } = {}): Promise<DocumentSearchResult[]> {
    return searchSkillsOf({ store: this.store, provider: this.queryMemoProvider(), privacyMode: this.privacyMode }, query, options);
  }

  /** Structural lint over one skill (or all skills): entry file, empties, size, redactions, duplicates. */
  skillLint(slug?: string): import('./types.js').SkillLintIssue[] {
    return lintSkillsOf(this.store, slug);
  }

  /** Skills most similar to a slug (mean chunk vectors) or to free text. */
  async skillSimilar(target: string, options: { limit?: number; threshold?: number } = {}): Promise<import('./types.js').SkillSimilarityResult[]> {
    return similarSkillsOf({ store: this.store, provider: this.provider, privacyMode: this.privacyMode }, target, options);
  }

  /** Append-only skill audit ledger (indexed/approved/used), newest first. */
  skillLedger(slug?: string, limit = 100): import('./types.js').SkillLedgerEntry[] {
    return this.store.listSkillLedger(slug ?? null, limit);
  }

  // ------------------------------------------------------- batch & bulk verbs

  /** Stores many memories after validating every input up front. See `rememberManyOf`. */
  async rememberMany(inputs: RememberInput[], options: RememberManyOptions = {}): Promise<string[]> {
    this.assertWritable('store memories in batch');
    return rememberManyOf(this.engineDeps(), inputs, options);
  }

  /**
   * Rebuilds cosine auto-link edges across the active corpus (one
   * neighbour query per memory). Use after bulk imports made with
   * auto-linking disabled. Returns how many edges were added.
   */
  autoLinkSimilar(): { edgesAdded: number; considered: number } {
    this.assertWritable('rebuild auto-link edges');
    const result = autoLinkSimilarOf(this.engineDeps());
    if (result.edgesAdded > 0) this.invalidateRecallCache();
    return result;
  }

  /** Soft-deletes (or hard-erases) every active memory carrying a tag. */
  forgetByTag(tag: string, options: BulkForgetOptions = {}): BulkForgetResult {
    this.assertWritable('forget memories by tag');
    return forgetByTagOf(this.bulkDeps(), tag, options);
  }

  /** Deprecates aged, rarely-accessed memories (same candidate rules as aging). */
  forgetCold(options: AgingOptions & BulkForgetOptions = {}): BulkForgetResult {
    this.assertWritable('forget cold memories');
    const result = forgetColdOf(this.bulkDeps(), options);
    if (result.forgotten > 0) this.invalidateRecallCache();
    return result;
  }

  /** Soft-deletes (or hard-erases) every active memory. */
  forgetAll(options: BulkForgetOptions = {}): BulkForgetResult {
    this.assertWritable('forget all memories');
    return forgetAllOf(this.bulkDeps(), options);
  }

  /** All contradiction pairs currently linked, with both memories resolved. */
  contradictions(): ContradictionPairInfo[] {
    return contradictionsOf(this.store);
  }

  /** Removes both directions of a contradiction link. */
  undoContradiction(aId: string, bId: string): boolean {
    this.assertWritable('undo a contradiction');
    return undoContradictionOf(this.bulkDeps(), aId, bId);
  }

  /** Removes a supersedes link and restores the superseded memory. */
  undoSupersede(oldId: string, newId: string): boolean {
    this.assertWritable('undo a supersession');
    return undoSupersedeOf(this.bulkDeps(), oldId, newId);
  }

  /** Adjusts importance by a small delta (helpful +0.1, unhelpful -0.1 by default). */
  async feedback(id: string, helpful: boolean, delta = 0.1): Promise<number | null> {
    this.assertWritable('record feedback');
    return feedbackOf(this.bulkDeps(), id, helpful, delta);
  }

  async feedbackHelpful(id: string, delta = 0.1): Promise<number | null> {
    return this.feedback(id, true, delta);
  }

  async feedbackUnhelpful(id: string, delta = 0.1): Promise<number | null> {
    return this.feedback(id, false, delta);
  }

  // ------------------------------------------------------------ unified recall

  /** Fused recall across memories and document chunks (see `executeUnifiedRecall`). */
  async recallUnified(options: UnifiedRecallOptions): Promise<UnifiedSearchResult[]> {
    const results = await executeUnifiedRecall(this.recallDeps(), options);
    const memoryHits = results.filter((r) => r.memory !== undefined) as Array<UnifiedSearchResult & { memory: Memory }>;
    this.attachRooms(memoryHits);
    return results;
  }

  // --------------------------------------------------------- document hierarchy

  /** Creates/replaces a document directly from text. Returns the document id. */
  async upsertDocument(input: UpsertDocumentInput): Promise<string> {
    this.assertWritable('upsert a document');
    return upsertTextDocument(this.store, this.provider, input, this.privacyMode);
  }

  /** Direct children of a document (roots when parentId is null/omitted). */
  listDocumentChildren(parentId: string | null = null, options: { limit?: number; offset?: number } = {}): import('./types.js').DocumentRecord[] {
    return listDocumentChildrenOf(this.store, parentId, options);
  }

  /** Ancestor chain from the root down to (and including) the document itself. */
  documentBreadcrumbs(id: string): import('./types.js').DocumentRecord[] {
    return documentBreadcrumbsOf(this.store, id);
  }

  /** All descendants of a document in breadth-first order (excluding itself). */
  documentDescendants(id: string): import('./types.js').DocumentRecord[] {
    return documentDescendantsOf(this.store, id);
  }

  /** Reparents a document, enforcing existence, acyclicity, and the depth budget (10). */
  moveDocument(id: string, newParentId: string | null, sortOrder = 0): boolean {
    this.assertWritable('move a document');
    return moveDocumentOf(this.store, id, newParentId, sortOrder);
  }

  /** Documents most similar to a target document (by id) or to free text, using mean chunk vectors. */
  async documentSimilar(target: string, options: { limit?: number; threshold?: number } = {}): Promise<DocumentSimilarityResult[]> {
    return documentSimilarOf(this.store, this.queryMemoProvider(), target, options);
  }

  /** Pairs of documents whose mean vectors are near-duplicates (default cosine = 0.92). */
  documentDuplicates(options: { limit?: number; threshold?: number } = {}): DocumentDuplicatePair[] {
    return documentDuplicatesOf(this.store, options);
  }

  /** Increments a skill's usage counter. Returns false for unknown skills. */
  recordSkillUsage(slug: string): boolean {
    this.assertWritable('record skill usage');
    const updated = this.store.recordSkillUsage(slug);
    if (updated) this.store.appendSkillLedger(slug, 'used', {});
    return updated;
  }

  /** Marks a skill approved/unapproved. Returns false for unknown skills. */
  approveSkill(slug: string, approved = true): boolean {
    this.assertWritable('approve a skill');
    const updated = this.store.setSkillApproved(slug, approved);
    if (updated) this.store.appendSkillLedger(slug, approved ? 'approved' : 'unapproved', {});
    return updated;
  }

  // ------------------------------------------------------------- export/import

  exportJSONL(options: { withEmbeddings?: boolean } = {}): string {
    return exportMemoriesJSONL(this.portabilityDeps(), options);
  }

  /**
   * Streaming JSONL export: yields one line at a time from a batched
   * scan; peak memory stays bounded by `batchSize` (default 500).
   */
  async *exportJSONLStream(
    options: { withEmbeddings?: boolean; batchSize?: number } = {},
  ): AsyncGenerator<string> {
    yield* exportMemoriesJSONLStream(this.portabilityDeps(), options);
  }

  /** Streaming JSONL import from any sync/async line iterable (see portability layer). */
  async importJSONLStream(
    lines: Iterable<string> | AsyncIterable<string>,
    options: import('./types.js').ImportJsonlOptions = {},
  ): Promise<ImportResult> {
    this.assertWritable('import memories');
    const result = await importMemoriesJSONLStream(this.portabilityDeps(), lines, options);
    if (result.imported > 0) this.invalidateRecallCache();
    return result;
  }

  async importJSONL(text: string, options: import('./types.js').ImportJsonlOptions = {}): Promise<ImportResult> {
    this.assertWritable('import memories');
    const result = await importMemoriesJSONL(this.portabilityDeps(), text, options);
    if (result.imported > 0) this.invalidateRecallCache();
    return result;
  }

  /**
   * Extracts atomic facts from free text and stores each as a memory.
   * Text is split into scenes (paragraph groups up to `chunkChars`),
   * the extractor (offline sentence splitting by default, or an
   * LLM-backed function) turns scenes into facts, and each fact goes
   * through the normal `remember` path (privacy, dedup, auto-link).
   */
  async extractAndRemember(
    text: string,
    options: {
      extractor?: (texts: string[]) => Promise<string[]>;
      room?: string;
      author?: string;
      source?: string;
      sourceType?: SourceType;
      deferEmbed?: boolean;
      autoLink?: boolean;
      chunkChars?: number;
    } = {},
  ): Promise<{ memoriesCreated: number; memoryIds: string[] }> {
    this.assertWritable('extract facts into memories');
    const chunkChars = options.chunkChars ?? 4000;
    if (!Number.isSafeInteger(chunkChars) || chunkChars < 100) throw new RangeError('chunkChars must be an integer >= 100');
    const scenes: string[] = [];
    let current = '';
    for (const paragraph of text.split(/\n\s*\n/)) {
      const piece = paragraph.trim();
      if (!piece) continue;
      if (current && current.length + 1 + piece.length > chunkChars) {
        scenes.push(current);
        current = piece.length > chunkChars ? piece.slice(0, chunkChars) : piece;
      } else {
        current = current ? `${current}\n${piece}` : piece;
      }
    }
    if (current) scenes.push(current);
    const facts = options.extractor
      ? await options.extractor(scenes)
      : scenes.flatMap((s) => offlineExtract(s));
    const memoryIds: string[] = [];
    for (const fact of facts) {
      const trimmed = fact.trim();
      if (!trimmed) continue;
      const id = await this.remember({
        content: trimmed,
        room: options.room,
        author: options.author,
        source: options.source,
        sourceType: options.sourceType,
        deferEmbed: options.deferEmbed,
        autoLink: options.autoLink,
      });
      if (!memoryIds.includes(id)) memoryIds.push(id);
    }
    return { memoriesCreated: memoryIds.length, memoryIds };
  }

  /**
   * Embeds memories stored without embeddings (deferred import),
   * oldest first, up to `limit` rows. Returns how many were embedded in
   * this call and how many remain pending.
   */
  async embedPending(limit = 100): Promise<EmbedPendingResult> {
    this.assertWritable('embed pending memories');
    const bounded = Math.max(1, Math.min(10000, Math.floor(limit) || 100));
    const rows = this.store.fetchPendingEmbeddings(bounded);
    if (rows.length === 0) return { embedded: 0, remaining: 0 };
    const embeddings = await this.provider.embedTexts(
      rows.map((r) => r.content),
      'passage',
    );
    rows.forEach((row, i) => {
      const memory = this.store.getMemory(row.id);
      if (!memory) return;
      const metadata = { ...memory.metadata };
      delete metadata.deferredEmbedding;
      this.store.updateMemory(row.id, { embedding: embeddings[i], metadata });
      this.store.appendTimeline(row.id, 'embedded', {});
    });
    this.invalidateRecallCache();
    return { embedded: rows.length, remaining: this.store.countPendingEmbeddings() };
  }

  /**
   * Batch-imports a directory tree: `.md`/`.pdf`/`.docx`/`.xlsx` become
   * documents, `.txt` is split into sentences and stored as memories,
   * `.jsonl` goes through the JSONL importer. See `ImportDirectoryOptions`.
   */
  async importDirectory(dirPath: string, options: ImportDirectoryOptions = {}): Promise<ImportDirectoryResult> {
    this.assertWritable('import a directory');
    const result = await importDirectoryOf(this, dirPath, options);
    if (result.memoriesCreated > 0 || result.documents > 0) this.invalidateRecallCache();
    return result;
  }

  /**
   * Tamper-evidence report for one memory: stored provenance hash vs the
   * hash recomputed from current fields, wikilinks, timeline, edges, and
   * rooms. Returns null when the id is unknown.
   */
  provenance(id: string): ProvenanceReport | null {
    const memory = this.store.getMemory(id);
    if (!memory) return null;
    const expectedSourceHash = sourceHashFor({
      content: memory.content,
      author: memory.author,
      authorType: memory.authorType,
      source: memory.source,
      sourceType: memory.sourceType,
      createdAt: memory.createdAt,
      memoryType: memory.memoryType,
    });
    const storedRefs = memory.metadata.wikilinks;
    const wikilinks: WikilinkRef[] = Array.isArray(storedRefs)
      ? (storedRefs as WikilinkRef[])
      : this.resolveWikilinks(memory.content);
    const timelineEvents = [...this.timeline(id, 1000)].sort((a, b) => a.id - b.id);
    let prevHash: string | null = null;
    let timelineHashChainValid = true;
    for (const ev of timelineEvents) {
      const expected = timelineChainHash(prevHash, ev.memoryId, ev.type, JSON.stringify(ev.metadata), ev.createdAt);
      if (ev.chainHash != null && ev.chainHash !== expected) {
        timelineHashChainValid = false;
        break;
      }
      prevHash = ev.chainHash ?? null;
    }
    return {
      memory,
      sourceHash: memory.sourceHash,
      expectedSourceHash,
      hashMatches: memory.sourceHash !== null && memory.sourceHash === expectedSourceHash,
      wikilinks,
      timelineHashChainValid,
      timeline: timelineEvents,
      edges: this.edgesFor(id),
      rooms: this.store.roomsForMemory(id),
    };
  }

  exportAll(): FullExport {
    return buildFullExport(this.portabilityDeps());
  }

  async importAll(bundle: FullExport): Promise<FullImportResult> {

    this.assertWritable('import a bundle');    const result = await applyFullImport(this.portabilityDeps(), bundle);
    if (result.imported > 0) this.invalidateRecallCache();
    return result;
  }

  private syncDeps(): SyncDeps {
    return {
      store: this.store,
      provider: this.provider,
      remember: (input) => this.remember(input),
      update: (id, patch) => this.update(id, patch),
      forget: (id, options) => this.forget(id, options),
      restore: (id) => this.restore(id),
    };
  }

  /** Current sync watermark: the highest timeline seq assigned so far. */
  syncWatermark(): number {
    return this.store.maxTimelineSeq();
  }

  /**
   * Exports the change set since a timeline watermark (see
   * `docs/sync-multi-tenancy-registry.md`). Pass `untilSeq` from the
   * previous delta as the next `sinceSeq`; `syncWatermark()` starts a
   * fresh subscription at the current head.
   */
  exportDelta(options: { sinceSeq?: number; withEmbeddings?: boolean; eventLimit?: number } = {}): import('./types.js').SyncDelta {
    return buildSyncDelta(this.syncDeps(), options);
  }

  /**
   * Applies a sync delta idempotently. Divergent rows follow
   * `options.onConflict` (default last-write-wins on `updatedAt`); see
   * `src/core/sync.ts` for the exact semantics.
   */
  async importDelta(
    delta: import('./types.js').SyncDelta,
    options: import('./types.js').SyncImportOptions = {},
  ): Promise<import('./types.js').SyncImportResult> {
    this.assertWritable('import a sync delta');
    const result = await applySyncDelta(this.syncDeps(), delta, options);
    if (result.applied > 0 || result.updated > 0 || result.deleted > 0) this.invalidateRecallCache();
    return result;
  }

  /** Pushes changes since the persisted watermark through a transport (see `core/sync.ts`). */
  async syncPushOnce(
    transport: SyncTransport,
    watermarkStore: SyncWatermarkStore,
    options: SyncRunOptions = {},
  ): Promise<import('./sync.js').SyncPushResult> {
    this.assertWritable('push a sync delta');
    const result = await syncPushOnce(this.syncDeps(), transport, watermarkStore, options);
    return result;
  }

  /** Receives and applies pending deltas through a transport. */
  async syncPullOnce(
    transport: SyncTransport,
    watermarkStore: SyncWatermarkStore,
    options: SyncRunOptions = {},
  ): Promise<import('./sync.js').SyncPullResult> {
    this.assertWritable('pull sync deltas');
    const result = await syncPullOnce(this.syncDeps(), transport, watermarkStore, options);
    const pulled = result.pulled;
    if (pulled && (pulled.applied > 0 || pulled.updated > 0 || pulled.deleted > 0)) this.invalidateRecallCache();
    return result;
  }

  /** One push + pull cycle through a transport. */
  async syncOnce(
    transport: SyncTransport,
    watermarkStore: SyncWatermarkStore,
    options: SyncRunOptions = {},
  ): Promise<import('./sync.js').SyncOnceResult> {
    this.assertWritable('run a sync cycle');
    const result = await syncOnce(this.syncDeps(), transport, watermarkStore, options);
    const pulled = result.pulled;
    if (pulled && (pulled.applied > 0 || pulled.updated > 0 || pulled.deleted > 0)) this.invalidateRecallCache();
    return result;
  }

  /** Starts an interval sync loop against this engine; returns the stop function. */
  startSync(
    transport: SyncTransport,
    options: SyncSchedulerOptions & SyncRunOptions,
  ): () => void {
    this.assertWritable('start sync');
    const { intervalMs, watermarkStore, onError, onResult, runImmediately } = options;
    return startSyncScheduler(this.syncDeps(), transport, { intervalMs, watermarkStore, onError, onResult, runImmediately });
  }


  /** Semantic-cache lookup by query similarity within a distance threshold. */
  async getSemanticCache(queryText: string, threshold = 0.05): Promise<string | null> {
    const queryEmbedding = await this.embedQueryText(queryText);
    return this.store.getCache(queryEmbedding, threshold);
  }

  async setSemanticCache(queryText: string, responseText: string, ttlSeconds = 3600): Promise<void> {

    this.assertWritable('write the semantic cache');    const queryEmbedding = await this.embedQueryText(queryText);
    this.store.setCache(queryText, responseText, queryEmbedding, ttlSeconds);
  }

  clearCache(): void {

    this.assertWritable('clear the semantic cache');    this.store.clearCache();
  }

  /** Clears memories, vectors, tags, edges, and room links (rooms, documents, timeline, and tombstones are kept). */
  clear(): void {

    this.assertWritable('clear memories');    this.invalidateRecallCache();
    this.store.clear();
  }

  /**
   * Idempotent: safe to call more than once. Closes the store and,
   * unless `{ disposeProvider: false }` is passed, releases the
   * embedding provider's native resources (ONNX sessions, GPU buffers,
   * thread pools) when this was the last live engine sharing that
   * provider instance. Engines that share one provider across many
   * short-lived instances (benchmark harnesses creating an engine per
   * sample) should pass `{ disposeProvider: false }` per engine and
   * call `provider.dispose()` once when done — otherwise the model
   * reloads on every engine. Disposal is fire-and-forget because
   * `close()` is synchronous; local providers reload lazily if the
   * same instance is reused afterwards.
   */
  close(options: { disposeProvider?: boolean } = {}): void {
    if (this.closedFlag) return;
    this.closedFlag = true;
    this.store.close();
    this.embeddingCache?.close();
    if (options.disposeProvider === false) return;
    const remaining = Math.max(0, (providerRefCounts.get(this.rootProvider) ?? 1) - 1);
    providerRefCounts.set(this.rootProvider, remaining);
    if (remaining > 0) return;
    try {
      const disposed = this.provider.dispose?.();
      if (disposed) void Promise.resolve(disposed).catch(() => {});
    } catch {
      /* provider disposal is best-effort */
    }
  }

  isVectorExtensionLoaded(): boolean {
    return this.store.getIsVectorExtensionLoaded();
  }
}
