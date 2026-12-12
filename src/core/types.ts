/**
 * Core domain types for the memory engine.
 *
 * A `Memory` carries typed columns (type, tags, importance, pin, author,
 * source, lifecycle counters) next to free-form JSON metadata - the typed
 * fields are what ranking and filtering operate on; metadata stays the
 * caller's escape hatch for arbitrary key/value data.
 */

/** Fixed memory-type taxonomy. Inferred from content when not given explicitly. */
export type MemoryType =
  | 'fact'
  | 'procedure'
  | 'preference'
  | 'decision'
  | 'context'
  | 'note'
  | 'insight'
  | 'reference'
  | 'event';

/** Where a memory came from. */
export type SourceType = 'user' | 'url' | 'file' | 'import' | 'derived' | 'system' | 'unknown';

/** Whether a human or an agent authored the memory. */
export type AuthorType = 'human' | 'agent';

/** Provenance trust tier derived from `trustScore` (see `trustScoreFor`). */
export type TrustTier = 'high' | 'medium' | 'low';

/**
 * ANN index vector quantization: `i8` (default, balanced), `f16`
 * (half-float, higher fidelity/larger), `b1` (binary 1-bit, smallest
 * index, lowest candidate fidelity — rescoring keeps distances exact).
 */
export type AnnQuantization = 'i8' | 'f16' | 'b1';

/** Recall ranking strategy. `fusion` (the default) fuses vector and hybrid rankings. */
export type RecallStrategy = 'fusion' | 'vector' | 'fts5' | 'hybrid' | 'graph' | 'auto';

/**
 * Optional post-ranking hook: receives the query and the already-ranked
 * top hits (`limit + offset` of them) and returns them in the preferred
 * order. Implementations may drop hits, but may not invent ids — unknown
 * or duplicate ids are ignored, and hits omitted by the reranker keep
 * their relative order at the end of the list.
 */
export type RecallReranker = (
  query: string | Buffer | Uint8Array,
  hits: QueryResult[],
) => Promise<QueryResult[]> | QueryResult[];

/** What to do when secret-looking content is written: mask it, refuse it, or allow it. */
export type PrivacyMode = 'mask' | 'strict' | 'off';

/** A stored memory. `embedding` is only populated on internal reads. */
export interface Memory {
  id: string;
  content: string;
  metadata: Record<string, unknown>;
  tags: string[];
  createdAt: number;
  updatedAt: number;
  memoryType: MemoryType;
  /** Composite importance in [0, 1]; feeds the salience boost. */
  importance: number;
  pinned: boolean;
  author: string | null;
  authorType: AuthorType;
  source: string | null;
  sourceType: SourceType;
  slug: string | null;
  /** Explicit `get` fetches. */
  accessCount: number;
  /** Recall/search hits (weighted at half an explicit access in salience). */
  recallCount: number;
  lastAccessedAt: number | null;
  /** Soft-delete timestamp; null while the memory is active. */
  deprecatedAt: number | null;
  validFrom: number | null;
  validUntil: number | null;
  /** Named entities the memory mentions (first-class, filterable). */
  entities: string[];
  /** Optional single category label (first-class, filterable). */
  category: string | null;
  /** Provenance trust score in [0, 1], assigned at write time from source/author. */
  trustScore: number;
  /** Trust tier label derived from `trustScore`. */
  trustTier: TrustTier;
  /** SHA-256 over the canonical provenance payload; tamper-evident, see `provenance()`. */
  sourceHash: string | null;
  /** Lifecycle tier label from access signal (hot/warm/cold); populated on store reads. */
  tier?: 'hot' | 'warm' | 'cold';
  embedding?: number[];
}

/** One resolved `[[wikilink]]` reference from a memory to a document. */
export interface WikilinkRef {
  /** Raw target text inside `[[...]]`. */
  target: string;
  /** Resolved document id, or null when no document matched. */
  documentId: string | null;
  /** Resolved document title, when matched. */
  title: string | null;
}

/** Document excerpt attached to a recall hit when `enrich: true` resolves its wikilinks. */
export interface EnrichedDocumentRef {
  documentId: string;
  title: string;
  excerpt: string;
}

/** Per-stage ranking breakdown for one hit, populated when `explain: true` is requested. */
export interface RecallExplanation {
  strategy: RecallStrategy;
  /** Score before salience/recency boosts (includes the graph contribution for the graph strategy). */
  baseScore: number;
  vectorContribution: number;
  lexicalContribution: number;
  hybridContribution: number;
  graphContribution: number;
  salienceBoost: number;
  recencyBoost: number;
  /** Additive Jaccard rerank contribution when `jaccardWeight` is set. */
  jaccardBoost?: number;
  finalScore: number;
  vecRank?: number;
  lexRank?: number;
  hybridRank?: number;
  similarity?: number;
}

/** One ranked recall/search hit. `score` is strategy-dependent; `similarity` is raw vector cosine similarity when available. */
export interface QueryResult {
  memory: Memory;
  distance: number;
  score?: number;
  similarity?: number;
  explain?: RecallExplanation;
  /** Room slugs this memory is filed in (populated on recall/search hits). */
  rooms?: string[];
  /** Documents linked from the hit memory via `[[wikilinks]]`; only with `recall({ enrich: true })`. */
  enrichedDocuments?: EnrichedDocumentRef[];
}

/** Alias matching the reference vocabulary. */
export type RecallResult = QueryResult;

/** One row to persist through the store's memory upsert. */
export interface MemoryInsert {
  id: string;
  content: string;
  /** Null for deferred-embed rows (embedded later by `embedPending()`). */
  embedding: number[] | null;
  metadata: Record<string, unknown>;
  entities?: string[];
  category?: string | null;
  trustScore?: number;
  sourceHash?: string | null;
  tags?: string[];
  memoryType?: MemoryType;
  importance?: number;
  pinned?: boolean;
  author?: string | null;
  authorType?: AuthorType;
  source?: string | null;
  sourceType?: SourceType;
  slug?: string | null;
  validFrom?: number | null;
  validUntil?: number | null;
  createdAt?: number;
  updatedAt?: number;
}

/** Embedding backend contract. Implementations: local (transformers.js) or OpenAI-compatible HTTP. */
export interface EmbeddingProvider {
  readonly dimensions: number;
  embedText(text: string, context?: 'query' | 'passage'): Promise<number[]>;
  embedTexts(texts: string[], context?: 'query' | 'passage'): Promise<number[][]>;
  embedImage(image: string | Buffer | Uint8Array): Promise<number[]>;
  /**
   * Stable identity of the embedding space (model + dimensions), used as
   * the persistent embedding-cache namespace. Never include credentials.
   * Defaults to the constructor name + dimensions when unset.
   */
  readonly identity?: string;
  /**
   * Maximum input tokens the model accepts (optional). When set, document
   * chunk sizes are capped at ~4 chars/token so embedded chunks are not
   * silently truncated by the model tokenizer.
   */
  readonly maxSeqLen?: number;
  /**
   * Releases native resources held by the provider (ONNX sessions, GPU
   * buffers, thread pools). Optional: providers without native state
   * omit it. `RMemory.close()` invokes it; standalone users should call
   * it when discarding a provider. Local providers reload lazily on
   * the next embed after disposal, so disposing a provider that is
   * shared with another engine is safe (it simply reloads).
   */
  dispose?: () => Promise<void> | void;
}

export interface PrivacyConfig {
  mode?: PrivacyMode;
}

export interface RecallSettings {
  /** Weight of the salience boost in [0, 1] (default 0.1; 0 disables). */
  salienceWeight?: number;
  /** Weight of the recency boost in [0, 1] (default 0.1; 0 disables). */
  recencyWeight?: number;
}

export interface RecallCacheConfig {
  /** Enable the in-memory recall candidate cache (default: true). */
  enabled?: boolean;
  /** Max cached candidate sets before LRU eviction (default: 256). */
  maxEntries?: number;
  /** Candidate-set TTL in milliseconds (default: 300000). */
  ttlMs?: number;
}

export interface RecallCacheStats {
  hits: number;
  misses: number;
  size: number;
  maxEntries: number;
  ttlMs: number;
  enabled: boolean;
}

export interface RMemoryConfig {
  dbPath: string;
  collectionName?: string;
  embeddingProvider: EmbeddingProvider;
  privacy?: PrivacyMode | PrivacyConfig;
  recall?: RecallSettings;
  /** In-memory recall candidate cache settings. */
  recallCache?: RecallCacheConfig;
  /**
   * Path of the persistent embedding cache database. When set, every
   * embedding call is memoized on disk (keyed by provider identity), so
   * repeated texts across processes are never re-embedded.
   */
  embeddingCachePath?: string;
  /**
   * Graceful embed degradation: `true` wraps the provider with a
   * deterministic hash fallback (same dimensions) so a failing local
   * model degrades instead of failing writes/queries; or pass an
   * explicit fallback provider (dimensions must match).
   */
  embeddingFallback?: boolean | EmbeddingProvider;
  /** Bounds for the persistent embedding cache (oldest-first eviction + TTL). */
  embeddingCache?: { maxEntries?: number; ttlMs?: number };
  /**
   * Open the database read-only: reads work, write verbs throw
   * `ReadOnlyError`. Requires an existing database file.
   */
  readOnly?: boolean;
  /**
   * Enable the HNSW approximate vector index (usearch) for recall and
   * auto-link neighbour search. Results are rescored exactly; candidate
   * generation is approximate. Falls back to exact search when the
   * native module is unavailable. Default: false (exact).
   */
  ann?: boolean | 'auto';
  /** Row threshold for `ann: 'auto'` (default: 2000 embedded memories). */
  annAutoThreshold?: number;
  /** ANN vector quantization (default: `i8`). Ignored when ANN is off. */
  annQuantization?: AnnQuantization;
  /** Owner-only (0600) permissions on database/sidecar files, best-effort (default: true). */
  secureFilePermissions?: boolean;
  /**
   * Require room ids in `category:title` form on create/rename/first
   * write (default: false — plain slugs and category:title both pass).
   */
  requireRoomCategoryTitle?: boolean;
  /**
   * Capture-queue backpressure: when set, `capture()` throws once
   * pending+extracting observations reach this cap (duplicate turns are
   * exempt — they do not grow the queue). Undefined = unlimited.
   */
  captureMaxPending?: number;
  /**
   * Refuse/store-as-duplicate near-identical writes: when the closest
   * existing memory has cosine >= `dedupeThreshold`, `remember` returns
   * the existing id instead of inserting (pinned memories are never
   * treated as duplicates). Default false (verbatim-hash dedup only).
   */
  dedupeOnInsert?: boolean;
  /** Cosine threshold for `dedupeOnInsert` (default: 0.95). */
  dedupeThreshold?: number;
}

/** Input for `remember()`. Omitted fields get typed defaults (type is inferred). */
export interface RememberInput {
  id?: string;
  /**
   * Memory text, or a structured JSON value (plain object/array) stored
   * as its JSON serialization with `metadata._contentType = 'json'`.
   */
  content: string | Record<string, unknown> | unknown[];
  image?: string | Buffer | Uint8Array;
  /** Pre-computed embedding; bypasses the provider (image is then ignored). */
  embedding?: number[];
  tags?: string[];
  metadata?: Record<string, unknown>;
  memoryType?: MemoryType;
  /** Alias for `memoryType`. */
  type?: MemoryType;
  importance?: number;
  pinned?: boolean;
  author?: string;
  authorType?: AuthorType;
  source?: string;
  sourceType?: SourceType;
  slug?: string;
  /** Room slug to file the memory into (the room is created on first use). */
  room?: string;
  validFrom?: number | null;
  validUntil?: number | null;
  /** Named entities this memory mentions (stored first-class; filterable via recall `entities`). */
  entities?: string[];
  /** Single category label (stored first-class; filterable via recall `category`). */
  category?: string;
  /**
   * Store without embedding now; fill it later with `embedPending()`.
   * The memory is immediately keyword-searchable but has no vector leg
   * (and does not auto-link) until embedded.
   */
  deferEmbed?: boolean;
  /** Backfill/import support: explicit creation time in epoch ms. */
  createdAt?: number;
  /**
   * Cosine auto-linking against the existing corpus (default: true).
   * Set false for bulk imports where the per-write neighbour scan would
   * dominate; rebuild links later with `autoLinkSimilar()`.
   */
  autoLink?: boolean;
}

export interface RememberManyOptions {
  /**
   * Auto-link strategy for the batch:
   * - `'batch'` (default): link only within the batch (pairwise cosine)
   * - `'full'`: per-item corpus neighbour scan (same as single `remember`)
   * - `false`: no auto-linking (fastest; rebuild later with `autoLinkSimilar()`)
   */
  autoLink?: boolean | 'batch' | 'full';
}

/** Options for `recall()`. */
export interface RecallOptions {
  query: string | Buffer | Uint8Array;
  limit?: number;
  /**
   * `'auto'` = adaptive: both legs run; `fusion` is used only on mutual
   * top-1/top-5 agreement between the legs, otherwise the lexical leg
   * is treated as noise and the `vector` ranking is used. Image queries
   * resolve to `vector`. The effective strategy is what `explain`
   * reports per hit.
   */
  strategy?: RecallStrategy;
  /** Restrict to memories filed in this room. */
  room?: string;
  /** ANY-match tag filter: a hit needs at least one listed tag. */
  tags?: string[];
  type?: MemoryType;
  /** Alias for `type`. */
  memoryType?: MemoryType;
  /** Metadata equality filter (AND of json_extract comparisons). */
  filter?: Record<string, unknown>;
  /** Drop hits whose final score is below this floor. */
  minScore?: number;
  /** Keep only hits whose vector similarity is at least `strictMinScore` (default 0.5). */
  strict?: boolean;
  strictMinScore?: number;
  /**
   * Generate vector candidates from the int8-quantized shadow index and
   * rescore them with exact float32 cosine (approximate candidate
   * generation; returned distances are exact). Default false = exact
   * vec0 search. Falls back to exact search when no quantized index is
   * available. Recall@k vs exact is measured in
   * `tests/quantized-recall.test.ts` and `docs/scaling.md`.
   */
  quantized?: boolean;
  /** Candidate pool size before rescoring in quantized mode (default: max(limit*8, 256) at the store layer). */
  quantizedCandidates?: number;
  /**
   * Cooperative time budget for this recall (ms, finite > 0). Legs that
   * have not started by the deadline are skipped (the embedding provider
   * call itself cannot be cancelled); whatever candidates were gathered
   * are still ranked and returned. Deadline-truncated candidate sets are
   * cached separately from untruncated ones.
   */
  deadlineMs?: number;
  /** Point-in-time recall: memories as they existed at this epoch-ms instant. */
  at?: number;
  /** Creation-time window (epoch ms, inclusive). */
  after?: number;
  before?: number;
  /** Salience boost override: number weight, true = configured weight, false = off. */
  salience?: boolean | number;
  /** Recency boost override, same encoding as `salience`. */
  recency?: boolean | number;
  /**
   * Legacy per-hour decay constant. Maps onto the recency boost weight
   * (clamped to [0, 1]); kept so older call sites keep their intent.
   */
  decayFactor?: number;
  excludeIds?: string[];
  /** Attach a per-stage `explain` breakdown to every hit. */
  explain?: boolean;
  /**
   * Graph expansion: after ranking, BFS from the top hits over typed
   * edges up to this many hops (0–3, default 0 = off). Expanded hits get
   * the parent score scaled by 0.75 per hop and compete for the final `limit`.
   */
  relatedDepth?: number;
  /** Restrict graph expansion to this edge relation (default: all relations). */
  relatedRelation?: EdgeRelation;
  /** Skip this many ranked hits before taking `limit` (pagination). */
  offset?: number;
  /**
   * Character-budget packing: greedily keep hits in rank order while
   * their combined content length fits `budgetChars` (the top hit is
   * always kept). Designed for prompt-context assembly.
   */
  pack?: boolean;
  /** Character budget for `pack: true` (default: 4000). */
  budgetChars?: number;
  /** Keep only hits whose provenance trust score is at least this floor [0, 1]. */
  minTrust?: number;
  /** ANY-match entity filter: a hit must mention at least one listed entity. */
  entities?: string[];
  /** Exact category filter. */
  category?: string;
  /**
   * Attach documents linked from each hit via `[[doc-slug]]` wikilinks
   * (`enrichedDocuments` on the hit: title + excerpt of the first chunk).
   */
  enrich?: boolean;
  /**
   * Additive Jaccard rerank: score += weight * jaccard(queryTokens,
   * contentTokens). Text queries only. Default 0 (off).
   */
  jaccardWeight?: number;
  /**
   * Maximal-marginal-relevance diversification over the candidate pool:
   * 0 = pure relevance (default), 1 = maximal diversity. Values in
   * (0, 1) trade relevance against redundancy with already-selected
   * hits (cosine over stored embeddings).
   */
  mmrLambda?: number;
  /**
   * Optional reranker hook applied to the ranked top hits before
   * pagination/packing (see {@link RecallReranker}). Runs after graph
   * expansion, so related hits are included in the pool it sees.
   */
  rerank?: RecallReranker;
}

export type UnifiedSearchType = 'all' | 'memory' | 'doc';

/** One hit from a unified memory+document recall. */
export interface UnifiedSearchResult {
  kind: 'memory' | 'document';
  score: number;
  distance: number;
  similarity?: number;
  memory?: Memory;
  /** Room slugs for memory-kind hits (populated like QueryResult.rooms). */
  rooms?: string[];
  document?: DocumentRecord;
  chunk?: DocumentChunk;
  parentContent?: string | null;
  explain?: RecallExplanation;
}

export interface UnifiedRecallOptions {
  query: string;
  limit?: number;
  offset?: number;
  /** Cooperative time budget (ms) forwarded to the memory recall leg. */
  deadlineMs?: number;
  strategy?: RecallStrategy;
  searchType?: UnifiedSearchType;
  room?: string;
  tags?: string[];
  type?: MemoryType;
  memoryType?: MemoryType;
  filter?: Record<string, unknown>;
  explain?: boolean;
  pack?: boolean;
  budgetChars?: number;
  relatedDepth?: number;
  relatedRelation?: EdgeRelation;
  /** Memory-leg options forwarded to `executeRecall` (document leg unaffected). */
  mmrLambda?: number;
  jaccardWeight?: number;
  minTrust?: number;
  entities?: string[];
  category?: string;
  enrich?: boolean;
  excludeIds?: string[];
  at?: number;
  after?: number;
  before?: number;
  strict?: boolean;
  strictMinScore?: number;
  minScore?: number;
  salience?: boolean | number;
  recency?: boolean | number;
  decayFactor?: number;
  quantized?: boolean;
  quantizedCandidates?: number;
}

export interface BulkForgetOptions {
  reason?: string;
  hard?: boolean;
}

export interface BulkForgetResult {
  forgotten: number;
  ids: string[];
}

export interface ContradictionPairInfo {
  aId: string;
  bId: string;
  a: Memory | null;
  b: Memory | null;
}

export interface DocumentSimilarityResult {
  document: DocumentRecord;
  similarity: number;
}

export interface DocumentDuplicatePair {
  aId: string;
  bId: string;
  a: DocumentRecord;
  b: DocumentRecord;
  similarity: number;
}

export interface UpsertDocumentInput {
  id?: string;
  title: string;
  content: string;
  parentId?: string | null;
  sortOrder?: number;
  metadata?: Record<string, unknown>;
  contentType?: string;
}

/** Options for the keyword-only `search()`. */
export interface SearchOptions {
  limit?: number;
  room?: string;
  tags?: string[];
  type?: MemoryType;
  memoryType?: MemoryType;
  filter?: Record<string, unknown>;
  at?: number;
  after?: number;
  before?: number;
  excludeIds?: string[];
  /** Attach a per-stage `explain` breakdown to every hit. */
  explain?: boolean;
}

/** Partial update payload for `update()`. Only provided fields change. */
export interface UpdateInput {
  content?: string | Record<string, unknown> | unknown[];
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
  validFrom?: number | null;
  validUntil?: number | null;
  entities?: string[];
  category?: string | null;
}

export interface ForgetOptions {
  /** Reason recorded on the timeline; `"wrong"` also tombstones the value. */
  reason?: string;
  /** Erase the row entirely instead of soft-deleting (default). */
  hard?: boolean;
}

/** Tamper-evidence report for one memory (`provenance()`). */
export interface ProvenanceReport {
  memory: Memory;
  /** Stored SHA-256 over the canonical provenance payload. */
  sourceHash: string | null;
  /** Recomputed hash from the currently stored fields. */
  expectedSourceHash: string | null;
  /** True when stored and recomputed hashes agree (null hashes count as unverifiable). */
  hashMatches: boolean;
  /** Wikilink references parsed/resolved from the memory content. */
  wikilinks: WikilinkRef[];
  /** True when every non-null timeline hash-chain link recomputes correctly, oldest first. */
  timelineHashChainValid: boolean;
  /** Audit-trail events for the memory, oldest first. */
  timeline: TimelineEvent[];
  /** Typed graph edges touching the memory. */
  edges: MemoryEdge[];
  /** Rooms the memory is filed in. */
  rooms: string[];
}

/** Options for `importDirectory()`. */
export interface ImportDirectoryOptions {
  /** Recurse into subdirectories (default: true). */
  recursive?: boolean;
  /** Walk and classify only; write nothing. */
  dryRun?: boolean;
  /** Force every routed file to a document instead of auto-routing by extension. */
  asDoc?: boolean;
  /** Force every routed file to memory extraction. */
  asMemory?: boolean;
  /** Store memories without embeddings (fill later with `embedPending()`). */
  deferEmbed?: boolean;
  /** Room to file extracted memories into. */
  room?: string;
  /** Author recorded on extracted memories. */
  author?: string;
}

export interface ImportDirectoryError {
  path: string;
  message: string;
}

export interface ImportDirectoryResult {
  /** Files classified as documents. */
  documents: number;
  /** Files routed to memory extraction (`.txt`, `.jsonl`). */
  memoryFiles: number;
  /** Memories created (extraction + JSONL rows). */
  memoriesCreated: number;
  /** Memories stored without embeddings (defer-embed). */
  deferredEmbeddings: number;
  /** Files skipped (unknown type or forced routing mismatch). */
  skipped: number;
  /** Per-file failures; processing continues past them. */
  errors: ImportDirectoryError[];
  planned: Array<{ path: string; kind: 'document' | 'memories' | 'skip' }>;
}

/** Result of `embedPending()`. */
export interface EmbedPendingResult {
  /** Rows embedded in this call. */
  embedded: number;
  /** Rows still waiting afterwards. */
  remaining: number;
}

export type ListOrder = 'recent' | 'oldest' | 'importance';

export interface ListOptions {
  limit?: number;
  offset?: number;
  order?: ListOrder;
  room?: string;
  tags?: string[];
  type?: MemoryType;
  memoryType?: MemoryType;
  filter?: Record<string, unknown>;
  includeDeprecated?: boolean;
}

/**
 * Cursor (keyset) pagination options. Unlike `offset`, page cost stays
 * flat at any depth: pass the previous page's `nextCursor` back in.
 * Cursors are opaque and bound to the `order` they were minted with.
 */
export interface ListPageOptions {
  /** Opaque cursor from a previous `ListPageResult.nextCursor`; null/undefined starts at the first page. */
  cursor?: string | null;
  /** Page size (1..10000, default 100). */
  limit?: number;
  order?: ListOrder;
  room?: string;
  tags?: string[];
  type?: MemoryType;
  memoryType?: MemoryType;
  filter?: Record<string, unknown>;
  includeDeprecated?: boolean;
}

export interface ListPageResult {
  items: Memory[];
  /** Cursor for the next page, or null when this is the last page. */
  nextCursor: string | null;
  hasMore: boolean;
}

/** A named shared-memory space that memories are filed into with author attribution. */
export interface Room {
  slug: string;
  title: string;
  description: string | null;
  createdAt: number;
  updatedAt: number;
  memoryCount?: number;
}

export type EdgeRelation =
  | 'similar_to'
  | 'possible_duplicate'
  | 'supersedes'
  | 'contradicts'
  | 'references'
  | 'derived_from'
  | 'replies_to';

/** A typed directed edge between two memories. */
export interface MemoryEdge {
  sourceId: string;
  targetId: string;
  relation: EdgeRelation;
  createdAt: number;
}

/** One append-only audit event. Timeline rows survive hard deletion of their memory. */
export interface TimelineEvent {
  id: number;
  memoryId: string;
  type: string;
  metadata: Record<string, unknown>;
  createdAt: number;
  /** Hash-chain link over (prevHash, memoryId, type, metadata, createdAt); null on legacy rows. */
  chainHash?: string | null;
}

/** A hashed tombstone of a value forgotten as wrong; every write of that value is refused. */
export interface Tombstone {
  hash: string;
  preview: string;
  reason: string | null;
  memoryId: string | null;
  createdAt: number;
}

export interface DocumentRecord {
  id: string;
  title: string;
  content: string;
  metadata: Record<string, unknown>;
  contentType: string;
  parentId: string | null;
  sortOrder: number;
  /** Depth in the document hierarchy (0 = root), derived from parent chain. */
  depth: number;
  hasChildren: boolean;
  createdAt: number;
  updatedAt: number;
  chunkCount?: number;
}

export interface DocumentChunk {
  id: string;
  documentId: string;
  chunkIndex: number;
  heading: string | null;
  content: string;
  /** Character offset of this chunk's text in the stored document content (null for legacy rows). */
  charStart: number | null;
  /** Exclusive character end offset in the stored document content (null for legacy rows). */
  charEnd: number | null;
  isParent: boolean;
  parentId: string | null;
  createdAt: number;
}

export interface DocumentSearchResult {
  document: DocumentRecord;
  chunk: DocumentChunk;
  /** Parent-chunk content when the hit came from a child chunk, else null. */
  parentContent: string | null;
  score: number;
  distance: number;
}

export interface DocumentIngestOptions {
  id?: string;
  pathOrBuffer: string | Buffer;
  type: 'pdf' | 'docx' | 'xlsx' | 'txt';
  title?: string;
  /** Parent document id for hierarchy placement (must exist; depth ≤ 10). */
  parentId?: string | null;
  sortOrder?: number;
  metadata?: Record<string, unknown>;
  chunkSize?: number;
  chunkOverlap?: number;
  parentChild?: boolean;
  parentChunkSize?: number;
  parentChunkOverlap?: number;
}

export interface LocalEmbeddingConfig {
  modelName?: string;
  device?: 'cpu' | 'gpu' | 'webgpu' | 'dml';
  dtype?: 'fp32' | 'fp16' | 'q8' | 'q4';
  /** Embedding size of the chosen model (defaults: 768 text / 768 image). */
  dimensions?: number;
  /**
   * ONNX intra-op thread count for the inference session. Unset uses
   * the runtime default (all cores). Useful when running several
   * embedder processes on one machine.
   */
  threads?: number;
}

export interface ConsolidateOptions {
  filter?: Record<string, unknown>;
  /** Max cosine distance for clustering (default: 0.15). */
  threshold?: number;
  /** Nearest-neighbour candidates inspected per memory (default: 30). */
  maxNeighbors?: number;
  /** Called when a cluster fails to consolidate; sources are kept intact. */
  onError?: (error: unknown) => void;
  /** Streaming page size over the corpus (default: 500, max 10000). Memory stays bounded by this. */
  batchSize?: number;
  /** Called after each processed batch with cumulative counters. */
  onProgress?: (progress: ConsolidateProgress) => void;
  /** AbortSignal: cooperative cancellation between seeds; checkpoints (if enabled) are persisted before the AbortError propagates. */
  signal?: AbortSignal;
  /** Persist a resumable checkpoint under this job name after each batch; cleared on successful completion. */
  checkpointJob?: string;
  /** Start after the stored checkpoint for `checkpointJob` instead of from the beginning. */
  resume?: boolean;
  /**
   * Preview only: compute clusters and report what would be merged, without
   * writing summaries, edges or timeline entries, and without deleting sources.
   * Nothing is persisted, including resumable checkpoints.
   */
  dryRun?: boolean;
  /**
   * Provenance trust policy: memories with `trustScore` below this floor
   * are never merged or deleted (they are skipped as seeds and excluded
   * from clusters).
   */
  minTrust?: number;
  /**
   * Per-pair control: a neighbour joins a cluster only when this returns
   * true for (seed, candidate). Throwing counts as a veto.
   */
  decidePair?: (seed: Memory, candidate: Memory) => boolean;
  /**
   * Segment-aware summarizer input: members longer than this many
   * characters are split into sentence segments (<= segmentChars each)
   * before being handed to the summarizer. Membership/deletion
   * semantics are unchanged.
   */
  segmentChars?: number;
  /**
   * Segment-level planner: cluster individual segments (from
   * `segmentChars` splitting) across memories instead of whole
   * memories. A source memory is deleted only when every one of its
   * segments was consumed by a merged cluster; partially consumed
   * sources are kept. Requires embeddings for segment texts; the
   * whole-corpus unit set is materialized in memory (capped), so use
   * `filter` to scope large corpora. Checkpoint/resume does not apply
   * to this path.
   */
  segmentPlanner?: boolean;
}

export interface ConsolidateProgress {
  /** Seeds examined so far (including skipped summaries). */
  processed: number;
  clustersMerged: number;
  memoriesRemoved: number;
  memoriesAdded: number;
}

export interface ConsolidateResult {
  clustersMerged: number;
  memoriesRemoved: number;
  memoriesAdded: number;
  /** True when this was a dry run: counters describe what would have happened. */
  dryRun?: boolean;
  /** Dry-run only: the member ids that would have been merged, one entry per cluster. */
  plannedClusters?: Array<{ memberIds: string[] }>;
}

export interface DreamPhaseResult {
  name: string;
  status: 'ok' | 'error' | 'skipped';
  message?: string;
  details?: Record<string, unknown>;
}

export interface DreamReport {
  phases: DreamPhaseResult[];
  startedAt: number;
  finishedAt: number;
}

export interface DreamOptions {
  orphanLimit?: number;
  /** Max memories scanned by the contradict phase (default: 200). */
  contradictMaxMemories?: number;
  /** Minimum cosine similarity for a contradiction candidate pair (default: 0.5). */
  contradictSimilarityThreshold?: number;
  /** Minimum tag Jaccard for a contradiction candidate pair (default: 0.4). */
  contradictTagJaccardMin?: number;
}

export interface AgingOptions {
  /** Deprecate memories created more than this many days ago (default: 90). */
  maxAgeDays?: number;
  /** Only memories whose access signal is at most this (default: 3). */
  maxAccessCount?: number;
  /** Percentage of active memories that may be deprecated per cycle (default: 1). */
  maxDeprecatePercent?: number;
  /** Minimum deprecations per cycle when candidates exist (default: 1). */
  minDeprecatePerCycle?: number;
  /** Maximum deprecations per cycle (default: 50). */
  maxDeprecatePerCycle?: number;
}

export interface AgingPreview {
  /** Capped candidate list, oldest first. */
  candidates: Memory[];
  /** Total candidates before the per-cycle cap. */
  totalCandidates: number;
  /** Per-cycle cap that was applied. */
  cap: number;
}

export interface AgingCleanupResult {
  deprecatedIds: string[];
  preview: AgingPreview;
}

export interface LifecycleOptions extends AgingOptions {
  /** Hard-prune deprecated memories older than this many days in phase 2 (default: 30). */
  deprecatedTtlDays?: number;
}

export interface LifecycleResult {
  deprecatedIds: string[];
  prunedIds: string[];
}

export interface OrphanInfo {
  memory: Memory;
  /** 0..1 orphan score (higher = more orphan-like). */
  score: number;
  reasons: string[];
}

export interface OrphanOptions {
  limit?: number;
  /** Importance below which an edgeless memory counts as an orphan (default 0.15). */
  importanceThreshold?: number;
}

export interface PruneOptions {
  /** Hard-delete soft-deleted memories older than this many days (default 30). */
  deprecatedTtlDays?: number;
  dryRun?: boolean;
}

export interface PruneResult {
  deleted: number;
  ids: string[];
}

/** One JSONL export/import row (camelCase fields, epoch-ms times, no vector unless requested). */
export interface ExportEntry {
  id: string;
  content: string;
  tags: string[];
  metadata: Record<string, unknown>;
  memoryType: MemoryType;
  importance: number;
  pinned: boolean;
  author: string | null;
  authorType: AuthorType;
  source: string | null;
  sourceType: SourceType;
  slug: string | null;
  room: string | null;
  validFrom: number | null;
  validUntil: number | null;
  entities?: string[];
  category?: string | null;
  createdAt: number;
  updatedAt: number;
  /** Soft-delete stamp; set only on sync-delta upserts of deprecated memories. */
  deprecatedAt?: number | null;
  embedding?: number[];
}

export interface ImportResult {
  imported: number;
  skippedDuplicates: number;
  skippedTombstoned: number;
  skippedSecrets: number;
  /** Rows skipped because a soft-deleted copy exists (only with skipDeprecatedCopies). */
  skippedDeprecated: number;
  errors: string[];
}

export interface ImportJsonlOptions {
  /** Store rows without embeddings; fill later with embedPending(). */
  deferEmbed?: boolean;
  /** Skip rows whose content/id matches a soft-deleted memory instead of resurrecting it. */
  skipDeprecatedCopies?: boolean;
}

/** One changed memory inside a sync delta: full current state of the row. */
export interface SyncUpsert {
  entry: ExportEntry;
  /** True when the source memory is soft-deleted (deprecated). */
  deleted: boolean;
  /**
   * Per-field version clocks (epoch ms per synced field, plus `deleted`).
   * Present on version-2 deltas; drives field-level convergent merge.
   */
  fieldVersions?: Record<string, number>;
}

/** One removed memory inside a sync delta (hard-deleted at the source). */
export interface SyncDelete {
  id: string;
  hard: boolean;
  /** Source-side deletion time (epoch ms). */
  at: number;
}

/**
 * Incremental change set produced by `exportDelta(sinceSeq)` and applied
 * with `importDelta(delta)`. `sinceSeq`/`untilSeq` are timeline-sequence
 * watermarks: pass `untilSeq` of the previous delta as the next
 * `sinceSeq` to resume. Application is idempotent — re-importing the
 * same delta is a no-op for unchanged rows.
 */
export interface SyncDelta {
  /** v2 adds per-field version clocks; v1 whole-row deltas still import. */
  version: 1 | 2;
  exportedAt: number;
  sinceSeq: number;
  untilSeq: number;
  /** Optional free-form origin label (diagnostics only; never used for ordering). */
  origin?: string;
  upserts: SyncUpsert[];
  deletes: SyncDelete[];
}

/** How `importDelta` resolves a row changed on both sides since divergence. */
export type SyncConflictPolicy =
  /** Apply the side with the later `updatedAt`; identical content always skips. */
  | 'newer-wins'
  /** Always apply the incoming version. */
  | 'incoming-wins'
  /** Always keep the local version. */
  | 'local-wins'
  /** Throw `SyncConflictError` on the first divergent row. */
  | 'error';

export interface SyncImportOptions {
  /** Conflict resolution (default `'newer-wins'`). */
  onConflict?: SyncConflictPolicy;
  /** Store upserts without embeddings and fill them via `embedPending()`. */
  deferEmbed?: boolean;
}

export interface SyncImportResult {
  /** New memories inserted. */
  applied: number;
  /** Existing memories updated to the incoming version. */
  updated: number;
  /** Memories deleted (soft or hard) per the delta. */
  deleted: number;
  /** Rows skipped because local state already matched (or won). */
  skipped: number;
  /** Divergent rows encountered (counted even under newer/incoming/local-wins). */
  conflicts: number;
  conflictIds: string[];
  errors: string[];
}

/** Structural bundle moved by `exportAll()` / `importAll()` (vectors are rebuilt on import). Version 4 adds tombstones, timeline, observations, and the skill registry; version 3 bundles import unchanged. */
export interface FullExport {
  version: 3 | 4;
  exportedAt: number;
  memories: ExportEntry[];
  rooms: Array<{ slug: string; title: string; description: string | null }>;
  edges: MemoryEdge[];
  documents: Array<{
    record: DocumentRecord;
    chunks: Array<Omit<DocumentChunk, 'createdAt'>>;
  }>;
  tombstones?: Tombstone[];
  timeline?: TimelineEvent[];
  observations?: Observation[];
  skills?: SkillRecord[];
}

/** Counts returned by `importAll()` alongside the JSONL import counters. */
export interface FullImportResult extends ImportResult {
  rooms: number;
  edges: number;
  documents: number;
  tombstones: number;
  timeline: number;
  observations: number;
  skills: number;
}

export interface StoreStats {
  memories: number;
  deprecated: number;
  tags: number;
  edges: number;
  rooms: number;
  documents: number;
  chunks: number;
  tombstones: number;
  cacheEntries: number;
  /** Total database file size in bytes (page_count × page_size). */
  databaseBytes: number;
  /** Sum of index sizes in bytes via dbstat, or null when unavailable on this driver build. */
  indexBytes: number | null;
  vectorExtensionLoaded: boolean;
  /** True when the HNSW ANN index is active (opt-in via `ann: true`). */
  annEnabled?: boolean;
}

export interface DoctorCheck {
  name: string;
  status: 'ok' | 'warn' | 'error';
  detail: string;
}

export interface DoctorReport {
  status: 'ok' | 'warn' | 'error';
  checks: DoctorCheck[];
  schemaVersion: number;
  vectorExtensionLoaded: boolean;
  generatedAt: number;
}

export interface VerifyReport {
  ok: boolean;
  issues: string[];
  integrityCheck: string[];
  activeMemories: number;
  memoriesWithEmbeddings: number;
  vectorRows: number | null;
  chunkVectorRows: number | null;
  orphanVectorRows: number | null;
  orphanChunkVectorRows: number | null;
  missingVectorRows: number | null;
  missingChunkVectorRows: number | null;
  ftsMatches: boolean;
}

export interface RepairOptions {
  /** Re-embed active memories that have no stored embedding (default: false). */
  reembedMissing?: boolean;
}

export interface RepairReport {
  vecRowsAdded: number;
  chunkVecRowsAdded: number;
  orphanVectorRowsRemoved: number;
  orphanChunkVectorRowsRemoved: number;
  ftsRebuilt: boolean;
  expiredCacheRemoved: number;
  reembedded: number;
}

export interface RoomSummary {
  room: Room;
  memoryCount: number;
  tagCounts: Array<{ tag: string; count: number }>;
  typeCounts: Record<string, number>;
  authors: string[];
  /** Deterministic text summary grouped by memory type (no LLM). */
  text: string;
}

export type ObservationStatus = 'pending' | 'extracting' | 'done' | 'failed';

export interface Observation {
  id: string;
  sessionId: string;
  role: string;
  content: string;
  source: string | null;
  status: ObservationStatus;
  attempts: number;
  capturedAt: number;
  claimedAt: number | null;
  finishedAt: number | null;
  memoryIds: string[];
  error: string | null;
  redactedKinds: string[];
}

export interface CaptureTurnInput {
  sessionId: string;
  role?: string;
  content: string;
  source?: string;
}

/** Per-session capture-queue summary (viewer session timeline). */
export interface CaptureSessionSummary {
  sessionId: string;
  turns: number;
  firstCapturedAt: number;
  lastCapturedAt: number;
  done: number;
  pending: number;
  failed: number;
}

export interface CaptureStatus {
  pending: number;
  extracting: number;
  done: number;
  failed: number;
  total: number;
}

export type CaptureExtractor = (content: string) => Promise<string[]> | string[];

export interface ExtractQueueOptions {
  /** Max observations processed in this run (default: 10). */
  budget?: number;
  /**
   * Parallel extraction workers over the claimed batch (default: 1 =
   * sequential). Embedder/LLM latency overlaps across workers; store
   * writes stay synchronous. `memoryIds` order is completion order when
   * > 1. One failing observation never stops the batch.
   */
  concurrency?: number;
  /**
   * Claim gate: skip claiming entirely while the number of observations
   * already in `extracting` (e.g. other workers/processes) is at or
   * above this cap. Undefined = no gate.
   */
  maxPendingExtracting?: number;
  /**
   * Lease for claimed observations: rows stuck in `extracting` longer
   * than this are reaped back to pending (or failed at maxAttempts)
   * before claiming. Default 900000 (15 minutes).
   */
  leaseMs?: number;
  /** Fact extractor; defaults to offline sentence splitting. */
  extractor?: CaptureExtractor;
  /** Failures per observation before it is marked failed (default: 3). */
  maxAttempts?: number;
  onError?: (error: unknown, observation: Observation) => void;
}

export interface ExtractQueueResult {
  processed: number;
  memoriesCreated: number;
  failed: number;
  memoryIds: string[];
  /** Pending observations remaining after this run (queue depth). */
  remainingPending: number;
  /** Wall-clock duration of the run in ms. */
  durationMs: number;
}

/** One append-only audit entry for a skill (indexed/approved/used). */
export interface SkillLedgerEntry {
  id: number;
  slug: string;
  action: string;
  detail: Record<string, unknown>;
  createdAt: number;
}

/** One problem found by `skillLint`. */
export interface SkillLintIssue {
  slug: string;
  kind: 'missing-entry' | 'empty-file' | 'large-file' | 'secret-redacted' | 'duplicate-content';
  path: string | null;
  message: string;
}

/** One similar-skill hit (mean chunk-vector cosine). */
export interface SkillSimilarityResult {
  slug: string;
  name: string;
  similarity: number;
}

export interface SkillRecord {
  slug: string;
  name: string;
  sourcePath: string;
  /** sha256 over every indexed file's relative path, length, and content. */
  contentHash: string;
  fileCount: number;
  totalBytes: number;
  usageCount: number;
  approved: boolean;
  indexedAt: number;
  updatedAt: number;
}

export interface SkillIndexResult {
  slug: string;
  fileCount: number;
  totalBytes: number;
  contentHash: string;
  files: string[];
}

export interface SkillDetail {
  skill: SkillRecord;
  files: DocumentRecord[];
}
