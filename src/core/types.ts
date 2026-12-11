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

/** Recall ranking strategy. `fusion` (the default) fuses vector and hybrid rankings. */
export type RecallStrategy = 'fusion' | 'vector' | 'fts5' | 'hybrid' | 'graph';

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
  embedding?: number[];
}

/** One ranked recall/search hit. `score` is strategy-dependent; `similarity` is raw vector cosine similarity when available. */
export interface QueryResult {
  memory: Memory;
  distance: number;
  score?: number;
  similarity?: number;
}

/** Alias matching the reference vocabulary. */
export type RecallResult = QueryResult;

/** One row to persist through the store's memory upsert. */
export interface MemoryInsert {
  id: string;
  content: string;
  embedding: number[];
  metadata: Record<string, unknown>;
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

export interface RMemoryConfig {
  dbPath: string;
  collectionName?: string;
  embeddingProvider: EmbeddingProvider;
  privacy?: PrivacyMode | PrivacyConfig;
  recall?: RecallSettings;
}

/** Input for `remember()`. Omitted fields get typed defaults (type is inferred). */
export interface RememberInput {
  id?: string;
  content: string;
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
  /** Backfill/import support: explicit creation time in epoch ms. */
  createdAt?: number;
}

/** Options for `recall()`. */
export interface RecallOptions {
  query: string | Buffer | Uint8Array;
  limit?: number;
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
}

/** Partial update payload for `update()`. Only provided fields change. */
export interface UpdateInput {
  content?: string;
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
}

export interface ForgetOptions {
  /** Reason recorded on the timeline; `"wrong"` also tombstones the value. */
  reason?: string;
  /** Erase the row entirely instead of soft-deleting (default). */
  hard?: boolean;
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
  metadata?: Record<string, unknown>;
  chunkSize?: number;
  chunkOverlap?: number;
  parentChild?: boolean;
  parentChunkSize?: number;
  parentChunkOverlap?: number;
}

export interface LocalEmbeddingConfig {
  modelName?: string;
  device?: 'cpu' | 'gpu' | 'webgpu';
  dtype?: 'fp32' | 'fp16' | 'q8' | 'q4';
  /** Embedding size of the chosen model (defaults: 768 text / 768 image). */
  dimensions?: number;
}

export interface ConsolidateOptions {
  filter?: Record<string, unknown>;
  /** Max cosine distance for clustering (default: 0.15). */
  threshold?: number;
  /** Nearest-neighbour candidates inspected per memory (default: 30). */
  maxNeighbors?: number;
  /** Called when a cluster fails to consolidate; sources are kept intact. */
  onError?: (error: unknown) => void;
}

export interface ConsolidateResult {
  clustersMerged: number;
  memoriesRemoved: number;
  memoriesAdded: number;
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
  createdAt: number;
  updatedAt: number;
  embedding?: number[];
}

export interface ImportResult {
  imported: number;
  skippedDuplicates: number;
  skippedTombstoned: number;
  skippedSecrets: number;
  errors: string[];
}

/** Structural bundle moved by `exportAll()` / `importAll()` (vectors are rebuilt on import). */
export interface FullExport {
  version: 3;
  exportedAt: number;
  memories: ExportEntry[];
  rooms: Array<{ slug: string; title: string; description: string | null }>;
  edges: MemoryEdge[];
  documents: Array<{
    record: DocumentRecord;
    chunks: Array<Omit<DocumentChunk, 'createdAt'>>;
  }>;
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
  vectorExtensionLoaded: boolean;
}
