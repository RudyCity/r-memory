export interface Memory {
  id: string;
  content: string;
  metadata: Record<string, any>;
  createdAt: number;
  embedding?: number[];
}

export interface QueryResult {
  memory: Memory;
  distance: number;
  score?: number; // Combined RRF score for hybrid search
}

/** One row to persist through DatabaseAdapter.insertMany. */
export interface MemoryInsert {
  id: string;
  content: string;
  embedding: number[];
  metadata: Record<string, any>;
}

export interface EmbeddingProvider {
  readonly dimensions: number;
  embedText(text: string, context?: 'query' | 'passage'): Promise<number[]>;
  embedTexts(texts: string[], context?: 'query' | 'passage'): Promise<number[][]>; // Batch embedding support
  embedImage(image: string | Buffer | Uint8Array): Promise<number[]>;
}

export interface RMemoryConfig {
  dbPath: string;
  collectionName?: string;
  embeddingProvider: EmbeddingProvider;
}

export interface QueryOptions {
  query: string | Buffer | Uint8Array;
  limit?: number;
  filter?: Record<string, any>;
  hybrid?: boolean; // Enable hybrid search (FTS5 + Semantic + RRF)
  decayFactor?: number; // Time decay constant (per hour)
}

export interface DocumentIngestOptions {
  id?: string;
  pathOrBuffer: string | Buffer;
  type: 'pdf' | 'docx' | 'xlsx' | 'txt';
  metadata?: Record<string, any>;
  chunkSize?: number;
  chunkOverlap?: number;
  parentChild?: boolean; // Enable Parent-Child Hierarchical Ingestion
  parentChunkSize?: number;
  parentChunkOverlap?: number;
}

export interface LocalEmbeddingConfig {
  modelName?: string;
  device?: 'cpu' | 'gpu' | 'webgpu';
  dtype?: 'fp32' | 'fp16' | 'q8' | 'q4';
  /** Embedding size of the chosen model (defaults: 768 text / 512 image). */
  dimensions?: number;
}

export interface ConsolidateOptions {
  filter?: Record<string, any>;
  threshold?: number; // Max cosine distance for clustering (default: 0.15)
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

export interface DatabaseAdapter {
  insert(id: string, content: string, embedding: number[], metadata: Record<string, any>): void;
  /** Atomically upserts many rows in a single transaction. */
  insertMany(rows: MemoryInsert[]): void;
  query(queryEmbedding: number[], limit: number, filter?: Record<string, any>): QueryResult[];
  queryLexical(queryText: string, limit: number, filter?: Record<string, any>): QueryResult[];
  getById(id: string): Memory | null;
  getAll(filter?: Record<string, any>): Memory[];
  /** Like getAll, but each returned memory carries its embedding. */
  getAllWithEmbeddings?(filter?: Record<string, any>): Memory[];
  count(filter?: Record<string, any>): number;
  delete(id: string): void;
  clear(): void;
  close(): void;

  // Semantic Cache Methods
  setCache(queryText: string, responseText: string, embedding: number[], ttlSeconds: number): void;
  getCache(queryEmbedding: number[], threshold: number): string | null;
  clearCache(): void;
}
