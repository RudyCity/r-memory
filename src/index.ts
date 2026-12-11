import { randomUUID } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { SQLiteAdapter } from './database/sqlite.js';
import type {
  Memory,
  MemoryInsert,
  QueryResult,
  EmbeddingProvider,
  RMemoryConfig,
  QueryOptions,
  DocumentIngestOptions,
  ConsolidateOptions,
  ConsolidateResult,
} from './types.js';
import {
  extractTextFromPDF,
  extractTextFromDocx,
  extractTextFromXlsx,
  chunkText,
  chunkTextParentChild,
} from './utils/document.js';

export type {
  Memory,
  QueryResult,
  EmbeddingProvider,
  RMemoryConfig,
  QueryOptions,
  DocumentIngestOptions,
  ConsolidateOptions,
  ConsolidateResult,
} from './types.js';

export {
  LocalTextEmbeddingProvider,
  LocalSiglipEmbeddingProvider,
} from './embeddings/local.js';

import { OpenAIEmbeddingProvider } from './embeddings/openai.js';
import type { OpenAIEmbeddingConfig } from './embeddings/openai.js';

export { OpenAIEmbeddingProvider };
export type { OpenAIEmbeddingConfig };

export {
  extractTextFromPDF,
  extractTextFromDocx,
  extractTextFromXlsx,
  chunkText,
  chunkTextParentChild,
};

const MAX_LIMIT = 10000;

function assertLimit(limit: number): void {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > MAX_LIMIT) {
    throw new RangeError(`limit must be an integer between 1 and ${MAX_LIMIT}`);
  }
}

/** Unit-normalized copy of a vector (zero vectors stay zero). */
function normalizeForConsolidation(input: number[]): Float32Array {
  const out = new Float32Array(input);
  let sumSq = 0;
  for (let i = 0; i < out.length; i++) sumSq += out[i] * out[i];
  const magnitude = Math.sqrt(sumSq);
  if (magnitude > 0) {
    for (let i = 0; i < out.length; i++) out[i] /= magnitude;
  }
  return out;
}

export class RMemory {
  private db: SQLiteAdapter;
  private provider: EmbeddingProvider;
  private collectionName: string;

  constructor(config: RMemoryConfig) {
    this.provider = config.embeddingProvider;
    this.collectionName = config.collectionName || 'memories';
    this.db = new SQLiteAdapter(config.dbPath, this.collectionName, this.provider.dimensions);
  }

  /**
   * Adds (or updates, when id already exists) a memory.
   * Returns the memory ID.
   */
  async addMemory(options: {
    id?: string;
    content: string;
    image?: string | Buffer | Uint8Array;
    metadata?: Record<string, any>;
    embedding?: number[]; // Bypass embedding generation if pre-computed is supplied
  }): Promise<string> {
    if (typeof options.content !== 'string' || options.content.trim().length === 0) {
      throw new TypeError('Memory content must be a non-empty string');
    }
    const id = options.id || randomUUID();
    // Copy caller metadata so internal flags never mutate the caller's object.
    const metadata = { ...(options.metadata || {}) };

    let embedding: number[];
    if (options.embedding) {
      embedding = options.embedding;
    } else if (options.image) {
      embedding = await this.provider.embedImage(options.image);
      metadata._hasImage = true;
    } else {
      embedding = await this.provider.embedText(options.content, 'passage');
    }

    this.db.insert(id, options.content, embedding, metadata);
    return id;
  }

  /**
   * Semantic (or hybrid FTS5+vector RRF) search with optional time decay.
   * Parent chunks are resolved to their parent content and never returned
   * as standalone results. Decay multiplies the RRF score in hybrid mode
   * and the cosine similarity in pure vector mode.
   */
  async query(options: QueryOptions): Promise<QueryResult[]> {
    const limit = options.limit ?? 5;
    assertLimit(limit);
    const decayFactor = options.decayFactor;
    if (decayFactor !== undefined && (!Number.isFinite(decayFactor) || decayFactor < 0)) {
      throw new RangeError('decayFactor must be a finite number >= 0');
    }

    const hybrid = Boolean(options.hybrid) && typeof options.query === 'string';
    let rawResults: QueryResult[];
    if (hybrid) {
      rawResults = await this.queryHybrid(options.query as string, limit, options.filter);
    } else {
      let queryEmbedding: number[];
      if (typeof options.query === 'string') {
        queryEmbedding = await this.provider.embedText(options.query, 'query');
      } else {
        queryEmbedding = await this.provider.embedImage(options.query);
      }
      rawResults = this.db.query(queryEmbedding, limit, options.filter);
    }

    if (decayFactor !== undefined && decayFactor > 0) {
      const now = Date.now();
      for (const res of rawResults) {
        const ageHours = Math.max(0, (now - res.memory.createdAt) / 3_600_000);
        const multiplier = Math.exp(-decayFactor * ageHours);
        if (hybrid) {
          res.score = (res.score ?? 0) * multiplier;
        } else {
          res.distance = 1.0 - (1.0 - res.distance) * multiplier;
        }
      }
      if (hybrid) {
        rawResults.sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
      } else {
        rawResults.sort((a, b) => a.distance - b.distance);
      }
    }

    // Resolve child chunks to their parent's rich context.
    const resolved: QueryResult[] = rawResults.map((res) => {
      const parentId = res.memory.metadata._parentId;
      if (!parentId) return res;
      const parent = this.db.getById(parentId);
      if (!parent) return res;
      return {
        ...res,
        memory: {
          ...res.memory,
          content: parent.content,
          metadata: { ...res.memory.metadata, _childContent: res.memory.content },
        },
      };
    });

    return resolved.slice(0, limit);
  }

  /** FTS5 + vector search merged with Reciprocal Rank Fusion (k=60). */
  private async queryHybrid(queryText: string, limit: number, filter?: Record<string, any>): Promise<QueryResult[]> {
    const candidateLimit = limit * 2;
    const queryEmbedding = await this.provider.embedText(queryText, 'query');
    const semanticResults = this.db.query(queryEmbedding, candidateLimit, filter);
    const lexicalResults = this.db.queryLexical(queryText, candidateLimit, filter);

    const merged = new Map<string, { memory: Memory; distance: number; semanticRank?: number; lexicalRank?: number }>();
    semanticResults.forEach((res, index) => {
      const entry = merged.get(res.memory.id) ?? { memory: res.memory, distance: res.distance };
      entry.semanticRank = index + 1;
      merged.set(res.memory.id, entry);
    });
    lexicalResults.forEach((res, index) => {
      const entry = merged.get(res.memory.id) ?? { memory: res.memory, distance: 1.0 };
      entry.lexicalRank = index + 1;
      merged.set(res.memory.id, entry);
    });

    const k = 60;
    const combined: QueryResult[] = [];
    for (const info of merged.values()) {
      let score = 0;
      if (info.semanticRank !== undefined) score += 1.0 / (k + info.semanticRank);
      if (info.lexicalRank !== undefined) score += 1.0 / (k + info.lexicalRank);
      combined.push({ memory: info.memory, distance: info.distance, score });
    }
    combined.sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
    return combined;
  }

  /**
   * Extracts text, chunks it, batch-embeds, and stores the document in a
   * single transaction. Returns the child/chunk IDs (parents excluded).
   */
  async addDocument(options: DocumentIngestOptions): Promise<string[]> {
    const docId = options.id || randomUUID();
    const customMetadata = options.metadata || {};
    const chunkSize = options.chunkSize ?? 500;
    const chunkOverlap = options.chunkOverlap ?? Math.min(100, Math.floor(chunkSize * 0.2));

    const buffer = typeof options.pathOrBuffer === 'string'
      ? await readFile(options.pathOrBuffer)
      : options.pathOrBuffer;

    let text = '';
    switch (options.type) {
      case 'pdf': text = await extractTextFromPDF(buffer); break;
      case 'docx': text = await extractTextFromDocx(buffer); break;
      case 'xlsx': text = await extractTextFromXlsx(buffer); break;
      case 'txt': text = buffer.toString('utf-8'); break;
      default: throw new Error(`Unsupported document type: ${options.type}`);
    }
    if (!text.trim()) return [];

    const rows: MemoryInsert[] = [];
    const chunkIds: string[] = [];

    if (options.parentChild) {
      const parentChunkSize = options.parentChunkSize ?? 1000;
      const parentChunkOverlap = options.parentChunkOverlap ?? Math.min(200, Math.floor(parentChunkSize * 0.2));
      const parentChildData = chunkTextParentChild(text, parentChunkSize, parentChunkOverlap, chunkSize, chunkOverlap);

      const allChildTexts = parentChildData.flatMap((p) => p.childChunks);
      const allChildEmbeddings = await this.provider.embedTexts(allChildTexts, 'passage');
      const zeroEmbedding = new Array<number>(this.provider.dimensions).fill(0);

      let childIndex = 0;
      parentChildData.forEach((parent, pIdx) => {
        const parentId = `${docId}-parent-${pIdx}`;
        rows.push({
          id: parentId,
          content: parent.parentText,
          embedding: zeroEmbedding,
          metadata: { ...customMetadata, _isParent: true, _documentId: docId },
        });
        parent.childChunks.forEach((childText, cIdx) => {
          const childId = `${docId}-child-${pIdx}-${cIdx}`;
          rows.push({
            id: childId,
            content: childText,
            embedding: allChildEmbeddings[childIndex++],
            metadata: { ...customMetadata, _documentId: docId, _parentId: parentId },
          });
          chunkIds.push(childId);
        });
      });
    } else {
      const chunks = chunkText(text, chunkSize, chunkOverlap);
      const embeddings = await this.provider.embedTexts(chunks, 'passage');
      chunks.forEach((chunk, i) => {
        const chunkId = `${docId}-chunk-${i}`;
        rows.push({
          id: chunkId,
          content: chunk,
          embedding: embeddings[i],
          metadata: { ...customMetadata, _documentId: docId, _chunkIndex: i, _chunkCount: chunks.length },
        });
        chunkIds.push(chunkId);
      });
    }

    this.db.insertMany(rows);
    return chunkIds;
  }

  /** Semantic-cache lookup by query similarity within a distance threshold. */
  async getSemanticCache(queryText: string, threshold = 0.05): Promise<string | null> {
    const queryEmbedding = await this.provider.embedText(queryText, 'query');
    return this.db.getCache(queryEmbedding, threshold);
  }

  async setSemanticCache(queryText: string, responseText: string, ttlSeconds = 3600): Promise<void> {
    const queryEmbedding = await this.provider.embedText(queryText, 'query');
    this.db.setCache(queryText, responseText, queryEmbedding, ttlSeconds);
  }

  clearCache(): void {
    this.db.clearCache();
  }

  /**
   * Clusters overlapping memories and merges each cluster via the
   * summarizer. The summary is stored before its sources are deleted, so
   * a summarizer/embedding failure never loses data. Returns merge stats.
   */
  async consolidate(
    summarizer: (texts: string[]) => Promise<string>,
    options: ConsolidateOptions = {}
  ): Promise<ConsolidateResult> {
    const result: ConsolidateResult = { clustersMerged: 0, memoriesRemoved: 0, memoriesAdded: 0 };
    const threshold = options.threshold ?? 0.15;
    if (!Number.isFinite(threshold) || threshold < 0) throw new RangeError('threshold must be a finite number >= 0');
    const maxNeighbors = options.maxNeighbors ?? 30;
    assertLimit(maxNeighbors);
    const onError = options.onError ?? ((error: unknown) => console.error('Error consolidating cluster:', error));

    // Load every candidate embedding once, then cluster with pairwise
    // cosine distances in memory. The previous shape issued one vector
    // scan plus one row fetch per memory (O(N) database round-trips).
    const dimensions = this.provider.dimensions;
    const items = this.db.getAllWithEmbeddings(options.filter)
      .filter((m): m is Memory & { embedding: number[] } =>
        !m.metadata._isParent && m.embedding !== undefined && m.embedding.length === dimensions)
      .map((m) => ({ memory: m, vector: normalizeForConsolidation(m.embedding) }));
    if (items.length <= 1) return result;

    const visited = new Set<string>();

    for (let i = 0; i < items.length; i++) {
      const seed = items[i];
      if (visited.has(seed.memory.id)) continue;

      // Seed plus every unvisited memory within the distance threshold.
      // Cosine distance over unit vectors is 1 - dot product.
      const cluster: { memory: Memory; distance: number }[] = [{ memory: seed.memory, distance: 0 }];
      for (let j = i + 1; j < items.length; j++) {
        const candidate = items[j];
        if (visited.has(candidate.memory.id)) continue;
        let dot = 0;
        const a = seed.vector;
        const b = candidate.vector;
        for (let d = 0; d < dimensions; d++) dot += a[d] * b[d];
        const distance = 1 - dot;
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
        const mergedMetadata: Record<string, any> = {};
        for (const member of clusterMemories) Object.assign(mergedMetadata, member.metadata);
        delete mergedMetadata._parentId;
        mergedMetadata._isConsolidated = true;
        mergedMetadata._consolidatedCount = clusterMemories.length;
        mergedMetadata._sourceIds = clusterMemories.map((m) => m.id);

        await this.addMemory({ content: summary, metadata: mergedMetadata });
        result.memoriesAdded += 1;

        for (const member of clusterMemories) {
          visited.add(member.id);
          this.db.delete(member.id);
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

  /** Fetches one memory by ID (embedding stripped) or null. */
  getById(id: string): Memory | null {
    const found = this.db.getById(id);
    if (!found) return null;
    const { embedding: _embedding, ...rest } = found;
    return rest;
  }

  /** Counts memories, optionally narrowed by a metadata filter. */
  count(filter?: Record<string, any>): number {
    return this.db.count(filter);
  }

  delete(id: string): void {
    this.db.delete(id);
  }

  clear(): void {
    this.db.clear();
  }

  /** Idempotent: safe to call more than once. */
  close(): void {
    this.db.close();
  }

  isVectorExtensionLoaded(): boolean {
    return this.db.getIsVectorExtensionLoaded();
  }
}
