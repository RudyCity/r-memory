/**
 * Document ingestion and document search, extracted from the engine.
 * `RMemory.addDocument` / `RMemory.searchDocuments` delegate here.
 *
 * Ingestion applies the engine privacy policy to the extracted text
 * before chunking/embedding: secrets are masked (and recorded in
 * document metadata) or, in strict mode, refuse the whole document.
 * Chunking is heading-aware: every chunk carries its markdown heading
 * and exact char offsets into the stored document content.
 */

import { randomUUID } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { basename, extname } from 'node:path';
import type { DocumentDuplicatePair, DocumentIngestOptions, DocumentRecord, DocumentSearchResult, DocumentSimilarityResult, EmbeddingProvider, PrivacyMode } from './types.js';
import type { ChunkInsert, SQLiteStore } from './store.js';
import { CODE_FILE_EXTENSIONS, chunkCodeDetailed, chunkTextDetailed, chunkTextParentChildDetailed, extractTextFromBuffer } from './documents.js';
import { detectSecretKinds, maskSecrets } from './privacy.js';
import { NotFoundError, SecretDetectedError } from '../errors.js';
import { DUPLICATE_THRESHOLD, SIMILAR_THRESHOLD, cosineDistance } from './scoring.js';
import type { UpsertDocumentInput } from './types.js';

export const MAX_DOCUMENT_DEPTH = 10;

/** Validates a parent document placement (exists, depth budget). Returns the parent record or null. */
function validateParentDocument(store: SQLiteStore, parentId: string | null | undefined) {
  if (parentId === undefined || parentId === null) return null;
  const parent = store.getDocument(parentId);
  if (!parent) throw new NotFoundError('Document', parentId);
  if (parent.depth + 1 > MAX_DOCUMENT_DEPTH) {
    throw new RangeError(`Document hierarchy depth would exceed ${MAX_DOCUMENT_DEPTH}`);
  }
  return parent;
}

const MAX_LIMIT = 10000;

function assertLimit(limit: number): void {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > MAX_LIMIT) {
    throw new RangeError(`limit must be an integer between 1 and ${MAX_LIMIT}`);
  }
}

/**
 * Caps an embedding chunk size at ~4 chars per model token when the
 * provider declares `maxSeqLen`, so embedded chunks are not silently
 * truncated by the model tokenizer. Overlap is scaled down with it.
 */
export function capChunkSize(
  provider: EmbeddingProvider,
  chunkSize: number,
  chunkOverlap: number,
): { chunkSize: number; chunkOverlap: number } {
  const maxChars = provider.maxSeqLen ? Math.floor(provider.maxSeqLen * 4) : undefined;
  if (maxChars === undefined || chunkSize <= maxChars) return { chunkSize, chunkOverlap };
  const capped = Math.max(4, maxChars);
  return { chunkSize: capped, chunkOverlap: Math.min(chunkOverlap, Math.floor(capped * 0.5)) };
}

function applyPrivacyToText(text: string, mode: PrivacyMode): { text: string; kinds: string[]; count: number } {
  if (mode === 'off') return { text, kinds: [], count: 0 };
  const kinds = detectSecretKinds(text);
  if (kinds.length === 0) return { text, kinds: [], count: 0 };
  if (mode === 'strict') throw new SecretDetectedError(kinds);
  const masked = maskSecrets(text);
  return { text: masked.text, kinds: masked.kinds, count: masked.count };
}

/**
 * Extracts text, applies the privacy policy, chunks it (heading-aware
 * with char offsets), batch-embeds, and stores the document plus its
 * chunks in one transaction. Returns the chunk ids (parent chunks
 * excluded in parent-child mode). Empty documents store nothing.
 */
export async function ingestDocument(
  store: SQLiteStore,
  provider: EmbeddingProvider,
  options: DocumentIngestOptions,
  privacyMode: PrivacyMode,
): Promise<string[]> {
  const docId = options.id || randomUUID();
  const customMetadata: Record<string, unknown> = { ...(options.metadata ?? {}) };
  const chunkSize = options.chunkSize ?? 500;
  const chunkOverlap = options.chunkOverlap ?? Math.min(100, Math.floor(chunkSize * 0.2));

  let buffer: Buffer;
  try {
    buffer = typeof options.pathOrBuffer === 'string' ? await readFile(options.pathOrBuffer) : options.pathOrBuffer;
  } catch (error) {
    throw new Error(`Failed to read document: ${error instanceof Error ? error.message : String(error)}`, { cause: error });
  }

  const extracted = await extractTextFromBuffer(buffer, options.type);
  if (!extracted.trim()) return [];

  const processed = applyPrivacyToText(extracted, privacyMode);
  // Normalize line endings once, before anything is stored: chunk offsets
  // are computed on the normalized text, so the stored content must be the
  // same normalized text or charStart/charEnd would drift on CRLF inputs.
  const text = processed.text.replace(/\r\n?/g, '\n');
  if (processed.kinds.length > 0) {
    customMetadata.redacted = { kinds: processed.kinds, count: processed.count };
  }

  const rawTitle =
    options.title ??
    (typeof options.pathOrBuffer === 'string' ? basename(options.pathOrBuffer) : `${options.type} document`);
  const title = applyPrivacyToText(rawTitle, privacyMode).text;
  validateParentDocument(store, options.parentId);
  const now = Date.now();
  const rows: ChunkInsert[] = [];
  const chunkIds: string[] = [];
  const isCodeFile =
    typeof options.pathOrBuffer === 'string' &&
    CODE_FILE_EXTENSIONS.has(extname(options.pathOrBuffer).toLowerCase());

  if (options.parentChild && !isCodeFile) {
    const parentChunkSize = options.parentChunkSize ?? 1000;
    const parentChunkOverlap = options.parentChunkOverlap ?? Math.min(200, Math.floor(parentChunkSize * 0.2));
    const cappedChild = capChunkSize(provider, chunkSize, chunkOverlap);
    const parentChildData = chunkTextParentChildDetailed(text, parentChunkSize, parentChunkOverlap, cappedChild.chunkSize, cappedChild.chunkOverlap);

    const allChildTexts = parentChildData.flatMap((p) => p.children.map((c) => c.text));
    const allChildEmbeddings = await provider.embedTexts(allChildTexts, 'passage');

    let childIndex = 0;
    let chunkCounter = 0;
    parentChildData.forEach((entry, pIdx) => {
      const parentId = `${docId}-parent-${pIdx}`;
      rows.push({
        id: parentId,
        chunkIndex: chunkCounter++,
        heading: entry.parent.heading,
        content: entry.parent.text,
        charStart: entry.parent.start,
        charEnd: entry.parent.end,
        embedding: null,
        isParent: true,
        parentId: null,
      });
      entry.children.forEach((child, cIdx) => {
        const childId = `${docId}-child-${pIdx}-${cIdx}`;
        rows.push({
          id: childId,
          chunkIndex: chunkCounter++,
          heading: child.heading,
          content: child.text,
          charStart: child.start,
          charEnd: child.end,
          embedding: allChildEmbeddings[childIndex++],
          isParent: false,
          parentId,
        });
        chunkIds.push(childId);
      });
    });
  } else {
    const capped = capChunkSize(provider, chunkSize, chunkOverlap);
    const chunks = isCodeFile
      ? chunkCodeDetailed(text, capped.chunkSize, capped.chunkOverlap)
      : chunkTextDetailed(text, capped.chunkSize, capped.chunkOverlap);
    const embeddings = await provider.embedTexts(chunks.map((c) => c.text), 'passage');
    chunks.forEach((chunk, i) => {
      const chunkId = `${docId}-chunk-${i}`;
      rows.push({
        id: chunkId,
        chunkIndex: i,
        heading: chunk.heading,
        content: chunk.text,
        charStart: chunk.start,
        charEnd: chunk.end,
        embedding: embeddings[i],
        isParent: false,
        parentId: null,
      });
      chunkIds.push(chunkId);
    });
  }

  store.insertDocumentWithChunks(
    {
      id: docId,
      title,
      content: text,
      metadata: customMetadata,
      contentType: options.type,
      parentId: options.parentId ?? null,
      sortOrder: options.sortOrder ?? 0,
      createdAt: now,
      updatedAt: now,
    },
    rows,
  );
  return chunkIds;
}

/**
 * Creates or replaces a document directly from text (no extraction step).
 * Re-indexing an existing id replaces its chunks. Returns the document id.
 */
export async function upsertTextDocument(
  store: SQLiteStore,
  provider: EmbeddingProvider,
  input: UpsertDocumentInput,
  privacyMode: PrivacyMode,
): Promise<string> {
  if (typeof input.title !== 'string' || input.title.trim().length === 0) {
    throw new TypeError('Document title must be a non-empty string');
  }
  if (typeof input.content !== 'string' || input.content.trim().length === 0) {
    throw new TypeError('Document content must be a non-empty string');
  }
  const docId = input.id || randomUUID();
  const processed = applyPrivacyToText(input.content, privacyMode);
  const text = processed.text.replace(/\r\n?/g, '\n');
  const title = applyPrivacyToText(input.title, privacyMode).text;
  validateParentDocument(store, input.parentId);

  const metadata: Record<string, unknown> = { ...(input.metadata ?? {}) };
  if (processed.kinds.length > 0) metadata.redacted = { kinds: processed.kinds, count: processed.count };

  const existing = store.getDocument(docId);
  const now = Date.now();
  const capped = capChunkSize(provider, 800, 100);
  const detailed = chunkTextDetailed(text, capped.chunkSize, capped.chunkOverlap);
  const embeddings = detailed.length > 0 ? await provider.embedTexts(detailed.map((c) => c.text), 'passage') : [];
  store.insertDocumentWithChunks(
    {
      id: docId,
      title,
      content: text,
      metadata,
      contentType: input.contentType ?? 'text',
      parentId: input.parentId ?? null,
      sortOrder: input.sortOrder ?? 0,
      createdAt: existing?.createdAt ?? now,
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
 * Searches document chunks by meaning + keyword (equal-weight RRF over
 * the vector and lexical chunk rankings). Vector ranking uses the vec0
 * chunk index when available, exact JS cosine otherwise. Child-chunk
 * hits carry their parent chunk's full text as `parentContent`.
 */
export async function searchDocumentChunks(
  store: SQLiteStore,
  provider: EmbeddingProvider,
  query: string,
  options: { limit?: number; contentType?: string } = {},
): Promise<DocumentSearchResult[]> {
  if (typeof query !== 'string' || query.trim().length === 0) {
    throw new TypeError('Document search query must be a non-empty string');
  }
  const limit = options.limit ?? 5;
  assertLimit(limit);
  const candidateLimit = limit * 4 + 16;

  const queryEmbedding = await provider.embedText(query, 'query');
  const vecRanked = store.queryChunksVector(queryEmbedding, candidateLimit, options.contentType);
  const lexHits = store.queryChunksLexical(query, candidateLimit, 'and', options.contentType);

  interface DocCandidate {
    chunkId: string;
    documentId: string;
    distance: number;
    score: number;
  }
  const merged = new Map<string, DocCandidate>();
  vecRanked.forEach((entry, index) => {
    merged.set(entry.chunk.id, {
      chunkId: entry.chunk.id,
      documentId: entry.chunk.documentId,
      distance: entry.distance,
      score: 1 / (60 + index + 1),
    });
  });
  lexHits.forEach((hit, index) => {
    const existing = merged.get(hit.chunk.id);
    if (existing) {
      existing.score += 1 / (60 + index + 1);
    } else {
      merged.set(hit.chunk.id, {
        chunkId: hit.chunk.id,
        documentId: hit.chunk.documentId,
        distance: hit.score,
        score: 1 / (60 + index + 1),
      });
    }
  });

  const results: DocumentSearchResult[] = [];
  const documents = new Map<string, NonNullable<ReturnType<SQLiteStore['getDocument']>>>();
  for (const cand of merged.values()) {
    let document = documents.get(cand.documentId);
    if (!document) {
      const fetched = store.getDocument(cand.documentId);
      if (!fetched) continue;
      document = fetched;
      documents.set(cand.documentId, fetched);
    }
    const chunk = store.getChunk(cand.chunkId);
    if (!chunk) continue;
    let parentContent: string | null = null;
    if (chunk.parentId) {
      parentContent = store.getChunk(chunk.parentId)?.content ?? null;
    }
    results.push({ document, chunk, parentContent, score: cand.score, distance: cand.distance });
  }
  results.sort((a, b) => b.score - a.score || a.distance - b.distance);
  return results.slice(0, limit);
}

// --------------------------------------------------------- document hierarchy

  /** Direct children of a document (roots when parentId is null/omitted). */
  export function listDocumentChildrenOf(store: SQLiteStore, parentId: string | null = null, options: { limit?: number; offset?: number } = {}): DocumentRecord[] {
    const limit = options.limit ?? 100;
    assertLimit(limit);
    return store.listDocumentChildren(parentId, limit, options.offset ?? 0);
  }

  /** Ancestor chain from the root down to (and including) the document itself. */
  export function documentBreadcrumbsOf(store: SQLiteStore, id: string): DocumentRecord[] {
    const chain: DocumentRecord[] = [];
    const seen = new Set<string>();
    let cursor: DocumentRecord | null = store.getDocument(id);
    if (!cursor) throw new NotFoundError('Document', id);
    while (cursor) {
      if (seen.has(cursor.id)) break;
      seen.add(cursor.id);
      chain.unshift(cursor);
      cursor = cursor.parentId ? store.getDocument(cursor.parentId) : null;
    }
    return chain;
  }

  /** All descendants of a document in breadth-first order (excluding itself). */
  export function documentDescendantsOf(store: SQLiteStore, id: string): DocumentRecord[] {
    if (!store.getDocument(id)) throw new NotFoundError('Document', id);
    const out: DocumentRecord[] = [];
    let frontier = [id];
    while (frontier.length > 0 && out.length < MAX_LIMIT) {
      const next: string[] = [];
      for (const parentId of frontier) {
        for (const child of store.listDocumentChildren(parentId, MAX_LIMIT)) {
          out.push(child);
          next.push(child.id);
          if (out.length >= MAX_LIMIT) break;
        }
      }
      frontier = next;
    }
    return out;
  }

  /** Reparents a document, enforcing existence, acyclicity, and the depth budget (10). */
  export function moveDocumentOf(store: SQLiteStore, id: string, newParentId: string | null, sortOrder = 0): boolean {
    const doc = store.getDocument(id);
    if (!doc) throw new NotFoundError('Document', id);
    if (newParentId !== null) {
      if (newParentId === id) throw new TypeError('moveDocument would create a cycle');
      const parent = store.getDocument(newParentId);
      if (!parent) throw new NotFoundError('Document', newParentId);
      // Cycle guard: walking up from the new parent must not meet id.
      let cursor: DocumentRecord | null = parent;
      const guard = new Set<string>();
      while (cursor && !guard.has(cursor.id)) {
        if (cursor.id === id) throw new TypeError('moveDocument would create a cycle');
        guard.add(cursor.id);
        cursor = cursor.parentId ? store.getDocument(cursor.parentId) : null;
      }
      // Depth guard: new parent depth + subtree height must stay <= MAX.
      let height = 0;
      let frontier = [id];
      while (frontier.length > 0) {
        const next: string[] = [];
        for (const parentId of frontier) {
          for (const child of store.listDocumentChildren(parentId, MAX_LIMIT)) next.push(child.id);
        }
        if (next.length > 0) height++;
        frontier = next;
      }
      if (parent.depth + 1 + height > MAX_DOCUMENT_DEPTH) {
        throw new RangeError(`Document hierarchy depth would exceed ${MAX_DOCUMENT_DEPTH}`);
      }
    }
    return store.updateDocumentParent(id, newParentId, sortOrder);
  }

  /**
   * Documents most similar to a target document (by id) or to free text
   * (embedded on the fly), using mean chunk vectors. Default threshold is
   * the `similar_to` auto-link level (0.8).
   */
  export async function documentSimilarOf(store: SQLiteStore, provider: EmbeddingProvider, target: string, options: { limit?: number; threshold?: number } = {}): Promise<DocumentSimilarityResult[]> {
    const limit = options.limit ?? 5;
    assertLimit(limit);
    const threshold = options.threshold ?? SIMILAR_THRESHOLD;
    if (!Number.isFinite(threshold) || threshold < -1 || threshold > 1) throw new RangeError('threshold must be between -1 and 1');
    const vectors = store.documentMeanVectors();
    const byIdMap = new Map(vectors.map((v) => [v.documentId, v.vector]));
    let targetVector = byIdMap.get(target);
    let selfId: string | null = null;
    if (!targetVector) {
      targetVector = await provider.embedText(target, 'query');
    } else {
      selfId = target;
    }
    const scored: DocumentSimilarityResult[] = [];
    for (const entry of vectors) {
      if (entry.documentId === selfId) continue;
      const similarity = 1 - cosineDistance(targetVector, entry.vector);
      if (similarity < threshold) continue;
      const document = store.getDocument(entry.documentId);
      if (document) scored.push({ document, similarity });
    }
    scored.sort((a, b) => b.similarity - a.similarity);
    return scored.slice(0, limit);
  }

  /** Pairs of documents whose mean vectors are near-duplicates (default cosine ≥ 0.92). */
  export function documentDuplicatesOf(store: SQLiteStore, options: { limit?: number; threshold?: number } = {}): DocumentDuplicatePair[] {
    const limit = options.limit ?? 20;
    assertLimit(limit);
    const threshold = options.threshold ?? DUPLICATE_THRESHOLD;
    if (!Number.isFinite(threshold) || threshold < -1 || threshold > 1) throw new RangeError('threshold must be between -1 and 1');
    const vectors = store.documentMeanVectors();
    const pairs: DocumentDuplicatePair[] = [];
    for (let i = 0; i < vectors.length; i++) {
      for (let j = i + 1; j < vectors.length; j++) {
        const similarity = 1 - cosineDistance(vectors[i].vector, vectors[j].vector);
        if (similarity < threshold) continue;
        const a = store.getDocument(vectors[i].documentId);
        const b = store.getDocument(vectors[j].documentId);
        if (a && b) pairs.push({ aId: a.id, bId: b.id, a, b, similarity });
      }
    }
    pairs.sort((x, y) => y.similarity - x.similarity);
    return pairs.slice(0, limit);
  }
