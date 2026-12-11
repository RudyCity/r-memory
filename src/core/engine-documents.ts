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
import { basename } from 'node:path';
import type { DocumentIngestOptions, DocumentSearchResult, EmbeddingProvider, PrivacyMode } from './types.js';
import type { ChunkInsert, SQLiteStore } from './store.js';
import { chunkTextDetailed, chunkTextParentChildDetailed, extractTextFromBuffer } from './documents.js';
import { detectSecretKinds, maskSecrets } from './privacy.js';
import { SecretDetectedError } from '../errors.js';

const MAX_LIMIT = 10000;

function assertLimit(limit: number): void {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > MAX_LIMIT) {
    throw new RangeError(`limit must be an integer between 1 and ${MAX_LIMIT}`);
  }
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
  const now = Date.now();
  const rows: ChunkInsert[] = [];
  const chunkIds: string[] = [];

  if (options.parentChild) {
    const parentChunkSize = options.parentChunkSize ?? 1000;
    const parentChunkOverlap = options.parentChunkOverlap ?? Math.min(200, Math.floor(parentChunkSize * 0.2));
    const parentChildData = chunkTextParentChildDetailed(text, parentChunkSize, parentChunkOverlap, chunkSize, chunkOverlap);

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
    const chunks = chunkTextDetailed(text, chunkSize, chunkOverlap);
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
    { id: docId, title, content: text, metadata: customMetadata, contentType: options.type, createdAt: now, updatedAt: now },
    rows,
  );
  return chunkIds;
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
