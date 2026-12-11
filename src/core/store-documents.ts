/**
 * Document persistence: the documents + chunks tables and chunk search.
 *
 * Documents are stored separately from memories (full text in
 * `documents`, per-chunk embeddings in `document_chunks`); the chunks FTS
 * table is kept in sync by triggers. `SQLiteStore` delegates here.
 */

import type { DocumentChunk, DocumentRecord, SkillRecord } from './types.js';
import type { PreparedStatement, SqliteDriver } from '../database/driver.js';
import { assertEmbeddingDimensions, buildFtsMatch, decodeVector, encodeVector, toRowid, type FtsMatchMode } from './store-support.js';
import { cosineDistance } from './scoring.js';
import type { StoreTables } from './store-schema.js';

export interface ChunkInsert {
  id: string;
  chunkIndex: number;
  heading: string | null;
  content: string;
  charStart?: number | null;
  charEnd?: number | null;
  embedding: number[] | null;
  isParent: boolean;
  parentId: string | null;
}

export interface DocumentRecordInsert {
  id: string;
  title: string;
  content: string;
  metadata: Record<string, unknown>;
  contentType: string;
  createdAt: number;
  updatedAt: number;
}

export class DocumentStore {
  private stmts = new Map<string, PreparedStatement>();

  constructor(
    private db: SqliteDriver,
    private t: StoreTables,
    private dimensions: number,
    private vecLoaded: () => boolean,
  ) {}

  private stmt(sql: string): PreparedStatement {
    let statement = this.stmts.get(sql);
    if (!statement) {
      statement = this.db.prepare(sql);
      this.stmts.set(sql, statement);
    }
    return statement;
  }

  private requireLimit(limit: number): void {
    if (!Number.isSafeInteger(limit) || limit < 1) {
      throw new RangeError('limit must be a positive integer');
    }
  }

  private changesOf(result: unknown): number {
    if (result && typeof result === 'object' && 'changes' in result) {
      const changes = (result as { changes: unknown }).changes;
      return typeof changes === 'number' || typeof changes === 'bigint' ? Number(changes) : 0;
    }
    return 0;
  }

    // ----------------------------------------------------------------- documents

  insertDocumentWithChunks(
    record: { id: string; title: string; content: string; metadata: Record<string, unknown>; contentType: string; createdAt: number; updatedAt: number },
    chunks: ChunkInsert[],
  ): void {
    const t = this.t;
    const runTx = this.db.transaction(() => {
      this.stmt(`
        INSERT INTO ${t.documents} (id, title, content, metadata, content_type, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET title = excluded.title, content = excluded.content,
          metadata = excluded.metadata, content_type = excluded.content_type, updated_at = excluded.updated_at
      `).run(record.id, record.title, record.content, JSON.stringify(record.metadata), record.contentType, record.createdAt, record.updatedAt);
      if (this.vecLoaded()) {
        this.stmt(`DELETE FROM ${t.vecChunks} WHERE rowid IN (SELECT rowid FROM ${t.chunks} WHERE document_id = ?)`).run(record.id);
      }
      this.stmt(`DELETE FROM ${t.chunks} WHERE document_id = ?`).run(record.id);
      const insert = this.db.prepare(
        `INSERT INTO ${t.chunks} (id, document_id, chunk_index, heading, content, embedding, is_parent, parent_id, char_start, char_end, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      );
      const now = Date.now();
      for (const chunk of chunks) {
        insert.run(
          chunk.id,
          record.id,
          chunk.chunkIndex,
          chunk.heading,
          chunk.content,
          chunk.embedding ? encodeVector(chunk.embedding) : null,
          chunk.isParent ? 1 : 0,
          chunk.parentId,
          chunk.charStart ?? null,
          chunk.charEnd ?? null,
          now,
        );
        if (chunk.embedding && !chunk.isParent && this.vecLoaded()) {
          const row = this.stmt(`SELECT rowid FROM ${t.chunks} WHERE id = ?`).get<{ rowid: number | bigint }>(chunk.id);
          if (row) {
            this.stmt(`INSERT OR IGNORE INTO ${t.vecChunks} (rowid, embedding) VALUES (?, ?)`).run(toRowid(row.rowid), encodeVector(chunk.embedding));
          }
        }
      }
    });
    runTx();
  }

  private toDocumentRecord(row: { id: string; title: string; content: string; metadata: string; content_type: string; created_at: number; updated_at: number }, chunkCount?: number): DocumentRecord {
    return {
      id: row.id,
      title: row.title,
      content: row.content,
      metadata: JSON.parse(row.metadata) as Record<string, unknown>,
      contentType: row.content_type,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
      ...(chunkCount !== undefined ? { chunkCount } : {}),
    };
  }

  getDocument(id: string): DocumentRecord | null {
    const t = this.t;
    const row = this.stmt(
      `SELECT d.id, d.title, d.content, d.metadata, d.content_type, d.created_at, d.updated_at,
              (SELECT COUNT(*) FROM ${t.chunks} c WHERE c.document_id = d.id) AS c FROM ${t.documents} d WHERE d.id = ?`,
    ).get<{ id: string; title: string; content: string; metadata: string; content_type: string; created_at: number; updated_at: number; c: number }>(id);
    return row ? this.toDocumentRecord(row, row.c) : null;
  }

  listDocuments(limit = 100, offset = 0): DocumentRecord[] {
    this.requireLimit(limit);
    const t = this.t;
    return this.stmt(
      `SELECT d.id, d.title, d.content, d.metadata, d.content_type, d.created_at, d.updated_at,
              (SELECT COUNT(*) FROM ${t.chunks} c WHERE c.document_id = d.id) AS c
       FROM ${t.documents} d ORDER BY d.updated_at DESC LIMIT ? OFFSET ?`,
    )
      .all<{ id: string; title: string; content: string; metadata: string; content_type: string; created_at: number; updated_at: number; c: number }>(limit, offset)
      .map((row) => this.toDocumentRecord(row, row.c));
  }

  deleteDocument(id: string): boolean {
    const runTx = this.db.transaction(() => {
      if (this.vecLoaded()) {
        this.stmt(`DELETE FROM ${this.t.vecChunks} WHERE rowid IN (SELECT rowid FROM ${this.t.chunks} WHERE document_id = ?)`).run(id);
      }
      this.stmt(`DELETE FROM ${this.t.chunks} WHERE document_id = ?`).run(id);
      return this.changesOf(this.stmt(`DELETE FROM ${this.t.documents} WHERE id = ?`).run(id));
    });
    return runTx() > 0;
  }

  private toChunk(row: { id: string; document_id: string; chunk_index: number; heading: string | null; content: string; is_parent: number; parent_id: string | null; created_at: number; char_start?: number | null; char_end?: number | null }): DocumentChunk {
    return {
      id: row.id,
      documentId: row.document_id,
      chunkIndex: row.chunk_index,
      heading: row.heading,
      content: row.content,
      charStart: row.char_start ?? null,
      charEnd: row.char_end ?? null,
      isParent: row.is_parent === 1,
      parentId: row.parent_id,
      createdAt: row.created_at,
    };
  }

  getChunk(id: string): DocumentChunk | null {
    const row = this.stmt(
      `SELECT id, document_id, chunk_index, heading, content, is_parent, parent_id, char_start, char_end, created_at FROM ${this.t.chunks} WHERE id = ?`,
    ).get<{ id: string; document_id: string; chunk_index: number; heading: string | null; content: string; is_parent: number; parent_id: string | null; created_at: number }>(id);
    return row ? this.toChunk(row) : null;
  }

  /** Non-parent chunks with decodable embeddings, for semantic document search. */
  listSearchableChunks(): Array<{ chunk: DocumentChunk; embedding: number[] }> {
    const rows = this.stmt(
      `SELECT id, document_id, chunk_index, heading, content, embedding, is_parent, parent_id, char_start, char_end, created_at FROM ${this.t.chunks} WHERE is_parent = 0 AND embedding IS NOT NULL`,
    ).all<{ id: string; document_id: string; chunk_index: number; heading: string | null; content: string; embedding: Uint8Array; is_parent: number; parent_id: string | null; created_at: number }>();
    const out: Array<{ chunk: DocumentChunk; embedding: number[] }> = [];
    for (const row of rows) {
      try {
        out.push({ chunk: this.toChunk(row), embedding: Array.from(decodeVector(row.embedding)) });
      } catch {
        /* skip corrupt chunk vectors */
      }
    }
    return out;
  }

  queryChunksLexical(
    text: string,
    limit: number,
    mode: FtsMatchMode = 'and',
    contentType?: string,
  ): Array<{ chunk: DocumentChunk; document: DocumentRecord; score: number }> {
    this.requireLimit(limit);
    const match = buildFtsMatch(text, mode);
    if (match === null) return [];
    const t = this.t;
    const typeClause = contentType !== undefined ? ' AND d.content_type = ?' : ` AND d.content_type != 'skill'`;
    const rows = this.stmt(`
      SELECT c.id, c.document_id, c.chunk_index, c.heading, c.content, c.is_parent, c.parent_id, c.char_start, c.char_end, c.created_at,
             d.title, d.content AS doc_content, d.metadata, d.content_type, d.created_at AS doc_created, d.updated_at AS doc_updated,
             bm25(${t.chunksFts}) AS score
      FROM ${t.chunksFts} f
      JOIN ${t.chunks} c ON c.rowid = f.rowid
      JOIN ${t.documents} d ON d.id = c.document_id
      WHERE f.content MATCH ? AND c.is_parent = 0${typeClause}
      ORDER BY score ASC LIMIT ?
    `).all<{
      id: string; document_id: string; chunk_index: number; heading: string | null; content: string;
      is_parent: number; parent_id: string | null; char_start: number | null; char_end: number | null; created_at: number;
      title: string; doc_content: string; metadata: string; content_type: string; doc_created: number; doc_updated: number;
      score: number;
    }>(match, ...(contentType !== undefined ? [contentType] : []), limit);
    return rows.map((row) => ({
      chunk: this.toChunk(row),
      document: this.toDocumentRecord({
        id: row.document_id,
        title: row.title,
        content: row.doc_content,
        metadata: row.metadata,
        content_type: row.content_type,
        created_at: row.doc_created,
        updated_at: row.doc_updated,
      }),
      score: row.score,
    }));
  }

  /**
   * Semantic chunk search. Native path uses the vec0 chunk index; the
   * fallback path scans embedding BLOBs with exact JS cosine (identical
   * distances). Parent chunks never rank.
   */
  queryChunksVector(
    queryEmbedding: number[],
    limit: number,
    contentType?: string,
  ): Array<{ chunk: DocumentChunk; document: DocumentRecord; distance: number; similarity: number }> {
    assertEmbeddingDimensions(this.dimensions, queryEmbedding);
    this.requireLimit(limit);
    const t = this.t;

    if (this.vecLoaded()) {
      // With a content-type filter, vec0's k applies before the filter, so
      // scan the whole index and slice after sorting (exact results).
      // The fast k=limit path is only exact when no skill documents exist
      // to be crowded out by the implicit skill exclusion.
      const vecTotal = this.countVecChunks();
      const hasSkills = contentType === undefined && this.countSkillDocuments() > 0;
      const k = contentType !== undefined || hasSkills ? vecTotal : limit;
      const typeClause = contentType !== undefined ? ' AND d.content_type = ?' : ` AND d.content_type != 'skill'`;
      const rows = this.stmt(`
        SELECT c.id, c.document_id, c.chunk_index, c.heading, c.content, c.is_parent, c.parent_id, c.char_start, c.char_end, c.created_at,
               d.title, d.content AS doc_content, d.metadata, d.content_type, d.created_at AS doc_created, d.updated_at AS doc_updated,
               v.distance
        FROM ${t.vecChunks} v
        JOIN ${t.chunks} c ON c.rowid = v.rowid
        JOIN ${t.documents} d ON d.id = c.document_id
        WHERE v.embedding MATCH ? AND k = ? AND c.is_parent = 0${typeClause}
        ORDER BY v.distance ASC
      `).all<{
        id: string; document_id: string; chunk_index: number; heading: string | null; content: string;
        is_parent: number; parent_id: string | null; char_start: number | null; char_end: number | null; created_at: number;
        title: string; doc_content: string; metadata: string; content_type: string; doc_created: number; doc_updated: number;
        distance: number;
      }>(encodeVector(queryEmbedding), k, ...(contentType !== undefined ? [contentType] : []));
      return rows.slice(0, limit).map((row) => ({
        chunk: this.toChunk(row),
        document: this.toDocumentRecord({
          id: row.document_id,
          title: row.title,
          content: row.doc_content,
          metadata: row.metadata,
          content_type: row.content_type,
          created_at: row.doc_created,
          updated_at: row.doc_updated,
        }),
        distance: row.distance,
        similarity: 1 - row.distance,
      }));
    }

    const queryArr = new Float32Array(queryEmbedding);
    const documents = new Map<string, DocumentRecord>();
    const scored = this.listSearchableChunks()
      .map((entry) => ({ ...entry, distance: cosineDistance(entry.embedding, queryArr) }))
      .flatMap((entry) => {
        let document = documents.get(entry.chunk.documentId);
        if (!document) {
          const fetched = this.getDocument(entry.chunk.documentId);
          if (!fetched) return [];
          document = fetched;
          documents.set(entry.chunk.documentId, fetched);
        }
        if (contentType !== undefined ? document.contentType !== contentType : document.contentType === 'skill') return [];
        return [{ chunk: entry.chunk, document, distance: entry.distance, similarity: 1 - entry.distance }];
      })
      .sort((a, b) => a.distance - b.distance);
    return scored.slice(0, limit);
  }

  private countVecChunks(): number {
    return this.stmt(`SELECT COUNT(*) AS c FROM ${this.t.vecChunks}`).get<{ c: number }>()?.c ?? 0;
  }

  private countSkillDocuments(): number {
    return this.stmt(`SELECT COUNT(*) AS c FROM ${this.t.documents} WHERE content_type = 'skill'`).get<{ c: number }>()?.c ?? 0;
  }

  // -------------------------------------------------------------------- skills

  upsertSkill(record: SkillRecord): void {
    this.stmt(`
      INSERT INTO ${this.t.skills} (slug, name, source_path, content_hash, file_count, total_bytes, indexed_at, updated_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(slug) DO UPDATE SET name = excluded.name, source_path = excluded.source_path,
        content_hash = excluded.content_hash, file_count = excluded.file_count,
        total_bytes = excluded.total_bytes, updated_at = excluded.updated_at
    `).run(
      record.slug,
      record.name,
      record.sourcePath,
      record.contentHash,
      record.fileCount,
      record.totalBytes,
      record.indexedAt,
      record.updatedAt,
    );
  }

  private toSkillRecord(row: { slug: string; name: string; source_path: string; content_hash: string; file_count: number; total_bytes: number; indexed_at: number; updated_at: number }): SkillRecord {
    return {
      slug: row.slug,
      name: row.name,
      sourcePath: row.source_path,
      contentHash: row.content_hash,
      fileCount: row.file_count,
      totalBytes: row.total_bytes,
      indexedAt: row.indexed_at,
      updatedAt: row.updated_at,
    };
  }

  getSkillRecord(slug: string): SkillRecord | null {
    const row = this.stmt(
      `SELECT slug, name, source_path, content_hash, file_count, total_bytes, indexed_at, updated_at FROM ${this.t.skills} WHERE slug = ?`,
    ).get<{ slug: string; name: string; source_path: string; content_hash: string; file_count: number; total_bytes: number; indexed_at: number; updated_at: number }>(slug);
    return row ? this.toSkillRecord(row) : null;
  }

  listSkillRecords(): SkillRecord[] {
    return this.stmt(
      `SELECT slug, name, source_path, content_hash, file_count, total_bytes, indexed_at, updated_at FROM ${this.t.skills} ORDER BY slug ASC`,
    )
      .all<{ slug: string; name: string; source_path: string; content_hash: string; file_count: number; total_bytes: number; indexed_at: number; updated_at: number }>()
      .map((row) => this.toSkillRecord(row));
  }

  documentIdsWithPrefix(prefix: string): string[] {
    const escaped = prefix.replace(/\\/g, '\\\\').replace(/%/g, '\\%').replace(/_/g, '\\_');
    return this.stmt(`SELECT id FROM ${this.t.documents} WHERE id LIKE ? ESCAPE '\\' ORDER BY id ASC`)
      .all<{ id: string }>(`${escaped}%`)
      .map((r) => r.id);
  }

  listDocumentChunks(documentId: string): DocumentChunk[] {
    return this.stmt(
      `SELECT id, document_id, chunk_index, heading, content, is_parent, parent_id, char_start, char_end, created_at FROM ${this.t.chunks} WHERE document_id = ? ORDER BY chunk_index ASC`,
    )
      .all<{ id: string; document_id: string; chunk_index: number; heading: string | null; content: string; is_parent: number; parent_id: string | null; created_at: number }>(documentId)
      .map((row) => this.toChunk(row));
  }

}

