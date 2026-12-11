/**
 * Document persistence: the documents + chunks tables and chunk search.
 *
 * Documents are stored separately from memories (full text in
 * `documents`, per-chunk embeddings in `document_chunks`); the chunks FTS
 * table is kept in sync by triggers. `SQLiteStore` delegates here.
 */

import type { DocumentChunk, DocumentRecord } from './types.js';
import type { PreparedStatement, SqliteDriver } from '../database/driver.js';
import { buildFtsMatch, decodeVector, encodeVector, type FtsMatchMode } from './store-support.js';
import type { StoreTables } from './store-schema.js';

export interface ChunkInsert {
  id: string;
  chunkIndex: number;
  heading: string | null;
  content: string;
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
      this.stmt(`DELETE FROM ${t.chunks} WHERE document_id = ?`).run(record.id);
      const insert = this.db.prepare(
        `INSERT INTO ${t.chunks} (id, document_id, chunk_index, heading, content, embedding, is_parent, parent_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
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
          now,
        );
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
      this.stmt(`DELETE FROM ${this.t.chunks} WHERE document_id = ?`).run(id);
      return this.changesOf(this.stmt(`DELETE FROM ${this.t.documents} WHERE id = ?`).run(id));
    });
    return runTx() > 0;
  }

  private toChunk(row: { id: string; document_id: string; chunk_index: number; heading: string | null; content: string; is_parent: number; parent_id: string | null; created_at: number }): DocumentChunk {
    return {
      id: row.id,
      documentId: row.document_id,
      chunkIndex: row.chunk_index,
      heading: row.heading,
      content: row.content,
      isParent: row.is_parent === 1,
      parentId: row.parent_id,
      createdAt: row.created_at,
    };
  }

  getChunk(id: string): DocumentChunk | null {
    const row = this.stmt(
      `SELECT id, document_id, chunk_index, heading, content, is_parent, parent_id, created_at FROM ${this.t.chunks} WHERE id = ?`,
    ).get<{ id: string; document_id: string; chunk_index: number; heading: string | null; content: string; is_parent: number; parent_id: string | null; created_at: number }>(id);
    return row ? this.toChunk(row) : null;
  }

  /** Non-parent chunks with decodable embeddings, for semantic document search. */
  listSearchableChunks(): Array<{ chunk: DocumentChunk; embedding: number[] }> {
    const rows = this.stmt(
      `SELECT id, document_id, chunk_index, heading, content, embedding, is_parent, parent_id, created_at FROM ${this.t.chunks} WHERE is_parent = 0 AND embedding IS NOT NULL`,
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

  queryChunksLexical(text: string, limit: number, mode: FtsMatchMode = 'and'): Array<{ chunk: DocumentChunk; document: DocumentRecord; score: number }> {
    this.requireLimit(limit);
    const match = buildFtsMatch(text, mode);
    if (match === null) return [];
    const t = this.t;
    const rows = this.stmt(`
      SELECT c.id, c.document_id, c.chunk_index, c.heading, c.content, c.is_parent, c.parent_id, c.created_at,
             d.title, d.content AS doc_content, d.metadata, d.content_type, d.created_at AS doc_created, d.updated_at AS doc_updated,
             bm25(${t.chunksFts}) AS score
      FROM ${t.chunksFts} f
      JOIN ${t.chunks} c ON c.rowid = f.rowid
      JOIN ${t.documents} d ON d.id = c.document_id
      WHERE f.content MATCH ? AND c.is_parent = 0
      ORDER BY score ASC LIMIT ?
    `).all<{
      id: string; document_id: string; chunk_index: number; heading: string | null; content: string;
      is_parent: number; parent_id: string | null; created_at: number;
      title: string; doc_content: string; metadata: string; content_type: string; doc_created: number; doc_updated: number;
      score: number;
    }>(match, limit);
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

  listDocumentChunks(documentId: string): DocumentChunk[] {
    return this.stmt(
      `SELECT id, document_id, chunk_index, heading, content, is_parent, parent_id, created_at FROM ${this.t.chunks} WHERE document_id = ? ORDER BY chunk_index ASC`,
    )
      .all<{ id: string; document_id: string; chunk_index: number; heading: string | null; content: string; is_parent: number; parent_id: string | null; created_at: number }>(documentId)
      .map((row) => this.toChunk(row));
  }

}

