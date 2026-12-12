/**
 * Memory write path extracted from SQLiteStore: batch upserts with vec0
 * dual-write, tag replacement, and partial updates. SQLiteStore delegates
 * here; the shared prepared-statement cache/closed-guard is injected.
 */

import type { MemoryInsert } from './types.js';
import type { PreparedStatement, SqlParam, SqliteDriver } from '../database/driver.js';
import { assertEmbeddingDimensions, contentValueHash, encodeVector, sourceHashFor, toRowid, trustScoreFor } from './store-support.js';
import type { MemoryPatch } from './store.js';
import type { StoreTables } from './store-schema.js';
import type { AnnIndex } from './ann.js';

export class MemoryWriteStore {
  constructor(
    private db: SqliteDriver,
    private t: StoreTables,
    private dimensions: number,
    private vecLoaded: () => boolean,
    private stmtFn: (sql: string) => PreparedStatement,
    private annRef: { current: AnnIndex | null },
  ) {}

  private stmt(sql: string): PreparedStatement {
    return this.stmtFn(sql);
  }

insertMemory(row: MemoryInsert): void {
    this.insertMemories([row]);
  }

  /** Atomically upserts many rows in a single transaction (validate-all-first). */
  insertMemories(rows: MemoryInsert[]): void {
    if (rows.length === 0) return;
    for (const row of rows) {
      if (typeof row.id !== 'string' || row.id.length === 0) throw new TypeError('Memory id must be a non-empty string');
      if (typeof row.content !== 'string') throw new TypeError('Memory content must be a string');
      // Null embedding = deferred-embed row; embedded later by embedPending().
      if (row.embedding !== null) assertEmbeddingDimensions(this.dimensions, row.embedding);
    }
    const now = Date.now();
    const runTx = this.db.transaction(() => {
      for (const row of rows) this.upsertOne(row, now);
    });
    runTx();
  }

  private upsertOne(row: MemoryInsert, now: number): void {
    const t = this.t;
    const buffer = row.embedding !== null ? encodeVector(row.embedding) : null;
    const metadataStr = JSON.stringify(row.metadata ?? {});
    const createdAt = row.createdAt ?? now;
    const updatedAt = row.updatedAt ?? now;
    const authorType = row.authorType ?? 'agent';
    const sourceType = row.sourceType ?? 'user';
    const memoryType = row.memoryType ?? 'fact';
    const trustScore = row.trustScore ?? trustScoreFor(sourceType, authorType, row.pinned === true);
    const sourceHash =
      row.sourceHash ??
      sourceHashFor({
        content: row.content,
        author: row.author ?? null,
        authorType,
        source: row.source ?? null,
        sourceType,
        createdAt,
        memoryType,
      });

    if (this.vecLoaded()) {
      const existing = this.stmt(`SELECT rowid FROM ${t.memories} WHERE id = ?`).get<{ rowid: number | bigint }>(row.id);
      if (existing) {
        this.stmt(`DELETE FROM ${t.vec} WHERE rowid = ?`).run(toRowid(existing.rowid));
        this.stmt(`DELETE FROM ${t.vecQuantized} WHERE rowid = ?`).run(toRowid(existing.rowid));
      }
    }

    this.stmt(`
      INSERT INTO ${t.memories} (id, content, metadata, embedding, created_at, updated_at, memory_type, importance, pinned,
        author, author_type, source, source_type, slug, access_count, recall_count, last_accessed_at, deprecated_at,
        valid_from, valid_until, content_hash, tags_text, entities, category, source_hash, trust_score)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET
        content = excluded.content,
        metadata = excluded.metadata,
        embedding = excluded.embedding,
        created_at = excluded.created_at,
        updated_at = excluded.updated_at,
        memory_type = excluded.memory_type,
        importance = excluded.importance,
        pinned = excluded.pinned,
        author = excluded.author,
        author_type = excluded.author_type,
        source = excluded.source,
        source_type = excluded.source_type,
        slug = excluded.slug,
        deprecated_at = NULL,
        valid_from = excluded.valid_from,
        valid_until = excluded.valid_until,
        content_hash = excluded.content_hash,
        tags_text = excluded.tags_text,
        entities = excluded.entities,
        category = excluded.category,
        source_hash = excluded.source_hash,
        trust_score = excluded.trust_score
    `).run(
      row.id,
      row.content,
      metadataStr,
      buffer,
      createdAt,
      updatedAt,
      memoryType,
      row.importance ?? 0.5,
      row.pinned ? 1 : 0,
      row.author ?? null,
      authorType,
      row.source ?? null,
      sourceType,
      row.slug ?? null,
      row.validFrom ?? null,
      row.validUntil ?? null,
      contentValueHash(row.content),
      (row.tags ?? []).join(' '),
      JSON.stringify(row.entities ?? []),
      row.category ?? null,
      sourceHash,
      trustScore,
    );

    let actualRowid: number | bigint | null = null;
    if (buffer !== null && this.vecLoaded()) {
      const actual = this.stmt(`SELECT rowid FROM ${t.memories} WHERE id = ?`).get<{ rowid: number | bigint }>(row.id);
      if (!actual) throw new Error('Failed to resolve memory rowid after upsert');
      actualRowid = actual.rowid;
      this.stmt(`INSERT INTO ${t.vec} (rowid, embedding) VALUES (?, ?)`).run(toRowid(actual.rowid), buffer);
      this.stmt(`INSERT INTO ${t.vecQuantized} (rowid, embedding) SELECT ?, vec_quantize_int8(?, 'unit')`).run(toRowid(actual.rowid), buffer);
    }
    if (buffer !== null && row.embedding !== null && this.annRef.current) {
      const rowid = actualRowid ?? this.stmt(`SELECT rowid FROM ${t.memories} WHERE id = ?`).get<{ rowid: number | bigint }>(row.id)?.rowid;
      if (rowid !== undefined && rowid !== null) {
        this.annRef.current.add(BigInt(rowid), new Float32Array(row.embedding));
      }
    }

    this.replaceTags(row.id, row.tags ?? []);
  }

  private replaceTags(memoryId: string, tags: string[]): void {
    this.stmt(`DELETE FROM ${this.t.tags} WHERE memory_id = ?`).run(memoryId);
    const insert = this.db.prepare(`INSERT OR IGNORE INTO ${this.t.tags} (memory_id, tag) VALUES (?, ?)`);
    for (const tag of tags) insert.run(memoryId, tag);
  }

  /** Partial update; never touches created_at or access counters. Returns false when the id is unknown. */
  updateMemory(id: string, patch: MemoryPatch): boolean {
    const existing = this.stmt(`SELECT rowid, embedding FROM ${this.t.memories} WHERE id = ?`).get<{ rowid: number | bigint; embedding: Uint8Array | null }>(id);
    if (!existing) return false;

    const sets: string[] = ['updated_at = ?'];
    const params: SqlParam[] = [patch.updatedAt !== undefined && Number.isFinite(patch.updatedAt) && patch.updatedAt >= 0 ? Math.trunc(patch.updatedAt) : Date.now()];
    if (patch.content !== undefined) {
      sets.push('content = ?');
      params.push(patch.content);
      sets.push('content_hash = ?');
      params.push(contentValueHash(patch.content));
    }
    if (patch.embedding !== undefined) {
      assertEmbeddingDimensions(this.dimensions, patch.embedding);
      sets.push('embedding = ?');
      params.push(encodeVector(patch.embedding));
    }
    if (patch.metadata !== undefined) {
      sets.push('metadata = ?');
      params.push(JSON.stringify(patch.metadata));
    }
    if (patch.memoryType !== undefined) {
      sets.push('memory_type = ?');
      params.push(patch.memoryType);
    }
    if (patch.importance !== undefined) {
      sets.push('importance = ?');
      params.push(patch.importance);
    }
    if (patch.pinned !== undefined) {
      sets.push('pinned = ?');
      params.push(patch.pinned ? 1 : 0);
    }
    if (patch.author !== undefined) {
      sets.push('author = ?');
      params.push(patch.author);
    }
    if (patch.authorType !== undefined) {
      sets.push('author_type = ?');
      params.push(patch.authorType);
    }
    if (patch.source !== undefined) {
      sets.push('source = ?');
      params.push(patch.source);
    }
    if (patch.sourceType !== undefined) {
      sets.push('source_type = ?');
      params.push(patch.sourceType);
    }
    if (patch.slug !== undefined) {
      sets.push('slug = ?');
      params.push(patch.slug);
    }
    if (patch.validFrom !== undefined) {
      sets.push('valid_from = ?');
      params.push(patch.validFrom);
    }
    if (patch.validUntil !== undefined) {
      sets.push('valid_until = ?');
      params.push(patch.validUntil);
    }
    if (patch.entities !== undefined) {
      sets.push('entities = ?');
      params.push(JSON.stringify(patch.entities));
    }
    if (patch.category !== undefined) {
      sets.push('category = ?');
      params.push(patch.category);
    }
    if (patch.trustScore !== undefined) {
      sets.push('trust_score = ?');
      params.push(patch.trustScore);
    }
    if (patch.sourceHash !== undefined) {
      sets.push('source_hash = ?');
      params.push(patch.sourceHash);
    }
    if (patch.tags !== undefined) {
      sets.push('tags_text = ?');
      params.push(patch.tags.join(' '));
    }

    const runTx = this.db.transaction(() => {
      if (patch.embedding !== undefined && this.vecLoaded()) {
        this.stmt(`DELETE FROM ${this.t.vec} WHERE rowid = ?`).run(toRowid(existing.rowid));
        this.stmt(`DELETE FROM ${this.t.vecQuantized} WHERE rowid = ?`).run(toRowid(existing.rowid));
      }
      this.stmt(`UPDATE ${this.t.memories} SET ${sets.join(', ')} WHERE id = ?`).run(...params, id);
      if (patch.embedding !== undefined && this.vecLoaded()) {
        const encoded = encodeVector(patch.embedding);
        this.stmt(`INSERT INTO ${this.t.vec} (rowid, embedding) VALUES (?, ?)`).run(toRowid(existing.rowid), encoded);
        this.stmt(`INSERT INTO ${this.t.vecQuantized} (rowid, embedding) SELECT ?, vec_quantize_int8(?, 'unit')`).run(toRowid(existing.rowid), encoded);
      }
      if (patch.embedding !== undefined) {
        this.annRef.current?.add(BigInt(existing.rowid), new Float32Array(patch.embedding));
      }
      if (patch.tags !== undefined) this.replaceTags(id, patch.tags);
    });
    runTx();
    return true;
  }
}
