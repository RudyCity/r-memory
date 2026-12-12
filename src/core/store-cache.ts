/**
 * Semantic-cache persistence (query -> response by embedding similarity).
 *
 * Mirrors the memories vector design: rows live in the cache table with
 * an optional vec0 twin, expired rows are reaped on lookup and on demand.
 * `SQLiteStore` delegates here.
 */

import type { PreparedStatement, SqliteDriver } from '../database/driver.js';
import { cosineDistance } from './scoring.js';
import { assertEmbeddingDimensions, decodeVector, encodeVector, toRowid } from './store-support.js';
import type { StoreTables } from './store-schema.js';

export class CacheStore {
  private stmts = new Map<string, PreparedStatement>();

  constructor(
    private db: SqliteDriver,
    private t: StoreTables,
    private dimensions: number,
    private vecLoaded: () => boolean,
    private readOnly = false,
  ) {}

  private stmt(sql: string): PreparedStatement {
    let statement = this.stmts.get(sql);
    if (!statement) {
      statement = this.db.prepare(sql);
      this.stmts.set(sql, statement);
      while (this.stmts.size > 512) {
        const oldest = this.stmts.keys().next().value;
        if (oldest === undefined) break;
        this.stmts.delete(oldest);
      }
    }
    return statement;
  }

    // --------------------------------------------------------------------- cache

  setCache(queryText: string, responseText: string, embedding: number[], ttlSeconds: number): void {
    assertEmbeddingDimensions(this.dimensions, embedding);
    if (!Number.isFinite(ttlSeconds) || ttlSeconds < 0) throw new RangeError('ttlSeconds must be a non-negative number');
    const t = this.t;
    const buffer = encodeVector(embedding);
    const createdAt = Math.floor(Date.now() / 1000);

    const runTx = this.db.transaction(() => {
      if (this.vecLoaded()) {
        const existing = this.stmt(`SELECT rowid FROM ${t.cache} WHERE query_text = ?`).get<{ rowid: number | bigint }>(queryText);
        if (existing) this.stmt(`DELETE FROM ${t.vecCache} WHERE rowid = ?`).run(toRowid(existing.rowid));
      }
      this.stmt(`
        INSERT INTO ${t.cache} (query_text, response_text, embedding, created_at, ttl_seconds)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(query_text) DO UPDATE SET
          response_text = excluded.response_text,
          embedding = excluded.embedding,
          created_at = excluded.created_at,
          ttl_seconds = excluded.ttl_seconds
      `).run(queryText, responseText, buffer, createdAt, ttlSeconds);

      if (this.vecLoaded()) {
        const actual = this.stmt(`SELECT rowid FROM ${t.cache} WHERE query_text = ?`).get<{ rowid: number | bigint }>(queryText);
        if (!actual) throw new Error('Failed to resolve cache rowid after upsert');
        this.stmt(`INSERT INTO ${t.vecCache} (rowid, embedding) VALUES (?, ?)`).run(toRowid(actual.rowid), buffer);
      }
    });
    runTx();
  }

  getCache(queryEmbedding: number[], threshold: number): string | null {
    assertEmbeddingDimensions(this.dimensions, queryEmbedding);
    if (!Number.isFinite(threshold) || threshold < 0) throw new RangeError('threshold must be a non-negative number');
    if (!this.readOnly) this.deleteExpiredCache();
    const t = this.t;
    const buffer = encodeVector(queryEmbedding);
    const now = Math.floor(Date.now() / 1000);
    const unexpired = `(created_at + ttl_seconds > ?)`;
    const countRow = this.stmt(`SELECT COUNT(*) AS c FROM ${t.cache} WHERE ${unexpired}`).get<{ c: number }>(now);
    if (!countRow || countRow.c === 0) return null;

    if (this.vecLoaded()) {
      const totalRow = this.stmt(`SELECT COUNT(*) AS c FROM ${t.cache}`).get<{ c: number }>();
      const rows = this.stmt(`
        SELECT c.response_text, v.distance
        FROM ${t.vecCache} v CROSS JOIN ${t.cache} c NOT INDEXED ON c.rowid = v.rowid
        WHERE v.embedding MATCH ? AND k = ? AND (c.created_at + c.ttl_seconds > ?)
      `).all<{ response_text: string; distance: number }>(buffer, totalRow?.c ?? 0, now);
      rows.sort((a, b) => a.distance - b.distance);
      const hit = rows.find((r) => r.distance <= threshold);
      return hit ? hit.response_text : null;
    }

    const rows = this.stmt(`SELECT response_text, embedding FROM ${t.cache} WHERE ${unexpired}`).all<{ response_text: string; embedding?: Uint8Array | null }>(now);
    const queryArr = new Float32Array(queryEmbedding);
    let best: string | null = null;
    let minDistance = Infinity;
    for (const row of rows) {
      if (!row.embedding) continue;
      const distance = cosineDistance(decodeVector(row.embedding), queryArr);
      if (distance < minDistance) {
        minDistance = distance;
        best = row.response_text;
      }
    }
    return best !== null && minDistance <= threshold ? best : null;
  }

  /** Reaps expired semantic-cache rows (also keeping the vec index in sync). Returns how many were removed. */
  deleteExpiredCache(): number {
    const t = this.t;
    const now = Math.floor(Date.now() / 1000);
    const runTx = this.db.transaction(() => {
      const before = this.stmt(`SELECT COUNT(*) AS c FROM ${t.cache}`).get<{ c: number }>()?.c ?? 0;
      this.db.exec(`DELETE FROM ${t.cache} WHERE created_at + ttl_seconds <= ${now}`);
      if (this.vecLoaded()) {
        this.db.exec(`DELETE FROM ${t.vecCache} WHERE rowid NOT IN (SELECT rowid FROM ${t.cache})`);
      }
      const after = this.stmt(`SELECT COUNT(*) AS c FROM ${t.cache}`).get<{ c: number }>()?.c ?? 0;
      return before - after;
    });
    return runTx();
  }

  clearCache(): void {
    const t = this.t;
    const runTx = this.db.transaction(() => {
      if (this.vecLoaded()) this.db.exec(`DELETE FROM ${t.vecCache}`);
      this.db.exec(`DELETE FROM ${t.cache}`);
    });
    runTx();
  }

}

