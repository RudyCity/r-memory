/**
 * Tags, append-only timeline, and tombstone persistence.
 * `SQLiteStore` delegates here; the timeline deliberately has no
 * foreign-key cascade so audit rows survive hard deletion.
 */

import type { TimelineEvent, Tombstone } from './types.js';
import type { PreparedStatement, SqliteDriver } from '../database/driver.js';
import type { StoreTables } from './store-schema.js';
import { timelineChainHash } from './store-support.js';

export class AuditStore {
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
      while (this.stmts.size > 512) {
        const oldest = this.stmts.keys().next().value;
        if (oldest === undefined) break;
        this.stmts.delete(oldest);
      }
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

    // --------------------------------------------------------------------- tags

  listTags(): Array<{ name: string; count: number }> {
    return this.stmt(`SELECT tag AS name, COUNT(*) AS count FROM ${this.t.tags} GROUP BY tag ORDER BY count DESC, tag ASC`).all();
  }

  /** Recomputes the denormalized FTS tags_text for the given memories. */
  private refreshTagsText(memoryIds: string[]): void {
    const update = this.db.prepare(`
      UPDATE ${this.t.memories} SET tags_text = COALESCE((
        SELECT group_concat(tag, ' ') FROM (SELECT tag FROM ${this.t.tags} WHERE memory_id = ? ORDER BY tag)
      ), '') WHERE id = ?
    `);
    for (const id of memoryIds) update.run(id, id);
  }

  renameTag(from: string, to: string): number {
    const run = this.db.transaction(() => {
      const affected = this.stmt(`SELECT memory_id FROM ${this.t.tags} WHERE tag = ?`).all<{ memory_id: string }>(from).map((r) => r.memory_id);
      const insert = this.db.prepare(`INSERT OR IGNORE INTO ${this.t.tags} (memory_id, tag) SELECT memory_id, ? FROM ${this.t.tags} WHERE tag = ?`);
      insert.run(to, from);
      const del = this.stmt(`DELETE FROM ${this.t.tags} WHERE tag = ?`).run(from);
      this.refreshTagsText(affected);
      return this.changesOf(del);
    });
    return run();
  }

  deleteTag(tag: string): number {
    const run = this.db.transaction(() => {
      const affected = this.stmt(`SELECT memory_id FROM ${this.t.tags} WHERE tag = ?`).all<{ memory_id: string }>(tag).map((r) => r.memory_id);
      const deleted = this.changesOf(this.stmt(`DELETE FROM ${this.t.tags} WHERE tag = ?`).run(tag));
      this.refreshTagsText(affected);
      return deleted;
    });
    return run();
  }

  // ------------------------------------------------------------------ timeline

  appendTimeline(memoryId: string, type: string, metadata: Record<string, unknown> = {}): void {
    const createdAt = Date.now();
    const metadataJson = JSON.stringify(metadata);
    let prevHash: string | null = null;
    try {
      prevHash =
        this.stmt(`SELECT chain_hash FROM ${this.t.timeline} WHERE memory_id = ? ORDER BY seq DESC LIMIT 1`).get<{
          chain_hash: string | null;
        }>(memoryId)?.chain_hash ?? null;
    } catch {
      prevHash = null;
    }
    const chainHash = timelineChainHash(prevHash, memoryId, type, metadataJson, createdAt);
    try {
      this.stmt(`INSERT INTO ${this.t.timeline} (memory_id, type, metadata, created_at, chain_hash) VALUES (?, ?, ?, ?, ?)`).run(
        memoryId,
        type,
        metadataJson,
        createdAt,
        chainHash,
      );
    } catch {
      this.stmt(`INSERT INTO ${this.t.timeline} (memory_id, type, metadata, created_at) VALUES (?, ?, ?, ?)`).run(
        memoryId,
        type,
        metadataJson,
        createdAt,
      );
    }
  }

  listTimeline(memoryId: string, limit = 50): TimelineEvent[] {
    this.requireLimit(limit);
    return this.stmt(
      `SELECT seq, memory_id, type, metadata, created_at, chain_hash FROM ${this.t.timeline} WHERE memory_id = ? ORDER BY seq DESC LIMIT ?`,
    )
      .all<{ seq: number; memory_id: string; type: string; metadata: string; created_at: number; chain_hash: string | null }>(memoryId, limit)
      .map((r) => ({ id: r.seq, memoryId: r.memory_id, type: r.type, metadata: JSON.parse(r.metadata) as Record<string, unknown>, createdAt: r.created_at, chainHash: r.chain_hash ?? null }));
  }

  /**
   * Timeline events with `seq > sinceSeq`, oldest first (delta-sync
   * path). The sync watermark protocol only needs the affected memory
   * ids and the max seq scanned, so callers dedupe ids themselves.
   */
  listTimelineSince(sinceSeq: number, limit: number): TimelineEvent[] {
    if (!Number.isSafeInteger(sinceSeq) || sinceSeq < 0) {
      throw new RangeError('sinceSeq must be a non-negative integer');
    }
    this.requireLimit(limit);
    return this.stmt(
      `SELECT seq, memory_id, type, metadata, created_at, chain_hash FROM ${this.t.timeline} WHERE seq > ? ORDER BY seq ASC LIMIT ?`,
    )
      .all<{ seq: number; memory_id: string; type: string; metadata: string; created_at: number; chain_hash: string | null }>(sinceSeq, limit)
      .map((r) => ({ id: r.seq, memoryId: r.memory_id, type: r.type, metadata: JSON.parse(r.metadata) as Record<string, unknown>, createdAt: r.created_at, chainHash: r.chain_hash ?? null }));
  }

  /** Highest timeline sequence assigned so far (0 when the timeline is empty). */
  maxTimelineSeq(): number {
    const row = this.stmt(`SELECT COALESCE(MAX(seq), 0) AS maxSeq FROM ${this.t.timeline}`).get<{ maxSeq: number }>();
    return row ? Number(row.maxSeq) : 0;
  }

  /** All timeline events across memories, oldest first (full-export path). */
  listAllTimeline(limit: number): TimelineEvent[] {
    this.requireLimit(limit);
    return this.stmt(
      `SELECT seq, memory_id, type, metadata, created_at, chain_hash FROM ${this.t.timeline} ORDER BY seq ASC LIMIT ?`,
    )
      .all<{ seq: number; memory_id: string; type: string; metadata: string; created_at: number; chain_hash: string | null }>(limit)
      .map((r) => ({ id: r.seq, memoryId: r.memory_id, type: r.type, metadata: JSON.parse(r.metadata) as Record<string, unknown>, createdAt: r.created_at, chainHash: r.chain_hash ?? null }));
  }

  /** Inserts a timeline row preserving its original timestamp (import path). */
  insertTimelineRow(memoryId: string, type: string, metadata: Record<string, unknown>, createdAt: number, chainHash: string | null = null): void {
    try {
      this.stmt(`INSERT INTO ${this.t.timeline} (memory_id, type, metadata, created_at, chain_hash) VALUES (?, ?, ?, ?, ?)`).run(
        memoryId,
        type,
        JSON.stringify(metadata),
        createdAt,
        chainHash,
      );
    } catch {
      this.stmt(`INSERT INTO ${this.t.timeline} (memory_id, type, metadata, created_at) VALUES (?, ?, ?, ?)`).run(
        memoryId,
        type,
        JSON.stringify(metadata),
        createdAt,
      );
    }
  }

  /** Inserts a tombstone preserving its original timestamp (import path). */
  insertTombstoneRow(tombstone: Tombstone): void {
    this.stmt(
      `INSERT OR IGNORE INTO ${this.t.tombstones} (hash, preview, reason, memory_id, created_at) VALUES (?, ?, ?, ?, ?)`,
    ).run(tombstone.hash, tombstone.preview, tombstone.reason, tombstone.memoryId, tombstone.createdAt);
  }

  // ---------------------------------------------------------------- tombstones

  addTombstone(tombstone: Omit<Tombstone, 'createdAt'>): void {
    this.stmt(
      `INSERT OR IGNORE INTO ${this.t.tombstones} (hash, preview, reason, memory_id, created_at) VALUES (?, ?, ?, ?, ?)`,
    ).run(tombstone.hash, tombstone.preview, tombstone.reason, tombstone.memoryId, Date.now());
  }

  hasTombstone(hash: string): boolean {
    return this.stmt(`SELECT 1 AS one FROM ${this.t.tombstones} WHERE hash = ?`).get(hash) !== undefined;
  }

  /** One tombstone by content hash (indexed lookup; avoids materializing every tombstone on the write path). */
  getTombstone(hash: string): { reason: string | null } | null {
    const row = this.stmt(`SELECT reason FROM ${this.t.tombstones} WHERE hash = ?`).get<{ reason: string | null }>(hash);
    return row ? { reason: row.reason } : null;
  }

  listTombstones(): Tombstone[] {
    return this.stmt(`SELECT hash, preview, reason, memory_id, created_at FROM ${this.t.tombstones} ORDER BY created_at DESC`)
      .all<{ hash: string; preview: string; reason: string | null; memory_id: string | null; created_at: number }>()
      .map((r) => ({ hash: r.hash, preview: r.preview, reason: r.reason, memoryId: r.memory_id, createdAt: r.created_at }));
  }

  removeTombstone(hash: string): boolean {
    return this.changesOf(this.stmt(`DELETE FROM ${this.t.tombstones} WHERE hash = ?`).run(hash)) > 0;
  }

}

