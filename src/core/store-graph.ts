/**
 * Relationship-graph and room persistence: typed memory edges and the
 * rooms / room_memories tables. `SQLiteStore` delegates here.
 */

import type { EdgeRelation, MemoryEdge, Room } from './types.js';
import type { PreparedStatement, SqlParam, SqliteDriver } from '../database/driver.js';
import type { StoreTables } from './store-schema.js';

export class GraphStore {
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

    // -------------------------------------------------------------------- edges

  addEdge(sourceId: string, targetId: string, relation: EdgeRelation): void {
    this.stmt(`INSERT OR IGNORE INTO ${this.t.edges} (source_id, target_id, relation, created_at) VALUES (?, ?, ?, ?)`).run(
      sourceId,
      targetId,
      relation,
      Date.now(),
    );
  }

  /** Deletes one directed typed edge. Returns true when a row was removed. */
  deleteEdge(sourceId: string, targetId: string, relation: EdgeRelation): boolean {
    return this.changesOf(this.stmt(`DELETE FROM ${this.t.edges} WHERE source_id = ? AND target_id = ? AND relation = ?`).run(sourceId, targetId, relation)) > 0;
  }

  /** Deletes typed edges between two memories in either direction. Returns rows removed. */
  deleteEdgesBetween(aId: string, bId: string, relation: EdgeRelation): number {
    const runTx = this.db.transaction(() => {
      const forward = this.changesOf(this.stmt(`DELETE FROM ${this.t.edges} WHERE source_id = ? AND target_id = ? AND relation = ?`).run(aId, bId, relation));
      const backward = this.changesOf(this.stmt(`DELETE FROM ${this.t.edges} WHERE source_id = ? AND target_id = ? AND relation = ?`).run(bId, aId, relation));
      return forward + backward;
    });
    return runTx();
  }

  listEdgesFor(memoryId: string): MemoryEdge[] {
    return this.stmt(
      `SELECT source_id, target_id, relation, created_at FROM ${this.t.edges} WHERE source_id = ? OR target_id = ? ORDER BY created_at ASC`,
    )
      .all<{ source_id: string; target_id: string; relation: string; created_at: number }>(memoryId, memoryId)
      .map((r) => ({ sourceId: r.source_id, targetId: r.target_id, relation: r.relation as EdgeRelation, createdAt: r.created_at }));
  }

  hasEdge(sourceId: string, targetId: string, relation: EdgeRelation): boolean {
    const row = this.stmt(
      `SELECT 1 AS one FROM ${this.t.edges} WHERE source_id = ? AND target_id = ? AND relation = ? LIMIT 1`,
    ).get<{ one: number }>(sourceId, targetId, relation);
    return row !== undefined;
  }

  /**
   * Streaming edge scan in (source_id, target_id, relation) PK order via
   * keyset pages — bounded memory at any edge count, unlike
   * `listAllEdges(limit)`. Edges inserted mid-iteration may or may not
   * appear (each page is its own query).
   */
  *iterateEdges(batchSize = 500): Generator<MemoryEdge> {
    if (!Number.isSafeInteger(batchSize) || batchSize < 1 || batchSize > 10000) {
      throw new RangeError('batchSize must be an integer between 1 and 10000');
    }
    let afterSource = '';
    let afterTarget = '';
    let afterRelation = '';
    for (;;) {
      const rows = this.stmt(
        `SELECT source_id, target_id, relation, created_at FROM ${this.t.edges}
         WHERE (source_id > ? OR (source_id = ? AND target_id > ?) OR (source_id = ? AND target_id = ? AND relation > ?))
         ORDER BY source_id ASC, target_id ASC, relation ASC LIMIT ?`,
      ).all<{ source_id: string; target_id: string; relation: string; created_at: number }>(
        afterSource, afterSource, afterTarget, afterSource, afterTarget, afterRelation, batchSize,
      );
      if (rows.length === 0) return;
      for (const r of rows) {
        yield { sourceId: r.source_id, targetId: r.target_id, relation: r.relation as EdgeRelation, createdAt: r.created_at };
      }
      const last = rows[rows.length - 1];
      afterSource = last.source_id;
      afterTarget = last.target_id;
      afterRelation = last.relation;
      if (rows.length < batchSize) return;
    }
  }

  listAllEdges(limit = 10000): MemoryEdge[] {
    this.requireLimit(limit);
    return this.stmt(
      `SELECT source_id, target_id, relation, created_at FROM ${this.t.edges} ORDER BY created_at ASC LIMIT ?`,
    )
      .all<{ source_id: string; target_id: string; relation: string; created_at: number }>(limit)
      .map((r) => ({ sourceId: r.source_id, targetId: r.target_id, relation: r.relation as EdgeRelation, createdAt: r.created_at }));
  }

  edgeCounts(ids: string[]): Map<string, { incoming: number; outgoing: number }> {
    const map = new Map<string, { incoming: number; outgoing: number }>();
    for (const id of ids) map.set(id, { incoming: 0, outgoing: 0 });
    if (ids.length === 0) return map;
    const placeholders = ids.map(() => '?').join(', ');
    const outRows = this.stmt(`SELECT source_id AS id, COUNT(*) AS c FROM ${this.t.edges} WHERE source_id IN (${placeholders}) GROUP BY source_id`).all<{ id: string; c: number }>(...ids);
    const inRows = this.stmt(`SELECT target_id AS id, COUNT(*) AS c FROM ${this.t.edges} WHERE target_id IN (${placeholders}) GROUP BY target_id`).all<{ id: string; c: number }>(...ids);
    for (const row of outRows) {
      const entry = map.get(row.id);
      if (entry) entry.outgoing = row.c;
    }
    for (const row of inRows) {
      const entry = map.get(row.id);
      if (entry) entry.incoming = row.c;
    }
    return map;
  }

  // --------------------------------------------------------------------- rooms

  createRoom(slug: string, title: string, description: string | null): Room {
    const now = Date.now();
    this.stmt(
      `INSERT INTO ${this.t.rooms} (slug, title, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?) ON CONFLICT(slug) DO NOTHING`,
    ).run(slug, title, description, now, now);
    return this.getRoom(slug) ?? { slug, title, description, createdAt: now, updatedAt: now, memoryCount: 0 };
  }

  getRoom(slug: string): Room | null {
    const row = this.stmt(
      `SELECT r.slug, r.title, r.description, r.created_at, r.updated_at, (SELECT COUNT(*) FROM ${this.t.roomMemories} rm WHERE rm.room_slug = r.slug) AS c
       FROM ${this.t.rooms} r WHERE r.slug = ?`,
    ).get<{ slug: string; title: string; description: string | null; created_at: number; updated_at: number; c: number }>(this.resolveRoomSlug(slug));
    if (!row) return null;
    return { slug: row.slug, title: row.title, description: row.description, createdAt: row.created_at, updatedAt: row.updated_at, memoryCount: row.c };
  }

  listRooms(): Room[] {
    return this.stmt(
      `SELECT r.slug, r.title, r.description, r.created_at, r.updated_at, (SELECT COUNT(*) FROM ${this.t.roomMemories} rm WHERE rm.room_slug = r.slug) AS c
       FROM ${this.t.rooms} r ORDER BY r.slug ASC`,
    )
      .all<{ slug: string; title: string; description: string | null; created_at: number; updated_at: number; c: number }>()
      .map((row) => ({ slug: row.slug, title: row.title, description: row.description, createdAt: row.created_at, updatedAt: row.updated_at, memoryCount: row.c }));
  }

  updateRoom(slug: string, patch: { title?: string; description?: string | null }): boolean {
    const sets: string[] = ['updated_at = ?'];
    const params: SqlParam[] = [Date.now()];
    if (patch.title !== undefined) {
      sets.push('title = ?');
      params.push(patch.title);
    }
    if (patch.description !== undefined) {
      sets.push('description = ?');
      params.push(patch.description);
    }
    return this.changesOf(this.stmt(`UPDATE ${this.t.rooms} SET ${sets.join(', ')} WHERE slug = ?`).run(...params, this.resolveRoomSlug(slug))) > 0;
  }

  /** Follows room aliases (renamed slugs) to the canonical room slug. */
  resolveRoomSlug(slug: string): string {
    let current = slug;
    for (let hop = 0; hop < 8; hop++) {
      const row = this.stmt(`SELECT room_slug FROM ${this.t.roomAliases} WHERE alias = ?`).get<{ room_slug: string }>(current);
      if (!row) break;
      current = row.room_slug;
    }
    return current;
  }

  /**
   * Renames a room slug. The old slug becomes an alias that keeps
   * resolving to the room, so existing links and agent configs survive.
   */
  renameRoom(oldSlug: string, newSlug: string): boolean {
    const canonical = this.resolveRoomSlug(oldSlug);
    const existing = this.stmt(`SELECT slug FROM ${this.t.rooms} WHERE slug = ?`).get<{ slug: string }>(canonical);
    if (!existing) return false;
    if (newSlug !== canonical) {
      const clash = this.stmt(`SELECT slug FROM ${this.t.rooms} WHERE slug = ?`).get<{ slug: string }>(newSlug);
      if (clash) throw new Error(`Room already exists: ${newSlug}`);
    }
    const now = Date.now();
    const runTx = this.db.transaction(() => {
      this.stmt(`UPDATE ${this.t.rooms} SET slug = ?, updated_at = ? WHERE slug = ?`).run(newSlug, now, canonical);
      this.stmt(`UPDATE ${this.t.roomMemories} SET room_slug = ? WHERE room_slug = ?`).run(newSlug, canonical);
      // Retarget older aliases, then alias the previous canonical slug.
      this.stmt(`UPDATE ${this.t.roomAliases} SET room_slug = ? WHERE room_slug = ?`).run(newSlug, canonical);
      if (newSlug !== canonical) {
        this.stmt(
          `INSERT INTO ${this.t.roomAliases} (alias, room_slug, created_at) VALUES (?, ?, ?) ON CONFLICT(alias) DO UPDATE SET room_slug = excluded.room_slug`,
        ).run(canonical, newSlug, now);
        this.stmt(`DELETE FROM ${this.t.roomAliases} WHERE alias = ?`).run(newSlug);
      }
    });
    runTx();
    return true;
  }

  roomsForMemory(memoryId: string): string[] {
    return this.stmt(`SELECT room_slug FROM ${this.t.roomMemories} WHERE memory_id = ? ORDER BY room_slug ASC`)
      .all<{ room_slug: string }>(memoryId)
      .map((r) => r.room_slug);
  }

  /** Batch room lookup for hit decoration (rooms-on-hits). */
  roomsForMemories(memoryIds: string[]): Map<string, string[]> {
    const out = new Map<string, string[]>();
    if (memoryIds.length === 0) return out;
    const rows = this.stmt(
      `SELECT memory_id, room_slug FROM ${this.t.roomMemories} WHERE memory_id IN (${memoryIds.map(() => '?').join(', ')}) ORDER BY memory_id ASC, room_slug ASC`,
    ).all<{ memory_id: string; room_slug: string }>(...memoryIds);
    for (const row of rows) {
      const list = out.get(row.memory_id) ?? [];
      list.push(row.room_slug);
      out.set(row.memory_id, list);
    }
    return out;
  }

  deleteRoom(slug: string): boolean {
    const canonical = this.resolveRoomSlug(slug);
    const runTx = this.db.transaction(() => {
      this.stmt(`DELETE FROM ${this.t.roomMemories} WHERE room_slug = ?`).run(canonical);
      this.stmt(`DELETE FROM ${this.t.roomAliases} WHERE room_slug = ? OR alias = ?`).run(canonical, canonical);
      return this.changesOf(this.stmt(`DELETE FROM ${this.t.rooms} WHERE slug = ?`).run(canonical));
    });
    return runTx() > 0;
  }

  linkMemoryToRoom(slug: string, memoryId: string, author: string | null): void {
    this.stmt(
      `INSERT OR IGNORE INTO ${this.t.roomMemories} (room_slug, memory_id, author, created_at) VALUES (?, ?, ?, ?)`,
    ).run(this.resolveRoomSlug(slug), memoryId, author, Date.now());
  }

  unlinkMemoryFromRoom(slug: string, memoryId: string): boolean {
    return this.changesOf(this.stmt(`DELETE FROM ${this.t.roomMemories} WHERE room_slug = ? AND memory_id = ?`).run(slug, memoryId)) > 0;
  }

}

