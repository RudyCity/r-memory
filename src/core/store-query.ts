/**
 * Query-building helpers for the memories table: scope clauses (room /
 * tags / type / metadata / time filters), row mapping, and tag loading.
 * `SQLiteStore` delegates here so every read path shares one scope builder.
 */

import type { ExportEntry, Memory, MemoryType, QueryResult, SourceType, StoreStats } from './types.js';
import type { PreparedStatement, SqlParam, SqliteDriver } from '../database/driver.js';
import { buildFilter, decodeVector, trustTierFor } from './store-support.js';
import { isMemoryType, memoryTier } from './scoring.js';
import { MEMORY_COLUMNS, type MemoryRow, type StoreTables } from './store-schema.js';
import type { MemoryScope } from './store.js';

const VALID_SOURCE_TYPES: readonly string[] = ['user', 'url', 'file', 'import', 'derived', 'system', 'unknown'];

function parseEntities(raw: string | undefined): string[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed) ? parsed.filter((v): v is string => typeof v === 'string') : [];
  } catch {
    return [];
  }
}

/** Re-exported here so store.ts can keep one scope type import site. */
export type { MemoryScope };

export class QueryStore {
  private stmts = new Map<string, PreparedStatement>();

  constructor(
    private db: SqliteDriver,
    private t: StoreTables,
    private vecLoaded: () => boolean,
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

    scopeWhere(scope: MemoryScope, alias: string): { clauses: string[]; params: SqlParam[] } {
    const clauses: string[] = [];
    const params: SqlParam[] = [];

    if (scope.at !== undefined) {
      clauses.push(`${alias}created_at <= ?`);
      params.push(scope.at);
      clauses.push(`(${alias}deprecated_at IS NULL OR ${alias}deprecated_at > ?)`);
      params.push(scope.at);
      // Caller-stated validity interval intersected with the queried instant.
      clauses.push(`(${alias}valid_from IS NULL OR ${alias}valid_from <= ?)`);
      params.push(scope.at);
      clauses.push(`(${alias}valid_until IS NULL OR ${alias}valid_until >= ?)`);
      params.push(scope.at);
    } else if (!scope.includeDeprecated) {
      clauses.push(`${alias}deprecated_at IS NULL`);
    }
    if (scope.after !== undefined) {
      clauses.push(`${alias}created_at >= ?`);
      params.push(scope.after);
    }
    if (scope.before !== undefined) {
      clauses.push(`${alias}created_at <= ?`);
      params.push(scope.before);
    }
    if (scope.type !== undefined) {
      clauses.push(`${alias}memory_type = ?`);
      params.push(scope.type);
    }
    if (scope.room !== undefined) {
      clauses.push(
        `EXISTS (SELECT 1 FROM ${this.t.roomMemories} rm WHERE rm.memory_id = ${alias}id AND rm.room_slug = ?)`,
      );
      params.push(this.resolveRoomAlias(scope.room));
    }
    if (scope.tags && scope.tags.length > 0) {
      clauses.push(
        `EXISTS (SELECT 1 FROM ${this.t.tags} tg WHERE tg.memory_id = ${alias}id AND tg.tag IN (${scope.tags.map(() => '?').join(', ')}))`,
      );
      params.push(...scope.tags);
    }
    if (scope.excludeIds && scope.excludeIds.length > 0) {
      clauses.push(`${alias}id NOT IN (${scope.excludeIds.map(() => '?').join(', ')})`);
      params.push(...scope.excludeIds);
    }
    if (scope.minTrust !== undefined) {
      clauses.push(`${alias}trust_score >= ?`);
      params.push(scope.minTrust);
    }
    if (scope.category !== undefined) {
      clauses.push(`${alias}category = ?`);
      params.push(scope.category);
    }
    if (scope.entities && scope.entities.length > 0) {
      clauses.push(
        `EXISTS (SELECT 1 FROM json_each(${alias}entities) WHERE value IN (${scope.entities.map(() => '?').join(', ')}))`,
      );
      params.push(...scope.entities);
    }
    const filtered = buildFilter(scope.filter, alias);
    clauses.push(...filtered.clauses);
    params.push(...filtered.params);
    return { clauses, params };
  }

  /** Follows room rename aliases; unknown slugs pass through unchanged. */
  resolveRoomAlias(slug: string): string {
    try {
      let current = slug;
      for (let hop = 0; hop < 8; hop++) {
        const row = this.stmt(`SELECT room_slug FROM ${this.t.roomAliases} WHERE alias = ?`).get<{ room_slug: string }>(current);
        if (!row) break;
        current = row.room_slug;
      }
      return current;
    } catch {
      return slug;
    }
  }

  toMemory(row: MemoryRow, tags: string[]): Memory {
    return {
      id: row.id,
      content: row.content,
      metadata: JSON.parse(row.metadata) as Record<string, unknown>,
      tags,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
      memoryType: (isMemoryType(row.memory_type) ? row.memory_type : 'fact') as MemoryType,
      importance: row.importance,
      pinned: row.pinned === 1,
      author: row.author,
      authorType: row.author_type === 'human' ? 'human' : 'agent',
      source: row.source,
      sourceType: (VALID_SOURCE_TYPES.includes(row.source_type) ? row.source_type : 'user') as SourceType,
      slug: row.slug,
      accessCount: row.access_count,
      recallCount: row.recall_count,
      lastAccessedAt: row.last_accessed_at,
      deprecatedAt: row.deprecated_at,
      validFrom: row.valid_from,
      validUntil: row.valid_until,
      entities: parseEntities(row.entities),
      category: row.category,
      trustScore: row.trust_score ?? 0.5,
      trustTier: trustTierFor(row.trust_score ?? 0.5),
      sourceHash: row.source_hash,
      tier: memoryTier({ pinned: row.pinned === 1, accessCount: row.access_count, recallCount: row.recall_count }),
    };
  }

  loadTags(ids: string[]): Map<string, string[]> {
    const map = new Map<string, string[]>();
    if (ids.length === 0) return map;
    const rows = this.stmt(
      `SELECT memory_id, tag FROM ${this.t.tags} WHERE memory_id IN (${ids.map(() => '?').join(', ')}) ORDER BY tag`,
    ).all<{ memory_id: string; tag: string }>(...ids);
    for (const row of rows) {
      const list = map.get(row.memory_id) ?? [];
      list.push(row.tag);
      map.set(row.memory_id, list);
    }
    return map;
  }

  attachTags(rows: MemoryRow[]): Memory[] {
    const tags = this.loadTags(rows.map((r) => r.id));
    return rows.map((row) => this.toMemory(row, tags.get(row.id) ?? []));
  }

  attachTagsTo(results: QueryResult[]): void {
    const tags = this.loadTags(results.map((r) => r.memory.id));
    for (const result of results) result.memory.tags = tags.get(result.memory.id) ?? [];
  }

  private toExportEntry(
    memory: Memory,
    room: string | null,
    embeddingBytes: Uint8Array | null | undefined,
    withEmbeddings: boolean,
  ): ExportEntry {
    const entry: ExportEntry = {
      id: memory.id,
      content: memory.content,
      tags: memory.tags,
      metadata: memory.metadata,
      memoryType: memory.memoryType,
      importance: memory.importance,
      pinned: memory.pinned,
      author: memory.author,
      authorType: memory.authorType,
      source: memory.source,
      sourceType: memory.sourceType,
      slug: memory.slug,
      room,
      validFrom: memory.validFrom,
      validUntil: memory.validUntil,
      entities: memory.entities,
      category: memory.category,
      createdAt: memory.createdAt,
      updatedAt: memory.updatedAt,
    };
    if (withEmbeddings && embeddingBytes) {
      try {
        entry.embedding = Array.from(decodeVector(embeddingBytes));
      } catch {
        /* omit corrupt vectors from exports */
      }
    }
    return entry;
  }

  /** First room (by room_memories rowid) for each id; chunked to stay under SQLite bound-parameter limits. */
  private firstRoomsFor(ids: string[]): Map<string, string> {
    const firstRoom = new Map<string, string>();
    for (let base = 0; base < ids.length; base += 500) {
      const chunk = ids.slice(base, base + 500);
      const roomRows = this.db
        .prepare(`SELECT memory_id, room_slug FROM ${this.t.roomMemories} WHERE memory_id IN (${chunk.map(() => '?').join(', ')}) ORDER BY rowid ASC`)
        .all<{ memory_id: string; room_slug: string }>(...chunk);
      for (const row of roomRows) {
        if (!firstRoom.has(row.memory_id)) firstRoom.set(row.memory_id, row.room_slug);
      }
    }
    return firstRoom;
  }

  exportRows(options: { withEmbeddings?: boolean } = {}): ExportEntry[] {
    const t = this.t;
    const embeddingCol = options.withEmbeddings ? ', m.embedding' : '';
    const rows = this.stmt(
      `SELECT ${MEMORY_COLUMNS.split(', ').map((c) => `m.${c}`).join(', ')}${embeddingCol} FROM ${t.memories} m WHERE m.deprecated_at IS NULL ORDER BY m.created_at ASC, m.rowid ASC`,
    ).all<MemoryRow>();
    const memories = this.attachTags(rows);
    const firstRoom = this.firstRoomsFor(memories.map((m) => m.id));
    return memories.map((memory, i) =>
      this.toExportEntry(memory, firstRoom.get(memory.id) ?? null, rows[i].embedding, options.withEmbeddings === true),
    );
  }

  /**
   * Streaming `exportRows`: yields entries one batch at a time
   * (created_at/rowid keyset) so peak memory stays bounded by
   * `batchSize` instead of the whole active set.
   */
  *iterateExportEntries(options: { withEmbeddings?: boolean; batchSize?: number } = {}): Generator<ExportEntry> {
    const batchSize = options.batchSize ?? 500;
    if (!Number.isSafeInteger(batchSize) || batchSize < 1 || batchSize > 10000) {
      throw new RangeError('batchSize must be an integer between 1 and 10000');
    }
    const t = this.t;
    const embeddingCol = options.withEmbeddings ? ', m.embedding' : '';
    const columns = MEMORY_COLUMNS.split(', ').map((c) => `m.${c}`).join(', ');
    let cursorCreated = -Infinity;
    let cursorRowid = -1;
    for (;;) {
      const rows = this.stmt(
        `SELECT m.rowid AS rowid, ${columns}${embeddingCol} FROM ${t.memories} m WHERE m.deprecated_at IS NULL AND (m.created_at > ? OR (m.created_at = ? AND m.rowid > ?)) ORDER BY m.created_at ASC, m.rowid ASC LIMIT ?`,
      ).all<MemoryRow>(cursorCreated, cursorCreated, cursorRowid, batchSize);
      if (rows.length === 0) return;
      const memories = this.attachTags(rows);
      const firstRoom = this.firstRoomsFor(memories.map((m) => m.id));
      for (let i = 0; i < rows.length; i++) {
        yield this.toExportEntry(memories[i], firstRoom.get(memories[i].id) ?? null, rows[i].embedding, options.withEmbeddings === true);
      }
      const last = rows[rows.length - 1];
      cursorCreated = last.created_at;
      cursorRowid = Number(last.rowid);
      if (rows.length < batchSize) return;
    }
  }

  stats(): StoreStats {
    const t = this.t;
    const count = (sql: string): number => (this.stmt(sql).get<{ c: number }>()?.c ?? 0) as number;
    const pageCount = (this.db.prepare('PRAGMA page_count').get<{ page_count: number }>()?.page_count ?? 0) as number;
    const pageSize = (this.db.prepare('PRAGMA page_size').get<{ page_size: number }>()?.page_size ?? 0) as number;
    let indexBytes: number | null = null;
    try {
      const row = this.db
        .prepare("SELECT COALESCE(SUM(pgsize), 0) AS b FROM dbstat WHERE name IN (SELECT name FROM sqlite_master WHERE type = 'index')")
        .get<{ b: number }>();
      indexBytes = row ? Number(row.b) : null;
    } catch {
      /* dbstat not compiled into this driver build */
    }
    return {
      memories: count(`SELECT COUNT(*) AS c FROM ${t.memories} WHERE deprecated_at IS NULL`),
      deprecated: count(`SELECT COUNT(*) AS c FROM ${t.memories} WHERE deprecated_at IS NOT NULL`),
      tags: count(`SELECT COUNT(DISTINCT tag) AS c FROM ${t.tags}`),
      edges: count(`SELECT COUNT(*) AS c FROM ${t.edges}`),
      rooms: count(`SELECT COUNT(*) AS c FROM ${t.rooms}`),
      documents: count(`SELECT COUNT(*) AS c FROM ${t.documents}`),
      chunks: count(`SELECT COUNT(*) AS c FROM ${t.chunks}`),
      tombstones: count(`SELECT COUNT(*) AS c FROM ${t.tombstones}`),
      cacheEntries: count(`SELECT COUNT(*) AS c FROM ${t.cache}`),
      databaseBytes: pageCount * pageSize,
      indexBytes,
      vectorExtensionLoaded: this.vecLoaded(),
    };
  }

  /** Integrity snapshot for the dream `verify` phase. */
  verifyCounts(): { activeMemories: number; vectorRows: number | null; quantizedVectorRows: number | null; chunkVectorRows: number | null } {
    const activeScope = this.scopeWhere({}, '');
    const activeWhere = activeScope.clauses.length > 0 ? `WHERE ${activeScope.clauses.join(' AND ')}` : '';
    const active = this.stmt(`SELECT COUNT(*) AS c FROM ${this.t.memories} ${activeWhere}`).get<{ c: number }>(...activeScope.params)?.c ?? 0;
    let vectorRows: number | null = null;
    let quantizedVectorRows: number | null = null;
    let chunkVectorRows: number | null = null;
    if (this.vecLoaded()) {
      vectorRows = this.stmt(`SELECT COUNT(*) AS c FROM ${this.t.vec}`).get<{ c: number }>()?.c ?? 0;
      quantizedVectorRows = this.stmt(`SELECT COUNT(*) AS c FROM ${this.t.vecQuantized}`).get<{ c: number }>()?.c ?? 0;
      chunkVectorRows = this.stmt(`SELECT COUNT(*) AS c FROM ${this.t.vecChunks}`).get<{ c: number }>()?.c ?? 0;
    }
    return { activeMemories: active, vectorRows, quantizedVectorRows, chunkVectorRows };
  }

}

