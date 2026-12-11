/**
 * Query-building helpers for the memories table: scope clauses (room /
 * tags / type / metadata / time filters), row mapping, and tag loading.
 * `SQLiteStore` delegates here so every read path shares one scope builder.
 */

import type { Memory, MemoryType, QueryResult, SourceType } from './types.js';
import type { PreparedStatement, SqlParam, SqliteDriver } from '../database/driver.js';
import { buildFilter } from './store-support.js';
import { isMemoryType } from './scoring.js';
import type { MemoryRow, StoreTables } from './store-schema.js';
import type { MemoryScope } from './store.js';

const VALID_SOURCE_TYPES: readonly string[] = ['user', 'url', 'file', 'import', 'derived', 'system', 'unknown'];

/** Re-exported here so store.ts can keep one scope type import site. */
export type { MemoryScope };

export class QueryStore {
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
      params.push(scope.room);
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
    const filtered = buildFilter(scope.filter, alias);
    clauses.push(...filtered.clauses);
    params.push(...filtered.params);
    return { clauses, params };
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

}

