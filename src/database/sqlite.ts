import * as sqliteVec from 'sqlite-vec';
import type { Memory, QueryResult, DatabaseAdapter, MemoryInsert } from '../types.js';
import { openDatabase, type SqliteDriver, type SqlParam, type PreparedStatement } from './driver.js';

/** Restrict collection and JSON-filter identifiers before assembling SQLite statements. */
function validateIdentifier(value: string, kind: string): string {
  if (typeof value !== 'string' || !/^[A-Za-z_][A-Za-z0-9_]{0,127}$/.test(value)) {
    throw new TypeError('Invalid ' + kind + ': only letters, digits and underscores are allowed');
  }
  return value;
}

function metadataJsonPath(key: string): string {
  return '$.' + validateIdentifier(key, 'metadata filter key');
}

/** Correct cosine distance regardless of whether embeddings are normalized. */
export function cosineDistance(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (!a.length || a.length !== b.length) return 1;
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i];
    if (!Number.isFinite(x) || !Number.isFinite(y)) return 1;
    dot += x * y;
    normA += x * x;
    normB += y * y;
  }
  if (normA <= 0 || normB <= 0) return 1;
  return Math.max(0, Math.min(2, 1 - dot / Math.sqrt(normA * normB)));
}

function decodeVector(value: Uint8Array | ArrayBuffer): Float32Array {
  const bytes = value instanceof ArrayBuffer ? new Uint8Array(value) : value;
  if (bytes.byteLength % 4 !== 0) throw new Error('Invalid SQLite embedding byte length');
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new Float32Array(copy.buffer);
}

function encodeVector(embedding: number[]): Uint8Array {
  return new Uint8Array(new Float32Array(embedding).buffer);
}

function toRowid(value: number | bigint): bigint {
  return BigInt(value);
}

/** Bind filter values safely; non-scalar values are rejected instead of coerced. */
function sqlValue(value: unknown): SqlParam {
  switch (typeof value) {
    case 'string':
    case 'number':
    case 'bigint':
      return value;
    case 'boolean':
      return value ? 1 : 0;
    case 'object':
      if (value === null) return null;
      break;
  }
  throw new TypeError('Metadata filter values must be string, number, boolean or null');
}

function buildFilter(filter: Record<string, unknown> | undefined, alias: string): { clauses: string[]; params: SqlParam[] } {
  const clauses: string[] = [];
  const params: SqlParam[] = [];
  if (filter) {
    for (const [key, value] of Object.entries(filter)) {
      clauses.push(`json_extract(${alias}metadata, ?) = ?`);
      params.push(metadataJsonPath(key));
      params.push(sqlValue(value));
    }
  }
  return { clauses, params };
}

/** Parent chunks hold context but must never pollute semantic results. */
function parentExclusion(alias: string): string {
  return `json_extract(${alias}metadata, '$._isParent') IS NOT 1`;
}

/** Safe FTS5 MATCH expression: word tokens only, quoted, combined with AND. */
function buildFtsMatch(text: string): string | null {
  const tokens = text.match(/[\p{L}\p{N}_]+/gu);
  if (!tokens || tokens.length === 0) return null;
  return tokens.map((t) => `"${t.replace(/"/g, '""')}"`).join(' AND ');
}

interface MemoryRow {
  rowid: number | bigint;
  id: string;
  content: string;
  metadata: string;
  embedding?: Uint8Array | null;
  created_at: number;
}

export class SQLiteAdapter implements DatabaseAdapter {
  private db: SqliteDriver;
  private stmts = new Map<string, PreparedStatement>();
  private closed = false;
  private isVectorExtensionLoaded = false;
  private collection: string;
  private tableName: string;
  private vecTableName: string;
  private ftsTableName: string;
  private cacheTableName: string;
  private vecCacheTableName: string;
  private dimensions: number;

  constructor(dbPath: string, collectionName = 'memories', dimensions: number, options: { disableNativeVector?: boolean } = {}) {
    validateIdentifier(collectionName, 'collection name');
    if (!Number.isSafeInteger(dimensions) || dimensions < 1 || dimensions > 8192) {
      throw new RangeError('Embedding dimensions must be an integer between 1 and 8192');
    }
    this.collection = collectionName;
    this.tableName = `memories_${collectionName}`;
    this.vecTableName = `vec_memories_${collectionName}`;
    this.ftsTableName = `fts_${collectionName}`;
    this.cacheTableName = `cache_memories_${collectionName}`;
    this.vecCacheTableName = `vec_cache_memories_${collectionName}`;
    this.dimensions = dimensions;

    this.db = openDatabase(dbPath);
    this.initialize(options.disableNativeVector === true);
  }

  private stmt(sql: string): PreparedStatement {
    if (this.closed) throw new Error('SQLiteAdapter is closed');
    let statement = this.stmts.get(sql);
    if (!statement) {
      statement = this.db.prepare(sql);
      this.stmts.set(sql, statement);
    }
    return statement;
  }

  private initialize(disableNativeVector = false): void {
    this.db.exec('PRAGMA journal_mode = WAL');
    // WAL + NORMAL keeps commits atomic without an fsync per transaction;
    // a crash can lose the last transaction but never corrupts the database.
    this.db.exec('PRAGMA synchronous = NORMAL');
    this.db.exec('PRAGMA busy_timeout = 5000');

    if (!disableNativeVector) {
      try {
        this.db.loadExtension(sqliteVec.getLoadablePath());
        const version = this.db.prepare('SELECT vec_version() AS v').get<{ v: string }>();
        this.isVectorExtensionLoaded = Boolean(version?.v);
      } catch {
        this.isVectorExtensionLoaded = false;
      }
    }

    // Unified schema: embeddings always live in the main table; vec0 tables
    // are an optional index over the same data, so databases created in
    // fallback mode gain native acceleration later without migration.
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS ${this.tableName} (
        rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        id TEXT UNIQUE NOT NULL,
        content TEXT NOT NULL,
        metadata TEXT NOT NULL,
        embedding BLOB,
        created_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS ${this.cacheTableName} (
        rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        query_text TEXT UNIQUE NOT NULL,
        response_text TEXT NOT NULL,
        embedding BLOB,
        created_at INTEGER NOT NULL,
        ttl_seconds INTEGER NOT NULL
      );
    `);
    this.ensureColumn(this.tableName, 'embedding', 'BLOB');
    this.ensureColumn(this.cacheTableName, 'embedding', 'BLOB');

    if (this.isVectorExtensionLoaded) {
      // Recover vec-only embeddings into the main table first; from here
      // on the BLOB columns are the source of truth.
      this.backfillBlobsFromVec(this.tableName, this.vecTableName);
      this.backfillBlobsFromVec(this.cacheTableName, this.vecCacheTableName);

      if (this.schemaVersion() < 2) {
        // Pre-v2 vec tables use vec0's default L2 metric; recreate them
        // with cosine so native distances match the fallback exactly.
        this.db.exec(`DROP TABLE IF EXISTS ${this.vecTableName}`);
        this.db.exec(`DROP TABLE IF EXISTS ${this.vecCacheTableName}`);
        this.setSchemaVersion(2);
      }
      this.db.exec(`
        CREATE VIRTUAL TABLE IF NOT EXISTS ${this.vecTableName} USING vec0(
          rowid INTEGER PRIMARY KEY,
          embedding float[${this.dimensions}] distance_metric=cosine
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS ${this.vecCacheTableName} USING vec0(
          rowid INTEGER PRIMARY KEY,
          embedding float[${this.dimensions}] distance_metric=cosine
        );
      `);
      this.backfillVecIndex(this.tableName, this.vecTableName);
      this.backfillVecIndex(this.cacheTableName, this.vecCacheTableName);
    } else {
      // Pre-unification native databases stored embeddings only in vec0;
      // recover them into the main table when the vec tables are readable.
      this.backfillBlobsFromVec(this.tableName, this.vecTableName);
      this.backfillBlobsFromVec(this.cacheTableName, this.vecCacheTableName);
    }

    this.db.exec(`
      CREATE VIRTUAL TABLE IF NOT EXISTS ${this.ftsTableName} USING fts5(
        content,
        content='${this.tableName}',
        content_rowid='rowid'
      );
      CREATE TRIGGER IF NOT EXISTS trg_${this.tableName}_ai AFTER INSERT ON ${this.tableName} BEGIN
        INSERT INTO ${this.ftsTableName}(rowid, content) VALUES (new.rowid, new.content);
      END;
      CREATE TRIGGER IF NOT EXISTS trg_${this.tableName}_ad AFTER DELETE ON ${this.tableName} BEGIN
        INSERT INTO ${this.ftsTableName}(${this.ftsTableName}, rowid, content) VALUES('delete', old.rowid, old.content);
      END;
      CREATE TRIGGER IF NOT EXISTS trg_${this.tableName}_au AFTER UPDATE ON ${this.tableName} BEGIN
        INSERT INTO ${this.ftsTableName}(${this.ftsTableName}, rowid, content) VALUES('delete', old.rowid, old.content);
        INSERT INTO ${this.ftsTableName}(rowid, content) VALUES (new.rowid, new.content);
      END;
      CREATE INDEX IF NOT EXISTS idx_${this.tableName}_meta_docid ON ${this.tableName}(json_extract(metadata, '$._documentId'));
      CREATE INDEX IF NOT EXISTS idx_${this.tableName}_meta_session ON ${this.tableName}(json_extract(metadata, '$.session'));
      CREATE INDEX IF NOT EXISTS idx_${this.tableName}_meta_parent ON ${this.tableName}(json_extract(metadata, '$._isParent'));
    `);
  }

  private schemaVersion(): number {
    this.db.exec('CREATE TABLE IF NOT EXISTS rmemory_schema_versions (collection TEXT PRIMARY KEY, version INTEGER NOT NULL)');
    const row = this.db.prepare('SELECT version FROM rmemory_schema_versions WHERE collection = ?').get<{ version: number }>(this.collection);
    return row?.version ?? 0;
  }

  private setSchemaVersion(version: number): void {
    this.db.exec('CREATE TABLE IF NOT EXISTS rmemory_schema_versions (collection TEXT PRIMARY KEY, version INTEGER NOT NULL)');
    this.db.prepare(
      'INSERT INTO rmemory_schema_versions (collection, version) VALUES (?, ?) ON CONFLICT(collection) DO UPDATE SET version = excluded.version'
    ).run(this.collection, version);
  }

  private ensureColumn(table: string, column: string, ddlType: string): void {
    const cols = this.db.prepare(`PRAGMA table_info(${table})`).all<{ name: string }>();
    if (!cols.some((c) => c.name === column)) {
      this.db.exec(`ALTER TABLE ${table} ADD COLUMN ${column} ${ddlType}`);
    }
  }

  private backfillVecIndex(table: string, vecTable: string): void {
    const missing = this.db.prepare(
      `SELECT m.rowid AS rowid FROM ${table} m LEFT JOIN ${vecTable} v ON v.rowid = m.rowid WHERE v.rowid IS NULL AND m.embedding IS NOT NULL`
    ).all<{ rowid: number | bigint }>();
    const insertVec = this.db.prepare(`INSERT INTO ${vecTable} (rowid, embedding) VALUES (?, ?)`);
    const selectEmbedding = this.db.prepare(`SELECT embedding FROM ${table} WHERE rowid = ?`);
    for (const row of missing) {
      const source = selectEmbedding.get<{ embedding: Uint8Array }>(toRowid(row.rowid));
      if (source?.embedding) insertVec.run(toRowid(row.rowid), source.embedding);
    }
  }

  private backfillBlobsFromVec(table: string, vecTable: string): void {
    // Only possible when vec0 tables exist and are readable in this session.
    try {
      const missing = this.db.prepare(`SELECT rowid FROM ${table} WHERE embedding IS NULL`).all<{ rowid: number | bigint }>();
      if (missing.length === 0) return;
      const selectVec = this.db.prepare(`SELECT embedding FROM ${vecTable} WHERE rowid = ?`);
      const update = this.db.prepare(`UPDATE ${table} SET embedding = ? WHERE rowid = ?`);
      for (const row of missing) {
        const source = selectVec.get<{ embedding: Uint8Array }>(toRowid(row.rowid));
        if (source?.embedding) update.run(source.embedding, toRowid(row.rowid));
      }
    } catch {
      // No readable vec index; rows without embeddings simply never rank.
    }
  }

  private requireEmbedding(embedding: number[]): void {
    if (!Array.isArray(embedding) || embedding.length !== this.dimensions ||
        !embedding.every((value) => Number.isFinite(value))) {
      throw new RangeError('Expected a finite embedding of ' + this.dimensions + ' dimensions');
    }
  }

  private requireLimit(limit: number): void {
    if (!Number.isSafeInteger(limit) || limit < 1) {
      throw new RangeError('limit must be a positive integer');
    }
  }

  insert(id: string, content: string, embedding: number[], metadata: Record<string, any>): void {
    this.insertMany([{ id, content, embedding, metadata }]);
  }

  insertMany(rows: MemoryInsert[]): void {
    if (rows.length === 0) return;
    // Validate everything before opening the transaction so a bad row can
    // never partially apply a batch.
    for (const row of rows) {
      if (typeof row.id !== 'string' || row.id.length === 0) throw new TypeError('Memory id must be a non-empty string');
      if (typeof row.content !== 'string') throw new TypeError('Memory content must be a string');
      this.requireEmbedding(row.embedding);
    }
    const createdAt = Date.now();
    const runTx = this.db.transaction(() => {
      for (const row of rows) this.upsertOne(row, createdAt);
    });
    runTx();
  }

  private upsertOne(row: MemoryInsert, createdAt: number): void {
    const buffer = encodeVector(row.embedding);
    const metadataStr = JSON.stringify(row.metadata ?? {});

    if (this.isVectorExtensionLoaded) {
      const existing = this.stmt(`SELECT rowid FROM ${this.tableName} WHERE id = ?`).get<{ rowid: number | bigint }>(row.id);
      if (existing) {
        this.stmt(`DELETE FROM ${this.vecTableName} WHERE rowid = ?`).run(toRowid(existing.rowid));
      }
    }

    this.stmt(`
      INSERT INTO ${this.tableName} (id, content, metadata, embedding, created_at)
      VALUES (?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET
        content = excluded.content,
        metadata = excluded.metadata,
        embedding = excluded.embedding,
        created_at = excluded.created_at
    `).run(row.id, row.content, metadataStr, buffer, createdAt);

    if (this.isVectorExtensionLoaded) {
      const actual = this.stmt(`SELECT rowid FROM ${this.tableName} WHERE id = ?`).get<{ rowid: number | bigint }>(row.id);
      if (!actual) throw new Error('Failed to resolve memory rowid after upsert');
      this.stmt(`INSERT INTO ${this.vecTableName} (rowid, embedding) VALUES (?, ?)`).run(toRowid(actual.rowid), buffer);
    }
  }

  private hasParents(): boolean {
    const row = this.stmt(`SELECT COUNT(*) AS c FROM ${this.tableName} WHERE json_extract(metadata, '$._isParent') = 1`).get<{ c: number }>();
    return (row?.c ?? 0) > 0;
  }

  query(queryEmbedding: number[], limit = 5, filter?: Record<string, any>): QueryResult[] {
    this.requireEmbedding(queryEmbedding);
    this.requireLimit(limit);
    const buffer = encodeVector(queryEmbedding);
    const { clauses, params } = buildFilter(filter, 'm.');
    const where = [parentExclusion('m.'), ...clauses].join(' AND ');

    const totalRow = this.stmt(`SELECT COUNT(*) AS c FROM ${this.tableName}`).get<{ c: number }>();
    const total = totalRow?.c ?? 0;
    if (total === 0) return [];

    if (this.isVectorExtensionLoaded) {
      // vec0 applies MATCH + k before other WHERE clauses. With no filter
      // and no parent rows to exclude, k = limit is exact and fastest;
      // otherwise k must cover every row so post-filtering cannot drop
      // matches (vec0 scans brute-force either way).
      const k = clauses.length === 0 && !this.hasParents() ? limit : total;
      const rows = this.stmt(`
        SELECT m.id, m.content, m.metadata, m.created_at, v.distance
        FROM ${this.vecTableName} v
        JOIN ${this.tableName} m ON m.rowid = v.rowid
        WHERE v.embedding MATCH ? AND k = ? AND ${where}
      `).all<MemoryRow & { distance: number }>(buffer, k, ...params);

      return rows.slice(0, limit).map((row) => ({ memory: this.toMemory(row), distance: row.distance }));
    }

    // Parent exclusion happens in JS below (metadata is parsed regardless),
    // so the SQL only carries the caller's filter clauses.
    const fallbackWhere = clauses.length > 0 ? clauses.join(' AND ') : '1=1';
    const rows = this.stmt(`
      SELECT m.id, m.content, m.metadata, m.created_at, m.embedding
      FROM ${this.tableName} m
      WHERE ${fallbackWhere}
    `).all<MemoryRow>(...params);

    const queryArr = new Float32Array(queryEmbedding);
    const results: QueryResult[] = [];
    for (const row of rows) {
      if (!row.embedding) continue;
      const memory = this.toMemory(row);
      if (memory.metadata._isParent === true || memory.metadata._isParent === 1) continue;
      results.push({ memory, distance: cosineDistance(decodeVector(row.embedding), queryArr) });
    }
    results.sort((a, b) => a.distance - b.distance);
    return results.slice(0, limit);
  }

  queryLexical(queryText: string, limit = 5, filter?: Record<string, any>): QueryResult[] {
    this.requireLimit(limit);
    const match = buildFtsMatch(queryText);
    if (match === null) return [];

    const { clauses, params } = buildFilter(filter, 'm.');

    // Fast path (no filter, no parents): rank inside FTS alone, then fetch
    // only winning rows. Joining the wide main table before LIMIT would
    // touch every matched row's embedding blob during the scan.
    if (clauses.length === 0 && !this.hasParents()) {
      const ranked = this.stmt(`
        SELECT f.rowid AS rowid, bm25(${this.ftsTableName}) AS score
        FROM ${this.ftsTableName} f
        WHERE f.content MATCH ?
        ORDER BY score ASC LIMIT ?
      `).all<{ rowid: number | bigint; score: number }>(match, limit);
      const results: QueryResult[] = [];
      for (const hit of ranked) {
        const row = this.stmt(`SELECT id, content, metadata, created_at FROM ${this.tableName} WHERE rowid = ?`).get<MemoryRow>(toRowid(hit.rowid));
        if (row) results.push({ memory: this.toMemory(row), distance: hit.score });
      }
      return results;
    }

    const where = [parentExclusion('m.'), ...clauses].join(' AND ');
    const rows = this.stmt(`
      SELECT m.id, m.content, m.metadata, m.created_at, bm25(${this.ftsTableName}) AS score
      FROM ${this.ftsTableName} f
      JOIN ${this.tableName} m ON m.rowid = f.rowid
      WHERE f.content MATCH ? AND ${where}
      ORDER BY score ASC LIMIT ?
    `).all<MemoryRow & { score: number }>(match, ...params, limit);

    return rows.map((row) => ({ memory: this.toMemory(row), distance: row.score }));
  }

  private toMemory(row: MemoryRow): Memory {
    return {
      id: row.id,
      content: row.content,
      metadata: JSON.parse(row.metadata),
      createdAt: row.created_at,
    };
  }

  getById(id: string): Memory | null {
    const row = this.stmt(`SELECT id, content, metadata, embedding, created_at FROM ${this.tableName} WHERE id = ?`).get<MemoryRow>(id);
    if (!row) return null;
    let embedding: number[] | undefined;
    if (row.embedding) {
      try { embedding = Array.from(decodeVector(row.embedding)); } catch { embedding = undefined; }
    }
    return { ...this.toMemory(row), embedding };
  }

  getAll(filter?: Record<string, any>): Memory[] {
    const { clauses, params } = buildFilter(filter, '');
    const where = clauses.length > 0 ? ` WHERE ${clauses.join(' AND ')}` : '';
    const rows = this.stmt(`SELECT id, content, metadata, created_at FROM ${this.tableName}${where}`).all<MemoryRow>(...params);
    return rows.map((row) => this.toMemory(row));
  }

  getAllWithEmbeddings(filter?: Record<string, any>): Memory[] {
    const { clauses, params } = buildFilter(filter, '');
    const where = clauses.length > 0 ? ` WHERE ${clauses.join(' AND ')}` : '';
    const rows = this.stmt(`SELECT id, content, metadata, embedding, created_at FROM ${this.tableName}${where}`).all<MemoryRow>(...params);
    return rows.map((row) => {
      const memory = this.toMemory(row);
      if (row.embedding) {
        try { memory.embedding = Array.from(decodeVector(row.embedding)); } catch { /* leave undefined */ }
      }
      return memory;
    });
  }

  count(filter?: Record<string, any>): number {
    const { clauses, params } = buildFilter(filter, '');
    const where = clauses.length > 0 ? ` WHERE ${clauses.join(' AND ')}` : '';
    const row = this.stmt(`SELECT COUNT(*) AS c FROM ${this.tableName}${where}`).get<{ c: number }>(...params);
    return row?.c ?? 0;
  }

  delete(id: string): void {
    const runTx = this.db.transaction(() => {
      if (this.isVectorExtensionLoaded) {
        const row = this.stmt(`SELECT rowid FROM ${this.tableName} WHERE id = ?`).get<{ rowid: number | bigint }>(id);
        if (row) this.stmt(`DELETE FROM ${this.vecTableName} WHERE rowid = ?`).run(toRowid(row.rowid));
      }
      this.stmt(`DELETE FROM ${this.tableName} WHERE id = ?`).run(id);
    });
    runTx();
  }

  setCache(queryText: string, responseText: string, embedding: number[], ttlSeconds: number): void {
    this.requireEmbedding(embedding);
    if (!Number.isFinite(ttlSeconds) || ttlSeconds < 0) throw new RangeError('ttlSeconds must be a non-negative number');
    const buffer = encodeVector(embedding);
    const createdAt = Math.floor(Date.now() / 1000);

    const runTx = this.db.transaction(() => {
      if (this.isVectorExtensionLoaded) {
        const existing = this.stmt(`SELECT rowid FROM ${this.cacheTableName} WHERE query_text = ?`).get<{ rowid: number | bigint }>(queryText);
        if (existing) this.stmt(`DELETE FROM ${this.vecCacheTableName} WHERE rowid = ?`).run(toRowid(existing.rowid));
      }
      this.stmt(`
        INSERT INTO ${this.cacheTableName} (query_text, response_text, embedding, created_at, ttl_seconds)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(query_text) DO UPDATE SET
          response_text = excluded.response_text,
          embedding = excluded.embedding,
          created_at = excluded.created_at,
          ttl_seconds = excluded.ttl_seconds
      `).run(queryText, responseText, buffer, createdAt, ttlSeconds);

      if (this.isVectorExtensionLoaded) {
        const actual = this.stmt(`SELECT rowid FROM ${this.cacheTableName} WHERE query_text = ?`).get<{ rowid: number | bigint }>(queryText);
        if (!actual) throw new Error('Failed to resolve cache rowid after upsert');
        this.stmt(`INSERT INTO ${this.vecCacheTableName} (rowid, embedding) VALUES (?, ?)`).run(toRowid(actual.rowid), buffer);
      }
    });
    runTx();
  }

  getCache(queryEmbedding: number[], threshold: number): string | null {
    this.requireEmbedding(queryEmbedding);
    if (!Number.isFinite(threshold) || threshold < 0) throw new RangeError('threshold must be a non-negative number');
    const buffer = encodeVector(queryEmbedding);
    const now = Math.floor(Date.now() / 1000);
    const unexpired = `(created_at + ttl_seconds > ?)`;
    const countRow = this.stmt(`SELECT COUNT(*) AS c FROM ${this.cacheTableName} WHERE ${unexpired}`).get<{ c: number }>(now);
    if (!countRow || countRow.c === 0) return null;

    if (this.isVectorExtensionLoaded) {
      // k covers every cache row (vec0 ranks before filtering), so an
      // expired nearest neighbour can never shadow a valid one behind it.
      const totalRow = this.stmt(`SELECT COUNT(*) AS c FROM ${this.cacheTableName}`).get<{ c: number }>();
      const rows = this.stmt(`
        SELECT c.response_text, v.distance
        FROM ${this.vecCacheTableName} v
        JOIN ${this.cacheTableName} c ON c.rowid = v.rowid
        WHERE v.embedding MATCH ? AND k = ? AND (c.created_at + c.ttl_seconds > ?)
      `).all<{ response_text: string; distance: number }>(buffer, totalRow?.c ?? 0, now);
      rows.sort((a, b) => a.distance - b.distance);
      const hit = rows.find((r) => r.distance <= threshold);
      return hit ? hit.response_text : null;
    }

    const rows = this.stmt(`SELECT response_text, embedding FROM ${this.cacheTableName} WHERE ${unexpired}`).all<{ response_text: string; embedding?: Uint8Array | null }>(now);
    const queryArr = new Float32Array(queryEmbedding);
    let best: string | null = null;
    let minDistance = Infinity;
    for (const row of rows) {
      if (!row.embedding) continue;
      const distance = cosineDistance(decodeVector(row.embedding), queryArr);
      if (distance < minDistance) { minDistance = distance; best = row.response_text; }
    }
    return best !== null && minDistance <= threshold ? best : null;
  }

  clearCache(): void {
    const runTx = this.db.transaction(() => {
      if (this.isVectorExtensionLoaded) this.db.exec(`DELETE FROM ${this.vecCacheTableName}`);
      this.db.exec(`DELETE FROM ${this.cacheTableName}`);
    });
    runTx();
  }

  clear(): void {
    const runTx = this.db.transaction(() => {
      this.db.exec(`DELETE FROM ${this.tableName}`);
      if (this.isVectorExtensionLoaded) {
        this.db.exec(`DELETE FROM ${this.vecTableName}`);
        this.db.exec(`DELETE FROM ${this.vecCacheTableName}`);
      }
      this.db.exec(`DELETE FROM ${this.cacheTableName}`);
      this.db.exec(`DELETE FROM sqlite_sequence WHERE name IN ('${this.tableName}', '${this.cacheTableName}')`);
    });
    runTx();
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.stmts.clear();
    this.db.close();
  }

  getIsVectorExtensionLoaded(): boolean {
    return this.isVectorExtensionLoaded;
  }
}
