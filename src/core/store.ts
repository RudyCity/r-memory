/**
 * SQLite persistence layer (single implementation).
 *
 * SQLite is the source of truth: typed memory columns, a tags junction,
 * typed edges, rooms, an append-only timeline, hashed tombstones, and a
 * separate document engine (documents + chunks). The optional sqlite-vec
 * `vec0` tables are a rebuildable index over the embedding BLOBs in the
 * main tables; without the extension every vector query falls back to an
 * exact JS cosine scan with identical distances.
 *
 * Schema version 4 (per collection, in `rmemory_schema_versions`):
 * migrates pre-v2, v2, and v3 databases in place - embeddings are
 * recovered from old vec-only tables before the index is recreated with
 * cosine, tags/type join the FTS index, and chunks gain a vec0 index.
 */

import { chmodSync, existsSync } from 'node:fs';
import * as sqliteVec from 'sqlite-vec';
import type {
  CaptureStatus,
  DoctorReport,
  DocumentChunk,
  DocumentRecord,
  EdgeRelation,
  ExportEntry,
  Memory,
  MemoryEdge,
  MemoryInsert,
  MemoryType,
  ListOrder,
  ListPageResult,
  Observation,
  ObservationStatus,
  QueryResult,
  RepairReport,
  Room,
  SkillRecord,
  SourceType,
  StoreStats,
  TimelineEvent,
  Tombstone,
  VerifyReport,
} from './types.js';
import type { AuthorType } from './types.js';
import { cosineDistance } from './scoring.js';
import { openDatabase, type PreparedStatement, type SqlParam, type SqliteDriver } from '../database/driver.js';
import {
  buildFilter,
  buildFtsMatch,
  contentValueHash,
  decodeVector,
  encodeVector,
  normalizeContentValue,
  toRowid,
  validateIdentifier,
  type FtsMatchMode,
} from './store-support.js';

export { contentValueHash, normalizeContentValue };
export type { FtsMatchMode };

import {
  assertVectorDimensions,
  backfillBlobsFromVec,
  backfillQuantizedIndex,
  backfillVecIndex,
  buildStoreTables,
  createAuxiliaryTables,
  createFtsTables,
  createScaleIndexes,
  ensureColumn,
  ensureQuantizedVecTable,
  MEMORY_COLUMNS,
  migrateToV3,
  migrateToV4,
  migrateToV5,
  migrateToV6,
  migrateToV7,
  migrateToV8,
  migrateToV9,
  schemaVersionOf,
  setSchemaVersionOf,
  type MemoryRow,
  type StoreTables,
} from './store-schema.js';

import { DocumentStore, type ChunkInsert, type DocumentRecordInsert } from './store-documents.js';
import { HealthStore } from './store-health.js';
import { CaptureStore, type ObservationInsert } from './store-capture.js';
import { CacheStore } from './store-cache.js';
import { GraphStore } from './store-graph.js';
import { QueryStore } from './store-query.js';
import { AuditStore } from './store-audit.js';
import { MemoryWriteStore } from './store-write.js';
import { AnnIndex, loadUsearchModule } from './ann.js';

export type { ChunkInsert };
export type { ObservationInsert };

export const SCHEMA_VERSION = 9;

/** Per-connection page-cache ceiling in KiB (see initialize pragmas). */
export const DEFAULT_CACHE_SIZE_KIB = -64000;

/**
 * Memory-mapped I/O window. Measured ~3x faster exact vec0 scans at
 * 10k×384d (12.2ms → 4.0ms per MATCH) by avoiding pager copy-out on the
 * hot scan path. The mapping is demand-paged and capped at this size;
 * no VACUUM is ever issued against these databases.
 */
export const DEFAULT_MMAP_BYTES = 268435456;

/** Query scope shared by vector, lexical, list, and count reads. */
export interface MemoryScope {
  filter?: Record<string, unknown>;
  room?: string;
  /** ANY-match: a memory needs at least one listed tag. */
  tags?: string[];
  type?: MemoryType;
  includeDeprecated?: boolean;
  at?: number;
  after?: number;
  before?: number;
  excludeIds?: string[];
  /** Keep only rows with trust_score >= this floor. */
  minTrust?: number;
  /** ANY-match entity filter. */
  entities?: string[];
  /** Exact category filter. */
  category?: string;
}

/** Partial memory update persisted by `updateMemory` (created_at is never touched here). */
export interface MemoryPatch {
  content?: string;
  embedding?: number[];
  metadata?: Record<string, unknown>;
  tags?: string[];
  memoryType?: MemoryType;
  importance?: number;
  pinned?: boolean;
  author?: string | null;
  authorType?: AuthorType;
  source?: string | null;
  sourceType?: SourceType;
  slug?: string | null;
  validFrom?: number | null;
  validUntil?: number | null;
  entities?: string[];
  category?: string | null;
  trustScore?: number;
  sourceHash?: string | null;
  /** Explicit `updated_at` (sync version-clock pinning); defaults to now. Internal paths only. */
  updatedAt?: number;
}

/** Decoded keyset cursor payload: sort-key values of the last row of a page. */
interface ListCursorPayload {
  v: 1;
  o: ListOrder;
  /** created_at of the last row. */
  c: number;
  /** rowid of the last row (final tie-breaker in every order). */
  r: number;
  /** pinned flag (importance order only). */
  p?: number;
  /** importance (importance order only). */
  i?: number;
}

function encodeListCursor(payload: ListCursorPayload): string {
  return Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
}

function decodeListCursor(cursor: string, order: ListOrder): ListCursorPayload {
  let parsed: unknown;
  try {
    parsed = JSON.parse(Buffer.from(cursor, 'base64url').toString('utf8'));
  } catch {
    throw new TypeError('Invalid list cursor');
  }
  if (!parsed || typeof parsed !== 'object') throw new TypeError('Invalid list cursor');
  const p = parsed as Record<string, unknown>;
  if (p.v !== 1 || typeof p.o !== 'string' || !Number.isSafeInteger(p.c) || !Number.isSafeInteger(p.r)) {
    throw new TypeError('Invalid list cursor');
  }
  if (p.o !== order) {
    throw new RangeError(`List cursor was created for order '${p.o}'; this query uses '${order}'`);
  }
  const payload: ListCursorPayload = { v: 1, o: order, c: p.c as number, r: p.r as number };
  if (order === 'importance') {
    if ((p.p !== 0 && p.p !== 1) || typeof p.i !== 'number' || !Number.isFinite(p.i)) {
      throw new TypeError('Invalid list cursor');
    }
    payload.p = p.p as number;
    payload.i = p.i as number;
  }
  return payload;
}

function validateBatchSize(batchSize: number): void {
  if (!Number.isSafeInteger(batchSize) || batchSize < 1 || batchSize > 10000) {
    throw new RangeError('batchSize must be an integer between 1 and 10000');
  }
}


export class SQLiteStore {
  private db: SqliteDriver;
  private stmts = new Map<string, PreparedStatement>();
  private closed = false;
  private isVectorExtensionLoaded = false;
  readonly collection: string;
  readonly dimensions: number;
  readonly readOnly: boolean;
  private t: StoreTables;
  private documents: DocumentStore;
  private cache: CacheStore;
  private graph: GraphStore;
  private query: QueryStore;
  private audit: AuditStore;
  private health: HealthStore;
  private capture: CaptureStore;
  private write: MemoryWriteStore;
  private annIndex: AnnIndex | null = null;
  private annRef: { current: AnnIndex | null } = { current: null };
  private annRequested = false;
  private annInitStarted = false;
  private annAuto = false;
  // Default auto-enable threshold. At 2,000 rows the exact vec0 scan
  // already costs tens of ms per query (measured ~27ms at 10k×384d)
  // while ANN candidate generation is ~0.1ms with exact rescoring;
  // measured top-10 overlap vs exact at 2,000 vectors was 1.000.
  private annAutoThreshold = 2000;
  private annOpsSinceCheck = 0;
  private annQuantization: import('./types.js').AnnQuantization = 'i8';
  private secureFilePermissions = true;
  private dbPathStr: string;

  constructor(dbPath: string, collectionName = 'memories', dimensions: number, options: { disableNativeVector?: boolean; readOnly?: boolean; ann?: boolean | 'auto'; annAutoThreshold?: number; annQuantization?: import('./types.js').AnnQuantization; secureFilePermissions?: boolean } = {}) {
    validateIdentifier(collectionName, 'collection name');
    if (!Number.isSafeInteger(dimensions) || dimensions < 1 || dimensions > 8192) {
      throw new RangeError('Embedding dimensions must be an integer between 1 and 8192');
    }
    this.collection = collectionName;
    this.dimensions = dimensions;
    this.readOnly = options.readOnly === true;
    this.annRequested = options.ann === true;
    this.annAuto = options.ann === 'auto';
    this.annAutoThreshold = options.annAutoThreshold ?? 2000;
    this.annQuantization = options.annQuantization ?? 'i8';
    this.secureFilePermissions = options.secureFilePermissions !== false;
    this.dbPathStr = dbPath;
    this.t = buildStoreTables(collectionName);
    try {
      this.db = openDatabase(dbPath, { readOnly: this.readOnly });
    } catch (error) {
      if (this.readOnly) {
        throw new Error('Database does not exist (read-only open requires an existing database file)', { cause: error });
      }
      throw error;
    }
    this.documents = new DocumentStore(this.db, this.t, this.dimensions, () => this.isVectorExtensionLoaded);
    this.cache = new CacheStore(this.db, this.t, this.dimensions, () => this.isVectorExtensionLoaded, this.readOnly);
    this.graph = new GraphStore(this.db, this.t);
    this.query = new QueryStore(this.db, this.t, () => this.isVectorExtensionLoaded);
    this.audit = new AuditStore(this.db, this.t);
    this.health = new HealthStore(this.db, this.t, this.collection, SCHEMA_VERSION, () => this.isVectorExtensionLoaded);
    this.capture = new CaptureStore(this.db, this.t);
    this.write = new MemoryWriteStore(this.db, this.t, this.dimensions, () => this.isVectorExtensionLoaded, (sql) => this.stmt(sql), this.annRef);
    try {
      this.initialize(options.disableNativeVector === true);
    } catch (error) {
      try {
        this.db.close();
      } catch {
        /* already closed */
      }
      throw error;
    }
  }

  private stmt(sql: string): PreparedStatement {
    if (this.closed) throw new Error('SQLiteStore is closed');
    let statement = this.stmts.get(sql);
    if (!statement) {
      statement = this.db.prepare(sql);
      this.stmts.set(sql, statement);
      // Bound the cache: SQL strings embeds the arity of IN-lists, so an
      // unbounded map grows (and pins native statements) for the life of
      // a long-running process. Evict oldest-first beyond the cap.
      while (this.stmts.size > 512) {
        const oldest = this.stmts.keys().next().value;
        if (oldest === undefined) break;
        this.stmts.delete(oldest);
      }
    }
    return statement;
  }

  private initialize(disableNativeVector = false): void {
    const t = this.t;
    if (this.readOnly) {
      if (!disableNativeVector) {
        try {
          this.db.loadExtension(sqliteVec.getLoadablePath());
          const version = this.db.prepare('SELECT vec_version() AS v').get<{ v: string }>();
          this.isVectorExtensionLoaded = Boolean(version?.v);
        } catch {
          this.isVectorExtensionLoaded = false;
        }
      }
      const exists = this.db
        .prepare("SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?")
        .get<{ name: string }>(t.memories);
      if (!exists) {
        throw new Error('Database does not exist (read-only open requires an existing database file)');
      }
      const existingVersion = schemaVersionOf(this.db, this.collection);
      if (existingVersion > SCHEMA_VERSION) {
        throw new Error(
          `Database schema v${existingVersion} is newer than the supported v${SCHEMA_VERSION}; upgrade r-memory to open it`,
        );
      }
      this.db.exec(`PRAGMA cache_size = ${DEFAULT_CACHE_SIZE_KIB}`);
      this.db.exec(`PRAGMA mmap_size = ${DEFAULT_MMAP_BYTES}`);
      this.initAnn();
      return;
    }
    this.db.exec('PRAGMA journal_mode = WAL');
    // WAL + NORMAL keeps commits atomic without an fsync per transaction;
    // a crash can lose the last transaction but never corrupts the database.
    this.db.exec('PRAGMA synchronous = NORMAL');
    this.db.exec('PRAGMA busy_timeout = 5000');
    // Page cache ceiling (64MB, grown on demand): the SQLite default
    // (~2MB) thrashes once the index working set (id/type/hash/session +
    // v7 composites + vec shadows + FTS) outgrows it — measured insert
    // throughput collapsing 929/s -> 97/s by 100k rows at the default,
    // vs 2668/s -> 1285/s at 64MB (docs/scaling.md, WS6).
    this.db.exec(`PRAGMA cache_size = ${DEFAULT_CACHE_SIZE_KIB}`);
    this.db.exec(`PRAGMA mmap_size = ${DEFAULT_MMAP_BYTES}`);

    if (!disableNativeVector) {
      try {
        this.db.loadExtension(sqliteVec.getLoadablePath());
        const version = this.db.prepare('SELECT vec_version() AS v').get<{ v: string }>();
        this.isVectorExtensionLoaded = Boolean(version?.v);
      } catch {
        this.isVectorExtensionLoaded = false;
      }
    }

    let version = schemaVersionOf(this.db, this.collection);
    if (version > SCHEMA_VERSION) {
      throw new Error(
        `Database schema v${version} is newer than the supported v${SCHEMA_VERSION}; upgrade r-memory to open it`,
      );
    }

    this.db.exec(`
      CREATE TABLE IF NOT EXISTS ${t.memories} (
        rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        id TEXT UNIQUE NOT NULL,
        content TEXT NOT NULL,
        metadata TEXT NOT NULL,
        embedding BLOB,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL DEFAULT 0,
        memory_type TEXT NOT NULL DEFAULT 'fact',
        importance REAL NOT NULL DEFAULT 0.5,
        pinned INTEGER NOT NULL DEFAULT 0,
        author TEXT,
        author_type TEXT NOT NULL DEFAULT 'agent',
        source TEXT,
        source_type TEXT NOT NULL DEFAULT 'user',
        slug TEXT,
        access_count INTEGER NOT NULL DEFAULT 0,
        recall_count INTEGER NOT NULL DEFAULT 0,
        last_accessed_at INTEGER,
        deprecated_at INTEGER,
        valid_from INTEGER,
        valid_until INTEGER,
        content_hash TEXT,
        tags_text TEXT NOT NULL DEFAULT '',
        entities TEXT NOT NULL DEFAULT '[]',
        category TEXT,
        source_hash TEXT,
        trust_score REAL NOT NULL DEFAULT 0.5
      );
      CREATE TABLE IF NOT EXISTS ${t.cache} (
        rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        query_text TEXT UNIQUE NOT NULL,
        response_text TEXT NOT NULL,
        embedding BLOB,
        created_at INTEGER NOT NULL,
        ttl_seconds INTEGER NOT NULL
      );
    `);
    // Legacy column guarantees (pre-unification databases).
    ensureColumn(this.db, t.memories, 'embedding', 'BLOB');
    ensureColumn(this.db, t.memories, 'updated_at', 'INTEGER NOT NULL DEFAULT 0');
    ensureColumn(this.db, t.memories, 'memory_type', "TEXT NOT NULL DEFAULT 'fact'");
    ensureColumn(this.db, t.memories, 'importance', 'REAL NOT NULL DEFAULT 0.5');
    ensureColumn(this.db, t.memories, 'pinned', 'INTEGER NOT NULL DEFAULT 0');
    ensureColumn(this.db, t.memories, 'author', 'TEXT');
    ensureColumn(this.db, t.memories, 'author_type', "TEXT NOT NULL DEFAULT 'agent'");
    ensureColumn(this.db, t.memories, 'source', 'TEXT');
    ensureColumn(this.db, t.memories, 'source_type', "TEXT NOT NULL DEFAULT 'user'");
    ensureColumn(this.db, t.memories, 'slug', 'TEXT');
    ensureColumn(this.db, t.memories, 'access_count', 'INTEGER NOT NULL DEFAULT 0');
    ensureColumn(this.db, t.memories, 'recall_count', 'INTEGER NOT NULL DEFAULT 0');
    ensureColumn(this.db, t.memories, 'last_accessed_at', 'INTEGER');
    ensureColumn(this.db, t.memories, 'deprecated_at', 'INTEGER');
    ensureColumn(this.db, t.memories, 'valid_from', 'INTEGER');
    ensureColumn(this.db, t.memories, 'valid_until', 'INTEGER');
    ensureColumn(this.db, t.memories, 'content_hash', 'TEXT');
    ensureColumn(this.db, t.memories, 'tags_text', "TEXT NOT NULL DEFAULT ''");
    // v9 columns guaranteed early: MEMORY_COLUMNS includes them and
    // pre-v9 migration steps (moveLegacyDocumentRows in migrateToV3)
    // SELECT MEMORY_COLUMNS before migrateToV9 runs. The v9 migration
    // still backfills values and creates the room-alias table.
    ensureColumn(this.db, t.memories, 'entities', "TEXT NOT NULL DEFAULT '[]'");
    ensureColumn(this.db, t.memories, 'category', 'TEXT');
    ensureColumn(this.db, t.memories, 'source_hash', 'TEXT');
    ensureColumn(this.db, t.memories, 'trust_score', 'REAL NOT NULL DEFAULT 0.5');
    ensureColumn(this.db, t.cache, 'embedding', 'BLOB');

    createAuxiliaryTables(this.db, this.t);
    ensureColumn(this.db, t.chunks, 'char_start', 'INTEGER');
    ensureColumn(this.db, t.chunks, 'char_end', 'INTEGER');
    ensureColumn(this.db, t.observations, 'redacted_kinds', "TEXT NOT NULL DEFAULT '[]'");
    ensureColumn(this.db, t.timeline, 'chain_hash', 'TEXT');
    ensureColumn(this.db, t.documents, 'parent_id', 'TEXT');
    ensureColumn(this.db, t.documents, 'sort_order', 'INTEGER NOT NULL DEFAULT 0');
    ensureColumn(this.db, t.skills, 'usage_count', 'INTEGER NOT NULL DEFAULT 0');
    ensureColumn(this.db, t.skills, 'approved', 'INTEGER NOT NULL DEFAULT 0');

    if (this.isVectorExtensionLoaded) {
      // Recover vec-only embeddings into the main table first; from here
      // on the BLOB columns are the source of truth.
      backfillBlobsFromVec(this.db, t.memories, t.vec);
      backfillBlobsFromVec(this.db, t.cache, t.vecCache);

      if (version < 2) {
        // Pre-v2 vec tables use vec0's default L2 metric; recreate them
        // with cosine so native distances match the fallback exactly.
        this.db.exec(`DROP TABLE IF EXISTS ${t.vec}`);
        this.db.exec(`DROP TABLE IF EXISTS ${t.vecCache}`);
        version = 2;
        setSchemaVersionOf(this.db, this.collection, 2);
      }
      assertVectorDimensions(this.db, this.t.vec, this.dimensions, this.collection);
      assertVectorDimensions(this.db, this.t.vecQuantized, this.dimensions, this.collection);
      assertVectorDimensions(this.db, this.t.vecChunks, this.dimensions, this.collection);
      this.db.exec(`
        CREATE VIRTUAL TABLE IF NOT EXISTS ${t.vec} USING vec0(
          rowid INTEGER PRIMARY KEY,
          embedding float[${this.dimensions}] distance_metric=cosine
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS ${t.vecCache} USING vec0(
          rowid INTEGER PRIMARY KEY,
          embedding float[${this.dimensions}] distance_metric=cosine
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS ${t.vecChunks} USING vec0(
          rowid INTEGER PRIMARY KEY,
          embedding float[${this.dimensions}] distance_metric=cosine
        );
      `);
      ensureQuantizedVecTable(this.db, this.t, this.dimensions);
      backfillVecIndex(this.db, t.memories, t.vec);
      backfillVecIndex(this.db, t.cache, t.vecCache);
      backfillVecIndex(this.db, t.chunks, t.vecChunks);
      backfillQuantizedIndex(this.db, this.t);
    } else {
      backfillBlobsFromVec(this.db, t.memories, t.vec);
      backfillBlobsFromVec(this.db, t.cache, t.vecCache);
    }

    createFtsTables(this.db, this.t);

    if (version < 3) {
      migrateToV3(this.db, this.t, this.isVectorExtensionLoaded);
      // Legacy document rows just moved into chunks need vec index rows too.
      if (this.isVectorExtensionLoaded) backfillVecIndex(this.db, t.chunks, t.vecChunks);
      version = 3;
      setSchemaVersionOf(this.db, this.collection, 3);
    }
    if (version < 4) {
      migrateToV4(this.db, this.t, this.isVectorExtensionLoaded, this.dimensions);
      version = 4;
      setSchemaVersionOf(this.db, this.collection, 4);
    }
    if (version < 5) {
      migrateToV5(this.db, this.t);
      version = 5;
      setSchemaVersionOf(this.db, this.collection, 5);
    }
    if (version < 6) {
      migrateToV6(this.db, this.t);
      version = 6;
      setSchemaVersionOf(this.db, this.collection, 6);
    }
    if (version < 7) {
      migrateToV7(this.db, this.t);
      version = 7;
      setSchemaVersionOf(this.db, this.collection, 7);
    }
    if (version < 8) {
      migrateToV8(this.db, this.t, this.isVectorExtensionLoaded, this.dimensions);
      version = 8;
      setSchemaVersionOf(this.db, this.collection, 8);
    }
    if (version < SCHEMA_VERSION) {
      migrateToV9(this.db, this.t);
      setSchemaVersionOf(this.db, this.collection, SCHEMA_VERSION);
    }

    this.db.exec(`
      CREATE INDEX IF NOT EXISTS idx_${t.memories}_created ON ${t.memories}(created_at);
      CREATE INDEX IF NOT EXISTS idx_${t.memories}_type ON ${t.memories}(memory_type);
      CREATE INDEX IF NOT EXISTS idx_${t.memories}_hash ON ${t.memories}(content_hash);
      CREATE INDEX IF NOT EXISTS idx_${t.tags}_tag ON ${t.tags}(tag);
      CREATE INDEX IF NOT EXISTS idx_${t.edges}_src ON ${t.edges}(source_id);
      CREATE INDEX IF NOT EXISTS idx_${t.edges}_tgt ON ${t.edges}(target_id);
      CREATE INDEX IF NOT EXISTS idx_${t.roomMemories}_mem ON ${t.roomMemories}(memory_id);
      CREATE INDEX IF NOT EXISTS idx_${t.timeline}_mem ON ${t.timeline}(memory_id);
      CREATE INDEX IF NOT EXISTS idx_${t.chunks}_doc ON ${t.chunks}(document_id, chunk_index);
      CREATE INDEX IF NOT EXISTS idx_${t.observations}_status ON ${t.observations}(status, captured_at);
      CREATE INDEX IF NOT EXISTS idx_${t.documents}_type ON ${t.documents}(content_type);
      CREATE INDEX IF NOT EXISTS idx_${t.memories}_meta_session ON ${t.memories}(json_extract(metadata, '$.session'));
    `);
    // Idempotent on every open (like the indexes above); the v7 migration
    // additionally drops the superseded single-column deprecated index
    // and runs ANALYZE once. Note that index is intentionally not
    // recreated here - idx_..._dep_created covers it by prefix.
    createScaleIndexes(this.db, this.t);
    this.initAnn();
    this.hardenFilePermissions();
  }

  /**
   * Best-effort owner-only permissions (0600) on the database file and
   * its WAL/ANN sidecars. Silent no-op on platforms or filesystems
   * where chmod is unsupported (e.g. Windows ACLs); never fails open.
   */
  private hardenFilePermissions(): void {
    if (this.readOnly || !this.secureFilePermissions) return;
    const path = this.dbPathStr;
    if (!path || path === ':memory:') return;
    const candidates = [
      path,
      `${path}-wal`,
      `${path}-shm`,
      `${path}-journal`,
      `${path}.${this.collection}.usearch`,
      `${path}.${this.collection}.usearch.meta.json`,
    ];
    for (const candidate of candidates) {
      try {
        if (existsSync(candidate)) chmodSync(candidate, 0o600);
      } catch {
        /* best-effort hardening only */
      }
    }
  }

  /**
   * Loads or rebuilds the optional HNSW index from embedding BLOBs
   * (no-op unless ANN was requested). The native usearch binding is
   * loaded lazily/asynchronously: until it resolves, queries use the
   * exact paths (annIndex stays null), and dual-writes resume once
   * the index opens (open() rebuilds from BLOBs, so rows written
   * during the load window are included).
   */
  private initAnn(): void {
    if (this.annInitStarted) return;
    this.annInitStarted = true;
    if (!this.annRequested && !this.annAuto) return;
    void loadUsearchModule().then((mod) => {
      if (!mod || this.closed) return;
      try {
        this.openAnnIndex();
      } catch {
        /* exact fallback remains active */
      }
    });
  }

  private openAnnIndex(): void {
    const filePath = this.dbPathStr === ':memory:' ? null : `${this.dbPathStr}.${this.collection}.usearch`;
    const expected =
      this.stmt(`SELECT COUNT(*) AS c FROM ${this.t.memories} WHERE embedding IS NOT NULL`).get<{ c: number }>()?.c ?? 0;
    if (this.annAuto && expected < this.annAutoThreshold) return;
    this.annIndex = AnnIndex.open({
      dimensions: this.dimensions,
      filePath,
      expectedCount: expected,
      readOnly: this.readOnly,
      dataVersion: () => this.dataVersion(),
      quantization: this.annQuantization,
      loadAll: () => this.annLoadAllRows(),
    });
    this.annRef.current = this.annIndex;
  }

  /** Streams every embedded row (bounded peak memory for huge corpora during ANN (re)builds). */
  private *annLoadAllRows(): Generator<{ rowid: bigint; vector: Float32Array }> {
    const rows = this.stmt(`SELECT rowid, embedding FROM ${this.t.memories} WHERE embedding IS NOT NULL`).iterate<{
      rowid: number | bigint;
      embedding: Uint8Array;
    }>();
    for (const row of rows) {
      try {
        yield { rowid: BigInt(row.rowid), vector: decodeVector(row.embedding) };
      } catch {
        /* skip corrupt blobs */
      }
    }
  }

  /** Dimension guard: reopening with a different width than the stored vec table fails clearly. */
  private requireEmbedding(embedding: number[]): void {
    if (
      !Array.isArray(embedding) ||
      embedding.length !== this.dimensions ||
      !embedding.every((value) => Number.isFinite(value))
    ) {
      throw new RangeError('Expected a finite embedding of ' + this.dimensions + ' dimensions');
    }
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

  private scopeWhere(scope: MemoryScope, alias: string): { clauses: string[]; params: SqlParam[] } {
    return this.query.scopeWhere(scope, alias);
  }

  private toMemory(row: MemoryRow, tags: string[]): Memory {
    return this.query.toMemory(row, tags);
  }

  private attachTags(rows: MemoryRow[]): Memory[] {
    return this.query.attachTags(rows);
  }

  // ---------------------------------------------------------------- memories

  insertMemory(row: MemoryInsert): void {
    this.write.insertMemory(row);
  }

  /** Atomically upserts many rows in a single transaction (validate-all-first). */
  insertMemories(rows: MemoryInsert[]): void {
    this.write.insertMemories(rows);
  }

  /** Partial update; never touches created_at or access counters. Returns false when the id is unknown. */
  updateMemory(id: string, patch: MemoryPatch): boolean {
    return this.write.updateMemory(id, patch);
  }

  getMemory(id: string, options: { withEmbedding?: boolean } = {}): Memory | null {
    const embeddingCol = options.withEmbedding ? ', embedding' : '';
    const row = this.stmt(`SELECT ${MEMORY_COLUMNS}${embeddingCol} FROM ${this.t.memories} WHERE id = ?`).get<MemoryRow>(id);
    if (!row) return null;
    const [memory] = this.attachTags([row]);
    if (options.withEmbedding && row.embedding) {
      try {
        memory.embedding = Array.from(decodeVector(row.embedding));
      } catch {
        /* leave embedding undefined on a corrupt blob */
      }
    }
    return memory;
  }

  /** Id of the active memory whose normalized content hashes to `hash`, or null. */
  /** Id of a soft-deleted memory with this content hash, or null. */
  findDeprecatedIdByContentHash(hash: string): string | null {
    const row = this.stmt(
      `SELECT id FROM ${this.t.memories} WHERE content_hash = ? AND deprecated_at IS NOT NULL ORDER BY rowid ASC LIMIT 1`,
    ).get<{ id: string }>(hash);
    return row?.id ?? null;
  }

  findIdByContentHash(hash: string): string | null {
    const row = this.stmt(
      `SELECT id FROM ${this.t.memories} WHERE content_hash = ? AND deprecated_at IS NULL LIMIT 1`,
    ).get<{ id: string }>(hash);
    return row?.id ?? null;
  }

  listMemories(scope: MemoryScope & { order?: 'recent' | 'oldest' | 'importance'; limit?: number; offset?: number } = {}): Memory[] {
    const { clauses, params } = this.scopeWhere(scope, 'm.');
    const where = clauses.length > 0 ? `WHERE ${clauses.join(' AND ')}` : '';
    const order =
      scope.order === 'oldest'
        ? 'm.created_at ASC, m.rowid ASC'
        : scope.order === 'importance'
          ? 'm.pinned DESC, m.importance DESC, m.created_at DESC, m.rowid DESC'
          : 'm.created_at DESC, m.rowid DESC';
    const limit = scope.limit ?? 100;
    this.requireLimit(limit);
    const offset = scope.offset ?? 0;
    if (!Number.isSafeInteger(offset) || offset < 0) throw new RangeError('offset must be a non-negative integer');
    const rows = this.stmt(
      `SELECT ${MEMORY_COLUMNS.split(', ').map((c) => `m.${c}`).join(', ')} FROM ${this.t.memories} m ${where} ORDER BY ${order} LIMIT ? OFFSET ?`,
    ).all<MemoryRow>(...params, limit, offset);
    return this.attachTags(rows);
  }

  /**
   * Keyset (cursor) pagination over the same scope/order contract as
   * `listMemories`. Page cost is flat at any depth (no OFFSET scan);
   * the cursor carries the last row's sort key plus rowid tie-breaker.
   * Results are identical to walking `listMemories` with limit/offset.
   */
  listPageMemories(
    scope: MemoryScope & { order?: ListOrder } = {},
    options: { cursor?: string | null; limit?: number } = {},
  ): ListPageResult {
    const order: ListOrder = scope.order ?? 'recent';
    const limit = options.limit ?? 100;
    this.requireLimit(limit);
    const { clauses, params } = this.scopeWhere(scope, 'm.');
    const allParams: SqlParam[] = [...params];
    if (options.cursor !== undefined && options.cursor !== null) {
      const cur = decodeListCursor(options.cursor, order);
      if (order === 'oldest') {
        clauses.push('(m.created_at > ? OR (m.created_at = ? AND m.rowid > ?))');
        allParams.push(cur.c, cur.c, cur.r);
      } else if (order === 'importance') {
        clauses.push(
          '(m.pinned < ?'
          + ' OR (m.pinned = ? AND m.importance < ?)'
          + ' OR (m.pinned = ? AND m.importance = ? AND m.created_at < ?)'
          + ' OR (m.pinned = ? AND m.importance = ? AND m.created_at = ? AND m.rowid < ?))',
        );
        allParams.push(cur.p!, cur.p!, cur.i!, cur.p!, cur.i!, cur.c, cur.p!, cur.i!, cur.c, cur.r);
      } else {
        clauses.push('(m.created_at < ? OR (m.created_at = ? AND m.rowid < ?))');
        allParams.push(cur.c, cur.c, cur.r);
      }
    }
    const where = clauses.length > 0 ? `WHERE ${clauses.join(' AND ')}` : '';
    const orderBy =
      order === 'oldest'
        ? 'm.created_at ASC, m.rowid ASC'
        : order === 'importance'
          ? 'm.pinned DESC, m.importance DESC, m.created_at DESC, m.rowid DESC'
          : 'm.created_at DESC, m.rowid DESC';
    // limit+1 probe: hasMore without a COUNT(*) over the whole scope.
    const rows = this.stmt(
      `SELECT m.rowid AS rowid, ${MEMORY_COLUMNS.split(', ').map((c) => `m.${c}`).join(', ')} FROM ${this.t.memories} m ${where} ORDER BY ${orderBy} LIMIT ?`,
    ).all<MemoryRow>(...allParams, limit + 1);
    const hasMore = rows.length > limit;
    const pageRows = hasMore ? rows.slice(0, limit) : rows;
    const items = this.attachTags(pageRows);
    let nextCursor: string | null = null;
    if (hasMore && pageRows.length > 0) {
      const last = pageRows[pageRows.length - 1];
      const payload: ListCursorPayload = {
        v: 1,
        o: order,
        c: last.created_at,
        r: Number(toRowid(last.rowid)),
      };
      if (order === 'importance') {
        payload.p = last.pinned === 1 ? 1 : 0;
        payload.i = last.importance;
      }
      nextCursor = encodeListCursor(payload);
    }
    return { items, nextCursor, hasMore };
  }

  /**
   * Streaming iteration over a scope in stable (created_at, rowid) order,
   * one keyset page at a time. Memory stays bounded by `batchSize`
   * regardless of collection size; rows inserted mid-iteration may or
   * may not appear (each page is its own query).
   */
  *iterateMemories(scope: MemoryScope & { order?: ListOrder } = {}, batchSize = 500): Generator<Memory> {
    validateBatchSize(batchSize);
    let cursor: string | null = null;
    for (;;) {
      const page = this.listPageMemories(scope, { cursor, limit: batchSize });
      yield* page.items;
      if (!page.hasMore) return;
      cursor = page.nextCursor;
    }
  }

  /**
   * Batched streaming version of `getAllWithEmbeddings`: yields pages of
   * memories (rowid order) instead of materializing the whole set.
   * `afterRowid` resumes after a checkpoint; `onRowids` receives each
   * page's rowids (aligned with the yielded memories) for checkpointing.
   */
  *iterateWithEmbeddings(
    filter?: Record<string, unknown>,
    batchSize = 500,
    options: { afterRowid?: number; onRowids?: (rowids: number[]) => void } = {},
  ): Generator<Memory[]> {
    validateBatchSize(batchSize);
    const { clauses, params } = buildFilter(filter, 'm.');
    const where = [`m.deprecated_at IS NULL`, ...clauses];
    let afterRowid = options.afterRowid ?? 0;
    for (;;) {
      const rows = this.stmt(
        `SELECT m.rowid AS rowid, ${MEMORY_COLUMNS.split(', ').map((c) => `m.${c}`).join(', ')}, m.embedding FROM ${this.t.memories} m WHERE ${[...where, 'm.rowid > ?'].join(' AND ')} ORDER BY m.rowid ASC LIMIT ?`,
      ).all<MemoryRow>(...params, afterRowid, batchSize);
      if (rows.length === 0) return;
      const memories = this.attachTags(rows);
      rows.forEach((row, i) => {
        if (row.embedding) {
          try {
            memories[i].embedding = Array.from(decodeVector(row.embedding));
          } catch {
            /* leave undefined */
          }
        }
      });
      afterRowid = Number(toRowid(rows[rows.length - 1].rowid));
      options.onRowids?.(rows.map((r) => Number(toRowid(r.rowid))));
      yield memories;
      if (rows.length < batchSize) return;
    }
  }

  /** Active memories carrying embeddings (consolidation candidate pool). */
  getAllWithEmbeddings(filter?: Record<string, unknown>): Memory[] {
    const { clauses, params } = buildFilter(filter, 'm.');
    const where = [`m.deprecated_at IS NULL`, ...clauses].join(' AND ');
    const rows = this.stmt(
      `SELECT ${MEMORY_COLUMNS.split(', ').map((c) => `m.${c}`).join(', ')}, m.embedding FROM ${this.t.memories} m WHERE ${where}`,
    ).all<MemoryRow>(...params);
    const memories = this.attachTags(rows);
    rows.forEach((row, i) => {
      if (row.embedding) {
        try {
          memories[i].embedding = Array.from(decodeVector(row.embedding));
        } catch {
          /* leave undefined */
        }
      }
    });
    return memories;
  }

  countMemories(scope: MemoryScope = {}): number {
    const { clauses, params } = this.scopeWhere(scope, '');
    const where = clauses.length > 0 ? `WHERE ${clauses.join(' AND ')}` : '';
    const row = this.stmt(`SELECT COUNT(*) AS c FROM ${this.t.memories} ${where}`).get<{ c: number }>(...params);
    return row?.c ?? 0;
  }

  /**
   * Vector search dispatch: ANN (HNSW) when enabled and healthy,
   * otherwise the exact vec0/JS paths. ANN results are rescored with
   * exact cosine distances, so returned distances/similarities are exact
   * for the rows returned; only candidate generation is approximate.
   */
  queryVector(queryEmbedding: number[], limit: number, scope: MemoryScope = {}): QueryResult[] {
    // Lazy auto-promotion: a long-lived store opened below the ANN
    // threshold starts using the index once the corpus grows past it,
    // without needing a reopen. The recount inside initAnn() runs at
    // most once per 1024 vector queries.
    if (this.annAuto && !this.annIndex && ++this.annOpsSinceCheck >= 1024) {
      this.annOpsSinceCheck = 0;
      this.initAnn();
    }
    if (this.annIndex && this.annIndex.size > 0) {
      try {
        if (this.annIndex.isStale()) {
          // Another connection committed writes since this index was
          // loaded: rebuild from BLOBs before searching. Own writes do
          // not move data_version, so this only fires for foreign writers.
          this.annIndex.rebuild(this.annLoadAllRows());
        }
        return this.queryVectorAnn(queryEmbedding, limit, scope);
      } catch {
        /* fall through to the exact path */
      }
    }
    return this.queryVectorExact(queryEmbedding, limit, scope);
  }

  private queryVectorAnn(queryEmbedding: number[], limit: number, scope: MemoryScope): QueryResult[] {
    this.requireEmbedding(queryEmbedding);
    this.requireLimit(limit);
    const ann = this.annIndex as AnnIndex;
    const t = this.t;
    const { clauses, params } = this.scopeWhere(scope, 'm.');
    const where = clauses.length > 0 ? clauses.join(' AND ') : '1=1';
    const total = ann.size;
    let k = Math.min(total, Math.max(limit * 8, 256));
    const queryArr = new Float32Array(queryEmbedding);
    for (;;) {
      const hits = ann.search(queryArr, k);
      if (hits.length === 0) return [];
      const ids = hits.map((h) => h.rowid);
      const rows = this.stmt(
        `SELECT ${MEMORY_COLUMNS.split(', ').map((c) => `m.${c}`).join(', ')}, m.embedding FROM ${t.memories} m WHERE m.rowid IN (${ids.map(() => '?').join(', ')}) AND ${where}`,
      ).all<MemoryRow>(...ids, ...params);
      const scored: Array<{ row: MemoryRow; distance: number }> = [];
      for (const row of rows) {
        if (!row.embedding) continue;
        try {
          scored.push({ row, distance: cosineDistance(decodeVector(row.embedding), queryArr) });
        } catch {
          /* skip corrupt blobs */
        }
      }
      scored.sort((a, b) => a.distance - b.distance);
      if (scored.length >= limit || k >= total) {
        const top = scored.slice(0, limit);
        const memories = this.attachTags(top.map((s) => s.row));
        return top.map((s, i) => ({ memory: memories[i], distance: s.distance, similarity: 1 - s.distance }));
      }
      k = Math.min(total, Math.max(k * 3, limit * 3));
    }
  }

  private queryVectorExact(queryEmbedding: number[], limit: number, scope: MemoryScope = {}): QueryResult[] {
    this.requireEmbedding(queryEmbedding);
    this.requireLimit(limit);
    const t = this.t;
    const { clauses, params } = this.scopeWhere(scope, 'm.');
    const where = clauses.length > 0 ? clauses.join(' AND ') : '1=1';

    const totalRow = this.stmt(`SELECT COUNT(*) AS c FROM ${t.memories}`).get<{ c: number }>();
    const total = totalRow?.c ?? 0;
    if (total === 0) return [];

    if (this.isVectorExtensionLoaded) {
      // vec0 applies MATCH + k before other WHERE clauses, so filtered
      // queries over-fetch adaptively: start at k = limit (x3 steps),
      // widening until enough rows survive the scope filters or the whole
      // index was scanned. Results are exact either way.
      const vecTotal = this.stmt(`SELECT COUNT(*) AS c FROM ${t.vec}`).get<{ c: number }>()?.c ?? total;
      let k = clauses.length === 0 ? limit : Math.min(vecTotal, Math.max(limit, Math.min(vecTotal, limit * 3)));
      let rows: Array<MemoryRow & { distance: number }> = [];
      for (;;) {
        // CROSS JOIN + NOT INDEXED pin the vec table as the driving side
        // and force a rowid PK lookup into memories. With the v7 scale
        // indexes (and ANALYZE stats) the planner otherwise drove from
        // memories via idx_dep_created and rescanned the vec table per
        // row (~250x: 8.5s vs 33ms per 100 queries at 300 rows, measured).
        rows = this.stmt(`
          SELECT ${MEMORY_COLUMNS.split(', ').map((c) => `m.${c}`).join(', ')}, v.distance
          FROM ${t.vec} v CROSS JOIN ${t.memories} m NOT INDEXED ON m.rowid = v.rowid
          WHERE v.embedding MATCH ? AND k = ? AND ${where}
        `).all<MemoryRow & { distance: number }>(encodeVector(queryEmbedding), k, ...params);
        if (rows.length >= limit || k >= vecTotal) break;
        k = Math.min(vecTotal, Math.max(k * 3, limit * 3));
      }
      rows.sort((a, b) => a.distance - b.distance);
      return rows.slice(0, limit).map((row) => ({
        memory: this.toMemory(row, []),
        distance: row.distance,
        similarity: 1 - row.distance,
      }));
    }

    // Stream rows instead of materializing the whole table per query;
    // keep only a bounded candidate pool (smallest `limit` seen so far),
    // periodically trimmed. Result is identical to sorting everything.
    const rows = this.stmt(`SELECT ${MEMORY_COLUMNS.split(', ').map((c) => `m.${c}`).join(', ')}, m.embedding FROM ${t.memories} m WHERE ${where}`).iterate<MemoryRow>(
      ...params,
    );
    const queryArr = new Float32Array(queryEmbedding);
    const scored: Array<{ row: MemoryRow; distance: number }> = [];
    const keepMax = Math.max(limit * 4, 1024);
    for (const row of rows) {
      if (!row.embedding) continue;
      scored.push({ row, distance: cosineDistance(decodeVector(row.embedding), queryArr) });
      if (scored.length > keepMax) {
        scored.sort((a, b) => a.distance - b.distance);
        scored.length = limit;
      }
    }
    scored.sort((a, b) => a.distance - b.distance);
    const top = scored.slice(0, limit);
    const memories = this.attachTags(top.map((s) => s.row));
    return top.map((s, i) => ({ memory: memories[i], distance: s.distance, similarity: 1 - s.distance }));
  }

  /**
   * Approximate vector search over the int8-quantized shadow index with
   * exact float32 rescoring of the candidate pool. Distances in the
   * result are exact (same values `queryVector` would return for those
   * rows); only candidate generation is approximate. Falls back to the
   * exact path when the vec extension or shadow index is unavailable.
   * `candidateK` defaults to `max(limit * 8, 256)` capped at the shadow
   * size; filtered scopes widen adaptively like the exact path.
   */
  queryVectorQuantized(
    queryEmbedding: number[],
    limit: number,
    scope: MemoryScope = {},
    options: { candidateK?: number } = {},
  ): QueryResult[] {
    this.requireEmbedding(queryEmbedding);
    this.requireLimit(limit);
    const candidateK = options.candidateK;
    if (candidateK !== undefined && (!Number.isSafeInteger(candidateK) || candidateK < 1)) {
      throw new RangeError('candidateK must be a positive integer');
    }
    if (!this.isVectorExtensionLoaded) return this.queryVector(queryEmbedding, limit, scope);
    const t = this.t;
    const vecqTotal = this.stmt(`SELECT COUNT(*) AS c FROM ${t.vecQuantized}`).get<{ c: number }>()?.c ?? 0;
    if (vecqTotal === 0) return this.queryVector(queryEmbedding, limit, scope);

    const { clauses, params } = this.scopeWhere(scope, 'm.');
    const where = clauses.length === 0 ? '1=1' : clauses.join(' AND ');
    const encoded = encodeVector(queryEmbedding);
    let k = Math.min(vecqTotal, Math.max(candidateK ?? Math.max(limit * 8, 256), limit));
    let rows: Array<MemoryRow & { distance: number }> = [];
    try {
      for (;;) {
        rows = this.stmt(`
          SELECT ${MEMORY_COLUMNS.split(', ').map((c) => `m.${c}`).join(', ')}, m.embedding, v.distance
          FROM ${t.vecQuantized} v CROSS JOIN ${t.memories} m NOT INDEXED ON m.rowid = v.rowid
          WHERE v.embedding MATCH (SELECT vec_quantize_int8(?, 'unit')) AND k = ? AND ${where}
        `).all<MemoryRow & { distance: number }>(encoded, k, ...params);
        if (rows.length >= limit || k >= vecqTotal) break;
        k = Math.min(vecqTotal, Math.max(k * 3, limit * 3));
      }
    } catch {
      // Some sqlite-vec builds/platforms reject the int8 subquery vector
      // ("expected to be of type int8, but a float32 vector was provided"
      // on Linux CI while Windows accepts it). Quantized search is an
      // optimization only: degrade to the exact path instead of failing.
      return this.queryVector(queryEmbedding, limit, scope);
    }

    const queryArr = new Float32Array(queryEmbedding);
    const scored: Array<{ row: MemoryRow; distance: number }> = [];
    for (const row of rows) {
      if (!row.embedding) continue;
      try {
        scored.push({ row, distance: cosineDistance(decodeVector(row.embedding), queryArr) });
      } catch {
        /* skip corrupt blobs, same as the exact fallback */
      }
    }
    scored.sort((a, b) => a.distance - b.distance);
    const top = scored.slice(0, limit);
    const memories = this.attachTags(top.map((s) => s.row));
    return top.map((s, i) => ({ memory: memories[i], distance: s.distance, similarity: 1 - s.distance }));
  }

  queryLexical(queryText: string, limit: number, scope: MemoryScope = {}, mode: FtsMatchMode = 'and'): QueryResult[] {
    this.requireLimit(limit);
    const match = buildFtsMatch(queryText, mode);
    if (match === null) return [];
    const t = this.t;
    const { clauses, params } = this.scopeWhere(scope, 'm.');

    if (clauses.length === 0) {
      const ranked = this.stmt(`
        SELECT ${t.fts}.rowid AS rowid, bm25(${t.fts}) AS score
        FROM ${t.fts} WHERE ${t.fts} MATCH ? ORDER BY score ASC LIMIT ?
      `).all<{ rowid: number | bigint; score: number }>(match, limit);
      const results: QueryResult[] = [];
      for (const hit of ranked) {
        const row = this.stmt(`SELECT ${MEMORY_COLUMNS} FROM ${t.memories} WHERE rowid = ?`).get<MemoryRow>(toRowid(hit.rowid));
        if (row) results.push({ memory: this.toMemory(row, []), distance: hit.score });
      }
      return results;
    }

    const rows = this.stmt(`
      SELECT ${MEMORY_COLUMNS.split(', ').map((c) => `m.${c}`).join(', ')}, bm25(${t.fts}) AS score
      FROM ${t.fts} CROSS JOIN ${t.memories} m NOT INDEXED ON m.rowid = ${t.fts}.rowid
      WHERE ${t.fts} MATCH ? AND ${clauses.join(' AND ')}
      ORDER BY score ASC LIMIT ?
    `).all<MemoryRow & { score: number }>(match, ...params, limit);
    return rows.map((row) => ({ memory: this.toMemory(row, []), distance: row.score }));
  }

  /** Tags are attached lazily by callers that need them; vector/lexical hits get them here in the engine. */
  attachTagsTo(results: QueryResult[]): void {
    this.query.attachTagsTo(results);
  }

  /** Increments access/recall counters for the given ids; returns the timestamp used. */
  recordAccess(ids: string[], kind: 'get' | 'recall'): number {
    const now = Date.now();
    if (ids.length === 0 || this.readOnly) return now;
    const column = kind === 'get' ? 'access_count' : 'recall_count';
    const unique = [...new Set(ids)];
    const runTx = this.db.transaction(() => {
      for (let base = 0; base < unique.length; base += 500) {
        const chunk = unique.slice(base, base + 500);
        this.stmt(
          `UPDATE ${this.t.memories} SET ${column} = ${column} + 1, last_accessed_at = ? WHERE id IN (${chunk.map(() => '?').join(', ')})`,
        ).run(now, ...chunk);
      }
    });
    runTx();
    return now;
  }

  /**
   * Soft-delete (stamp) or restore (clear) a memory. The vector row is
   * deliberately kept: scope clauses exclude deprecated rows from every
   * read path, while keeping the row indexed is what lets point-in-time
   * recall (`at`) still find the memory as it existed then.
   */
  setDeprecated(id: string, at: number | null): boolean {
    const existing = this.stmt(`SELECT rowid FROM ${this.t.memories} WHERE id = ?`).get<{ rowid: number | bigint }>(id);
    if (!existing) return false;
    this.stmt(`UPDATE ${this.t.memories} SET deprecated_at = ?, updated_at = ? WHERE id = ?`).run(at, Date.now(), id);
    return true;
  }

  /** Hard delete: row, vector, tags, edges, room links. Timeline and tombstones survive by design. */
  deleteMemory(id: string): boolean {
    const runTx = this.db.transaction(() => {
      let deleted = 0;
      if (this.isVectorExtensionLoaded || this.annIndex) {
        const row = this.stmt(`SELECT rowid FROM ${this.t.memories} WHERE id = ?`).get<{ rowid: number | bigint }>(id);
        if (row && this.isVectorExtensionLoaded) {
          this.stmt(`DELETE FROM ${this.t.vec} WHERE rowid = ?`).run(toRowid(row.rowid));
          this.stmt(`DELETE FROM ${this.t.vecQuantized} WHERE rowid = ?`).run(toRowid(row.rowid));
        }
        if (row) this.annIndex?.remove(BigInt(row.rowid));
      }
      deleted = this.changesOf(this.stmt(`DELETE FROM ${this.t.memories} WHERE id = ?`).run(id));
      this.stmt(`DELETE FROM ${this.t.tags} WHERE memory_id = ?`).run(id);
      this.stmt(`DELETE FROM ${this.t.edges} WHERE source_id = ? OR target_id = ?`).run(id, id);
      this.stmt(`DELETE FROM ${this.t.roomMemories} WHERE memory_id = ?`).run(id);
      return deleted;
    });
    return runTx() > 0;
  }

  // --------------------------------------------------------------------- tags

  listTags(): Array<{ name: string; count: number }> {
    return this.audit.listTags();
  }

  renameTag(from: string, to: string): number {
    return this.audit.renameTag(from, to);
  }

  deleteTag(tag: string): number {
    return this.audit.deleteTag(tag);
  }

  // ------------------------------------------------------------------ timeline

  appendTimeline(memoryId: string, type: string, metadata: Record<string, unknown> = {}): void {
    this.audit.appendTimeline(memoryId, type, metadata);
  }

  listTimeline(memoryId: string, limit = 50): TimelineEvent[] {
    return this.audit.listTimeline(memoryId, limit);
  }

  listAllTimeline(limit: number): TimelineEvent[] {
    return this.audit.listAllTimeline(limit);
  }

  /** Timeline events after a sync watermark, oldest first (see AuditStore). */
  listTimelineSince(sinceSeq: number, limit: number): TimelineEvent[] {
    return this.audit.listTimelineSince(sinceSeq, limit);
  }

  /** Highest timeline sequence assigned so far (sync watermark). */
  maxTimelineSeq(): number {
    return this.audit.maxTimelineSeq();
  }

  insertTimelineRow(memoryId: string, type: string, metadata: Record<string, unknown>, createdAt: number, chainHash: string | null = null): void {
    this.audit.insertTimelineRow(memoryId, type, metadata, createdAt, chainHash);
  }

  insertTombstoneRow(tombstone: Tombstone): void {
    this.audit.insertTombstoneRow(tombstone);
  }

  // ---------------------------------------------------------------- tombstones

  addTombstone(tombstone: Omit<Tombstone, 'createdAt'>): void {
    this.audit.addTombstone(tombstone);
  }

  hasTombstone(hash: string): boolean {
    return this.audit.hasTombstone(hash);
  }

  getTombstone(hash: string): { reason: string | null } | null {
    return this.audit.getTombstone(hash);
  }

  listTombstones(): Tombstone[] {
    return this.audit.listTombstones();
  }

  removeTombstone(hash: string): boolean {
    return this.audit.removeTombstone(hash);
  }

  // -------------------------------------------------------------------- edges

  addEdge(sourceId: string, targetId: string, relation: EdgeRelation): void {
    this.graph.addEdge(sourceId, targetId, relation);
  }

  listEdgesFor(memoryId: string): MemoryEdge[] {
    return this.graph.listEdgesFor(memoryId);
  }

  deleteEdge(sourceId: string, targetId: string, relation: EdgeRelation): boolean {
    return this.graph.deleteEdge(sourceId, targetId, relation);
  }

  deleteEdgesBetween(aId: string, bId: string, relation: EdgeRelation): number {
    return this.graph.deleteEdgesBetween(aId, bId, relation);
  }

  listAllEdges(limit = 10000): MemoryEdge[] {
    return this.graph.listAllEdges(limit);
  }

  hasEdge(sourceId: string, targetId: string, relation: EdgeRelation): boolean {
    return this.graph.hasEdge(sourceId, targetId, relation);
  }

  /** Streaming edge scan in PK order (see GraphStore.iterateEdges). */
  *iterateEdges(batchSize = 500): Generator<MemoryEdge> {
    yield* this.graph.iterateEdges(batchSize);
  }

  edgeCounts(ids: string[]): Map<string, { incoming: number; outgoing: number }> {
    return this.graph.edgeCounts(ids);
  }

  // --------------------------------------------------------------------- rooms

  createRoom(slug: string, title: string, description: string | null): Room {
    return this.graph.createRoom(slug, title, description);
  }

  getRoom(slug: string): Room | null {
    return this.graph.getRoom(slug);
  }

  listRooms(): Room[] {
    return this.graph.listRooms();
  }

  updateRoom(slug: string, patch: { title?: string; description?: string | null }): boolean {
    return this.graph.updateRoom(slug, patch);
  }

  deleteRoom(slug: string): boolean {
    return this.graph.deleteRoom(slug);
  }

  resolveRoomSlug(slug: string): string {
    return this.graph.resolveRoomSlug(slug);
  }

  renameRoom(oldSlug: string, newSlug: string): boolean {
    return this.graph.renameRoom(oldSlug, newSlug);
  }

  roomsForMemory(memoryId: string): string[] {
    return this.graph.roomsForMemory(memoryId);
  }

  roomsForMemories(memoryIds: string[]): Map<string, string[]> {
    return this.graph.roomsForMemories(memoryIds);
  }

  /** Count of rows stored without an embedding (deferred embed). */
  countPendingEmbeddings(): number {
    return this.stmt(`SELECT COUNT(*) AS c FROM ${this.t.memories} WHERE embedding IS NULL`)?.get<{ c: number }>()?.c ?? 0;
  }

  /** Oldest deferred-embed rows, for `embedPending()`. */
  fetchPendingEmbeddings(limit: number): Array<{ id: string; content: string }> {
    return this.stmt(
      `SELECT id, content FROM ${this.t.memories} WHERE embedding IS NULL ORDER BY created_at ASC, rowid ASC LIMIT ?`,
    ).all<{ id: string; content: string }>(limit);
  }

  linkMemoryToRoom(slug: string, memoryId: string, author: string | null): void {
    this.graph.linkMemoryToRoom(slug, memoryId, author);
  }

  unlinkMemoryFromRoom(slug: string, memoryId: string): boolean {
    return this.graph.unlinkMemoryFromRoom(slug, memoryId);
  }

  // ----------------------------------------------------------------- documents

  insertDocumentWithChunks(record: DocumentRecordInsert, chunks: ChunkInsert[]): void {
    this.documents.insertDocumentWithChunks(record, chunks);
  }

  getDocument(id: string): DocumentRecord | null {
    return this.documents.getDocument(id);
  }

  listDocuments(limit = 100, offset = 0): DocumentRecord[] {
    return this.documents.listDocuments(limit, offset);
  }

  listDocumentRefs(limit = 1000): Array<{ id: string; title: string }> {
    return this.documents.listDocumentRefs(limit);
  }

  deleteDocument(id: string): boolean {
    return this.documents.deleteDocument(id);
  }

  getChunk(id: string): DocumentChunk | null {
    return this.documents.getChunk(id);
  }

  listSearchableChunks(): Array<{ chunk: DocumentChunk; embedding: number[] }> {
    return this.documents.listSearchableChunks();
  }

  queryChunksLexical(
    text: string,
    limit: number,
    mode: FtsMatchMode = 'and',
    contentType?: string,
  ): Array<{ chunk: DocumentChunk; document: DocumentRecord; score: number }> {
    return this.documents.queryChunksLexical(text, limit, mode, contentType);
  }

  queryChunksVector(
    queryEmbedding: number[],
    limit: number,
    contentType?: string,
  ): Array<{ chunk: DocumentChunk; document: DocumentRecord; distance: number; similarity: number }> {
    return this.documents.queryChunksVector(queryEmbedding, limit, contentType);
  }

  upsertSkill(record: SkillRecord): void {
    this.documents.upsertSkill(record);
  }

  getSkillRecord(slug: string): SkillRecord | null {
    return this.documents.getSkillRecord(slug);
  }

  listSkillRecords(): SkillRecord[] {
    return this.documents.listSkillRecords();
  }

  documentIdsWithPrefix(prefix: string): string[] {
    return this.documents.documentIdsWithPrefix(prefix);
  }

  recordSkillUsage(slug: string): boolean {
    return this.documents.recordSkillUsage(slug);
  }

  setSkillApproved(slug: string, approved: boolean): boolean {
    return this.documents.setSkillApproved(slug, approved);
  }

  appendSkillLedger(slug: string, action: string, detail: Record<string, unknown> = {}): void {
    this.documents.appendSkillLedger(slug, action, detail);
  }

  listSkillLedger(slug: string | null, limit: number): import('./types.js').SkillLedgerEntry[] {
    return this.documents.listSkillLedger(slug, limit);
  }

  skillMeanVectors(): Array<{ slug: string; vector: number[] }> {
    return this.documents.skillMeanVectors();
  }

  listDocumentChunks(documentId: string): DocumentChunk[] {
    return this.documents.listDocumentChunks(documentId);
  }

  listDocumentChildren(parentId: string | null, limit = 100, offset = 0): DocumentRecord[] {
    return this.documents.listDocumentChildren(parentId, limit, offset);
  }

  updateDocumentParent(id: string, parentId: string | null, sortOrder: number): boolean {
    return this.documents.updateDocumentParent(id, parentId, sortOrder);
  }

  documentMeanVectors(): Array<{ documentId: string; vector: number[] }> {
    return this.documents.documentMeanVectors();
  }

  // --------------------------------------------------------------------- cache

  setCache(queryText: string, responseText: string, embedding: number[], ttlSeconds: number): void {
    this.cache.setCache(queryText, responseText, embedding, ttlSeconds);
  }

  getCache(queryEmbedding: number[], threshold: number): string | null {
    return this.cache.getCache(queryEmbedding, threshold);
  }

  deleteExpiredCache(): number {
    return this.cache.deleteExpiredCache();
  }

  clearCache(): void {
    this.cache.clearCache();
  }

  // -------------------------------------------------------------- export/stats

  exportRows(options: { withEmbeddings?: boolean } = {}): ExportEntry[] {
    return this.query.exportRows(options);
  }

  /** Streaming `exportRows` (see QueryStore.iterateExportEntries). */
  *iterateExportEntries(options: { withEmbeddings?: boolean; batchSize?: number } = {}): Generator<ExportEntry> {
    yield* this.query.iterateExportEntries(options);
  }

  stats(): StoreStats {
    return { ...this.query.stats(), annEnabled: this.getIsAnnEnabled() };
  }

  verifyCounts(): { activeMemories: number; vectorRows: number | null; quantizedVectorRows: number | null; chunkVectorRows: number | null } {
    return this.query.verifyCounts();
  }

  // ------------------------------------------------------------ health/capture

  doctorReport(): DoctorReport {
    return this.health.doctor();
  }

  verifyReport(): VerifyReport {
    return this.health.verify();
  }

  repairIndexes(): Omit<RepairReport, 'reembedded'> {
    const repaired = this.health.repairIndexes();
    const expiredCacheRemoved = this.cache.deleteExpiredCache();
    return { ...repaired, expiredCacheRemoved };
  }

  insertObservation(row: ObservationInsert): { id: string; duplicate: boolean } {
    return this.capture.insertObservation(row);
  }

  findObservationIdByHash(hash: string): string | null {
    return this.capture.findObservationIdByHash(hash);
  }

  listObservations(status?: ObservationStatus, limit = 100): Observation[] {
    return this.capture.listObservations(status, limit);
  }

  claimObservations(limit: number): Observation[] {
    return this.capture.claimObservations(limit);
  }

  finishObservation(id: string, status: 'done' | 'failed', memoryIds: string[], error: string | null): void {
    this.capture.finishObservation(id, status, memoryIds, error);
  }

  releaseObservation(id: string, error: string | null): void {
    this.capture.releaseObservation(id, error);
  }

  reapStaleExtracting(leaseMs: number, maxAttempts: number): number {
    return this.capture.reapStaleExtracting(leaseMs, maxAttempts);
  }

  insertObservationRow(row: ObservationInsert & { status: ObservationStatus; attempts: number; claimedAt: number | null; finishedAt: number | null; memoryIds: string[]; error: string | null }): void {
    this.capture.insertObservationRow(row);
  }

  listCaptureSessions(): import('./types.js').CaptureSessionSummary[] {
    return this.capture.listCaptureSessions();
  }

  listSessionTurns(sessionId: string, limit = 200): Observation[] {
    return this.capture.listSessionTurns(sessionId, limit);
  }

  observationCounts(): CaptureStatus {
    return this.capture.statusCounts();
  }

  // ------------------------------------------------- maintenance checkpoints

  /** Stored resumable cursor (last processed rowid) for a maintenance job, or null. */
  getMaintenanceCheckpoint(job: string): number | null {
    const row = this.stmt('SELECT cursor_rowid FROM rmemory_maintenance_checkpoints WHERE job = ?').get<{ cursor_rowid: number | bigint }>(job);
    return row ? Number(toRowid(row.cursor_rowid)) : null;
  }

  setMaintenanceCheckpoint(job: string, cursorRowid: number): void {
    this.stmt(
      'INSERT INTO rmemory_maintenance_checkpoints (job, cursor_rowid, updated_at) VALUES (?, ?, ?)'
      + ' ON CONFLICT(job) DO UPDATE SET cursor_rowid = excluded.cursor_rowid, updated_at = excluded.updated_at',
    ).run(job, cursorRowid, Date.now());
  }

  clearMaintenanceCheckpoint(job: string): void {
    this.stmt('DELETE FROM rmemory_maintenance_checkpoints WHERE job = ?').run(job);
  }

  /** Clears memories, vectors, tags, edges, room links, and the semantic cache (rooms/documents/timeline/tombstones are kept). */
  clear(): void {
    const t = this.t;
    const runTx = this.db.transaction(() => {
      this.db.exec(`DELETE FROM ${t.memories}`);
      this.db.exec(`DELETE FROM ${t.tags}`);
      this.db.exec(`DELETE FROM ${t.edges}`);
      this.db.exec(`DELETE FROM ${t.roomMemories}`);
      if (this.isVectorExtensionLoaded) {
        this.db.exec(`DELETE FROM ${t.vec}`);
        this.db.exec(`DELETE FROM ${t.vecQuantized}`);
        this.db.exec(`DELETE FROM ${t.vecCache}`);
      }
      this.db.exec(`DELETE FROM ${t.cache}`);
      this.db.exec(`DELETE FROM sqlite_sequence WHERE name IN ('${t.memories}', '${t.cache}')`);
    });
    runTx();
    this.annIndex?.clear();
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    try {
      this.annIndex?.flush(false);
    } catch {
      /* persistence is best-effort; the index rebuilds from BLOBs next open */
    }
    this.stmts.clear();
    this.db.close();
  }

  getIsVectorExtensionLoaded(): boolean {
    return this.isVectorExtensionLoaded;
  }

  /** True when the HNSW ANN index is active for this store. */
  getIsAnnEnabled(): boolean {
    return this.annIndex !== null && this.annIndex.size > 0;
  }

  /**
   * SQLite `data_version`: increments when another connection commits
   * changes to this database. Used to invalidate per-instance caches
   * (recall cache) when a different instance/process writes.
   */
  dataVersion(): number {
    const row = this.stmt('PRAGMA data_version').get<{ data_version: number }>();
    return row?.data_version ?? 0;
  }
}

export type { AuthorType };
