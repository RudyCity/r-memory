/**
 * Schema creation and migration for the SQLite store (schema v8).
 *
 * Owns every DDL statement: table creation, per-collection schema
 * versioning, column backfills for legacy databases, the v2 -> v3 data
 * migration (including moving legacy document-as-memory rows into the
 * document tables), and vec-index backfills. `SQLiteStore` in store.ts
 * orchestrates when each piece runs.
 */

import type { SqliteDriver } from '../database/driver.js';
import { contentValueHash, sourceHashFor, toRowid, trustScoreFor } from './store-support.js';
import type { AuthorType, SourceType } from './types.js';

/** Per-collection table names (legacy naming kept for on-disk compatibility). */
export interface StoreTables {
  memories: string;
  vec: string;
  /** int8-quantized shadow of `vec` for approximate candidate generation (v8). */
  vecQuantized: string;
  vecChunks: string;
  fts: string;
  cache: string;
  vecCache: string;
  tags: string;
  edges: string;
  rooms: string;
  roomMemories: string;
  roomAliases: string;
  timeline: string;
  tombstones: string;
  documents: string;
  chunks: string;
  chunksFts: string;
  observations: string;
  skills: string;
  skillLedger: string;
}

/** Raw memories-table row as read back from SQLite. */
export interface MemoryRow {
  rowid: number | bigint;
  id: string;
  content: string;
  metadata: string;
  embedding?: Uint8Array | null;
  created_at: number;
  updated_at: number;
  memory_type: string;
  importance: number;
  pinned: number;
  author: string | null;
  author_type: string;
  source: string | null;
  source_type: string;
  slug: string | null;
  access_count: number;
  recall_count: number;
  last_accessed_at: number | null;
  deprecated_at: number | null;
  valid_from: number | null;
  valid_until: number | null;
  content_hash: string | null;
  entities: string;
  category: string | null;
  source_hash: string | null;
  trust_score: number;
}

export const MEMORY_COLUMNS =
  'id, content, metadata, created_at, updated_at, memory_type, importance, pinned, author, author_type, source, source_type, slug, access_count, recall_count, last_accessed_at, deprecated_at, valid_from, valid_until, content_hash, entities, category, source_hash, trust_score';

export function buildStoreTables(collectionName: string): StoreTables {
  return {
    memories: `memories_${collectionName}`,
    vec: `vec_memories_${collectionName}`,
    vecQuantized: `vec_quantized_memories_${collectionName}`,
    vecChunks: `vec_chunks_${collectionName}`,
    fts: `fts_${collectionName}`,
    cache: `cache_memories_${collectionName}`,
    vecCache: `vec_cache_memories_${collectionName}`,
    tags: `memory_tags_${collectionName}`,
    edges: `memory_edges_${collectionName}`,
    rooms: `rooms_${collectionName}`,
    roomMemories: `room_memories_${collectionName}`,
    roomAliases: `room_aliases_${collectionName}`,
    timeline: `timeline_${collectionName}`,
    tombstones: `rejected_values_${collectionName}`,
    documents: `documents_${collectionName}`,
    chunks: `document_chunks_${collectionName}`,
    chunksFts: `documents_fts_${collectionName}`,
    observations: `observations_${collectionName}`,
    skills: `skills_${collectionName}`,
    skillLedger: `skill_ledger_${collectionName}`,
  };
}
  export function schemaVersionOf(db: SqliteDriver, collection: string): number {
    db.exec('CREATE TABLE IF NOT EXISTS rmemory_schema_versions (collection TEXT PRIMARY KEY, version INTEGER NOT NULL)');
    const row = db.prepare('SELECT version FROM rmemory_schema_versions WHERE collection = ?').get<{ version: number }>(collection);
    return row?.version ?? 0;
  }

  export function setSchemaVersionOf(db: SqliteDriver, collection: string, version: number): void {
    db.exec('CREATE TABLE IF NOT EXISTS rmemory_schema_versions (collection TEXT PRIMARY KEY, version INTEGER NOT NULL)');
    db.prepare(
      'INSERT INTO rmemory_schema_versions (collection, version) VALUES (?, ?) ON CONFLICT(collection) DO UPDATE SET version = excluded.version',
    ).run(collection, version);
  }

  export function ensureColumn(db: SqliteDriver, table: string, column: string, ddlType: string): void {
    const cols = db.prepare(`PRAGMA table_info(${table})`).all<{ name: string }>();
    if (!cols.some((c) => c.name === column)) {
      db.exec(`ALTER TABLE ${table} ADD COLUMN ${column} ${ddlType}`);
    }
  }

  export function assertVectorDimensions(db: SqliteDriver, vecTable: string, dimensions: number, collection: string): void {
    const row = db
      .prepare("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?")
      .get<{ sql: string | null }>(vecTable);
    const match = row?.sql?.match(/(?:float|int8)\[(\d+)\]/);
    if (match && Number(match[1]) !== dimensions) {
      throw new RangeError(
        `Collection "${collection}" was created with ${match[1]}-dimension vectors; refusing to reopen with ${dimensions} dimensions`,
      );
    }
  }

  export function createAuxiliaryTables(db: SqliteDriver, t: StoreTables): void {
    db.exec(`
      CREATE TABLE IF NOT EXISTS ${t.tags} (
        memory_id TEXT NOT NULL, tag TEXT NOT NULL,
        PRIMARY KEY (memory_id, tag)
      );
      CREATE TABLE IF NOT EXISTS ${t.edges} (
        source_id TEXT NOT NULL, target_id TEXT NOT NULL, relation TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        PRIMARY KEY (source_id, target_id, relation)
      );
      CREATE TABLE IF NOT EXISTS ${t.rooms} (
        slug TEXT PRIMARY KEY, title TEXT NOT NULL, description TEXT,
        created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS ${t.roomMemories} (
        room_slug TEXT NOT NULL, memory_id TEXT NOT NULL, author TEXT,
        created_at INTEGER NOT NULL,
        PRIMARY KEY (room_slug, memory_id)
      );
      CREATE TABLE IF NOT EXISTS ${t.roomAliases} (
        alias TEXT PRIMARY KEY, room_slug TEXT NOT NULL,
        created_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS ${t.timeline} (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        memory_id TEXT NOT NULL, type TEXT NOT NULL, metadata TEXT NOT NULL,
        created_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS ${t.tombstones} (
        hash TEXT PRIMARY KEY, preview TEXT NOT NULL, reason TEXT,
        memory_id TEXT, created_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS ${t.documents} (
        id TEXT PRIMARY KEY, title TEXT NOT NULL, content TEXT NOT NULL,
        metadata TEXT NOT NULL, content_type TEXT NOT NULL,
        parent_id TEXT, sort_order INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS ${t.chunks} (
        rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        id TEXT UNIQUE NOT NULL, document_id TEXT NOT NULL, chunk_index INTEGER NOT NULL,
        heading TEXT, content TEXT NOT NULL, embedding BLOB,
        is_parent INTEGER NOT NULL DEFAULT 0, parent_id TEXT,
        char_start INTEGER, char_end INTEGER,
        created_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS ${t.observations} (
        id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL,
        content TEXT NOT NULL, content_hash TEXT UNIQUE NOT NULL, source TEXT,
        status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
        claimed_at INTEGER, finished_at INTEGER, memory_ids TEXT NOT NULL DEFAULT '[]',
        error TEXT, redacted_kinds TEXT NOT NULL DEFAULT '[]', captured_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS ${t.skills} (
        slug TEXT PRIMARY KEY, name TEXT NOT NULL, source_path TEXT NOT NULL,
        content_hash TEXT NOT NULL, file_count INTEGER NOT NULL, total_bytes INTEGER NOT NULL,
        usage_count INTEGER NOT NULL DEFAULT 0, approved INTEGER NOT NULL DEFAULT 0,
        indexed_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS ${t.skillLedger} (
        seq INTEGER PRIMARY KEY AUTOINCREMENT, slug TEXT NOT NULL, action TEXT NOT NULL,
        detail TEXT NOT NULL DEFAULT '{}', created_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_${t.skillLedger}_slug ON ${t.skillLedger}(slug, seq);
      CREATE TABLE IF NOT EXISTS rmemory_maintenance_checkpoints (
        job TEXT PRIMARY KEY, cursor_rowid INTEGER NOT NULL, updated_at INTEGER NOT NULL
      );
    `);
  }

  export function createFtsTables(db: SqliteDriver, t: StoreTables): void {
    db.exec(`
      CREATE VIRTUAL TABLE IF NOT EXISTS ${t.fts} USING fts5(
        content, tags_text, memory_type, content='${t.memories}', content_rowid='rowid'
      );
      CREATE TRIGGER IF NOT EXISTS trg_${t.memories}_ai AFTER INSERT ON ${t.memories} BEGIN
        INSERT INTO ${t.fts}(rowid, content, tags_text, memory_type) VALUES (new.rowid, new.content, new.tags_text, new.memory_type);
      END;
      CREATE TRIGGER IF NOT EXISTS trg_${t.memories}_ad AFTER DELETE ON ${t.memories} BEGIN
        INSERT INTO ${t.fts}(${t.fts}, rowid, content, tags_text, memory_type) VALUES('delete', old.rowid, old.content, old.tags_text, old.memory_type);
      END;
      CREATE TRIGGER IF NOT EXISTS trg_${t.memories}_au AFTER UPDATE OF content, tags_text, memory_type ON ${t.memories} BEGIN
        INSERT INTO ${t.fts}(${t.fts}, rowid, content, tags_text, memory_type) VALUES('delete', old.rowid, old.content, old.tags_text, old.memory_type);
        INSERT INTO ${t.fts}(rowid, content, tags_text, memory_type) VALUES (new.rowid, new.content, new.tags_text, new.memory_type);
      END;
      CREATE VIRTUAL TABLE IF NOT EXISTS ${t.chunksFts} USING fts5(
        content, content='${t.chunks}', content_rowid='rowid'
      );
      CREATE TRIGGER IF NOT EXISTS trg_${t.chunks}_ai AFTER INSERT ON ${t.chunks} BEGIN
        INSERT INTO ${t.chunksFts}(rowid, content) VALUES (new.rowid, coalesce(new.heading, '') || ' ' || new.content);
      END;
      CREATE TRIGGER IF NOT EXISTS trg_${t.chunks}_ad AFTER DELETE ON ${t.chunks} BEGIN
        INSERT INTO ${t.chunksFts}(${t.chunksFts}, rowid, content) VALUES('delete', old.rowid, coalesce(old.heading, '') || ' ' || old.content);
      END;
      CREATE TRIGGER IF NOT EXISTS trg_${t.chunks}_au AFTER UPDATE OF content, heading ON ${t.chunks} BEGIN
        INSERT INTO ${t.chunksFts}(${t.chunksFts}, rowid, content) VALUES('delete', old.rowid, coalesce(old.heading, '') || ' ' || old.content);
        INSERT INTO ${t.chunksFts}(rowid, content) VALUES (new.rowid, coalesce(new.heading, '') || ' ' || new.content);
      END;
    `);
  }

  /**
   * Scale indexes (v7): composite indexes matching the measured hot
   * paths. Baseline EXPLAIN showed the previous single-column indexes
   * forced a TEMP B-TREE sort over the whole active set on every list
   * page. Trade-off: three more indexes (~tens of bytes/row each) and
   * slightly slower writes, in exchange for index-ordered pages that
   * stop at LIMIT and covering counts.
   *
   * - (deprecated_at, created_at DESC, rowid DESC): serves recent and
   *   oldest list walks plus keyset continuations (the deprecated_at
   *   IS NULL / equality prefix is constant within a walk) and
   *   deprecated-range lifecycle scans. Supersedes the old
   *   single-column deprecated_at index (dropped in migrateToV7).
   * - (memory_type, created_at DESC, rowid DESC) WHERE active: serves
   *   type-filtered recent pages and active type counts.
   * - (pinned, importance, created_at, rowid) WHERE active: serves
   *   importance-ordered pages with no sort step.
   */
  export function createScaleIndexes(db: SqliteDriver, t: StoreTables): void {
    db.exec(`
      CREATE INDEX IF NOT EXISTS idx_${t.memories}_dep_created ON ${t.memories}(deprecated_at, created_at DESC, rowid DESC);
      CREATE INDEX IF NOT EXISTS idx_${t.memories}_type_recent ON ${t.memories}(memory_type, created_at DESC, rowid DESC) WHERE deprecated_at IS NULL;
      CREATE INDEX IF NOT EXISTS idx_${t.memories}_active_importance ON ${t.memories}(pinned DESC, importance DESC, created_at DESC, rowid DESC) WHERE deprecated_at IS NULL;
    `);
  }

  /**
   * v6 -> v7: scale indexes plus a one-time ANALYZE so the planner has
   * real cardinality stats for the new composite indexes. Index
   * creation is transactional DDL in SQLite; no rows are rewritten.
   */
  export function migrateToV7(db: SqliteDriver, t: StoreTables): void {
    createScaleIndexes(db, t);
    db.exec(`DROP INDEX IF EXISTS idx_${t.memories}_deprecated`);
    db.exec('ANALYZE');
  }

  /** int8-quantized shadow vec table (v8): 1 byte/dim vs 4 for float32. */
  export function ensureQuantizedVecTable(db: SqliteDriver, t: StoreTables, dimensions: number): void {
    db.exec(`
      CREATE VIRTUAL TABLE IF NOT EXISTS ${t.vecQuantized} USING vec0(
        rowid INTEGER PRIMARY KEY,
        embedding int8[${dimensions}] distance_metric=cosine
      );
    `);
  }

  /**
   * Fill quantized rows for memories whose float embedding has no shadow
   * row yet. Batched JS loop (not INSERT...SELECT): vec0 rejects a
   * table-sourced SELECT into an int8 column with a type error, while
   * the parameterized quantize form used on the write path is accepted.
   * Pages by rowid keyset so a 1M-row backfill stays memory-bounded.
   */
  export function backfillQuantizedIndex(db: SqliteDriver, t: StoreTables): void {
    const selectMissing = db.prepare(`
      SELECT m.rowid AS rowid, m.embedding AS embedding
      FROM ${t.memories} m
      LEFT JOIN ${t.vecQuantized} v ON v.rowid = m.rowid
      WHERE v.rowid IS NULL AND m.embedding IS NOT NULL AND m.rowid > ?
      ORDER BY m.rowid ASC
      LIMIT 1000
    `);
    const insert = db.prepare(`INSERT INTO ${t.vecQuantized} (rowid, embedding) SELECT ?, vec_quantize_int8(?, 'unit')`);
    let afterRowid = 0;
    for (;;) {
      const rows = selectMissing.all<{ rowid: number | bigint; embedding: Uint8Array }>(afterRowid);
      if (rows.length === 0) return;
      for (const row of rows) {
        insert.run(toRowid(row.rowid), row.embedding);
      }
      afterRowid = Number(toRowid(rows[rows.length - 1].rowid));
      if (rows.length < 1000) return;
    }
  }

  /**
   * v7 -> v8: int8-quantized shadow index for approximate recall
   * candidate generation with exact float32 rescoring. Additive only:
   * the float vec table and BLOB columns are untouched, and databases
   * opened without the vec extension simply never create the shadow.
   */
  export function migrateToV8(db: SqliteDriver, t: StoreTables, vecLoaded: boolean, dimensions: number): void {
    if (!vecLoaded) return;
    ensureQuantizedVecTable(db, t, dimensions);
    backfillQuantizedIndex(db, t);
  }

  /**
   * v8 -> v9: first-class entities/category columns, provenance trust
   * score + source hash, and the room-alias table (renamed rooms keep
   * their old slug working). Entities/category are backfilled from
   * metadata when present; trust and hash are computed from the stored
   * provenance fields. Additive only.
   */
  export function migrateToV9(db: SqliteDriver, t: StoreTables): void {
    ensureColumn(db, t.memories, 'entities', "TEXT NOT NULL DEFAULT '[]'");
    ensureColumn(db, t.memories, 'category', 'TEXT');
    ensureColumn(db, t.memories, 'source_hash', 'TEXT');
    ensureColumn(db, t.memories, 'trust_score', 'REAL NOT NULL DEFAULT 0.5');
    db.exec(`
      CREATE TABLE IF NOT EXISTS ${t.roomAliases} (
        alias TEXT PRIMARY KEY, room_slug TEXT NOT NULL,
        created_at INTEGER NOT NULL
      );
    `);
    const rows = db
      .prepare(
        `SELECT rowid, content, metadata, author, author_type, source, source_type, memory_type, pinned, created_at FROM ${t.memories}`,
      )
      .all<{
        rowid: number | bigint;
        content: string;
        metadata: string;
        author: string | null;
        author_type: string;
        source: string | null;
        source_type: string;
        memory_type: string;
        pinned: number;
        created_at: number;
      }>();
    if (rows.length === 0) return;
    const update = db.prepare(
      `UPDATE ${t.memories} SET entities = ?, category = ?, trust_score = ?, source_hash = ? WHERE rowid = ?`,
    );
    const runTx = db.transaction(() => {
      for (const row of rows) {
        let entities: string[] = [];
        let category: string | null = null;
        try {
          const meta = JSON.parse(row.metadata) as Record<string, unknown>;
          if (Array.isArray(meta.entities)) {
            entities = meta.entities.filter((v): v is string => typeof v === 'string');
          }
          if (typeof meta.category === 'string') category = meta.category;
        } catch {
          /* keep defaults */
        }
        const authorType = (row.author_type === 'human' ? 'human' : 'agent') as AuthorType;
        const sourceType = row.source_type as SourceType;
        const trust = trustScoreFor(sourceType, authorType, row.pinned === 1);
        const hash = sourceHashFor({
          content: row.content,
          author: row.author,
          authorType,
          source: row.source,
          sourceType,
          createdAt: row.created_at,
          memoryType: row.memory_type,
        });
        update.run(JSON.stringify(entities), category, trust, hash, toRowid(row.rowid));
      }
    });
    runTx();
  }

  /**
   * v5 -> v6: capture redaction audit column, document hierarchy columns
   * (parent_id/sort_order; depth/path derived on read), skill usage and
   * approval columns.
   */
  export function migrateToV6(db: SqliteDriver, t: StoreTables): void {
    ensureColumn(db, t.observations, 'redacted_kinds', "TEXT NOT NULL DEFAULT '[]'");
    ensureColumn(db, t.documents, 'parent_id', 'TEXT');
    ensureColumn(db, t.documents, 'sort_order', 'INTEGER NOT NULL DEFAULT 0');
    ensureColumn(db, t.skills, 'usage_count', 'INTEGER NOT NULL DEFAULT 0');
    ensureColumn(db, t.skills, 'approved', 'INTEGER NOT NULL DEFAULT 0');
  }

  /**
   * v4 -> v5: capture-queue (`observations`) and skill-registry (`skills`)
   * tables. Both are created idempotently here (and by the every-open
   * auxiliary DDL), so existing databases gain them without data movement.
   */
  export function migrateToV5(db: SqliteDriver, t: StoreTables): void {
    createAuxiliaryTables(db, t);
  }

  /**
   * v3 -> v4: denormalized `tags_text` column for FTS (tags + type become
   * keyword-searchable), chunk char offsets, and the chunk vec0 index.
   * Existing single-column FTS tables are dropped and recreated with the
   * three-column shape, then rebuilt over the populated rows.
   */
  export function migrateToV4(db: SqliteDriver, t: StoreTables, vecLoaded: boolean, dimensions: number): void {
    const run = db.transaction(() => {
      ensureColumn(db, t.memories, 'tags_text', "TEXT NOT NULL DEFAULT ''");
      ensureColumn(db, t.chunks, 'char_start', 'INTEGER');
      ensureColumn(db, t.chunks, 'char_end', 'INTEGER');

      db.exec(`
        UPDATE ${t.memories} SET tags_text = COALESCE((
          SELECT group_concat(tag, ' ') FROM (SELECT tag FROM ${t.tags} WHERE memory_id = ${t.memories}.id ORDER BY tag)
        ), '')
      `);

      if (vecLoaded) {
        db.exec(`
          CREATE VIRTUAL TABLE IF NOT EXISTS ${t.vecChunks} USING vec0(
            rowid INTEGER PRIMARY KEY,
            embedding float[${dimensions}] distance_metric=cosine
          )
        `);
        backfillVecIndex(db, t.chunks, t.vecChunks);
      }

      const ftsRow = db
        .prepare("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?")
        .get<{ sql: string | null }>(t.fts);
      if (ftsRow?.sql && !ftsRow.sql.includes('tags_text')) {
        db.exec(`DROP TRIGGER IF EXISTS trg_${t.memories}_ai`);
        db.exec(`DROP TRIGGER IF EXISTS trg_${t.memories}_ad`);
        db.exec(`DROP TRIGGER IF EXISTS trg_${t.memories}_au`);
        db.exec(`DROP TABLE ${t.fts}`);
        createFtsTables(db, t);
      }
      db.exec(`INSERT INTO ${t.fts}(${t.fts}) VALUES('rebuild')`);
    });
    run();
  }

  /**
   * v2 -> v3: stamp updated_at/content_hash, backfill type and tags from
   * metadata, and move legacy document rows (stored as memories with
   * `_documentId`) into the documents/chunks tables, preserving ids.
   */
  export function migrateToV3(db: SqliteDriver, t: StoreTables, vecLoaded: boolean): void {
    const run = db.transaction(() => {
      // The FTS tables were just created over populated legacy tables, so
      // their indexes are empty while the content rows exist. Rebuild
      // first: a later trigger 'delete' for a never-indexed rowid makes
      // FTS5 report a malformed database.
      db.exec(`INSERT INTO ${t.fts}(${t.fts}) VALUES('rebuild')`);
      db.exec(`INSERT INTO ${t.chunksFts}(${t.chunksFts}) VALUES('rebuild')`);
      db.exec(`UPDATE ${t.memories} SET updated_at = created_at WHERE updated_at = 0`);

      const hashRows = db.prepare(`SELECT id, content FROM ${t.memories} WHERE content_hash IS NULL`).all<{ id: string; content: string }>();
      const setHash = db.prepare(`UPDATE ${t.memories} SET content_hash = ? WHERE id = ?`);
      for (const row of hashRows) setHash.run(contentValueHash(row.content), row.id);

      const typeList = ['fact', 'procedure', 'preference', 'decision', 'context', 'note', 'insight', 'reference', 'event']
        .map((v) => `'${v}'`)
        .join(', ');
      db.exec(
        `UPDATE ${t.memories} SET memory_type = json_extract(metadata, '$.memoryType') WHERE json_extract(metadata, '$.memoryType') IN (${typeList})`,
      );
      db.exec(
        `UPDATE ${t.memories} SET memory_type = json_extract(metadata, '$.type') WHERE json_extract(metadata, '$.type') IN (${typeList}) AND json_extract(metadata, '$.memoryType') IS NULL`,
      );

      try {
        db.exec(`
          INSERT OR IGNORE INTO ${t.tags} (memory_id, tag)
          SELECT m.id, je.value FROM ${t.memories} m, json_each(m.metadata, '$.tags') je
          WHERE json_type(m.metadata, '$.tags') = 'array' AND je.type = 'text'
        `);
      } catch {
        /* metadata without a tags array simply yields no junction rows */
      }

      moveLegacyDocumentRows(db, t, vecLoaded);
    });
    run();
  }

  function moveLegacyDocumentRows(db: SqliteDriver, t: StoreTables, vecLoaded: boolean): void {
    interface LegacyRow extends Omit<MemoryRow, 'embedding'> {
      embedding: Uint8Array | null;
    }
    const rows = db
      .prepare(
        `SELECT rowid, ${MEMORY_COLUMNS}, embedding FROM ${t.memories} WHERE json_extract(metadata, '$._documentId') IS NOT NULL ORDER BY rowid`,
      )
      .all<LegacyRow>();
    if (rows.length === 0) return;

    const byDoc = new Map<string, LegacyRow[]>();
    for (const row of rows) {
      const docId = String((JSON.parse(row.metadata) as Record<string, unknown>)._documentId);
      const group = byDoc.get(docId) ?? [];
      group.push(row);
      byDoc.set(docId, group);
    }

    const insertDoc = db.prepare(
      `INSERT OR IGNORE INTO ${t.documents} (id, title, content, metadata, content_type, created_at, updated_at) VALUES (?, ?, ?, ?, 'text', ?, ?)`,
    );
    const insertChunk = db.prepare(
      `INSERT OR IGNORE INTO ${t.chunks} (id, document_id, chunk_index, heading, content, embedding, is_parent, parent_id, char_start, char_end, created_at)
       VALUES (?, ?, ?, NULL, ?, ?, ?, ?, NULL, NULL, ?)`,
    );
    const deleteMemory = db.prepare(`DELETE FROM ${t.memories} WHERE id = ?`);
    const deleteVec = vecLoaded
      ? db.prepare(`DELETE FROM ${t.vec} WHERE rowid = ?`)
      : null;

    for (const [docId, group] of byDoc) {
      const metas = group.map((r) => JSON.parse(r.metadata) as Record<string, unknown>);
      const first = metas[0] ?? {};
      const title = typeof first.title === 'string' && first.title ? first.title : docId;
      const parents = group.filter((_, i) => metas[i]?._isParent === true || metas[i]?._isParent === 1);
      const fullContent = (parents.length > 0 ? parents : group).map((r) => r.content).join('\n\n');
      const createdAt = Math.min(...group.map((r) => r.created_at));
      const updatedAt = Math.max(...group.map((r) => r.updated_at || r.created_at));
      const { _parentId: _p, _isParent: _ip, _documentId: _d, _chunkIndex: _ci, _chunkCount: _cc, title: _t, ...rest } = first;
      insertDoc.run(docId, title, fullContent, JSON.stringify(rest), createdAt, updatedAt);

      group.forEach((row, i) => {
        const meta = metas[i] ?? {};
        const isParent = meta._isParent === true || meta._isParent === 1;
        insertChunk.run(
          row.id,
          docId,
          i,
          row.content,
          row.embedding ?? null,
          isParent ? 1 : 0,
          typeof meta._parentId === 'string' ? meta._parentId : null,
          row.created_at,
        );
        if (deleteVec) deleteVec.run(toRowid(row.rowid));
        deleteMemory.run(row.id);
      });
    }
  }

  export function backfillVecIndex(db: SqliteDriver, table: string, vecTable: string): void {
    const missing = db.prepare(
      `SELECT m.rowid AS rowid FROM ${table} m LEFT JOIN ${vecTable} v ON v.rowid = m.rowid WHERE v.rowid IS NULL AND m.embedding IS NOT NULL`,
    ).all<{ rowid: number | bigint }>();
    const insertVec = db.prepare(`INSERT INTO ${vecTable} (rowid, embedding) VALUES (?, ?)`);
    const selectEmbedding = db.prepare(`SELECT embedding FROM ${table} WHERE rowid = ?`);
    for (const row of missing) {
      const source = selectEmbedding.get<{ embedding: Uint8Array }>(toRowid(row.rowid));
      if (source?.embedding) insertVec.run(toRowid(row.rowid), source.embedding);
    }
  }

  export function backfillBlobsFromVec(db: SqliteDriver, table: string, vecTable: string): void {
    try {
      const missing = db.prepare(`SELECT rowid FROM ${table} WHERE embedding IS NULL`).all<{ rowid: number | bigint }>();
      if (missing.length === 0) return;
      const selectVec = db.prepare(`SELECT embedding FROM ${vecTable} WHERE rowid = ?`);
      const update = db.prepare(`UPDATE ${table} SET embedding = ? WHERE rowid = ?`);
      for (const row of missing) {
        const source = selectVec.get<{ embedding: Uint8Array }>(toRowid(row.rowid));
        if (source?.embedding) update.run(source.embedding, toRowid(row.rowid));
      }
    } catch {
      /* No readable vec index; rows without embeddings simply never rank. */
    }
  }

