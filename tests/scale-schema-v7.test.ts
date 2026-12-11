import { describe, it, expect } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Database } from 'bun:sqlite';
import { SQLiteStore, SCHEMA_VERSION } from '../src/core/store.js';
import { hashEmbed } from './helpers.js';

/**
 * Workstream 2: schema v6 -> v7 adds the composite scale indexes
 * (deprecated_at+created_at, type+recent, active importance), drops
 * the superseded single-column deprecated index, and runs ANALYZE.
 * Migration must be lossless on a genuine v6-shaped database.
 */

const DIMS = 32;
const COLLECTION = 'memories';
const MEM_TABLE = `memories_${COLLECTION}`;

function makeDir() {
  return mkdtempSync(join(tmpdir(), 'rmemory-v7-'));
}

/** Windows/WAL handle release can lag a beat after close; retry briefly, then best-effort. */
function cleanupDir(dir: string) {
  for (let attempt = 0; attempt < 40; attempt++) {
    try {
      rmSync(dir, { recursive: true, force: true });
      return;
    } catch {
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 50);
    }
  }
  try {
    rmSync(dir, { recursive: true, force: true });
  } catch {
    /* orphaned temp dir from a leaked handle (e.g. throwing constructor) */
  }
}

function seed(store: SQLiteStore, n = 30) {
  const rows = [];
  for (let i = 0; i < n; i++) {
    const content = `v7 seed ${i}`;
    rows.push({
      id: `m-${i}`,
      content,
      embedding: hashEmbed(content, DIMS),
      metadata: {},
      memoryType: i % 2 === 0 ? ('fact' as const) : ('note' as const),
      createdAt: 1_700_000_000_000 + i * 1000,
      updatedAt: 1_700_000_000_000 + i * 1000,
    });
  }
  store.insertMemories(rows);
}

function rawDb(dbPath: string): Database {
  return new Database(dbPath);
}

function indexNames(db: Database): string[] {
  return (db.query("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name=?").all(MEM_TABLE) as Array<{ name: string }>)
    .map((r) => r.name)
    .sort();
}

function schemaVersion(db: Database): number {
  const row = db.query('SELECT version FROM rmemory_schema_versions WHERE collection=?').get(COLLECTION) as { version: number } | null;
  return row?.version ?? 0;
}

describe('schema v7 scale indexes', () => {
  it('fresh databases land on the current schema (through v7) with the composite indexes and without the superseded one', () => {
    expect(SCHEMA_VERSION).toBe(9);
    const dir = makeDir();
    const dbPath = join(dir, 'test.db');
    try {
      const store = new SQLiteStore(dbPath, COLLECTION, DIMS);
      seed(store);
      store.close();

      const db = rawDb(dbPath);
      try {
        expect(schemaVersion(db)).toBe(9);
        const indexes = indexNames(db);
        expect(indexes).toContain(`idx_${MEM_TABLE}_dep_created`);
        expect(indexes).toContain(`idx_${MEM_TABLE}_type_recent`);
        expect(indexes).toContain(`idx_${MEM_TABLE}_active_importance`);
        expect(indexes).not.toContain(`idx_${MEM_TABLE}_deprecated`);
        // ANALYZE populated planner stats for the new indexes.
        const stats = db.query("SELECT COUNT(*) AS c FROM sqlite_stat1 WHERE tbl=?").get(MEM_TABLE) as { c: number };
        expect(stats.c).toBeGreaterThan(0);
      } finally {
        db.close();
      }
    } finally {
      cleanupDir(dir);
    }
  });

  it('migrates a genuine v6-shaped database losslessly on open', () => {
    const dir = makeDir();
    const dbPath = join(dir, 'test.db');
    try {
      // Build a v7 database, then roll its metadata/indexes back to the
      // exact v6 shape: version 6, old single-column deprecated index,
      // no scale indexes. Data rows stay untouched.
      let store = new SQLiteStore(dbPath, COLLECTION, DIMS);
      seed(store);
      store.close();

      const db = rawDb(dbPath);
      db.exec('BEGIN');
      db.prepare('UPDATE rmemory_schema_versions SET version=6 WHERE collection=?').run(COLLECTION);
      db.exec(`DROP INDEX idx_${MEM_TABLE}_dep_created`);
      db.exec(`DROP INDEX idx_${MEM_TABLE}_type_recent`);
      db.exec(`DROP INDEX idx_${MEM_TABLE}_active_importance`);
      db.exec(`CREATE INDEX idx_${MEM_TABLE}_deprecated ON ${MEM_TABLE}(deprecated_at)`);
      db.exec('COMMIT');
      expect(schemaVersion(db)).toBe(6);
      db.close();

      // Reopen writable: migration must run without losing rows.
      store = new SQLiteStore(dbPath, COLLECTION, DIMS);
      expect(store.countMemories()).toBe(30);
      expect(store.listPageMemories({}, { limit: 5 }).items).toHaveLength(5);
      store.close();

      const after = rawDb(dbPath);
      try {
        // v6-shaped fixture migrates through v6 -> v7 (indexes) -> v8 (quantized shadow) -> v9 (provenance).
        expect(schemaVersion(after)).toBe(9);
        const indexes = indexNames(after);
        expect(indexes).toContain(`idx_${MEM_TABLE}_dep_created`);
        expect(indexes).not.toContain(`idx_${MEM_TABLE}_deprecated`);
        const rows = after.query(`SELECT COUNT(*) AS c FROM ${MEM_TABLE}`).get() as { c: number };
        expect(rows.c).toBe(30);
      } finally {
        after.close();
      }
    } finally {
      cleanupDir(dir);
    }
  });

  it('read-only open of a v6 database works without migrating', () => {
    const dir = makeDir();
    const dbPath = join(dir, 'test.db');
    try {
      let store = new SQLiteStore(dbPath, COLLECTION, DIMS);
      seed(store, 5);
      store.close();
      const db = rawDb(dbPath);
      db.prepare('UPDATE rmemory_schema_versions SET version=6 WHERE collection=?').run(COLLECTION);
      db.close();

      store = new SQLiteStore(dbPath, COLLECTION, DIMS, { readOnly: true });
      expect(store.countMemories()).toBe(5);
      expect(store.listPageMemories({}, { limit: 2 }).items).toHaveLength(2);
      store.close();
    } finally {
      cleanupDir(dir);
    }
  });

  it('still refuses databases newer than the supported schema', () => {
    const dir = makeDir();
    const dbPath = join(dir, 'test.db');
    try {
      const store = new SQLiteStore(dbPath, COLLECTION, DIMS);
      seed(store, 1);
      store.close();
      const db = rawDb(dbPath);
      db.prepare('UPDATE rmemory_schema_versions SET version=99 WHERE collection=?').run(COLLECTION);
      db.close();
      expect(() => new SQLiteStore(dbPath, COLLECTION, DIMS)).toThrow(/newer than the supported/);
    } finally {
      cleanupDir(dir);
    }
  });
});
