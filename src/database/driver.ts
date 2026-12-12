/** Values the underlying SQLite drivers accept as bound parameters. */
export type SqlParam = string | number | bigint | Uint8Array | null;

export interface PreparedStatement {
  /** Returns the first row as T, or undefined when there is none. */
  get<T = unknown>(...params: SqlParam[]): T | undefined;
  all<T = unknown>(...params: SqlParam[]): T[];
  /** Streams rows one at a time without materializing the whole result set. */
  iterate<T = unknown>(...params: SqlParam[]): Iterable<T>;
  run(...params: SqlParam[]): unknown;
}

/** Minimal synchronous SQLite surface used by SQLiteAdapter. */
export interface SqliteDriver {
  exec(sql: string): void;
  prepare(sql: string): PreparedStatement;
  transaction<T>(fn: () => T): () => T;
  loadExtension(path: string): void;
  close(): void;
}

// Minimal structural surfaces for the two native drivers. Only the
// members used below are declared, so callers stay fully typed.
interface RawStatement {
  get(...params: SqlParam[]): unknown;
  all(...params: SqlParam[]): unknown[];
  iterate(...params: SqlParam[]): Iterable<unknown>;
  run(...params: SqlParam[]): unknown;
}

interface BunDatabase {
  query(sql: string): RawStatement;
  run(sql: string, ...params: SqlParam[]): unknown;
  transaction<T>(fn: () => T): () => T;
  loadExtension(path: string): void;
  close(): void;
}
type BunCtor = new (path: string, options?: { create?: boolean; readonly?: boolean }) => BunDatabase;

interface BetterDatabase {
  prepare(sql: string): RawStatement;
  exec(sql: string): void;
  transaction<T>(fn: () => T): () => T;
  loadExtension(path: string): void;
  close(): void;
}
type BetterCtor = new (path: string, options?: { readonly?: boolean }) => BetterDatabase;

declare const Bun: { Database: BunCtor } | undefined;

const isBun = typeof Bun !== 'undefined';

function wrapStatement(raw: RawStatement): PreparedStatement {
  return {
    get: (...args: SqlParam[]) => {
      const row = raw.get(...args);
      return (row === null ? undefined : row) as never;
    },
    all: (...args: SqlParam[]) => raw.all(...args) as never,
    iterate: (...args: SqlParam[]) => raw.iterate(...args) as never,
    run: (...args: SqlParam[]) => raw.run(...args),
  };
}

class BunDriver implements SqliteDriver {
  private db: BunDatabase;
  constructor(dbPath: string, Database: BunCtor, readOnly = false) {
    this.db = readOnly ? new Database(dbPath, { readonly: true }) : new Database(dbPath, { create: true });
  }
  exec(sql: string): void { this.db.run(sql); }
  prepare(sql: string): PreparedStatement { return wrapStatement(this.db.query(sql)); }
  transaction<T>(fn: () => T): () => T { return this.db.transaction(fn); }
  loadExtension(path: string): void { this.db.loadExtension(path); }
  close(): void { this.db.close(); }
}

class BetterSqlite3Driver implements SqliteDriver {
  private db: BetterDatabase;
  constructor(dbPath: string, Database: BetterCtor, readOnly = false) {
    this.db = readOnly ? new Database(dbPath, { readonly: true }) : new Database(dbPath);
  }
  exec(sql: string): void { this.db.exec(sql); }
  prepare(sql: string): PreparedStatement { return wrapStatement(this.db.prepare(sql)); }
  transaction<T>(fn: () => T): () => T { return this.db.transaction(fn); }
  loadExtension(path: string): void {
    if (typeof this.db.loadExtension === 'function') {
      this.db.loadExtension(path);
    } else {
      throw new Error('better-sqlite3 build without loadExtension support');
    }
  }
  close(): void { this.db.close(); }
}

let driverFactory: (dbPath: string, readOnly?: boolean) => SqliteDriver;

if (isBun) {
  const { Database } = await import('bun:sqlite');
  driverFactory = (dbPath, readOnly) => new BunDriver(dbPath, Database as BunCtor, readOnly === true);
} else {
  const { default: BetterSqlite3 } = await import('better-sqlite3');
  driverFactory = (dbPath, readOnly) => new BetterSqlite3Driver(dbPath, BetterSqlite3 as BetterCtor, readOnly === true);
}

/** Opens a SQLite connection through bun:sqlite (Bun) or better-sqlite3 (Node). */
export function openDatabase(dbPath: string, options: { readOnly?: boolean } = {}): SqliteDriver {
  return driverFactory(dbPath, options.readOnly === true);
}
