declare const Bun: any;

/** Values the underlying SQLite drivers accept as bound parameters. */
export type SqlParam = string | number | bigint | Uint8Array | null;

export interface PreparedStatement {
  /** Returns the first row, or undefined when there is none. */
  get(...params: SqlParam[]): any;
  all(...params: SqlParam[]): any[];
  run(...params: SqlParam[]): any;
}

/** Minimal synchronous SQLite surface used by SQLiteAdapter. */
export interface SqliteDriver {
  exec(sql: string): void;
  prepare(sql: string): PreparedStatement;
  transaction<T>(fn: () => T): () => T;
  loadExtension(path: string): void;
  close(): void;
}

const isBun = typeof Bun !== 'undefined';

class BunDriver implements SqliteDriver {
  private db: any;
  constructor(dbPath: string, Database: any) {
    this.db = new Database(dbPath, { create: true });
  }
  exec(sql: string): void { this.db.run(sql); }
  prepare(sql: string): PreparedStatement {
    const query = this.db.query(sql);
    return {
      get: (...args: SqlParam[]) => query.get(...args) ?? undefined,
      all: (...args: SqlParam[]) => query.all(...args),
      run: (...args: SqlParam[]) => query.run(...args),
    };
  }
  transaction<T>(fn: () => T): () => T { return this.db.transaction(fn); }
  loadExtension(path: string): void { this.db.loadExtension(path); }
  close(): void { this.db.close(); }
}

class BetterSqlite3Driver implements SqliteDriver {
  private db: any;
  constructor(dbPath: string, Database: any) { this.db = new Database(dbPath); }
  exec(sql: string): void { this.db.exec(sql); }
  prepare(sql: string): PreparedStatement { return this.db.prepare(sql); }
  transaction<T>(fn: () => T): () => T { return this.db.transaction(fn); }
  loadExtension(path: string): void {
    if (typeof this.db.loadExtension === 'function') {
      this.db.loadExtension(path);
    } else {
      // Older better-sqlite3 builds load extensions through the sqlite-vec helper.
      throw new Error('better-sqlite3 build without loadExtension support');
    }
  }
  close(): void { this.db.close(); }
}

let driverFactory: (dbPath: string) => SqliteDriver;

if (isBun) {
  const { Database } = await import('bun:sqlite');
  driverFactory = (dbPath) => new BunDriver(dbPath, Database);
} else {
  const { default: BetterSqlite3 } = await import('better-sqlite3');
  driverFactory = (dbPath) => new BetterSqlite3Driver(dbPath, BetterSqlite3);
}

/** Opens a SQLite connection through bun:sqlite (Bun) or better-sqlite3 (Node). */
export function openDatabase(dbPath: string): SqliteDriver {
  return driverFactory(dbPath);
}
