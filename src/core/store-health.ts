/**
 * Store health inspection and index repair.
 *
 * The embedding BLOBs in the main tables are the source of truth; the
 * vec0 tables and FTS indexes are derivatives that can drift (crashes,
 * manual edits, partial writes). `doctor` reports, `verify` asserts,
 * `repair` rebuilds the derivatives from the BLOBs.
 */

import type { DoctorCheck, DoctorReport, RepairReport, VerifyReport } from './types.js';
import type { PreparedStatement, SqliteDriver } from '../database/driver.js';
import { backfillQuantizedIndex, backfillVecIndex, schemaVersionOf, type StoreTables } from './store-schema.js';

interface IndexCounts {
  vectorRows: number | null;
  chunkVectorRows: number | null;
  orphanVectorRows: number | null;
  orphanChunkVectorRows: number | null;
  missingVectorRows: number | null;
  missingChunkVectorRows: number | null;
  memoriesWithEmbeddings: number;
  chunksWithEmbeddings: number;
}

export class HealthStore {
  private stmts = new Map<string, PreparedStatement>();

  constructor(
    private db: SqliteDriver,
    private t: StoreTables,
    private collection: string,
    private schemaVersion: number,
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

  private count(sql: string): number {
    return this.stmt(sql).get<{ c: number }>()?.c ?? 0;
  }

  private indexCounts(): IndexCounts {
    const t = this.t;
    const memoriesWithEmbeddings = this.count(`SELECT COUNT(*) AS c FROM ${t.memories} WHERE embedding IS NOT NULL`);
    const chunksWithEmbeddings = this.count(`SELECT COUNT(*) AS c FROM ${t.chunks} WHERE embedding IS NOT NULL AND is_parent = 0`);
    if (!this.vecLoaded()) {
      return {
        vectorRows: null,
        chunkVectorRows: null,
        orphanVectorRows: null,
        orphanChunkVectorRows: null,
        missingVectorRows: null,
        missingChunkVectorRows: null,
        memoriesWithEmbeddings,
        chunksWithEmbeddings,
      };
    }
    const vectorRows = this.count(`SELECT COUNT(*) AS c FROM ${t.vec}`);
    const chunkVectorRows = this.count(`SELECT COUNT(*) AS c FROM ${t.vecChunks}`);
    // Quantized shadow orphans count as vector orphans for doctor/repair purposes.
    const orphanVectorRows =
      this.count(`SELECT COUNT(*) AS c FROM ${t.vec} v LEFT JOIN ${t.memories} m ON m.rowid = v.rowid WHERE m.rowid IS NULL`)
      + this.count(`SELECT COUNT(*) AS c FROM ${t.vecQuantized} v LEFT JOIN ${t.memories} m ON m.rowid = v.rowid WHERE m.rowid IS NULL`);
    const orphanChunkVectorRows = this.count(`SELECT COUNT(*) AS c FROM ${t.vecChunks} v LEFT JOIN ${t.chunks} c ON c.rowid = v.rowid WHERE c.rowid IS NULL`);
    const missingVectorRows = this.count(
      `SELECT COUNT(*) AS c FROM ${t.memories} m LEFT JOIN ${t.vec} v ON v.rowid = m.rowid WHERE m.embedding IS NOT NULL AND v.rowid IS NULL`,
    );
    const missingChunkVectorRows = this.count(
      `SELECT COUNT(*) AS c FROM ${t.chunks} c LEFT JOIN ${t.vecChunks} v ON v.rowid = c.rowid WHERE c.embedding IS NOT NULL AND c.is_parent = 0 AND v.rowid IS NULL`,
    );
    return {
      vectorRows,
      chunkVectorRows,
      orphanVectorRows,
      orphanChunkVectorRows,
      missingVectorRows,
      missingChunkVectorRows,
      memoriesWithEmbeddings,
      chunksWithEmbeddings,
    };
  }

  private integrityCheck(): string[] {
    try {
      return this.db.prepare('PRAGMA integrity_check').all<{ integrity_check: string }>().map((r) => r.integrity_check);
    } catch (error) {
      return [`error: ${error instanceof Error ? error.message : String(error)}`];
    }
  }

  private ftsMatches(): boolean {
    try {
      this.stmt(`SELECT COUNT(*) AS c FROM ${this.t.fts} WHERE ${this.t.fts} MATCH '"the"'`).get<{ c: number }>();
      return true;
    } catch {
      return false;
    }
  }

  private expiredCacheCount(): number {
    const now = Math.floor(Date.now() / 1000);
    return this.count(`SELECT COUNT(*) AS c FROM ${this.t.cache} WHERE created_at + ttl_seconds <= ${now}`);
  }

  doctor(): DoctorReport {
    const t = this.t;
    const loaded = this.vecLoaded();
    const counts = this.indexCounts();
    const integrity = this.integrityCheck();
    const checks: DoctorCheck[] = [];

    const version = schemaVersionOf(this.db, this.collection);
    checks.push({
      name: 'schema_version',
      status: version === this.schemaVersion ? 'ok' : 'warn',
      detail: `schema v${version}${version === this.schemaVersion ? '' : ` (expected v${this.schemaVersion})`}`,
    });
    checks.push({
      name: 'vector_extension',
      status: loaded ? 'ok' : 'warn',
      detail: loaded ? 'sqlite-vec loaded' : 'sqlite-vec unavailable - JS cosine fallback active',
    });
    checks.push({
      name: 'integrity_check',
      status: integrity.every((row) => row === 'ok') ? 'ok' : 'error',
      detail: integrity.join('; ').slice(0, 200) || 'no rows',
    });
    checks.push({
      name: 'memory_vec_index',
      status: !loaded ? 'warn' : counts.missingVectorRows === 0 && counts.orphanVectorRows === 0 ? 'ok' : 'warn',
      detail: loaded
        ? `${counts.vectorRows} vec row(s), ${counts.orphanVectorRows} orphan(s), ${counts.missingVectorRows} missing`
        : 'skipped (no vec index)',
    });
    checks.push({
      name: 'chunk_vec_index',
      status: !loaded ? 'warn' : counts.missingChunkVectorRows === 0 && counts.orphanChunkVectorRows === 0 ? 'ok' : 'warn',
      detail: loaded
        ? `${counts.chunkVectorRows} vec row(s), ${counts.orphanChunkVectorRows} orphan(s), ${counts.missingChunkVectorRows} missing`
        : 'skipped (no vec index)',
    });
    const ftsOk = this.ftsMatches();
    checks.push({
      name: 'fts_index',
      status: ftsOk ? 'ok' : 'error',
      detail: ftsOk ? 'FTS MATCH query succeeds' : 'FTS MATCH query fails - run repair',
    });
    const expired = this.expiredCacheCount();
    checks.push({
      name: 'semantic_cache',
      status: expired === 0 ? 'ok' : 'warn',
      detail: `${expired} expired cache row(s) pending reap`,
    });
    const pendingEmbeddings = this.count(
      `SELECT COUNT(*) AS c FROM ${t.memories} WHERE embedding IS NULL AND deprecated_at IS NULL`,
    );
    checks.push({
      name: 'pending_embeddings',
      status: pendingEmbeddings === 0 ? 'ok' : 'warn',
      detail:
        pendingEmbeddings === 0
          ? 'no deferred-embed memories waiting'
          : `${pendingEmbeddings} memory(ies) stored without embeddings; run embedPending()`,
    });
    checks.push({
      name: 'row_counts',
      status: 'ok',
      detail: `${this.count(`SELECT COUNT(*) AS c FROM ${t.memories}`)} memories, ${this.count(
        `SELECT COUNT(*) AS c FROM ${t.documents}`,
      )} documents`,
    });

    const status: DoctorReport['status'] = checks.some((c) => c.status === 'error')
      ? 'error'
      : checks.some((c) => c.status === 'warn')
        ? 'warn'
        : 'ok';
    return {
      status,
      checks,
      schemaVersion: version,
      vectorExtensionLoaded: loaded,
      generatedAt: Date.now(),
    };
  }

  verify(): VerifyReport {
    const counts = this.indexCounts();
    const integrity = this.integrityCheck();
    const issues: string[] = [];
    if (!integrity.every((row) => row === 'ok')) issues.push(`integrity_check: ${integrity.join('; ').slice(0, 200)}`);
    if (counts.orphanVectorRows !== null && counts.orphanVectorRows > 0) issues.push(`${counts.orphanVectorRows} orphan memory vec row(s)`);
    if (counts.orphanChunkVectorRows !== null && counts.orphanChunkVectorRows > 0) issues.push(`${counts.orphanChunkVectorRows} orphan chunk vec row(s)`);
    if (counts.missingVectorRows !== null && counts.missingVectorRows > 0) issues.push(`${counts.missingVectorRows} memor(ies) missing vec rows`);
    if (counts.missingChunkVectorRows !== null && counts.missingChunkVectorRows > 0) issues.push(`${counts.missingChunkVectorRows} chunk(s) missing vec rows`);
    const ftsMatches = this.ftsMatches();
    if (!ftsMatches) issues.push('FTS MATCH query fails');
    return {
      ok: issues.length === 0,
      issues,
      integrityCheck: integrity,
      activeMemories: this.count(`SELECT COUNT(*) AS c FROM ${this.t.memories} WHERE deprecated_at IS NULL`),
      memoriesWithEmbeddings: counts.memoriesWithEmbeddings,
      vectorRows: counts.vectorRows,
      chunkVectorRows: counts.chunkVectorRows,
      orphanVectorRows: counts.orphanVectorRows,
      orphanChunkVectorRows: counts.orphanChunkVectorRows,
      missingVectorRows: counts.missingVectorRows,
      missingChunkVectorRows: counts.missingChunkVectorRows,
      ftsMatches,
    };
  }

  /** Rebuilds derivative indexes (vec0 + FTS) from the BLOB source of truth. */
  repairIndexes(): Omit<RepairReport, 'expiredCacheRemoved' | 'reembedded'> {
    const t = this.t;
    const before = this.indexCounts();
    let vecRowsAdded = 0;
    let chunkVecRowsAdded = 0;
    let orphanVectorRowsRemoved = 0;
    let orphanChunkVectorRowsRemoved = 0;

    const runTx = this.db.transaction(() => {
      if (this.vecLoaded()) {
        orphanVectorRowsRemoved =
          this.stmt(`DELETE FROM ${t.vec} WHERE rowid NOT IN (SELECT rowid FROM ${t.memories})`).run() as number;
        orphanVectorRowsRemoved +=
          this.stmt(`DELETE FROM ${t.vecQuantized} WHERE rowid NOT IN (SELECT rowid FROM ${t.memories})`).run() as number;
        orphanChunkVectorRowsRemoved =
          this.stmt(`DELETE FROM ${t.vecChunks} WHERE rowid NOT IN (SELECT rowid FROM ${t.chunks})`).run() as number;
        backfillVecIndex(this.db, t.memories, t.vec);
        backfillVecIndex(this.db, t.chunks, t.vecChunks);
        backfillQuantizedIndex(this.db, t);
      }
      this.db.exec(`INSERT INTO ${t.fts}(${t.fts}) VALUES('rebuild')`);
      this.db.exec(`INSERT INTO ${t.chunksFts}(${t.chunksFts}) VALUES('rebuild')`);
    });
    runTx();

    const after = this.indexCounts();
    if (this.vecLoaded()) {
      vecRowsAdded = Math.max(0, (after.vectorRows ?? 0) - ((before.vectorRows ?? 0) - (before.orphanVectorRows ?? 0)));
      chunkVecRowsAdded = Math.max(
        0,
        (after.chunkVectorRows ?? 0) - ((before.chunkVectorRows ?? 0) - (before.orphanChunkVectorRows ?? 0)),
      );
    }

    return {
      vecRowsAdded,
      chunkVecRowsAdded,
      orphanVectorRowsRemoved: this.changesNumber(orphanVectorRowsRemoved, before.orphanVectorRows ?? 0),
      orphanChunkVectorRowsRemoved: this.changesNumber(orphanChunkVectorRowsRemoved, before.orphanChunkVectorRows ?? 0),
      ftsRebuilt: true,
    };
  }

  private changesNumber(runResult: number, fallback: number): number {
    if (typeof runResult === 'number' || typeof runResult === 'bigint') return Number(runResult);
    if (runResult && typeof runResult === 'object' && 'changes' in runResult) {
      const changes = (runResult as { changes: unknown }).changes;
      if (typeof changes === 'number' || typeof changes === 'bigint') return Number(changes);
    }
    return fallback;
  }
}
