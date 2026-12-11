/**
 * Capture-queue persistence (raw conversation turns awaiting deferred
 * fact extraction). Rows move pending → extracting → done|failed with
 * an attempts counter; extraction itself lives in capture.ts.
 */

import type { CaptureStatus, Observation, ObservationStatus } from './types.js';
import type { PreparedStatement, SqliteDriver } from '../database/driver.js';
import type { StoreTables } from './store-schema.js';

export interface ObservationInsert {
  id: string;
  sessionId: string;
  role: string;
  content: string;
  contentHash: string;
  source: string | null;
  capturedAt: number;
}

interface ObservationRow {
  id: string;
  session_id: string;
  role: string;
  content: string;
  source: string | null;
  status: string;
  attempts: number;
  captured_at: number;
  finished_at: number | null;
  memory_ids: string;
  error: string | null;
}

const OBS_COLUMNS =
  'id, session_id, role, content, source, status, attempts, captured_at, finished_at, memory_ids, error';

export class CaptureStore {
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

  private toObservation(row: ObservationRow): Observation {
    let memoryIds: string[] = [];
    try {
      const parsed = JSON.parse(row.memory_ids) as unknown;
      if (Array.isArray(parsed)) memoryIds = parsed.filter((v): v is string => typeof v === 'string');
    } catch {
      /* corrupt memory_ids payload reads as empty */
    }
    return {
      id: row.id,
      sessionId: row.session_id,
      role: row.role,
      content: row.content,
      source: row.source,
      status: row.status as ObservationStatus,
      attempts: row.attempts,
      capturedAt: row.captured_at,
      finishedAt: row.finished_at,
      memoryIds,
      error: row.error,
    };
  }

  /** Inserts a turn, returning the existing id when the content hash was already captured. */
  insertObservation(row: ObservationInsert): { id: string; duplicate: boolean } {
    const insert = this.stmt(
      `INSERT OR IGNORE INTO ${this.t.observations} (id, session_id, role, content, content_hash, source, status, attempts, captured_at)
       VALUES (?, ?, ?, ?, ?, ?, 'pending', 0, ?)`,
    ).run(row.id, row.sessionId, row.role, row.content, row.contentHash, row.source, row.capturedAt);
    const changes = insert && typeof insert === 'object' && 'changes' in insert ? Number((insert as { changes: unknown }).changes) : 0;
    if (changes > 0) return { id: row.id, duplicate: false };
    const existing = this.stmt(`SELECT id FROM ${this.t.observations} WHERE content_hash = ?`).get<{ id: string }>(row.contentHash);
    return { id: existing?.id ?? row.id, duplicate: true };
  }

  listObservations(status?: ObservationStatus, limit = 100): Observation[] {
    const rows = status
      ? this.stmt(`SELECT ${OBS_COLUMNS} FROM ${this.t.observations} WHERE status = ? ORDER BY captured_at ASC LIMIT ?`).all<ObservationRow>(status, limit)
      : this.stmt(`SELECT ${OBS_COLUMNS} FROM ${this.t.observations} ORDER BY captured_at ASC LIMIT ?`).all<ObservationRow>(limit);
    return rows.map((row) => this.toObservation(row));
  }

  /** Atomically claims up to `limit` pending observations (attempts incremented). */
  claimObservations(limit: number): Observation[] {
    const now = Date.now();
    const runTx = this.db.transaction(() => {
      const rows = this.stmt(
        `SELECT ${OBS_COLUMNS} FROM ${this.t.observations} WHERE status = 'pending' ORDER BY captured_at ASC LIMIT ?`,
      ).all<ObservationRow>(limit);
      const update = this.db.prepare(
        `UPDATE ${this.t.observations} SET status = 'extracting', attempts = attempts + 1, claimed_at = ? WHERE id = ?`,
      );
      for (const row of rows) update.run(now, row.id);
      return rows.map((row) => this.toObservation({ ...row, status: 'extracting', attempts: row.attempts + 1 }));
    });
    return runTx();
  }

  finishObservation(id: string, status: 'done' | 'failed', memoryIds: string[], error: string | null): void {
    this.stmt(
      `UPDATE ${this.t.observations} SET status = ?, finished_at = ?, memory_ids = ?, error = ? WHERE id = ?`,
    ).run(status, Date.now(), JSON.stringify(memoryIds), error, id);
  }

  /** Returns a claimed observation to pending (attempts already incremented at claim). */
  releaseObservation(id: string, error: string | null): void {
    this.stmt(`UPDATE ${this.t.observations} SET status = 'pending', error = ? WHERE id = ?`).run(error, id);
  }

  statusCounts(): CaptureStatus {
    const rows = this.stmt(`SELECT status, COUNT(*) AS c FROM ${this.t.observations} GROUP BY status`).all<{ status: string; c: number }>();
    const counts: CaptureStatus = { pending: 0, extracting: 0, done: 0, failed: 0, total: 0 };
    for (const row of rows) {
      counts.total += row.c;
      if (row.status === 'pending' || row.status === 'extracting' || row.status === 'done' || row.status === 'failed') {
        counts[row.status] = row.c;
      }
    }
    return counts;
  }
}
