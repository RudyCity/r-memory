/**
 * Capture-queue persistence (raw conversation turns awaiting deferred
 * fact extraction). Rows move pending → extracting → done|failed with
 * an attempts counter; extraction itself lives in capture.ts.
 */

import type { CaptureSessionSummary, CaptureStatus, Observation, ObservationStatus } from './types.js';
import type { PreparedStatement, SqliteDriver } from '../database/driver.js';
import type { StoreTables } from './store-schema.js';

export interface ObservationInsert {
  id: string;
  sessionId: string;
  role: string;
  content: string;
  contentHash: string;
  source: string | null;
  redactedKinds: string[];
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
  claimed_at: number | null;
  finished_at: number | null;
  memory_ids: string;
  error: string | null;
  redacted_kinds: string;
}

const OBS_COLUMNS =
  'id, session_id, role, content, source, status, attempts, captured_at, claimed_at, finished_at, memory_ids, error, redacted_kinds';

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
      while (this.stmts.size > 512) {
        const oldest = this.stmts.keys().next().value;
        if (oldest === undefined) break;
        this.stmts.delete(oldest);
      }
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
    let redactedKinds: string[] = [];
    try {
      const parsed = JSON.parse(row.redacted_kinds ?? '[]') as unknown;
      if (Array.isArray(parsed)) redactedKinds = parsed.filter((v): v is string => typeof v === 'string');
    } catch {
      /* corrupt redacted_kinds payload reads as empty */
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
      claimedAt: row.claimed_at,
      finishedAt: row.finished_at,
      memoryIds,
      error: row.error,
      redactedKinds,
    };
  }

  /** Id of the observation with this content hash, or null (capture dedup probe). */
  findObservationIdByHash(hash: string): string | null {
    const existing = this.stmt(`SELECT id FROM ${this.t.observations} WHERE content_hash = ?`).get<{ id: string }>(hash);
    return existing?.id ?? null;
  }

  /** Inserts a turn, returning the existing id when the content hash was already captured. */
  insertObservation(row: ObservationInsert): { id: string; duplicate: boolean } {
    const insert = this.stmt(
      `INSERT OR IGNORE INTO ${this.t.observations} (id, session_id, role, content, content_hash, source, status, attempts, captured_at, redacted_kinds)
       VALUES (?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)`,
    ).run(row.id, row.sessionId, row.role, row.content, row.contentHash, row.source, row.capturedAt, JSON.stringify(row.redactedKinds));
    const changes = insert && typeof insert === 'object' && 'changes' in insert ? Number((insert as { changes: unknown }).changes) : 0;
    if (changes > 0) return { id: row.id, duplicate: false };
    const existing = this.stmt(`SELECT id FROM ${this.t.observations} WHERE content_hash = ?`).get<{ id: string }>(row.contentHash);
    return { id: existing?.id ?? row.id, duplicate: true };
  }

  /** Inserts a full observation row preserving status/history (import path). */
  insertObservationRow(row: ObservationInsert & { status: ObservationStatus; attempts: number; claimedAt: number | null; finishedAt: number | null; memoryIds: string[]; error: string | null }): void {
    this.stmt(
      `INSERT OR IGNORE INTO ${this.t.observations} (id, session_id, role, content, content_hash, source, status, attempts, claimed_at, finished_at, memory_ids, error, redacted_kinds, captured_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ).run(
      row.id,
      row.sessionId,
      row.role,
      row.content,
      row.contentHash,
      row.source,
      row.status,
      row.attempts,
      row.claimedAt,
      row.finishedAt,
      JSON.stringify(row.memoryIds),
      row.error,
      JSON.stringify(row.redactedKinds),
      row.capturedAt,
    );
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

  /**
   * Reaps observations stuck in `extracting` past their lease (e.g. the
   * extracting process died). Rows below maxAttempts return to pending;
   * rows at/over maxAttempts are marked failed. Returns reaped count.
   */
  reapStaleExtracting(leaseMs: number, maxAttempts: number, now: number = Date.now()): number {
    const cutoff = now - leaseMs;
    const stale = this.stmt(
      `SELECT id, attempts FROM ${this.t.observations} WHERE status = 'extracting' AND claimed_at IS NOT NULL AND claimed_at < ?`,
    ).all<{ id: string; attempts: number }>(cutoff);
    const runTx = this.db.transaction(() => {
      for (const row of stale) {
        if (row.attempts >= maxAttempts) {
          this.stmt(`UPDATE ${this.t.observations} SET status = 'failed', finished_at = ?, error = ? WHERE id = ?`).run(
            now,
            'lease expired during extraction',
            row.id,
          );
        } else {
          this.stmt(`UPDATE ${this.t.observations} SET status = 'pending', error = ? WHERE id = ?`).run(
            'lease expired during extraction; requeued',
            row.id,
          );
        }
      }
    });
    runTx();
    return stale.length;
  }

  /** Returns a claimed observation to pending (attempts already incremented at claim). */
  releaseObservation(id: string, error: string | null): void {
    this.stmt(`UPDATE ${this.t.observations} SET status = 'pending', error = ? WHERE id = ?`).run(error, id);
  }

  /** Per-session turn counts and time bounds, most recent session first. */
  listCaptureSessions(): CaptureSessionSummary[] {
    return this.stmt(
      `SELECT session_id,
         COUNT(*) AS turns,
         MIN(captured_at) AS first_at,
         MAX(captured_at) AS last_at,
         SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done,
         SUM(CASE WHEN status = 'pending' OR status = 'extracting' THEN 1 ELSE 0 END) AS pending,
         SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed
       FROM ${this.t.observations} GROUP BY session_id ORDER BY last_at DESC, session_id ASC`,
    ).all<{ session_id: string; turns: number; first_at: number; last_at: number; done: number; pending: number; failed: number }>()
      .map((r) => ({
        sessionId: r.session_id,
        turns: r.turns,
        firstCapturedAt: r.first_at,
        lastCapturedAt: r.last_at,
        done: r.done,
        pending: r.pending,
        failed: r.failed,
      }));
  }

  /** Turns of one capture session, oldest first (viewer timeline). */
  listSessionTurns(sessionId: string, limit = 200): Observation[] {
    const bounded = Math.max(1, Math.min(10000, Math.floor(limit) || 200));
    return this.stmt(
      `SELECT ${OBS_COLUMNS} FROM ${this.t.observations} WHERE session_id = ? ORDER BY captured_at ASC, rowid ASC LIMIT ?`,
    ).all<ObservationRow>(sessionId, bounded).map((row) => this.toObservation(row));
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
