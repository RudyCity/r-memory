/**
 * Sync transports, watermark stores, and the push/pull runner.
 */

import { mkdir, readFile, readdir, rename, rm, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { RejectedValueError, SecretDetectedError, SyncConflictError } from '../errors.js';
import { contentValueHash } from './store-support.js';
import type { SQLiteStore } from './store.js';
import type {
  EmbeddingProvider,
  ExportEntry,
  ForgetOptions,
  Memory,
  RememberInput,
  SyncConflictPolicy,
  SyncDelta,
  SyncImportOptions,
  SyncImportResult,
  UpdateInput,
} from './types.js';
import { SYNCED_FIELDS, isMemoryType, parseSyncFieldClocks } from './scoring.js';
import { type SyncDeps } from './sync-base.js';
import { buildSyncDelta } from './sync-delta.js';
import { applySyncDelta } from './sync-merge.js';

// ------------------------------------------------------------------ transport + runner

/** Persistent per-store sync watermarks (timeline seqs already sent / applied). */
export interface SyncState {
  pushedSeq: number;
  pulledSeq: number;
}

export interface SyncWatermarkStore {
  load(): Promise<SyncState>;
  save(state: SyncState): Promise<void>;
}

/** In-memory watermark store (single process lifetime). */
export class MemorySyncWatermarkStore implements SyncWatermarkStore {
  private state: SyncState;
  constructor(initial: SyncState = { pushedSeq: 0, pulledSeq: 0 }) {
    this.state = { ...initial };
  }
  async load(): Promise<SyncState> {
    return { ...this.state };
  }
  async save(state: SyncState): Promise<void> {
    this.state = { pushedSeq: state.pushedSeq, pulledSeq: state.pulledSeq };
  }
}

/**
 * JSON-file watermark store next to the database. A missing or corrupt
 * file loads as zeroes — safe because delta application is idempotent
 * (worst case the full history is re-sent/re-applied once).
 */
export class FileSyncWatermarkStore implements SyncWatermarkStore {
  constructor(private readonly path: string) {}
  async load(): Promise<SyncState> {
    try {
      const parsed = JSON.parse(await readFile(this.path, 'utf-8')) as Partial<SyncState>;
      const clean = (v: unknown): number => (typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 ? v : 0);
      return { pushedSeq: clean(parsed.pushedSeq), pulledSeq: clean(parsed.pulledSeq) };
    } catch {
      return { pushedSeq: 0, pulledSeq: 0 };
    }
  }
  async save(state: SyncState): Promise<void> {
    await mkdir(dirname(this.path), { recursive: true });
    const tmp = `${this.path}.tmp-${randomUUID()}`;
    await writeFile(tmp, `${JSON.stringify(state)}\n`, 'utf-8');
    await rename(tmp, this.path);
  }
}

/**
 * Delta transport between two stores. `send` delivers one delta to the
 * peer, `receive` returns pending deltas (oldest first) newer than the
 * caller's pulled watermark, and `ack` optionally cleans up applied
 * deltas at the source.
 */
export interface SyncTransport {
  send(delta: SyncDelta): Promise<void>;
  receive(sinceSeq: number): Promise<SyncDelta[]>;
  ack?(untilSeq: number): Promise<void>;
}

function deltaFileName(delta: SyncDelta): string {
  const stamp = String(delta.exportedAt).padStart(13, '0');
  const until = String(delta.untilSeq).padStart(12, '0');
  return `${stamp}-${until}-${randomUUID().slice(0, 8)}.json`;
}

function untilSeqFromFileName(name: string): number | null {
  const match = /^\d+-(\d+)-.*\.json$/.exec(name);
  if (!match) return null;
  const value = Number.parseInt(match[1], 10);
  return Number.isSafeInteger(value) ? value : null;
}

/**
 * Shared-filesystem mailbox transport. With a single `dir`, pushes land
 * in the same directory pulls read from (dropbox semantics — intended
 * for one-directional sync or one mailbox per direction with distinct
 * `sendDir`/`receiveDir` per peer).
 */
export class FileSyncTransport implements SyncTransport {
  private readonly sendDir: string;
  private readonly receiveDir: string;

  constructor(dir: string | { sendDir: string; receiveDir: string }) {
    if (typeof dir === 'string') {
      this.sendDir = dir;
      this.receiveDir = dir;
    } else {
      this.sendDir = dir.sendDir;
      this.receiveDir = dir.receiveDir;
    }
  }

  async send(delta: SyncDelta): Promise<void> {
    await mkdir(this.sendDir, { recursive: true });
    await writeFile(join(this.sendDir, deltaFileName(delta)), `${JSON.stringify(delta)}\n`, 'utf-8');
  }

  async receive(sinceSeq: number): Promise<SyncDelta[]> {
    let names: string[] = [];
    try {
      names = (await readdir(this.receiveDir)).filter((n) => n.endsWith('.json')).sort();
    } catch {
      return [];
    }
    const deltas: SyncDelta[] = [];
    for (const name of names) {
      try {
        const parsed = JSON.parse(await readFile(join(this.receiveDir, name), 'utf-8')) as SyncDelta;
        if (parsed && (parsed.version === 1 || parsed.version === 2) && typeof parsed.untilSeq === 'number' && parsed.untilSeq > sinceSeq) {
          deltas.push(parsed);
        }
      } catch {
        /* skip unreadable/foreign files in the mailbox */
      }
    }
    return deltas.sort((a, b) => a.exportedAt - b.exportedAt || a.untilSeq - b.untilSeq);
  }

  async ack(untilSeq: number): Promise<void> {
    let names: string[] = [];
    try {
      names = await readdir(this.receiveDir);
    } catch {
      return;
    }
    for (const name of names) {
      const fileUntil = untilSeqFromFileName(name);
      if (fileUntil !== null && fileUntil <= untilSeq) {
        await rm(join(this.receiveDir, name), { force: true }).catch(() => undefined);
      }
    }
  }
}

export interface HttpSyncTransportOptions {
  baseUrl: string;
  /** Bearer token for the peer server (usually its admin token). */
  token?: string;
  fetchFn?: typeof fetch;
}

/**
 * HTTP transport against a peer `r-memory-serve`: send = `POST
 * /sync/import`, receive = `POST /sync/export` since the pulled
 * watermark. Delivery is confirmed by the peer's response, unlike the
 * file mailbox where a lost file is a lost push.
 */
export class HttpSyncTransport implements SyncTransport {
  private readonly baseUrl: string;
  private readonly token?: string;
  private readonly fetchFn: typeof fetch;

  constructor(options: HttpSyncTransportOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, '');
    this.token = options.token;
    this.fetchFn = options.fetchFn ?? fetch;
  }

  private headers(): Record<string, string> {
    const headers: Record<string, string> = { 'content-type': 'application/json' };
    if (this.token) headers.authorization = `Bearer ${this.token}`;
    return headers;
  }

  async send(delta: SyncDelta): Promise<void> {
    const res = await this.fetchFn(`${this.baseUrl}/sync/import`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({ delta }),
    });
    if (!res.ok) throw new Error(`Sync push failed: HTTP ${res.status}`);
  }

  async receive(sinceSeq: number): Promise<SyncDelta[]> {
    const res = await this.fetchFn(`${this.baseUrl}/sync/export`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({ sinceSeq }),
    });
    if (!res.ok) throw new Error(`Sync pull failed: HTTP ${res.status}`);
    const delta = (await res.json()) as SyncDelta;
    if (!delta || (delta.version !== 1 && delta.version !== 2)) throw new Error('Sync pull failed: invalid delta from peer');
    return delta.untilSeq > sinceSeq ? [delta] : [];
  }
}

export interface SyncPushResult {
  /** Number of upserts + deletes sent (0 when nothing changed). */
  pushed: number;
  delta: SyncDelta | null;
  state: SyncState;
}

export interface SyncPullResult {
  /** Aggregated import counters, or null when nothing was pending. */
  pulled: SyncImportResult | null;
  received: number;
  state: SyncState;
}

export interface SyncOnceResult {
  pushed: number;
  pulled: SyncImportResult | null;
  state: SyncState;
}

export interface SyncRunOptions extends SyncImportOptions {
  withEmbeddings?: boolean;
}

/** Exports everything since the persisted pushed watermark and delivers it. */
export async function syncPushOnce(
  deps: SyncDeps,
  transport: SyncTransport,
  store: SyncWatermarkStore,
  options: SyncRunOptions = {},
): Promise<SyncPushResult> {
  const state = await store.load();
  const delta = buildSyncDelta(deps, { sinceSeq: state.pushedSeq, withEmbeddings: options.withEmbeddings === true });
  const count = delta.upserts.length + delta.deletes.length;
  if (count === 0) return { pushed: 0, delta: null, state };
  await transport.send(delta);
  state.pushedSeq = delta.untilSeq;
  await store.save(state);
  return { pushed: count, delta, state };
}

/**
 * Receives pending deltas and applies them in order. The pulled
 * watermark only advances after every received delta applied (and the
 * transport ack runs last), so a crash mid-pull re-applies safely —
 * application is idempotent.
 */
export async function syncPullOnce(
  deps: SyncDeps,
  transport: SyncTransport,
  store: SyncWatermarkStore,
  options: SyncRunOptions = {},
): Promise<SyncPullResult> {
  const state = await store.load();
  const deltas = await transport.receive(state.pulledSeq);
  if (deltas.length === 0) return { pulled: null, received: 0, state };
  const aggregate: SyncImportResult = { applied: 0, updated: 0, deleted: 0, skipped: 0, conflicts: 0, conflictIds: [], errors: [] };
  for (const delta of deltas) {
    const part = await applySyncDelta(deps, delta, options);
    aggregate.applied += part.applied;
    aggregate.updated += part.updated;
    aggregate.deleted += part.deleted;
    aggregate.skipped += part.skipped;
    aggregate.conflicts += part.conflicts;
    aggregate.conflictIds.push(...part.conflictIds);
    aggregate.errors.push(...part.errors);
    state.pulledSeq = Math.max(state.pulledSeq, delta.untilSeq);
  }
  await store.save(state);
  await transport.ack?.(state.pulledSeq).catch(() => undefined);
  return { pulled: aggregate, received: deltas.length, state };
}

/** One push + pull cycle (push first, so the peer sees fresh state this round). */
export async function syncOnce(
  deps: SyncDeps,
  transport: SyncTransport,
  store: SyncWatermarkStore,
  options: SyncRunOptions = {},
): Promise<SyncOnceResult> {
  const pushed = await syncPushOnce(deps, transport, store, options);
  const pulled = await syncPullOnce(deps, transport, store, options);
  return { pushed: pushed.pushed, pulled: pulled.pulled, state: pulled.state };
}

export interface SyncSchedulerOptions {
  intervalMs: number;
  watermarkStore: SyncWatermarkStore;
  onError?: (error: unknown) => void;
  onResult?: (result: SyncOnceResult) => void;
  /** Run one cycle immediately instead of waiting for the first tick. */
  runImmediately?: boolean;
}

/**
 * Interval sync loop (unref'd timer, ticks never stack). Errors go to
 * `onError` (default: console.error) and never crash the host process.
 * Returns the stop function.
 */
export function startSyncScheduler(
  deps: SyncDeps,
  transport: SyncTransport,
  options: SyncSchedulerOptions,
): () => void {
  if (!Number.isFinite(options.intervalMs) || options.intervalMs <= 0) {
    throw new RangeError('sync scheduler intervalMs must be a positive number');
  }
  let running = false;
  let stopped = false;
  const tick = async (): Promise<void> => {
    if (running || stopped) return;
    running = true;
    try {
      const result = await syncOnce(deps, transport, options.watermarkStore);
      options.onResult?.(result);
    } catch (error) {
      if (options.onError) options.onError(error);
      else console.error('r-memory sync scheduler failed:', error instanceof Error ? error.message : String(error));
    } finally {
      running = false;
    }
  };
  const timer = setInterval(() => void tick(), options.intervalMs);
  timer.unref();
  if (options.runImmediately === true) void tick();
  return () => {
    stopped = true;
    clearInterval(timer);
  };
}

