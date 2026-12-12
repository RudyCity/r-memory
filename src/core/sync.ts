/**
 * Delta sync between two r-memory stores.
 *
 * The timeline is the change log: every mutation appends an event with
 * a monotonically increasing `seq`, so `exportDelta(sinceSeq)` collects
 * the memory ids touched after a watermark and ships their *current*
 * full state (upserts) plus hard-delete markers for rows that no longer
 * exist. `importDelta` applies a delta idempotently:
 *
 * - rows whose state already matches are skipped (content-hash first,
 *   so re-importing a delta after a timestamp-normalizing import is a
 *   no-op);
 * - divergent rows follow the conflict policy (`newer-wins` by default,
 *   comparing `updatedAt`);
 * - soft-deleted rows travel as upserts with `entry.deprecatedAt` set,
 *   hard-deleted rows as deletes.
 *
 * Version-2 deltas carry per-field version clocks (`fieldVersions`),
 * turning the merge into a field-level LWW register set: concurrent
 * edits to *different* fields merge, concurrent edits to the *same*
 * field resolve deterministically (clock, then value hash) — state-
 * based CRDT convergence for edits and soft deletes (winner-takes-all
 * per field, never field-value merging; hard deletes stay
 * non-convergent). Version-1 deltas fall back to whole-row comparison.
 * Vectors are re-embedded on import unless the delta carries embeddings
 * (`withEmbeddings: true`, same dimensions required).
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

/** Engine surface the sync layer needs (satisfied by the `RMemory` facade). */
export interface SyncDeps {
  store: SQLiteStore;
  provider: EmbeddingProvider;
  remember: (input: RememberInput) => Promise<string>;
  update: (id: string, patch: UpdateInput) => Promise<Memory | null>;
  forget: (id: string, options?: ForgetOptions) => boolean;
  restore: (id: string) => boolean;
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const entries = Object.entries(value as Record<string, unknown>).sort(([a], [b]) => (a < b ? -1 : 1));
  return `{${entries.map(([key, v]) => `${JSON.stringify(key)}:${stableStringify(v)}`).join(',')}}`;
}

function memoryToExportEntry(memory: Memory, withEmbeddings: boolean): ExportEntry {
  // A soft-delete does not necessarily bump `updatedAt`; the deletion
  // time is the version clock for last-write-wins purposes.
  const effectiveUpdatedAt = memory.deprecatedAt !== null ? Math.max(memory.updatedAt, memory.deprecatedAt) : memory.updatedAt;
  const entry: ExportEntry = {
    id: memory.id,
    content: memory.content,
    tags: [...memory.tags],
    metadata: memory.metadata,
    memoryType: memory.memoryType,
    importance: memory.importance,
    pinned: memory.pinned,
    author: memory.author,
    authorType: memory.authorType,
    source: memory.source,
    sourceType: memory.sourceType,
    slug: memory.slug,
    room: null,
    validFrom: memory.validFrom,
    validUntil: memory.validUntil,
    entities: [...memory.entities],
    category: memory.category,
    createdAt: memory.createdAt,
    updatedAt: effectiveUpdatedAt,
    deprecatedAt: memory.deprecatedAt,
  };
  if (withEmbeddings && memory.embedding && memory.embedding.length > 0) {
    entry.embedding = [...memory.embedding];
  }
  return entry;
}

/**
 * Builds the change set since a timeline watermark. `untilSeq` is the
 * resume point for the next call (the last scanned seq, or `sinceSeq`
 * when nothing changed). Event scanning is capped by `eventLimit`;
 * resume from `untilSeq` to drain larger backlogs.
 */
export function buildSyncDelta(
  deps: SyncDeps,
  options: { sinceSeq?: number; withEmbeddings?: boolean; eventLimit?: number } = {},
): SyncDelta {
  const sinceSeq = options.sinceSeq ?? 0;
  if (!Number.isSafeInteger(sinceSeq) || sinceSeq < 0) {
    throw new RangeError('sinceSeq must be a non-negative integer');
  }
  const eventLimit = options.eventLimit ?? 1_000_000;
  if (!Number.isSafeInteger(eventLimit) || eventLimit < 1) {
    throw new RangeError('eventLimit must be a positive integer');
  }
  const events = deps.store.listTimelineSince(sinceSeq, eventLimit);
  const untilSeq = events.length > 0 ? events[events.length - 1].id : sinceSeq;
  const lastSeenAt = new Map<string, number>();
  for (const event of events) lastSeenAt.set(event.memoryId, event.createdAt);

  const upserts: SyncDelta['upserts'] = [];
  const deletes: SyncDelta['deletes'] = [];
  for (const id of lastSeenAt.keys()) {
    const memory = deps.store.getMemory(id, { withEmbedding: options.withEmbeddings === true });
    if (!memory) {
      deletes.push({ id, hard: true, at: lastSeenAt.get(id) ?? Date.now() });
      continue;
    }
    upserts.push({
      entry: memoryToExportEntry(memory, options.withEmbeddings === true),
      deleted: memory.deprecatedAt !== null,
      fieldVersions: fieldClocksFor(deps, memory),
    });
  }
  return { version: 2, exportedAt: Date.now(), sinceSeq, untilSeq, upserts, deletes };
}

const CONFLICT_POLICIES: readonly SyncConflictPolicy[] = ['newer-wins', 'incoming-wins', 'local-wins', 'error'];

function sameState(existing: Memory, entry: ExportEntry): boolean {
  if (contentValueHash(existing.content) !== contentValueHash(entry.content)) return false;
  if (existing.importance !== entry.importance || existing.pinned !== entry.pinned) return false;
  if (existing.memoryType !== entry.memoryType) return false;
  const a = [...existing.tags].sort();
  const b = [...(entry.tags ?? [])].sort();
  if (a.length !== b.length || a.some((t, i) => t !== b[i])) return false;
  if (stableStringify(existing.metadata) !== stableStringify(entry.metadata ?? {})) return false;
  return (existing.deprecatedAt !== null) === (entry.deprecatedAt != null);
}

/** Version clock of the local row: soft-delete time folds into `updatedAt`. */
function effectiveUpdatedAt(memory: Memory): number {
  return Math.max(memory.updatedAt, memory.deprecatedAt ?? 0);
}

function stateHash(parts: {
  content: string;
  metadata: Record<string, unknown>;
  tags: string[];
  importance: number;
  pinned: boolean;
  memoryType: string;
  deleted: boolean;
}): string {
  return contentValueHash(stableStringify({
    c: parts.content,
    m: parts.metadata,
    t: [...parts.tags].sort(),
    i: parts.importance,
    p: parts.pinned,
    ty: parts.memoryType,
    d: parts.deleted,
  }));
}

/**
 * Deterministic total order over row versions: effective `updatedAt`
 * first, then a hash over the full synced state. Two peers applying the
 * same set of versions in any order therefore converge to the same
 * winner per row (state-based LWW convergence; edits are winner-takes-
 * all, never merged field-by-field).
 */
function compareSyncVersion(entry: ExportEntry, existing: Memory): number {
  const incoming = typeof entry.updatedAt === 'number' && Number.isFinite(entry.updatedAt) ? entry.updatedAt : 0;
  const local = effectiveUpdatedAt(existing);
  if (incoming !== local) return incoming > local ? 1 : -1;
  const incomingHash = stateHash({
    content: entry.content,
    metadata: entry.metadata ?? {},
    tags: entry.tags ?? [],
    importance: entry.importance,
    pinned: entry.pinned,
    memoryType: entry.memoryType,
    deleted: entry.deprecatedAt != null,
  });
  const localHash = stateHash({
    content: existing.content,
    metadata: existing.metadata,
    tags: existing.tags,
    importance: existing.importance,
    pinned: existing.pinned,
    memoryType: existing.memoryType,
    deleted: existing.deprecatedAt !== null,
  });
  if (incomingHash === localHash) return 0;
  return incomingHash > localHash ? 1 : -1;
}

/** Pins the local version clock to the incoming version after applying it. */
function pinSyncClock(deps: SyncDeps, entry: ExportEntry): void {
  if (typeof entry.updatedAt === 'number' && Number.isFinite(entry.updatedAt)) {
    deps.store.updateMemory(entry.id, { updatedAt: entry.updatedAt });
  }
  if (entry.deprecatedAt != null) {
    deps.store.setDeprecated(entry.id, entry.deprecatedAt);
  }
}

const ALL_SYNC_FIELDS = [...SYNCED_FIELDS, 'deleted'] as const;

function completeClocks(
  raw: Record<string, number> | undefined,
  baseline: number,
  deletedBaseline: number,
): Record<string, number> {
  const out: Record<string, number> = {};
  for (const field of SYNCED_FIELDS) {
    const value = raw?.[field];
    out[field] = typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : baseline;
  }
  const deleted = raw?.deleted;
  out.deleted = typeof deleted === 'number' && Number.isFinite(deleted) && deleted >= 0 ? deleted : deletedBaseline;
  return out;
}

function stripSyncMetadata(metadata: Record<string, unknown>): Record<string, unknown> {
  const { _syncFields: _ignored, ...rest } = metadata;
  return rest;
}

/** Latest `forgot`/`deprecated`/`restored` timeline time for a memory (deleted-clock freshness). */
function timelineDeletedClock(deps: SyncDeps, memoryId: string): number {
  try {
    const events = deps.store.listTimeline(memoryId, 10_000);
    const hit = events.find((e) => e.type === 'forgot' || e.type === 'deprecated' || e.type === 'restored');
    return hit ? hit.createdAt : 0;
  } catch {
    return 0;
  }
}

/**
 * Per-field clocks reconstructed from the timeline for rows that predate
 * `_syncFields` stamping: baseline is creation time, each `updated`
 * event raises the clocks of the fields it recorded.
 */
function timelineFieldClocks(deps: SyncDeps, memory: Memory): Record<string, number> {
  const clocks = completeClocks(undefined, memory.createdAt, memory.deprecatedAt ?? 0);
  let events: import('./types.js').TimelineEvent[] = [];
  try {
    events = deps.store.listTimeline(memory.id, 100_000);
  } catch {
    return clocks;
  }
  const synced = new Set<string>(SYNCED_FIELDS);
  for (const event of [...events].reverse()) {
    if (event.type === 'updated' && Array.isArray(event.metadata.fields)) {
      for (const field of event.metadata.fields as unknown[]) {
        if (typeof field === 'string' && synced.has(field)) clocks[field] = event.createdAt;
      }
    } else if (event.type === 'forgot' || event.type === 'deprecated' || event.type === 'restored') {
      clocks.deleted = event.createdAt;
    }
  }
  return clocks;
}

/**
 * Effective per-field clocks for a local row: the stamped `_syncFields`
 * when present (authoritative — written by the write path and by sync
 * merges), timeline reconstruction otherwise. The `deleted` clock always
 * takes the freshest of stamp / deprecatedAt / timeline, since
 * forget/restore don't stamp via the update path.
 */
function fieldClocksFor(deps: SyncDeps, memory: Memory): Record<string, number> {
  const fromMeta = parseSyncFieldClocks(memory.metadata._syncFields);
  if (Object.keys(fromMeta).length === 0) return timelineFieldClocks(deps, memory);
  const clocks = completeClocks(fromMeta, memory.createdAt, memory.deprecatedAt ?? 0);
  clocks.deleted = Math.max(clocks.deleted, memory.deprecatedAt ?? 0, timelineDeletedClock(deps, memory.id));
  return clocks;
}

function syncFieldValues(source: Memory | ExportEntry): Record<string, unknown> {
  const metadata = stripSyncMetadata(source.metadata ?? {});
  const tags = [...((source as Memory).tags ?? [])].sort();
  const entities = [...(((source as Memory).entities ?? []) as string[])].sort();
  return {
    content: source.content,
    tags,
    metadata,
    memoryType: source.memoryType,
    importance: source.importance,
    pinned: source.pinned,
    author: source.author ?? null,
    authorType: source.authorType,
    source: source.source ?? null,
    sourceType: source.sourceType,
    slug: source.slug ?? null,
    validFrom: source.validFrom ?? null,
    validUntil: source.validUntil ?? null,
    entities,
    category: source.category ?? null,
    deleted: 'deprecatedAt' in source ? source.deprecatedAt != null : false,
  };
}

function fieldValuesEqual(a: unknown, b: unknown): boolean {
  return stableStringify(a) === stableStringify(b);
}

function fieldValueHash(value: unknown): string {
  return contentValueHash(stableStringify(value));
}

function validEmbedding(deps: SyncDeps, entry: ExportEntry): number[] | undefined {
  const embedding = entry.embedding;
  if (
    Array.isArray(embedding) &&
    embedding.length === deps.provider.dimensions &&
    embedding.every((v) => typeof v === 'number' && Number.isFinite(v))
  ) {
    return embedding;
  }
  return undefined;
}

function patchFromEntry(entry: ExportEntry): UpdateInput {
  const patch: UpdateInput = {
    content: entry.content,
    tags: entry.tags,
    metadata: entry.metadata ?? {},
    memoryType: entry.memoryType && isMemoryType(entry.memoryType) ? entry.memoryType : undefined,
    importance: entry.importance,
    pinned: entry.pinned,
    validFrom: entry.validFrom ?? null,
    validUntil: entry.validUntil ?? null,
    entities: entry.entities,
    category: entry.category ?? null,
  };
  if (entry.author != null) patch.author = entry.author;
  if (entry.authorType) patch.authorType = entry.authorType;
  if (entry.source != null) patch.source = entry.source;
  if (entry.sourceType) patch.sourceType = entry.sourceType;
  if (entry.slug != null) patch.slug = entry.slug;
  return patch;
}

function rememberInputFromEntry(deps: SyncDeps, entry: ExportEntry, options: SyncImportOptions): RememberInput {
  const embedding = validEmbedding(deps, entry);
  return {
    id: entry.id,
    content: entry.content,
    embedding,
    tags: entry.tags,
    metadata: entry.metadata ?? {},
    memoryType: entry.memoryType && isMemoryType(entry.memoryType) ? entry.memoryType : undefined,
    importance: entry.importance,
    pinned: entry.pinned,
    author: entry.author ?? undefined,
    authorType: entry.authorType,
    source: entry.source ?? undefined,
    sourceType: entry.sourceType,
    slug: entry.slug ?? undefined,
    validFrom: entry.validFrom ?? null,
    validUntil: entry.validUntil ?? null,
    entities: entry.entities,
    category: entry.category ?? undefined,
    deferEmbed: options.deferEmbed === true && embedding === undefined,
    createdAt: typeof entry.createdAt === 'number' ? entry.createdAt : undefined,
    autoLink: false,
  };
}

function stampIncomingClocks(deps: SyncDeps, entry: ExportEntry, fieldVersions: Record<string, number>): void {
  const fresh = deps.store.getMemory(entry.id);
  if (!fresh) return;
  const clocks = completeClocks(fieldVersions, entry.createdAt, entry.deprecatedAt ?? 0);
  deps.store.updateMemory(entry.id, { metadata: { ...fresh.metadata, _syncFields: clocks } });
}

/**
 * Field-level convergent merge for one existing row (version-2 upserts).
 * Each synced field — plus the `deleted` pseudo-field — is an independent
 * LWW register keyed by its version clock, tie-broken by value hash.
 * Concurrent edits to different fields merge; same-field divergence
 * resolves deterministically on every peer.
 */
async function applyFieldMerge(
  deps: SyncDeps,
  entry: ExportEntry,
  fieldVersions: Record<string, number>,
  existing: Memory,
  policy: SyncConflictPolicy,
  result: SyncImportResult,
  noteConflict: (id: string) => void,
): Promise<void> {
  const localValues = syncFieldValues(existing);
  const incomingValues = syncFieldValues(entry);
  const localClocks = fieldClocksFor(deps, existing);
  const incomingClocks = completeClocks(fieldVersions, entry.createdAt, entry.deprecatedAt ?? 0);
  const baseline = typeof entry.createdAt === 'number' && entry.createdAt > 0 ? entry.createdAt : existing.createdAt;

  const mergedValues: Record<string, unknown> = {};
  const mergedClocks: Record<string, number> = {};
  const winners = new Map<string, 'local' | 'incoming'>();
  let anyTieConflict = false;
  let anyBothChanged = false;
  let keptLocalDivergent = false;

  for (const field of ALL_SYNC_FIELDS) {
    const localValue = localValues[field];
    const incomingValue = incomingValues[field];
    const localClock = localClocks[field] ?? 0;
    const incomingClock = incomingClocks[field] ?? 0;
    mergedClocks[field] = Math.max(localClock, incomingClock);
    if (fieldValuesEqual(localValue, incomingValue)) {
      winners.set(field, incomingClock > localClock ? 'incoming' : 'local');
      mergedValues[field] = localValue;
      continue;
    }
    if (localClock > baseline && incomingClock > baseline) anyBothChanged = true;
    let winner: 'local' | 'incoming';
    if (policy === 'local-wins') {
      winner = 'local';
    } else if (policy === 'incoming-wins') {
      winner = 'incoming';
    } else if (incomingClock !== localClock) {
      winner = incomingClock > localClock ? 'incoming' : 'local';
    } else {
      winner = fieldValueHash(incomingValue) > fieldValueHash(localValue) ? 'incoming' : 'local';
      anyTieConflict = true;
    }
    if (winner === 'local' && policy !== 'local-wins') keptLocalDivergent = true;
    winners.set(field, winner);
    mergedValues[field] = winner === 'incoming' ? incomingValue : localValue;
  }

  if (policy === 'error' && (anyBothChanged || anyTieConflict)) {
    throw new SyncConflictError(entry.id);
  }
  if (policy === 'local-wins') {
    if (anyBothChanged || anyTieConflict) noteConflict(entry.id);
    result.skipped++;
    return;
  }
  if (policy === 'newer-wins' && (anyTieConflict || keptLocalDivergent)) noteConflict(entry.id);
  if (policy === 'incoming-wins' && anyBothChanged) noteConflict(entry.id);

  const mergedDeleted = mergedValues.deleted === true;
  const deletedWinner = winners.get('deleted');
  let valueChanged = false;
  for (const field of ALL_SYNC_FIELDS) {
    if (!fieldValuesEqual(mergedValues[field], localValues[field])) {
      valueChanged = true;
      break;
    }
  }
  const clocksDiffer = ALL_SYNC_FIELDS.some((f) => mergedClocks[f] !== (localClocks[f] ?? 0));
  const maxClock = Math.max(...ALL_SYNC_FIELDS.map((f) => mergedClocks[f] ?? 0));

  const pinMergedClocks = (): void => {
    const fresh = deps.store.getMemory(entry.id);
    if (!fresh) return;
    deps.store.updateMemory(entry.id, {
      metadata: { ...fresh.metadata, _syncFields: mergedClocks },
      updatedAt: maxClock,
    });
    if (mergedDeleted) {
      const at = deletedWinner === 'incoming' ? (entry.deprecatedAt ?? mergedClocks.deleted) : fresh.deprecatedAt;
      if (at != null) deps.store.setDeprecated(entry.id, at);
    }
  };

  if (!valueChanged) {
    if (clocksDiffer) pinMergedClocks();
    result.skipped++;
    return;
  }

  const patch: UpdateInput = {
    content: mergedValues.content as string,
    tags: mergedValues.tags as string[],
    metadata: mergedValues.metadata as Record<string, unknown>,
    memoryType: (mergedValues.memoryType as ExportEntry['memoryType']) ?? undefined,
    importance: mergedValues.importance as number,
    pinned: mergedValues.pinned as boolean,
    validFrom: (mergedValues.validFrom as number | null) ?? null,
    validUntil: (mergedValues.validUntil as number | null) ?? null,
    entities: mergedValues.entities as string[],
    category: mergedValues.category as string | null,
  };
  if (mergedValues.author != null) patch.author = mergedValues.author as string;
  if (mergedValues.authorType) patch.authorType = mergedValues.authorType as never;
  if (mergedValues.source != null) patch.source = mergedValues.source as string;
  if (mergedValues.sourceType) patch.sourceType = mergedValues.sourceType as never;
  if (mergedValues.slug != null) patch.slug = mergedValues.slug as string;

  const updated = await deps.update(entry.id, patch);
  if (!updated) {
    result.errors.push(`upsert ${entry.id}: local memory vanished during import`);
    return;
  }
  if (mergedDeleted && updated.deprecatedAt === null) deps.forget(entry.id);
  if (!mergedDeleted && updated.deprecatedAt !== null) deps.restore(entry.id);
  pinMergedClocks();
  result.updated++;
}

/**
 * Applies a sync delta. Per-row failures (privacy/tombstone refusals on
 * the local policy) are collected in `errors` and do not abort the
 * batch; `onConflict: 'error'` is the one exception — it throws
 * `SyncConflictError` at the first divergent row.
 */
export async function applySyncDelta(
  deps: SyncDeps,
  delta: SyncDelta,
  options: SyncImportOptions = {},
): Promise<SyncImportResult> {
  if (!delta || (delta.version !== 1 && delta.version !== 2)) throw new TypeError('Unsupported sync delta version (expected 1 or 2)');
  const policy = options.onConflict ?? 'newer-wins';
  if (!(CONFLICT_POLICIES as readonly string[]).includes(policy)) {
    throw new TypeError(`Invalid sync conflict policy '${String(policy)}'. Valid values: ${CONFLICT_POLICIES.join(', ')}`);
  }
  const result: SyncImportResult = {
    applied: 0,
    updated: 0,
    deleted: 0,
    skipped: 0,
    conflicts: 0,
    conflictIds: [],
    errors: [],
  };
  const noteConflict = (id: string): void => {
    result.conflicts++;
    result.conflictIds.push(id);
  };

  for (const upsert of delta.upserts ?? []) {
    const entry = upsert.entry;
    if (!entry || typeof entry.id !== 'string' || !entry.id || typeof entry.content !== 'string' || entry.content.trim().length === 0) {
      result.errors.push('upsert: missing id or content');
      continue;
    }
    const existing = deps.store.getMemory(entry.id);
    try {
      if (!existing) {
        if (upsert.deleted) {
          result.skipped++;
          continue;
        }
        await deps.remember(rememberInputFromEntry(deps, entry, options));
        if (entry.deprecatedAt != null) deps.forget(entry.id);
        pinSyncClock(deps, entry);
        if (upsert.fieldVersions) stampIncomingClocks(deps, entry, upsert.fieldVersions);
        result.applied++;
        continue;
      }
      if (sameState(existing, entry)) {
        result.skipped++;
        continue;
      }
      if (upsert.fieldVersions) {
        // Version-2 delta: convergent per-field merge instead of whole-row.
        await applyFieldMerge(deps, entry, upsert.fieldVersions, existing, policy, result, noteConflict);
        continue;
      }
      const incomingUpdatedAt = typeof entry.updatedAt === 'number' && Number.isFinite(entry.updatedAt) ? entry.updatedAt : 0;
      const localUpdatedAt = effectiveUpdatedAt(existing);
      const tie = incomingUpdatedAt === localUpdatedAt;
      const localAhead = localUpdatedAt > incomingUpdatedAt;
      let apply = false;
      switch (policy) {
        case 'error':
          if (tie || localAhead) throw new SyncConflictError(entry.id);
          apply = true;
          break;
        case 'newer-wins': {
          // Total-order comparison: on an `updatedAt` tie the state hash
          // decides deterministically, so concurrent edits converge to
          // the same winner on every peer regardless of import order.
          const cmp = compareSyncVersion(entry, existing);
          if (cmp > 0) {
            if (tie) noteConflict(entry.id);
            apply = true;
          } else {
            noteConflict(entry.id);
            result.skipped++;
          }
          break;
        }
        case 'incoming-wins':
          if (tie || localAhead) noteConflict(entry.id);
          apply = true;
          break;
        case 'local-wins':
          noteConflict(entry.id);
          result.skipped++;
          break;
      }
      if (!apply) continue;
      const updated = await deps.update(entry.id, patchFromEntry(entry));
      if (!updated) {
        result.errors.push(`upsert ${entry.id}: local memory vanished during import`);
        continue;
      }
      const nowDeleted = entry.deprecatedAt != null;
      if (nowDeleted && updated.deprecatedAt === null) deps.forget(entry.id);
      if (!nowDeleted && updated.deprecatedAt !== null) deps.restore(entry.id);
      pinSyncClock(deps, entry);
      result.updated++;
    } catch (error) {
      if (error instanceof SyncConflictError) throw error;
      if (error instanceof SecretDetectedError) result.errors.push(`upsert ${entry.id}: secret detected (local policy)`);
      else if (error instanceof RejectedValueError) result.errors.push(`upsert ${entry.id}: tombstoned locally`);
      else result.errors.push(`upsert ${entry.id}: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  for (const deletion of delta.deletes ?? []) {
    if (!deletion || typeof deletion.id !== 'string' || !deletion.id) {
      result.errors.push('delete: missing id');
      continue;
    }
    const existing = deps.store.getMemory(deletion.id);
    if (!existing) {
      result.skipped++;
      continue;
    }
    if (deps.forget(deletion.id, { hard: deletion.hard === true })) {
      if (deletion.hard !== true && typeof deletion.at === 'number' && Number.isFinite(deletion.at)) {
        deps.store.updateMemory(deletion.id, { updatedAt: deletion.at });
        deps.store.setDeprecated(deletion.id, deletion.at);
      }
      result.deleted++;
    } else result.skipped++;
  }
  return result;
}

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

export interface EnvSyncConfig {
  transport: SyncTransport;
  watermarkStore: SyncWatermarkStore;
  intervalMs: number;
}

/**
 * Builds a sync transport + watermark store from the shared surface env:
 * `RMEM_SYNC_PEER_URL` (+ `RMEM_SYNC_PEER_TOKEN`) wins over the file
 * mailbox `RMEM_SYNC_DIR` (+ `RMEM_SYNC_SEND_DIR` when different).
 * State file: `RMEM_SYNC_STATE` or `<dbPath>.sync-state.json`.
 * `RMEM_SYNC_INTERVAL_MS` defaults to 60000. Null when neither is set.
 */
export function syncConfigFromEnv(
  env: Record<string, string | undefined>,
  dbPath: string,
): EnvSyncConfig | null {
  const intervalRaw = Number(env.RMEM_SYNC_INTERVAL_MS ?? '');
  const intervalMs = Number.isFinite(intervalRaw) && intervalRaw > 0 ? intervalRaw : 60_000;
  const watermarkStore = new FileSyncWatermarkStore(env.RMEM_SYNC_STATE || `${dbPath}.sync-state.json`);
  const peerUrl = env.RMEM_SYNC_PEER_URL?.trim();
  if (peerUrl) {
    return {
      transport: new HttpSyncTransport({ baseUrl: peerUrl, token: env.RMEM_SYNC_PEER_TOKEN || undefined }),
      watermarkStore,
      intervalMs,
    };
  }
  const dir = env.RMEM_SYNC_DIR?.trim();
  if (dir) {
    return {
      transport: new FileSyncTransport({
        receiveDir: dir,
        sendDir: env.RMEM_SYNC_SEND_DIR?.trim() || dir,
      }),
      watermarkStore,
      intervalMs,
    };
  }
  return null;
}
