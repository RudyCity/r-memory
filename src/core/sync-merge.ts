/**
 * Delta application: conflict policy, version comparison, and field-level merge.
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
import { stableStringify, type SyncDeps } from './sync-base.js';
import {
  ALL_SYNC_FIELDS,
  completeClocks,
  fieldClocksFor,
  fieldValueHash,
  fieldValuesEqual,
  syncFieldValues,
  validEmbedding,
} from './sync-fields.js';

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

