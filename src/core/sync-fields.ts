/**
 * Per-field version clocks and value hashing for convergent merges.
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

export const ALL_SYNC_FIELDS = [...SYNCED_FIELDS, 'deleted'] as const;

export function completeClocks(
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
export function fieldClocksFor(deps: SyncDeps, memory: Memory): Record<string, number> {
  const fromMeta = parseSyncFieldClocks(memory.metadata._syncFields);
  if (Object.keys(fromMeta).length === 0) return timelineFieldClocks(deps, memory);
  const clocks = completeClocks(fromMeta, memory.createdAt, memory.deprecatedAt ?? 0);
  clocks.deleted = Math.max(clocks.deleted, memory.deprecatedAt ?? 0, timelineDeletedClock(deps, memory.id));
  return clocks;
}

export function syncFieldValues(source: Memory | ExportEntry): Record<string, unknown> {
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

export function fieldValuesEqual(a: unknown, b: unknown): boolean {
  return stableStringify(a) === stableStringify(b);
}

export function fieldValueHash(value: unknown): string {
  return contentValueHash(stableStringify(value));
}

export function validEmbedding(deps: SyncDeps, entry: ExportEntry): number[] | undefined {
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

