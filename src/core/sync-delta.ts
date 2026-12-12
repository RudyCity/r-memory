/**
 * Delta export: builds a change set from the timeline watermark.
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
import { fieldClocksFor } from './sync-fields.js';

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
