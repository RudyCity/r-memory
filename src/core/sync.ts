/**
 * Sync facade.
 *
 * Re-exports the sync layer from its partials so every consumer keeps a
 * single stable import path. The implementation is split by concern:
 *
 * - `sync-base`      shared primitives (engine surface, deterministic serializer)
 * - `sync-fields`    per-field version clocks and value hashing
 * - `sync-delta`     change-set construction from the timeline watermark
 * - `sync-merge`     delta application, conflict policy, field-level merge
 * - `sync-transport` transports, watermark stores, and the push/pull runner
 * - `sync-config`    environment-driven configuration
 */

export { stableStringify, type SyncDeps } from './sync-base.js';

export {
  ALL_SYNC_FIELDS,
  completeClocks,
  fieldClocksFor,
  fieldValueHash,
  fieldValuesEqual,
  syncFieldValues,
  validEmbedding,
} from './sync-fields.js';

export { buildSyncDelta } from './sync-delta.js';

export { applySyncDelta } from './sync-merge.js';

export {
  FileSyncTransport,
  FileSyncWatermarkStore,
  HttpSyncTransport,
  MemorySyncWatermarkStore,
  startSyncScheduler,
  syncOnce,
  syncPullOnce,
  syncPushOnce,
  type HttpSyncTransportOptions,
  type SyncOnceResult,
  type SyncPullResult,
  type SyncPushResult,
  type SyncRunOptions,
  type SyncSchedulerOptions,
  type SyncState,
  type SyncTransport,
  type SyncWatermarkStore,
} from './sync-transport.js';

export { syncConfigFromEnv, type EnvSyncConfig } from './sync-config.js';
