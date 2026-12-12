/**
 * Environment-driven sync configuration.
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
import {
  FileSyncTransport,
  FileSyncWatermarkStore,
  HttpSyncTransport,
  type SyncTransport,
  type SyncWatermarkStore,
} from './sync-transport.js';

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

