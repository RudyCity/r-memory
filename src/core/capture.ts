/**
 * Capture queue engine: raw conversation turns are queued with no LLM
 * call, then turned into memories later by `extractQueueRun` - offline
 * sentence splitting by default, or a caller-supplied extractor.
 * Extraction goes through `remember`, so privacy masking, tombstones,
 * and dedup apply exactly as for direct writes.
 */

import { randomUUID } from 'node:crypto';
import type {
  CaptureStatus,
  CaptureTurnInput,
  ExtractQueueOptions,
  ExtractQueueResult,
  Observation,
} from './types.js';
import type { SQLiteStore } from './store.js';
import { contentValueHash } from './store-support.js';
import type { EngineDeps } from './maintenance.js';

export type CaptureDeps = Pick<EngineDeps, 'store' | 'remember'>;

function validateCaptureInput(input: CaptureTurnInput): { sessionId: string; role: string; content: string; source: string | null } {
  if (!input || typeof input.sessionId !== 'string' || input.sessionId.trim().length === 0) {
    throw new TypeError('capture requires a non-empty sessionId');
  }
  if (typeof input.content !== 'string' || input.content.trim().length === 0) {
    throw new TypeError('capture content must be a non-empty string');
  }
  if (input.content.length > 100_000) {
    throw new RangeError('capture content must be at most 100000 characters');
  }
  return {
    sessionId: input.sessionId.trim(),
    role: input.role?.trim() || 'user',
    content: input.content,
    source: input.source ?? null,
  };
}

/** Queues one conversation turn. Returns the observation id (existing id when the same turn was captured before). */
export function captureTurnOf(store: SQLiteStore, input: CaptureTurnInput): string {
  const validated = validateCaptureInput(input);
  const hash = contentValueHash(`${validated.sessionId}\u0000${validated.content}`);
  const result = store.insertObservation({
    id: randomUUID(),
    sessionId: validated.sessionId,
    role: validated.role,
    content: validated.content,
    contentHash: hash,
    source: validated.source,
    capturedAt: Date.now(),
  });
  return result.id;
}

export function captureStatusOf(store: SQLiteStore): CaptureStatus {
  return store.observationCounts();
}

/** Default offline extractor: sentence-split, keep substantive sentences. */
export function offlineExtract(content: string): string[] {
  const sentences = content
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length >= 15 && /[\p{L}]/u.test(s));
  return [...new Set(sentences)];
}

/**
 * Processes up to `budget` pending observations (default 10). Each fact
 * the extractor returns becomes a memory via `remember`. A failed turn
 * returns to pending until `maxAttempts`, then is marked failed.
 */
export async function extractQueueRunOf(deps: CaptureDeps, options: ExtractQueueOptions = {}): Promise<ExtractQueueResult> {
  const budget = options.budget ?? 10;
  if (!Number.isSafeInteger(budget) || budget < 1 || budget > 10000) {
    throw new RangeError('budget must be an integer between 1 and 10000');
  }
  const maxAttempts = options.maxAttempts ?? 3;
  if (!Number.isSafeInteger(maxAttempts) || maxAttempts < 1) {
    throw new RangeError('maxAttempts must be a positive integer');
  }
  const extractor = options.extractor ?? offlineExtract;

  const claimed = deps.store.claimObservations(budget);
  const result: ExtractQueueResult = { processed: 0, memoriesCreated: 0, failed: 0, memoryIds: [] };

  for (const observation of claimed) {
    result.processed += 1;
    try {
      const facts = await extractor(observation.content);
      const memoryIds: string[] = [];
      for (const fact of facts) {
        const text = typeof fact === 'string' ? fact.trim() : '';
        if (!text) continue;
        const id = await deps.remember({
          content: text,
          source: observation.source ?? 'capture',
          metadata: { capturedFrom: observation.id, session: observation.sessionId },
        });
        memoryIds.push(id);
        result.memoryIds.push(id);
      }
      deps.store.finishObservation(observation.id, 'done', memoryIds, null);
      result.memoriesCreated += memoryIds.length;
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      options.onError?.(error, observation);
      if (observation.attempts >= maxAttempts) {
        deps.store.finishObservation(observation.id, 'failed', [], message);
        result.failed += 1;
      } else {
        deps.store.releaseObservation(observation.id, message);
      }
    }
  }
  return result;
}

export type { Observation };
