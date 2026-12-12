/**
 * In-memory recall candidate cache.
 *
 * Caches the raw candidate lists (vector hits + lexical hits with their
 * ranks) so repeated recalls skip both the embedding call and the store
 * scans. Boosts, strict/minScore filtering, and explain details are
 * re-applied on every read from the cached candidates, so a warm result
 * is identical to a cold one. The engine invalidates the whole cache on
 * any mutation that could change recall results.
 */

import type { Memory } from './types.js';

export interface CachedHit {
  memory: Memory;
  distance: number;
  similarity?: number;
}

export interface RecallCandidateSet {
  vectorHits: CachedHit[];
  lexicalHits: CachedHit[];
}

export interface RecallCacheOptions {
  enabled?: boolean;
  maxEntries?: number;
  ttlMs?: number;
}

export interface RecallCacheStats {
  hits: number;
  misses: number;
  size: number;
  maxEntries: number;
  ttlMs: number;
  enabled: boolean;
}

const DEFAULT_MAX_ENTRIES = 256;
const DEFAULT_TTL_MS = 300_000;

function cloneHit(hit: CachedHit): CachedHit {
  return {
    memory: structuredClone(hit.memory),
    distance: hit.distance,
    similarity: hit.similarity,
  };
}

export class RecallCache {
  private entries = new Map<string, { value: RecallCandidateSet; expiresAt: number }>();
  private hitCount = 0;
  private missCount = 0;
  private seenDataVersion: number | null = null;
  readonly enabled: boolean;
  readonly maxEntries: number;
  readonly ttlMs: number;

  constructor(options: RecallCacheOptions = {}) {
    this.enabled = options.enabled !== false;
    const maxEntries = options.maxEntries ?? DEFAULT_MAX_ENTRIES;
    this.maxEntries = Number.isSafeInteger(maxEntries) && maxEntries > 0 ? maxEntries : DEFAULT_MAX_ENTRIES;
    const ttlMs = options.ttlMs ?? DEFAULT_TTL_MS;
    this.ttlMs = typeof ttlMs === 'number' && Number.isFinite(ttlMs) && ttlMs >= 0 ? ttlMs : DEFAULT_TTL_MS;
  }

  get(key: string): RecallCandidateSet | undefined {
    if (!this.enabled) {
      this.missCount++;
      return undefined;
    }
    const entry = this.entries.get(key);
    if (!entry || entry.expiresAt <= Date.now()) {
      if (entry) this.entries.delete(key);
      this.missCount++;
      return undefined;
    }
    // LRU refresh: re-inserting moves the entry to the newest position.
    this.entries.delete(key);
    this.entries.set(key, entry);
    this.hitCount++;
    return {
      vectorHits: entry.value.vectorHits.map(cloneHit),
      lexicalHits: entry.value.lexicalHits.map(cloneHit),
    };
  }

  set(key: string, value: RecallCandidateSet): void {
    if (!this.enabled) return;
    // Reap expired entries opportunistically: without this, stale sets
    // linger until their exact key is queried again or LRU evicts them.
    const now = Date.now();
    for (const [k, entry] of this.entries) {
      if (entry.expiresAt <= now) this.entries.delete(k);
    }
    this.entries.delete(key);
    this.entries.set(key, {
      value: {
        vectorHits: value.vectorHits.map(cloneHit),
        lexicalHits: value.lexicalHits.map(cloneHit),
      },
      expiresAt: Date.now() + this.ttlMs,
    });
    while (this.entries.size > this.maxEntries) {
      const oldest = this.entries.keys().next().value;
      if (oldest === undefined) break;
      this.entries.delete(oldest);
    }
  }

  clear(): void {
    this.entries.clear();
  }

  /**
   * Cross-instance freshness guard: when the SQLite `data_version`
   * changes (another connection committed writes), drop every cached
   * candidate set. Same-instance writes never move this counter (and
   * already invalidate explicitly), so this only fires for foreign
   * writers. Returns true when a stale clear happened.
   */
  syncDataVersion(version: number): boolean {
    if (this.seenDataVersion !== null && this.seenDataVersion !== version) {
      this.entries.clear();
      this.seenDataVersion = version;
      return true;
    }
    this.seenDataVersion = version;
    return false;
  }

  stats(): RecallCacheStats {
    return {
      hits: this.hitCount,
      misses: this.missCount,
      size: this.entries.size,
      maxEntries: this.maxEntries,
      ttlMs: this.ttlMs,
      enabled: this.enabled,
    };
  }
}
