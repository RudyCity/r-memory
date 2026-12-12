/**
 * Persistent embedding cache decorator.
 *
 * Memoizes provider output in a standalone SQLite file keyed by
 * `sha256(identity + context + text)`, so identical texts (and images,
 * keyed by content hash) are embedded once across processes. The inner
 * provider is only called for cache misses, batched in one call.
 */

import { createHash } from 'node:crypto';
import type { EmbeddingProvider } from '../core/types.js';
import { openDatabase, type PreparedStatement, type SqliteDriver } from '../database/driver.js';

function cacheKey(identity: string, context: string, payload: string): string {
  return createHash('sha256').update(`${identity}\u0000${context}\u0000${payload}`).digest('hex');
}

function imagePayload(image: string | Buffer | Uint8Array): string {
  if (typeof image === 'string') return `path:${image}`;
  return `bytes:${createHash('sha256').update(image).digest('hex')}`;
}

export interface CachedEmbeddingOptions {
  /** Evict oldest entries beyond this count (0 = unbounded, default). */
  maxEntries?: number;
  /** Entry lifetime in milliseconds; 0 = never expire (default). */
  ttlMs?: number;
}

/** Wraps any EmbeddingProvider with a persistent SQLite-backed memo cache. */
export class CachedEmbeddingProvider implements EmbeddingProvider {
  readonly dimensions: number;
  readonly identity: string;
  private inner: EmbeddingProvider;
  private db: SqliteDriver;
  private getStmt: PreparedStatement;
  private setStmt: PreparedStatement;
  private deleteStmt: PreparedStatement;
  private evictStmt: PreparedStatement;
  private countStmt: PreparedStatement;
  private inflight = new Map<string, Promise<number[]>>();
  private closed = false;
  private maxEntries: number;
  private ttlMs: number;

  constructor(inner: EmbeddingProvider, cachePath: string, identity?: string, options: CachedEmbeddingOptions = {}) {
    this.inner = inner;
    this.dimensions = inner.dimensions;
    this.maxEntries = options.maxEntries !== undefined && Number.isSafeInteger(options.maxEntries) && options.maxEntries > 0 ? options.maxEntries : 0;
    this.ttlMs = options.ttlMs !== undefined && Number.isFinite(options.ttlMs) && options.ttlMs > 0 ? options.ttlMs : 0;
    this.identity = identity ?? inner.identity ?? `${inner.constructor.name}:${inner.dimensions}`;
    this.db = openDatabase(cachePath);
    this.db.exec('PRAGMA journal_mode = WAL');
    this.db.exec('PRAGMA synchronous = NORMAL');
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS embedding_cache (
        cache_key TEXT PRIMARY KEY,
        embedding BLOB NOT NULL,
        created_at INTEGER NOT NULL
      )
    `);
    this.getStmt = this.db.prepare('SELECT embedding, created_at FROM embedding_cache WHERE cache_key = ?');
    this.setStmt = this.db.prepare(
      'INSERT INTO embedding_cache (cache_key, embedding, created_at) VALUES (?, ?, ?) ON CONFLICT(cache_key) DO UPDATE SET embedding = excluded.embedding, created_at = excluded.created_at',
    );
    this.deleteStmt = this.db.prepare('DELETE FROM embedding_cache WHERE cache_key = ?');
    this.evictStmt = this.db.prepare('DELETE FROM embedding_cache WHERE cache_key IN (SELECT cache_key FROM embedding_cache ORDER BY created_at ASC LIMIT ?)');
    this.countStmt = this.db.prepare('SELECT COUNT(*) AS c FROM embedding_cache');
  }

  private read(key: string): number[] | undefined {
    const row = this.getStmt.get<{ embedding: Uint8Array; created_at: number }>(key);
    if (!row?.embedding) return undefined;
    if (this.ttlMs > 0 && Date.now() - row.created_at > this.ttlMs) {
      this.deleteStmt.run(key);
      return undefined;
    }
    const bytes = row.embedding;
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    return Array.from(new Float32Array(copy.buffer));
  }

  private write(key: string, embedding: number[]): void {
    this.setStmt.run(key, new Uint8Array(new Float32Array(embedding).buffer), Date.now());
    if (this.maxEntries > 0) {
      const excess = this.size() - this.maxEntries;
      if (excess > 0) {
        this.evictStmt.run(excess);
      }
    }
  }

  async embedText(text: string, context: 'query' | 'passage' = 'passage'): Promise<number[]> {
    const key = cacheKey(this.identity, context, text);
    const pending = this.inflight.get(key);
    if (pending) return pending;
    const task = (async (): Promise<number[]> => {
      const [embedding] = await this.embedTexts([text], context);
      return embedding;
    })();
    this.inflight.set(key, task);
    try {
      return await task;
    } finally {
      this.inflight.delete(key);
    }
  }

  async embedTexts(texts: string[], context: 'query' | 'passage' = 'passage'): Promise<number[][]> {
    if (texts.length === 0) return [];
    const results: number[][] = new Array(texts.length);
    const missByKey = new Map<string, { indexes: number[]; text: string }>();
    texts.forEach((text, index) => {
      const key = cacheKey(this.identity, context, text);
      const cached = this.read(key);
      if (cached) {
        results[index] = cached;
        return;
      }
      const existing = missByKey.get(key);
      if (existing) existing.indexes.push(index);
      else missByKey.set(key, { indexes: [index], text });
    });
    if (missByKey.size > 0) {
      const uniqueTexts = [...missByKey.values()].map((m) => m.text);
      const fresh = await this.inner.embedTexts(uniqueTexts, context);
      let missIndex = 0;
      for (const [key, entry] of missByKey) {
        const embedding = fresh[missIndex++];
        this.write(key, embedding);
        for (const resultIndex of entry.indexes) results[resultIndex] = embedding;
      }
    }
    return results;
  }

  async embedImage(image: string | Buffer | Uint8Array): Promise<number[]> {
    const key = cacheKey(this.identity, 'image', imagePayload(image));
    const cached = this.read(key);
    if (cached) return cached;
    const pending = this.inflight.get(key);
    if (pending) return pending;
    const task = (async (): Promise<number[]> => {
      const embedding = await this.inner.embedImage(image);
      this.write(key, embedding);
      return embedding;
    })();
    this.inflight.set(key, task);
    try {
      return await task;
    } finally {
      this.inflight.delete(key);
    }
  }

  /** Number of cached embeddings. */
  size(): number {
    const row = this.countStmt.get<{ c: number }>();
    return row?.c ?? 0;
  }

  clear(): void {
    this.db.exec('DELETE FROM embedding_cache');
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.db.close();
  }

  /** Releases the inner provider's native resources. The cache database itself is released by `close()`. */
  async dispose(): Promise<void> {
    await this.inner.dispose?.();
  }
}
