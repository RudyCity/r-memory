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

/** Wraps any EmbeddingProvider with a persistent SQLite-backed memo cache. */
export class CachedEmbeddingProvider implements EmbeddingProvider {
  readonly dimensions: number;
  readonly identity: string;
  private inner: EmbeddingProvider;
  private db: SqliteDriver;
  private getStmt: PreparedStatement;
  private setStmt: PreparedStatement;
  private closed = false;

  constructor(inner: EmbeddingProvider, cachePath: string, identity?: string) {
    this.inner = inner;
    this.dimensions = inner.dimensions;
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
    this.getStmt = this.db.prepare('SELECT embedding FROM embedding_cache WHERE cache_key = ?');
    this.setStmt = this.db.prepare(
      'INSERT INTO embedding_cache (cache_key, embedding, created_at) VALUES (?, ?, ?) ON CONFLICT(cache_key) DO UPDATE SET embedding = excluded.embedding, created_at = excluded.created_at',
    );
  }

  private read(key: string): number[] | undefined {
    const row = this.getStmt.get<{ embedding: Uint8Array }>(key);
    if (!row?.embedding) return undefined;
    const bytes = row.embedding;
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    return Array.from(new Float32Array(copy.buffer));
  }

  private write(key: string, embedding: number[]): void {
    this.setStmt.run(key, new Uint8Array(new Float32Array(embedding).buffer), Date.now());
  }

  async embedText(text: string, context: 'query' | 'passage' = 'passage'): Promise<number[]> {
    const [embedding] = await this.embedTexts([text], context);
    return embedding;
  }

  async embedTexts(texts: string[], context: 'query' | 'passage' = 'passage'): Promise<number[][]> {
    if (texts.length === 0) return [];
    const results: number[][] = new Array(texts.length);
    const missIndexes: number[] = [];
    const missTexts: string[] = [];
    texts.forEach((text, index) => {
      const cached = this.read(cacheKey(this.identity, context, text));
      if (cached) results[index] = cached;
      else {
        missIndexes.push(index);
        missTexts.push(text);
      }
    });
    if (missTexts.length > 0) {
      const fresh = await this.inner.embedTexts(missTexts, context);
      missIndexes.forEach((resultIndex, missIndex) => {
        const embedding = fresh[missIndex];
        results[resultIndex] = embedding;
        this.write(cacheKey(this.identity, context, missTexts[missIndex]), embedding);
      });
    }
    return results;
  }

  async embedImage(image: string | Buffer | Uint8Array): Promise<number[]> {
    const key = cacheKey(this.identity, 'image', imagePayload(image));
    const cached = this.read(key);
    if (cached) return cached;
    const embedding = await this.inner.embedImage(image);
    this.write(key, embedding);
    return embedding;
  }

  /** Number of cached embeddings. */
  size(): number {
    const row = this.db.prepare('SELECT COUNT(*) AS c FROM embedding_cache').get<{ c: number }>();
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
}
