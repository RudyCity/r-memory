/**
 * Embedding provider wrapper with graceful degradation: every call
 * goes to the primary provider first; on failure the fallback provider
 * answers instead of failing the write/query. This mirrors the
 * "local model fails -> degraded embedder" behavior of single-binary
 * memory tools: the store keeps working (lexical semantics via the
 * hash fallback) instead of erroring out.
 */

import type { EmbeddingProvider } from '../core/types.js';
import { HashEmbeddingProvider } from './hash.js';

export interface FallbackEmbeddingOptions {
  /** Invoked (and swallowed errors from it ignored) when the primary fails. */
  onFallback?: (error: unknown) => void;
}

export class FallbackEmbeddingProvider implements EmbeddingProvider {
  readonly dimensions: number;
  readonly identity: string;
  readonly maxSeqLen?: number;

  constructor(
    private readonly primary: EmbeddingProvider,
    private readonly fallback: EmbeddingProvider,
    private readonly options: FallbackEmbeddingOptions = {},
  ) {
    if (fallback.dimensions !== primary.dimensions) {
      throw new RangeError(
        `Fallback provider dimensions (${fallback.dimensions}) must match primary (${primary.dimensions})`,
      );
    }
    this.dimensions = primary.dimensions;
    this.identity = `${primary.identity ?? primary.constructor.name}:${primary.dimensions}+fallback:${fallback.identity ?? fallback.constructor.name}`;
    this.maxSeqLen = primary.maxSeqLen;
  }

  private noteFallback(error: unknown): void {
    try {
      this.options.onFallback?.(error);
    } catch {
      /* observers must not break embedding */
    }
  }

  async embedText(text: string, context?: 'query' | 'passage'): Promise<number[]> {
    try {
      return await this.primary.embedText(text, context);
    } catch (error) {
      this.noteFallback(error);
      return this.fallback.embedText(text, context);
    }
  }

  async embedTexts(texts: string[], context?: 'query' | 'passage'): Promise<number[][]> {
    try {
      return await this.primary.embedTexts(texts, context);
    } catch (error) {
      this.noteFallback(error);
      return this.fallback.embedTexts(texts, context);
    }
  }

  async embedImage(image: string | Buffer | Uint8Array): Promise<number[]> {
    try {
      return await this.primary.embedImage(image);
    } catch (error) {
      this.noteFallback(error);
      return this.fallback.embedImage(image);
    }
  }

  /** Disposes both legs (native sessions reload lazily on next use). */
  async dispose(): Promise<void> {
    await Promise.allSettled([
      Promise.resolve().then(() => this.primary.dispose?.()),
      Promise.resolve().then(() => this.fallback.dispose?.()),
    ]);
  }
}

export { HashEmbeddingProvider };
