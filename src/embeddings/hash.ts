/**
 * Deterministic bag-of-words hashing embedder. No model download, no
 * network: useful for tests, offline scripting, and as the graceful
 * degradation target of `FallbackEmbeddingProvider` when a real model
 * fails to load or run. Vectors are NOT semantic — they only preserve
 * lexical overlap.
 */

import type { EmbeddingProvider } from '../core/types.js';

export class HashEmbeddingProvider implements EmbeddingProvider {
  readonly dimensions: number;
  readonly identity: string;
  readonly maxSeqLen = 8191;

  constructor(dimensions = 64) {
    this.dimensions = dimensions;
    this.identity = `fake-hash:${dimensions}`;
  }

  private embed(text: string): number[] {
    const vector = new Array<number>(this.dimensions).fill(0);
    for (const token of text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []) {
      let hash = 0;
      for (const ch of token) hash = (hash * 31 + (ch.codePointAt(0) ?? 0)) >>> 0;
      vector[hash % this.dimensions] += 1;
    }
    const magnitude = Math.sqrt(vector.reduce((sum, x) => sum + x * x, 0)) || 1;
    return vector.map((x) => x / magnitude);
  }

  async embedText(text: string): Promise<number[]> {
    return this.embed(text);
  }

  async embedTexts(texts: string[]): Promise<number[][]> {
    return texts.map((t) => this.embed(t));
  }

  async embedImage(image: string | Buffer | Uint8Array): Promise<number[]> {
    void image;
    return this.embed('image');
  }
}
