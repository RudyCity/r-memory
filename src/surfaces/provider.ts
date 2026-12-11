/**
 * Provider/store factory shared by the CLI, MCP, and HTTP surfaces.
 *
 * Selection: explicit `--provider` flag > `RMEM_PROVIDER` env > `local`.
 * `fake` is a deterministic hash embedder for tests and offline scripting
 * (no model download); `local` is the default EmbeddingGemma provider;
 * `openai` targets any OpenAI-compatible embedding endpoint.
 */

import { RMemory } from '../core/engine.js';
import type { EmbeddingProvider, MemoryType, RecallStrategy } from '../core/types.js';
import { LocalSiglipEmbeddingProvider, LocalTextEmbeddingProvider } from '../embeddings/local.js';
import { OpenAIEmbeddingProvider } from '../embeddings/openai.js';

export type SurfaceProviderName = 'local' | 'siglip' | 'openai' | 'fake';

/** Deterministic bag-of-words hashing embedder (tests/offline scripts, no downloads). */
export class FakeHashEmbeddingProvider implements EmbeddingProvider {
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

export function makeSurfaceProvider(requested?: string): EmbeddingProvider {
  const name = (requested ?? process.env.RMEM_PROVIDER ?? 'local').toLowerCase();
  switch (name) {
    case 'local':
      return new LocalTextEmbeddingProvider();
    case 'siglip':
      return new LocalSiglipEmbeddingProvider();
    case 'openai':
      return new OpenAIEmbeddingProvider({
        baseURL: process.env.RMEM_OPENAI_BASE_URL || process.env.OPENAI_BASE_URL || undefined,
        apiKey: process.env.RMEM_OPENAI_API_KEY || process.env.OPENAI_API_KEY || undefined,
        model: process.env.RMEM_OPENAI_MODEL || process.env.OPENAI_MODEL || undefined,
      });
    case 'fake': {
      const dims = Number(process.env.RMEM_FAKE_DIMS ?? '64');
      return new FakeHashEmbeddingProvider(Number.isSafeInteger(dims) && dims > 0 ? dims : 64);
    }
    default:
      throw new Error(`Unknown provider '${name}'. Valid values: local, siglip, openai, fake`);
  }
}

export interface SurfaceOpenOptions {
  dbPath?: string;
  collectionName?: string;
  provider?: string;
  ann?: boolean | 'auto';
}

/** Opens an RMemory configured from flags/env for a surface process. */
export function openSurfaceMemory(options: SurfaceOpenOptions = {}): RMemory {
  return new RMemory({
    dbPath: options.dbPath ?? process.env.RMEM_DB ?? 'r-memory.db',
    collectionName: options.collectionName ?? process.env.RMEM_COLLECTION ?? 'memories',
    embeddingProvider: makeSurfaceProvider(options.provider),
    ann: options.ann ?? (process.env.RMEM_ANN === '1' ? true : process.env.RMEM_ANN === 'auto' ? 'auto' : undefined),
  });
}

export function parseMemoryType(value: string | undefined): MemoryType | undefined {
  if (value === undefined) return undefined;
  const known = ['fact', 'procedure', 'preference', 'decision', 'context', 'note', 'insight', 'reference', 'event'];
  if (!known.includes(value)) throw new Error(`Invalid memory type '${value}'. Valid values: ${known.join(', ')}`);
  return value as MemoryType;
}

export function parseStrategy(value: string | undefined): RecallStrategy | undefined {
  if (value === undefined) return undefined;
  const known = ['fusion', 'vector', 'fts5', 'hybrid', 'graph'];
  if (!known.includes(value)) throw new Error(`Invalid strategy '${value}'. Valid values: ${known.join(', ')}`);
  return value as RecallStrategy;
}

export { LocalTextEmbeddingProvider, LocalSiglipEmbeddingProvider, OpenAIEmbeddingProvider };
