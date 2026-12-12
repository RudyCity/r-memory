/**
 * Provider/store factory shared by the CLI, MCP, and HTTP surfaces.
 *
 * Selection: explicit `--provider` flag > `RMEM_PROVIDER` env > `local`.
 * `fake` is a deterministic hash embedder for tests and offline scripting
 * (no model download); `local` is the default EmbeddingGemma provider;
 * `openai` targets any OpenAI-compatible embedding endpoint. Local model
 * device/dtype/threads: `RMEM_EMBED_DEVICE`, `RMEM_EMBED_DTYPE`,
 * `RMEM_EMBED_THREADS` (see `localModelOptions`).
 */

import { availableParallelism } from 'node:os';
import { RMemory } from '../core/engine.js';
import type { EmbeddingProvider, MemoryType, RecallStrategy } from '../core/types.js';
import { LocalSiglipEmbeddingProvider, LocalTextEmbeddingProvider } from '../embeddings/local.js';
import { OpenAIEmbeddingProvider } from '../embeddings/openai.js';
import { HashEmbeddingProvider } from '../embeddings/hash.js';
import { loadSurfaceConfig, resolveSurfaceSettings } from './config-file.js';

export type SurfaceProviderName = 'local' | 'siglip' | 'openai' | 'fake';

/** Deterministic bag-of-words hashing embedder (tests/offline scripts, no downloads). */
export { HashEmbeddingProvider as FakeHashEmbeddingProvider };

/**
 * Local-model tuning from the environment:
 * - `RMEM_EMBED_DEVICE` = cpu | gpu | webgpu (default cpu; `gpu` uses the
 *   ONNX Runtime GPU execution provider when available)
 * - `RMEM_EMBED_DTYPE` = fp32 | fp16 | q8 | q4 (provider default when unset)
 * - `RMEM_EMBED_THREADS` = positive integer ONNX intra-op thread count.
 *   Defaults to 4 (capped at the available parallelism) instead of the
 *   ONNX runtime default of every core: surface processes are usually
 *   long-lived and several may run side by side (MCP + HTTP server +
 *   CLI), where an all-cores session per process oversubscribes the
 *   machine and leaves thread pools spinning at full CPU.
 */
function localModelOptions(): { device?: 'cpu' | 'gpu' | 'webgpu'; dtype?: 'fp32' | 'fp16' | 'q8' | 'q4'; threads?: number } {
  const out: { device?: 'cpu' | 'gpu' | 'webgpu'; dtype?: 'fp32' | 'fp16' | 'q8' | 'q4'; threads?: number } = {};
  const device = process.env.RMEM_EMBED_DEVICE?.toLowerCase();
  if (device !== undefined && device !== '') {
    if (device !== 'cpu' && device !== 'gpu' && device !== 'webgpu') {
      throw new Error(`Unknown RMEM_EMBED_DEVICE '${device}'. Valid values: cpu, gpu, webgpu`);
    }
    out.device = device;
  }
  const dtype = process.env.RMEM_EMBED_DTYPE?.toLowerCase();
  if (dtype !== undefined && dtype !== '') {
    if (dtype !== 'fp32' && dtype !== 'fp16' && dtype !== 'q8' && dtype !== 'q4') {
      throw new Error(`Unknown RMEM_EMBED_DTYPE '${dtype}'. Valid values: fp32, fp16, q8, q4`);
    }
    out.dtype = dtype;
  }
  const threads = Number(process.env.RMEM_EMBED_THREADS ?? '');
  if (Number.isSafeInteger(threads) && threads > 0) {
    out.threads = threads;
  } else if (process.env.RMEM_EMBED_THREADS === undefined || process.env.RMEM_EMBED_THREADS === '') {
    out.threads = Math.min(4, Math.max(1, availableParallelism()));
  }
  return out;
}

export function makeSurfaceProvider(requested?: string): EmbeddingProvider {
  const name = (requested ?? process.env.RMEM_PROVIDER ?? 'local').toLowerCase();
  switch (name) {
    case 'local':
      return new LocalTextEmbeddingProvider(localModelOptions());
    case 'siglip':
      return new LocalSiglipEmbeddingProvider(localModelOptions());
    case 'openai':
      return new OpenAIEmbeddingProvider({
        baseURL: process.env.RMEM_OPENAI_BASE_URL || process.env.OPENAI_BASE_URL || undefined,
        apiKey: process.env.RMEM_OPENAI_API_KEY || process.env.OPENAI_API_KEY || undefined,
        model: process.env.RMEM_OPENAI_MODEL || process.env.OPENAI_MODEL || undefined,
      });
    case 'fake': {
      const dims = Number(process.env.RMEM_FAKE_DIMS ?? '64');
      return new HashEmbeddingProvider(Number.isSafeInteger(dims) && dims > 0 ? dims : 64);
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

/** Opens an RMemory configured from flags/env/config-file for a surface process. */
export function openSurfaceMemory(options: SurfaceOpenOptions = {}): RMemory {
  const fileConfig = loadSurfaceConfig();
  const resolved = resolveSurfaceSettings(options, process.env, fileConfig);
  const primary = makeSurfaceProvider(resolved.provider);
  const fallbackEnv = process.env.RMEM_EMBED_FALLBACK ?? (fileConfig.embedFallback === 'cloud' ? 'cloud' : fileConfig.embedFallback === true ? 'hash' : undefined);
  const embeddingFallback =
    fallbackEnv === 'cloud'
      ? new OpenAIEmbeddingProvider({
          baseURL: process.env.RMEM_OPENAI_BASE_URL || process.env.OPENAI_BASE_URL || undefined,
          apiKey: process.env.RMEM_OPENAI_API_KEY || process.env.OPENAI_API_KEY || undefined,
          model: process.env.RMEM_OPENAI_MODEL || process.env.OPENAI_MODEL || undefined,
          dimensions: primary.dimensions,
        })
      : fallbackEnv === '1' || fallbackEnv === 'hash'
        ? true
        : undefined;
  return new RMemory({
    dbPath: resolved.dbPath ?? 'r-memory.db',
    collectionName: resolved.collectionName ?? 'memories',
    embeddingProvider: primary,
    embeddingFallback,
    privacy:
      fileConfig.privacyMode === 'mask' || fileConfig.privacyMode === 'strict' || fileConfig.privacyMode === 'off'
        ? fileConfig.privacyMode
        : undefined,
    recall:
      fileConfig.recallSalienceWeight !== undefined || fileConfig.recallRecencyWeight !== undefined
        ? { salienceWeight: fileConfig.recallSalienceWeight, recencyWeight: fileConfig.recallRecencyWeight }
        : undefined,
    annQuantization:
      process.env.RMEM_ANN_QUANTIZATION === 'f16' || process.env.RMEM_ANN_QUANTIZATION === 'b1' || process.env.RMEM_ANN_QUANTIZATION === 'i8'
        ? process.env.RMEM_ANN_QUANTIZATION
        : undefined,
    ann: resolved.ann,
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
  const known = ['fusion', 'vector', 'fts5', 'hybrid', 'graph', 'auto'];
  if (!known.includes(value)) throw new Error(`Invalid strategy '${value}'. Valid values: ${known.join(', ')}`);
  return value as RecallStrategy;
}

export { LocalTextEmbeddingProvider, LocalSiglipEmbeddingProvider, OpenAIEmbeddingProvider };
