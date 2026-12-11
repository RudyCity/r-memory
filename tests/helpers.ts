import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { RMemory } from '../src/index.js';
import type { EmbeddingProvider, RMemoryConfig } from '../src/index.js';

/** Deterministic bag-of-words hashing embedder (no model download needed). */
export function hashEmbed(text: string, dimensions: number): number[] {
  const vector = new Array<number>(dimensions).fill(0);
  for (const token of text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []) {
    let hash = 0;
    for (const ch of token) hash = (hash * 31 + (ch.codePointAt(0) ?? 0)) >>> 0;
    vector[hash % dimensions] += 1;
  }
  const magnitude = Math.sqrt(vector.reduce((sum, x) => sum + x * x, 0)) || 1;
  return vector.map((x) => x / magnitude);
}

export function hashProvider(dimensions = 32): EmbeddingProvider {
  return {
    dimensions,
    embedText: async (text: string) => hashEmbed(text, dimensions),
    embedTexts: async (texts: string[]) => texts.map((t) => hashEmbed(t, dimensions)),
    embedImage: async () => hashEmbed('image', dimensions),
  };
}

/** Provider whose text embedding is always a fixed query vector (ranking tests). */
export function fixedQueryProvider(queryVector: number[]): EmbeddingProvider {
  return {
    dimensions: queryVector.length,
    embedText: async () => [...queryVector],
    embedTexts: async (texts: string[]) => texts.map(() => [...queryVector]),
    embedImage: async () => [...queryVector],
  };
}

export interface TestEngine {
  mem: RMemory;
  dir: string;
  dbPath: string;
  cleanup: () => void;
}

export function makeEngine(config?: Partial<RMemoryConfig> & { provider?: EmbeddingProvider }): TestEngine {
  const dir = mkdtempSync(join(tmpdir(), 'rmemory-test-'));
  const dbPath = join(dir, 'test.db');
  const { provider, ...rest } = config ?? {};
  const mem = new RMemory({
    dbPath,
    embeddingProvider: provider ?? hashProvider(),
    ...rest,
  });
  return {
    mem,
    dir,
    dbPath,
    cleanup: () => {
      try {
        mem.close();
      } catch {
        /* already closed */
      }
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

export function unitVector(index: number, dimensions: number): number[] {
  const vector = new Array<number>(dimensions).fill(0);
  vector[index] = 1;
  return vector;
}
