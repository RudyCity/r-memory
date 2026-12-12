/**
 * Shared sync primitives: the engine surface the sync layer needs and a
 * deterministic serializer used for state comparison.
 */

import type { SQLiteStore } from './store.js';
import type { EmbeddingProvider, ForgetOptions, Memory, RememberInput, UpdateInput } from './types.js';

/** Engine surface the sync layer needs (satisfied by the `RMemory` facade). */
export interface SyncDeps {
  store: SQLiteStore;
  provider: EmbeddingProvider;
  remember: (input: RememberInput) => Promise<string>;
  update: (id: string, patch: UpdateInput) => Promise<Memory | null>;
  forget: (id: string, options?: ForgetOptions) => boolean;
  restore: (id: string) => boolean;
}

/** Serializes a value with sorted object keys so equal states hash equally. */
export function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const entries = Object.entries(value as Record<string, unknown>).sort(([a], [b]) => (a < b ? -1 : 1));
  return `{${entries.map(([key, v]) => `${JSON.stringify(key)}:${stableStringify(v)}`).join(',')}}`;
}
