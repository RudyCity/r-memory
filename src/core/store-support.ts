/**
 * Shared low-level helpers for the SQLite store modules: identifier and
 * filter-value validation, vector encode/decode, FTS match building, and
 * the normalized-content hashing used for dedup and tombstones.
 */

import { createHash } from 'node:crypto';
import type { SqlParam } from '../database/driver.js';

/** Normalized value form used for verbatim dedup and tombstone hashing. */
export function normalizeContentValue(content: string): string {
  return content.trim().toLowerCase().replace(/\s+/g, ' ');
}

/** SHA-256 of the normalized content - the dedup/tombstone key. */
export function contentValueHash(content: string): string {
  return createHash('sha256').update(normalizeContentValue(content)).digest('hex');
}

/** Restrict collection and JSON-filter identifiers before assembling SQLite statements. */
export function validateIdentifier(value: string, kind: string): string {
  if (typeof value !== 'string' || !/^[A-Za-z_][A-Za-z0-9_]{0,127}$/.test(value)) {
    throw new TypeError('Invalid ' + kind + ': only letters, digits and underscores are allowed');
  }
  return value;
}

function metadataJsonPath(key: string): string {
  return '$.' + validateIdentifier(key, 'metadata filter key');
}

export function decodeVector(value: Uint8Array | ArrayBuffer): Float32Array {
  const bytes = value instanceof ArrayBuffer ? new Uint8Array(value) : value;
  if (bytes.byteLength % 4 !== 0) throw new Error('Invalid SQLite embedding byte length');
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new Float32Array(copy.buffer);
}

export function encodeVector(embedding: number[]): Uint8Array {
  return new Uint8Array(new Float32Array(embedding).buffer);
}

export function toRowid(value: number | bigint): bigint {
  return BigInt(value);
}

/** Bind filter values safely; non-scalar values are rejected instead of coerced. */
export function sqlValue(value: unknown): SqlParam {
  switch (typeof value) {
    case 'string':
    case 'number':
    case 'bigint':
      return value;
    case 'boolean':
      return value ? 1 : 0;
    case 'object':
      if (value === null) return null;
      break;
  }
  throw new TypeError('Metadata filter values must be string, number, boolean or null');
}

export function buildFilter(
  filter: Record<string, unknown> | undefined,
  alias: string,
): { clauses: string[]; params: SqlParam[] } {
  const clauses: string[] = [];
  const params: SqlParam[] = [];
  if (filter) {
    for (const [key, value] of Object.entries(filter)) {
      clauses.push(`json_extract(${alias}metadata, ?) = ?`);
      params.push(metadataJsonPath(key));
      params.push(sqlValue(value));
    }
  }
  return { clauses, params };
}

export type FtsMatchMode = 'and' | 'or' | 'phrase';

/** Safe FTS5 MATCH expression: word tokens only, quoted (`and` | `or` | `phrase`). */
export function buildFtsMatch(text: string, mode: FtsMatchMode): string | null {
  const tokens = text.match(/[\p{L}\p{N}_]+/gu);
  if (!tokens || tokens.length === 0) return null;
  const quoted = tokens.map((t) => `"${t.replace(/"/g, '""')}"`);
  if (mode === 'phrase') return `"${tokens.join(' ').replace(/"/g, '""')}"`;
  if (mode === 'or') return quoted.slice(0, 10).join(' OR ');
  return quoted.join(' AND ');
}

/** Shared embedding-shape guard for store modules. */
export function assertEmbeddingDimensions(dimensions: number, embedding: number[]): void {
  if (
    !Array.isArray(embedding) ||
    embedding.length !== dimensions ||
    !embedding.every((value) => Number.isFinite(value))
  ) {
    throw new RangeError('Expected a finite embedding of ' + dimensions + ' dimensions');
  }
}
