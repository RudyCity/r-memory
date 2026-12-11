/**
 * Shared low-level helpers for the SQLite store modules: identifier and
 * filter-value validation, vector encode/decode, FTS match building, and
 * the normalized-content hashing used for dedup and tombstones.
 */

import { createHash } from 'node:crypto';
import type { SqlParam } from '../database/driver.js';
import type { AuthorType, SourceType, TrustTier } from './types.js';

/** Normalized value form used for verbatim dedup and tombstone hashing. */
export function normalizeContentValue(content: string): string {
  return content.trim().toLowerCase().replace(/\s+/g, ' ');
}

/** SHA-256 of the normalized content - the dedup/tombstone key. */
export function contentValueHash(content: string): string {
  return createHash('sha256').update(normalizeContentValue(content)).digest('hex');
}

/**
 * Deterministic provenance trust score in [0, 1] assigned at write time
 * from the declared source and author kind. Pinned memories are treated
 * as high-trust (they are explicitly protected from aging). This is a
 * declaration-based signal, not a verification: it records how much the
 * writer's stated provenance should be weighted during recall.
 */
export function trustScoreFor(sourceType: SourceType, authorType: AuthorType, pinned: boolean): number {
  const base: Record<SourceType, number> = {
    system: 1.0,
    user: 0.85,
    import: 0.75,
    file: 0.65,
    url: 0.55,
    derived: 0.45,
    unknown: 0.35,
  };
  let score = base[sourceType] ?? 0.35;
  if (authorType === 'human') score += 0.05;
  if (pinned) score = Math.max(score, 0.9);
  return Math.min(1, Math.round(score * 10000) / 10000);
}

export function trustTierFor(score: number): TrustTier {
  if (score >= 0.8) return 'high';
  if (score >= 0.5) return 'medium';
  return 'low';
}

/**
 * SHA-256 over the canonical provenance payload of a memory. Tampering
 * with content/author/source columns after write changes the recomputed
 * hash, which `provenance()` reports as a mismatch.
 */
export function sourceHashFor(parts: {
  content: string;
  author: string | null;
  authorType: AuthorType;
  source: string | null;
  sourceType: SourceType;
  createdAt: number;
  memoryType: string;
}): string {
  const canonical = JSON.stringify([
    parts.content,
    parts.author,
    parts.authorType,
    parts.source,
    parts.sourceType,
    parts.createdAt,
    parts.memoryType,
  ]);
  return createHash('sha256').update(canonical).digest('hex');
}

/**
 * One link of the per-memory timeline hash chain:
 * sha256(prevHash | memoryId | type | metadataJson | createdAt).
 * Legacy rows (pre-chain) have a null stored hash and count as ''.
 */
export function timelineChainHash(
  prevHash: string | null,
  memoryId: string,
  type: string,
  metadataJson: string,
  createdAt: number,
): string {
  return createHash('sha256')
    .update(`${prevHash ?? ''}|${memoryId}|${type}|${metadataJson}|${createdAt}`)
    .digest('hex');
}

/** `[[target]]` wikilink references inside memory content (deduplicated, in order). */
export function parseWikilinks(content: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const match of content.matchAll(/\[\[([^\[\]\n]{1,200})\]\]/g)) {
    const target = match[1].trim();
    if (target.length === 0 || seen.has(target)) continue;
    seen.add(target);
    out.push(target);
  }
  return out;
}

/** Slug form used to resolve `[[doc-slug]]` wikilinks against document titles. */
export function slugifyTitle(title: string): string {
  return title
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, '-')
    .replace(/^-+|-+$/g, '');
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
