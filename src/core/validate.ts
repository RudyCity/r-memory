/**
 * Input validation shared by the engine facade and the extracted recall
 * pipeline. Error shapes are part of the public contract (TypeError for
 * shape violations, RangeError for out-of-range values).
 */

import type { AuthorType, MemoryType, SourceType } from './types.js';
import { inferStoredMemoryType, isMemoryType } from './scoring.js';

export const MAX_LIMIT = 10000;
export const MAX_CONTENT_CHARS = 100_000;
export const MAX_TAGS = 20;
export const MAX_TAG_CHARS = 50;
export const MAX_AUTHOR_CHARS = 128;

export const SOURCE_TYPES: readonly SourceType[] = ['user', 'url', 'file', 'import', 'derived', 'system', 'unknown'];

export function assertLimit(limit: number): void {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > MAX_LIMIT) {
    throw new RangeError(`limit must be an integer between 1 and ${MAX_LIMIT}`);
  }
}

export function validateContent(content: unknown): string {
  if (typeof content !== 'string' || content.trim().length === 0) {
    throw new TypeError('Memory content must be a non-empty string');
  }
  if (content.length > MAX_CONTENT_CHARS) {
    throw new RangeError(`content must be at most ${MAX_CONTENT_CHARS} characters`);
  }
  return content;
}

export function validateTags(tags: unknown): string[] {
  if (tags === undefined || tags === null) return [];
  if (!Array.isArray(tags)) throw new TypeError('tags must be an array of strings');
  if (tags.length > MAX_TAGS) throw new RangeError(`at most ${MAX_TAGS} tags are allowed`);
  const cleaned: string[] = [];
  for (const tag of tags) {
    if (typeof tag !== 'string') throw new TypeError('tags must be strings');
    const trimmed = tag.trim();
    if (trimmed.length === 0) continue;
    if (trimmed.length > MAX_TAG_CHARS) throw new RangeError(`tags must be at most ${MAX_TAG_CHARS} characters`);
    if (!cleaned.includes(trimmed)) cleaned.push(trimmed);
  }
  return cleaned;
}

export function validateImportance(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new RangeError('importance must be a finite number between 0 and 1');
  }
  return value;
}

export function validateAuthor(author: unknown): string {
  if (typeof author !== 'string' || author.trim().length === 0) {
    throw new TypeError('author must not be empty');
  }
  const trimmed = author.trim();
  if (trimmed.length > MAX_AUTHOR_CHARS) throw new RangeError(`author is longer than ${MAX_AUTHOR_CHARS} characters`);
  if (/[\u0000-\u001f\u007f]/.test(trimmed)) throw new TypeError('author must not contain control characters');
  return trimmed;
}

export function validateRoomSlug(slug: unknown): string {
  if (typeof slug !== 'string') throw new TypeError('room slug must be a string');
  const normalized = slug.trim().toLowerCase();
  // Optional `category:title` form (category: a-z0-9-, title: slug body).
  if (/^[a-z0-9][a-z0-9-]{0,31}:[a-z0-9][a-z0-9._-]{0,62}$/.test(normalized) && normalized.length <= 64) {
    return normalized;
  }
  if (!/^[a-z0-9][a-z0-9._-]{0,63}$/.test(normalized)) {
    throw new TypeError('Invalid room slug: use up to 64 chars of a-z, 0-9, dot, underscore or hyphen, starting alphanumeric (optionally category:title)');
  }
  return normalized;
}

export function resolveMemoryType(explicit: unknown, content: string): MemoryType {
  if (explicit === undefined || explicit === null) return inferStoredMemoryType(content);
  if (!isMemoryType(explicit)) {
    throw new TypeError(
      `Invalid memory type '${String(explicit)}'. Valid values: fact, procedure, preference, decision, context, note, insight, reference, event`,
    );
  }
  return explicit;
}

export function validateSourceType(value: unknown, fallback: SourceType): SourceType {
  if (value === undefined || value === null) return fallback;
  if (!(SOURCE_TYPES as readonly string[]).includes(value as string)) {
    throw new TypeError(`Invalid source type '${String(value)}'. Valid values: ${SOURCE_TYPES.join(', ')}`);
  }
  return value as SourceType;
}

export function validateAuthorType(value: unknown, fallback: AuthorType): AuthorType {
  if (value === undefined || value === null) return fallback;
  if (value !== 'human' && value !== 'agent') {
    throw new TypeError(`Invalid author type '${String(value)}'. Valid values: human, agent`);
  }
  return value;
}

export function validateEpochMs(value: unknown, name: string): number | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== 'number' || !Number.isFinite(value)) throw new RangeError(`${name} must be a finite epoch-ms number`);
  return value;
}
