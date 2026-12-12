/**
 * Personal skill library: indexes a skill directory (a folder with text
 * files such as SKILL.md) into the document engine under
 * content_type='skill', so skill files are searchable without ever
 * surfacing in ordinary document search (and vice versa).
 *
 * Version identity is a SHA-256 over every indexed file's relative path,
 * byte length, and content, recomputed on each index run.
 */

import { createHash } from 'node:crypto';
import { readdir, readFile, stat } from 'node:fs/promises';
import { basename, join, relative, resolve } from 'node:path';
import type { DocumentSearchResult, EmbeddingProvider, PrivacyMode, SkillDetail, SkillIndexResult, SkillLintIssue, SkillRecord, SkillSimilarityResult } from './types.js';
import { cosineDistance } from './scoring.js';
import type { SQLiteStore } from './store.js';
import { chunkTextDetailed } from './documents.js';
import { capChunkSize, searchDocumentChunks } from './engine-documents.js';
import { detectSecretKinds, maskSecrets } from './privacy.js';
import { SecretDetectedError } from '../errors.js';

export interface SkillDeps {
  store: SQLiteStore;
  provider: EmbeddingProvider;
  privacyMode: PrivacyMode;
}

function applyPrivacy(content: string, mode: PrivacyMode): { content: string; kinds: string[] } {
  if (mode === 'off') return { content, kinds: [] };
  const kinds = detectSecretKinds(content);
  if (kinds.length === 0) return { content, kinds: [] };
  if (mode === 'strict') throw new SecretDetectedError(kinds);
  const masked = maskSecrets(content);
  return { content: masked.text, kinds: masked.kinds };
}

const TEXT_EXTENSIONS = new Set([
  '.md', '.txt', '.mdx', '.rst', '.json', '.yaml', '.yml', '.toml', '.ts', '.tsx', '.js', '.jsx', '.mts', '.mjs',
  '.py', '.rb', '.go', '.rs', '.sh', '.ps1', '.html', '.css', '.csv', '.xml',
]);
const MAX_FILE_BYTES = 256 * 1024;
const SKIP_DIRS = new Set(['node_modules', '.git', '.cache', 'dist', 'build']);

export function skillSlugFromName(name: string): string {
  const slug = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return slug || 'skill';
}

async function collectFiles(root: string, dir: string, out: string[]): Promise<void> {
  const entries = await readdir(dir, { withFileTypes: true });
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (entry.isDirectory()) {
      if (SKIP_DIRS.has(entry.name) || entry.name.startsWith('.')) continue;
      await collectFiles(root, join(dir, entry.name), out);
    } else if (entry.isFile()) {
      const ext = entry.name.slice(entry.name.lastIndexOf('.')).toLowerCase();
      if (!TEXT_EXTENSIONS.has(ext)) continue;
      out.push(join(dir, entry.name));
    }
  }
}

/**
 * Indexes (or re-indexes) a skill directory. Existing documents under the
 * skill's id prefix are replaced atomically per file; the registry row
 * records the new content hash.
 */
export async function indexSkillDirectoryOf(deps: SkillDeps, dirPath: string): Promise<SkillIndexResult> {
  let info;
  try {
    info = await stat(dirPath);
  } catch (error) {
    throw new Error(`Skill directory not found: ${dirPath}`, { cause: error });
  }
  if (!info.isDirectory()) {
    throw new Error(`Skill path is not a directory: ${dirPath}`);
  }

  const absRoot = resolve(dirPath);
  const slug = skillSlugFromName(basename(absRoot));
  const absoluteFiles: string[] = [];
  await collectFiles(absRoot, absRoot, absoluteFiles);
  absoluteFiles.sort();

  const hash = createHash('sha256');
  const files: Array<{ rel: string; content: string; bytes: number; redactedKinds: string[] }> = [];
  let totalBytes = 0;
  for (const absPath of absoluteFiles) {
    const fileStat = await stat(absPath);
    if (fileStat.size > MAX_FILE_BYTES) continue;
    const rawContent = await readFile(absPath, 'utf8');
    const { content, kinds: redactedKinds } = applyPrivacy(rawContent, deps.privacyMode);
    const bytes = Buffer.byteLength(content, 'utf8');
    const rel = relative(absRoot, absPath).split('\\').join('/');
    hash.update(rel);
    hash.update('\u0000');
    hash.update(String(bytes));
    hash.update('\u0000');
    hash.update(content);
    hash.update('\u0000');
    files.push({ rel, content, bytes, redactedKinds });
    totalBytes += bytes;
  }
  const contentHash = `sha256:${hash.digest('hex')}`;

  // Replace previously indexed documents for this skill.
  for (const docId of deps.store.documentIdsWithPrefix(`skill/${slug}/`)) {
    deps.store.deleteDocument(docId);
  }

  const now = Date.now();
  for (const file of files) {
    const docId = `skill/${slug}/${file.rel}`;
    const capped = capChunkSize(deps.provider, 800, 100);
    const detailed = chunkTextDetailed(file.content, capped.chunkSize, capped.chunkOverlap);
    const embeddings = detailed.length > 0 ? await deps.provider.embedTexts(detailed.map((c) => c.text), 'passage') : [];
    deps.store.insertDocumentWithChunks(
      {
        id: docId,
        title: file.rel,
        content: file.content,
        metadata: {
          skill: slug,
          path: file.rel,
          ...(file.redactedKinds.length > 0 ? { redacted: { kinds: file.redactedKinds } } : {}),
        },
        contentType: 'skill',
        createdAt: now,
        updatedAt: now,
      },
      detailed.map((chunk, i) => ({
        id: `${docId}-chunk-${i}`,
        chunkIndex: i,
        heading: chunk.heading,
        content: chunk.text,
        charStart: chunk.start,
        charEnd: chunk.end,
        embedding: embeddings[i],
        isParent: false,
        parentId: null,
      })),
    );
  }

  const existing = deps.store.getSkillRecord(slug);
  deps.store.upsertSkill({
    slug,
    name: basename(absRoot),
    sourcePath: absRoot,
    contentHash,
    fileCount: files.length,
    totalBytes,
    usageCount: existing?.usageCount ?? 0,
    approved: existing?.approved ?? false,
    indexedAt: existing?.indexedAt ?? now,
    updatedAt: now,
  });

  deps.store.appendSkillLedger(slug, 'indexed', { fileCount: files.length, totalBytes, contentHash });

  return { slug, fileCount: files.length, totalBytes, contentHash, files: files.map((f) => f.rel) };
}

/** Structural lint over indexed skill files (entry point, empties, size, redactions, duplicates). */
export function lintSkillsOf(store: SQLiteStore, slugInput?: string): SkillLintIssue[] {
  const records = slugInput
    ? [store.getSkillRecord(skillSlugFromName(slugInput))].filter((r): r is SkillRecord => r !== null)
    : store.listSkillRecords();
  const issues: SkillLintIssue[] = [];
  for (const skill of records) {
    const files = store
      .documentIdsWithPrefix(`skill/${skill.slug}/`)
      .map((id) => store.getDocument(id))
      .filter((doc): doc is NonNullable<typeof doc> => doc !== null);
    if (!files.some((f) => basename(f.title).toLowerCase() === 'skill.md')) {
      issues.push({ slug: skill.slug, kind: 'missing-entry', path: null, message: 'no SKILL.md entry file indexed' });
    }
    const seenContent = new Map<string, string>();
    for (const file of files) {
      const path = typeof file.metadata.path === 'string' ? file.metadata.path : file.title;
      if (file.content.trim().length === 0) {
        issues.push({ slug: skill.slug, kind: 'empty-file', path, message: 'file is empty' });
      }
      if (file.content.length > 200_000) {
        issues.push({ slug: skill.slug, kind: 'large-file', path, message: `file exceeds 200k chars (${file.content.length})` });
      }
      if (file.metadata.redacted !== undefined) {
        issues.push({ slug: skill.slug, kind: 'secret-redacted', path, message: 'secrets were masked at index time; review redacted kinds in metadata' });
      }
      const hash = createHash('sha256').update(file.content).digest('hex');
      const prior = seenContent.get(hash);
      if (prior !== undefined && prior !== path) {
        issues.push({ slug: skill.slug, kind: 'duplicate-content', path, message: `identical content to ${prior}` });
      } else {
        seenContent.set(hash, path);
      }
    }
  }
  return issues;
}

/** Skills most similar to a slug (by mean chunk vector) or to free text. */
export async function similarSkillsOf(
  deps: SkillDeps,
  target: string,
  options: { limit?: number; threshold?: number } = {},
): Promise<SkillSimilarityResult[]> {
  const means = deps.store.skillMeanVectors();
  if (means.length === 0) return [];
  const targetSlug = skillSlugFromName(target);
  const bySlug = new Map(means.map((m) => [m.slug, m.vector] as const));
  let targetVector = bySlug.get(targetSlug);
  const exclude = targetVector !== undefined ? targetSlug : null;
  if (targetVector === undefined) {
    targetVector = await deps.provider.embedText(target, 'query');
  }
  const threshold = options.threshold ?? 0;
  const limit = Math.max(1, Math.min(100, Math.floor(options.limit ?? 5) || 5));
  return means
    .filter((m) => m.slug !== exclude)
    .map((m) => ({
      slug: m.slug,
      name: deps.store.getSkillRecord(m.slug)?.name ?? m.slug,
      similarity: 1 - cosineDistance(targetVector as number[], m.vector),
    }))
    .filter((r) => r.similarity >= threshold)
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, limit);
}

export function listSkillsOf(store: SQLiteStore): SkillRecord[] {
  return store.listSkillRecords();
}

export function getSkillOf(store: SQLiteStore, slugInput: string): SkillDetail | null {
  const slug = skillSlugFromName(slugInput);
  const skill = store.getSkillRecord(slug);
  if (!skill) return null;
  const files = store
    .documentIdsWithPrefix(`skill/${slug}/`)
    .map((id) => store.getDocument(id))
    .filter((doc): doc is NonNullable<typeof doc> => doc !== null);
  return { skill, files };
}

/** Semantic + keyword search restricted to indexed skill files. */
export async function searchSkillsOf(deps: SkillDeps, query: string, options: { limit?: number } = {}): Promise<DocumentSearchResult[]> {
  return searchDocumentChunks(deps.store, deps.provider, query, { limit: options.limit, contentType: 'skill' });
}
