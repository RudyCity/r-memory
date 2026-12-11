/**
 * Directory batch import: walks a tree and routes each file by
 * extension - documents (`.md`, `.pdf`, `.docx`, `.xlsx`) go through
 * the document engine, `.txt` is sentence-extracted into memories
 * (offline extractor, same as the capture queue), and `.jsonl` goes
 * through the JSONL importer. `asDoc` / `asMemory` override routing;
 * `deferEmbed` stores memories without embeddings for later
 * `embedPending()` filling; `dryRun` classifies without writing.
 */

import { readdir, readFile, stat } from 'node:fs/promises';
import { basename, extname, join, relative } from 'node:path';
import type {
  DocumentIngestOptions,
  ImportDirectoryOptions,
  ImportDirectoryResult,
  ImportResult,
  RememberInput,
} from './types.js';
import { offlineExtract } from './capture.js';

/** The engine surface batch import needs (structural, satisfied by RMemory). */
export interface BatchImportTarget {
  addDocument(options: DocumentIngestOptions): Promise<string[]>;
  remember(input: RememberInput): Promise<string>;
  importJSONL(text: string, options?: { deferEmbed?: boolean }): Promise<ImportResult>;
}

type Route = 'document' | 'memories' | 'skip';

const DOCUMENT_TYPES: Record<string, DocumentIngestOptions['type']> = {
  '.md': 'txt',
  '.markdown': 'txt',
  '.pdf': 'pdf',
  '.docx': 'docx',
  '.xlsx': 'xlsx',
};

function routeFor(path: string, options: ImportDirectoryOptions): Route {
  const ext = extname(path).toLowerCase();
  if (options.asDoc === true) return 'document';
  if (options.asMemory === true) {
    // Binary documents cannot be sentence-extracted without the parsers;
    // they stay documents even under asMemory.
    return DOCUMENT_TYPES[ext] === undefined || ext === '.md' || ext === '.markdown' ? 'memories' : 'document';
  }
  if (DOCUMENT_TYPES[ext] !== undefined) return 'document';
  if (ext === '.txt' || ext === '.jsonl') return 'memories';
  return 'skip';
}

async function walk(dir: string, recursive: boolean, out: string[]): Promise<void> {
  const entries = await readdir(dir, { withFileTypes: true });
  entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  for (const entry of entries) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      if (recursive) await walk(full, recursive, out);
    } else if (entry.isFile()) {
      out.push(full);
    }
  }
}

export async function importDirectoryOf(
  mem: BatchImportTarget,
  dirPath: string,
  options: ImportDirectoryOptions = {},
): Promise<ImportDirectoryResult> {
  const info = await stat(dirPath).catch((error: unknown) => {
    throw new Error(`Import directory not found: ${dirPath}`, { cause: error });
  });
  if (!info.isDirectory()) throw new TypeError(`Import path is not a directory: ${dirPath}`);

  const files: string[] = [];
  await walk(dirPath, options.recursive !== false, files);

  const result: ImportDirectoryResult = {
    documents: 0,
    memoryFiles: 0,
    memoriesCreated: 0,
    deferredEmbeddings: 0,
    skipped: 0,
    errors: [],
    planned: [],
  };

  for (const file of files) {
    const rel = relative(dirPath, file);
    const route = routeFor(file, options);
    result.planned.push({ path: rel, kind: route });
    if (route === 'skip') {
      result.skipped++;
      continue;
    }
    if (options.dryRun === true) {
      if (route === 'document') result.documents++;
      else result.memoryFiles++;
      continue;
    }
    try {
      const ext = extname(file).toLowerCase();
      if (route === 'document') {
        const type = DOCUMENT_TYPES[ext] ?? 'txt';
        await mem.addDocument({ pathOrBuffer: file, type, title: basename(file) });
        result.documents++;
      } else if (ext === '.jsonl' || options.asMemory === true && ext === '.jsonl') {
        const text = await readFile(file, 'utf8');
        const imported = await mem.importJSONL(text, { deferEmbed: options.deferEmbed === true });
        result.memoryFiles++;
        result.memoriesCreated += imported.imported;
        if (options.deferEmbed === true) result.deferredEmbeddings += imported.imported;
        for (const message of imported.errors) {
          result.errors.push({ path: rel, message });
        }
      } else {
        // .txt (and .md forced to memories): offline sentence extraction.
        const text = await readFile(file, 'utf8');
        const sentences = offlineExtract(text);
        result.memoryFiles++;
        for (const sentence of sentences) {
          await mem.remember({
            content: sentence,
            source: `file:${rel}`,
            sourceType: 'file',
            room: options.room,
            author: options.author,
            deferEmbed: options.deferEmbed === true,
            autoLink: false,
            metadata: { importPath: rel },
          });
          result.memoriesCreated++;
          if (options.deferEmbed === true) result.deferredEmbeddings++;
        }
      }
    } catch (error) {
      result.errors.push({ path: rel, message: error instanceof Error ? error.message : String(error) });
    }
  }
  return result;
}
