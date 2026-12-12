/**
 * Export/import operations extracted from the engine: JSONL memory
 * round-trips and the full structural bundle (memories, rooms, edges,
 * documents; vectors are rebuilt on import). `RMemory` delegates here.
 */

import type {
  EmbeddingProvider,
  ExportEntry,
  FullExport,
  FullImportResult,
  ImportJsonlOptions,
  ImportResult,
  PrivacyMode,
  Room,
} from './types.js';
import type { ChunkInsert, SQLiteStore } from './store.js';
import type { EngineDeps } from './maintenance.js';
import { contentValueHash } from './store-support.js';
import { isMemoryType } from './scoring.js';
import { RejectedValueError, SecretDetectedError } from '../errors.js';
import { detectSecretKinds, maskSecrets } from './privacy.js';

/** Engine deps plus room creation, needed by full-bundle import. */
export interface PortabilityDeps extends EngineDeps {
  createRoom: (slug: string, title?: string, description?: string | null) => Room;
  provider: EmbeddingProvider;
  store: SQLiteStore;
  privacyMode: PrivacyMode;
}

function applyPrivacyToImportedText(text: string, mode: PrivacyMode): { text: string; masked: boolean } {
  if (mode === 'off') return { text, masked: false };
  const kinds = detectSecretKinds(text);
  if (kinds.length === 0) return { text, masked: false };
  if (mode === 'strict') throw new SecretDetectedError(kinds);
  return { text: maskSecrets(text).text, masked: true };
}


  /** JSONL export of active memories (re-embedded on import unless vectors are included). */
  export function exportMemoriesJSONL(deps: PortabilityDeps, options: { withEmbeddings?: boolean } = {}): string {
    const entries = deps.store.exportRows({ withEmbeddings: options.withEmbeddings === true });
    if (entries.length === 0) return '';
    return entries.map((entry) => JSON.stringify(entry)).join('\n') + '\n';
  }

  /**
   * Streaming JSONL export: yields one line per entry from a batched
   * keyset scan, so peak memory stays bounded by `batchSize` instead of
   * the whole active set. This is the scalable export path; the string
   * form above remains for compatibility.
   */
  export async function* exportMemoriesJSONLStream(
    deps: PortabilityDeps,
    options: { withEmbeddings?: boolean; batchSize?: number } = {},
  ): AsyncGenerator<string> {
    for (const entry of deps.store.iterateExportEntries({
      withEmbeddings: options.withEmbeddings === true,
      batchSize: options.batchSize ?? 500,
    })) {
      yield JSON.stringify(entry) + '\n';
    }
  }

  /**
   * Imports JSONL rows produced by `exportJSONL`. Tombstoned values,
   * verbatim duplicates, and (in strict mode) secret rows are skipped and
   * counted separately; malformed lines are collected in `errors`.
   */
  export async function importMemoriesJSONL(
    deps: PortabilityDeps,
    text: string,
    options: ImportJsonlOptions = {},
  ): Promise<ImportResult> {
    const result: ImportResult = { imported: 0, skippedDuplicates: 0, skippedTombstoned: 0, skippedSecrets: 0, skippedDeprecated: 0, errors: [] };
    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      await importJSONLLine(deps, lines[i], i + 1, result, options);
    }
    return result;
  }

  /**
   * Streaming JSONL import: consumes lines from any sync/async iterable
   * (file stream, HTTP body) without materializing the whole text.
   * Per-line accounting is identical to `importMemoriesJSONL`.
   */
  export async function importMemoriesJSONLStream(
    deps: PortabilityDeps,
    lines: Iterable<string> | AsyncIterable<string>,
    options: ImportJsonlOptions = {},
  ): Promise<ImportResult> {
    const result: ImportResult = { imported: 0, skippedDuplicates: 0, skippedTombstoned: 0, skippedSecrets: 0, skippedDeprecated: 0, errors: [] };
    let lineNo = 0;
    for await (const raw of lines) {
      lineNo++;
      await importJSONLLine(deps, raw, lineNo, result, options);
    }
    return result;
  }

  async function importJSONLLine(
    deps: PortabilityDeps,
    rawLine: string,
    lineNo: number,
    result: ImportResult,
    options: ImportJsonlOptions = {},
  ): Promise<void> {
      const deferEmbed = options.deferEmbed === true;
      const line = rawLine.trim();
      if (!line) return;
      let entry: Partial<ExportEntry>;
      try {
        entry = JSON.parse(line) as Partial<ExportEntry>;
      } catch {
        result.errors.push(`line ${lineNo}: invalid JSON`);
        return;
      }
      if (typeof entry.content !== 'string' || entry.content.trim().length === 0) {
        result.errors.push(`line ${lineNo}: missing content`);
        return;
      }
      const content = entry.content;
      if (deps.store.hasTombstone(contentValueHash(content))) {
        result.skippedTombstoned++;
        return;
      }
      if (options.skipDeprecatedCopies === true) {
        const byId = typeof entry.id === 'string' && entry.id ? deps.store.getMemory(entry.id) : null;
        if ((byId && byId.deprecatedAt !== null) || deps.store.findDeprecatedIdByContentHash(contentValueHash(content))) {
          result.skippedDeprecated++;
          return;
        }
      }
      if (typeof entry.id === 'string' && entry.id && deps.store.getMemory(entry.id)) {
        result.skippedDuplicates++;
        return;
      }
      if (!entry.id && deps.store.findIdByContentHash(contentValueHash(content))) {
        result.skippedDuplicates++;
        return;
      }
      const embedding =
        Array.isArray(entry.embedding) &&
        entry.embedding.length === deps.provider.dimensions &&
        entry.embedding.every((v) => typeof v === 'number' && Number.isFinite(v))
          ? entry.embedding
          : undefined;
      try {
        await deps.remember({
          id: typeof entry.id === 'string' && entry.id ? entry.id : undefined,
          content,
          embedding,
          tags: Array.isArray(entry.tags) ? entry.tags.filter((t): t is string => typeof t === 'string') : undefined,
          metadata: entry.metadata ?? {},
          memoryType: entry.memoryType && isMemoryType(entry.memoryType) ? entry.memoryType : undefined,
          importance: typeof entry.importance === 'number' ? entry.importance : undefined,
          pinned: entry.pinned === true,
          author: entry.author ?? undefined,
          authorType: entry.authorType,
          source: entry.source ?? undefined,
          sourceType: entry.sourceType,
          slug: entry.slug ?? undefined,
          room: entry.room ?? undefined,
          validFrom: entry.validFrom ?? null,
          validUntil: entry.validUntil ?? null,
          entities: Array.isArray(entry.entities)
            ? entry.entities.filter((e): e is string => typeof e === 'string')
            : undefined,
          category: typeof entry.category === 'string' ? entry.category : undefined,
          deferEmbed: deferEmbed && embedding === undefined,
          createdAt: typeof entry.createdAt === 'number' ? entry.createdAt : undefined,
          // Imports skip per-row neighbour scans (O(corpus) each); rebuild
          // links afterwards with autoLinkSimilar() when wanted.
          autoLink: false,
        });
        result.imported++;
      } catch (error) {
        if (error instanceof SecretDetectedError) result.skippedSecrets++;
        else if (error instanceof RejectedValueError) result.skippedTombstoned++;
        else result.errors.push(`line ${lineNo}: ${error instanceof Error ? error.message : String(error)}`);
      }
  }

  /** Structural bundle: memories + rooms + edges + documents (vectors rebuilt on import). */
  export function buildFullExport(deps: PortabilityDeps): FullExport {
    const documents = deps.store.listDocuments(1_000_000, 0).map((record) => ({
      record: { ...record, chunkCount: undefined },
      chunks: deps.store.listDocumentChunks(record.id).map((chunk) => ({
        id: chunk.id,
        documentId: chunk.documentId,
        chunkIndex: chunk.chunkIndex,
        heading: chunk.heading,
        content: chunk.content,
        charStart: chunk.charStart,
        charEnd: chunk.charEnd,
        isParent: chunk.isParent,
        parentId: chunk.parentId,
      })),
    }));
    return {
      version: 4,
      exportedAt: Date.now(),
      memories: deps.store.exportRows(),
      rooms: deps.store.listRooms().map((room) => ({ slug: room.slug, title: room.title, description: room.description })),
      edges: deps.store.listAllEdges(1_000_000),
      documents,
      tombstones: deps.store.listTombstones(),
      timeline: deps.store.listAllTimeline(1_000_000),
      observations: deps.store.listObservations(undefined, 1_000_000),
      skills: deps.store.listSkillRecords(),
    };
  }

  /** Restores a bundle produced by `exportAll()` into this store (v3 and v4 bundles accepted). */
  export async function applyFullImport(deps: PortabilityDeps, bundle: FullExport): Promise<FullImportResult> {
    if (!bundle || (bundle.version !== 3 && bundle.version !== 4)) throw new TypeError('Unsupported export bundle version (expected 3 or 4)');
    const result = await importMemoriesJSONL(deps, (bundle.memories ?? []).map((entry) => JSON.stringify(entry)).join('\n'));

    let rooms = 0;
    for (const room of bundle.rooms ?? []) {
      deps.createRoom(room.slug, room.title, room.description ?? null);
      rooms++;
    }

    let documents = 0;
    for (const doc of bundle.documents ?? []) {
      const processedChunks = doc.chunks.map((chunk) => {
        const processed = applyPrivacyToImportedText(chunk.content, deps.privacyMode);
        const normalized = processed.text.replace(/\r\n?/g, '\n');
        return { chunk, content: normalized, masked: processed.masked || normalized !== processed.text };
      });
      const searchable = processedChunks.filter((c) => !c.chunk.isParent);
      const embeddings = searchable.length > 0 ? await deps.provider.embedTexts(searchable.map((c) => c.content), 'passage') : [];
      let embeddingIndex = 0;
      const chunks: ChunkInsert[] = processedChunks.map(({ chunk, content, masked }) => ({
        id: chunk.id,
        chunkIndex: chunk.chunkIndex,
        heading: chunk.heading,
        content,
        charStart: masked ? null : chunk.charStart ?? null,
        charEnd: masked ? null : chunk.charEnd ?? null,
        embedding: chunk.isParent ? null : embeddings[embeddingIndex++],
        isParent: chunk.isParent,
        parentId: chunk.parentId,
      }));
      const processedRaw = applyPrivacyToImportedText(doc.record.content, deps.privacyMode);
      const processedContent = { text: processedRaw.text.replace(/\r\n?/g, '\n'), masked: processedRaw.masked };
      deps.store.insertDocumentWithChunks(
        {
          id: doc.record.id,
          title: doc.record.title,
          content: processedContent.text,
          metadata: doc.record.metadata,
          contentType: doc.record.contentType,
          parentId: doc.record.parentId ?? null,
          sortOrder: doc.record.sortOrder ?? 0,
          createdAt: doc.record.createdAt,
          updatedAt: doc.record.updatedAt,
        },
        chunks,
      );
      documents++;
    }

    let edges = 0;
    for (const edge of bundle.edges ?? []) {
      if (deps.store.getMemory(edge.sourceId) && deps.store.getMemory(edge.targetId)) {
        deps.store.addEdge(edge.sourceId, edge.targetId, edge.relation);
        edges++;
      }
    }

    let tombstones = 0;
    for (const tombstone of bundle.tombstones ?? []) {
      deps.store.insertTombstoneRow(tombstone);
      tombstones++;
    }

    let timeline = 0;
    for (const event of [...(bundle.timeline ?? [])].sort((a, b) => a.id - b.id)) {
      deps.store.insertTimelineRow(event.memoryId, event.type, event.metadata, event.createdAt, event.chainHash ?? null);
      timeline++;
    }

    let observations = 0;
    for (const observation of bundle.observations ?? []) {
      deps.store.insertObservationRow({
        id: observation.id,
        sessionId: observation.sessionId,
        role: observation.role,
        content: observation.content,
        contentHash: contentValueHash(`${observation.sessionId}\u0000${observation.content}`),
        source: observation.source,
        redactedKinds: observation.redactedKinds ?? [],
        capturedAt: observation.capturedAt,
        status: observation.status,
        attempts: observation.attempts,
        claimedAt: observation.claimedAt ?? null,
        finishedAt: observation.finishedAt ?? null,
        memoryIds: observation.memoryIds ?? [],
        error: observation.error ?? null,
      });
      observations++;
    }

    let skills = 0;
    for (const skill of bundle.skills ?? []) {
      deps.store.upsertSkill(skill);
      skills++;
    }

    return { ...result, rooms, edges, documents, tombstones, timeline, observations, skills };
  }

  // ---------------------------------------------------------------------- cache

