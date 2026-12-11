/**
 * r-memory - long-term memory for AI agents.
 *
 * One engine (`RMemory`) over a single SQLite store: typed memories with
 * tags, rooms with author attribution, a relationship graph, a document
 * engine, and hybrid vector + full-text recall fused into one ranking.
 * Embeddings run locally (EmbeddingGemma by default) or through any
 * OpenAI-compatible endpoint - no API key required for local use.
 */

export { RMemory } from './core/engine.js';
export { SecretDetectedError, RejectedValueError } from './errors.js';

export {
  LocalTextEmbeddingProvider,
  LocalSiglipEmbeddingProvider,
} from './embeddings/local.js';
export { OpenAIEmbeddingProvider } from './embeddings/openai.js';
export type { OpenAIEmbeddingConfig } from './embeddings/openai.js';

export {
  extractTextFromPDF,
  extractTextFromDocx,
  extractTextFromXlsx,
  extractTextFromBuffer,
  chunkText,
  chunkTextParentChild,
} from './core/documents.js';
export type { ParentChildChunks, DocumentTextType } from './core/documents.js';

export type {
  AuthorType,
  ConsolidateOptions,
  ConsolidateResult,
  DocumentChunk,
  DocumentIngestOptions,
  DocumentRecord,
  DocumentSearchResult,
  DreamPhaseResult,
  DreamReport,
  EdgeRelation,
  EmbeddingProvider,
  ExportEntry,
  ForgetOptions,
  FullExport,
  ImportResult,
  ListOptions,
  ListOrder,
  LocalEmbeddingConfig,
  Memory,
  MemoryEdge,
  MemoryInsert,
  MemoryType,
  OrphanInfo,
  OrphanOptions,
  PrivacyConfig,
  PrivacyMode,
  PruneOptions,
  PruneResult,
  QueryResult,
  RecallOptions,
  RecallResult,
  RecallSettings,
  RecallStrategy,
  RememberInput,
  RMemoryConfig,
  Room,
  SearchOptions,
  SourceType,
  StoreStats,
  TimelineEvent,
  Tombstone,
  UpdateInput,
} from './core/types.js';
