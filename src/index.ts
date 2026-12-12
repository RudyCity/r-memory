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
export type { ContradictionPair } from './core/maintenance.js';
export { offlineExtract } from './core/capture.js';
export { capChunkSize } from './core/engine-documents.js';
export {
  SYNCED_FIELDS,
  accessSignal,
  cosineDistance,
  hasPolarityDifference,
  jaccard,
  memoryTier,
  mmrOrder,
  parseSyncFieldClocks,
  recomputedImportance,
  salienceScore,
  recencyScore,
  tokenSet,
} from './core/scoring.js';
export type { MemoryTier, SyncedField } from './core/scoring.js';
export {
  MemoryError,
  NotFoundError,
  ReadOnlyError,
  SecretDetectedError,
  RejectedValueError,
  SyncConflictError,
  QuotaExceededError,
  TenantSuspendedError,
  errorCodeOf,
} from './errors.js';
export {
  FileSyncTransport,
  FileSyncWatermarkStore,
  HttpSyncTransport,
  MemorySyncWatermarkStore,
  startSyncScheduler,
  syncConfigFromEnv,
  syncOnce,
  syncPullOnce,
  syncPushOnce,
} from './core/sync.js';
export type {
  EnvSyncConfig,
  HttpSyncTransportOptions,
  SyncDeps,
  SyncOnceResult,
  SyncPullResult,
  SyncPushResult,
  SyncRunOptions,
  SyncSchedulerOptions,
  SyncState,
  SyncTransport,
  SyncWatermarkStore,
} from './core/sync.js';
export { TenantManager, validateTenantSlug } from './core/tenants.js';
export type { TenantManagerConfig, TenantRecord, TenantStats, TenantStatus } from './core/tenants.js';
export {
  RemoteSkillRegistry,
  SkillRegistry,
  compareVersions,
  generateRegistrySigningKey,
  registryKeyId,
  validateRegistryName,
  validateRegistryVersion,
  verifyManifestSignature,
} from './core/registry.js';
export type {
  RegistryFileEntry,
  RegistryInstallOptions,
  RegistryManifest,
  RegistrySearchResult,
  RegistrySignature,
  RemoteSkillRegistryOptions,
} from './core/registry.js';
export type { MemoryErrorCode } from './errors.js';

export {
  LocalTextEmbeddingProvider,
  LocalSiglipEmbeddingProvider,
} from './embeddings/local.js';
export { OpenAIEmbeddingProvider } from './embeddings/openai.js';
export type { OpenAIEmbeddingConfig } from './embeddings/openai.js';
export { CachedEmbeddingProvider } from './embeddings/cached.js';
export { FallbackEmbeddingProvider, HashEmbeddingProvider } from './embeddings/fallback.js';
export type { FallbackEmbeddingOptions } from './embeddings/fallback.js';
export { FakeHashEmbeddingProvider, makeSurfaceProvider, openSurfaceMemory } from './surfaces/provider.js';
export type { CachedEmbeddingOptions } from './embeddings/cached.js';

export {
  extractTextFromPDF,
  extractTextFromDocx,
  extractTextFromXlsx,
  extractTextFromBuffer,
  chunkText,
  chunkTextParentChild,
  chunkTextDetailed,
  chunkTextParentChildDetailed,
  splitMarkdownSections,
} from './core/documents.js';
export type {
  DetailedChunk,
  DetailedParentChildChunks,
  MarkdownSection,
  ParentChildChunks,
  DocumentTextType,
} from './core/documents.js';

export type {
  AgingCleanupResult,
  AgingOptions,
  AgingPreview,
  AuthorType,
  CaptureExtractor,
  CaptureStatus,
  CaptureTurnInput,
  ConsolidateOptions,
  ConsolidateProgress,
  ConsolidateResult,
  DoctorCheck,
  DoctorReport,
  DocumentChunk,
  DocumentIngestOptions,
  DocumentRecord,
  DocumentSearchResult,
  DreamOptions,
  DreamPhaseResult,
  DreamReport,
  EdgeRelation,
  EmbeddingProvider,
  ExportEntry,
  ExtractQueueOptions,
  ExtractQueueResult,
  ForgetOptions,
  FullExport,
  ImportResult,
  LifecycleOptions,
  LifecycleResult,
  ListOptions,
  ListOrder,
  ListPageOptions,
  ListPageResult,
  LocalEmbeddingConfig,
  Memory,
  MemoryEdge,
  MemoryInsert,
  MemoryType,
  Observation,
  ObservationStatus,
  OrphanInfo,
  OrphanOptions,
  PrivacyConfig,
  PrivacyMode,
  PruneOptions,
  PruneResult,
  QueryResult,
  RecallCacheConfig,
  RecallCacheStats,
  RecallExplanation,
  RecallOptions,
  RecallReranker,
  RecallResult,
  RecallSettings,
  RecallStrategy,
  RememberInput,
  RememberManyOptions,
  RepairOptions,
  RepairReport,
  RMemoryConfig,
  Room,
  RoomSummary,
  SearchOptions,
  SkillDetail,
  SkillIndexResult,
  SkillRecord,
  SourceType,
  StoreStats,
  SyncConflictPolicy,
  SyncDelete,
  SyncDelta,
  SyncImportOptions,
  SyncImportResult,
  SyncUpsert,
  TimelineEvent,
  Tombstone,
  UpdateInput,
  VerifyReport,
} from './core/types.js';
