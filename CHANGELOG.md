# Changelog

All notable changes to this project will be documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [3.12.0] - 2026-12-12

Sync, multi-tenancy, skill registry, and a memory-handling pass. Additive only; no schema migration. Design notes: `docs/sync-multi-tenancy-registry.md`.

### Added
* **Delta sync**: `exportDelta({ sinceSeq })` / `importDelta(delta, { onConflict })` / `syncWatermark()` over the timeline change log. Idempotent application (content-hash short-circuit), soft-deletes travel as upserts, hard-deletes as markers, conflict policies `newer-wins` (default) / `incoming-wins` / `local-wins` / `error` (`SyncConflictError`). Store gains `listTimelineSince` / `maxTimelineSeq`. CLI `sync watermark|export|import`, HTTP `/sync/*`, MCP `sync_watermark|sync_export|sync_import`.
* **Multi-tenancy**: `TenantManager` — one isolated SQLite file per tenant under a directory, a `registry.db` tenant registry (status, quotas, metadata), lazy cached engines, suspension (`TenantSuspendedError`) and quota enforcement on `manager.remember()` (`QuotaExceededError`), persisted across restarts, tenant erase including WAL/ANN sidecars. CLI `tenant ...`, HTTP `/tenants` + `/tenant/*` and MCP `tenant_*` (enabled via `RMEM_TENANT_DIR`, 503/error when unset).
* **Skill registry**: `SkillRegistry` — directory registry with per-file SHA-256 manifests, semver ordering (numeric core, prerelease before release), hash-verified installs (nothing written on mismatch), yank semantics with `latest` skipping yanked versions. CLI `registry publish|search|list|install|yank`, HTTP `/registry/*`, MCP `registry_*` (enabled via `RMEM_REGISTRY_DIR`).
* **Adaptive recall**: `strategy: 'auto'` runs both legs and falls back to the vector ranking when lexical and vector top hits disagree outright (paraphrase-style queries); `explain.strategy` reports the effective strategy. `parseStrategy` accepts `auto` on the surfaces.
* **MMR diversification**: `recall({ mmrLambda })` (0 = pure relevance, 1 = maximal diversity) greeds over stored embeddings via the new pure `mmrOrder` helper; completes the in-tree `mmrSelect` call site.
* **Jaccard rerank**: `recall({ jaccardWeight })` additive lexical-overlap boost with `explain.jaccardBoost`.
* **Reranker hook**: `recall({ rerank })` caller-supplied post-ranking hook (foreign/duplicate ids ignored, omitted hits keep order).
* **Memory tiers**: `Memory.tier` (`hot|warm|cold`) from the access signal via exported `memoryTier()`.
* **Recall parity pass**: HTTP `/recall` and the MCP `recall` tool now forward `mmrLambda`/`jaccardWeight` (plus related/offset/pack/time-window/quantized fields on HTTP); `recallUnified` forwards the memory-leg options (`mmrLambda`, `jaccardWeight`, `minTrust`, `entities`, `category`, `enrich`, `excludeIds`, time windows, `strict`, salience/recency, quantized) that it previously dropped.
* **Quality eval extended** (`scripts/quality-eval.mjs` now also measures `auto` and fusion+MMR against the real local model, n=52): vector recall@1 98.1% / @5 100%, auto 80.8% / 86.5%, fusion 26.9% / 86.5%, hybrid 19.2% / 38.5%, fts5 17.3% / 17.3%.
* **Per-tenant HTTP tokens**: `tenantTokens` server option / `RMEM_TENANT_TOKENS=slug:token,...` env scopes a bearer token to one tenant (`GET /tenants` filtered, own-slug stats/remember only; operator and global routes 403 `tenant_token_scope`). `parseTenantTokensEnv` exported from the server module.
* **Viewer panels**: `r-memory view` gains read-only sync (watermark + delta preview), tenants, and skill-registry panels (`/api/sync/*`, `/api/tenants`, `/api/registry`), enabled via `RMEM_TENANT_DIR` / `RMEM_REGISTRY_DIR` or `--tenant-dir` / `--registry-dir`.
* **Sync transport + scheduler**: `SyncTransport` with `FileSyncTransport` (shared-filesystem mailbox with ack) and `HttpSyncTransport` (peer `/sync/*` routes); `syncPushOnce`/`syncPullOnce`/`syncOnce` runners over persisted watermarks (`FileSyncWatermarkStore` at `<db>.sync-state.json`, `MemorySyncWatermarkStore`); `mem.startSync()` interval loop. `r-memory-serve`/`r-memory-mcp` auto-start from `RMEM_SYNC_PEER_URL` or `RMEM_SYNC_DIR` (+ send dir/state/interval env); CLI `sync push|pull|run`; MCP `sync_status|sync_push|sync_pull`.
* **Convergent LWW merge**: row versions now compare by a deterministic total order (effective `updatedAt`, then full-state hash) and the apply path pins the local version clock, so concurrent edits converge to the same winner on every peer in any import order (edits/soft-deletes; hard deletes remain non-convergent by design). Store `MemoryPatch` gains an internal `updatedAt` pin.
* **Per-field CRDT merge (delta v2)**: write path stamps per-field version clocks (`metadata._syncFields`, `SYNCED_FIELDS`/`parseSyncFieldClocks` exported; legacy rows reconstruct clocks from `updated` timeline events); v2 deltas carry `fieldVersions` and merge field-by-field (concurrent edits to different fields merge; same-field ties break by value hash; soft-delete vs edit converges to edited-but-deleted). V1 deltas keep the whole-row path. Exported deltas are now version 2; import accepts 1 and 2.
* **Registry signing + remote transport**: Ed25519 manifest signatures (`generateRegistrySigningKey`, `verifyManifestSignature`, `registryKeyId` exported; publish `--sign-key`, install `--trusted-key`/`--require-signature`); `POST /registry/upload` (base64 entries, admin token) and `GET /registry/file` (hash-verified download); `RemoteSkillRegistry` client with local-parity list/search/install; `publishEntries`/`readEntryFile` on `SkillRegistry`. CLI `--remote-url` for publish/search/list/install; MCP `registry_upload` + trusted install options.

### Fixed
* The in-progress MMR/tier/Jaccard working tree now compiles and is covered by tests (`tests/sync-tenants-registry.test.ts`, 22 tests); `mmrSelect` existed as a call site without a definition.

## [3.11.1] - 2026-12-12

### Fixed
* **Lazy usearch loading**: the ANN native binding is no longer imported with a top-level await at module init. `AnnIndex` now loads on first use (`loadUsearchModule()`), which removes a startup hang in `bun build --compile` binaries (`--help` deadlocked) and avoids paying the native import on every CLI invocation. Queries during the load window use the exact paths; the index then rebuilds from BLOBs including rows written meanwhile. Normal-runtime behavior is otherwise unchanged (ANN test suite green with async-aware waits).

## [3.11.0] - 2026-12-12

Improve-beyond pass: recall rerank/MMR options, memory tier labels, TOML config file, generated CORE contract, and Claude lifecycle hooks.

### Added
* **Recall rerank options**: `jaccardWeight` additive lexical-overlap rerank and `mmrLambda` maximal-marginal-relevance diversification (both default off, `explain` reports `jaccardBoost`); memories carry an explicit lifecycle `tier` label (`hot`/`warm`/`cold` from the access signal).
* **Config file**: surfaces read `r-memory.toml` (`$RMEM_CONFIG` > `./r-memory.toml` > `~/.config/r-memory/config.toml`) for db/collection/provider/ann/server/privacy/recall defaults with flag > env > file precedence; secrets stay env-only.
* **CORE contract**: `core-contract.json` generated from the live route/tool registries (`bun run gen:contract`) with a conformance test that fails on drift.
* **Agent lifecycle hooks**: `r-memory hook claude-session-start|claude-user-prompt` injects recalled context into Claude Code sessions; `connect claude-code --hooks` installs/removes them idempotently.

## [3.10.0] - 2026-12-12

WS3–WS7 completion pass on top of the scaling work (see `docs/scaling.md` for measurements), plus parity-completion items (segment consolidation planner, skill governance, rooms-on-hits, viewer capture timeline, cloud embed fallback, import extraction options).

### Added
* **Recall deadline budget**: `recall({ deadlineMs })` cooperatively skips legs that have not started by the budget; truncated candidate sets are never cached under the plain key. Forwarded by `recallUnified`.
* **Capture queue concurrency**: `extractQueueRun({ concurrency, maxPendingExtracting })` worker pool + claim gate; results carry `remainingPending`/`durationMs`. Enqueue backpressure via `captureMaxPending` config (duplicates exempt).
* **Streaming edges**: `store.iterateEdges()` / `store.hasEdge()`; dream backlinks/dedup and `contradictionsOf` stream instead of materializing `MAX_LIMIT` edges. `findContradictions` uses exact-preserving tag-posting blocking.
* **Stats sizes**: `stats()` reports `databaseBytes` and `indexBytes` (dbstat, null when unavailable).
* **Segment consolidation planner**: `consolidate({ segmentPlanner: true, segmentChars })` clusters individual segments across memories; a source is deleted only when every segment was consumed, with per-segment provenance on the summary.
* **Skill governance**: append-only skill ledger (`skillLedger()`; indexed/approved/used entries), `skillLint()` structural checks, and `skillSimilar()` by slug or free text. Exposed via CLI (`skill lint|similar|ledger`), MCP, and HTTP (`/skills/*`).
* **Rooms on hits**: recall/search/unified hits carry `rooms` (batched lookup). Room ids may use `category:title` form; `requireRoomCategoryTitle` config enforces it on create/rename/first write.
* **Viewer capture timeline**: `captureSessions()` / `captureSessionTurns()` plus viewer APIs and a sessions panel (read-only).
* **Cloud embed fallback**: surfaces honor `RMEM_EMBED_FALLBACK=cloud` (OpenAI-compatible fallback at the primary's dimensions).
* **Import options**: `skipDeprecatedCopies` for JSONL import (skips rows matching soft-deleted copies, counted separately); `extractAndRemember()` turns free text into memories via offline or LLM extraction (`r-memory import <txt> --extract [--llm]`, `RMEM_LLM_*` env).

### Fixed
* Fresh-database opens no longer fail in pre-v9 migration steps (`no such column: entities`): v9 columns are guaranteed before `migrateToV3` runs.

## [3.9.0] - 2026-12-12

Distribution + resilience pass: Docker image, signed releases, installers, viewer/onboard/connect/upgrade, embed fallback, server scheduler, and remaining engine specifics (ANN quantization options, code chunking, structured content, consolidation controls, timeline hash chain). Includes the WS3-WS7 completion work merged ahead of this release (recall deadlines, capture concurrency/backpressure, streaming edge iteration, store size stats).

### Added
* **Embed fallback**: `FallbackEmbeddingProvider` degrades to a deterministic hash embedder (or a supplied provider) when the primary model fails; engine config `embeddingFallback`, surfaces honor `RMEM_EMBED_FALLBACK=hash`.
* **Server scheduler**: `RMEM_SCHEDULER=1` (or `scheduler` server option) runs capture extraction, lifecycle cycles, and dream cycles on unref'd timers that never crash the server.
* **Viewer**: `r-memory view` serves a token-guarded read-only browser page (stats, search, memory detail) on loopback.
* **Agent wiring**: `r-memory connect|disconnect <claude-code|cursor|codex>` registers/removes the MCP server entry in the agent's user config (with backup); `onboard` wires every detected agent.
* **Upgrade**: `r-memory upgrade` checks the latest GitHub release; `--apply` installs via bun/npm global.
* **Distribution**: multi-stage `Dockerfile` (Bun runtime, `/data` volume, non-root), `install.sh`/`install.ps1` (release tarball + SHA-256 verification), cosign-keyless-signed release tarball + `SHA256SUMS.txt` attached to GitHub Releases, `docker-build` CI job.
* **ANN quantization**: `annQuantization: 'i8' | 'f16' | 'b1'` (binary 1-bit option for smallest indexes), persisted in sidecar metadata.
* **Code chunking**: declaration-aware chunking for source files (`.ts`, `.py`, `.rs`, `.go`, ...) with declaration headings and exact offsets.
* **Structured content**: object/array memory content stored as JSON with `metadata._contentType = 'json'`.
* **Consolidate controls**: `minTrust` provenance policy, `decidePair` per-pair veto, `segmentChars` segment-aware summarizer input.
* **Timeline hash chain**: per-memory SHA-256 chain over timeline events, verified by `provenance().timelineHashChainValid`.
* **File hardening**: owner-only (0600) permissions on database and sidecar files by default (`secureFilePermissions` config).
* **LoCoMo retrieval harness** (`bun run eval:locomo`): judge-free evidence-turn recall@k per category.
* Governance docs: `SECURITY.md`, `CONTRIBUTING.md`, issue/PR templates.

### Changed
* CLI `remember` accepts `--timestamp` (ISO date or epoch ms) as an ingest anchor.

## [3.8.0] - 2026-12-12

Parity pass: provenance/trust + entities, wikilinks, defer-embed and batch import, wider MCP/HTTP surfaces, and a LongMemEval-S harness. Schema v9 migrates in place.

### Added
* **Provenance and trust (schema v9)**: `entities`/`category` first-class fields with recall filters; `trustScore`/`trustTier` assigned at write from source/author/pinned; `sourceHash` tamper-evident SHA-256 over the canonical provenance payload; `provenance(id)` reports stored vs recomputed hash, wikilinks, timeline, edges, and rooms. `recall({ minTrust, entities, category })` filters on all three.
* **Wikilinks**: `[[doc-slug]]` references in memory content resolve to documents at write time (stored in metadata, timeline-logged); `recall({ enrich: true })` attaches linked document excerpts to hits.
* **Room rename with aliases**: `renameRoom(old, new)` keeps the old slug resolving everywhere (recall, list, remember, getRoom).
* **Defer-embed + batch import**: `remember({ deferEmbed: true })` and `importJSONL(text, { deferEmbed: true })` store embedding-less rows (keyword-searchable immediately); `embedPending(limit)` fills them in portions. `importDirectory(dir, options)` walks a tree routing `.md`/`.pdf`/`.docx`/`.xlsx` to documents, `.txt` to offline sentence extraction, `.jsonl` to the importer, with `dryRun`, `asDoc`/`asMemory`, and per-file errors.
* **Surfaces**: MCP Streamable HTTP (`POST /mcp` on the HTTP server, also under `/api/v1`) with read-only-token tool filtering; 18 new MCP tools (capture, extract, verify, repair, dream, prune, lifecycle, graph neighbors/edges, timeline, provenance, tags, documents, room search/rename, feedback, embed-pending, import-dir, skills, forget-by-tag); HTTP routes for verify/repair, capture, graph, lifecycle, prune/orphans, feedback, tags, doc similar/duplicates, room search/rename, embed-pending, import-dir, provenance, and `GET /routes`.
* **HTTP hardening**: dual tokens (`RMEM_AUTH_TOKEN` admin + `RMEM_READONLY_TOKEN` read-only, 403 on writes), loopback Host-header guard, unknown-field rejection on write routes, optional `/api/v1` prefix on every route.
* **LongMemEval-S harness** (`bun run eval:longmemeval`): session-as-one-memory retrieval eval mirroring the published methodology (fusion, limit 50, boosts off), resumable raw JSONL + summary with recall_any/recall_all/coverage and miss@50.

### Changed
* Privacy masking now also covers metadata values, `author`, and `source` (previously content/tags only).
* Opt-in `dedupeOnInsert` config: near-identical writes (cosine >= threshold, default 0.95) return the existing id; pinned memories are never deduplicated against.

### Fixed
* Recall candidate-cache key now includes `minTrust`/`entities`/`category` scope (previously a filtered recall could be served another scope's cached candidates).

## [3.7.1] - 2026-12-11

ANN default decision + multi-process staleness guard + CI matrix.

### Changed
* `ann` now defaults to `'auto'`: the HNSW index enables automatically at 20,000+ embedded memories (configurable via `annAutoThreshold`); `ann: true` forces it at any size, `ann: false` disables. Measured ANN-vs-exact top-10 overlap 1.000 on a 2,000-vector corpus, and identical quality-eval results at eval scale, so the auto threshold only trades exactness where the exact scan is already expensive.

### Fixed
* **ANN multi-process staleness**: the persisted index now carries a sidecar with the SQLite `data_version` at save time; opens rebuild instead of trusting a file saved against a different database version, and queries rebuild when another connection has committed writes since load.
* **Quantized recall portability**: int8 MATCH failures on some sqlite-vec builds (Linux) now degrade to exact search instead of failing the query.

### Added
* CI matrix: bun tests on Ubuntu/Windows/macOS and Node smoke on Ubuntu/Windows; tag-triggered Release workflow with optional npm trusted publishing (enable via repo variable `NPM_TRUSTED_PUBLISHING=true` after configuring the publisher on npmjs.com).

## [3.7.0] - 2026-12-11

Scaling release: cursor pagination, quantized recall, streaming maintenance, and scale indexes land on main alongside the HNSW ANN backend. Schema v8 migrates in place.

### Added
* **Cursor pagination**: keyset `listPage`/`listPageMemories` (recent/oldest/importance orders with rowid tie-breaking), `iterateMemories`, and batched `iterateWithEmbeddings` streaming iterators; legacy offset `list()` unchanged.
* **Quantized recall**: int8 shadow index (schema v8) with exact rescoring — `recall({ quantized: true, quantizedCandidates })` picks candidates from the shadow index; degrades to exact search when unavailable (including builds that reject the int8 query vector).
* **Streaming maintenance**: consolidation and export/import paths that stream instead of materializing whole corpora.
* **Scale indexes** (schema v7): composite indexes for recent/oldest walks, type-filtered pages/counts, and importance order, plus a 64MB default page cache (measured insert collapse at the SQLite ~2MB default is gone).

### Precedence
* When ANN (`ann: true`) and `quantized: true` are both configured, ANN wins for recall candidate generation; quantized remains a store-level opt-in (`queryVectorQuantized`).

## [3.6.0] - 2026-12-11

ANN backend for large corpora. Small additive change; exact search remains the default.

### Added
* **Opt-in HNSW approximate vector search** (`ann: true`, or `RMEM_ANN=1` on the CLI/MCP/HTTP surfaces): usearch index (int8 quantized, persisted beside the DB at `<db>.<collection>.usearch`, rebuilt from embedding BLOBs when missing/corrupt) feeds candidate generation for recall and auto-link; returned rows are rescored with exact cosine distances. Falls back transparently to exact search when the native module is unavailable.
* `stats().annEnabled` reports whether the ANN index is active.

### Measured (100k memories, 384d fake embedder)
* Vector recall: ~341ms → ~32ms average; single `remember` (incl. auto-link): ~389ms → ~43ms p95.
* Bulk insert trades throughput for query speed: ~625/s with ANN dual-write vs ~2,100/s exact-only at store level.

## [3.5.0] - 2026-12-11

Scaling + evidence pass: schema-v7 composite indexes, batch-aware auto-linking, expanded quality evaluation. No CLI/MCP/HTTP changes from 3.4.0.

### Added
* **Quantized recall (opt-in)**: schema-v8 int8 shadow vec index with exact float32 rescoring (`recall({ quantized: true })`, default exact); recall@10 = 1.000 vs exact on the clustered gate fixture (`tests/quantized-recall.test.ts`).
* **Streaming maintenance**: `consolidate` streams seeds in bounded batches with `onProgress`, `AbortSignal`, and checkpoint/resume (`checkpointJob`/`resume`); orphans/prune/aging/recompute/contradictions/repair/auto-link/bulk-forget/room-summary jobs stream instead of loading the corpus. See `docs/scaling.md`.
* **Cursor pagination + streaming iterators**: `listPage({ cursor, limit, order, ...filters })` keyset-paginates with an opaque rowid-tie-broken cursor (flat page cost at any depth; identical sequences to offset `list()`), plus `iterateMemories`, batched `iterateWithEmbeddings`, `exportJSONLStream`/`importJSONLStream`, and store-level `iterateExportEntries`. Legacy `list({ offset })` and `getAllWithEmbeddings()` are unchanged. See `docs/scaling.md`.
* **Schema v7 scale indexes**: composite indexes for recent/oldest list walks, type-filtered pages/counts, and importance-ordered pages (superseded single-column deprecated index dropped; one-time `ANALYZE`). List/count query plans are now index-ordered without TEMP B-TREE sorts on the measured shapes.
* **Batch-aware auto-linking**: `remember({ autoLink })` and `rememberMany(inputs, { autoLink })` with `'batch'` (intra-batch only, default), `'full'`, and `false` modes; `autoLinkSimilar()` rebuilds corpus edges on demand. JSONL import no longer pays a neighbour scan per row.
* **Release workflow**: tag pushes run the full verification suite and create a GitHub Release with generated notes.
* `examples/test-surfaces.ts` demonstrating the HTTP and MCP surfaces in-process.

### Changed
* `rememberMany` default auto-linking is now intra-batch instead of per-row full-corpus scans (measured at 10k corpus: 34.3s → 6.6s for 1,000 rows). Pass `{ autoLink: true }` for the previous per-item corpus linking.
* Quality evaluation expanded to 40 planted paraphrase pairs with per-strategy comparison: vector recall@1 97.5% / @5 100%, fusion 32.5% / 90% — the lexical leg is noise on paraphrase-only queries (see README Limitations); fusion remains the default for mixed corpora.

## [3.4.0] - 2026-12-11

Parity surfaces over the unchanged library engine: CLI, MCP stdio server, and HTTP server as package bins. The library remains the basis — every surface is a thin delegating wrapper.

### Added
* **CLI** (`r-memory`): remember/recall/search/list/get/update/forget/restore/pin, rooms, documents, skills, capture/extract, doctor/verify/repair, dream/orphans/prune/recompute/aging, export/import — human or `--json` output, exit code 1 on doctor error, 0/1 otherwise.
* **MCP server** (`r-memory-mcp`, stdio JSON-RPC 2.0): 14 tools (remember, recall, search, list, get, update, forget, restore, stats, room_create/list/recall, doc_search, doctor) with stored-data fencing on reads (`RMEM_MCP_FENCE=0` disables) and read-only mode (`RMEM_MCP_READONLY=1`).
* **HTTP server** (`r-memory-serve`): `/health`, `/remember`, `/recall`, `/search`, `/list`, `/memory` (GET/PUT), `/forget`, `/stats`, `/doctor` with optional `RMEM_AUTH_TOKEN` bearer auth and a 10MB body cap.
* Shared surface config: `--db/--collection/--provider` flags or `RMEM_DB`/`RMEM_COLLECTION`/`RMEM_PROVIDER` env (providers: local, siglip, openai, fake).

### Fixed
* Refuse to open databases stamped with a newer schema than supported (writable and read-only opens).
* Token-aware chunk caps: providers declare `maxSeqLen`; embedded chunk sizes are capped at ~4 chars/token so chunks are not silently truncated by model tokenizers.

## [3.3.0] - 2026-12-11

Remaining-gaps pass over v3.2. Still library-only (no CLI/MCP/HTTP surface), schema v6 migrates in place, full-export bundles move to v4 (v3 still imports).

### Fixed
* **Capture privacy**: masking now applies at capture time (strict refuses), with redacted kinds recorded; raw secrets no longer sit in the queue.
* **Stuck extractions**: `extractQueueRun` reaps rows stuck in `extracting` past their lease (`leaseMs`, default 15m) back to pending, or to `failed` at `maxAttempts`.
* **Skill indexing privacy**: file contents are masked/refused per policy before hashing, chunking, and embedding, with redactions recorded in document metadata.
* **Cross-instance recall-cache freshness**: cached candidate sets are dropped when the SQLite `data_version` moves (another connection/process committed writes).
* **Read-only recall/get paths**: access recording and cache reaping no longer attempt writes on read-only connections.

### Added
* **Unified recall** (`recallUnified`): fused memory + document rankings with `searchType`, shared `offset` pagination, and `pack`/`budgetChars` character-budget packing (also on plain `recall()`).
* **Bulk verbs**: `forgetByTag`, `forgetCold`, `forgetAll`; `contradictions()` listing with `undoContradiction` and `undoSupersede` (restores the old memory); `feedbackHelpful`/`feedbackUnhelpful`.
* **Document hierarchy**: `parentId` on ingest/`upsertDocument`, `listDocumentChildren`, `documentBreadcrumbs`, `documentDescendants`, cycle/depth-guarded `moveDocument` (max depth 10), plus `documentSimilar`/`documentDuplicates` over mean chunk vectors.
* **Batch + safety APIs**: `rememberMany` (upfront validation), `readOnly` open mode with `ReadOnlyError` guards on write verbs, structured error taxonomy (`MemoryError`/`NotFoundError`/`errorCodeOf`).
* **Full export v4**: tombstones, timeline, capture observations, and the skill registry round-trip through `exportAll`/`importAll`.
* **Embedding cache bounds**: `maxEntries` oldest-first eviction, `ttlMs` expiry, within-batch and concurrent-call deduplication.
* **Skill usage/approval**: `recordSkillUsage`, `approveSkill`.

### Evidence
* CI workflow (`.github/workflows/ci.yml`): strict typecheck + bun tests, Node smoke, build + examples bundle.
* `scripts/quality-eval.mjs`: planted-paraphrase eval against the real local model — recall@1 37.5%, recall@5 100% (n=16, EN+ID).
* All four examples executed against real models (multimodal section of `test-memory` skips by design: its fixture image is absent on this machine).
* Node smoke now asserts the sqlite-vec extension actually loads under Node.
* `better-sqlite3` is a devDependency: `test:node` passes from a clean `bun install`.

## [3.2.0] - 2026-12-11

Gap-closing pass over v3.1: correctness fixes (CRLF chunk offsets, validity windows, Indonesian polarity), the remaining library surfaces (health, room summaries, capture queue, skill library), and the missing evidence (extractor tests, bench harness, real SigLIP smoke, examples executed, clean-clone Node smoke). Still library-only: no CLI/MCP/HTTP surface.

### Fixed
* **CRLF chunk offsets**: ingestion normalizes line endings before storing, so `charStart`/`charEnd` always slice back to chunk text (previously offsets were computed on normalized text while raw CRLF text was stored).
* **Validity windows honored**: point-in-time recall (`at`) now intersects `validFrom`/`validUntil` in addition to creation/deprecation times.
* **Setext headings** (`===`/`---` underlines) are recognized alongside ATX headings.
* **Indonesian polarity** in the contradiction detector (negation tokens `tidak`/`bukan`/`jangan`/`belum`/… and antonym pairs), English behavior unchanged.
* **Broader privacy patterns**: Indonesian secret labels (`kata sandi`, `kunci api`, `token akses`, …), lowercase env-style assignments, and long mixed-case high-entropy tokens (hex digests/UUIDs unaffected).
* **Graph expansion in recall**: `relatedDepth` (0–3) + `relatedRelation` BFS-expand from top hits at 0.75× score per hop.

### Added
* **Health**: `doctor()` (per-check ok/warn/error), `verify()` (integrity + vec/FTS drift counts), `repair()` (rebuilds vec0/FTS derivatives from the BLOB source of truth, reaps expired cache, optional `reembedMissing`).
* **Room summaries**: deterministic type-grouped `roomSummary()` plus `saveRoomSummaryDocument()` into the document engine.
* **Capture queue**: `capture()` / `captureStatus()` / `extractQueueRun()` with dedupe by content hash, budgeted offline extraction by default (custom extractor supported), and retry/fail attempts. Schema v5 adds `observations`/`skills` tables.
* **Skill library**: `indexSkillDirectory()` / `listSkills()` / `getSkill()` / `searchSkills()` over `content_type='skill'` documents with SHA-256 version identity; skill chunks never surface in ordinary document search.
* **Benchmark harness**: `bun run bench` (insert throughput + recall/search latency at 100/1k/10k; measured 3,151 inserts/s and 34.6ms avg fusion recall at 10k with the fake embedder).
* **Runtime evidence**: real SigLIP smoke (image+text embeddings, 768d finite), PDF/DOCX/XLSX extractor tests with generated fixtures, OpenAI non-2xx tests, consolidate top-k vs reference-scan equivalence on a seeded corpus, `test-memory`/`test-document` examples executed against the real local model, and `better-sqlite3` declared as a devDependency so `test:node` passes from a clean install. `bun.lock` re-synced to `package.json` (stale pre-v2 entries dropped).

## [3.1.0] - 2026-12-11

Improvement pass over the v3 engine: faster recall paths, schema v4, document privacy + heading-aware chunking, deterministic maintenance, and runtime-matrix smoke tests. No breaking API changes (schema migrates in place).

### Added
* **In-memory recall candidate cache** (LRU 256, TTL 5m): repeated recalls skip embedding and store scans; boosts, strict/minScore filtering, and `explain` replay identically on warm hits. Any mutation invalidates. Config via `recallCache`, counters via `recallCacheStats()`, `clearRecallCache()`.
* **`explain: true`** on `recall()`/`search()`: per-hit `explain` breakdown (ranks, vector/lexical/hybrid/graph contributions, salience/recency boosts, final score).
* **Persistent embedding cache**: `embeddingCachePath` config (or `CachedEmbeddingProvider` manually) memoizes embeddings in a SQLite file keyed by provider `identity` (new optional `EmbeddingProvider.identity`, set by all built-in providers).
* **Heading-aware document chunking**: chunks carry their markdown `heading` and exact `charStart`/`charEnd` offsets into the stored content (`chunkTextDetailed`, `chunkTextParentChildDetailed`, `splitMarkdownSections` exported).
* **Document privacy**: the privacy policy now applies to extracted document text (and full-bundle document import) before chunking/embedding - masked with `metadata.redacted` recorded, or refused in `strict` mode.
* **Deterministic `dream` contradict phase**: tag/token overlap + cosine band + polarity difference (negation/antonym) writes `contradicts` edges; no longer reported as skipped.
* **`recomputeImportance()`**: importance from access signal, idle half-life (30d), and relationship degree; pinned -> 1.0; idempotent.
* **Aging + lifecycle**: `agingPreview()` / `agingCleanup()` (aged, low-access, unpinned; per-cycle cap default 1%/min1/max50) and `lifecycleCycle()` (aging + TTL prune). `DreamOptions` gained contradict thresholds.
* **Runtime matrix**: `bun run test:node` (Node + better-sqlite3 smoke over the built package; requires the optional peer installed) and opt-in real-model smoke (`RMEM_REAL_MODEL=1 bun run smoke:model`).

### Changed
* Schema v3 -> v4 (automatic): denormalized `tags_text` + `memory_type` join the memories FTS index (keyword search now matches content, tags, and type); chunks gain `char_start`/`char_end` and a vec0 chunk index used by `searchDocuments` (exact JS fallback unchanged).
* Filtered native vector queries over-fetch adaptively (k grows ×3 until enough rows survive scope filters) instead of always scanning `k = total`; results remain exact.
* `consolidate()` clusters via per-seed top-k vector queries (O(N·k)) instead of a pairwise scan, with the scan retained as a failure fallback.
## [3.0.0] - 2026-12-11

System rewrite of the engine around a layered core (store / scoring /
privacy / documents) modeled on a reference long-term-memory architecture.
Schema v3 migrates existing databases in place.

### Breaking changes
* Method names: `addMemory` → `remember`, `query` → `recall`, `delete` → `forget`, `getById` → `get`. `addDocument`, `count`, `clear`, `close`, cache methods, and provider names are unchanged.
* Default recall strategy is now `fusion` (vector ranking weighted ×1.7 fused with the hybrid vector+FTS ranking ×1, Reciprocal Rank Fusion); the old opt-in hybrid is `strategy: 'hybrid'`. Strategies: `fusion | vector | fts5 | hybrid | graph`.
* `forget` soft-deletes by default (`deprecated_at` stamped, hidden from recall/search/list/`count`, restorable via `restore`); pass `{ hard: true }` to erase. `count()` counts active memories only (`stats()` reports deprecated too).
* Documents no longer live in the memories table: they are stored in dedicated `documents`/`document_chunks` tables and searched via `searchDocuments()` (parent-child hits carry `parentContent`). `clear()` no longer deletes documents.
* `decayFactor` now maps onto the recency boost weight (additive, per-type decay) instead of multiplying scores.
* Verbatim-duplicate `remember` calls without an explicit id return the existing memory id instead of inserting a duplicate row.
* DB schema v2 → v3 (automatic in-place migration per collection, including legacy document rows).

### Added
* Typed memory model: `memoryType` with pattern-based inference (fact/procedure/preference/decision/context/note/insight/reference/event), `tags` junction filtering (ANY-match), `importance`, `pinned`, `author`/`authorType`, `source`/`sourceType`, `slug`, `validFrom`/`validUntil`, access/recall counters.
* Dual-axis ranking: salience boost (importance/access-frequency/pinned) and per-type recency decay, on by default at weight 0.1, overridable per call or at construction.
* Rooms with author attribution (`createRoom`, `remember({ room, author })`, room-scoped recall/list).
* Relationship graph: typed `memory_edges`, cosine auto-linking on write (`similar_to` ≥ 0.80, `possible_duplicate` ≥ 0.92), `link`/`edgesFor`/`neighbors`, `supersede`.
* Lifecycle: soft forget/restore/deprecate, append-only `timeline` audit (survives hard deletion), hashed tombstones for values forgotten as wrong (refused on every write path until removed).
* Privacy filter: secret detection/masking before embedding and storage (`mask` default, `strict` refuses with `SecretDetectedError`, `off` passes through).
* Partial `update`, `pin`/`setImportance`, `list` with ordering/pagination, `stats`.
* Maintenance: `dream()` pipeline (lint → backlinks → dedup → contradict → orphans → compact → verify), `orphans()`, `prune()` with TTL + dry run. Expired semantic-cache rows are now reaped.
* Portability: `exportJSONL`/`importJSONL` (duplicate/tombstone/secret skips counted) and full structural `exportAll`/`importAll` (memories, rooms, edges, documents; vectors rebuilt on import).
* Point-in-time recall (`at`/`after`/`before`) over creation and deprecation timestamps.

### Fixed
* FTS5 external-content indexes are rebuilt during migration over populated legacy tables; previously, trigger deletes for never-indexed legacy rows surfaced as a malformed-database error.
* Reopening a collection with a different embedding width than its existing vector table now fails with a clear error instead of obscure insert failures.
* SigLIP provider validates output vectors for finiteness like the other providers.

### Removed
* `src/database/sqlite.ts` god-store, the `src/index.ts` god-facade, `src/types.ts` monolith, and `src/utils/document.ts` (replaced by `src/core/{store,engine,types,documents,scoring,privacy}.ts`); documents-as-memories with zero-vector parent rows.
* Old method names listed above; examples and tests migrated to the new verbs.

## [2.0.1] - 2026-12-11

### Added
* Project-local `r-rewrite` agent skill v3.11.0 (upstream `RudyCity/r-rewrite` at `969d3645f58ec6018c7c1b0b1a2fe03cede70d7d`) vendored at `.agents/skills/r-rewrite/` — `SKILL.md`, `references/`, `scripts/baseline.ps1`, and `evals/`. The nested `.git` is stripped so this repo tracks the snapshot. No library source or public API changes.

## [2.0.0] - 2026-12-11

Internal rewrite of the storage and provider layers. Public API is
preserved; the behavioural changes below are intentional fixes.

### Fixed
* **Filtered vector queries no longer drop matches**: vec0 applies `MATCH`+`k` before other `WHERE` clauses, so filtered native queries previously returned only matches inside the top-k window (often zero). Filtered queries now scan all candidates and return exact results; unfiltered queries keep the fast `k = limit` path.
* **Parent chunks no longer pollute search results**: `_isParent` rows were returned as standalone memories. They are now excluded from semantic and lexical search and only surface through child-to-parent resolution.
* **Native distances are now truly cosine**: vec0's default metric is L2, which made native ranking and cache/consolidation thresholds disagree with the portable fallback. Vec tables are migrated to `distance_metric=cosine` (schema v2, tracked per collection in `rmemory_schema_versions`); embeddings in the main table become the source of truth, so databases created in either mode can switch modes freely.
* **Hybrid + time-decay ordering**: decay now scales the RRF score instead of rewriting distances and undoing the fusion ranking.
* **FTS5 injection hardening**: lexical queries are tokenized into quoted `AND` terms; punctuation/operators in user text can no longer break or bend the `MATCH` expression (matching is now term-based rather than phrase-based).
* **Chunker termination and structure**: the sliding window now guarantees progress when overlap approaches chunkSize (previously it could crawl one character at a time), and newlines are preserved so CSV/list structure survives ingestion.
* **Consolidation is failure-safe**: the summary is stored before its sources are deleted, per-cluster failures report through `ConsolidateOptions.onError` (default: `console.error`), and merged metadata (scope/session) is retained.

### Changed
* Unified SQLite schema with a typed driver layer (`bun:sqlite` / `better-sqlite3`), prepared-statement caching, `PRAGMA synchronous = NORMAL` under WAL (atomic commits without per-transaction fsync; a crash may lose the last transaction but never corrupts), and bulk `insertMany` — document ingestion now writes in a single transaction.
* Document parsers (`pdf-parse`, `mammoth`, `xlsx`) load lazily; text-only consumers no longer import them.
* Local embedding providers memoize their initialization promise (no duplicate model loads under concurrency) and validate output dimensions with a clear error.
* `OpenAIEmbeddingProvider` has one request path for single/batch calls, per-request timeout (`timeoutMs`, default 30s), batch chunking (`maxBatchSize`), injectable `fetchFn`, and refuses to store shorter-than-configured vectors.
* `RMemory.getById()` / `RMemory.count()` added; `consolidate()` now returns `{ clustersMerged, memoriesRemoved, memoriesAdded }`; inputs (`limit`, `decayFactor`, empty content, filter value types, cache TTL/threshold) are validated.
* Removed unused dependencies (`sharp`, `dotenv`) and dev tooling (`vitest`, `ts-node`, `@types/better-sqlite3`); tests run entirely on `bun test`. `prepare` now runs `tsc` directly so git installs work without Bun. Package ships only `dist/`.

* The SQLite driver boundary is fully typed: statements return rows through generics instead of erased types and assertion casts, and the local embedding providers declare the exact transformers.js surface they use.
* `RMemory.consolidate()` now loads all candidate embeddings once and clusters via pairwise cosine distances in memory, instead of one vector scan plus one row fetch per memory (~1580ms → ~180ms at 600 memories); supported by a new optional `DatabaseAdapter.getAllWithEmbeddings(filter?)`.
* Local provider defaults changed: `LocalTextEmbeddingProvider` now defaults to Google's `embeddinggemma-300m` (ONNX port `onnx-community/embeddinggemma-300m-ONNX`, 768 dimensions) with `dtype: 'q4'` — measured on a Ryzen 7 6800H at ~315-380MB RAM and ~40ms per single text on CPU (batch ~31ms/text), a quality step up from the previous e5-small default. the local image provider is now `LocalSiglipEmbeddingProvider` (`Xenova/siglip-base-patch16-224`, 768 dimensions, Apache-2.0, `dtype: 'fp32'` default), replacing `LocalCLIPEmbeddingProvider` (removed). Measured on a Ryzen 7 6800H CPU at q8: ~451MB RAM and ~83ms joint text+image forward, with much better zero-shot quality than CLIP ViT-B/16; q8 fidelity vs fp32 is mean cosine 0.90, hence the fp32 default. Image collections are dimension-bound: previous 512-dimension CLIP collections are not interchangeable with the new 768-dimension SigLIP ones. Local providers accept a `dimensions` config override so other models (e.g. e5-small at 384) remain selectable; collections are dimension-bound, so the previous 384-dimension text default is not interchangeable with the new 768-dimension one.

### Performance (1000 rows × 384 dims, Bun + native vec)
* Insert ×1000: ~4080ms → ~600ms; document ingestion (134 chunks): ~540ms → ~30ms; lexical search unchanged or faster via a two-phase FTS-only ranking.

## [1.3.3] - 2026-11-12

### Fixed
* `better-sqlite3` is now an optional peer dependency for Node.js consumers, avoiding native addon installation for Bun users already using `bun:sqlite`.
* Updated installation guidance for Bun versus Node.js SQLite drivers.

## [1.3.2] - 2026-10-22

### Fixed
* SQLite-vec native upserts now use the canonical rowid selected after INSERT/UPDATE, rather than lastInsertRowid, fixing updates to existing memories and semantic cache keys.
* Collection names and metadata JSON-filter keys are validated, and JSON paths are SQL parameters rather than interpolated SQL, preventing malformed input and SQL injection.
* The SQLite fallback performs true cosine distance (including non-normalized embeddings and zero-vector handling), and safely decodes BLOBs with unaligned buffer offsets.
* Reject invalid vector dimensions and non-finite embeddings before writes, preserving database state on bad input.

### Tested
* Regression cases cover repeated upserts, FTS sync, cache replacement, rollback on vector-write failure, hybrid retrieval, filter safety, vector validation, and portable fallback ranking.
* Git installation builds with Bun as part of the prepare lifecycle.

## [1.3.1] - 2026-08-26

### Fixed
*   **Git installs now ship a compiled dist/**: added "prepare": "npm run build" to package scripts. Previously, installing from git+https produced raw TypeScript source with no dist/index.js / dist/index.d.ts, breaking both runtime imports (Cannot find module r-memory) and TypeScript compilation in consuming projects (TS2307), because main/types point at the never-built dist/ output.
*   **Added ambient module declaration for better-sqlite3** in src/declarations.d.ts. The package own build (tsc) failed with TS7016 for consumers that do not hoist @types/better-sqlite3 (npm skips devDependencies of git dependencies).

## [1.3.0] - 2026-07-17

### Added
*   **Native Bun Support**:
    *   Switched package runtime and tooling to use the Bun ecosystem.
    *   Integrated native `bun:sqlite` database driver.
    *   Supported loading native `sqlite-vec` binary extensions directly inside Bun using `db.loadExtension()`.
    *   Added robust JavaScript-side cosine distance computation fallback when registering custom SQL functions isn't supported (specifically for standard SQLite fallbacks under Bun).
    *   Updated type imports and exports to use type-only `import type` and `export type` syntax to ensure flawless transpilation and runtime behavior under Bun.
    *   Changed package scripts to execute using `bun run` and `bun test`.

## [1.2.0] - 2026-07-11

### Added
*   **Time-Decay Recency Weighting**:
    *   Factored age decay rate (`decayFactor` per hour) into similarity distance calculations in `RMemory.query()` to prioritize recent facts over old information.
*   **Batch Embedding & Ingestion Parallelism**:
    *   Added `embedTexts()` method to generate embeddings for arrays of strings simultaneously.
    *   Accelerated document chunk ingestion by batching calculations in local ONNX runtime and OpenAI payload requests.
*   **Semantic Cache System**:
    *   Created `cache_memories` and `vec_cache_memories` SQLite tables supporting vector searches with customizable distance threshold matching.
    *   Added cache TTL limits and automated trigger cleanup routines.
*   **Memory Consolidation & Clustering**:
    *   Implemented hierarchical neighbor clustering using cosine similarity metrics.
    *   Added a clustering consolidator (`RMemory.consolidate()`) that merges overlapping thoughts using developer-provided summarizer LLM callbacks and deletes source redundant entries.

## [1.1.0] - 2026-07-11

### Added
*   **Model Quantization & Accelerator Options**:
    *   Added `dtype` ('q8', 'fp16', 'fp32') and `device` ('cpu', 'gpu', 'webgpu') parameters to local embedding providers (`LocalTextEmbeddingProvider` & `LocalCLIPEmbeddingProvider`).
    *   Allows loading 8-bit quantized ONNX models locally to reduce RAM footprint by up to 75%.
*   **Hybrid Search (Lexical + Semantic + RRF)**:
    *   Integrated SQLite FTS5 Full-Text Search inside `SQLiteAdapter` synchronized via database triggers.
    *   Implemented Reciprocal Rank Fusion (RRF) to merge vector similarity results and keyword match rankings into a single sorted score list.
*   **Parent-Child Hierarchical RAG**:
    *   Added support for splitting documents into large Parent chunks (broad context) and small Child chunks (high-precision vector lookup).
    *   Auto-resolves child memory results to return their parent's content during retrieval, preserving matched snippet details in metadata.

## [1.0.0] - 2026-07-11

### Added
*   **Core Architecture**:
    *   Created orchestrator class `RMemory` handling insertion, semantic queries, deletion, and collections.
    *   Defined strong TS interfaces (`Memory`, `QueryResult`, `EmbeddingProvider`, `DatabaseAdapter`).
*   **Dual-mode SQLite Storage (`sqlite-vec` + Fallback JS)**:
    *   Fast native vector mode utilizing the `sqlite-vec` extension and virtual `vec0` tables.
    *   Zero-dependency JavaScript fallback mode that automatically compiles a custom cosine distance function on top of standard SQLite.
    *   Compound inserts with transaction handling for robust virtual table inserts.
    *   Strict binding mapping using `BigInt` casts for `rowid` inputs to comply with `sqlite-vec` C-extension requirements.
    *   Dynamic metadata filtering using SQLite's built-in JSON operator (`json_extract`).
*   **Local ONNX Embedding Providers**:
    *   `LocalTextEmbeddingProvider`: Standard E5 model (`Xenova/multilingual-e5-small`, 384 dimensions) with auto-prefixing support (`query: `/`passage: `) for high-performance Indonesian and English text retrieval.
    *   `LocalCLIPEmbeddingProvider`: Multimodal model (`Xenova/clip-vit-base-patch32`, 512 dimensions) mapping text and images into a shared vector space, facilitating cross-modal searches.
*   **Image Buffering support**:
    *   Integrated `sharp` for image parsing.
    *   Input formats support (JPEG, PNG, WebP) natively wrapped into global `Blob` objects for seamless decoding inside Transformers.js.
*   **OpenAI-Compatible provider**:
    *   OpenAI-compatible text embedding provider (`OpenAIEmbeddingProvider`).
    *   Support for Matryoshka dimension truncation (e.g. 1536 down to 256/512 dimensions) coupled with automatic L2-normalization.
*   **Document Ingestion System**:
    *   Integrated loaders for PDF (`pdf-parse`), Microsoft Word (`mammoth`), Excel spreadsheets (`xlsx`), and plain text (`.txt`).
    *   Tabular layout preservation for Excel sheets by parsing worksheets directly to CSV formatting.
    *   Sliding window character-based text chunker with overlap support and smart word boundary alignment.
*   **Testing and Examples**:
    *   Comprehensive unit tests (`tests/index.test.ts`) validating insertion, deletion, query scoring, metadata filtering, and document ingestion.
    *   Multimodal example script (`examples/test-memory.ts`) using E5 text search and CLIP image similarity searches.
    *   Document example script (`examples/test-document.ts`) validating txt/xlsx parser text extraction, automatic chunking, and semantic table searches.
