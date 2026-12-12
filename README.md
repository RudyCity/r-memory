# r-memory

**Long-term memory for AI agents, in one TypeScript library.**

Store memories once; recall them later by meaning *and* by keyword. SQLite
is the only database: typed memory columns, a tags junction, typed
relationship edges, rooms with author attribution, an append-only timeline,
a document engine, and an optional sqlite-vec index with an exact JS cosine
fallback. Embeddings run locally by default (EmbeddingGemma Q4, 768d, no API
key) or through any OpenAI-compatible endpoint. No LLM is involved in the
retrieval path.

## Install

```bash
npm install r-memory
# or
bun add r-memory
# or the installer script (latest GitHub release, SHA-256 verified when published)
curl -fsSL https://raw.githubusercontent.com/RudyCity/r-memory/main/install.sh | sh
# or Docker (HTTP/MCP server on 127.0.0.1:8767, data in a volume)
docker run -d -p 127.0.0.1:8767:8767 -v r-memory-data:/data r-memory
```

Runtime notes:

- **Bun** uses the built-in `bun:sqlite` driver - nothing else to install.
- **Node** uses `better-sqlite3`, an *optional* peer dependency:
  `npm install better-sqlite3`.
- The `sqlite-vec` extension is loaded when available; without it, vector
  search falls back to an exact in-JS cosine scan with identical distances.

## Quick start

```ts
import { RMemory, LocalTextEmbeddingProvider } from 'r-memory';

const memory = new RMemory({
  dbPath: 'agent-memory.db',
  collectionName: 'memories',
  embeddingProvider: new LocalTextEmbeddingProvider(), // embeddinggemma-300m, q4, 768d
});

// Store (type is inferred; tags/importance/room/author are optional)
const id = await memory.remember({
  content: 'Deploy v2.1 to staging at 3pm',
  tags: ['deploy'],
});

// Recall by meaning AND keyword (fusion ranking is the default)
const hits = await memory.recall({ query: 'when do we deploy?', limit: 5 });
for (const hit of hits) {
  console.log(hit.score, hit.memory.content);
}

memory.close();
```

The first local embed downloads the model (~one time). Text-only consumers
never load the document parsers; they are imported lazily on first use.

## How recall works

```text
query ──► vector ranking (cosine) ──┐
      └─► FTS5 keyword ranking ─────┤
                                    ▼
                    hybrid = vector + FTS5  (Reciprocal Rank Fusion, k=60)
                                    ▼
                    fusion = vector x1.7  +  hybrid x1   (default)
                                    ▼
                    + salience boost (importance/access/pinned)
                    + recency boost  (per-type exponential decay)
                                    ▼
                              ranked hits
```

Strategies (`recall({ strategy })`): `fusion` (default), `vector`, `fts5`,
`hybrid`, `graph` (hybrid + log-scaled edge-degree boost). Salience and
recency boosts default to weight 0.1 each; override per call with
`salience`/`recency` (boolean or weight) or at construction via
`recall: { salienceWeight, recencyWeight }`. `decayFactor` remains accepted
and maps onto the recency weight. Every hit carries `score` (ranking),
`distance` (cosine distance, or BM25 for pure lexical hits), and
`similarity` (raw vector cosine when the vector leg produced the hit).
Pass `explain: true` to attach a per-stage breakdown (`explain` field:
ranks, per-leg contributions, salience/recency boosts, final score).

Repeated recalls are served from an in-memory candidate cache (LRU, 256
sets, 5-minute TTL by default; boosts/filters re-apply on every read, and
any mutation invalidates it). Configure with
`recallCache: { enabled, maxEntries, ttlMs }`, inspect with
`recallCacheStats()`, drop with `clearRecallCache()`.

Keyword search (`search()` and the lexical legs of recall) matches against
content **plus tags plus memory type**, so tag words and type names are
findable as keywords too.

## Core API

| Method | What it does |
|---|---|
| `remember(input)` | Store a memory; returns its id. Privacy-filtered, tombstone-checked, verbatim-deduped, type-inferred, embedded, timeline-logged, auto-linked. |
| `recall(options)` | Ranked retrieval (see strategies above). Supports `room`, `tags` (ANY-match), `type`, metadata `filter`, `at`/`after`/`before` time windows, `minScore`, `strict` (similarity floor), `excludeIds`. |
| `search(query, options?)` | Keyword-only FTS5 search (phrase match, token-OR fallback). |
| `get(id)` | Fetch one memory (no embedding returned); records an explicit access. |
| `update(id, patch)` | Partial update (content re-embeds; tags/metadata/importance/pinned/type/author/source/slug/validity). Returns `null` for unknown ids. |
| `forget(id, options?)` | **Soft delete by default** (hidden, restorable). `{ hard: true }` erases the row. `{ reason: 'wrong' }` also tombstones the content. |
| `restore(id)` / `deprecate(id, reason?)` / `supersede(oldId, newId)` | Lifecycle verbs around soft deletion. |
| `pin(id, pinned?)` / `setImportance(id, v)` | Convenience wrappers over `update`. |
| `list(options?)` / `count(filter?)` / `stats()` | Active-memory listing (order: `recent` \| `oldest` \| `importance`), count, and store counters. |
| `link(a, b, relation)` / `edgesFor(id)` / `neighbors(id, relation?)` | Typed relationship graph (`similar_to`, `possible_duplicate`, `supersedes`, `contradicts`, `references`, `derived_from`, `replies_to`). |
| `timeline(id)` | Append-only audit history; survives hard deletion. |
| `tombstones()` / `removeTombstone(content)` | Inspect/remove rejected-value tombstones. |
| `listTags()` / `renameTag(a, b)` / `deleteTag(tag)` | Tag administration. |
| `clear()` / `close()` | Clear memories+vectors+tags+edges+room links+cache (rooms, documents, timeline, and tombstones are kept); idempotent close. |
| `recallCacheStats()` / `clearRecallCache()` | Inspect/drop the in-memory recall candidate cache. |
| `doctor()` / `verify()` / `repair(options?)` | Health report (schema, index sync, FTS, integrity, cache), strict verification, and derivative-index rebuild (+ optional `reembedMissing`). |
| `recallUnified(options?)` | Fused memory + document chunk ranking (`searchType: all\|memory\|doc`), with the same `offset` pagination and `pack`/`budgetChars` packing as `recall()`. |
| `rememberMany(inputs)` | Batch store with upfront shape validation of every row. |
| `forgetByTag(tag, options?)` / `forgetCold(options?)` / `forgetAll(options?)` | Bulk soft-delete (or hard-erase with `{ hard: true }`). |
| `contradictions()` / `undoContradiction(a, b)` / `undoSupersede(old, new)` | List contradiction pairs, remove contradiction links, or undo a supersession (restoring the old memory). |
| `feedbackHelpful(id)` / `feedbackUnhelpful(id)` | Adjust importance by ±0.1 (clamped), returning the new value. |
| `recordSkillUsage(slug)` / `approveSkill(slug)` | Skill usage counter and approval flag. |
| `roomSummary(slug)` / `saveRoomSummaryDocument(slug)` | Deterministic type-grouped room digest; optionally stored as a searchable document. |
| `capture(input)` / `captureStatus()` / `extractQueueRun(options?)` | Queue raw conversation turns, then extract them into memories later (offline sentence splitting by default, or a custom extractor) under a budget with retries. |
| `provenance(id)` | Tamper-evidence report: stored `sourceHash` vs recomputed, wikilinks, timeline, edges, rooms. |
| `embedPending(limit?)` / `importDirectory(dir, options?)` | Fill deferred embeddings in portions; batch-import a directory tree (`.md`/pdf/docx/xlsx → documents, `.txt` → sentence extraction, `.jsonl` → importer) with `dryRun`/`asDoc`/`asMemory`/`deferEmbed`. |
| `skillLint(slug?)` / `skillSimilar(target, options?)` / `skillLedger(slug?, limit?)` | Structural skill checks (entry file, empties, duplicates, redactions), similar skills by mean chunk vectors, and the append-only skill audit ledger. |
| `captureSessions()` / `captureSessionTurns(sessionId)` | Capture-session summaries and per-session turn timelines (viewer-backed). |
| `extractAndRemember(text, options?)` | Extract atomic facts from free text (offline sentence splitting or a custom/LLM extractor) and store each as a memory. |

### Memory fields

`id`, `content`, `metadata` (free-form JSON), `tags`, `createdAt`,
`updatedAt`, `memoryType` (`fact`, `procedure`, `preference`, `decision`,
`context`, `note`, `insight`, `reference`, `event` — inferred when omitted),
`importance` (0–1, default 0.5), `pinned`, `author`, `authorType`
(`human` \| `agent`), `source`, `sourceType` (`user`, `url`, `file`,
`import`, `derived`, `system`, `unknown`), `slug`, `accessCount`,
`recallCount`, `lastAccessedAt`, `deprecatedAt`, `validFrom`, `validUntil`,
`entities` (string[], filterable), `category` (string | null, filterable),
`trustScore`/`trustTier` (provenance trust assigned at write; filter with
`recall({ minTrust })`), `sourceHash` (tamper-evident; see `provenance()`).
Content may carry `[[doc-slug]]` wikilinks, resolved to documents at write
time and attached to hits with `recall({ enrich: true })`.

Validation: content must be a non-empty string (≤100k chars), ≤20 tags
(≤50 chars each), importance within [0, 1].

### Rooms

Rooms are shared, named spaces with author attribution — several agents can
read and write the same room without manual sync:

```ts
await memory.createRoom('engineering', 'Team decisions');
await memory.remember({ content: 'We chose Redis for caching', room: 'engineering', author: 'alice' });
await memory.recall({ query: 'caching decision', room: 'engineering' });
memory.roomMemories('engineering');
```

`remember({ room })` creates the room on first use. Room slugs are
normalized to lowercase (`a-z0-9`, dot, underscore, hyphen; ≤64 chars).

`roomSummary(slug)` builds a deterministic digest (counts, top tags,
authors, and memories grouped by type — no LLM), and
`saveRoomSummaryDocument(slug)` stores that digest as a searchable
document. Recall can also widen its results along the relationship graph:
`recall({ relatedDepth: 1..3, relatedRelation? })` BFS-expands from the top
hits, with expanded hits scored at 0.75× their parent per hop.

## Documents

Documents live in their own tables, separate from memory recall:

```ts
const chunkIds = await memory.addDocument({
  pathOrBuffer: './manual.pdf',          // or a Buffer
  type: 'pdf',                            // 'pdf' | 'docx' | 'xlsx' | 'txt'
  parentChild: true,                      // small child chunks + large parents
  parentChunkSize: 1000,
  chunkSize: 200,
});

const hits = await memory.searchDocuments('deployment rollback procedure');
for (const hit of hits) {
  console.log(hit.document.title, hit.chunk.content);
  console.log('parent context:', hit.parentContent); // full parent text for child hits
}
```

Flat mode (default) stores plain chunks; parent-child mode embeds small
child chunks but returns the parent chunk's full text as context.
`getDocument(id)`, `listDocuments()`, and `deleteDocument(id)` manage the
corpus. Note: `clear()` does not delete documents — delete them explicitly.

Chunking is heading-aware: markdown sections (ATX `#`/`##`… and setext
`===`/`---` underlines) keep their heading on every chunk
(`chunk.heading`), and every chunk records exact `charStart`/`charEnd`
offsets into the stored document content, so
`document.content.slice(chunk.charStart, chunk.charEnd) === chunk.content`
(line endings are normalized to `\n` at ingest so offsets always match the
stored text).
The privacy policy applies to documents exactly as to memories: secrets in
the extracted text are masked before chunking/embedding (recorded as
`metadata.redacted` on the document), or refuse the document in `strict`
mode. Semantic chunk search uses a vec0 chunk index when available, with
the exact JS cosine fallback otherwise.

Documents form a hierarchy (max depth 10): pass `parentId` to
`addDocument()`, create text documents directly with `upsertDocument()`,
reparent with `moveDocument()` (cycle- and depth-guarded), and walk the
tree with `listDocumentChildren()`, `documentBreadcrumbs()`, and
`documentDescendants()`. `documentSimilar(target)` and
`documentDuplicates()` compare mean chunk vectors.

## Surfaces (CLI / MCP / HTTP)

The library ships three thin wrappers over the same engine — the library
remains the basis; every surface just decodes args and delegates:

```bash
# CLI (config via --db/--collection/--provider or RMEM_DB/RMEM_COLLECTION/RMEM_PROVIDER)
r-memory remember "Deploy v2.1 to staging at 3pm" --tags deploy
r-memory recall "when do we deploy?" --json
r-memory doc search "rollback procedure"
r-memory doctor

# MCP (stdio, for Claude Code / Cursor / any MCP client)
{ "mcpServers": { "r-memory": { "command": "r-memory-mcp" } } }

# HTTP (localhost-first; set RMEM_AUTH_TOKEN to require a bearer token)
r-memory-serve --port 8767
curl -X POST localhost:8767/recall -d '{"query":"deploy"}' -H 'content-type: application/json'
```

The HTTP server also speaks **MCP Streamable HTTP** (`POST /mcp`, JSON-RPC
2025-06-18) and accepts an optional `/api/v1` prefix on every route;
`GET /routes` lists the surface. Set `RMEM_READONLY_TOKEN` for a second
bearer token that may only read (write routes return 403; MCP write tools
are filtered out). On loopback binds, non-loopback `Host` headers are
rejected (DNS-rebinding guard), and write routes reject unknown fields.
Set `RMEM_SCHEDULER=1` to run background capture-extraction, lifecycle,
and dream timers in the server process. See `docs/http-tls.md` for
putting TLS in front of it.

Agent helpers: `r-memory onboard` wires every detected agent config
(Claude Code, Cursor, Codex), `r-memory connect <agent>` /
`disconnect <agent>` manage a single entry, `r-memory view` serves a
token-guarded read-only browser viewer on loopback, and
`r-memory upgrade` checks the latest GitHub release (`--apply` installs
it via your package manager). Release tarballs are published with
`SHA256SUMS.txt` signed via cosign (Sigstore keyless).

Claude Code lifecycle hooks: `r-memory connect claude-code --hooks`
installs SessionStart/UserPromptSubmit hooks (`r-memory hook
claude-session-start`) that inject recalled memories into fresh
sessions; `disconnect` removes exactly those entries.

Recall quality options: `recall({ jaccardWeight, mmrLambda })` adds an
additive lexical-overlap rerank and maximal-marginal-relevance
diversification over the candidate pool (both default off, both
explainable via `explain: true`). Every memory also carries a
lifecycle `tier` label (`hot`/`warm`/`cold` from the access signal).

Surfaces can be configured by file as well as flags/env:
`r-memory.toml` in the cwd (or `~/.config/r-memory/config.toml`, or
`$RMEM_CONFIG`) supplies db/collection/provider/ann/server defaults
with precedence flag > env > file. Secrets stay env-only.

MCP read tools wrap stored text in `<r-memory-stored-data>` fences (disable
with `RMEM_MCP_FENCE=0`); `RMEM_MCP_READONLY=1` refuses write tools.
Providers: `local` (default), `siglip`, `openai` (env `OPENAI_*`), and
`fake` (deterministic hash embedder for tests/scripts, no downloads).

## Skill library

Index a skill directory (text files such as `SKILL.md`) so agents can find
skill instructions semantically. Skill files are stored as documents with
`content_type='skill'` — they are searchable via `searchSkills()` and
never surface in ordinary `searchDocuments()` (or vice versa). The skill's
identity is a SHA-256 over every indexed file's path, length, and content;
re-indexing replaces the previous files.

```ts
await memory.indexSkillDirectory('./skills/harbor-deploy');
memory.listSkills();
memory.getSkill('harbor-deploy');
await memory.searchSkills('deploy rollback procedure');
```

## Capture queue

Queue raw conversation turns with no embedding and no LLM call, then turn
them into memories later under a budget. Privacy masking applies at
capture time (raw secrets never sit in the queue), and turns stuck in
`extracting` past their lease are reaped back to pending (or failed at
`maxAttempts`) at the start of each run:

```ts
memory.capture({ sessionId: 'chat-1', role: 'user', content: '...' });
memory.captureStatus();
await memory.extractQueueRun({ budget: 10 }); // offline extraction by default
```

Extraction goes through `remember()`, so privacy masking, tombstones, and
dedup apply. Pass a custom `extractor` for LLM-backed fact extraction;
failures retry until `maxAttempts`.

## Maintenance

| Method | What it does |
|---|---|
| `consolidate(summarizer, options?)` | Cluster near-duplicate memories and merge each cluster through your summarizer (stored before sources are deleted; failures keep sources and report via `onError`). Returns `{ clustersMerged, memoriesRemoved, memoriesAdded }`. |
| `dream()` | Maintenance pipeline: `lint → backlinks → dedup → contradict → orphans → compact → verify`. Phase failures are recorded, never abort the run. The `contradict` phase is deterministic (tag/token overlap + cosine band + polarity difference) and writes `contradicts` edges. |
| `orphans(options?)` | Edgeless, unpinned, low-importance memories (default threshold 0.15) with a 0–1 orphan score. |
| `prune(options?)` | Hard-deletes soft-deleted memories past the TTL (default 30 days); supports `dryRun`. |
| `recomputeImportance()` | Recomputes every active memory's importance from access signal, idle time (30-day half-life), and relationship degree. Pinned memories go to 1.0. Idempotent. |
| `agingPreview(options?)` / `agingCleanup(options?)` | Aged (default ≥90d), rarely-accessed (signal ≤3), unpinned memories, soft-deprecated under a per-cycle cap (default 1% of active, min 1, max 50), oldest first. |
| `lifecycleCycle(options?)` | Aging deprecation plus TTL pruning of deprecated memories (default 30d) in one call. |

Auto-linking runs on every `remember`: the top-20 neighbours get a
`similar_to` edge at cosine ≥ 0.80 and a `possible_duplicate` edge at
≥ 0.92 (best-effort; link failures never fail a write).

## Export / import

```ts
const jsonl = memory.exportJSONL();            // active memories, no vectors by default
const result = await other.importJSONL(jsonl); // { imported, skippedDuplicates, skippedTombstoned, skippedSecrets, errors }

const bundle = memory.exportAll();             // memories + rooms + edges + documents
await other.importAll(bundle);                 // vectors are rebuilt on import
```

## Sync, multi-tenancy & skill registry

Delta replication between stores (timeline-watermark based, idempotent,
per-field convergent merge for concurrent writers, file/HTTP
transports and a built-in scheduler), physical per-tenant isolation
(one SQLite file per tenant, registry with quotas/suspension and
per-tenant HTTP bearer tokens), and a
hash-verified, optionally Ed25519-signed directory registry with
remote upload/download for publishing/installing skills —
plus recall upgrades (`strategy: 'auto'`, `mmrLambda` diversification,
`jaccardWeight`, and a caller `rerank` hook). Full semantics, limits,
and the CLI/HTTP/MCP matrix: `docs/sync-multi-tenancy-registry.md`.

```ts
const watermark = memory.syncWatermark();
const delta = memory.exportDelta({ sinceSeq: watermark });
const result = await peer.importDelta(delta, { onConflict: 'newer-wins' });

const tenants = new TenantManager({ dir: './tenants', embeddingProvider });
tenants.createTenant('acme', { quotaMaxMemories: 10_000 });
await tenants.remember('acme', { content: '...' });

const registry = new SkillRegistry('./skill-registry');
await registry.publish('./skills/harbor-deploy', { version: '1.2.0' });
await registry.install('harbor-deploy', 'latest', './installed/harbor-deploy');
```

## Semantic cache

Query→response pairs cached by query-embedding similarity with per-entry
TTL (seconds): `setSemanticCache(query, response, ttlSeconds)`,
`getSemanticCache(query, threshold)`, `clearCache()`. Expired rows are
reaped on lookup and by `dream()`'s compact phase.

## Embedding providers

| Provider | Default model | Dimensions | Notes |
|---|---|---|---|
| `LocalTextEmbeddingProvider` | `onnx-community/embeddinggemma-300m-ONNX`, dtype `q4`, CPU | 768 | Lazy-loaded transformers.js pipeline; E5-family models get `query:`/`passage:` prefixes automatically. |
| `LocalSiglipEmbeddingProvider` | `Xenova/siglip-base-patch16-224`, dtype `fp32`, CPU | 768 | Joint text+image embeddings for multimodal collections; text and image queries share one space. |
| `OpenAIEmbeddingProvider` | `text-embedding-3-small` at `https://api.openai.com/v1` | 1536 | Any OpenAI-compatible endpoint via `baseURL`/`model`/`apiKey` (falls back to `OPENAI_API_KEY`); `timeoutMs` (default 30s), `maxBatchSize` (default 2048), `sendDimensionsParam`, injectable `fetchFn`. Over-long vectors are truncated+normalized; short ones are refused. |

Collections are **dimension-bound**: the first provider to open a collection
fixes its vector width, and reopening with a different width is a clear
error. Pass `dimensions` (and `modelName`) to the local providers to use
other models (e.g. e5-small at 384).

A custom provider only needs the `EmbeddingProvider` interface:
`dimensions`, `embedText`, `embedTexts`, `embedImage` (plus an optional
`identity` naming the embedding space).

**Persistent embedding cache.** Set `embeddingCachePath` in the engine
config to memoize embeddings in a standalone SQLite file across processes:

```ts
const memory = new RMemory({
  dbPath: 'agent.db',
  embeddingProvider: new LocalTextEmbeddingProvider(),
  embeddingCachePath: 'embed-cache.db', // texts embedded once, ever
});
```

`CachedEmbeddingProvider` can also wrap any provider manually.

## Privacy

Secrets are masked **before** embedding and storage — known token shapes
(private keys, AWS/GitHub/OpenAI keys, JWTs, bearer tokens), generic
`key = value` assignments (including Indonesian labels such as
`kata sandi`/`kunci api` and lowercase env names), and long mixed-case
high-entropy tokens become `[REDACTED:<kind>]`, with the kinds recorded
in `metadata.redacted` and a timeline event. Modes via
`privacy: 'mask' | 'strict' | 'off'` (default `mask`): `strict` refuses the
write with `SecretDetectedError`; `off` stores text verbatim.

Forgotten-as-wrong values are tombstoned by content hash: every later write
of the same normalized value is refused with `RejectedValueError` until
`removeTombstone(content)` clears it.

## Storage & migration

- One SQLite file per `dbPath`; collections (`collectionName`, default
  `memories`) get their own prefixed tables inside it.
- WAL mode with `synchronous = NORMAL`: commits are atomic without an
  fsync per transaction.
- Schema v9 migrates earlier databases in place on open: a denormalized
  `tags_text` column joins the FTS index (content + tags + type become
  keyword-searchable), chunks gain char offsets and a vec0 chunk index,
  typed columns/tags/types are backfilled from metadata, legacy
  document-as-memory rows are moved into the document tables, the
  capture-queue/skill-registry/document-hierarchy columns are added,
  composite scale indexes serve list/count walks without sorting, and an
  int8-quantized shadow index backs quantized recall, and (v9) entities,
  category, trust score, and source hash columns are backfilled from
  metadata/provenance fields. No data loss by design. Point-in-time recall (`at`) also intersects each memory's
  `validFrom`/`validUntil` interval. Full export bundles (v4) carry
  tombstones, timeline, capture queue, and the skill registry alongside
  memories/documents; v3 bundles still import.
- List walks can keyset-paginate (`listPage` with an opaque cursor) or
  stream (`iterateMemories`, `iterateWithEmbeddings`); deep-offset pages
  no longer scan-and-discard. When both ANN and quantized recall are
  configured, ANN wins for candidate generation.
- Vector tables are a rebuildable index over the embedding BLOBs; the BLOBs
  are the source of truth, so fallback↔native mode switches lose nothing.
- `readOnly: true` opens an existing database without write access: reads
  work (access counters simply stop updating), write verbs throw
  `ReadOnlyError`. The in-memory recall cache also self-invalidates when
  another connection commits writes (SQLite `data_version` check).

## Examples & tests

```bash
bun run build           # tsc → dist/
bun test                # 250 tests (bun:test, no model downloads)
bun run test:node       # Node + better-sqlite3 smoke over dist/
bun run bench           # latency/throughput harness (fake embedder, counts 100,1000,10000)
bun run eval:quality    # paraphrase recall@1/@5 with the real local model (52 planted pairs)
bun run eval:longmemeval # LongMemEval-S retrieval harness (see benchmarks/longmemeval/)
bun run eval:locomo     # LoCoMo evidence-retrieval harness (see benchmarks/locomo/)
RMEM_REAL_MODEL=1 bun run smoke:model   # opt-in real local model round-trips (text + SigLIP)
bun run example         # text + multimodal demo (downloads models on first run)
bun run example:document
bun run example:advanced
bun run example:ultimate
```

Examples import from `dist/`, so run `bun run build` first.

## Approximate search (ANN)

Exact search (sqlite-vec brute-force, JS fallback) is the default for
small corpora; at 20,000+ embedded memories the HNSW index enables
automatically (`ann: 'auto'`, the engine default — force with
`ann: true`, or `RMEM_ANN=1` on the CLI/MCP/HTTP surfaces): candidate generation uses a
usearch HNSW index (int8-quantized, persisted next to the database and
rebuilt from the embedding BLOBs when missing/corrupt), then candidates
are rescored with exact cosine — returned distances are exact, only
candidate generation is approximate. Measured at 100k memories (384d,
fake embedder): vector recall ~341ms → ~32ms, single-remember auto-link
~389ms → ~43ms, at the cost of slower bulk inserts (~625/s vs ~2,100/s
store-level) and a one-time index build on first enable. When the native
usearch module is unavailable, everything transparently falls back to
exact search.

## Limitations

- sqlite-vec `vec0` is a brute-force index (exact search), not an ANN index;
  it is fast at the scales this library targets, and the JS fallback is exact
  at any size. (Opt-in ANN above trades exact candidate generation for
  speed at large scale.)
- Chunk sizes are in **characters**, capped at ~4 chars per model token
  when the provider declares `maxSeqLen`.
- On purely paraphrased queries (no shared keywords), the lexical leg is
  mostly noise: in our 40-pair paraphrase eval the `vector` strategy
  scored recall@1 97.5% vs `fusion` 32.5% (both 90–100% @5). `fusion`
  remains the default because it wins on mixed keyword+semantic corpora
  (LongMemEval-style), but for paraphrase-only workloads consider
  `strategy: 'vector'` for sharper top-1 ranking. `strategy: 'auto'`
  picks per query (vector when the lexical and vector top hits disagree
  outright, else fusion); see `docs/sync-multi-tenancy-registry.md`.
  See also `scripts/quality-eval.mjs`.
- A string recall query is always a *text* query; image queries must pass
  `Buffer`/`Uint8Array` data.
- `count()` counts active (non-deprecated) memories; use `stats()` for the
  full picture including deprecated rows.

## License

ISC
