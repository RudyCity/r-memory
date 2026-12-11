# Scaling r-memory toward 1M+ memories: design notes & evidence

Status: **Workstreams 1–6 implemented; 1M bench gate run; WS3–WS7
completion pass done** (this document records the baseline, the
decisions, and measured before/after numbers). Workstream 4's batch
auto-linking and the HNSW ANN backend landed concurrently in
v3.5–v3.7.1. Remaining open items vs the SLO table: 1M ANN bench
(insert-dominated hours; 100k ANN measured instead), deep-offset/cursor
page latency at extreme depth, insert throughput at extreme depth,
LSH/MinHash blocking beyond the tag gate, and hot/cold tiering
(deferred by design, see WS6). Nothing in this pass changes the public
API contract: all new surface is additive, and schema v6 → v7 → v8 is
a lossless in-place migration chain.

Methodology for every number below: `scripts/bench.mjs` (deterministic
fake embedder, 384-dim hash vectors, no model inference counted anywhere).
Corpus: spread `created_at` with same-ms groups (rowid tie-breaks),
cycling `memoryType`, tags, pseudo-random importance, ~0.1% pinned,
~10% deprecated. Storage timings exclude embedding-provider time.

## Baseline (Tahap 0, schema v6, before WS1/WS2)

Measured at 100k memories (`node scripts/bench.mjs 100,10000,100000`):

| Operation | @10k | @100k |
|---|---:|---:|
| `list` page 1000 @ offset 0 | 79 ms p95 | **766 ms p95** |
| `list` page 1000 @ offset 10k | — | 631 ms p95 |
| `count(type)` | 1.3 ms | **119 ms** |
| `recall` (hybrid, limit 5) avg | 35 ms | 316 ms |
| `recall` vector leg avg | 28 ms | 279 ms |
| `remember` single p95 | 33 ms | 352 ms |
| `rememberMany` 1000 items | 31 s | 297 s |
| DB size per memory (@384d) | 4.0 KB | 4.0 KB |
| Bulk insert (`insertMemories`) | 3,452/s | 2,584/s |

`EXPLAIN QUERY PLAN` (v6) for the hot shapes:

- list recent: `SEARCH ... USING INDEX idx_deprecated (deprecated_at=?) | USE TEMP B-TREE FOR ORDER BY` — every page filtered ~90k rows and sorted them, then discarded all but 1000.
- list type+recent, list importance: same pattern (single-column index + temp sort).
- count active: covering via the deprecated index (fine). count type: 20k scattered lookups (slow).

Top bottlenecks, ranked: (1) list/count plan shape — no index provides the
requested order, so every page pays a full active-set sort; (2) exact
vector scan is linear (28 ms @10k → 279 ms @100k) and dominates recall and
per-item auto-linking; (3) `rememberMany` paid one full-corpus neighbour
scan per item; (4) embeddings are stored twice (BLOB column + vec0 copy),
~4 KB/memory all-in at 384 dims ⇒ ~4 GB at 1M.

## Workstream 1 — pagination & streaming (implemented)

- `listPage({ cursor, limit, order, ...filters }) → { items, nextCursor, hasMore }`
  on the engine, `listPageMemories(scope, { cursor, limit })` on the store.
  Keyset continuation on the full sort key plus `rowid` tie-breaker for
  `recent`/`oldest` (`created_at, rowid`) and `importance`
  (`pinned, importance, created_at, rowid`). Cursor is opaque base64url
  JSON, bound to its order (mismatch ⇒ `RangeError`, garbage ⇒ `TypeError`).
  `hasMore` comes from a `limit+1` probe — no `COUNT(*)` per page.
  Importance order gained an explicit `rowid DESC` final tie-breaker in
  `list()` too (previously unspecified among exact ties), which is what
  makes cursor walks and offset walks byte-identical.
- `iterateMemories(scope, batchSize)` — sync generator (store) / async
  generator (engine) paging by cursor; bounded memory.
- `iterateWithEmbeddings(filter, batchSize)` — batched replacement for
  `getAllWithEmbeddings()` (which is kept unchanged); rowid-ordered pages.
- `exportJSONLStream({ withEmbeddings, batchSize })` yields one JSONL line
  per entry from a batched scan (`store.iterateExportEntries`);
  `importJSONLStream(lines)` consumes any sync/async line iterable with
  per-line accounting identical to `importJSONL`. The materialized
  `exportAll`/`importAll` bundle shape is unchanged (inherently a
  snapshot object); the JSONL stream is the scalable path.
- Tests: `tests/scale-pagination.test.ts` proves cursor walks ≡ offset
  walks for all orders at page sizes 1/37/250, under type/tag/metadata
  filters, deprecated visibility, invalid/cross-order cursors, iterator
  and export-stream equivalence, and a stream→import round-trip.

## Workstream 2 — indexes & query plans (implemented, schema v7)

New composite indexes (migration `migrateToV7`, plus one-time `ANALYZE`;
the superseded single-column `idx_..._deprecated` is dropped — the new
composite covers it by prefix):

- `(deprecated_at, created_at DESC, rowid DESC)` — recent/oldest walks and
  keyset continuations (the `deprecated_at` prefix is constant per walk),
  plus deprecated-range lifecycle scans.
- `(memory_type, created_at DESC, rowid DESC) WHERE deprecated_at IS NULL`
  — type-filtered pages and active type counts.
- `(pinned DESC, importance DESC, created_at DESC, rowid DESC) WHERE deprecated_at IS NULL`
  — importance pages without a sort step (picked once planner stats
  reflect the data; after a fresh bulk load, run `ANALYZE` — migration-time
  stats describe the pre-existing rows, which is the common case).

After (@100k, same harness/generator):

| Operation | Before | After |
|---|---:|---:|
| `list` page 1000 @0 | 766 ms | **12 ms** |
| `list` page 1000 @10k | 631 ms | 12 ms |
| `list` page 1000 @80k (offset) | — | 20 ms |
| `listPage` @80k depth (cursor) | n/a | 33 ms |
| `count(type=fact)` | 119 ms | **1.1 ms** |
| `count(all active)` | 5 ms | 11–16 ms (same covering-index class) |
| Bulk insert | 3,452/s @10k | 2,308/s @10k (index maintenance cost) |

Plans are now `SEARCH ... USING INDEX idx_dep_created/type_recent` with
no `USE TEMP B-TREE` on the measured shapes. `count(filter)` shares
`scopeWhere` with `list(filter)`, so counts use the same indexes.

### Planner trap found & fixed (important)

Adding `idx_dep_created` + `ANALYZE` made the query planner drive the
vector join from `memories_memories` and rescan the vec0 table **per row**
(`SCAN v VIRTUAL TABLE` inside the memories loop): 8.5 s vs 33 ms for
100 MATCH queries at only 300 rows — a ~250× regression on `recall`,
`remember` auto-linking, and consolidation. Fix, applied to every
MATCH-driven join (`queryVector`, `queryLexical`, cache lookup, document
vec/FTS search): `CROSS JOIN ... NOT INDEXED ON rowid = rowid` pins the
vec/FTS table as the driving side and forces a rowid PK lookup into the
base table. Semantics are unchanged; the plan is now planner-proof
regardless of future indexes/statistics. Measured after the fix:
`remember` ×300 = 728 ms (vs 591 ms pre-v7 — the honest index-write cost),
consolidate = 709 ms (vs 704 ms).

## Workstream 3 — vector search: int8 candidate generation (implemented, opt-in)

Exact sqlite-vec (`vec0`, brute-force cosine; the installed extension
v0.1.9 exposes no IVF/HNSW) measured: 28 ms @10k, 279 ms @100k (limit 5,
384d). The curve is linear ⇒ ~2.8 s projected at 1M, versus the 300 ms
SLO. Implemented in schema v8 (additive):

- `vec_quantized_memories_<collection>`: a `vec0` shadow table of
  `int8[dim]` vectors (1 byte/dim), dual-written on insert/update/delete
  and backfilled on open/migration via `vec_quantize_int8(blob, 'unit')`.
  Backfill is a batched JS loop — vec0 rejects table-sourced
  `INSERT...SELECT` into an int8 column, while the parameterized form
  (also used on the write path) is accepted.
- `store.queryVectorQuantized(query, limit, scope, { candidateK })`:
  MATCH against the shadow index (adaptive widening for filtered scopes,
  same `CROSS JOIN ... NOT INDEXED` planner pinning as the exact path),
  then exact float32 rescoring of the candidate pool. Returned distances
  are exact; only candidate generation is approximate. Falls back to the
  exact path when the extension/shadow is unavailable.
- `recall({ quantized: true, quantizedCandidates })` opts the recall
  vector leg in; default remains exact search. The recall cache key
  includes the quantized mode.

Quality gate (`tests/quantized-recall.test.ts`, clustered fixture,
600×64d, 30 queries): **recall@10 = 1.000 and top-1 30/30** at the default
candidate pool and down to candidateK=100; at candidateK ≥ corpus size
the ranking and distances reproduce the exact search precisely. Caveat:
well-separated clusters are an easy fixture — int8 error is small
relative to inter-cluster gaps. Real-embedding loss must be measured
with `scripts/quality-eval.mjs` before quantized mode is made default;
it stays opt-in until then. Note the shadow costs +1 byte/dim/row on top
of the float32 BLOB + float vec0 copies (the BLOB remains the source of
truth for rescoring); its payoff is candidate-scan bytes/time, not
storage. Still future: partition-scoped candidate caps, `deadlineMs`
budgets, per-leg `explain` output.

Measured speed (bench harness, limit 5): quantized vs exact vector
recall = 199 ms vs 246 ms avg @100k (1.24×) and 1,940 ms vs 2,469 ms
@1M (1.27×; hybrid recall 2,824 ms). The int8 scan is still a linear
brute-force pass over the shadow table — quantization shrinks bytes
scanned 4× but vec0's per-row distance work does not shrink
proportionally. Quantized mode therefore does **not** meet the 300 ms
SLO at 1M; it is a modest constant-factor win with exact rescoring.

The HNSW ANN backend (usearch, landed in v3.6.0/v3.7.1 as
`ann: true | 'auto'`, auto at ≥20k embedded rows; ANN takes precedence
over the quantized shadow and results are rescored exactly) measured
at 100k with the same harness (`RMEM_BENCH_ANN=1`): vector recall
**267 ms → 35 ms avg (7.7×)**, hybrid recall 306 ms → 92 ms,
single `remember` p95 339 ms → 89 ms (neighbour search uses ANN);
costs: insert throughput 1,420/s → 684/s (index maintenance on the
write path) and RSS 274 MB → 448 MB at 100k. ANN search cost grows
sublinearly, so 1M vector recall plausibly lands far below the exact
2.8 s — but the 1M ANN run has not been measured (insert-dominated,
hours); do not quote it as met until it has. Partition-scoped ANN
indexes were evaluated and rejected for now: the existing adaptive
widening (k×3 until enough scoped hits survive) bounds filtered-ANN
cost without per-room index proliferation/staleness complexity.

Also implemented: per-stage `explain` (already present) and a
cooperative `recall({ deadlineMs })` budget — legs not yet started by
the deadline are skipped, gathered candidates still rank, and
deadline-truncated candidate sets are never cached under the plain
key. `recallUnified` forwards the budget to the memory leg.

## Workstream 4 — write path (landed in v3.5, `c1e88d7`)

Batch-aware auto-linking: `remember({ autoLink })` /
`rememberMany(inputs, { autoLink })` with `'batch'` (intra-batch, new
default), `'full'`, `false`; `autoLinkSimilar()` rebuilds edges on demand;
JSONL import skips per-row scans. Measured in that change and re-measured
here: `rememberMany(1000)` @10k corpus 34.3 s → 6.6 s (4.8 s in this
session's bench run). Single `remember` pays one neighbour search
(exact, or ANN when enabled — 89 ms p95 @100k measured with ANN vs
339 ms exact).

Capture queue (implemented): `extractQueueRun({ concurrency })` runs a
worker pool over claimed observations (default 1 = sequential; one
failing observation never stops the batch), `maxPendingExtracting`
gates claiming when other workers already hold enough in-flight rows,
results carry `remainingPending` + `durationMs`, and enqueue
backpressure is available via `captureMaxPending` config (throws at
cap; duplicate turns exempt). Queue depth by status was already exposed
via `captureStatus()`.

## Workstream 5 — maintenance at scale (streaming + resumable consolidate)

Implemented: `consolidate`, `orphans`, `pruneDeprecated`,
`recomputeImportance`, `agingPreview/Cleanup`, `findContradictions`
(first-N cap streamed), dream `lint` phase, `repairStore` re-embed,
`autoLinkSimilar`, `forgetByTag`/`forgetAll`, and `buildRoomSummary` all
stream in bounded batches (500/page) via the WS1 iterators instead of
materializing the corpus or a `MAX_LIMIT` window. Result/order semantics
are preserved (existing equivalence + maintenance suites green); the one
documented nuance is aging candidate tie-order among equal `created_at`
(streamed oldest-first by `(created_at, rowid)`).

`consolidate` additionally supports:

- `onProgress` per batch, cooperative `AbortSignal` cancellation, and
  `batchSize` control.
- Checkpoint/resume: with `checkpointJob` set, the last completed rowid
  is persisted to `rmemory_maintenance_checkpoints` after each batch
  (and before an abort throws); `resume: true` continues after it and
  the checkpoint is cleared on success. Re-entry is idempotent — merged
  sources are already deleted, summaries are skipped by their
  `_isConsolidated` flag, and at most one interrupted batch is
  re-examined. Proven by `tests/maintenance-streaming.test.ts`
  (abort mid-run → resume → identical totals to an uninterrupted run).

Also implemented: `store.iterateEdges(batchSize)` keyset-pages edges in
PK order with `store.hasEdge` point probes, replacing the
`listAllEdges(MAX_LIMIT)` materialization in dream `backlinks`/`dedup`
and `contradictionsOf` (bounded memory past 10k edges; dream remains
idempotent — reverses are written immediately and seen by later
probes). `findContradictions` candidate pairs now come from tag
postings (exact-preserving: passing pairs must share a tag, so no
false negatives) instead of the full cross product, in the original
output order; it remains capped by `contradictMaxMemories` by design.
LSH/MinHash blocking beyond the tag gate is still future work.

## Workstream 6 — storage & tuning notes

- Size: ~4.1 KB/memory @384d float32 (BLOB 1.5 KB + vec0 copy 1.5 KB +
  content/metadata/indexes; the int8 shadow adds ~0.4 KB). Dual storage
  is the price of rebuildable vec indexes; quantized-at-rest primaries
  would roughly halve it but rescoring needs the float BLOBs, which stay
  the source of truth. Hot/cold tiering (deprecated rows keep BLOBs
  today) is future work — the partial indexes already keep cold rows out
  of hot paths.
- **Page-cache cliff (fixed)**: with SQLite's default ~2MB cache, bulk
  insert throughput collapsed superlinearly — measured per-10k-chunk
  rates decayed 929/s → 97/s by 100k rows (and the first 1M bench run
  stalled at ~120/s around 230k rows). The working set (id/type/hash/
  session indexes + v7 composites + vec/vecq shadows + FTS) thrashes a
  2MB cache; intermediate sizes only move the cliff (16MB cliffs at
  ~30k rows, 32MB at ~50k; `mmap_size` does not fix the write-side
  cliff). Default is now `cache_size = -64000` (64MB ceiling/connection,
  grown on demand so small DBs are unaffected): re-measured curve
  2164/s → 1529/s at 100k with no cliff. At 1M-row depth the working
  set (4.3GB DB) eventually exceeds even 64MB and inserts decay again
  (1M run averaged 60/s; the second half ran at a few dozen/s) — the
  cliff is postponed, not eliminated. Levers remaining: larger cache
  defaults for bulk-load entry points, fewer maintained indexes per
  row, or batch-size-aware checkpointing during mass import. Any
  default change needs fresh before/after rows at 1M.
- Pragmas today: WAL, `synchronous=NORMAL`, `busy_timeout=5000`,
  `cache_size=-64000`. `page_size`/`mmap_size` changes remain unmeasured
  and unchanged.
- `stats()` exposes counts incl. deprecated/tags/edges/rooms/documents,
  plus `databaseBytes` (page_count × page_size) and `indexBytes`
  (dbstat sum over indexes; `null` when the driver build lacks dbstat).
- Tuning experiments executed and rejected with data: 256MB cache and
  `wal_autocheckpoint=10000` showed no win over the 64MB default at
  100k (1262/s and 1074/s final-chunk vs 1529/s default). Hot/cold
  tiering (stripping embeddings of long-deprecated rows) remains a
  documented deferral: deprecated rows are already excluded from hot
  paths by partial indexes, and stripping vectors changes
  include-deprecated recall semantics — it needs a product decision on
  retention guarantees plus a restore path, not just storage code.

## Workstream 7 — gates

- Full suite: 201 tests green (`bun test`), including the scale tests
  (pagination/streaming equivalence, v6→v7→v8 fixture migration incl.
  read-only open of a v6 file and newer-schema refusal, quantized
  recall@10 gate, consolidate abort/checkpoint/resume equivalence).
- **1M bench gate: run** (`node scripts/bench.mjs 1000000`, schema v8,
  64MB cache default; the first attempt with the old ~2MB cache stalled
  at ~120 inserts/s around 230k rows — see WS6). Measured at 1M:
  DB 4,328 MB (4,539 B/memory), RSS 288 MB.

  | Operation @1M | Measured | SLO | Verdict |
  |---|---:|---:|---|
  | `list` page1000 @0 | 21 ms p95 | <50 ms | ✅ |
  | `list` page1000 @100k | 33 ms p95 | <50 ms | ✅ |
  | `list` page1000 @500k (offset) | 80 ms p95 | <50 ms | ❌ (offset scan grows with depth) |
  | `listPage` cursor @~800k | 111 ms p95 | <50 ms | ❌ (flat-ish but above target; fetched with content+tags) |
  | `count(all)` | 48 ms p95 | <50 ms | ✅ (borderline) |
  | `count(type)` | 14 ms p95 | <50 ms | ✅ |
  | `recall` exact (limit 5) | 2,824 ms avg | <300 ms | ❌ (linear scan, as projected) |
  | `recall` quantized (limit 5) | 1,940 ms avg | <300 ms | ❌ (only ~1.4× faster; still a linear scan) |
  | `remember` single | 2,488 ms p95 | <100 ms | ❌ (per-item exact neighbour scan at 1M) |
  | `rememberMany` 1000 (batch mode) | 89.6 s | measured | at-depth insert cost dominates |
  | Bulk insert (avg over 1M) | 60/s | — | ❌ cliff returns at extreme depth (see WS6) |

  Reading: list/count SLOs hold for shallow-to-mid depths and miss only
  at extreme depth; the 100k run on the same code (list@0 19 ms,
  cursor@80k 27 ms, insert 1,706/s, `rememberMany` 5.9 s vs 297 s
  baseline) shows the practical envelope. Vector recall at 1M does not
  meet SLO in either mode — int8 candidates are still a brute-force
  scan (vec0 0.1.9 has no IVF/HNSW); partitioning by room/collection or
  an approximate index are the remaining levers, gated on recall@k.
  Insert throughput at depth remains cache-bound: even 64MB eventually
  cliffs against a 4.3GB working set (next lever: larger cache and/or
  fewer maintained indexes per row — measured, not guessed).
- Regression budget: no core operation may regress >20% without written
  justification. Recorded exceptions in this pass: bulk insert −33% at
  10k (three indexes maintained per row; buys 64× list / 100× count-type),
  `count(all)` within noise of the same covering-index class.

## Compatibility & migration

- Additive only: `list({ offset })`, `getAllWithEmbeddings()`,
  `exportJSONL()`, `importJSONL()`, `exportAll()` behavior unchanged.
- Schema v7 migration is in-place and lossless (DDL only + `ANALYZE`);
  v6 fixture test in `tests/scale-schema-v7.test.ts`. Older binaries
  refuse v7 databases (existing newer-schema guard) — upgrade path is
  one-way, as with previous versions.
- One ordering clarification: `importance` list order now has an explicit
  `rowid DESC` tie-breaker (previously unspecified among exact ties).
