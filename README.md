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

### Memory fields

`id`, `content`, `metadata` (free-form JSON), `tags`, `createdAt`,
`updatedAt`, `memoryType` (`fact`, `procedure`, `preference`, `decision`,
`context`, `note`, `insight`, `reference`, `event` — inferred when omitted),
`importance` (0–1, default 0.5), `pinned`, `author`, `authorType`
(`human` \| `agent`), `source`, `sourceType` (`user`, `url`, `file`,
`import`, `derived`, `system`, `unknown`), `slug`, `accessCount`,
`recallCount`, `lastAccessedAt`, `deprecatedAt`, `validFrom`, `validUntil`.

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

## Maintenance

| Method | What it does |
|---|---|
| `consolidate(summarizer, options?)` | Cluster near-duplicate memories and merge each cluster through your summarizer (stored before sources are deleted; failures keep sources and report via `onError`). Returns `{ clustersMerged, memoriesRemoved, memoriesAdded }`. |
| `dream()` | Maintenance pipeline: `lint → backlinks → dedup → contradict → orphans → compact → verify`. Phase failures are recorded, never abort the run. The `contradict` phase is reported `skipped` (it needs a judgment call this engine deliberately does not fake). |
| `orphans(options?)` | Edgeless, unpinned, low-importance memories (default threshold 0.15) with a 0–1 orphan score. |
| `prune(options?)` | Hard-deletes soft-deleted memories past the TTL (default 30 days); supports `dryRun`. |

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
`dimensions`, `embedText`, `embedTexts`, `embedImage`.

## Privacy

Secrets are masked **before** embedding and storage — known token shapes
(private keys, AWS/GitHub/OpenAI keys, JWTs, bearer tokens) and generic
`key = value` assignments become `[REDACTED:<kind>]`, with the kinds recorded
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
- Schema v3 migrates v2 (and pre-v2) databases in place on open: typed
  columns are added, tags/types backfilled from metadata, legacy
  document-as-memory rows moved into the document tables, and the FTS index
  rebuilt over existing rows. No data loss by design.
- Vector tables are a rebuildable index over the embedding BLOBs; the BLOBs
  are the source of truth, so fallback↔native mode switches lose nothing.

## Examples & tests

```bash
bun run build           # tsc → dist/
bun test                # 85 tests (bun:test, no model downloads)
bun run example         # text + multimodal demo (downloads models on first run)
bun run example:document
bun run example:advanced
bun run example:ultimate
```

Examples import from `dist/`, so run `bun run build` first.

## Limitations

- sqlite-vec `vec0` is a brute-force index (exact search), not an ANN index;
  it is fast at the scales this library targets, and the JS fallback is exact
  at any size.
- Chunk sizes are in **characters**, not tokens.
- A string recall query is always a *text* query; image queries must pass
  `Buffer`/`Uint8Array` data.
- `count()` counts active (non-deprecated) memories; use `stats()` for the
  full picture including deprecated rows.

## License

ISC
