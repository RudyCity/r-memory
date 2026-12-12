# Sync, multi-tenancy, skill registry & memory handling (v3.11 working notes)

Status: implemented additively on top of v3.10.0 — no schema migration, no
breaking API change. This document records the semantics and the honest
limits of each piece.

## 1. Delta sync (`src/core/sync.ts`)

The append-only timeline is the change log. Every mutation appends an
event with a monotonic `seq`, which makes replication simple:

- `mem.syncWatermark()` → highest timeline seq assigned so far.
- `mem.exportDelta({ sinceSeq })` → `{ version: 1, sinceSeq, untilSeq,
  upserts, deletes }`. `upserts` carry the *current full state* of every
  memory touched after the watermark (soft-deleted memories included,
  with `entry.deprecatedAt` set; the deletion time is used as the
  version clock). `deletes` carry hard-delete markers for rows that no
  longer exist. `untilSeq` is the resume watermark for the next call;
  scanning is capped by `eventLimit` (default 1,000,000 events) and
  resumes from `untilSeq`.
- `mem.importDelta(delta, { onConflict, deferEmbed })` applies idempotently:
  - state-identical rows (content hash + tags + metadata + flags) skip —
    re-importing a delta is a no-op;
  - divergent rows follow the policy: `newer-wins` (default, later
    `updatedAt` wins; ties keep local), `incoming-wins`, `local-wins`,
    or `error` (throws `SyncConflictError`, code `CONFLICT`);
  - per-row privacy/tombstone refusals under the *local* policy are
    collected into `errors` and do not abort the batch;
  - vectors are re-embedded unless the delta carries embeddings
    (`exportDelta({ withEmbeddings: true })`, same dimensions required,
    otherwise silently re-embedded).

Limits, plainly: merge is per-field LWW (see below), not a
multi-value register — same-field concurrent edits still resolve to
one deterministic winner. Hard deletes are not convergent against
concurrent edits (a delete arriving after an edit wins; an edit delta
arriving after the delete resurrects the row) — use soft deletes for
convergent workloads. Scheduling/retries beyond the built-in loop
below are the caller's job.

### Transport, runner, scheduler

`SyncTransport` (`send` / `receive(sinceSeq)` / optional `ack`) has two
implementations: `FileSyncTransport` (shared-filesystem mailbox;
`ack` deletes applied delta files) and `HttpSyncTransport` (peer
`r-memory-serve`: push = `POST /sync/import`, pull = `POST
/sync/export`). `syncPushOnce` / `syncPullOnce` / `syncOnce` drive a
transport against persisted watermarks (`FileSyncWatermarkStore`,
default `<dbPath>.sync-state.json`; `MemorySyncWatermarkStore` for
ephemeral setups). The pulled watermark only advances after all
received deltas applied, so a crash mid-pull re-applies idempotently.

`mem.startSync(transport, { intervalMs, watermarkStore })` (and
`startSyncScheduler` standalone) runs the loop on an unref'd timer that
never stacks ticks. `r-memory-serve` and `r-memory-mcp` auto-start it
from the environment (`RMEM_SYNC_PEER_URL` [+ `RMEM_SYNC_PEER_TOKEN`]
or `RMEM_SYNC_DIR` [+ `RMEM_SYNC_SEND_DIR`] mailbox, optional
`RMEM_SYNC_STATE`, `RMEM_SYNC_INTERVAL_MS` default 60000). CLI:
`sync push|pull|run (--dir <mailbox> | --peer-url <url>)`. MCP tools:
`sync_status` (read), `sync_push`, `sync_pull` (gated like tenants).

### Convergent per-field merge for concurrent writers

Version-2 deltas carry **per-field version clocks** (`fieldVersions`),
stamped on the write path into `metadata._syncFields` (rows predating
the stamp reconstruct clocks from their `updated` timeline events;
the `deleted` pseudo-field clock always takes the freshest of stamp /
`deprecatedAt` / delete-restore timeline events). Merge is then a
state-based LWW register per field (content, tags, metadata, type,
importance, pinned, author…, validity, entities, category, deleted):
concurrent edits to *different* fields merge; same-field divergence
resolves by (clock, value-hash) — a deterministic total order per
field, so application is commutative and idempotent and peers converge
regardless of import order, including exact-timestamp ties (counted as
conflicts). A soft-delete racing an edit therefore converges to
"edited content, still deleted" instead of either wholesale outcome.
The apply path **pins the merged clocks** (`_syncFields` + `updatedAt`
via the store patch) rather than stamping import time, which is what
makes convergence survive multiple hops. `error` policy throws when
both sides changed the same field. Version-1 deltas (no clocks) keep
the previous whole-row total-order merge.

Caveats: `metadata` merges through the engine update path (shallow
key merge, as before); tag rename/delete administration and other
direct store writes do not stamp field clocks. `_syncFields` is
visible in exported metadata by design (it is the version state).

## 2. Multi-tenancy (`src/core/tenants.ts`)

`TenantManager({ dir, embeddingProvider })` owns a directory:

```
<dir>/registry.db     tenant metadata, status, quotas (SQLite)
<dir>/<slug>.db       one full RMemory store per tenant
```

Isolation is physical — separate files, so a tenant can be backed up,
moved, or erased independently (`deleteTenant` closes the engine,
drops the registry row, and removes `<slug>.db*` including WAL/ANN
sidecars).

Enforcement points:

- **Suspension** is enforced everywhere through the manager:
  `manager.memory(slug)` and `manager.remember(...)` throw
  `TenantSuspendedError` (`TENANT_SUSPENDED`, HTTP 403) for suspended
  tenants.
- **Quota** (`quotaMaxMemories`) is enforced by `manager.remember()`
  (`QuotaExceededError`, `QUOTA_EXCEEDED`, HTTP 409). The raw engine
  from `manager.memory(slug)` is the documented operator escape hatch
  and bypasses the quota check.
- One manager process per directory is the supported topology. Two
  managers over the same directory in one process are not coordinated
  (each caches its own engines); across processes, SQLite WAL locking
  applies exactly as it does for shared collection files today.

HTTP tokens: tenant routes are gated by the server's bearer tokens.
On top of the admin token (operator scope) and the read-only token,
**per-tenant tokens** (`tenantTokens` server option, env
`RMEM_TENANT_TOKENS=acme:tok,beta:tok2` on `r-memory-serve`) scope a
caller to exactly one tenant: `GET /tenants` filtered to its own
record, `GET /tenant/stats` and `POST /tenant/remember` for its own
slug only; operator routes (create/suspend/reactivate/delete) and all
global routes answer 403 `tenant_token_scope`. Tenant tokens are an
HTTP-surface feature; the stdio MCP transport is single-operator by
construction and has no token concept. Enable tenancy with
`RMEM_TENANT_DIR` on `r-memory-serve` / `r-memory-mcp` / `r-memory
view`; routes answer 503 when unset.

## 3. Skill registry (`src/core/registry.ts`)

Directory-based, transport-agnostic registry:

```
<root>/<name>/<version>/manifest.json   files[] with sha256 + size
<root>/<name>/<version>/files/<path>
```

- `publish(dir, { name, version, force })` snapshots a skill directory
  (`.git` skipped, 10k files / 64 MiB per file caps), refuses to
  overwrite an existing version unless `force`, and derives the
  description from `SKILL.md`/`README.md`.
- `install(name, version|'latest', targetDir)` **verifies every file's
  SHA-256 against the manifest before writing anything**; unsafe paths
  in a manifest are refused. Semver ordering is numeric
  (`1.10.0 > 1.2.0`), prereleases sort before their release.
- `yank(name, version)` keeps the entry auditable but installs refuse
  it unless `allowYanked`; `latest` resolution skips yanked versions.
- **Signing**: `publish(..., { signingKeyPem })` Ed25519-signs the
  canonical manifest (`generateRegistrySigningKey()` mints a pair;
  the manifest carries `publicKey` + `signature{keyId,value}`, keyId =
  SHA-256 fingerprint of the SPKI key). `install(...,
  { trustedPublicKeys, requireSignature })` verifies whenever trusted
  keys are supplied and refuses unsigned manifests under
  `requireSignature`; hash verification always runs either way. A
  present signature with no trusted keys is *not* trusted by default —
  supply pins explicitly.
- **Upload + remote transport**: `POST /registry/upload` (admin token,
  base64 entries over the existing 10 MB body cap) publishes without
  touching the server filesystem; `GET /registry/file` serves one
  hash-verified stored file. `RemoteSkillRegistry` consumes a peer
  server's `/registry/*` routes: `list`/`search` mirror the local
  shapes, `install` downloads per file and re-verifies hash +
  signature before writing. CLI mirrors this with `--remote-url`,
  `--sign-key`, `--trusted-key`, `--require-signature`.

Enable with `RMEM_REGISTRY_DIR`; routes/tools answer 503 / a clear
error when unset.

## 4. Memory handling improvements

- **`strategy: 'auto'`** (recall): both legs run; `fusion` is used only
  on mutual agreement (lexical #1 ∈ vector top-5 AND vector #1 ∈
  lexical top-5), otherwise the `vector` ranking is used. Image queries
  resolve to `vector`. `explain.strategy` reports the *effective*
  strategy. Measured on the planted-paraphrase harness against the real
  local model (EmbeddingGemma Q4, n=52 pairs + 6 distractors,
  `scripts/quality-eval.mjs`): vector recall@1 98.1% / @5 100%,
  **auto 80.8% / 86.5%**, fusion 26.9% / 86.5%. Tightening the agreement
  rule from "any top-5 overlap" to mutual top-1/top-5 did not change the
  net counts on this 58-document corpus (top-5 agreement is weak
  evidence at this scale); the rule is kept on principle, not tuned
  further to a 52-pair synthetic set. `fusion` remains the default.
- **`mmrLambda`** (recall): maximal-marginal-relevance diversification
  over the candidate pool using stored embeddings. Convention follows
  the option docs: `0` = pure relevance (default/off), `1` = maximal
  diversity after the first pick. Pure helper: `mmrOrder` in
  `scoring.ts`. Note MMR trades top-1 relevance for diversity by
  design: on the single-target quality harness fusion+mmrLambda=0.5
  scores recall@1 5.8% / @5 30.8% — expected there, since that harness
  measures one target's rank, not set diversity.
- **`jaccardWeight`** (recall): additive lexical-overlap rerank boost,
  `explain.jaccardBoost` reports the contribution.
- **`rerank` hook** (recall): caller-supplied
  `(query, hits) => hits` applied after graph expansion, before
  pagination/packing. Foreign/duplicate ids are ignored; omitted hits
  keep their relative order at the end. This is the extension point for
  cross-encoder rerankers without coupling the engine to one.
- **`Memory.tier`** (`hot|warm|cold`): descriptive lifecycle label from
  the access signal (`memoryTier` in `scoring.ts`); ranking and aging
  keep using the underlying continuous signals.

## 5. Surface matrix

| Capability | Library | CLI | HTTP | MCP |
|---|---|---|---|---|
| Delta sync | `exportDelta/importDelta/syncWatermark` + transport/runner/scheduler (`syncPushOnce`…, `mem.startSync`) | `sync watermark/export/import`, `sync push/pull/run` | `GET /sync/watermark`, `POST /sync/export`, `POST /sync/import`; auto-sync loop via `RMEM_SYNC_*` env | `sync_watermark`, `sync_export`, `sync_import`, `sync_status`, `sync_push`, `sync_pull` |
| Tenants | `TenantManager` | `tenant create|list|suspend|reactivate|delete|stats|remember` | `/tenants`, `/tenant/*` (needs `RMEM_TENANT_DIR`) | `tenant_*` (needs `RMEM_TENANT_DIR`) |
| Registry | `SkillRegistry` + `RemoteSkillRegistry` + signing | `registry publish|search|list|install|yank` (`--remote-url`, `--sign-key`, `--trusted-key`) | `/registry/*` incl. `POST /registry/upload`, `GET /registry/file` (needs `RMEM_REGISTRY_DIR`) | `registry_*` incl. `registry_upload` (needs `RMEM_REGISTRY_DIR`) |
| `auto`/MMR/rerank | recall options (+ `recallUnified` leg forwarding) | `--strategy auto`, `--mmr-lambda`, `--jaccard-weight` | `/recall` body fields (`mmrLambda`, `jaccardWeight`, related/offset/pack/time-window/quantized) | `recall` tool (`mmrLambda`, `jaccardWeight`, `offset`, `pack`, `budgetChars`) |

The `rerank` function hook itself is library-only (functions cannot
travel over JSON); surfaces expose the parametric equivalents above.

The browser viewer (`r-memory view`, enables via the same
`RMEM_TENANT_DIR` / `RMEM_REGISTRY_DIR` env or `--tenant-dir` /
`--registry-dir` flags) gains three read-only panels: sync (watermark
plus a delta preview from an arbitrary `sinceSeq`, id counts capped at
100), tenants (slug/status/quota/counts; suspended tenants show null
counts), and registry search. Unconfigured panels report
`configured: false` instead of erroring.
