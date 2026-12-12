# Agent Coding Rules & Standards

These rules apply to all code generation, refactoring, and additions in this
project. Adhere to them without exception unless a section explicitly marks
an existing legacy exception.

- **No brand names**: never introduce brand, vendor, product, runtime,
  database-engine, or tool names into code comments, documentation comments,
  commit messages, docs, examples, or this file. Refer to things by role or
  behavior (for example: "the embedded database", "the test runner", "the
  compiler", "the package manager") and use the exact code identifier or
  file path only where precision matters.

## 1. Project Shape & Layering

- **Stack**: strictly and explicitly typed code, ES modules (relative
  imports carry explicit file extensions), one embedded database store
  behind a driver abstraction.
- **Public API**: `src/index.ts` is the library surface. New engine features
  are reachable from the library first, then wired into transports.
- **Layering** (do not invert):
  - `src/core/` — the engine. No imports from surfaces or entry points.
    Split by concern, e.g. `store.ts` (facade) + `store-*.ts` partials
    (schema, query, write, graph, documents, capture, health, audit,
    cache, support), `engine.ts` + `engine-documents.ts`, `recall.ts` +
    `recall-cache.ts` + `scoring.ts`, `documents.ts`, `capture.ts`,
    `skills.ts`, `maintenance.ts`, `privacy.ts`, `portability.ts`, `ann.ts`.
  - `src/database/` — database driver abstraction only; engine code must
    not depend on a concrete driver.
  - `src/embeddings/` — embedding providers behind the `EmbeddingProvider`
    interface (`src/core/types.ts`). Local, remote-compatible, cached,
    fallback, and hash/fake providers all implement the same interface.
  - `src/surfaces/` plus `src/cli.ts`, `src/mcp.ts`, `src/server.ts`,
    `src/viewer.ts` — thin transports over the engine. No business logic
    that the library API cannot also reach.
- **Shared types**: cross-module contracts live in `src/core/types.ts`.
  Document public options/fields there (including valid ranges) and
  validate them at the engine boundary.

## 2. Clean Coding & Best Practices

- **Strong typing first**: strong, explicit types; generics where
  appropriate. Avoid untyped escapes unless absolutely necessary (dynamic
  imports of untyped external modules, untyped API returns) and comment
  why when one is used.
- **Error handling**: defensive code throughout. Wrap async, filesystem,
  database, and network operations in `try-catch` and throw informative
  errors. New failures derive from `MemoryError` (`src/errors.ts`) with a
  stable `code`; preserve historical `TypeError`/`RangeError` shapes only
  where callers already rely on them.
- **Resource management**: always close/dispose database connections, file
  streams, and model sessions when no longer needed (use `finally`).
  Long-lived caches must be bounded.
- **Performance**: use embedded-database features — write-ahead logging,
  prepared statements, and transaction grouping — for high-volume
  operations. Batch embedding/storage work instead of per-item round trips.

## 3. Modular Architecture

- **Single responsibility**: each class, module, and function has one
  well-defined responsibility (separate storage, embeddings, parsing,
  scoring, recall, and transport concerns).
- **Loose coupling**: modules communicate via clear interfaces in
  `types.ts`. Avoid direct dependencies between unrelated modules so
  database drivers and embedding providers stay swappable.
- **Dynamic loading**: lazy-load heavy dependencies (model runtimes,
  document parser engines) to keep startup fast and keep model-free tests
  model-free.

## 4. Maintainability

- **Documented interfaces**: documentation comments on all public APIs,
  methods, and classes, in the project's established format — parameters,
  return values, thrown exceptions, and valid ranges for numeric options.
- **Self-documenting code**: descriptive names; avoid obscure abbreviations.
- **Search explanations stay honest**: when recall changes ranking, keep
  `RecallExplanation` fields in sync so scores remain explainable.

## 5. File Length Limit (Max 1000 Lines)

- **Strict limit for new files**: no new source file may exceed
  **1,000 lines**.
- **Legacy exception**: a few long-standing files already exceed the limit
  (`src/core/engine.ts`, `src/core/store.ts`, `src/core/maintenance.ts`,
  `src/core/types.ts`). Do not grow them net-new: extract helpers/sub-modules
  (e.g. into `store-*.ts` partials or a `utils/` module) when touching them,
  and never move the violation into a new file.

## 6. Schema Changes

- **Additive only**: new tables/columns/indexes ship as a new `migrateToV<n>`
  migration in `src/core/store-schema.ts` (current version: v9); never
  rewrite an already-applied migration.
- Bump `SCHEMA_VERSION` in `src/core/store.ts` in the same change.
- **Migration test required**: include a genuine older-shape fixture and
  prove existing databases upgrade in place. Existing user databases must
  keep working.

## 7. Tests & Verification

- **Tests travel with changes**: new behavior needs a test in `tests/`
  (see existing suites for patterns). Bug fixes need a regression test.
- Timing-sensitive assertions: generous budgets, runtime-platform-aware.
  Shared automation runners flake on tight timings.
- Before declaring done, run the relevant checks using the scripts defined
  in the package manifest at the repo root:
  - the build script (compiles to `dist/`)
  - a strict compiler pass with no emit and unused-code checks enabled
    (exact invocation documented alongside the project tooling)
  - the full test script (no model downloads)
  - the runtime smoke script over `dist/` when touching build output,
    drivers, or entry points
- Real-model tests are opt-in only, via the documented opt-in flag for the
  model smoke script; never make the default suite download models.
- Eval/bench harnesses live in `scripts/` and `benchmarks/`; do not commit
  their data, result logs, or local artifacts.

## 8. Versioning, Changelog, Commits & Documentation

- **Version updates**: bump the version in the package manifest for
  codebase changes.
- **Changelog**: document additions, fixes, and breaking changes in
  `CHANGELOG.md` under the corresponding version entry.
- **README**: update `README.md` when a change adds features/APIs or alters
  setup/config instructions.
- **Commits**: `type(scope): summary` (feat/fix/docs/test/chore/perf).
  Commit version bump + changelog together with the code changes.
- **No blanket staging**: stage explicit paths only — parallel sessions
  and other worktrees may be active in the same repo.
- **Never commit**: database files, local environment files, caches,
  downloaded model/data folders, `dist/`, logs, or benchmark data/results
  (see `.gitignore`).
- Keep commit messages, docs, and code free of brand names; describe
  behavior generically (see the rule at the top of this file).
