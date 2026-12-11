# Contributing

## Development setup

Requires [Bun](https://bun.sh) (primary runtime for tests) and Node 22
(for the Node smoke test).

```bash
bun install
bun run build        # tsc -> dist/
bun test             # full suite (bun:test, no model downloads)
bun run test:node    # Node + better-sqlite3 smoke over dist/
```

Real-model smoke tests are opt-in (they download models):
`RMEM_REAL_MODEL=1 bun run smoke:model`.

## Guidelines

- **Tests travel with changes.** New behavior needs a test in
  `tests/` (see `tests/parity-v38.test.ts` for the pattern used by
  recent feature work). Timing-sensitive assertions must use generous
  budgets with `process.platform` awareness — shared CI runners flake.
- **Strict TypeScript.** `bunx tsc --noEmit --noUnusedLocals
  --noUnusedParameters` must pass. No `any` escapes without a comment
  explaining why.
- **Layering.** `src/core/` is the engine (no surface imports),
  `src/surfaces/` + `cli.ts`/`mcp.ts`/`server.ts`/`viewer.ts` are thin
  transports over it. New engine features should be reachable from the
  library first, then wired into surfaces.
- **Schema changes** are additive migrations in `store-schema.ts`
  (`migrateToV<n>`), bump `SCHEMA_VERSION`, and include a migration
  test with a genuine older-shape fixture.
- **No blanket `git add`.** Stage explicit paths; this repo is often
  worked on by parallel sessions in other worktrees.
- Commit messages: `type(scope): summary` (feat/fix/docs/test/chore).

## Releases

Tags `vX.Y.Z` trigger `.github/workflows/release.yml`: CI matrix
(verify), a cosign-signed tarball + `SHA256SUMS.txt` attached to the
GitHub Release, and optional npm trusted publishing (repo variable
`NPM_TRUSTED_PUBLISHING=true` after configuring the trusted publisher
on npmjs.com). Bump `package.json` and note the change in
`CHANGELOG.md` before tagging.
