# Security policy

## Reporting a vulnerability

Please report suspected vulnerabilities privately by email to the
maintainer (see the `author` field in `package.json`) instead of
opening a public issue. Include:

- Affected version / commit and platform (Bun or Node, OS).
- Steps to reproduce (a minimal script or request sequence is ideal).
- Impact as you understand it (data exposure, write primitive, etc.).

You can expect an acknowledgment within a few days. Fixes are
released as patch versions on the `v3.x` line; there is no separate
long-term-support branch.

## Scope notes for reporters

- r-memory stores data in a local SQLite file and serves HTTP on
  loopback by default. Findings that require an attacker to already
  have local file-system access to the database are usually out of
  scope unless they cross a trust boundary (e.g. the MCP data fence,
  the privacy filter, read-only mode, or the HTTP bearer/read-only
  tokens escaping their guarantees).
- The read-only viewer (`r-memory view`) and read-only HTTP token are
  part of the security surface: any write primitive reachable through
  them is in scope.
- Secrets masking (`maskSecrets`) is defense-in-depth, not a DLP
  guarantee; detector bypasses are welcome reports with concrete
  payloads.

## Supported versions

Only the latest `3.x` release line receives security fixes.
