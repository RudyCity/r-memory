/**
 * Secret detection and masking for the write path.
 *
 * Secrets must never be embedded or stored raw: a remembered API key would
 * otherwise be searchable (and leak through every recall). Patterns are
 * deliberately conservative - known token shapes first, then generic
 * `key = value` assignments whose key name signals a secret.
 *
 * Modes: `mask` (default) replaces matches with `[REDACTED:<kind>]`,
 * `strict` refuses the write, `off` passes text through untouched.
 */

export interface SecretPattern {
  kind: string;
  regex: RegExp;
  /** Replacement for a match; defaults to `[REDACTED:<kind>]`. */
  replacement?: string;
}

const REDACTED = (kind: string): string => `[REDACTED:${kind}]`;

export const SECRET_PATTERNS: SecretPattern[] = [
  {
    kind: 'private-key',
    regex: /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g,
  },
  { kind: 'aws-access-key', regex: /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g },
  {
    kind: 'github-token',
    regex: /\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b/g,
  },
  { kind: 'openai-key', regex: /\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b/g },
  {
    kind: 'jwt',
    regex: /\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b/g,
  },
  { kind: 'bearer-token', regex: /\bBearer\s+[A-Za-z0-9._~+/=-]{8,}/gi },
  {
    kind: 'env-secret',
    regex: /^([A-Z][A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API[_-]?KEY)[A-Z0-9_]*)=(\S+)$/gm,
    replacement: 'env-secret',
  },
  {
    kind: 'secret-assignment',
    regex:
      /\b(api[_-]?key|apikey|access[_-]?token|auth[_-]?token|client[_-]?secret|password|passwd|secret)\b(\s*[:=]\s*)("[^"]*"|'[^']*'|\S+)/gi,
    replacement: 'secret-assignment',
  },
];

/** Returns the distinct secret kinds present in `text` (values are never exposed). */
export function detectSecretKinds(text: string): string[] {
  const kinds: string[] = [];
  for (const pattern of SECRET_PATTERNS) {
    pattern.regex.lastIndex = 0;
    if (pattern.regex.test(text) && !kinds.includes(pattern.kind)) kinds.push(pattern.kind);
  }
  return kinds;
}

export interface MaskResult {
  text: string;
  kinds: string[];
  count: number;
}

/** Replaces every secret-shaped match with `[REDACTED:<kind>]`, preserving assignment keys. */
export function maskSecrets(text: string): MaskResult {
  let result = text;
  const kinds: string[] = [];
  let count = 0;

  for (const pattern of SECRET_PATTERNS) {
    pattern.regex.lastIndex = 0;
    let matches = 0;
    if (pattern.replacement === 'env-secret') {
      result = result.replace(pattern.regex, (_match, key: string) => {
        matches++;
        return `${key}=${REDACTED(pattern.kind)}`;
      });
    } else if (pattern.replacement === 'secret-assignment') {
      result = result.replace(pattern.regex, (_match, key: string, separator: string) => {
        matches++;
        return `${key}${separator}${REDACTED(pattern.kind)}`;
      });
    } else {
      result = result.replace(pattern.regex, () => {
        matches++;
        return REDACTED(pattern.kind);
      });
    }
    if (matches > 0) {
      kinds.push(pattern.kind);
      count += matches;
    }
  }

  return { text: result, kinds, count };
}
