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
    kind: 'env-secret',
    regex: /^([A-Za-z][A-Za-z0-9_]*(?:secret|token|password|passwd|sandi|rahasia)[A-Za-z0-9_]*)=(\S+)$/gim,
    replacement: 'env-secret',
  },
  {
    kind: 'secret-assignment',
    regex:
      /\b(api[_-]?key|apikey|access[_-]?token|auth[_-]?token|client[_-]?secret|password|passwd|passphrase|secret|private[_-]?key|kata\s*sandi|kata_sandi|kunci\s*api|token\s*akses|sandi|rahasia)\b(\s*[:=]\s*)("[^"]*"|'[^']*'|\S+)/gi,
    replacement: 'secret-assignment',
  },
];

/**
 * Long mixed-case alphanumeric tokens look like generated secrets even
 * without a known prefix. Conservative gate: at least 32 chars and at
 * least one lowercase, one uppercase, and one digit - which leaves hex
 * digests (no uppercase) and UUIDs (no uppercase) untouched.
 */
function findHighEntropyTokens(text: string): string[] {
  const found = new Set<string>();
  for (const token of text.match(/[A-Za-z0-9+/=_-]{32,}/g) ?? []) {
    if (/[a-z]/.test(token) && /[A-Z]/.test(token) && /[0-9]/.test(token)) {
      found.add(token);
    }
  }
  return [...found];
}

/** Returns the distinct secret kinds present in `text` (values are never exposed). */
export function detectSecretKinds(text: string): string[] {
  const kinds: string[] = [];
  for (const pattern of SECRET_PATTERNS) {
    pattern.regex.lastIndex = 0;
    if (pattern.regex.test(text) && !kinds.includes(pattern.kind)) kinds.push(pattern.kind);
  }
  if (findHighEntropyTokens(text).length > 0 && !kinds.includes('high-entropy')) {
    kinds.push('high-entropy');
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
    if (matches > 0 && !kinds.includes(pattern.kind)) {
      kinds.push(pattern.kind);
    }
    count += matches;
  }

  for (const token of findHighEntropyTokens(result)) {
    const occurrences = result.split(token).length - 1;
    if (occurrences > 0) {
      result = result.split(token).join(REDACTED('high-entropy'));
      if (!kinds.includes('high-entropy')) kinds.push('high-entropy');
      count += occurrences;
    }
  }

  return { text: result, kinds, count };
}
