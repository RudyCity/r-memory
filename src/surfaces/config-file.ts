/**
 * Optional TOML config file for the surfaces (CLI/MCP/HTTP), mirroring
 * the `uteke.toml` convention of single-binary tools.
 *
 * Discovery order (first existing file wins):
 *   1. `$RMEM_CONFIG` (explicit path)
 *   2. `./r-memory.toml` (current working directory)
 *   3. `~/.config/r-memory/config.toml`
 *
 * Precedence overall: explicit flags > environment variables > config
 * file > built-in defaults. Only non-secret settings are read from the
 * file (db, collection, provider, ann, host, port, embed fallback);
 * tokens and API keys stay env-only.
 *
 * The parser is a deliberately small TOML subset: `[section]` headers,
 * `key = value` with string/number/boolean values, and `#` comments.
 * Anything else is a hard parse error (fail loudly over silent drift).
 */

import { existsSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';

export interface SurfaceConfigFile {
  db?: string;
  collection?: string;
  provider?: string;
  ann?: boolean | 'auto';
  host?: string;
  port?: number;
  embedFallback?: boolean | 'cloud';
  privacyMode?: string;
  recallSalienceWeight?: number;
  recallRecencyWeight?: number;
}

export function parseTomlSubset(text: string): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  let prefix = '';
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.replace(/#.*$/, '').trim();
    if (!line) continue;
    const section = line.match(/^\[([A-Za-z0-9_.-]+)\]$/);
    if (section) {
      prefix = section[1];
      continue;
    }
    const kv = line.match(/^([A-Za-z0-9_-]+)\s*=\s*(.+)$/);
    if (!kv) throw new Error(`Invalid config line: ${rawLine}`);
    const key = prefix ? `${prefix}.${kv[1]}` : kv[1];
    out[key] = parseTomlValue(kv[2].trim());
  }
  return out;
}

function parseTomlValue(value: string): string | number | boolean {
  if (value === 'true') return true;
  if (value === 'false') return false;
  if (/^-?\d+$/.test(value)) return Number(value);
  if (/^-?\d*\.\d+$/.test(value)) return Number(value);
  const quoted = value.match(/^"((?:[^"\\]|\\.)*)"$/);
  if (quoted) {
    return quoted[1].replace(/\\"/g, '"').replace(/\\\\/g, '\\');
  }
  const single = value.match(/^'([^']*)'$/);
  if (single) return single[1];
  throw new Error(`Unsupported config value: ${value}`);
}

export function configFileCandidates(env: NodeJS.ProcessEnv = process.env, cwd: string = process.cwd(), home: string = homedir()): string[] {
  const candidates: string[] = [];
  if (env.RMEM_CONFIG) candidates.push(env.RMEM_CONFIG);
  candidates.push(join(cwd, 'r-memory.toml'));
  candidates.push(join(home, '.config', 'r-memory', 'config.toml'));
  return candidates;
}

export function loadSurfaceConfig(env: NodeJS.ProcessEnv = process.env, cwd?: string, home?: string): SurfaceConfigFile {
  for (const path of configFileCandidates(env, cwd, home)) {
    if (!existsSync(path)) continue;
    const parsed = parseTomlSubset(readFileSync(path, 'utf8'));
    return surfaceConfigFromParsed(parsed);
  }
  return {};
}

export function surfaceConfigFromParsed(parsed: Record<string, unknown>): SurfaceConfigFile {
  const str = (key: string): string | undefined => (typeof parsed[key] === 'string' ? (parsed[key] as string) : undefined);
  const num = (key: string): number | undefined => (typeof parsed[key] === 'number' ? (parsed[key] as number) : undefined);
  const annRaw = parsed.ann;
  const ann: SurfaceConfigFile['ann'] =
    annRaw === true ? true : annRaw === false ? false : annRaw === 'auto' ? 'auto' : undefined;
  const fbRaw = parsed.embed_fallback;
  const embedFallback: SurfaceConfigFile['embedFallback'] =
    fbRaw === true ? true : fbRaw === 'cloud' || fbRaw === 'hash' ? (fbRaw as 'cloud') : undefined;
  return {
    db: str('db') ?? str('database.path'),
    collection: str('collection') ?? str('database.collection'),
    provider: str('provider') ?? str('embeddings.provider'),
    ann,
    host: str('server.host'),
    port: num('server.port'),
    embedFallback,
    privacyMode: str('privacy.mode'),
    recallSalienceWeight: num('recall.salience_weight'),
    recallRecencyWeight: num('recall.recency_weight'),
  };
}

export interface ResolvedSurfaceSettings {
  dbPath?: string;
  collectionName?: string;
  provider?: string;
  ann?: boolean | 'auto';
}

/** flag (options) > env > config file > undefined (engine defaults). */
export function resolveSurfaceSettings(
  options: { dbPath?: string; collectionName?: string; provider?: string; ann?: boolean | 'auto' },
  env: NodeJS.ProcessEnv,
  config: SurfaceConfigFile,
): ResolvedSurfaceSettings {
  return {
    dbPath: options.dbPath ?? env.RMEM_DB ?? config.db,
    collectionName: options.collectionName ?? env.RMEM_COLLECTION ?? config.collection,
    provider: options.provider ?? env.RMEM_PROVIDER ?? config.provider,
    ann:
      options.ann ??
      (env.RMEM_ANN === '1' ? true : env.RMEM_ANN === 'auto' ? 'auto' : undefined) ??
      config.ann,
  };
}
