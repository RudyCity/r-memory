/**
 * File-based skill registry.
 *
 * Layout under the registry root:
 *
 * ```
 * <root>/<name>/<version>/manifest.json
 * <root>/<name>/<version>/files/<relative path>
 * ```
 *
 * `publish()` snapshots a skill directory with a SHA-256 per file;
 * `install()` re-verifies every hash before writing anything, so a
 * tampered registry entry is detected instead of silently installed.
 * The registry is transport-agnostic: point the root at a shared
 * directory (or serve it over HTTP with the surface routes) — entries
 * are plain files and remain readable cross-process.
 *
 * Yanked versions stay resolvable for audit (`versions()` lists them)
 * but `install()` refuses them unless `allowYanked` is set.
 *
 * Signing: `publish(..., { signingKeyPem })` Ed25519-signs the manifest
 * (canonical JSON, signature field excluded). `install()` verifies the
 * signature when trusted public keys are supplied, and refuses unsigned
 * or untrusted manifests under `{ requireSignature: true }`. Hash
 * verification always runs regardless of signing.
 *
 * Remote access: serve a registry root with `r-memory-serve`
 * (`/registry/*`) and consume it from another process with
 * `RemoteSkillRegistry` (list/search return the same shapes as local;
 * install downloads each file and re-verifies hash + signature before
 * writing). Uploads go through `POST /registry/upload` (admin token).
 */

import { createHash, createPrivateKey, createPublicKey, generateKeyPairSync, sign as cryptoSign, verify as cryptoVerify } from 'node:crypto';
import { mkdir, readFile, readdir, stat, writeFile } from 'node:fs/promises';
import { dirname, join, relative, sep } from 'node:path';

export interface RegistryFileEntry {
  /** POSIX-style path relative to the skill directory. */
  path: string;
  sha256: string;
  size: number;
}

export interface RegistrySignature {
  algo: 'ed25519';
  /** SHA-256 fingerprint of the signer's SPKI public key. */
  keyId: string;
  /** Base64 Ed25519 signature over the canonical manifest JSON. */
  value: string;
}

export interface RegistryManifest {
  name: string;
  version: string;
  description: string;
  files: RegistryFileEntry[];
  publishedAt: number;
  yanked?: boolean;
  /** Signer public key (SPKI PEM) when the manifest is signed. */
  publicKey?: string;
  signature?: RegistrySignature;
}

export interface RegistryInstallOptions {
  allowYanked?: boolean;
  /** Trusted signer public keys (SPKI PEMs); a present signature must verify against one. */
  trustedPublicKeys?: string[];
  /** Refuse manifests without a verifiable signature. */
  requireSignature?: boolean;
}

export interface RegistrySearchResult {
  name: string;
  version: string;
  description: string;
  yanked: boolean;
}

const NAME_PATTERN = /^[a-z0-9][a-z0-9._-]{0,127}$/;
const VERSION_PATTERN = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/;
const MAX_FILES = 10_000;
const MAX_FILE_BYTES = 64 * 1024 * 1024;

export function validateRegistryName(name: unknown): string {
  if (typeof name !== 'string') throw new TypeError('registry skill name must be a string');
  const normalized = name.trim().toLowerCase();
  if (!NAME_PATTERN.test(normalized) || normalized.includes('..')) {
    throw new TypeError('Invalid registry skill name: use up to 128 chars of a-z, 0-9, dot, underscore or hyphen, starting alphanumeric, without ".."');
  }
  return normalized;
}

export function validateRegistryVersion(version: unknown): string {
  if (typeof version !== 'string' || !VERSION_PATTERN.test(version)) {
    throw new TypeError(`Invalid registry version '${String(version)}': expected semver (MAJOR.MINOR.PATCH[-prerelease][+build])`);
  }
  return version;
}

function sha256(buffer: Buffer): string {
  return createHash('sha256').update(buffer).digest('hex');
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const entries = Object.entries(value as Record<string, unknown>)
    .filter(([, v]) => v !== undefined)
    .sort(([a], [b]) => (a < b ? -1 : 1));
  return `{${entries.map(([key, v]) => `${JSON.stringify(key)}:${stableStringify(v)}`).join(',')}}`;
}

/** SHA-256 fingerprint of a public key (SPKI DER), used as the signer keyId. */
export function registryKeyId(publicKeyPem: string): string {
  const der = createPublicKey(publicKeyPem).export({ format: 'der', type: 'spki' }) as Buffer;
  return sha256(der);
}

/** Generates an Ed25519 signing keypair for registry publishing. */
export function generateRegistrySigningKey(): { keyId: string; privateKeyPem: string; publicKeyPem: string } {
  const { privateKey, publicKey } = generateKeyPairSync('ed25519');
  const publicKeyPem = publicKey.export({ format: 'pem', type: 'spki' }) as string;
  return {
    keyId: registryKeyId(publicKeyPem),
    privateKeyPem: privateKey.export({ format: 'pem', type: 'pkcs8' }) as string,
    publicKeyPem,
  };
}

function canonicalManifestBytes(manifest: RegistryManifest): Buffer {
  const { signature: _signature, ...rest } = manifest;
  return Buffer.from(stableStringify(rest), 'utf-8');
}

function signManifest(manifest: RegistryManifest, signingKeyPem: string): RegistrySignature {
  const privateKey = createPrivateKey(signingKeyPem);
  const publicKeyPem = createPublicKey(privateKey).export({ format: 'pem', type: 'spki' }) as string;
  const value = cryptoSign(null, canonicalManifestBytes(manifest), privateKey);
  return { algo: 'ed25519', keyId: registryKeyId(publicKeyPem), value: value.toString('base64') };
}

/**
 * Verifies a manifest signature against trusted public keys. Returns
 * false for unsigned manifests, unknown signers, or any tampering with
 * the signed fields (name/version/description/files/publishedAt/yanked).
 */
export function verifyManifestSignature(manifest: RegistryManifest, trustedPublicKeyPems: readonly string[]): boolean {
  const signature = manifest.signature;
  if (!signature || signature.algo !== 'ed25519' || !signature.value) return false;
  for (const pem of trustedPublicKeyPems) {
    try {
      if (registryKeyId(pem) !== signature.keyId) continue;
      return cryptoVerify(null, canonicalManifestBytes(manifest), createPublicKey(pem), Buffer.from(signature.value, 'base64'));
    } catch {
      return false;
    }
  }
  return false;
}

/** Shared trust gate for local and remote installs. */
function assertManifestTrust(manifest: RegistryManifest, options: RegistryInstallOptions): void {
  const trusted = options.trustedPublicKeys ?? [];
  if (manifest.signature) {
    if (trusted.length > 0 && !verifyManifestSignature(manifest, trusted)) {
      throw new Error(`Registry signature verification failed for ${manifest.name}@${manifest.version} (untrusted signer or tampered manifest)`);
    }
    if (trusted.length === 0 && options.requireSignature === true) {
      throw new Error(`Registry install of ${manifest.name}@${manifest.version} requires trustedPublicKeys to verify its signature`);
    }
  } else if (options.requireSignature === true) {
    throw new Error(`Registry entry is unsigned: ${manifest.name}@${manifest.version} (requireSignature is set)`);
  }
}

/** Semver-ish ordering: numeric core first, release after prerelease, build ignored. */
export function compareVersions(a: string, b: string): number {
  const parse = (v: string): { core: number[]; pre: string[] } => {
    const [corePart, ...rest] = v.split('+')[0].split('-');
    return { core: corePart.split('.').map((p) => Number.parseInt(p, 10) || 0), pre: rest };
  };
  const pa = parse(a);
  const pb = parse(b);
  for (let i = 0; i < Math.max(pa.core.length, pb.core.length); i++) {
    const diff = (pa.core[i] ?? 0) - (pb.core[i] ?? 0);
    if (diff !== 0) return diff;
  }
  if (pa.pre.length === 0 && pb.pre.length === 0) return 0;
  if (pa.pre.length === 0) return 1;
  if (pb.pre.length === 0) return -1;
  const len = Math.max(pa.pre.length, pb.pre.length);
  for (let i = 0; i < len; i++) {
    const x = pa.pre[i];
    const y = pb.pre[i];
    if (x === undefined) return -1;
    if (y === undefined) return 1;
    const nx = /^\d+$/.test(x) ? Number(x) : null;
    const ny = /^\d+$/.test(y) ? Number(y) : null;
    if (nx !== null && ny !== null) {
      if (nx !== ny) return nx - ny;
    } else if (x !== y) {
      return x < y ? -1 : 1;
    }
  }
  return 0;
}

function toPosix(relPath: string): string {
  return relPath.split(sep).join('/');
}

function isSafeRelativePath(relPath: string): boolean {
  if (!relPath || relPath.startsWith('/') || relPath.startsWith('\\')) return false;
  const parts = relPath.split(/[\\/]+/);
  return parts.every((part) => part !== '' && part !== '.' && part !== '..' && !/^[a-zA-Z]:$/.test(part));
}

async function walkFiles(dir: string): Promise<string[]> {
  const out: string[] = [];
  const stack = [dir];
  while (stack.length > 0) {
    const current = stack.pop() as string;
    for (const entry of await readdir(current, { withFileTypes: true })) {
      if (entry.name === '.git') continue;
      const full = join(current, entry.name);
      if (entry.isDirectory()) stack.push(full);
      else if (entry.isFile()) out.push(full);
    }
  }
  return out.sort();
}

function describeSkill(files: Array<{ path: string; buffer: Buffer }>, fallback: string): string {
  const entry = files.find((f) => /(^|\/)SKILL\.md$/i.test(f.path)) ?? files.find((f) => /(^|\/)README\.md$/i.test(f.path));
  if (entry) {
    for (const line of entry.buffer.toString('utf-8').split(/\r?\n/)) {
      const trimmed = line.trim().replace(/^#+\s*/, '');
      if (trimmed.length > 0) return trimmed.slice(0, 200);
    }
  }
  return fallback;
}

export class SkillRegistry {
  readonly root: string;

  constructor(root: string) {
    if (typeof root !== 'string' || root.trim().length === 0) {
      throw new TypeError('SkillRegistry requires a non-empty root directory');
    }
    this.root = root;
  }

  private versionDir(name: string, version: string): string {
    return join(this.root, name, version);
  }

  private async readManifest(name: string, version: string): Promise<RegistryManifest> {
    const path = join(this.versionDir(name, version), 'manifest.json');
    let raw: string;
    try {
      raw = await readFile(path, 'utf-8');
    } catch {
      throw new Error(`Registry entry not found: ${name}@${version}`);
    }
    const manifest = JSON.parse(raw) as RegistryManifest;
    if (!Array.isArray(manifest.files)) throw new Error(`Registry manifest corrupt: ${name}@${version}`);
    return manifest;
  }

  /**
   * Publishes in-memory file entries (the HTTP upload path). Paths must
   * be safe relative POSIX paths; buffers respect the same size caps as
   * directory publishing. Refuses to overwrite unless `force`.
   */
  async publishEntries(
    nameInput: string,
    versionInput: string,
    entries: Array<{ path: string; buffer: Buffer }>,
    options: { description?: string; force?: boolean; signingKeyPem?: string } = {},
  ): Promise<RegistryManifest> {
    const name = validateRegistryName(nameInput);
    const version = validateRegistryVersion(versionInput);
    if (entries.length === 0) throw new Error(`Registry entry has no files: ${name}@${version}`);
    if (entries.length > MAX_FILES) throw new RangeError(`Skill exceeds ${MAX_FILES} files`);
    const loaded: Array<{ path: string; buffer: Buffer }> = [];
    const seen = new Set<string>();
    for (const entry of entries) {
      const relPath = toPosix(entry.path);
      if (!isSafeRelativePath(relPath)) throw new TypeError(`Unsafe registry file path: ${entry.path}`);
      if (seen.has(relPath)) throw new TypeError(`Duplicate registry file path: ${relPath}`);
      seen.add(relPath);
      if (entry.buffer.length > MAX_FILE_BYTES) throw new RangeError(`File exceeds ${MAX_FILE_BYTES} bytes: ${relPath}`);
      loaded.push({ path: relPath, buffer: entry.buffer });
    }
    loaded.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
    const files: RegistryFileEntry[] = loaded.map((f) => ({ path: f.path, sha256: sha256(f.buffer), size: f.buffer.length }));
    const manifest: RegistryManifest = {
      name,
      version,
      description: options.description?.trim() ? options.description.trim().slice(0, 500) : describeSkill(loaded, name),
      files,
      publishedAt: Date.now(),
    };
    if (options.signingKeyPem) {
      manifest.publicKey = createPublicKey(createPrivateKey(options.signingKeyPem)).export({ format: 'pem', type: 'spki' }) as string;
      manifest.signature = signManifest(manifest, options.signingKeyPem);
    }

    const dir = this.versionDir(name, version);
    const existing = await readFile(join(dir, 'manifest.json'), 'utf-8').catch(() => null);
    if (existing !== null && options.force !== true) {
      throw new Error(`Registry entry already exists: ${name}@${version} (pass force to overwrite)`);
    }
    await mkdir(join(dir, 'files'), { recursive: true });
    for (const file of loaded) {
      const target = join(dir, 'files', ...file.path.split('/'));
      await mkdir(dirname(target), { recursive: true });
      await writeFile(target, file.buffer);
    }
    await writeFile(join(dir, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`, 'utf-8');
    return manifest;
  }

  /** Snapshots a skill directory into the registry. Refuses to overwrite unless `force`. */
  async publish(
    skillDir: string,
    options: { name?: string; version?: string; description?: string; force?: boolean; signingKeyPem?: string } = {},
  ): Promise<RegistryManifest> {
    const name = validateRegistryName(options.name ?? skillDir.split(/[\\/]+/).filter(Boolean).pop() ?? '');
    const version = validateRegistryVersion(options.version ?? '0.1.0');
    const paths = await walkFiles(skillDir);
    if (paths.length === 0) throw new Error(`Skill directory is empty (or all entries skipped): ${skillDir}`);
    if (paths.length > MAX_FILES) throw new RangeError(`Skill directory exceeds ${MAX_FILES} files`);

    const loaded: Array<{ path: string; buffer: Buffer }> = [];
    for (const full of paths) {
      const info = await stat(full);
      if (info.size > MAX_FILE_BYTES) throw new RangeError(`File exceeds ${MAX_FILE_BYTES} bytes: ${full}`);
      loaded.push({ path: toPosix(relative(skillDir, full)), buffer: await readFile(full) });
    }
    return this.publishEntries(name, version, loaded, options);
  }

  /** Reads one stored file for remote download, verifying its hash against the manifest. */
  async readEntryFile(
    nameInput: string,
    versionInput: string,
    relPathInput: string,
  ): Promise<{ sha256: string; content: Buffer }> {
    const name = validateRegistryName(nameInput);
    const version = validateRegistryVersion(versionInput);
    const relPath = toPosix(relPathInput);
    if (!isSafeRelativePath(relPath)) throw new TypeError(`Unsafe registry file path: ${relPathInput}`);
    const manifest = await this.readManifest(name, version);
    const entry = manifest.files.find((f) => f.path === relPath);
    if (!entry) throw new Error(`Registry file not found: ${name}@${version}/${relPath}`);
    const buffer = await readFile(join(this.versionDir(name, version), 'files', ...relPath.split('/')));
    if (sha256(buffer) !== entry.sha256) {
      throw new Error(`Registry integrity check failed for ${name}@${version}: ${relPath}`);
    }
    return { sha256: entry.sha256, content: buffer };
  }

  /** All published versions of a skill (yanked included), newest first. */
  async list(name?: string): Promise<RegistryManifest[]> {
    const names = name !== undefined ? [validateRegistryName(name)] : await this.skillNames();
    const manifests: RegistryManifest[] = [];
    for (const skillName of names) {
      for (const version of await this.versions(skillName)) {
        manifests.push(await this.readManifest(skillName, version));
      }
    }
    return manifests.sort((a, b) => a.name.localeCompare(b.name) || compareVersions(b.version, a.version));
  }

  private async skillNames(): Promise<string[]> {
    try {
      const entries = await readdir(this.root, { withFileTypes: true });
      return entries.filter((e) => e.isDirectory()).map((e) => e.name).sort();
    } catch {
      return [];
    }
  }

  async versions(name: string): Promise<string[]> {
    const normalized = validateRegistryName(name);
    try {
      const entries = await readdir(join(this.root, normalized), { withFileTypes: true });
      return entries.filter((e) => e.isDirectory()).map((e) => e.name).sort((a, b) => compareVersions(b, a));
    } catch {
      return [];
    }
  }

  /** Resolves `'latest'` (highest non-yanked version) or an exact version to a manifest. */
  async resolve(name: string, version: string): Promise<RegistryManifest> {
    const normalized = validateRegistryName(name);
    if (version !== 'latest') return this.readManifest(normalized, validateRegistryVersion(version));
    const candidates = await this.list(normalized);
    const usable = candidates.find((m) => !m.yanked) ?? candidates[0];
    if (!usable) throw new Error(`Registry entry not found: ${normalized}@latest`);
    return usable;
  }

  /** Case-insensitive substring search over name, description, and file paths. */
  async search(query: string): Promise<RegistrySearchResult[]> {
    const needle = String(query ?? '').trim().toLowerCase();
    const manifests = await this.list();
    const hits = manifests.filter(
      (m) =>
        needle.length === 0 ||
        m.name.includes(needle) ||
        m.description.toLowerCase().includes(needle) ||
        m.files.some((f) => f.path.toLowerCase().includes(needle)),
    );
    return hits.map((m) => ({ name: m.name, version: m.version, description: m.description, yanked: m.yanked === true }));
  }

  /** Marks a version yanked (kept for audit; installs refuse it by default). */
  async yank(name: string, version: string): Promise<RegistryManifest> {
    const normalized = validateRegistryName(name);
    const checked = validateRegistryVersion(version);
    const manifest = await this.readManifest(normalized, checked);
    manifest.yanked = true;
    await writeFile(join(this.versionDir(normalized, checked), 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`, 'utf-8');
    return manifest;
  }

  /**
   * Installs a registry entry into `targetDir`, verifying every file's
   * SHA-256 against the manifest first. Nothing is written when
   * verification fails.
   */
  async install(
    name: string,
    version: string,
    targetDir: string,
    options: RegistryInstallOptions = {},
  ): Promise<{ manifest: RegistryManifest; installedFiles: string[] }> {
    const manifest = await this.resolve(name, version);
    if (manifest.yanked && options.allowYanked !== true) {
      throw new Error(`Registry entry is yanked: ${manifest.name}@${manifest.version} (pass allowYanked to install anyway)`);
    }
    assertManifestTrust(manifest, options);
    const staged: Array<{ path: string; buffer: Buffer }> = [];
    for (const file of manifest.files) {
      if (!isSafeRelativePath(file.path)) throw new Error(`Registry manifest contains unsafe path: ${file.path}`);
      const stored = join(this.versionDir(manifest.name, manifest.version), 'files', ...file.path.split('/'));
      const buffer = await readFile(stored).catch(() => {
        throw new Error(`Registry file missing for ${manifest.name}@${manifest.version}: ${file.path}`);
      });
      if (sha256(buffer) !== file.sha256) {
        throw new Error(`Registry integrity check failed for ${manifest.name}@${manifest.version}: ${file.path}`);
      }
      staged.push({ path: file.path, buffer });
    }
    const installedFiles: string[] = [];
    for (const file of staged) {
      const target = join(targetDir, ...file.path.split('/'));
      await mkdir(dirname(target), { recursive: true });
      await writeFile(target, file.buffer);
      installedFiles.push(file.path);
    }
    return { manifest, installedFiles };
  }
}

export interface RemoteSkillRegistryOptions {
  baseUrl: string;
  token?: string;
  fetchFn?: typeof fetch;
}

/**
 * Client for a registry served over HTTP (`r-memory-serve` `/registry/*`
 * routes). `list`/`search` return the same shapes as the local registry;
 * `install` downloads each file and re-verifies hash (and signature when
 * trusted keys are supplied) before writing anything locally.
 */
export class RemoteSkillRegistry {
  private readonly baseUrl: string;
  private readonly fetchFn: typeof fetch;
  private readonly token?: string;

  constructor(options: RemoteSkillRegistryOptions) {
    if (!options || typeof options.baseUrl !== 'string' || options.baseUrl.trim().length === 0) {
      throw new TypeError('RemoteSkillRegistry requires a non-empty baseUrl');
    }
    this.baseUrl = options.baseUrl.replace(/\/+$/, '');
    this.token = options.token;
    this.fetchFn = options.fetchFn ?? fetch;
  }

  private headers(): Record<string, string> {
    const headers: Record<string, string> = {};
    if (this.token) headers.authorization = `Bearer ${this.token}`;
    return headers;
  }

  private async getJson<T>(path: string): Promise<T> {
    const res = await this.fetchFn(`${this.baseUrl}${path}`, { headers: this.headers() });
    if (!res.ok) throw new Error(`Registry request failed: HTTP ${res.status} (${path})`);
    return (await res.json()) as T;
  }

  async list(name?: string): Promise<RegistryManifest[]> {
    const suffix = name !== undefined ? `?name=${encodeURIComponent(validateRegistryName(name))}` : '';
    return this.getJson<RegistryManifest[]>(`/registry/list${suffix}`);
  }

  async search(query: string): Promise<RegistrySearchResult[]> {
    return this.getJson<RegistrySearchResult[]>(`/registry/search?q=${encodeURIComponent(query)}`);
  }

  async install(
    name: string,
    version: string,
    targetDir: string,
    options: RegistryInstallOptions = {},
  ): Promise<{ manifest: RegistryManifest; installedFiles: string[] }> {
    const normalized = validateRegistryName(name);
    const manifests = await this.list(normalized);
    let manifest: RegistryManifest | undefined;
    if (version === 'latest') {
      manifest = manifests.find((m) => !m.yanked) ?? manifests[0];
      if (!manifest) throw new Error(`Registry entry not found: ${normalized}@latest`);
    } else {
      const checked = validateRegistryVersion(version);
      manifest = manifests.find((m) => m.version === checked);
      if (!manifest) throw new Error(`Registry entry not found: ${normalized}@${checked}`);
    }
    if (manifest.yanked && options.allowYanked !== true) {
      throw new Error(`Registry entry is yanked: ${manifest.name}@${manifest.version} (pass allowYanked to install anyway)`);
    }
    assertManifestTrust(manifest, options);

    const staged: Array<{ path: string; buffer: Buffer }> = [];
    for (const file of manifest.files) {
      if (!isSafeRelativePath(file.path)) throw new Error(`Registry manifest contains unsafe path: ${file.path}`);
      const qs = new URLSearchParams({ name: manifest.name, version: manifest.version, path: file.path });
      const payload = await this.getJson<{ path: string; sha256: string; contentBase64: string }>(`/registry/file?${qs.toString()}`);
      const buffer = Buffer.from(payload.contentBase64, 'base64');
      if (sha256(buffer) !== file.sha256 || payload.sha256 !== file.sha256) {
        throw new Error(`Registry integrity check failed for ${manifest.name}@${manifest.version}: ${file.path}`);
      }
      staged.push({ path: file.path, buffer });
    }
    const installedFiles: string[] = [];
    for (const file of staged) {
      const target = join(targetDir, ...file.path.split('/'));
      await mkdir(dirname(target), { recursive: true });
      await writeFile(target, file.buffer);
      installedFiles.push(file.path);
    }
    return { manifest, installedFiles };
  }
}
