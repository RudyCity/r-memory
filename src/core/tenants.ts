/**
 * Multi-tenancy on top of the single-node engine.
 *
 * Each tenant is a full `RMemory` instance backed by its **own SQLite
 * file** (`<dir>/<slug>.db`): isolation is physical (separate files,
 * separate WAL, separate ANN sidecars), so a tenant can be backed up,
 * moved, or erased independently. A small registry database
 * (`<dir>/registry.db`) records tenant metadata, status, and quotas;
 * engines are opened lazily and cached for the manager's lifetime.
 *
 * Enforcement points:
 * - suspended tenants refuse engine access (`TenantSuspendedError`);
 * - `remember()` through the manager refuses writes past the tenant's
 *   `quotaMaxMemories` (`QuotaExceededError`). Accessing the raw engine
 *   via `memory(slug)` bypasses the quota check by design (it is the
 *   documented escape hatch for operators) but not suspension.
 *
 * This is single-process tenancy: one manager owns a directory. For
 * HTTP deployments, bind one manager per process and gate routes with
 * the server's bearer tokens (see `docs/sync-multi-tenancy-registry.md`
 * for the token-to-tenant mapping recipe).
 */

import { chmodSync, mkdirSync } from 'node:fs';
import { readdir, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { openDatabase, type SqliteDriver } from '../database/driver.js';
import { NotFoundError, QuotaExceededError, TenantSuspendedError } from '../errors.js';
import { RMemory } from './engine.js';
import type { EmbeddingProvider, RememberInput, RMemoryConfig, StoreStats } from './types.js';

export type TenantStatus = 'active' | 'suspended';

export interface TenantRecord {
  slug: string;
  status: TenantStatus;
  /** Max active memories, or null for unlimited. Enforced by `TenantManager.remember`. */
  quotaMaxMemories: number | null;
  metadata: Record<string, unknown>;
  createdAt: number;
  updatedAt: number;
}

export interface TenantManagerConfig {
  /** Directory holding `registry.db` and one `<slug>.db` per tenant. Created if missing. */
  dir: string;
  /** Shared provider instance, or a factory for per-tenant instances. */
  embeddingProvider: EmbeddingProvider | (() => EmbeddingProvider);
  /** Per-tenant engine options (privacy, recall cache, ANN, ...). */
  engineOptions?: Omit<RMemoryConfig, 'dbPath' | 'collectionName' | 'embeddingProvider'>;
  /** Collection name inside every tenant file (default `'memories'`). */
  collectionName?: string;
}

export interface TenantStats {
  tenant: TenantRecord;
  stats: StoreStats;
}

interface TenantRow {
  slug: string;
  status: string;
  quota_max_memories: number | null;
  metadata: string;
  created_at: number;
  updated_at: number;
}

export function validateTenantSlug(slug: unknown): string {
  if (typeof slug !== 'string') throw new TypeError('tenant slug must be a string');
  const normalized = slug.trim().toLowerCase();
  if (!/^[a-z0-9][a-z0-9._-]{0,63}$/.test(normalized) || normalized.includes('..')) {
    throw new TypeError('Invalid tenant slug: use up to 64 chars of a-z, 0-9, dot, underscore or hyphen, starting alphanumeric, without ".."');
  }
  return normalized;
}

function secureFile(path: string): void {
  try {
    chmodSync(path, 0o600);
  } catch {
    /* best effort (Windows ACLs differ) */
  }
}

export class TenantManager {
  private readonly dir: string;
  private readonly providerOrFactory: TenantManagerConfig['embeddingProvider'];
  private readonly engineOptions: TenantManagerConfig['engineOptions'];
  private readonly collectionName: string;
  private readonly registry: SqliteDriver;
  private readonly engines = new Map<string, RMemory>();
  private closed = false;

  constructor(config: TenantManagerConfig) {
    if (!config || typeof config.dir !== 'string' || config.dir.trim().length === 0) {
      throw new TypeError('TenantManager requires a non-empty dir');
    }
    this.dir = config.dir;
    this.providerOrFactory = config.embeddingProvider;
    this.engineOptions = config.engineOptions;
    this.collectionName = config.collectionName ?? 'memories';
    mkdirSync(this.dir, { recursive: true });
    const registryPath = join(this.dir, 'registry.db');
    this.registry = openDatabase(registryPath);
    this.registry.exec('PRAGMA journal_mode = WAL');
    this.registry.exec('PRAGMA synchronous = NORMAL');
    this.registry.exec(`
      CREATE TABLE IF NOT EXISTS rmemory_tenants (
        slug TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        quota_max_memories INTEGER,
        metadata TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
      )
    `);
    secureFile(registryPath);
  }

  private assertOpen(): void {
    if (this.closed) throw new Error('TenantManager is closed');
  }

  private provider(): EmbeddingProvider {
    return typeof this.providerOrFactory === 'function'
      ? (this.providerOrFactory as () => EmbeddingProvider)()
      : (this.providerOrFactory as EmbeddingProvider);
  }

  private rowToRecord(row: TenantRow): TenantRecord {
    return {
      slug: row.slug,
      status: row.status === 'suspended' ? 'suspended' : 'active',
      quotaMaxMemories: row.quota_max_memories === null ? null : Number(row.quota_max_memories),
      metadata: JSON.parse(row.metadata) as Record<string, unknown>,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
    };
  }

  private findRow(slug: string): TenantRow | undefined {
    return this.registry
      .prepare('SELECT slug, status, quota_max_memories, metadata, created_at, updated_at FROM rmemory_tenants WHERE slug = ?')
      .get<TenantRow>(slug);
  }

  /** Registers a tenant. Throws when the slug is already registered. */
  createTenant(slug: string, options: { quotaMaxMemories?: number | null; metadata?: Record<string, unknown> } = {}): TenantRecord {
    this.assertOpen();
    const normalized = validateTenantSlug(slug);
    if (this.findRow(normalized)) throw new Error(`Tenant already exists: ${normalized}`);
    const quota = options.quotaMaxMemories ?? null;
    if (quota !== null && (!Number.isSafeInteger(quota) || quota < 1)) {
      throw new RangeError('quotaMaxMemories must be a positive integer or null');
    }
    const now = Date.now();
    this.registry
      .prepare('INSERT INTO rmemory_tenants (slug, status, quota_max_memories, metadata, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)')
      .run(normalized, 'active', quota, JSON.stringify(options.metadata ?? {}), now, now);
    return this.getTenantRecord(normalized);
  }

  getTenantRecord(slug: string): TenantRecord {
    this.assertOpen();
    const normalized = validateTenantSlug(slug);
    const row = this.findRow(normalized);
    if (!row) throw new NotFoundError('tenant', normalized);
    return this.rowToRecord(row);
  }

  listTenants(): TenantRecord[] {
    this.assertOpen();
    return this.registry
      .prepare('SELECT slug, status, quota_max_memories, metadata, created_at, updated_at FROM rmemory_tenants ORDER BY slug ASC')
      .all<TenantRow>()
      .map((row) => this.rowToRecord(row));
  }

  private setStatus(slug: string, status: TenantStatus): TenantRecord {
    this.getTenantRecord(slug);
    this.registry.prepare('UPDATE rmemory_tenants SET status = ?, updated_at = ? WHERE slug = ?').run(status, Date.now(), slug);
    return this.getTenantRecord(slug);
  }

  suspendTenant(slug: string): TenantRecord {
    this.assertOpen();
    return this.setStatus(validateTenantSlug(slug), 'suspended');
  }

  reactivateTenant(slug: string): TenantRecord {
    this.assertOpen();
    return this.setStatus(validateTenantSlug(slug), 'active');
  }

  /** Opens (lazily, cached) the tenant's engine. Suspended tenants throw. */
  memory(slug: string): RMemory {
    this.assertOpen();
    const record = this.getTenantRecord(slug);
    if (record.status === 'suspended') throw new TenantSuspendedError(record.slug);
    let engine = this.engines.get(record.slug);
    if (!engine) {
      engine = new RMemory({
        ...(this.engineOptions ?? {}),
        dbPath: join(this.dir, `${record.slug}.db`),
        collectionName: this.collectionName,
        embeddingProvider: this.provider(),
      });
      this.engines.set(record.slug, engine);
    }
    return engine;
  }

  /**
   * Quota-checked write: refuses with `QuotaExceededError` once the
   * tenant's active memory count reaches `quotaMaxMemories`.
   */
  async remember(slug: string, input: RememberInput): Promise<string> {
    const record = this.getTenantRecord(slug);
    const engine = this.memory(record.slug);
    if (record.quotaMaxMemories !== null) {
      const active = engine.count();
      if (active >= record.quotaMaxMemories) {
        throw new QuotaExceededError(record.slug, record.quotaMaxMemories);
      }
    }
    return engine.remember(input);
  }

  tenantStats(slug: string): TenantStats {
    const record = this.getTenantRecord(slug);
    return { tenant: record, stats: this.memory(record.slug).stats() };
  }

  /**
   * Removes a tenant: closes its engine, drops the registry row, and
   * erases every file belonging to it (`<slug>.db`, WAL/SHM, ANN
   * sidecars). Irreversible.
   */
  async deleteTenant(slug: string): Promise<void> {
    this.assertOpen();
    const normalized = validateTenantSlug(slug);
    this.getTenantRecord(normalized);
    const engine = this.engines.get(normalized);
    if (engine) {
      engine.close();
      this.engines.delete(normalized);
    }
    this.registry.prepare('DELETE FROM rmemory_tenants WHERE slug = ?').run(normalized);
    const prefix = `${normalized}.db`;
    for (const entry of await readdir(this.dir).catch(() => [] as string[])) {
      if (entry.startsWith(prefix)) {
        await rm(join(this.dir, entry), { force: true }).catch(() => undefined);
      }
    }
  }

  /** Closes every cached tenant engine and the registry connection. Idempotent. */
  close(): void {
    if (this.closed) return;
    this.closed = true;
    for (const engine of this.engines.values()) {
      try {
        engine.close();
      } catch {
        /* already closed */
      }
    }
    this.engines.clear();
    try {
      this.registry.close();
    } catch {
      /* already closed */
    }
  }
}
