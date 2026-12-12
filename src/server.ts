#!/usr/bin/env node
/**
 * r-memory HTTP server (localhost-first, no dependencies).
 *
 * Routes: GET /health, POST /remember, /recall, /search, /list,
 * GET /memory?id=, PUT /memory, POST /forget, GET /stats, POST /doctor,
 * plus /verify, /repair, MCP Streamable HTTP at POST /mcp, capture,
 * graph, lifecycle, prune/orphans, feedback, tags, doc similar/
 * duplicates, room search/rename, embed-pending, import-dir, and
 * provenance (see GET /routes for the full list; all routes also
 * answer under the /api/v1 prefix).
 * When RMEM_AUTH_TOKEN / RMEM_READONLY_TOKEN are set, every route
 * except /health requires `Authorization: Bearer <token>` (the
 * read-only token gets 403 on writes). Bind host/port from --host/--port
 * flags or RMEM_HOST/RMEM_PORT (default 127.0.0.1:8767).
 */

import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import { pathToFileURL } from 'node:url';
import { makeSurfaceProvider, openSurfaceMemory } from './surfaces/provider.js';
import { loadSurfaceConfig } from './surfaces/config-file.js';
import { handleJsonRpc } from './mcp.js';
import { TenantManager } from './core/tenants.js';
import { SkillRegistry } from './core/registry.js';
import { syncConfigFromEnv, type SyncTransport, type SyncWatermarkStore } from './core/sync.js';
import type { RMemory } from './core/engine.js';
import type { MemoryType, RecallStrategy, SyncConflictPolicy, SyncDelta } from './core/types.js';
import { errorCodeOf } from './errors.js';

const MAX_BODY_BYTES = 10 * 1024 * 1024;

function sendJson(res: ServerResponse, status: number, value: unknown): void {
  const body = JSON.stringify(value);
  res.writeHead(status, { 'content-type': 'application/json', 'content-length': Buffer.byteLength(body) });
  res.end(body);
}

async function readRawBody(req: IncomingMessage): Promise<string> {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of req) {
    const buf = chunk as Buffer;
    total += buf.length;
    if (total > MAX_BODY_BYTES) throw Object.assign(new Error('Request body too large'), { status: 413 });
    chunks.push(buf);
  }
  return Buffer.concat(chunks).toString('utf8');
}

async function readJsonBody(req: IncomingMessage): Promise<Record<string, unknown>> {
  const text = await readRawBody(req);
  if (!text.trim()) return {};
  const parsed = JSON.parse(text) as unknown;
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new TypeError('JSON body must be an object');
  return parsed as Record<string, unknown>;
}

/** Rejects unknown fields on write routes (silent typos must not drop data). */
function assertAllowedKeys(body: Record<string, unknown>, allowed: readonly string[], route: string): void {
  for (const key of Object.keys(body)) {
    if (!allowed.includes(key)) throw new TypeError(`Unknown field '${key}' for ${route}`);
  }
}

export const ROUTES: string[] = [
  'GET /health',
  'POST /remember',
  'POST /recall',
  'POST /search',
  'POST /list',
  'GET /memory',
  'PUT /memory',
  'POST /forget',
  'GET /stats',
  'POST /doctor',
  'POST /verify',
  'POST /repair',
  'POST /mcp',
  'GET /routes',
  'POST /capture',
  'GET /capture/status',
  'POST /extract/run',
  'GET /graph',
  'GET /neighbors',
  'GET /timeline',
  'GET /provenance',
  'GET /lifecycle/status',
  'GET /lifecycle/deprecated',
  'POST /lifecycle/cycle',
  'POST /lifecycle/promote',
  'POST /prune',
  'POST /orphans',
  'POST /feedback',
  'GET /tags',
  'POST /doc/similar',
  'POST /doc/duplicates',
  'POST /room/search',
  'POST /room/rename',
  'POST /embed-pending',
  'POST /import-dir',
  'POST /skills/lint',
  'POST /skills/similar',
  'GET /skills/ledger',
  'GET /capture/sessions',
  'GET /capture/session',
  'GET /sync/watermark',
  'POST /sync/export',
  'POST /sync/import',
  'GET /tenants',
  'POST /tenants',
  'GET /tenant/stats',
  'POST /tenant/suspend',
  'POST /tenant/reactivate',
  'POST /tenant/delete',
  'POST /tenant/remember',
  'GET /registry/search',
  'GET /registry/list',
  'GET /registry/file',
  'POST /registry/publish',
  'POST /registry/upload',
  'POST /registry/install',
  'POST /registry/yank',
];

/** Routes a read-only token may not call. */
const WRITE_ROUTES = new Set([
  'POST /remember',
  'PUT /memory',
  'POST /forget',
  'POST /capture',
  'POST /extract/run',
  'POST /repair',
  'POST /prune',
  'POST /lifecycle/cycle',
  'POST /lifecycle/promote',
  'POST /feedback',
  'POST /room/rename',
  'POST /embed-pending',
  'POST /import-dir',
  'POST /sync/import',
  'POST /tenants',
  'POST /tenant/suspend',
  'POST /tenant/reactivate',
  'POST /tenant/delete',
  'POST /tenant/remember',
  'POST /registry/publish',
  'POST /registry/upload',
  'POST /registry/install',
  'POST /registry/yank',
]);

function isLoopbackHost(bindHost: string): boolean {
  return bindHost === '127.0.0.1' || bindHost === 'localhost' || bindHost === '::1';
}

function hostHeaderIsLoopback(req: IncomingMessage): boolean {
  const host = req.headers.host;
  if (!host) return true;
  const name = host.startsWith('[') ? host.slice(1, host.indexOf(']')) : host.split(':')[0];
  return name === '127.0.0.1' || name === 'localhost' || name === '::1';
}

function strField(body: Record<string, unknown>, key: string): string | undefined {
  const value = body[key];
  return typeof value === 'string' ? value : undefined;
}

function numField(body: Record<string, unknown>, key: string): number | undefined {
  const value = body[key];
  return typeof value === 'number' ? value : undefined;
}

function boolField(body: Record<string, unknown>, key: string): boolean | undefined {
  const value = body[key];
  return typeof value === 'boolean' ? value : undefined;
}

function tagsField(body: Record<string, unknown>): string[] | undefined {
  const value = body.tags;
  return Array.isArray(value) ? value.filter((v): v is string => typeof v === 'string') : undefined;
}

function typeField(body: Record<string, unknown>): MemoryType | undefined {
  const value = strField(body, 'type') ?? strField(body, 'memoryType');
  if (value === undefined) return undefined;
  const known = ['fact', 'procedure', 'preference', 'decision', 'context', 'note', 'insight', 'reference', 'event'];
  if (!known.includes(value)) throw new TypeError(`Invalid type '${value}'`);
  return value as MemoryType;
}

function sendError(res: ServerResponse, error: unknown): void {
  const code = errorCodeOf(error);
  const message = error instanceof Error ? error.message : String(error);
  const status = (error as { status?: unknown }).status;
  if (typeof status === 'number') {
    sendJson(res, status, { error: message });
  } else if (code === 'VALIDATION') {
    sendJson(res, 400, { error: message });
  } else if (code === 'NOT_FOUND' || /not found/i.test(message)) {
    sendJson(res, 404, { error: message });
  } else if (code === 'SECRET_DETECTED') {
    sendJson(res, 400, { error: 'secret_detected', message });
  } else if (code === 'REJECTED_VALUE') {
    sendJson(res, 409, { error: 'rejected_value', message });
  } else if (code === 'CONFLICT') {
    sendJson(res, 409, { error: 'conflict', message });
  } else if (code === 'QUOTA_EXCEEDED') {
    sendJson(res, 409, { error: 'quota_exceeded', message });
  } else if (code === 'TENANT_SUSPENDED') {
    sendJson(res, 403, { error: 'tenant_suspended', message });
  } else if (code === 'READ_ONLY') {
    sendJson(res, 403, { error: message });
  } else {
    console.error('r-memory-serve:', error);
    sendJson(res, 500, { error: 'Internal server error' });
  }
}

export interface MemoryServerOptions {
  authToken?: string | null;
  /** Bearer token allowed read routes only (writes get 403; MCP tools filtered). */
  readOnlyToken?: string | null;
  /** Bind host; loopback binds reject non-loopback Host headers (DNS-rebinding guard). */
  bindHost?: string;
  /**
   * Background maintenance timers. `true` enables defaults (extract
   * every minute, lifecycle daily, dream every 3 days); an object
   * enables only the intervals it sets (ms, >0); `false` disables.
   * When omitted, `RMEM_SCHEDULER=1` enables the defaults.
   */
  scheduler?: SchedulerOptions | boolean;
  /** Multi-tenancy manager; tenant routes answer 503 when unset. */
  tenants?: TenantManager | null;
  /**
   * Per-tenant bearer tokens as slug -> token. A tenant token may only
   * call `GET /tenants` (filtered to its own record), `GET
   * /tenant/stats` for its own slug, and `POST /tenant/remember` for its
   * own slug; operator routes (suspend/delete/create) and all global
   * routes answer 403. Env form: `RMEM_TENANT_TOKENS=acme:tok,beta:tok2`.
   */
  tenantTokens?: Record<string, string> | null;
  /** Skill registry; registry routes answer 503 when unset. */
  registry?: SkillRegistry | null;
  /**
   * Background delta-sync loop against a transport (file mailbox or a
   * peer HTTP server). Starts immediately, stops on server close.
   */
  sync?: {
    transport: SyncTransport;
    watermarkStore: SyncWatermarkStore;
    intervalMs?: number;
    onError?: (error: unknown) => void;
  } | null;
}

/** Routes a tenant-scoped token may call (slug checks happen in-handler). */
const TENANT_TOKEN_ROUTES = new Set(['GET /tenants', 'GET /tenant/stats', 'POST /tenant/remember']);

/** Parses `slug:token,slug2:token2` (the `RMEM_TENANT_TOKENS` env form). */
export function parseTenantTokensEnv(value: string): Record<string, string> {
  const out: Record<string, string> = {};
  const seenTokens = new Set<string>();
  for (const entry of value.split(',')) {
    const trimmed = entry.trim();
    if (!trimmed) continue;
    const sep = trimmed.indexOf(':');
    const slug = sep > 0 ? trimmed.slice(0, sep).trim() : '';
    const token = sep > 0 ? trimmed.slice(sep + 1).trim() : '';
    if (!slug || !token) throw new TypeError(`Invalid RMEM_TENANT_TOKENS entry '${trimmed}': expected slug:token`);
    if (seenTokens.has(token)) throw new TypeError(`Duplicate token in RMEM_TENANT_TOKENS for slug '${slug}'`);
    if (Object.hasOwn(out, slug)) throw new TypeError(`Duplicate slug in RMEM_TENANT_TOKENS: '${slug}'`);
    seenTokens.add(token);
    out[slug] = token;
  }
  return out;
}

export interface SchedulerOptions {
  lifecycleMs?: number;
  extractMs?: number;
  dreamMs?: number;
  extractBudget?: number;
}

const DEFAULT_SCHEDULER: Required<SchedulerOptions> = {
  lifecycleMs: 24 * 60 * 60 * 1000,
  extractMs: 60 * 1000,
  dreamMs: 72 * 60 * 60 * 1000,
  extractBudget: 50,
};

/**
 * Starts background maintenance timers against an engine instance.
 * Failures are logged and swallowed — a scheduler tick must never
 * crash the server. Returns a stop function; timers are unref'd.
 */
export function startScheduler(mem: RMemory, options: SchedulerOptions): () => void {
  const timers: ReturnType<typeof setInterval>[] = [];
  const running = new Set<string>();
  const run = (label: string, fn: () => Promise<unknown>): void => {
    // A tick slower than its interval must not stack concurrent runs of
    // the same job (each extract/dream pass embeds and scans the store).
    if (running.has(label)) return;
    running.add(label);
    void fn()
      .catch((error: unknown) => {
        console.error(`r-memory-serve scheduler ${label} failed:`, error instanceof Error ? error.message : String(error));
      })
      .finally(() => running.delete(label));
  };
  const every = (ms: number | undefined, label: string, fn: () => Promise<unknown>): void => {
    if (ms !== undefined && Number.isFinite(ms) && ms > 0) {
      const timer = setInterval(() => run(label, fn), ms);
      timer.unref();
      timers.push(timer);
    }
  };
  every(options.lifecycleMs, 'lifecycle', async () => mem.lifecycleCycle());
  every(options.extractMs, 'extract', async () => mem.extractQueueRun({ budget: options.extractBudget ?? DEFAULT_SCHEDULER.extractBudget }));
  every(options.dreamMs, 'dream', async () => mem.dream());
  return () => {
    for (const timer of timers) clearInterval(timer);
  };
}

function resolveScheduler(options: MemoryServerOptions): SchedulerOptions | null {
  const opt = options.scheduler;
  if (opt === false) return null;
  if (opt === true) return { ...DEFAULT_SCHEDULER };
  if (opt && typeof opt === 'object') return { ...opt };
  return process.env.RMEM_SCHEDULER === '1' ? { ...DEFAULT_SCHEDULER } : null;
}

/** Creates the HTTP server around an engine instance (not yet listening). */
export function createMemoryServer(mem: RMemory, options: MemoryServerOptions = {}): Server {
  const authToken = options.authToken ?? process.env.RMEM_AUTH_TOKEN ?? null;
  const readOnlyToken = options.readOnlyToken ?? process.env.RMEM_READONLY_TOKEN ?? null;
  const bindHost = options.bindHost ?? process.env.RMEM_HOST ?? '127.0.0.1';
  const tenants = options.tenants ?? null;
  const registry = options.registry ?? null;
  const tenantSlugByToken = new Map<string, string>(
    Object.entries(options.tenantTokens ?? {}).map(([slug, token]) => [token, slug]),
  );
  const server = createServer(async (req: IncomingMessage, res: ServerResponse) => {
    try {
      const url = new URL(req.url ?? '/', 'http://localhost');
      const method = req.method ?? 'GET';
      const rawPath = url.pathname;
      const path = rawPath.startsWith('/api/v1/') ? rawPath.slice('/api/v1'.length) : rawPath;

      if (isLoopbackHost(bindHost) && !hostHeaderIsLoopback(req)) {
        sendJson(res, 403, { error: 'forbidden_host' });
        return;
      }

      if (path === '/health' && method === 'GET') {
        // Cheap liveness answer: stats() runs a dozen COUNT(*) queries and
        // health is polled constantly by agents/monitors.
        sendJson(res, 200, { ok: true, version: 'ready' });
        return;
      }
      let role: 'admin' | 'readonly' | 'tenant' = 'admin';
      let tokenTenantSlug: string | null = null;
      if (authToken || readOnlyToken || tenantSlugByToken.size > 0) {
        const header = req.headers.authorization ?? '';
        const bearer = header.startsWith('Bearer ') ? header.slice('Bearer '.length) : '';
        if (authToken && header === `Bearer ${authToken}`) {
          role = 'admin';
        } else if (readOnlyToken && header === `Bearer ${readOnlyToken}`) {
          role = 'readonly';
        } else if (bearer && tenantSlugByToken.has(bearer)) {
          role = 'tenant';
          tokenTenantSlug = tenantSlugByToken.get(bearer) as string;
        } else {
          sendJson(res, 401, { error: 'unauthorized' });
          return;
        }
      }
      if (role === 'readonly' && WRITE_ROUTES.has(`${method} ${path}`)) {
        sendJson(res, 403, { error: 'read_only_token' });
        return;
      }
      if (role === 'tenant' && !TENANT_TOKEN_ROUTES.has(`${method} ${path}`)) {
        sendJson(res, 403, { error: 'tenant_token_scope' });
        return;
      }

      if (method === 'POST' && path === '/remember') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['content', 'tags', 'type', 'memoryType', 'room', 'author', 'authorType', 'source', 'sourceType', 'pinned', 'importance', 'entities', 'category', 'deferEmbed', 'slug', 'metadata', 'validFrom', 'validUntil', 'createdAt', 'autoLink'], 'POST /remember');
        const id = await mem.remember({
          content: strField(body, 'content') ?? '',
          tags: tagsField(body),
          type: typeField(body),
          room: strField(body, 'room'),
          author: strField(body, 'author'),
          authorType: strField(body, 'authorType') as never,
          source: strField(body, 'source'),
          sourceType: strField(body, 'sourceType') as never,
          pinned: boolField(body, 'pinned'),
          importance: numField(body, 'importance'),
          entities: Array.isArray(body.entities) ? (body.entities.filter((v): v is string => typeof v === 'string')) : undefined,
          category: strField(body, 'category'),
          deferEmbed: boolField(body, 'deferEmbed'),
          slug: strField(body, 'slug'),
          metadata: body.metadata && typeof body.metadata === 'object' && !Array.isArray(body.metadata) ? (body.metadata as Record<string, unknown>) : undefined,
          validFrom: numField(body, 'validFrom'),
          validUntil: numField(body, 'validUntil'),
          createdAt: numField(body, 'createdAt'),
          autoLink: boolField(body, 'autoLink'),
        });
        sendJson(res, 201, { id });
        return;
      }
      if (method === 'POST' && path === '/recall') {
        const body = await readJsonBody(req);
        const hits = await mem.recall({
          query: strField(body, 'query') ?? '',
          limit: numField(body, 'limit'),
          strategy: strField(body, 'strategy') as RecallStrategy | undefined,
          room: strField(body, 'room'),
          tags: tagsField(body),
          type: typeField(body),
          explain: boolField(body, 'explain'),
          minScore: numField(body, 'minScore'),
          strict: boolField(body, 'strict'),
          minTrust: numField(body, 'minTrust'),
          entities: Array.isArray(body.entities) ? (body.entities.filter((v): v is string => typeof v === 'string')) : undefined,
          category: strField(body, 'category'),
          enrich: boolField(body, 'enrich'),
          mmrLambda: numField(body, 'mmrLambda'),
          jaccardWeight: numField(body, 'jaccardWeight'),
          relatedDepth: numField(body, 'relatedDepth'),
          relatedRelation: strField(body, 'relatedRelation') as never,
          offset: numField(body, 'offset'),
          pack: boolField(body, 'pack'),
          budgetChars: numField(body, 'budgetChars'),
          deadlineMs: numField(body, 'deadlineMs'),
          at: numField(body, 'at'),
          after: numField(body, 'after'),
          before: numField(body, 'before'),
          excludeIds: Array.isArray(body.excludeIds) ? (body.excludeIds.filter((v): v is string => typeof v === 'string')) : undefined,
          strictMinScore: numField(body, 'strictMinScore'),
          quantized: boolField(body, 'quantized'),
          quantizedCandidates: numField(body, 'quantizedCandidates'),
          decayFactor: numField(body, 'decayFactor'),
          salience: typeof body.salience === 'number' || typeof body.salience === 'boolean' ? (body.salience as boolean | number) : undefined,
          recency: typeof body.recency === 'number' || typeof body.recency === 'boolean' ? (body.recency as boolean | number) : undefined,
          filter: body.filter && typeof body.filter === 'object' && !Array.isArray(body.filter) ? (body.filter as Record<string, unknown>) : undefined,
        });
        sendJson(res, 200, { results: hits });
        return;
      }
      if (method === 'POST' && path === '/search') {
        const body = await readJsonBody(req);
        const hits = await mem.search(strField(body, 'query') ?? '', { limit: numField(body, 'limit') });
        sendJson(res, 200, { results: hits });
        return;
      }
      if (method === 'POST' && path === '/list') {
        const body = await readJsonBody(req);
        const rows = mem.list({
          limit: numField(body, 'limit'),
          offset: numField(body, 'offset'),
          room: strField(body, 'room'),
          tags: tagsField(body),
          type: typeField(body),
          includeDeprecated: boolField(body, 'includeDeprecated'),
        });
        sendJson(res, 200, { memories: rows });
        return;
      }
      if (method === 'GET' && path === '/memory') {
        const id = url.searchParams.get('id') ?? '';
        const memory = mem.get(id);
        if (!memory) {
          sendJson(res, 404, { error: `Memory not found: ${id}` });
          return;
        }
        sendJson(res, 200, memory);
        return;
      }
      if (method === 'PUT' && path === '/memory') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['id', 'content', 'tags', 'pinned', 'importance', 'type', 'memoryType', 'author', 'authorType', 'source', 'sourceType', 'slug', 'metadata', 'validFrom', 'validUntil', 'entities', 'category'], 'PUT /memory');
        const id = strField(body, 'id') ?? '';
        const updated = await mem.update(id, {
          content: strField(body, 'content'),
          tags: tagsField(body),
          pinned: boolField(body, 'pinned'),
          importance: numField(body, 'importance'),
          type: typeField(body),
          author: strField(body, 'author'),
          authorType: strField(body, 'authorType') as never,
          source: strField(body, 'source'),
          sourceType: strField(body, 'sourceType') as never,
          slug: strField(body, 'slug'),
          metadata: body.metadata && typeof body.metadata === 'object' && !Array.isArray(body.metadata) ? (body.metadata as Record<string, unknown>) : undefined,
          validFrom: numField(body, 'validFrom'),
          validUntil: numField(body, 'validUntil'),
          entities: Array.isArray(body.entities) ? (body.entities.filter((v): v is string => typeof v === 'string')) : undefined,
          category: strField(body, 'category'),
        });
        if (!updated) {
          sendJson(res, 404, { error: `Memory not found: ${id}` });
          return;
        }
        sendJson(res, 200, updated);
        return;
      }
      if (method === 'POST' && path === '/forget') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['id', 'hard', 'reason'], 'POST /forget');
        const id = strField(body, 'id') ?? '';
        const forgotten = mem.forget(id, { hard: boolField(body, 'hard'), reason: strField(body, 'reason') });
        if (!forgotten) {
          sendJson(res, 404, { error: `Memory not found: ${id}` });
          return;
        }
        sendJson(res, 200, { id, forgotten: true });
        return;
      }
      if (method === 'GET' && path === '/stats') {
        sendJson(res, 200, mem.stats());
        return;
      }
      if (method === 'POST' && path === '/doctor') {
        sendJson(res, 200, mem.doctor());
        return;
      }
      if (method === 'POST' && path === '/verify') {
        sendJson(res, 200, mem.verify());
        return;
      }
      if (method === 'POST' && path === '/repair') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['reembedMissing'], 'POST /repair');
        sendJson(res, 200, await mem.repair({ reembedMissing: boolField(body, 'reembedMissing') }));
        return;
      }
      if (path === '/mcp') {
        if (method !== 'POST') {
          sendJson(res, 405, { error: 'Method not allowed: POST JSON-RPC to /mcp' });
          return;
        }
        const raw = await readRawBody(req);
        const response = await handleJsonRpc(mem, raw, {
          fence: process.env.RMEM_MCP_FENCE !== '0',
          readOnly: role === 'readonly',
        });
        if (response === null) {
          res.writeHead(202);
          res.end();
          return;
        }
        sendJson(res, 200, response);
        return;
      }
      if (method === 'GET' && path === '/routes') {
        sendJson(res, 200, { routes: ROUTES, versionPrefix: '/api/v1' });
        return;
      }
      if (method === 'POST' && path === '/capture') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['sessionId', 'role', 'content', 'source'], 'POST /capture');
        const id = mem.capture({
          sessionId: strField(body, 'sessionId') ?? 'http',
          role: strField(body, 'role'),
          content: strField(body, 'content') ?? '',
          source: strField(body, 'source'),
        });
        sendJson(res, 201, { id });
        return;
      }
      if (method === 'GET' && path === '/capture/status') {
        sendJson(res, 200, mem.captureStatus());
        return;
      }
      if (method === 'GET' && path === '/capture/sessions') {
        sendJson(res, 200, { sessions: mem.captureSessions() });
        return;
      }
      if (method === 'GET' && path === '/capture/session') {
        const id = url.searchParams.get('id') ?? '';
        const limit = Number(url.searchParams.get('limit') ?? '200');
        sendJson(res, 200, { turns: mem.captureSessionTurns(id, Number.isFinite(limit) && limit > 0 ? limit : 200) });
        return;
      }
      if (method === 'POST' && path === '/skills/lint') {
        const body = await readJsonBody(req);
        sendJson(res, 200, { issues: mem.skillLint(strField(body, 'slug')) });
        return;
      }
      if (method === 'POST' && path === '/skills/similar') {
        const body = await readJsonBody(req);
        const results = await mem.skillSimilar(strField(body, 'target') ?? '', { limit: numField(body, 'limit'), threshold: numField(body, 'threshold') });
        sendJson(res, 200, { results });
        return;
      }
      if (method === 'GET' && path === '/skills/ledger') {
        const slug = url.searchParams.get('slug') ?? undefined;
        const limit = Number(url.searchParams.get('limit') ?? '100');
        sendJson(res, 200, { entries: mem.skillLedger(slug, Number.isFinite(limit) && limit > 0 ? limit : 100) });
        return;
      }
      if (method === 'POST' && path === '/extract/run') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['budget', 'maxAttempts'], 'POST /extract/run');
        sendJson(res, 200, await mem.extractQueueRun({ budget: numField(body, 'budget'), maxAttempts: numField(body, 'maxAttempts') }));
        return;
      }
      if (method === 'GET' && path === '/graph') {
        const id = url.searchParams.get('id') ?? '';
        if (!mem.get(id)) {
          sendJson(res, 404, { error: `Memory not found: ${id}` });
          return;
        }
        sendJson(res, 200, {
          id,
          edges: mem.edgesFor(id),
          neighbors: mem.neighbors(id, (url.searchParams.get('relation') ?? undefined) as never),
        });
        return;
      }
      if (method === 'GET' && path === '/neighbors') {
        const id = url.searchParams.get('id') ?? '';
        sendJson(res, 200, mem.neighbors(id, (url.searchParams.get('relation') ?? undefined) as never));
        return;
      }
      if (method === 'GET' && path === '/timeline') {
        const id = url.searchParams.get('id') ?? '';
        const limit = Number(url.searchParams.get('limit') ?? '50');
        sendJson(res, 200, mem.timeline(id, Number.isFinite(limit) && limit > 0 ? limit : 50));
        return;
      }
      if (method === 'GET' && path === '/provenance') {
        const id = url.searchParams.get('id') ?? '';
        const report = mem.provenance(id);
        if (!report) {
          sendJson(res, 404, { error: `Memory not found: ${id}` });
          return;
        }
        sendJson(res, 200, report);
        return;
      }
      if (method === 'GET' && path === '/lifecycle/status') {
        const stats = mem.stats();
        sendJson(res, 200, { active: stats.memories, deprecated: stats.deprecated });
        return;
      }
      if (method === 'GET' && path === '/lifecycle/deprecated') {
        const rows = mem.list({ includeDeprecated: true, limit: 1000 }).filter((m) => m.deprecatedAt !== null);
        sendJson(res, 200, { memories: rows });
        return;
      }
      if (method === 'POST' && path === '/lifecycle/cycle') {
        await readJsonBody(req).catch(() => ({}));
        sendJson(res, 200, mem.lifecycleCycle());
        return;
      }
      if (method === 'POST' && path === '/lifecycle/promote') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['id'], 'POST /lifecycle/promote');
        const id = strField(body, 'id') ?? '';
        sendJson(res, 200, { id, promoted: mem.restore(id) });
        return;
      }
      if (method === 'POST' && path === '/prune') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['deprecatedTtlDays', 'dryRun'], 'POST /prune');
        sendJson(res, 200, mem.prune({ deprecatedTtlDays: numField(body, 'deprecatedTtlDays'), dryRun: boolField(body, 'dryRun') }));
        return;
      }
      if (method === 'POST' && path === '/orphans') {
        const body = await readJsonBody(req);
        sendJson(res, 200, mem.orphans({ limit: numField(body, 'limit') }));
        return;
      }
      if (method === 'POST' && path === '/feedback') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['id', 'helpful'], 'POST /feedback');
        const id = strField(body, 'id') ?? '';
        if (typeof body.helpful !== 'boolean') throw new TypeError('helpful must be a boolean');
        const importance = await mem.feedback(id, body.helpful);
        if (importance === null) {
          sendJson(res, 404, { error: `Memory not found: ${id}` });
          return;
        }
        sendJson(res, 200, { id, importance });
        return;
      }
      if (method === 'GET' && path === '/tags') {
        sendJson(res, 200, { tags: mem.listTags() });
        return;
      }
      if (method === 'POST' && path === '/doc/similar') {
        const body = await readJsonBody(req);
        const results = await mem.documentSimilar(strField(body, 'target') ?? '', { limit: numField(body, 'limit'), threshold: numField(body, 'threshold') });
        sendJson(res, 200, { results });
        return;
      }
      if (method === 'POST' && path === '/doc/duplicates') {
        const body = await readJsonBody(req);
        sendJson(res, 200, { results: mem.documentDuplicates({ limit: numField(body, 'limit'), threshold: numField(body, 'threshold') }) });
        return;
      }
      if (method === 'POST' && path === '/room/search') {
        const body = await readJsonBody(req);
        const query = strField(body, 'query') ?? '';
        const limit = numField(body, 'limit') ?? 10;
        const merged: Array<{ room: string; hit: Awaited<ReturnType<typeof mem.recall>>[number] }> = [];
        for (const room of mem.listRooms()) {
          for (const hit of await mem.recall({ query, room: room.slug, limit })) {
            merged.push({ room: room.slug, hit });
          }
        }
        merged.sort((a, b) => (b.hit.score ?? 0) - (a.hit.score ?? 0));
        sendJson(res, 200, { results: merged.slice(0, limit).map(({ room, hit }) => ({ room, ...hit })) });
        return;
      }
      if (method === 'POST' && path === '/room/rename') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['from', 'to'], 'POST /room/rename');
        sendJson(res, 200, { renamed: mem.renameRoom(strField(body, 'from') ?? '', strField(body, 'to') ?? '') });
        return;
      }
      if (method === 'POST' && path === '/embed-pending') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['limit'], 'POST /embed-pending');
        sendJson(res, 200, await mem.embedPending(numField(body, 'limit') ?? 100));
        return;
      }
      if (method === 'POST' && path === '/import-dir') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['path', 'recursive', 'dryRun', 'deferEmbed', 'asDoc', 'asMemory', 'room', 'author'], 'POST /import-dir');
        const result = await mem.importDirectory(strField(body, 'path') ?? '', {
          recursive: boolField(body, 'recursive'),
          dryRun: boolField(body, 'dryRun'),
          deferEmbed: boolField(body, 'deferEmbed'),
          asDoc: boolField(body, 'asDoc'),
          asMemory: boolField(body, 'asMemory'),
          room: strField(body, 'room'),
          author: strField(body, 'author'),
        });
        sendJson(res, 200, result);
        return;
      }
      if (method === 'GET' && path === '/sync/watermark') {
        sendJson(res, 200, { watermark: mem.syncWatermark() });
        return;
      }
      if (method === 'POST' && path === '/sync/export') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['sinceSeq', 'withEmbeddings'], 'POST /sync/export');
        sendJson(res, 200, mem.exportDelta({
          sinceSeq: numField(body, 'sinceSeq') ?? 0,
          withEmbeddings: boolField(body, 'withEmbeddings'),
        }));
        return;
      }
      if (method === 'POST' && path === '/sync/import') {
        const body = await readJsonBody(req);
        assertAllowedKeys(body, ['delta', 'onConflict', 'deferEmbed'], 'POST /sync/import');
        const delta = body.delta as SyncDelta | undefined;
        if (!delta || typeof delta !== 'object') throw new TypeError('POST /sync/import requires a delta object');
        sendJson(res, 200, await mem.importDelta(delta, {
          onConflict: strField(body, 'onConflict') as SyncConflictPolicy | undefined,
          deferEmbed: boolField(body, 'deferEmbed'),
        }));
        return;
      }
      if (path === '/tenants' || path.startsWith('/tenant/')) {
        if (!tenants) {
          sendJson(res, 503, { error: 'tenants_not_configured' });
          return;
        }
        if (method === 'GET' && path === '/tenants') {
          const all = tenants.listTenants();
          sendJson(res, 200, tokenTenantSlug ? all.filter((t) => t.slug === tokenTenantSlug) : all);
          return;
        }
        if (method === 'POST' && path === '/tenants') {
          const body = await readJsonBody(req);
          assertAllowedKeys(body, ['slug', 'quotaMaxMemories', 'metadata'], 'POST /tenants');
          const metadata = body.metadata && typeof body.metadata === 'object' && !Array.isArray(body.metadata)
            ? (body.metadata as Record<string, unknown>)
            : undefined;
          sendJson(res, 201, tenants.createTenant(strField(body, 'slug') ?? '', {
            quotaMaxMemories: numField(body, 'quotaMaxMemories') ?? null,
            metadata,
          }));
          return;
        }
        if (method === 'GET' && path === '/tenant/stats') {
          const slug = url.searchParams.get('slug') ?? '';
          if (tokenTenantSlug && slug !== tokenTenantSlug) {
            sendJson(res, 403, { error: 'tenant_token_scope' });
            return;
          }
          sendJson(res, 200, tenants.tenantStats(slug));
          return;
        }
        if (method === 'POST' && path === '/tenant/remember') {
          const body = await readJsonBody(req);
          assertAllowedKeys(body, ['slug', 'content', 'tags'], 'POST /tenant/remember');
          const tenantSlug = strField(body, 'slug') ?? '';
          if (tokenTenantSlug && tenantSlug !== tokenTenantSlug) {
            sendJson(res, 403, { error: 'tenant_token_scope' });
            return;
          }
          const id = await tenants.remember(tenantSlug, { content: strField(body, 'content') ?? '', tags: tagsField(body) });
          sendJson(res, 201, { id, tenant: tenantSlug });
          return;
        }
        if (method === 'POST' && (path === '/tenant/suspend' || path === '/tenant/reactivate' || path === '/tenant/delete')) {
          const body = await readJsonBody(req);
          assertAllowedKeys(body, ['slug'], `POST ${path}`);
          const tenantSlug = strField(body, 'slug') ?? '';
          if (path === '/tenant/suspend') {
            sendJson(res, 200, tenants.suspendTenant(tenantSlug));
          } else if (path === '/tenant/reactivate') {
            sendJson(res, 200, tenants.reactivateTenant(tenantSlug));
          } else {
            await tenants.deleteTenant(tenantSlug);
            sendJson(res, 200, { slug: tenantSlug, deleted: true });
          }
          return;
        }
      }
      if (path.startsWith('/registry')) {
        if (!registry) {
          sendJson(res, 503, { error: 'registry_not_configured' });
          return;
        }
        if (method === 'GET' && path === '/registry/search') {
          sendJson(res, 200, await registry.search(url.searchParams.get('q') ?? ''));
          return;
        }
        if (method === 'GET' && path === '/registry/list') {
          const name = url.searchParams.get('name');
          sendJson(res, 200, await registry.list(name ?? undefined));
          return;
        }
        if (method === 'GET' && path === '/registry/file') {
          const file = await registry.readEntryFile(
            url.searchParams.get('name') ?? '',
            url.searchParams.get('version') ?? '',
            url.searchParams.get('path') ?? '',
          );
          sendJson(res, 200, { sha256: file.sha256, contentBase64: file.content.toString('base64') });
          return;
        }
        if (method === 'POST' && path === '/registry/upload') {
          const body = await readJsonBody(req);
          assertAllowedKeys(body, ['name', 'version', 'files', 'description', 'force', 'signingKeyPem'], 'POST /registry/upload');
          const rawFiles = body.files;
          if (!Array.isArray(rawFiles)) throw new TypeError('POST /registry/upload requires a files array');
          const entries = rawFiles.map((entry, i) => {
            const record = entry && typeof entry === 'object' ? (entry as Record<string, unknown>) : {};
            const filePath = typeof record.path === 'string' ? record.path : '';
            const contentBase64 = typeof record.contentBase64 === 'string' ? record.contentBase64 : '';
            if (!filePath || !contentBase64) throw new TypeError(`POST /registry/upload files[${i}] requires path and contentBase64`);
            return { path: filePath, buffer: Buffer.from(contentBase64, 'base64') };
          });
          sendJson(res, 201, await registry.publishEntries(strField(body, 'name') ?? '', strField(body, 'version') ?? '0.1.0', entries, {
            description: strField(body, 'description'),
            force: boolField(body, 'force'),
            signingKeyPem: strField(body, 'signingKeyPem'),
          }));
          return;
        }
        if (method === 'POST' && path === '/registry/publish') {
          const body = await readJsonBody(req);
          assertAllowedKeys(body, ['dir', 'name', 'version', 'force', 'signingKeyPem'], 'POST /registry/publish');
          sendJson(res, 201, await registry.publish(strField(body, 'dir') ?? '', {
            name: strField(body, 'name'),
            version: strField(body, 'version'),
            force: boolField(body, 'force'),
            signingKeyPem: strField(body, 'signingKeyPem'),
          }));
          return;
        }
        if (method === 'POST' && path === '/registry/install') {
          const body = await readJsonBody(req);
          assertAllowedKeys(body, ['name', 'version', 'targetDir', 'allowYanked', 'trustedPublicKeys', 'requireSignature'], 'POST /registry/install');
          sendJson(res, 200, await registry.install(strField(body, 'name') ?? '', strField(body, 'version') ?? 'latest', strField(body, 'targetDir') ?? '', {
            allowYanked: boolField(body, 'allowYanked'),
            requireSignature: boolField(body, 'requireSignature'),
            trustedPublicKeys: Array.isArray(body.trustedPublicKeys)
              ? (body.trustedPublicKeys.filter((v): v is string => typeof v === 'string'))
              : undefined,
          }));
          return;
        }
        if (method === 'POST' && path === '/registry/yank') {
          const body = await readJsonBody(req);
          assertAllowedKeys(body, ['name', 'version'], 'POST /registry/yank');
          sendJson(res, 200, await registry.yank(strField(body, 'name') ?? '', strField(body, 'version') ?? ''));
          return;
        }
      }
      sendJson(res, 404, { error: `Route not found: ${method} ${path}` });
    } catch (error) {
      sendError(res, error);
    }
  });
  const schedulerOpts = resolveScheduler(options);
  if (schedulerOpts) {
    const stop = startScheduler(mem, schedulerOpts);
    server.on('close', stop);
  }
  if (options.sync) {
    const stopSync = mem.startSync(options.sync.transport, {
      intervalMs: options.sync.intervalMs ?? 60_000,
      watermarkStore: options.sync.watermarkStore,
      onError: options.sync.onError,
      runImmediately: true,
    });
    server.on('close', stopSync);
  }
  return server;
}

function parseServerFlags(argv: string[]): { db?: string; collection?: string; provider?: string; host: string; port: number } {
  const fileConfig = loadSurfaceConfig();
  const out: { db?: string; collection?: string; provider?: string; host: string; port: number } = {
    host: process.env.RMEM_HOST ?? fileConfig.host ?? '127.0.0.1',
    port: Number(process.env.RMEM_PORT ?? fileConfig.port ?? 8767),
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--db') out.db = argv[++i];
    else if (argv[i] === '--collection') out.collection = argv[++i];
    else if (argv[i] === '--provider') out.provider = argv[++i];
    else if (argv[i] === '--host') out.host = argv[++i];
    else if (argv[i] === '--port') out.port = Number(argv[++i]);
  }
  return out;
}

const isMain = process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  const flags = parseServerFlags(process.argv.slice(2));
  const mem = openSurfaceMemory(flags);
  const tenants = process.env.RMEM_TENANT_DIR
    ? new TenantManager({ dir: process.env.RMEM_TENANT_DIR, embeddingProvider: () => makeSurfaceProvider(flags.provider) })
    : null;
  const registry = process.env.RMEM_REGISTRY_DIR ? new SkillRegistry(process.env.RMEM_REGISTRY_DIR) : null;
  const tenantTokens = process.env.RMEM_TENANT_TOKENS ? parseTenantTokensEnv(process.env.RMEM_TENANT_TOKENS) : null;
  const syncConfig = syncConfigFromEnv(process.env, flags.db ?? process.env.RMEM_DB ?? 'r-memory.db');
  const server = createMemoryServer(mem, {
    readOnlyToken: process.env.RMEM_READONLY_TOKEN ?? null,
    bindHost: flags.host,
    tenants,
    registry,
    tenantTokens,
    sync: syncConfig
      ? { transport: syncConfig.transport, watermarkStore: syncConfig.watermarkStore, intervalMs: syncConfig.intervalMs }
      : null,
  });
  server.listen(flags.port, flags.host, () => {
    console.log(`r-memory-serve listening on http://${flags.host}:${flags.port}`);
  });
  const shutdown = (): void => {
    server.close(() => {
      tenants?.close();
      mem.close();
      process.exit(0);
    });
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}
