#!/usr/bin/env node
/**
 * r-memory HTTP server (localhost-first, no dependencies).
 *
 * Routes: GET /health, POST /remember, /recall, /search, /list,
 * GET /memory?id=, PUT /memory, POST /forget, GET /stats, POST /doctor.
 * When RMEM_AUTH_TOKEN is set, every route except /health requires
 * `Authorization: Bearer <token>`. Bind host/port from --host/--port
 * flags or RMEM_HOST/RMEM_PORT (default 127.0.0.1:8767).
 */

import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import { pathToFileURL } from 'node:url';
import { openSurfaceMemory } from './surfaces/provider.js';
import type { RMemory } from './core/engine.js';
import type { MemoryType, RecallStrategy } from './core/types.js';
import { errorCodeOf } from './errors.js';

const MAX_BODY_BYTES = 10 * 1024 * 1024;

function sendJson(res: ServerResponse, status: number, value: unknown): void {
  const body = JSON.stringify(value);
  res.writeHead(status, { 'content-type': 'application/json', 'content-length': Buffer.byteLength(body) });
  res.end(body);
}

async function readJsonBody(req: IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of req) {
    const buf = chunk as Buffer;
    total += buf.length;
    if (total > MAX_BODY_BYTES) throw Object.assign(new Error('Request body too large'), { status: 413 });
    chunks.push(buf);
  }
  const text = Buffer.concat(chunks).toString('utf8');
  if (!text.trim()) return {};
  const parsed = JSON.parse(text) as unknown;
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new TypeError('JSON body must be an object');
  return parsed as Record<string, unknown>;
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
  } else if (code === 'READ_ONLY') {
    sendJson(res, 403, { error: message });
  } else {
    console.error('r-memory-serve:', error);
    sendJson(res, 500, { error: 'Internal server error' });
  }
}

/** Creates the HTTP server around an engine instance (not yet listening). */
export function createMemoryServer(mem: RMemory, options: { authToken?: string | null } = {}): Server {
  const authToken = options.authToken ?? process.env.RMEM_AUTH_TOKEN ?? null;
  return createServer(async (req: IncomingMessage, res: ServerResponse) => {
    try {
      const url = new URL(req.url ?? '/', 'http://localhost');
      const method = req.method ?? 'GET';
      const path = url.pathname;

      if (path === '/health' && method === 'GET') {
        sendJson(res, 200, { ok: true, version: mem.stats().dimensions > 0 ? 'ready' : 'starting' });
        return;
      }
      if (authToken) {
        const header = req.headers.authorization ?? '';
        if (header !== `Bearer ${authToken}`) {
          sendJson(res, 401, { error: 'unauthorized' });
          return;
        }
      }

      if (method === 'POST' && path === '/remember') {
        const body = await readJsonBody(req);
        const id = await mem.remember({
          content: strField(body, 'content') ?? '',
          tags: tagsField(body),
          type: typeField(body),
          room: strField(body, 'room'),
          author: strField(body, 'author'),
          pinned: boolField(body, 'pinned'),
          importance: numField(body, 'importance'),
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
        const id = strField(body, 'id') ?? '';
        const updated = await mem.update(id, {
          content: strField(body, 'content'),
          tags: tagsField(body),
          pinned: boolField(body, 'pinned'),
          importance: numField(body, 'importance'),
          type: typeField(body),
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
      sendJson(res, 404, { error: `Route not found: ${method} ${path}` });
    } catch (error) {
      sendError(res, error);
    }
  });
}

function parseServerFlags(argv: string[]): { db?: string; collection?: string; provider?: string; host: string; port: number } {
  const out: { db?: string; collection?: string; provider?: string; host: string; port: number } = {
    host: process.env.RMEM_HOST ?? '127.0.0.1',
    port: Number(process.env.RMEM_PORT ?? '8767'),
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
  const server = createMemoryServer(mem);
  server.listen(flags.port, flags.host, () => {
    console.log(`r-memory-serve listening on http://${flags.host}:${flags.port}`);
  });
  const shutdown = (): void => {
    server.close(() => {
      mem.close();
      process.exit(0);
    });
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}
