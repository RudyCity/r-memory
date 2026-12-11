#!/usr/bin/env node
/**
 * r-memory MCP server (stdio, JSON-RPC 2.0, newline-delimited).
 *
 * Thin transport over the RMemory engine: decode tool args, call the
 * library, wrap stored text in a data fence so agents treat recalled
 * content as data rather than instructions (disable with
 * RMEM_MCP_FENCE=0, or RMEM_MCP_READONLY=1 to reject write tools).
 *
 * Config via env/flags: --db, --collection, --provider (see surfaces/provider).
 */

import { readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { openSurfaceMemory } from './surfaces/provider.js';
import type { RMemory } from './core/engine.js';

function packageVersion(): string {
  try {
    const raw = readFileSync(new URL('../package.json', import.meta.url), 'utf8');
    const parsed = JSON.parse(raw) as { version?: unknown };
    return typeof parsed.version === 'string' ? parsed.version : '0.0.0';
  } catch {
    return '0.0.0';
  }
}

const VERSION = packageVersion();
const PROTOCOL_VERSION = '2025-06-18';

interface ToolDef {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
  readOnly?: boolean;
}

const str = { type: 'string' };
const num = { type: 'number' };
const bool = { type: 'boolean' };
const strArr = { type: 'array', items: { type: 'string' } };

export const TOOLS: ToolDef[] = [
  { name: 'remember', description: 'Store a long-term memory', inputSchema: { type: 'object', properties: { content: str, tags: strArr, type: str, room: str, author: str, pinned: bool, importance: num }, required: ['content'] } },
  { name: 'recall', description: 'Recall memories by meaning and keyword (fusion ranking)', readOnly: true, inputSchema: { type: 'object', properties: { query: str, limit: num, strategy: str, room: str, tags: strArr, explain: bool, relatedDepth: num }, required: ['query'] } },
  { name: 'search', description: 'Keyword-only search over memory content, tags, and types', readOnly: true, inputSchema: { type: 'object', properties: { query: str, limit: num }, required: ['query'] } },
  { name: 'list', description: 'List active memories', readOnly: true, inputSchema: { type: 'object', properties: { limit: num, offset: num, room: str } } },
  { name: 'get', description: 'Fetch one memory by id', readOnly: true, inputSchema: { type: 'object', properties: { id: str }, required: ['id'] } },
  { name: 'update', description: 'Partially update a memory', inputSchema: { type: 'object', properties: { id: str, content: str, tags: strArr, pinned: bool, importance: num, type: str }, required: ['id'] } },
  { name: 'forget', description: 'Soft-delete a memory (hard=true erases; reason=wrong tombstones)', inputSchema: { type: 'object', properties: { id: str, hard: bool, reason: str }, required: ['id'] } },
  { name: 'restore', description: 'Undo a soft delete', inputSchema: { type: 'object', properties: { id: str }, required: ['id'] } },
  { name: 'stats', description: 'Store-wide counters', readOnly: true, inputSchema: { type: 'object', properties: {} } },
  { name: 'room_create', description: 'Create a shared room', inputSchema: { type: 'object', properties: { slug: str, title: str }, required: ['slug'] } },
  { name: 'room_list', description: 'List rooms', readOnly: true, inputSchema: { type: 'object', properties: {} } },
  { name: 'room_recall', description: 'Recall within one room', readOnly: true, inputSchema: { type: 'object', properties: { slug: str, query: str, limit: num }, required: ['slug', 'query'] } },
  { name: 'doc_search', description: 'Search document chunks semantically and by keyword', readOnly: true, inputSchema: { type: 'object', properties: { query: str, limit: num }, required: ['query'] } },
  { name: 'doctor', description: 'Store health report', readOnly: true, inputSchema: { type: 'object', properties: {} } },
];

const READONLY_TOOLS = new Set(TOOLS.filter((t) => t.readOnly).map((t) => t.name));

export interface McpOptions {
  fence?: boolean;
  readOnly?: boolean;
}

function fenceText(text: string): string {
  return `<r-memory-stored-data>\n${text.replace(/r-memory-stored-data/g, 'r-memory-stored\\-data')}\n</r-memory-stored-data>`;
}

interface JsonRpcRequest {
  jsonrpc?: unknown;
  id?: unknown;
  method?: unknown;
  params?: unknown;
}

function argsObject(params: unknown): Record<string, unknown> {
  if (!params || typeof params !== 'object') return {};
  const outer = params as Record<string, unknown>;
  const args = outer.arguments;
  return args && typeof args === 'object' ? (args as Record<string, unknown>) : {};
}

function reqString(args: Record<string, unknown>, key: string): string {
  const value = args[key];
  if (typeof value !== 'string' || value.length === 0) throw new Error(`Missing required string argument: ${key}`);
  return value;
}

function optString(args: Record<string, unknown>, key: string): string | undefined {
  const value = args[key];
  return typeof value === 'string' ? value : undefined;
}

function optNumber(args: Record<string, unknown>, key: string): number | undefined {
  const value = args[key];
  return typeof value === 'number' ? value : undefined;
}

function optBool(args: Record<string, unknown>, key: string): boolean | undefined {
  const value = args[key];
  return typeof value === 'boolean' ? value : undefined;
}

function optTags(args: Record<string, unknown>): string[] | undefined {
  const value = args.tags;
  return Array.isArray(value) ? value.filter((v): v is string => typeof v === 'string') : undefined;
}

function optType(args: Record<string, unknown>): import('./core/types.js').MemoryType | undefined {
  const value = optString(args, 'type') ?? optString(args, 'memoryType');
  if (value === undefined) return undefined;
  const known = ['fact', 'procedure', 'preference', 'decision', 'context', 'note', 'insight', 'reference', 'event'];
  if (!known.includes(value)) throw new Error(`Invalid type '${value}'. Valid values: ${known.join(', ')}`);
  return value as import('./core/types.js').MemoryType;
}

async function callTool(mem: RMemory, name: string, args: Record<string, unknown>, options: McpOptions): Promise<unknown> {
  const fence = options.fence !== false;
  switch (name) {
    case 'remember': {
      const id = await mem.remember({
        content: reqString(args, 'content'),
        tags: optTags(args),
        type: optType(args),
        room: optString(args, 'room'),
        author: optString(args, 'author'),
        pinned: optBool(args, 'pinned'),
        importance: optNumber(args, 'importance'),
      });
      return { id };
    }
    case 'recall': {
      const hits = await mem.recall({
        query: reqString(args, 'query'),
        limit: optNumber(args, 'limit'),
        strategy: optString(args, 'strategy') as never,
        room: optString(args, 'room'),
        tags: optTags(args),
        explain: optBool(args, 'explain'),
        relatedDepth: optNumber(args, 'relatedDepth'),
      });
      void fence;
      return hits;
    }
    case 'search': {
      return mem.search(reqString(args, 'query'), { limit: optNumber(args, 'limit') });
    }
    case 'list': {
      return mem.list({ limit: optNumber(args, 'limit'), offset: optNumber(args, 'offset'), room: optString(args, 'room') });
    }
    case 'get': {
      const memory = mem.get(reqString(args, 'id'));
      if (!memory) throw new Error(`Memory not found: ${reqString(args, 'id')}`);
      return memory;
    }
    case 'update': {
      const updated = await mem.update(reqString(args, 'id'), {
        content: optString(args, 'content'),
        tags: optTags(args),
        pinned: optBool(args, 'pinned'),
        importance: optNumber(args, 'importance'),
        type: optType(args),
      });
      if (!updated) throw new Error(`Memory not found: ${reqString(args, 'id')}`);
      return updated;
    }
    case 'forget': {
      const id = reqString(args, 'id');
      if (!mem.forget(id, { hard: optBool(args, 'hard'), reason: optString(args, 'reason') })) {
        throw new Error(`Memory not found: ${id}`);
      }
      return { id, forgotten: true };
    }
    case 'restore': {
      const id = reqString(args, 'id');
      return { id, restored: mem.restore(id) };
    }
    case 'stats':
      return mem.stats();
    case 'room_create': {
      return mem.createRoom(reqString(args, 'slug'), optString(args, 'title'));
    }
    case 'room_list':
      return mem.listRooms();
    case 'room_recall': {
      return mem.recall({ query: reqString(args, 'query'), room: reqString(args, 'slug'), limit: optNumber(args, 'limit') });
    }
    case 'doc_search': {
      return mem.searchDocuments(reqString(args, 'query'), { limit: optNumber(args, 'limit') });
    }
    case 'doctor':
      return mem.doctor();
    default:
      throw new Error(`Unknown tool: ${name}`);
  }
}

/**
 * Handles one JSON-RPC request line. Returns the response object, or
 * null for notifications (no response per JSON-RPC spec).
 */
export async function handleJsonRpc(mem: RMemory, raw: string, options: McpOptions = {}): Promise<Record<string, unknown> | null> {
  let parsed: JsonRpcRequest;
  try {
    parsed = JSON.parse(raw) as JsonRpcRequest;
  } catch {
    return { jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } };
  }
  const isNotification = parsed.id === undefined || parsed.id === null;
  const respond = (result: unknown): Record<string, unknown> => ({ jsonrpc: '2.0', id: parsed.id ?? null, result });
  const fail = (code: number, message: string): Record<string, unknown> => ({ jsonrpc: '2.0', id: parsed.id ?? null, error: { code, message } });

  const method = typeof parsed.method === 'string' ? parsed.method : '';
  try {
    if (method === 'initialize') {
      return respond({
        protocolVersion: PROTOCOL_VERSION,
        capabilities: { tools: {} },
        serverInfo: { name: 'r-memory', version: VERSION },
      });
    }
    if (method === 'ping') return respond({});
    if (method.startsWith('notifications/')) return null;
    if (method === 'tools/list') {
      const tools = options.readOnly === true ? TOOLS.filter((t) => t.readOnly) : TOOLS;
      return respond({ tools });
    }
    if (method === 'tools/call') {
      const params = (parsed.params && typeof parsed.params === 'object' ? parsed.params : {}) as Record<string, unknown>;
      const name = typeof params.name === 'string' ? params.name : '';
      const known = TOOLS.some((t) => t.name === name);
      if (!known) return fail(-32602, `Unknown tool: ${name}`);
      if (options.readOnly === true && !READONLY_TOOLS.has(name)) {
        return respond({ content: [{ type: 'text', text: `Tool '${name}' is read-only refused by server configuration` }], isError: true });
      }
      const args = argsObject(params);
      try {
        const result = await callTool(mem, name, args, options);
        const isRead = READONLY_TOOLS.has(name);
        const text = typeof result === 'string' ? result : JSON.stringify(result, null, 2);
        return respond({
          content: [{ type: 'text', text: isRead && options.fence !== false ? fenceText(text) : text }],
          isError: false,
        });
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        return respond({ content: [{ type: 'text', text: `Error: ${message}` }], isError: true });
      }
    }
    if (isNotification) return null;
    return fail(-32601, `Method not found: ${method}`);
  } catch (error) {
    if (isNotification) return null;
    return fail(-32603, error instanceof Error ? error.message : String(error));
  }
}

export async function runMcpStdio(mem: RMemory, options: McpOptions = {}): Promise<void> {
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const response = await handleJsonRpc(mem, trimmed, options);
    if (response) process.stdout.write(`${JSON.stringify(response)}\n`);
  }
}

function parseSurfaceFlags(argv: string[]): { db?: string; collection?: string; provider?: string } {
  const out: { db?: string; collection?: string; provider?: string } = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--db') out.db = argv[++i];
    else if (argv[i] === '--collection') out.collection = argv[++i];
    else if (argv[i] === '--provider') out.provider = argv[++i];
  }
  return out;
}

const isMain = process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  const flags = parseSurfaceFlags(process.argv.slice(2));
  const mem = openSurfaceMemory(flags);
  const options: McpOptions = {
    fence: process.env.RMEM_MCP_FENCE !== '0',
    readOnly: process.env.RMEM_MCP_READONLY === '1',
  };
  runMcpStdio(mem, options)
    .catch((error: unknown) => {
      console.error(`r-memory-mcp: ${error instanceof Error ? error.message : String(error)}`);
      process.exitCode = 1;
    })
    .finally(() => mem.close());
}
