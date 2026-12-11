import { describe, expect, it } from 'bun:test';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { handleJsonRpc } from '../src/mcp.js';
import { createMemoryServer } from '../src/server.js';
import { makeEngine, type TestEngine } from './helpers.js';

async function withEngine(fn: (engine: TestEngine) => Promise<void> | void): Promise<void> {
  const engine = makeEngine();
  try {
    await fn(engine);
  } finally {
    engine.cleanup();
  }
}

const cliPath = fileURLToPath(new URL('../src/cli.ts', import.meta.url));

function runCli(args: string[], db: string): { status: number; stdout: string; stderr: string } {
  const result = spawnSync(process.execPath, ['run', cliPath, '--provider', 'fake', '--db', db, ...args], {
    encoding: 'utf8',
    timeout: 60_000,
  });
  return { status: result.status ?? 1, stdout: result.stdout ?? '', stderr: result.stderr ?? '' };
}

describe('CLI surface (fake provider)', () => {
  it('remember/recall/get/forget/list round-trip with JSON output', () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-cli-'));
    const db = join(dir, 'cli.db');
    try {
      const remembered = runCli(['remember', 'The', 'harbor', 'ferry', 'departs', 'at', 'dawn', '--json'], db);
      expect(remembered.status).toBe(0);
      const parsed = JSON.parse(remembered.stdout) as { id: string };
      expect(parsed.id).toBeTruthy();

      const recalled = runCli(['recall', 'ferry', 'dawn', '--limit', '3', '--json'], db);
      expect(recalled.status).toBe(0);
      const hits = JSON.parse(recalled.stdout) as Array<{ memory: { id: string; content: string } }>;
      expect(hits[0]?.memory.id).toBe(parsed.id);

      const stats = runCli(['stats', '--json'], db);
      expect(JSON.parse(stats.stdout).memories).toBe(1);

      const forgotten = runCli(['forget', parsed.id], db);
      expect(forgotten.status).toBe(0);
      const listed = runCli(['list', '--json'], db);
      expect(JSON.parse(listed.stdout)).toEqual([]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('--help exits 0 and unknown commands fail clearly', () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-cli-'));
    const db = join(dir, 'cli.db');
    try {
      const help = runCli(['--help'], db);
      expect(help.status).toBe(0);
      expect(help.stdout).toContain('Usage: r-memory');
      const bad = runCli(['nosuchcommand'], db);
      expect(bad.status).toBe(1);
      expect(bad.stderr + bad.stdout).toContain('Unknown command');
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('MCP surface', () => {
  it('handles initialize, tools/list, notifications, and tool calls with fencing', async () => {
    await withEngine(async ({ mem }) => {
      const init = await handleJsonRpc(mem, JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }));
      expect(init).toMatchObject({ id: 1, result: { serverInfo: { name: 'r-memory' } } });

      const list = await handleJsonRpc(mem, JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list' }));
      const tools = (list as { result: { tools: Array<{ name: string }> } }).result.tools;
      expect(tools.map((t) => t.name)).toContain('remember');
      expect(tools.map((t) => t.name)).toContain('recall');

      const notification = await handleJsonRpc(mem, JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }));
      expect(notification).toBeNull();

      const stored = await handleJsonRpc(
        mem,
        JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'remember', arguments: { content: 'MCP harbor ferry fact' } } }),
      );
      const storedText = (stored as { result: { content: Array<{ text: string }> } }).result.content[0].text;
      const id = (JSON.parse(storedText) as { id: string }).id;
      expect(id).toBeTruthy();

      const recalled = await handleJsonRpc(
        mem,
        JSON.stringify({ jsonrpc: '2.0', id: 4, method: 'tools/call', params: { name: 'recall', arguments: { query: 'harbor ferry' } } }),
      );
      const recalledText = (recalled as { result: { content: Array<{ text: string }> } }).result.content[0].text;
      expect(recalledText).toContain('<r-memory-stored-data>');
      expect(recalledText).toContain('MCP harbor ferry fact');
    });
  });

  it('refuses write tools in read-only mode and reports protocol errors', async () => {
    await withEngine(async ({ mem }) => {
      const refused = await handleJsonRpc(
        mem,
        JSON.stringify({ jsonrpc: '2.0', id: 5, method: 'tools/call', params: { name: 'remember', arguments: { content: 'x' } } }),
        { readOnly: true },
      );
      expect((refused as { result: { isError: boolean } }).result.isError).toBe(true);

      const unknownTool = await handleJsonRpc(mem, JSON.stringify({ jsonrpc: '2.0', id: 6, method: 'tools/call', params: { name: 'nope', arguments: {} } }));
      expect((unknownTool as { error: { code: number } }).error.code).toBe(-32602);

      const parseError = await handleJsonRpc(mem, '{not json');
      expect((parseError as { error: { code: number } }).error.code).toBe(-32700);

      const unknownMethod = await handleJsonRpc(mem, JSON.stringify({ jsonrpc: '2.0', id: 7, method: 'bogus/method' }));
      expect((unknownMethod as { error: { code: number } }).error.code).toBe(-32601);
    });
  });
});

describe('HTTP surface', () => {
  it('serves health/remember/recall/forget with bearer auth', async () => {
    await withEngine(async ({ mem }) => {
      const server = createMemoryServer(mem, { authToken: 'test-token' });
      await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
      const address = server.address();
      if (!address || typeof address === 'string') throw new Error('server did not bind');
      const base = `http://127.0.0.1:${address.port}`;
      try {
        const health = await fetch(`${base}/health`);
        expect(health.status).toBe(200);

        const unauthorized = await fetch(`${base}/recall`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ query: 'x' }) });
        expect(unauthorized.status).toBe(401);

        const auth = { 'content-type': 'application/json', authorization: 'Bearer test-token' };
        const remembered = await fetch(`${base}/remember`, { method: 'POST', headers: auth, body: JSON.stringify({ content: 'HTTP harbor ferry fact', tags: ['http'] }) });
        expect(remembered.status).toBe(201);
        const { id } = (await remembered.json()) as { id: string };

        const recalled = await fetch(`${base}/recall`, { method: 'POST', headers: auth, body: JSON.stringify({ query: 'harbor ferry' }) });
        expect(recalled.status).toBe(200);
        const payload = (await recalled.json()) as { results: Array<{ memory: { id: string } }> };
        expect(payload.results[0]?.memory.id).toBe(id);

        const missing = await fetch(`${base}/memory?id=missing-id`, { headers: auth });
        expect(missing.status).toBe(404);

        const forgotten = await fetch(`${base}/forget`, { method: 'POST', headers: auth, body: JSON.stringify({ id }) });
        expect(forgotten.status).toBe(200);

        const stats = await fetch(`${base}/stats`, { headers: auth });
        expect(stats.status).toBe(200);
        expect(((await stats.json()) as { memories: number }).memories).toBe(0);
      } finally {
        await new Promise<void>((resolve) => server.close(() => resolve()));
      }
    });
  });
});
