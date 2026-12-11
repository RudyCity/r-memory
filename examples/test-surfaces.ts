/**
 * Surfaces demo: the same engine behind HTTP and MCP handlers, in-process.
 * Uses the deterministic fake provider so it runs offline with no downloads:
 *   bun run build && bun run examples/test-surfaces.ts
 */
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { FakeHashEmbeddingProvider, RMemory } from '../dist/index.js';
import { handleJsonRpc } from '../dist/mcp.js';
import { createMemoryServer } from '../dist/server.js';

const dir = mkdtempSync(join(tmpdir(), 'rmemory-surfaces-'));
const mem = new RMemory({
  dbPath: join(dir, 'surfaces.db'),
  embeddingProvider: new FakeHashEmbeddingProvider(64),
});

try {
  // --- HTTP surface over real fetch ---
  const server = createMemoryServer(mem, { authToken: 'demo-token' });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('server did not bind');
  const base = `http://127.0.0.1:${address.port}`;
  const auth = { 'content-type': 'application/json', authorization: 'Bearer demo-token' };

  const health = await (await fetch(`${base}/health`)).json();
  console.log('HTTP /health:', JSON.stringify(health));

  const remembered = await fetch(`${base}/remember`, {
    method: 'POST',
    headers: auth,
    body: JSON.stringify({ content: 'The harbor ferry departs at dawn', tags: ['harbor'] }),
  });
  console.log('HTTP POST /remember:', remembered.status, JSON.stringify(await remembered.json()));

  const recalled = await fetch(`${base}/recall`, {
    method: 'POST',
    headers: auth,
    body: JSON.stringify({ query: 'ferry dawn' }),
  });
  const recallPayload = (await recalled.json()) as { results: Array<{ memory: { content: string } }> };
  console.log('HTTP POST /recall top:', recallPayload.results[0]?.memory.content);
  await new Promise<void>((resolve) => server.close(() => resolve()));

  // --- MCP surface in-process ---
  const init = await handleJsonRpc(mem, JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize' }));
  console.log('MCP initialize:', JSON.stringify(init?.result));
  const callResult = await handleJsonRpc(
    mem,
    JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/call', params: { name: 'recall', arguments: { query: 'harbor ferry' } } }),
  );
  const callPayload = callResult as { result: { content: Array<{ text: string }> } };
  console.log('MCP tools/call recall (fenced):\n' + callPayload.result.content[0].text.slice(0, 300));
} finally {
  mem.close();
  rmSync(dir, { recursive: true, force: true });
}
