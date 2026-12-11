import { afterEach, describe, expect, it } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { AddressInfo } from 'node:net';
import { FallbackEmbeddingProvider } from '../src/embeddings/fallback.js';
import { HashEmbeddingProvider } from '../src/embeddings/hash.js';
import { createMemoryServer } from '../src/server.js';
import { RMemory } from '../src/index.js';
import type { EmbeddingProvider } from '../src/index.js';
import { hashProvider, makeEngine } from './helpers.js';

const cleanups: Array<() => void> = [];
afterEach(() => {
  for (const fn of cleanups.splice(0)) {
    try {
      fn();
    } catch {
      /* already cleaned */
    }
  }
});

function throwingProvider(dimensions = 16): EmbeddingProvider {
  const fail = async (): Promise<never> => {
    throw new Error('model failed to load');
  };
  return {
    dimensions,
    embedText: fail,
    embedTexts: fail,
    embedImage: fail,
  };
}

describe('embedding fallback', () => {
  it('degrades to the hash fallback when the primary provider throws', async () => {
    const wrapped = new FallbackEmbeddingProvider(throwingProvider(16), new HashEmbeddingProvider(16));
    const v = await wrapped.embedText('hello world fact');
    expect(v).toHaveLength(16);
    const batch = await wrapped.embedTexts(['a fact', 'b fact']);
    expect(batch).toHaveLength(2);
  });

  it('invokes onFallback with the primary error', async () => {
    const seen: string[] = [];
    const wrapped = new FallbackEmbeddingProvider(throwingProvider(16), new HashEmbeddingProvider(16), {
      onFallback: (e) => seen.push(e instanceof Error ? e.message : String(e)),
    });
    await wrapped.embedText('x');
    expect(seen).toEqual(['model failed to load']);
  });

  it('rejects a dimension-mismatched fallback', () => {
    expect(() => new FallbackEmbeddingProvider(throwingProvider(16), new HashEmbeddingProvider(8))).toThrow(RangeError);
  });

  it('engine keeps working end-to-end with embeddingFallback: true', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rmemory-fallback-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
    const mem = new RMemory({
      dbPath: join(dir, 'fallback.db'),
      embeddingProvider: throwingProvider(32),
      embeddingFallback: true,
    });
    cleanups.push(() => mem.close());
    const id = await mem.remember({ content: 'the lantern fact survives model failure' });
    const hits = await mem.recall({ query: 'lantern fact', strategy: 'vector' });
    expect(hits.map((h) => h.memory.id)).toContain(id);
  });
});

describe('HTTP scheduler', () => {
  it('extracts queued captures on a timer', async () => {
    const t = makeEngine({ provider: hashProvider(32) });
    cleanups.push(t.cleanup);
    const server = createMemoryServer(t.mem, {
      bindHost: '127.0.0.1',
      scheduler: { extractMs: 25, extractBudget: 10 },
    });
    cleanups.push(() => server.close());
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as AddressInfo).port;

    const cap = await fetch(`http://127.0.0.1:${port}/capture`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ sessionId: 'sched', role: 'user', content: 'The scheduler fact is about amber lanterns.' }),
    });
    expect(cap.status).toBe(201);

    const deadline = Date.now() + 5000;
    let found = false;
    while (Date.now() < deadline) {
      const hits = await t.mem.search('amber lanterns');
      if (hits.length > 0) {
        found = true;
        break;
      }
      await new Promise((r) => setTimeout(r, 50));
    }
    expect(found).toBe(true);
  });
});
