#!/usr/bin/env node
/**
 * Local benchmark harness (fake deterministic embedder, no downloads):
 * bulk insert throughput plus recall/search latency at growing corpus
 * sizes. This measures engine/store performance only - it makes no
 * retrieval-quality claims.
 *
 * Usage: bun run build && node scripts/bench.mjs [counts]   (e.g. 100,1000,10000)
 */
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { RMemory } from '../dist/index.js';
import { SQLiteStore } from '../dist/core/store.js';

const DIMS = 768;
function hashEmbed(text) {
  const vector = new Array(DIMS).fill(0);
  for (const token of text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []) {
    let hash = 0;
    for (const ch of token) hash = (hash * 31 + ch.codePointAt(0)) >>> 0;
    vector[hash % DIMS] += 1;
  }
  const magnitude = Math.sqrt(vector.reduce((sum, x) => sum + x * x, 0)) || 1;
  return vector.map((x) => x / magnitude);
}
const provider = {
  dimensions: DIMS,
  identity: `bench:${DIMS}`,
  embedText: async (text) => hashEmbed(text),
  embedTexts: async (texts) => texts.map(hashEmbed),
  embedImage: async () => hashEmbed('image'),
};

function contentFor(i) {
  return `memory ${i} topic${i % 97} harbor ferry schedule buffer ${i % 13} lorem ipsum dolor sit amet item${i}`;
}

function stats(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const avg = values.reduce((s, v) => s + v, 0) / values.length;
  const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
  return { avg, p95 };
}

const counts = (process.argv[2] ?? '100,1000,10000').split(',').map((s) => Number(s.trim())).filter((n) => Number.isSafeInteger(n) && n > 0);
console.log('count | insert/s | recall avg ms | recall p95 ms | vector avg ms | search avg ms');
for (const count of counts) {
  const dir = mkdtempSync(join(tmpdir(), 'rmemory-bench-'));
  const dbPath = join(dir, 'bench.db');
  try {
    const store = new SQLiteStore(dbPath, 'memories', DIMS);
    const started = performance.now();
    const batch = 1000;
    for (let base = 0; base < count; base += batch) {
      const rows = [];
      for (let i = base; i < Math.min(base + batch, count); i++) {
        rows.push({ id: `mem-${i}`, content: contentFor(i), embedding: hashEmbed(contentFor(i)), metadata: { topic: i % 97 } });
      }
      store.insertMemories(rows);
    }
    const insertMs = performance.now() - started;
    store.close();

    const mem = new RMemory({ dbPath, embeddingProvider: provider, recallCache: { enabled: false } });
    const queries = Array.from({ length: 30 }, (_, i) => contentFor((i * 331) % count));
    const timeIt = (fn) => {
      const t0 = performance.now();
      return fn().then(() => performance.now() - t0);
    };
    const recallTimes = [];
    const vectorTimes = [];
    for (const q of queries) {
      recallTimes.push(await timeIt(() => mem.recall({ query: q, limit: 5 })));
      vectorTimes.push(await timeIt(() => mem.recall({ query: q, limit: 5, strategy: 'vector' })));
    }
    const searchTimes = [];
    for (const q of queries) {
      const t0 = performance.now();
      await mem.search(q.split(' ').slice(0, 3).join(' '), { limit: 5 });
      searchTimes.push(performance.now() - t0);
    }
    mem.close();

    const r = stats(recallTimes);
    const v = stats(vectorTimes);
    const s = stats(searchTimes);
    const perSec = Math.round(count / (insertMs / 1000));
    console.log(
      `${count} | ${perSec} | ${r.avg.toFixed(2)} | ${r.p95.toFixed(2)} | ${v.avg.toFixed(2)} | ${s.avg.toFixed(2)}`,
    );
  } finally {
    try {
      rmSync(dir, { recursive: true, force: true });
    } catch {
      /* best effort */
    }
  }
}
