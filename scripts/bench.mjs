#!/usr/bin/env node
/**
 * Local benchmark harness (fake deterministic embedder, no downloads):
 * bulk insert throughput plus recall/search latency at growing corpus
 * sizes. This measures engine/store performance only - it makes no
 * retrieval-quality claims.
 *
 * Scale section (Tahap 0 baseline, see docs/scaling.md): deterministic
 * corpus with spread timestamps, mixed types/tags, ~1% pinned and ~10%
 * deprecated rows; measures deep-offset list pages, count, single
 * remember, rememberMany, DB bytes/memory, and RSS. Set
 * RMEMORY_BENCH_EXPLAIN=1 to also print EXPLAIN QUERY PLAN for the main
 * list/count shapes (requires the better-sqlite3 devDependency).
 *
 * Usage: bun run build && node scripts/bench.mjs [counts]   (e.g. 100,1000,10000)
 */
import { mkdtempSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { RMemory } from '../dist/index.js';
import { SQLiteStore } from '../dist/core/store.js';

const DIMS = 384;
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

const TYPES = ['fact', 'note', 'event', 'preference', 'decision'];
function contentFor(i) {
  return `memory ${i} topic${i % 97} harbor ferry schedule buffer ${i % 13} lorem ipsum dolor sit amet item${i}`;
}

/**
 * Deterministic corpus row: spread created_at (with deliberate same-ms
 * groups every 7 rows to exercise the rowid tie-breaker), cycling type,
 * two tags, pseudo-random importance, ~0.1% pinned.
 */
function rowFor(i) {
  const content = contentFor(i);
  return {
    id: `mem-${i}`,
    content,
    embedding: hashEmbed(content),
    metadata: { topic: i % 97 },
    tags: [`topic${i % 97}`, `tag${i % 13}`],
    memoryType: TYPES[i % TYPES.length],
    importance: ((i * 7919) % 100) / 100,
    pinned: i % 997 === 0,
    createdAt: 1_700_000_000_000 + Math.floor(i / 7) * 61_337,
    updatedAt: 1_700_000_000_000 + Math.floor(i / 7) * 61_337,
  };
}

function stats(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const avg = values.reduce((s, v) => s + v, 0) / values.length;
  const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
  return { avg, p95 };
}

async function timeReps(fn, reps) {
  await fn(); // warmup (statement cache, page cache)
  const times = [];
  for (let i = 0; i < reps; i++) {
    const t0 = performance.now();
    await fn();
    times.push(performance.now() - t0);
  }
  return stats(times);
}

/** Best-effort: mark every 10th row deprecated directly in the file (MemoryInsert has no deprecatedAt). */
async function markDeprecated(dbPath) {
  try {
    const { default: Database } = await import('better-sqlite3');
    const db = new Database(dbPath);
    try {
      db.exec(`UPDATE memories_memories SET deprecated_at = created_at + 1000 WHERE rowid % 10 = 0`);
    } finally {
      db.close();
    }
  } catch {
    /* better-sqlite3 unavailable: corpus stays all-active, noted in output */
  }
}

async function explainPlans(dbPath) {
  const { default: Database } = await import('better-sqlite3');
  const db = new Database(dbPath, { readonly: true });
  try {
    const plans = {
      'list recent page': `EXPLAIN QUERY PLAN SELECT id FROM memories_memories WHERE deprecated_at IS NULL ORDER BY created_at DESC, rowid DESC LIMIT 1000 OFFSET 100000`,
      'list type+recent': `EXPLAIN QUERY PLAN SELECT id FROM memories_memories WHERE deprecated_at IS NULL AND memory_type = 'fact' ORDER BY created_at DESC, rowid DESC LIMIT 1000`,
      'list importance': `EXPLAIN QUERY PLAN SELECT id FROM memories_memories WHERE deprecated_at IS NULL ORDER BY pinned DESC, importance DESC, created_at DESC LIMIT 1000`,
      'count active': `EXPLAIN QUERY PLAN SELECT COUNT(*) FROM memories_memories WHERE deprecated_at IS NULL`,
      'count type': `EXPLAIN QUERY PLAN SELECT COUNT(*) FROM memories_memories WHERE deprecated_at IS NULL AND memory_type = 'fact'`,
    };
    for (const [name, sql] of Object.entries(plans)) {
      const rows = db.prepare(sql).all();
      console.log(`  EQP ${name}: ${rows.map((r) => r.detail).join(' | ')}`);
    }
  } finally {
    db.close();
  }
}

const counts = (process.argv[2] ?? '100,1000,10000').split(',').map((s) => Number(s.trim())).filter((n) => Number.isSafeInteger(n) && n > 0);
const ANN = process.env.RMEM_BENCH_ANN === '1';
if (ANN) console.log('ANN (usearch HNSW) enabled via RMEM_BENCH_ANN=1');
console.log('count | insert/s | recall avg ms | recall p95 ms | vector avg ms | search avg ms');
for (const count of counts) {
  const dir = mkdtempSync(join(tmpdir(), 'rmemory-bench-'));
  const dbPath = join(dir, 'bench.db');
  try {
    const store = new SQLiteStore(dbPath, 'memories', DIMS, { ann: ANN });
    const started = performance.now();
    const batch = 1000;
    for (let base = 0; base < count; base += batch) {
      const rows = [];
      for (let i = base; i < Math.min(base + batch, count); i++) rows.push(rowFor(i));
      store.insertMemories(rows);
    }
    const insertMs = performance.now() - started;

    // Store-level scale probes (same SQL shapes the engine list/count use).
    const countAll = await timeReps(() => store.countMemories({}), 5);
    const countType = await timeReps(() => store.countMemories({ type: 'fact' }), 5);
    store.close();
    await markDeprecated(dbPath);

    const dbBytes = statSync(dbPath).size;
    const mem = new RMemory({ dbPath, embeddingProvider: provider, recallCache: { enabled: false }, ann: ANN });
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
    const quantizedSupported = typeof store.queryVectorQuantized === 'function';
    const quantizedTimes = [];
    if (quantizedSupported) {
      for (const q of queries) {
        quantizedTimes.push(await timeIt(() => mem.recall({ query: q, limit: 5, strategy: 'vector', quantized: true })));
      }
    }
    const r = stats(recallTimes);
    const v = stats(vectorTimes);
    const s = stats(searchTimes);
    const qz = quantizedTimes.length ? stats(quantizedTimes) : null;
    const perSec = Math.round(count / (insertMs / 1000));
    console.log(
      `${count} | ${perSec} | ${r.avg.toFixed(2)} | ${r.p95.toFixed(2)} | ${v.avg.toFixed(2)} | ${s.avg.toFixed(2)}${qz ? ` | quantized avg ${qz.avg.toFixed(2)} p95 ${qz.p95.toFixed(2)}` : ''}`,
    );

    // Deep-offset list pages (1000/page) at growing depths.
    const offsets = [0, 10_000, 100_000, 500_000].filter((o) => o < count);
    const pageStats = [];
    for (const offset of offsets) {
      const st = await timeReps(() => mem.list({ limit: 1000, offset }), 5);
      pageStats.push(`list@${offset} p95=${st.p95.toFixed(1)}ms`);
    }
    // Cursor page at depth (walk ~80% then time one page fetch).
    let cursorNote = '';
    if (typeof mem.listPage === 'function' && count >= 10000) {
      let cursor = null;
      const target = Math.floor(count * 0.8);
      for (let seen = 0; seen < target;) {
        const page = mem.listPage({ cursor, limit: 1000 });
        seen += page.items.length;
        if (!page.hasMore) break;
        cursor = page.nextCursor;
      }
      const deepCursor = cursor;
      const cursorStats = await timeReps(() => mem.listPage({ cursor: deepCursor, limit: 1000 }), 5);
      cursorNote = `cursor@~${target} p95=${cursorStats.p95.toFixed(1)}ms`;
    }
    const rememberOne = await timeReps(
      () => mem.remember({ content: `bench remember probe ${count} ${Math.random()}` }),
      10,
    );
    let manyNote = 'rememberMany n/a';
    if (typeof mem.rememberMany === 'function') {
      const items = Array.from({ length: 1000 }, (_, i) => ({ content: `bench many ${count} ${i} ${Math.random()}` }));
      const t0 = performance.now();
      await mem.rememberMany(items);
      manyNote = `rememberMany1000=${(performance.now() - t0).toFixed(0)}ms`;
    }
    const rssMb = Math.round(process.memoryUsage().rss / 1024 / 1024);
    console.log(
      `  scale[${count}] db=${(dbBytes / 1024 / 1024).toFixed(1)}MB bytes/mem=${Math.round(dbBytes / count)} rss=${rssMb}MB countAll p95=${countAll.p95.toFixed(1)}ms countType p95=${countType.p95.toFixed(1)}ms ${pageStats.join(' ')} ${cursorNote} remember p95=${rememberOne.p95.toFixed(1)}ms ${manyNote}`,
    );
    mem.close();

    if (process.env.RMEMORY_BENCH_EXPLAIN === '1') await explainPlans(dbPath);
  } finally {
    try {
      rmSync(dir, { recursive: true, force: true });
    } catch {
      /* best effort */
    }
  }
}
