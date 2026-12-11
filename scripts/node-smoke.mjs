#!/usr/bin/env node
/**
 * Node runtime smoke test: exercises the built package under plain Node
 * (better-sqlite3 driver path) with a deterministic fake embedder, so no
 * model download or API key is required.
 *
 * Run after building:  npm run build && node scripts/node-smoke.mjs
 * (or simply: npm run test:node)
 */
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { RMemory } from '../dist/index.js';

const DIMS = 32;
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
  identity: `node-smoke:${DIMS}`,
  embedText: async (text) => hashEmbed(text),
  embedTexts: async (texts) => texts.map(hashEmbed),
  embedImage: async () => hashEmbed('image'),
};

let failed = 0;
function check(label, ok, detail) {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${ok ? '' : ` -> ${detail ?? ''}`}`);
  if (!ok) failed++;
}

const dir = mkdtempSync(join(tmpdir(), 'rmemory-node-smoke-'));
const dbPath = join(dir, 'smoke.db');
try {
  const mem = new RMemory({ dbPath, embeddingProvider: provider });
  check('sqlite-vec extension loads under Node (native path)', mem.isVectorExtensionLoaded() === true);

  const deployId = await mem.remember({ content: 'Deploy v2.1 to staging at 3pm', tags: ['deploy'] });
  const dbId = await mem.remember({ content: 'Database runs on Postgres port 5432', tags: ['db'] });
  check('remember returns ids', Boolean(deployId && dbId));

  const hits = await mem.recall({ query: 'deploy staging', limit: 2, explain: true });
  check('fusion recall finds deploy memory', hits[0]?.memory.id === deployId, hits.map((h) => h.memory.content).join(' | '));
  check('explain breakdown present', hits[0]?.explain?.strategy === 'fusion');

  const cached = await mem.recall({ query: 'deploy staging', limit: 2 });
  check('recall cache serves second call', cached[0]?.memory.id === deployId && mem.recallCacheStats().hits >= 1);

  const found = await mem.search('Postgres 5432');
  check('keyword search finds db memory', found.some((h) => h.memory.id === dbId));

  const chunkIds = await mem.addDocument({
    pathOrBuffer: Buffer.from('# Guide\n' + 'Nebula-99 rollback procedure steps. '.repeat(20)),
    type: 'txt',
    chunkSize: 140,
    chunkOverlap: 20,
  });
  check('document ingest returns chunks', chunkIds.length > 0);
  const docHits = await mem.searchDocuments('Nebula-99 rollback');
  check('document search finds heading chunk', docHits.length > 0 && docHits[0].chunk.heading === 'Guide', docHits[0]?.chunk.heading);

  const updated = await mem.update(dbId, { pinned: true });
  check('partial update works', updated?.pinned === true);
  check('forget + restore work', mem.forget(dbId) === true && mem.restore(dbId) === true);
  check('stats count active memories', mem.stats().memories === 2, mem.stats().memories);
  mem.close();

  const cliPath = fileURLToPath(new URL('../dist/cli.js', import.meta.url));
  const cliDb = join(dir, 'cli.db');
  const cliRemember = spawnSync(process.execPath, [cliPath, '--provider', 'fake', '--db', cliDb, 'remember', 'CLI node smoke fact about lighthouses'], { encoding: 'utf8' });
  check('CLI bin runs under Node (remember)', cliRemember.status === 0, cliRemember.stderr);
  const cliRecall = spawnSync(process.execPath, [cliPath, '--provider', 'fake', '--db', cliDb, 'recall', 'lighthouses', '--json'], { encoding: 'utf8' });
  let cliRecallOk = false;
  try {
    const hits = JSON.parse(cliRecall.stdout);
    cliRecallOk = cliRecall.status === 0 && hits[0]?.memory?.content?.includes('lighthouses') === true;
  } catch {
    cliRecallOk = false;
  }
  check('CLI bin recall returns the fact', cliRecallOk, cliRecall.stdout + cliRecall.stderr);
  console.log(`\n${failed === 0 ? 'NODE SMOKE PASS' : 'NODE SMOKE FAIL'}`);
} catch (error) {
  console.error('NODE SMOKE ERROR', error);
  failed++;
} finally {
  try {
    rmSync(dir, { recursive: true, force: true });
  } catch {
    /* temp cleanup best-effort */
  }
}
process.exit(failed > 0 ? 1 : 0);
