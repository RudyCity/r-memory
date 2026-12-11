#!/usr/bin/env node
/**
 * Retrieval-quality smoke eval (opt-in, real local model).
 *
 * Plants paraphrase pairs (English + Indonesian) among distractors and
 * measures recall@1 / recall@5 of the planted target for each paraphrased
 * query. This is a small hand-written sanity set, not a benchmark claim:
 * it proves the real embedding path ranks paraphrases sensibly.
 *
 * Skipped (exit 0) unless RMEM_REAL_MODEL=1:
 *   RMEM_REAL_MODEL=1 bun run scripts/quality-eval.mjs
 */
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { LocalTextEmbeddingProvider, RMemory } from '../dist/index.js';

if (process.env.RMEM_REAL_MODEL !== '1' && !process.argv.includes('--force')) {
  console.log('SKIPPED  quality eval (set RMEM_REAL_MODEL=1 or pass --force; uses the real local embedding model)');
  process.exit(0);
}

// [targetStatement, paraphraseQuery]
const PAIRS = [
  ['The harbor ferry departs at dawn for the island', 'when does the boat leave in the morning?'],
  ['Deploy version 2.1 to staging at three in the afternoon', 'when should we ship the release to the test environment?'],
  ['The database runs on Postgres port 5432', 'which port does the database listen on?'],
  ['We decided to use Redis for caching instead of Memcached', 'what caching technology did the team choose?'],
  ['The meeting room is booked for Thursday at ten', 'where and when is our Thursday gathering?'],
  ['Bake sourdough at 220 degrees for forty minutes', 'how long and at what temperature should the bread bake?'],
  ['The quarterly budget review happens next Monday', 'when is the finance meeting scheduled?'],
  ['Jadwal kereta terakhir berangkat pukul sembilan malam', 'kapan keberangkatan terakhir kereta hari ini?'],
  ['Server produksi memakai dua puluh gigabyte memori', 'berapa RAM yang dipakai server utama?'],
  ['Kunci utama laci arsip disimpan di meja resepsionis', 'di mana kunci laci arsip diletakkan?'],
  ['Anak saya alergi kacang tanah sejak kecil', 'makanan apa yang tidak boleh diberikan ke anak saya?'],
  ['Rapat direksi digeser ke hari Selasa minggu depan', 'kapan rapat pimpinan yang baru dijadwalkan?'],
  ['Harga tiket kereta naik lima belas persen bulan ini', 'berapa kenaikan harga tiket kereta terbaru?'],
  ['Dokumen kontrak disimpan di folder hukum tahun 2026', 'di mana arsip perjanjian tahun ini berada?'],
  ['The backup job runs every night at two in the morning', 'when does the nightly backup execute?'],
  ['The office closes early on the last Friday of each month', 'when do staff leave early at month end?'],
];

const DISTRACTORS = [
  'The cafeteria menu for today includes tomato soup and grilled cheese',
  'Please water the plants on the balcony twice a week',
  'The new parking signs were installed near the south entrance',
  'Reminder: submit your timesheets before Friday noon',
  'The museum opens its new photography exhibition next week',
  'Our bicycle fleet needs new tires before the summer tour',
];

const dir = mkdtempSync(join(tmpdir(), 'rmemory-quality-'));
try {
  const provider = new LocalTextEmbeddingProvider();
  const mem = new RMemory({ dbPath: join(dir, 'quality.db'), embeddingProvider: provider });
  const targetIds = [];
  for (const [statement] of PAIRS) {
    targetIds.push(await mem.remember({ content: statement }));
  }
  for (const distractor of DISTRACTORS) {
    await mem.remember({ content: distractor });
  }

  let hitsAt1 = 0;
  let hitsAt5 = 0;
  for (let i = 0; i < PAIRS.length; i++) {
    const [, query] = PAIRS[i];
    const hits = await mem.recall({ query, limit: 5, strategy: 'fusion' });
    const rank = hits.findIndex((h) => h.memory.id === targetIds[i]);
    if (rank === 0) hitsAt1++;
    if (rank >= 0 && rank < 5) hitsAt5++;
    console.log(`${rank === 0 ? 'PASS' : rank >= 0 && rank < 5 ? 'TOP5 ' : 'MISS '} rank=${rank + 1}  ${query}`);
  }
  mem.close();
  console.log(`\nrecall@1 ${(hitsAt1 / PAIRS.length * 100).toFixed(1)}%  recall@5 ${(hitsAt5 / PAIRS.length * 100).toFixed(1)}%  (n=${PAIRS.length})`);
  if (hitsAt5 < PAIRS.length * 0.75) {
    console.log('QUALITY EVAL FAIL (recall@5 below 75%)');
    process.exit(1);
  }
  console.log('QUALITY EVAL PASS');
} finally {
  rmSync(dir, { recursive: true, force: true });
}
