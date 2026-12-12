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
  ['The library meeting starts at nine in the morning', 'when does the group gathering begin?'],
  ['Please submit the expense report before the deadline', 'what must be handed in before the due date?'],
  ['The train to the airport leaves from platform four', 'from which platform does the airport train depart?'],
  ['Winter tires are stored in the garage basement', 'where are the seasonal car tires kept?'],
  ['The recipe needs two cups of flour and a pinch of salt', 'how much flour and salt does the baking formula require?'],
  ['Our flight lands in Denpasar at noon tomorrow', 'when does the plane arrive in Bali?'],
  ['The password reset link expires in thirty minutes', 'how long is the password recovery link valid?'],
  ['Cycling to work takes twenty-five minutes door to door', 'how long is the bike commute?'],
  ['The museum ticket includes entry to the special exhibition', 'does the admission pass cover the temporary show?'],
  ['Send the signed contract to legal by Friday', 'who should receive the signed agreement by end of week?'],
  ['The server room stays between eighteen and twenty-two degrees', 'what temperature range is kept in the data center?'],
  ['Grandma called to say she arrived safely at home', 'did grandmother reach home without problems?'],
  ['Perpustakaan tutup lebih awal pada hari Jumat', 'jam berapa perpustakaan selesai beroperasi hari Jumat?'],
  ['Kirim laporan keuangan sebelum rapat anggaran dimulai', 'kapan laporan keuangan harus diserahkan?'],
  ['Kereta bandara berhenti di stasiun Manggarai', 'di stasiun mana kereta bandara transit?'],
  ['Obat diminum dua kali sehari setelah makan', 'berapa kali sehari obatnya diminum?'],
  ['Ruangan rapat lantai dua sedang direnovasi bulan ini', 'kenapa ruang rapat lantai atas tidak bisa dipakai?'],
  ['Sampah plastik dipilah setiap hari Rabu', 'kapan pemilahan sampah plastik dilakukan?'],
  ['Anak-anak berenang setiap Sabtu pagi di kolam sekolah', 'kapan pelajaran renang anak-anak?'],
  ['Harga cabai naik tajam menjelang musim hujan', 'mengapa harga cabai melonjak akhir-akhir ini?'],
  ['Dokter menyarankan istirahat total selama tiga hari', 'berapa lama saya harus bed rest menurut dokter?'],
  ['Lampu jalan di gang kami mati sejak kemarin malam', 'kenapa gang kami gelap sejak tadi malam?'],
  ['SIM diperbarui setiap lima tahun sekali', 'berapa tahun sekali kartu SIM diperpanjang?'],
  ['Panitia membagikan bingkisan kepada lima puluh anak yatim', 'berapa anak yatim yang menerima paket bantuan?'],
  // Keyword/code-style queries (exact terms matter more than paraphrase)
  ['Error code E_CONN_482 indicates the upstream timeout', 'E_CONN_482'],
  ['The staging endpoint is https://staging.internal.example.com/v2', 'staging.internal.example.com'],
  ['Invoice INV-2026-0017 was paid on the fifth of June', 'INV-2026-0017'],
  ['Build 7.4.2-rc1 fixed the memory leak in the parser', '7.4.2-rc1'],
  ['The Kubernetes node ip-10-0-4-17 needs a reboot', 'ip-10-0-4-17'],
  ['Ticket PROJ-9912 tracks the billing migration', 'PROJ-9912'],
  ['The meeting room Phoenix seats twelve people', 'Phoenix room capacity'],
  ['Release window freeze starts December 20 at noon', 'freeze December 20'],
  ['Nomor polisi kendaraan dinas adalah B 1234 XYZ', 'plat nomor B 1234 XYZ'],
  ['Kode pos kantor cabang adalah 40115 Bandung', 'kode pos 40115'],
  ['Rekening operasional berakhiran 4471 atas nama Koperasi Sejahtera', 'rekening berakhiran 4471'],
  ['Ruangan Melati berkapasitas tiga puluh orang', 'kapasitas ruangan Melati'],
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
  const ann = process.env.RMEM_ANN === '1';
  if (ann) console.log('ANN (usearch HNSW) enabled via RMEM_ANN=1');
  const mem = new RMemory({ dbPath: join(dir, 'quality.db'), embeddingProvider: provider, ann });
  const targetIds = [];
  for (const [statement] of PAIRS) {
    targetIds.push(await mem.remember({ content: statement }));
  }
  for (const distractor of DISTRACTORS) {
    await mem.remember({ content: distractor });
  }

  const evaluate = async (strategy, extra = {}) => {
    let hitsAt1 = 0;
    let hitsAt5 = 0;
    for (let i = 0; i < PAIRS.length; i++) {
      const [, query] = PAIRS[i];
      const hits = await mem.recall({ query, limit: 5, strategy, ...extra });
      const rank = hits.findIndex((h) => h.memory.id === targetIds[i]);
      if (rank === 0) hitsAt1++;
      if (rank >= 0 && rank < 5) hitsAt5++;
      if (strategy === 'fusion') {
        console.log(`${rank === 0 ? 'PASS' : rank >= 0 && rank < 5 ? 'TOP5 ' : 'MISS '} rank=${rank >= 0 ? rank + 1 : '>5'}  ${query}`);
      }
    }
    return { hitsAt1, hitsAt5 };
  };

  const fusion = await evaluate('fusion');
  const hitsAt1 = fusion.hitsAt1;
  const hitsAt5 = fusion.hitsAt5;
  for (const strategy of ['vector', 'auto', 'hybrid', 'fts5']) {
    const result = await evaluate(strategy);
    console.log(
      `${strategy.padEnd(7)} recall@1 ${(result.hitsAt1 / PAIRS.length * 100).toFixed(1)}%  recall@5 ${(result.hitsAt5 / PAIRS.length * 100).toFixed(1)}%`,
    );
  }
  const mmr = await evaluate('fusion', { mmrLambda: 0.5 });
  console.log(
    `${'fus+mmr'.padEnd(7)} recall@1 ${(mmr.hitsAt1 / PAIRS.length * 100).toFixed(1)}%  recall@5 ${(mmr.hitsAt5 / PAIRS.length * 100).toFixed(1)}%  (mmrLambda=0.5)`,
  );
  mem.close();
  console.log(`\nfusion  recall@1 ${(hitsAt1 / PAIRS.length * 100).toFixed(1)}%  recall@5 ${(hitsAt5 / PAIRS.length * 100).toFixed(1)}%  (n=${PAIRS.length})`);
  if (hitsAt5 < PAIRS.length * 0.75) {
    console.log('QUALITY EVAL FAIL (recall@5 below 75%)');
    process.exit(1);
  }
  console.log('QUALITY EVAL PASS');
} finally {
  rmSync(dir, { recursive: true, force: true });
}
