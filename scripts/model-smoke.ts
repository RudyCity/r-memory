/**
 * Real-model smoke test (opt-in). Downloads/loads the default local
 * embedding models and exercises remember/recall for both the text
 * provider and the multimodal (SigLIP) provider.
 *
 * Skipped (exit 0) unless RMEM_REAL_MODEL=1 is set:
 *   RMEM_REAL_MODEL=1 bun run scripts/model-smoke.ts
 */
import { deflateSync } from 'node:zlib';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { LocalSiglipEmbeddingProvider, LocalTextEmbeddingProvider, RMemory } from '../src/index.js';

if (process.env.RMEM_REAL_MODEL !== '1') {
  console.log('SKIPPED  real-model smoke (set RMEM_REAL_MODEL=1 to run; downloads the default models)');
  process.exit(0);
}

/** CRC32 for PNG chunks. */
function crc32(data: Buffer): number {
  let crc = 0xffffffff;
  for (const byte of data) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit++) {
      crc = crc & 1 ? 0xedb88320 ^ (crc >>> 1) : crc >>> 1;
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Buffer): Buffer {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 'ascii');
  data.copy(out, 8);
  out.writeUInt32BE(crc32(Buffer.concat([Buffer.from(type, 'ascii'), data])), 8 + data.length);
  return out;
}

/** Tiny valid 8x8 RGB PNG (solid harbor-blue) for the image-embed check. */
function makePng(): Buffer {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(8, 0);
  ihdr.writeUInt32BE(8, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // color type RGB
  const scanlines = Buffer.alloc(8 * (1 + 8 * 3));
  for (let y = 0; y < 8; y++) {
    const rowStart = y * 25;
    scanlines[rowStart] = 0; // filter: none
    for (let x = 0; x < 8; x++) {
      scanlines[rowStart + 1 + x * 3] = 30;
      scanlines[rowStart + 1 + x * 3 + 1] = 90;
      scanlines[rowStart + 1 + x * 3 + 2] = 160;
    }
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', deflateSync(scanlines)),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

let failed = 0;
function check(label: string, ok: boolean): void {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}`);
  if (!ok) failed++;
}

const dir = mkdtempSync(join(tmpdir(), 'rmemory-model-smoke-'));
try {
  const provider = new LocalTextEmbeddingProvider();
  console.log(`model: ${provider.identity} (${provider.dimensions}d)`);
  const mem = new RMemory({ dbPath: join(dir, 'model.db'), embeddingProvider: provider });
  const id = await mem.remember({ content: 'The harbor ferry departs at dawn for the island' });
  await mem.remember({ content: 'Bake sourdough at 220 degrees for forty minutes' });
  const hits = await mem.recall({ query: 'when does the ferry leave?', limit: 2 });
  check('real-model semantic recall', hits[0]?.memory.id === id);
  hits.forEach((hit, i) => console.log(`  [${i + 1}] score=${hit.score?.toFixed(4)} ${hit.memory.content}`));
  mem.close();

  const siglip = new LocalSiglipEmbeddingProvider({ dtype: 'q8' });
  console.log(`model: ${siglip.identity} (${siglip.dimensions}d)`);
  const imageVector = await siglip.embedImage(makePng());
  check('siglip image embedding has 768 finite dims', imageVector.length === 768 && imageVector.every((v) => Number.isFinite(v)));
  const textVector = await siglip.embedText('a blue harbor at dawn');
  check('siglip text embedding has 768 finite dims', textVector.length === 768 && textVector.every((v) => Number.isFinite(v)));
  const dot = imageVector.reduce((sum, v, i) => sum + v * textVector[i], 0);
  console.log(`  image-text cosine: ${dot.toFixed(4)}`);
} catch (error) {
  console.error('MODEL SMOKE ERROR', error);
  failed++;
} finally {
  rmSync(dir, { recursive: true, force: true });
}
console.log(failed === 0 ? 'MODEL SMOKE PASS' : 'MODEL SMOKE FAIL');
process.exit(failed > 0 ? 1 : 0);
