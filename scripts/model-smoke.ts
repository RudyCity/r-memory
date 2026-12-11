/**
 * Real-model smoke test (opt-in). Downloads/loads the default local
 * embedding model and exercises a full remember -> recall round-trip.
 *
 * Skipped (exit 0) unless RMEM_REAL_MODEL=1 is set:
 *   RMEM_REAL_MODEL=1 bun run scripts/model-smoke.ts
 */
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { LocalTextEmbeddingProvider, RMemory } from '../src/index.js';

if (process.env.RMEM_REAL_MODEL !== '1') {
  console.log('SKIPPED  real-model smoke (set RMEM_REAL_MODEL=1 to run; downloads the default model)');
  process.exit(0);
}

const dir = mkdtempSync(join(tmpdir(), 'rmemory-model-smoke-'));
try {
  const provider = new LocalTextEmbeddingProvider();
  console.log(`model: ${provider.identity} (${provider.dimensions}d)`);
  const mem = new RMemory({ dbPath: join(dir, 'model.db'), embeddingProvider: provider });
  const id = await mem.remember({ content: 'The harbor ferry departs at dawn for the island' });
  await mem.remember({ content: 'Bake sourdough at 220 degrees for forty minutes' });
  const hits = await mem.recall({ query: 'when does the ferry leave?', limit: 2 });
  const ok = hits[0]?.memory.id === id;
  console.log(`${ok ? 'PASS' : 'FAIL'}  real-model semantic recall`);
  hits.forEach((hit, i) => console.log(`  [${i + 1}] score=${hit.score?.toFixed(4)} ${hit.memory.content}`));
  mem.close();
  if (!ok) process.exit(1);
} finally {
  rmSync(dir, { recursive: true, force: true });
}
