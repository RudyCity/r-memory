import { describe, it, expect } from 'vitest';
import { makeEngine } from './helpers.js';

/** WS6: stats() exposes database/index byte sizes for capacity visibility. */
describe('stats sizes (WS6)', () => {
  it('reports databaseBytes growing with data and indexBytes when dbstat exists', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      const empty = mem.stats();
      expect(empty.databaseBytes).toBeGreaterThan(0);
      expect(empty.indexBytes === null || empty.indexBytes >= 0).toBe(true);

      for (let i = 0; i < 50; i++) {
        await mem.remember({ content: `stats size probe memory ${i} harbor ferry`, tags: [`t${i % 5}`] });
      }
      const populated = mem.stats();
      expect(populated.memories).toBe(50);
      expect(populated.databaseBytes).toBeGreaterThan(empty.databaseBytes);
      if (populated.indexBytes !== null && empty.indexBytes !== null) {
        expect(populated.indexBytes).toBeGreaterThan(0);
      }
    } finally {
      cleanup();
    }
  });
});
