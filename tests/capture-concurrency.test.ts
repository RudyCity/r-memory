import { describe, it, expect } from 'vitest';
import { makeEngine } from './helpers.js';

/**
 * WS4: capture-queue concurrency, claim gate, enqueue backpressure, and
 * run metrics. Sequential behavior (concurrency=1 default) is unchanged;
 * one failing observation never stops the batch.
 */

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

function seedCaptures(mem: ReturnType<typeof makeEngine>['mem'], n: number) {
  for (let i = 0; i < n; i++) {
    mem.capture({ sessionId: 's1', content: `turn ${i} harbor ferry schedule note ${i}` });
  }
}

describe('capture queue concurrency + backpressure (WS4)', () => {
  it('concurrency overlaps extractor calls and still processes everything', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      seedCaptures(mem, 12);
      let active = 0;
      let maxActive = 0;
      const result = await mem.extractQueueRun({
        budget: 12,
        concurrency: 4,
        extractor: async (content) => {
          active++;
          maxActive = Math.max(maxActive, active);
          await sleep(15);
          active--;
          return [content];
        },
      });
      expect(result.processed).toBe(12);
      expect(result.memoriesCreated).toBe(12);
      expect(result.failed).toBe(0);
      expect(maxActive).toBeGreaterThan(1);
      expect(maxActive).toBeLessThanOrEqual(4);
      expect(result.remainingPending).toBe(0);
      expect(result.durationMs).toBeGreaterThanOrEqual(0);
      expect(mem.captureStatus().done).toBe(12);
    } finally {
      cleanup();
    }
  });

  it('a failing observation does not stop the batch under concurrency', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      seedCaptures(mem, 6);
      const result = await mem.extractQueueRun({
        budget: 6,
        concurrency: 3,
        maxAttempts: 1,
        extractor: async (content) => {
          if (content.includes('turn 2 ')) throw new Error('extractor boom');
          return [content];
        },
      });
      expect(result.processed).toBe(6);
      expect(result.failed).toBe(1);
      expect(result.memoriesCreated).toBe(5);
      expect(mem.captureStatus().failed).toBe(1);
    } finally {
      cleanup();
    }
  });

  it('maxPendingExtracting gate skips claiming entirely', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      seedCaptures(mem, 3);
      const gated = await mem.extractQueueRun({ budget: 3, maxPendingExtracting: 0 });
      expect(gated.processed).toBe(0);
      expect(gated.remainingPending).toBe(3);
      expect(mem.captureStatus().pending).toBe(3);

      const open = await mem.extractQueueRun({ budget: 3 });
      expect(open.processed).toBe(3);
      expect(open.remainingPending).toBe(0);
    } finally {
      cleanup();
    }
  });

  it('captureMaxPending backpressures enqueue but exempts duplicates', async () => {
    const { mem, cleanup } = makeEngine({ captureMaxPending: 2 });
    try {
      const first = mem.capture({ sessionId: 's', content: 'alpha harbor note one' });
      mem.capture({ sessionId: 's', content: 'bravo harbor note two' });
      expect(() => mem.capture({ sessionId: 's', content: 'charlie harbor note three' })).toThrow(/queue full/);
      // Duplicate of the first turn: same id, no throw (queue does not grow).
      expect(mem.capture({ sessionId: 's', content: 'alpha harbor note one' })).toBe(first);
      expect(mem.captureStatus().pending).toBe(2);
    } finally {
      cleanup();
    }
  });

  it('validates concurrency and gate options', async () => {
    const { mem, cleanup } = makeEngine();
    try {
      await expect(mem.extractQueueRun({ concurrency: 0 })).rejects.toThrow(RangeError);
      await expect(mem.extractQueueRun({ maxPendingExtracting: -1 })).rejects.toThrow(RangeError);
      expect(() => makeEngine({ captureMaxPending: -1 })).toThrow(RangeError);
    } finally {
      cleanup();
    }
  });
});
