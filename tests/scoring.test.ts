import { describe, expect, it } from 'bun:test';
import {
  accessSignal,
  applyBoosts,
  cosineDistance,
  graphBoost,
  hasPolarityDifference,
  inferMemoryType,
  inferStoredMemoryType,
  isMemoryType,
  jaccard,
  recencyScore,
  salienceScore,
  sanitizeBoostConfig,
  typeTauDays,
} from '../src/core/scoring.js';
import { detectSecretKinds, maskSecrets } from '../src/core/privacy.js';
import type { Memory } from '../src/index.js';

function fakeMemory(partial: Partial<Memory>): Memory {
  return {
    id: 'x',
    content: 'x',
    metadata: {},
    tags: [],
    createdAt: Date.now(),
    updatedAt: Date.now(),
    memoryType: 'fact',
    importance: 0.5,
    pinned: false,
    author: null,
    authorType: 'agent',
    source: null,
    sourceType: 'user',
    slug: null,
    accessCount: 0,
    recallCount: 0,
    lastAccessedAt: null,
    deprecatedAt: null,
    validFrom: null,
    validUntil: null,
    ...partial,
  };
}

describe('type inference', () => {
  it('infers reference from a leading URL', () => {
    expect(inferMemoryType('https://example.com/docs')).toBe('reference');
    expect(inferMemoryType('ref: RFC 9110')).toBe('reference');
  });
  it('infers decision from commitment language', () => {
    expect(inferMemoryType('We decided to use Redis')).toBe('decision');
    expect(inferMemoryType('Team chose Postgres over MySQL')).toBe('decision');
  });
  it('infers insight from realization language', () => {
    expect(inferMemoryType('I realized the cache was stale')).toBe('insight');
  });
  it('infers procedure from how-to and numbered lists', () => {
    expect(inferMemoryType('How to rotate the keys')).toBe('procedure');
    expect(inferMemoryType('1. Stop the service\n2. Replace the binary')).toBe('procedure');
  });
  it('infers preference from always/never/prefer', () => {
    expect(inferMemoryType('I prefer dark mode')).toBe('preference');
    expect(inferMemoryType('We never deploy on Fridays')).toBe('preference');
  });
  it('infers event from ISO date plus a time word', () => {
    expect(inferMemoryType('Release meeting on 2026-12-20')).toBe('event');
  });
  it('falls back to note, stored as fact', () => {
    expect(inferMemoryType('The sky is blue')).toBe('note');
    expect(inferStoredMemoryType('The sky is blue')).toBe('fact');
  });
});

describe('salience + recency', () => {
  it('pinned beats unpinned at equal importance', () => {
    const base = fakeMemory({ importance: 0.5 });
    expect(salienceScore({ ...base, pinned: true })).toBeGreaterThan(salienceScore(base));
  });
  it('access frequency raises salience logarithmically', () => {
    const cold = fakeMemory({ accessCount: 0 });
    const hot = fakeMemory({ accessCount: 1000 });
    expect(salienceScore(hot)).toBeGreaterThan(salienceScore(cold));
    expect(accessSignal(2, 4)).toBe(4);
  });
  it('recency decays by per-type tau (event fastest, decision slowest)', () => {
    const now = Date.now();
    const longAgo = now - 90 * 86_400_000;
    expect(recencyScore(longAgo, 'decision', now)).toBeGreaterThan(recencyScore(longAgo, 'event', now));
    expect(typeTauDays('decision')).toBeGreaterThan(typeTauDays('event'));
  });
  it('applyBoosts is additive and a no-op at zero weights', () => {
    const memory = fakeMemory({ importance: 1, pinned: true, createdAt: Date.now() });
    expect(applyBoosts(0.5, memory, { salienceWeight: 0, recencyWeight: 0 })).toBe(0.5);
    expect(applyBoosts(0.5, memory, { salienceWeight: 0.1, recencyWeight: 0.1 })).toBeGreaterThan(0.5);
    expect(sanitizeBoostConfig({ salienceWeight: 5, recencyWeight: -1 })).toEqual({ salienceWeight: 1, recencyWeight: 0 });
  });
});

describe('cosine + graph boost', () => {
  it('cosine handles zero, opposite, mismatched and NaN vectors', () => {
    expect(cosineDistance([1, 0], [1, 0])).toBeCloseTo(0);
    expect(cosineDistance([1, 0], [-1, 0])).toBeCloseTo(2);
    expect(cosineDistance([0, 0], [1, 0])).toBe(1);
    expect(cosineDistance([1], [1, 2])).toBe(1);
    expect(cosineDistance([Number.NaN, 0], [1, 0])).toBe(1);
    expect(cosineDistance([2, 0], [5, 0])).toBeCloseTo(0);
  });
  it('mutation-hardening: type guard, zero norms, jaccard empties, polarity XOR', () => {
    expect(isMemoryType('fact')).toBe(true);
    expect(isMemoryType('decision')).toBe(true);
    expect(isMemoryType('nope')).toBe(false);
    expect(isMemoryType(42)).toBe(false);
    expect(isMemoryType(undefined)).toBe(false);
    expect(cosineDistance([0, 0], [0, 0])).toBe(1);
    expect(cosineDistance([1, 0], [0, 0])).toBe(1);
    expect(Number.isFinite(cosineDistance([0, 0], [1, 0]))).toBe(true);
    expect(jaccard(new Set(), new Set())).toBe(0);
    expect(jaccard(new Set(['a']), new Set())).toBe(0);
    expect(jaccard(new Set(), new Set(['a']))).toBe(0);
    expect(jaccard(new Set(['a', 'b']), new Set(['b', 'c']))).toBeCloseTo(1 / 3);
    expect(hasPolarityDifference(new Set(['not', 'alpha']), new Set(['alpha']))).toBe(true);
    expect(hasPolarityDifference(new Set(['alpha']), new Set(['not', 'alpha']))).toBe(true);
    expect(hasPolarityDifference(new Set(['not', 'alpha']), new Set(['not', 'beta']))).toBe(false);
    expect(hasPolarityDifference(new Set(['alpha']), new Set(['beta']))).toBe(false);
  });
  it('graph boost grows logarithmically with diminishing per-edge returns', () => {
    expect(graphBoost(10, 10)).toBeGreaterThan(graphBoost(1, 1));
    const earlyGainPerEdge = (graphBoost(0, 10) - graphBoost(0, 1)) / 9;
    const lateGainPerEdge = (graphBoost(0, 1000) - graphBoost(0, 100)) / 900;
    expect(lateGainPerEdge).toBeLessThan(earlyGainPerEdge);
  });
});

describe('privacy patterns', () => {
  it('detects known token shapes by kind', () => {
    expect(detectSecretKinds('ghp_1234567890abcdefghijklmnopqrst')).toContain('github-token');
    expect(detectSecretKinds('AKIAIOSFODNN7EXAMPLE')).toContain('aws-access-key');
    expect(detectSecretKinds('Authorization: Bearer abcdefgh12345678')).toContain('bearer-token');
    expect(detectSecretKinds('api_key = "supersecretvalue"')).toContain('secret-assignment');
  });
  it('masks values but keeps assignment keys', () => {
    const masked = maskSecrets('password: hunter2hunter2 and sk-abcdefghijklmnopqrstuvwxyz');
    expect(masked.text).toContain('password: [REDACTED:secret-assignment]');
    expect(masked.text).toContain('[REDACTED:openai-key]');
    expect(masked.text).not.toContain('hunter2hunter2');
    expect(masked.count).toBeGreaterThanOrEqual(2);
  });
  it('leaves ordinary text untouched', () => {
    const masked = maskSecrets('Deploy version two to staging on Friday');
    expect(masked.kinds).toEqual([]);
    expect(masked.text).toBe('Deploy version two to staging on Friday');
  });
});
