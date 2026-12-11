import { describe, expect, it } from 'bun:test';
import { hasPolarityDifference, splitMarkdownSections } from '../src/index.js';
import { detectSecretKinds, maskSecrets } from '../src/core/privacy.js';
import { fixedQueryProvider, makeEngine, type TestEngine } from './helpers.js';
import type { RMemoryConfig } from '../src/index.js';

async function withEngine(
  fn: (engine: TestEngine) => Promise<void> | void,
  config?: Parameters<typeof makeEngine>[0],
): Promise<void> {
  const engine = makeEngine(config);
  try {
    await fn(engine);
  } finally {
    engine.cleanup();
  }
}

describe('Indonesian polarity (contradict detector)', () => {
  it('detects negation-token differences in Indonesian', () => {
    const a = new Set('jadwal rilis terbuka hari jumat'.split(' '));
    const b = new Set('jadwal rilis tidak terbuka hari jumat'.split(' '));
    expect(hasPolarityDifference(a, b)).toBe(true);
  });

  it('detects Indonesian antonym splits', () => {
    const a = new Set('server produksi aktif sekarang'.split(' '));
    const b = new Set('server produksi nonaktif sekarang'.split(' '));
    expect(hasPolarityDifference(a, b)).toBe(true);
    const c = new Set('anggaran naik tahun ini'.split(' '));
    const d = new Set('anggaran turun tahun ini'.split(' '));
    expect(hasPolarityDifference(c, d)).toBe(true);
  });

  it('dream flags an Indonesian contradiction pair end-to-end', async () => {
    await withEngine(async ({ mem }) => {
      const open = await mem.remember({
        content: 'Jendela rilis terbuka pada hari Jumat untuk kereta rilis',
        tags: ['rilis', 'deploy'],
      });
      const closed = await mem.remember({
        content: 'Jendela rilis tidak terbuka pada hari Jumat untuk kereta rilis',
        tags: ['rilis', 'deploy'],
      });
      const report = await mem.dream();
      const phase = report.phases.find((p) => p.name === 'contradict');
      expect(phase?.details?.pairs).toBeGreaterThanOrEqual(1);
      expect(mem.edgesFor(open).some((e) => e.relation === 'contradicts' && e.targetId === closed)).toBe(true);
    });
  });
});

describe('CRLF-safe chunk offsets', () => {
  it('ingested CRLF documents keep slice-accurate offsets', async () => {
    await withEngine(async ({ mem }) => {
      const crlf = '# Alpha\r\n' + 'alpha body words here. '.repeat(30) + '\r\n# Beta\r\n' + 'beta body words here. '.repeat(30);
      await mem.addDocument({ pathOrBuffer: Buffer.from(crlf), type: 'txt', chunkSize: 140, chunkOverlap: 20 });
      const doc = mem.listDocuments()[0];
      expect(doc.content).not.toContain('\r');
      const chunks = (mem as unknown as { store: { listDocumentChunks(id: string): Array<{ content: string; charStart: number | null; charEnd: number | null }> } }).store.listDocumentChunks(doc.id);
      expect(chunks.length).toBeGreaterThan(1);
      for (const chunk of chunks) {
        expect(doc.content.slice(chunk.charStart!, chunk.charEnd!)).toBe(chunk.content);
      }
    });
  });
});

describe('setext headings', () => {
  it('recognizes === and --- underlines as headings', () => {
    const text = 'My Title\n========\nbody one\n\nSub Heading\n-----------\nbody two';
    const sections = splitMarkdownSections(text);
    expect(sections.map((s) => s.heading)).toEqual(['My Title', 'Sub Heading']);
    expect(text.slice(sections[1].contentStart, sections[1].end)).toContain('body two');
  });

  it('does not treat a thematic break after a blank line as a heading', () => {
    const text = 'paragraph text\n\n---\nmore text after break';
    const sections = splitMarkdownSections(text);
    expect(sections.map((s) => s.heading)).toEqual([null]);
  });
});

describe('validity window in point-in-time recall', () => {
  it('honors validFrom/validUntil only for at-recall', async () => {
    await withEngine(async ({ mem }) => {
      const jan1 = Date.UTC(2026, 0, 1);
      const jan31 = Date.UTC(2026, 0, 31);
      const jan15 = Date.UTC(2026, 0, 15);
      const feb15 = Date.UTC(2026, 1, 15);
      const dec15 = Date.UTC(2025, 11, 15);
      const id = await mem.remember({
        content: 'seasonal parking permit fact',
        createdAt: jan1 - 1000,
        validFrom: jan1,
        validUntil: jan31,
      });

      const noAt = await mem.recall({ query: 'parking permit', strategy: 'vector' });
      expect(noAt.some((h) => h.memory.id === id)).toBe(true);

      const during = await mem.recall({ query: 'parking permit', strategy: 'vector', at: jan15 });
      expect(during.some((h) => h.memory.id === id)).toBe(true);

      const afterEnd = await mem.recall({ query: 'parking permit', strategy: 'vector', at: feb15 });
      expect(afterEnd.some((h) => h.memory.id === id)).toBe(false);

      const beforeStart = await mem.recall({ query: 'parking permit', strategy: 'vector', at: dec15 });
      expect(beforeStart.some((h) => h.memory.id === id)).toBe(false);
    });
  });
});

describe('graph expansion in recall', () => {
  // Deterministic geometry: query is [1,0,0,0]. Hub similarity 1, fillers
  // similarity 0.4 (repeated), linked/via similarity 0, so plain ranking
  // puts fillers ahead of the linked memories and expansion is the only
  // way they enter the top results.
  const fillerEmbedding = [0.4, Math.sqrt(1 - 0.16), 0, 0];

  async function seedGraph(mem: TestEngine['mem']): Promise<{ hub: string; linked: string; viaLinked: string }> {
    // 5-dim geometry: filler is orthogonal to linked/via so auto-linking
    // creates no filler edges into the chain (only filler<->filler).
    const orthogonalFiller = [0.4, 0, 0, Math.sqrt(1 - 0.16), 0];
    const hub = await mem.remember({ content: 'nebula rocket launch window', embedding: [1, 0, 0, 0, 0] });
    const linked = await mem.remember({ content: 'unrelated cooking soup recipe steps', embedding: [0, 1, 0, 0, 0] });
    const viaLinked = await mem.remember({
      content: 'second hop gardening herb notes',
      embedding: [0, 0, 1, 0, 0],
      createdAt: Date.now() - 200 * 86_400_000,
    });
    for (let i = 0; i < 25; i++) {
      await mem.remember({ content: `filler entry number ${i}`, embedding: [...orthogonalFiller] });
    }
    mem.link(hub, linked, 'references');
    mem.link(linked, viaLinked, 'references');
    return { hub, linked, viaLinked };
  }

  it('relatedDepth pulls in linked neighbours beyond the ranked cut', async () => {
    await withEngine(
      async ({ mem }) => {
        const { hub, linked, viaLinked } = await seedGraph(mem);

        const plain = await mem.recall({ query: 'nebula rocket', strategy: 'vector', limit: 2 });
        expect(plain[0]?.memory.id).toBe(hub);
        expect(plain.some((h) => h.memory.id === linked)).toBe(false);

        const depth1 = await mem.recall({ query: 'nebula rocket', strategy: 'vector', limit: 3, relatedDepth: 1 });
        expect(depth1.some((h) => h.memory.id === linked)).toBe(true);
        expect(depth1.some((h) => h.memory.id === viaLinked)).toBe(false);

        const depth2 = await mem.recall({ query: 'nebula rocket', strategy: 'vector', limit: 3, relatedDepth: 2 });
        expect(depth2.some((h) => h.memory.id === viaLinked)).toBe(true);

        await expect(mem.recall({ query: 'nebula', relatedDepth: 9 })).rejects.toThrow(RangeError);
      },
      { provider: fixedQueryProvider([1, 0, 0, 0, 0]) },
    );
  });

  it('relatedRelation restricts expansion to one edge type', async () => {
    await withEngine(
      async ({ mem }) => {
        const hub = await mem.remember({ content: 'harbor ferry schedule board', embedding: [1, 0, 0, 0] });
        const ref = await mem.remember({ content: 'dockside cafe menu listing', embedding: [0, 1, 0, 0] });
        const sim = await mem.remember({ content: 'lighthouse keeper duty roster', embedding: [0, 0, 1, 0] });
        for (let i = 0; i < 25; i++) {
          await mem.remember({ content: `filler harbor entry ${i}`, embedding: [...fillerEmbedding] });
        }
        mem.link(hub, ref, 'references');
        mem.link(hub, sim, 'similar_to');

        const hits = await mem.recall({ query: 'harbor ferry', strategy: 'vector', limit: 2, relatedDepth: 1, relatedRelation: 'references' });
        expect(hits.some((h) => h.memory.id === ref)).toBe(true);
        expect(hits.some((h) => h.memory.id === sim)).toBe(false);
      },
      { provider: fixedQueryProvider([1, 0, 0, 0]) },
    );
  });
});

describe('broader privacy patterns', () => {
  it('detects Indonesian secret assignments', () => {
    expect(detectSecretKinds('kata sandi: rahasia123456')).toContain('secret-assignment');
    expect(detectSecretKinds('kunci api = abcdef123456789')).toContain('secret-assignment');
    const masked = maskSecrets('token akses: nilaiRahasia123');
    expect(masked.text).toContain('[REDACTED:secret-assignment]');
    expect(masked.text).not.toContain('nilaiRahasia123');
  });

  it('detects lowercase env-style assignments', () => {
    expect(detectSecretKinds('db_password=hunter2hunter2')).toContain('env-secret');
    const masked = maskSecrets('api_token=abcdef1234567890');
    expect(masked.text).toBe('api_token=[REDACTED:env-secret]');
  });

  it('detects long mixed-case high-entropy tokens but spares hex digests and UUIDs', () => {
    const secret = 'Ab3dEf7hIjKlMnOpQrStUvWxYz0123456789';
    expect(detectSecretKinds(`value is ${secret} ok`)).toContain('high-entropy');
    expect(detectSecretKinds('commit da39a3ee5e6b4b0d3255bfef95601890afd80709 here')).not.toContain('high-entropy');
    expect(detectSecretKinds('id 550e8400-e29b-41d4-a716-446655440000 here')).not.toContain('high-entropy');
    const masked = maskSecrets(`value is ${secret} ok`);
    expect(masked.text).not.toContain(secret);
  });
});
