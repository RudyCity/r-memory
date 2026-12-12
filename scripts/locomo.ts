/**
 * LoCoMo retrieval benchmark (evidence-turn recall, no LLM judge).
 *
 * LoCoMo's headline metric is end-to-end QA accuracy, which depends on
 * the answerer and judge models; this harness measures the judge-free
 * part: given a conversation's turns as memories, does recall surface
 * the gold evidence turns (`qa[].evidence` dia_ids) in the top-k?
 * Ingestion is turn-level (one memory per turn with explicit dia ids),
 * recall uses the default fusion strategy at limit 50 with boosts
 * disabled and privacy off. Metrics mirror the LongMemEval harness:
 * recall_any@k, strict recall_all@k, coverage@k, miss@50, reported
 * overall and per LoCoMo category (1 multi-hop, 2 temporal, 3
 * open-domain, 4 single-hop, 5 adversarial).
 *
 * Usage:
 *   bun run scripts/locomo.ts --download --limit 2
 *   bun run scripts/locomo.ts --data <path> --resume
 *   bun run scripts/locomo.ts --score-only --results <retrieval_results.jsonl>
 *   bun run scripts/locomo.ts --provider fake --limit 1   (plumbing smoke)
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import { stat } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { LocalTextEmbeddingProvider, RMemory } from '../src/index.js';
import type { EmbeddingProvider, RecallStrategy } from '../src/index.js';

const DATA_URL = 'https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json';
const DEFAULT_DATA = join('benchmarks', 'locomo', 'data', 'locomo10.json');
const DEFAULT_OUTPUT = join('benchmarks', 'locomo', 'results');
const KS = [5, 10, 50] as const;

interface LoCoMoTurn {
  speaker?: string;
  dia_id?: string;
  text?: string;
}

interface LoCoMoQA {
  question: string;
  answer?: string;
  evidence?: string[];
  category?: number;
}

interface LoCoMoSample {
  sample_id: string;
  conversation: Record<string, unknown>;
  qa: LoCoMoQA[];
}

interface RawResult {
  key: string;
  sample_id: string;
  category: number;
  question: string;
  retrieved_dia_ids: string[];
  gold_dia_ids: string[];
  error?: string;
}

interface MetricSet {
  n: number;
  'recall_any@5': number;
  'recall_any@10': number;
  'recall_all@5': number;
  'recall_all@10': number;
  'coverage@5': number;
  'coverage@10': number;
  'miss@50': number;
}

function parseArgs(argv: string[]) {
  const out: Record<string, string | true> = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith('--')) continue;
    const eq = arg.indexOf('=');
    if (eq >= 0) out[arg.slice(2, eq)] = arg.slice(eq + 1);
    else if (arg === '--download' || arg === '--resume' || arg === '--score-only') out[arg.slice(2)] = true;
    else if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) out[arg.slice(2)] = argv[++i];
    else out[arg.slice(2)] = true;
  }
  return out;
}

function str(args: Record<string, string | true>, key: string): string | undefined {
  const v = args[key];
  return typeof v === 'string' ? v : undefined;
}

function num(args: Record<string, string | true>, key: string, fallback: number): number {
  const v = str(args, key);
  if (v === undefined) return fallback;
  const n = Number(v);
  if (!Number.isFinite(n)) throw new Error(`--${key} must be a number`);
  return n;
}

function metricsFor(ranked: string[], gold: string[]): Omit<MetricSet, 'n'> {
  const rankOf = new Map(ranked.map((id, i) => [id, i + 1] as const));
  const ranks = gold.map((g) => rankOf.get(g) ?? null);
  const at = (k: number) => ranks.filter((r) => r !== null && r <= k).length;
  const out: Record<string, number> = {};
  for (const k of KS) {
    const hits = at(k);
    out[`recall_any@${k}`] = gold.length > 0 && hits > 0 ? 1 : 0;
    out[`recall_all@${k}`] = gold.length > 0 && hits === gold.length ? 1 : 0;
    out[`coverage@${k}`] = gold.length > 0 ? hits / gold.length : 0;
  }
  out['miss@50'] = gold.length > 0 && ranks.every((r) => r === null) ? 1 : 0;
  return out as unknown as Omit<MetricSet, 'n'>;
}

function aggregate(rows: RawResult[]): MetricSet {
  const scored = rows.filter((r) => !r.error && r.gold_dia_ids.length > 0);
  const sums: Record<string, number> = { 'miss@50': 0 };
  for (const k of KS) {
    sums[`recall_any@${k}`] = 0;
    sums[`recall_all@${k}`] = 0;
    sums[`coverage@${k}`] = 0;
  }
  for (const row of scored) {
    const m = metricsFor(row.retrieved_dia_ids, row.gold_dia_ids);
    for (const key of Object.keys(sums)) sums[key] += m[key as keyof typeof m] ?? 0;
  }
  const n = scored.length;
  const averaged: Record<string, number> = { n };
  for (const key of Object.keys(sums)) {
    averaged[key] = key === 'miss@50' ? sums[key] : n > 0 ? sums[key] / n : 0;
  }
  return averaged as unknown as MetricSet;
}

function summarize(rows: RawResult[], config: Record<string, unknown>) {
  const byCategory: Record<string, MetricSet> = {};
  for (const cat of [1, 2, 3, 4, 5]) {
    const subset = rows.filter((r) => r.category === cat);
    if (subset.length > 0) byCategory[String(cat)] = aggregate(subset);
  }
  return { config, overall: aggregate(rows), by_category: byCategory };
}

function fakeProvider(dimensions = 768): EmbeddingProvider {
  const embed = async (text: string): Promise<number[]> => {
    const vector = new Array<number>(dimensions).fill(0);
    for (const token of text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []) {
      let h = 0;
      for (const ch of token) h = (h * 31 + (ch.codePointAt(0) ?? 0)) >>> 0;
      vector[h % dimensions] += 1;
    }
    const m = Math.sqrt(vector.reduce((s, x) => s + x * x, 0)) || 1;
    return vector.map((x) => x / m);
  };
  return {
    dimensions,
    embedText: embed,
    embedTexts: async (texts: string[]) => Promise.all(texts.map(embed)),
    embedImage: embed,
  };
}

async function download(url: string, dest: string): Promise<void> {
  mkdirSync(dirname(dest), { recursive: true });
  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok || !res.body) throw new Error(`Download failed: HTTP ${res.status} ${url}`);
  const { createWriteStream } = await import('node:fs');
  const { pipeline } = await import('node:stream/promises');
  await pipeline(res.body as never, createWriteStream(dest));
}

function turnsOf(sample: LoCoMoSample): Array<{ diaId: string; session: string; date: string | null; text: string }> {
  const conv = sample.conversation;
  const out: Array<{ diaId: string; session: string; date: string | null; text: string }> = [];
  for (const [key, value] of Object.entries(conv)) {
    if (!/^session_\d+$/.test(key) || !Array.isArray(value)) continue;
    const date = typeof conv[`${key}_date_time`] === 'string' ? (conv[`${key}_date_time`] as string) : null;
    for (const turn of value as LoCoMoTurn[]) {
      if (!turn.dia_id || !turn.text || !turn.text.trim()) continue;
      out.push({ diaId: turn.dia_id, session: key, date, text: `${turn.speaker ?? 'speaker'}: ${turn.text}` });
    }
  }
  return out;
}

function printSummary(summary: ReturnType<typeof summarize>, rows: RawResult[]): void {
  const m = summary.overall;
  console.log(
    `\noverall n=${m.n} errors=${rows.filter((r) => r.error).length} any@5=${(m['recall_any@5'] * 100).toFixed(1)}% any@10=${(m['recall_any@10'] * 100).toFixed(1)}% strict@5=${(m['recall_all@5'] * 100).toFixed(1)}% coverage@5=${(m['coverage@5'] * 100).toFixed(1)}% miss@50=${m['miss@50']}`,
  );
  for (const [cat, cm] of Object.entries(summary.by_category)) {
    console.log(`  category ${cat}: n=${cm.n} any@5=${(cm['recall_any@5'] * 100).toFixed(1)}% strict@5=${(cm['recall_all@5'] * 100).toFixed(1)}% coverage@5=${(cm['coverage@5'] * 100).toFixed(1)}%`);
  }
}

async function main(): Promise<number> {
  const args = parseArgs(process.argv.slice(2));
  const outputDir = str(args, 'output') ?? DEFAULT_OUTPUT;
  mkdirSync(outputDir, { recursive: true });
  const resultsPath = join(outputDir, 'retrieval_results.jsonl');
  const summaryPath = join(outputDir, 'summary.json');

  if (args['score-only'] === true) {
    const path = str(args, 'results') ?? resultsPath;
    const rows = readFileSync(path, 'utf8')
      .split(/\r?\n/)
      .filter((l) => l.trim())
      .map((l) => JSON.parse(l) as RawResult);
    const summary = summarize(rows, { score_only: true, source: path });
    await Bun.write(summaryPath, JSON.stringify(summary, null, 2));
    printSummary(summary, rows);
    return 0;
  }

  const dataPath = str(args, 'data') ?? DEFAULT_DATA;
  if (args.download === true || !existsSync(dataPath)) {
    console.log(`downloading dataset (${DATA_URL}) ...`);
    await download(DATA_URL, dataPath);
  }
  const size = (await stat(dataPath)).size;
  console.log(`dataset: ${dataPath} (${size} bytes)`);
  const samples = JSON.parse(readFileSync(dataPath, 'utf8')) as LoCoMoSample[];

  const offset = Math.floor(num(args, 'offset', 0));
  const limit = Math.floor(num(args, 'limit', 0));
  const selected = samples.slice(offset, limit > 0 ? offset + limit : undefined);
  const strategy = (str(args, 'strategy') ?? 'fusion') as RecallStrategy;
  const providerKind = str(args, 'provider') ?? 'local';
  const onnxThreads = Number(process.env.RMEM_ONNX_THREADS ?? '') || undefined;
  const device = (str(args, 'device') ?? process.env.RMEM_DEVICE ?? 'cpu') as 'cpu' | 'dml';
  const provider: EmbeddingProvider =
    providerKind === 'fake'
      ? fakeProvider()
      : new LocalTextEmbeddingProvider({
          ...(onnxThreads ? { threads: onnxThreads } : {}),
          ...(device !== 'cpu' ? { device } : {}),
        });

  const done = new Set<string>();
  if (args.resume === true && existsSync(resultsPath)) {
    for (const line of readFileSync(resultsPath, 'utf8').split(/\r?\n/)) {
      if (!line.trim()) continue;
      try {
        done.add(String((JSON.parse(line) as { key?: unknown }).key));
      } catch {
        /* ignore partial last line */
      }
    }
  }

  const started = Date.now();
  let totalQa = 0;
  let errors = 0;
  for (const sample of selected) {
    const turns = turnsOf(sample);
    const dbPath = join(tmpdir(), `rmemory-locomo-${process.pid}-${sample.sample_id}.db`);
    const mem = new RMemory({
      dbPath,
      embeddingProvider: provider,
      privacy: 'off',
      recall: { salienceWeight: 0, recencyWeight: 0 },
    });
    try {
      await mem.rememberMany(
        turns.map((t) => ({
          id: `${sample.sample_id}#${t.diaId}`,
          content: t.text,
          tags: ['locomo'],
          type: 'context' as const,
          metadata: { dia_id: t.diaId, session: t.session, ...(t.date ? { date: t.date } : {}) },
        })),
        { autoLink: false },
      );
      for (let qi = 0; qi < sample.qa.length; qi++) {
        const qa = sample.qa[qi];
        const key = `${sample.sample_id}#qa${qi}`;
        if (done.has(key)) continue;
        totalQa++;
        let row: RawResult;
        try {
          const hits = await mem.recall({ query: qa.question, limit: 50, strategy, tags: ['locomo'], minScore: 0 });
          row = {
            key,
            sample_id: sample.sample_id,
            category: qa.category ?? 0,
            question: qa.question,
            retrieved_dia_ids: hits.map((h) => String(h.memory.metadata.dia_id ?? '')),
            gold_dia_ids: qa.evidence ?? [],
          };
        } catch (error) {
          errors++;
          row = {
            key,
            sample_id: sample.sample_id,
            category: qa.category ?? 0,
            question: qa.question,
            retrieved_dia_ids: [],
            gold_dia_ids: qa.evidence ?? [],
            error: error instanceof Error ? error.message : String(error),
          };
        }
        appendFileSync(resultsPath, JSON.stringify(row) + '\n');
      }
      console.log(`${sample.sample_id}: ingested ${turns.length} turns, ${sample.qa.length} questions`);
    } finally {
      // The provider is shared across all samples: keep its session loaded.
      mem.close({ disposeProvider: false });
      rmSync(dbPath, { force: true });
      rmSync(`${dbPath}-wal`, { force: true });
      rmSync(`${dbPath}-shm`, { force: true });
    }
  }
  await provider.dispose?.();

  const rows = existsSync(resultsPath)
    ? readFileSync(resultsPath, 'utf8').split(/\r?\n/).filter((l) => l.trim()).map((l) => JSON.parse(l) as RawResult)
    : [];
  const summary = summarize(rows, {
    strategy,
    provider: providerKind,
    device,
    offset,
    limit: limit || selected.length + offset,
    conversations: selected.length,
    questions_attempted: totalQa,
    elapsed_s: Math.round((Date.now() - started) / 1000),
  });
  await Bun.write(summaryPath, JSON.stringify(summary, null, 2));
  printSummary(summary, rows);
  return errors > 0 ? 1 : 0;
}

main()
  .then((code) => {
    process.exitCode = code;
  })
  .catch((error: unknown) => {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  });
