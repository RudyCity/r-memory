/**
 * LongMemEval-S retrieval benchmark harness (session-as-one-memory,
 * mirroring the published session-as-one-memory methodology: one memory
 * per haystack session, fusion recall at limit 50, zero LLM calls).
 *
 * Usage:
 *   bun run scripts/longmemeval.ts --download --limit 10
 *   bun run scripts/longmemeval.ts --data <path> --offset 100 --limit 50 --resume
 *   bun run scripts/longmemeval.ts --score-only --results <retrieval_results.jsonl>
 *   bun run scripts/longmemeval.ts --provider fake --limit 3   (plumbing smoke, no quality signal)
 *
 * Outputs (in --output dir): retrieval_results.jsonl (one line per
 * question, appended immediately) and summary.json (recomputed from
 * the raw lines on every run). Turn granularity is available as an
 * ablation via --granularity turn.
 */
import { createHash } from 'node:crypto';
import { appendFileSync, closeSync, createReadStream, createWriteStream, existsSync, mkdirSync, openSync, readFileSync, readSync, rmSync } from 'node:fs';
import { stat } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { LocalTextEmbeddingProvider, RMemory } from '../src/index.js';
import type { EmbeddingProvider, RecallStrategy } from '../src/index.js';

const DATA_URL =
  'https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json';
const DEFAULT_DATA = join('benchmarks', 'longmemeval', 'data', 'longmemeval_s_cleaned.json');
const DEFAULT_OUTPUT = join('benchmarks', 'longmemeval', 'results');
const KS = [5, 10, 50] as const;

interface Turn {
  role: string;
  content: string;
}

interface Instance {
  question_id: string;
  question_type: string;
  question: string;
  answer?: string;
  question_date?: string;
  answer_session_ids: string[];
  haystack_session_ids: string[];
  haystack_dates?: string[];
  haystack_sessions: Turn[][];
}

interface RawResult {
  question_id: string;
  question_type: string;
  is_abstention: boolean;
  retrieval_results: {
    retrieved_session_ids: string[];
    gold_session_ids: string[];
    gold_ranks: Array<number | null>;
  };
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
    else if (arg === '--download' || arg === '--resume' || arg === '--score-only' || arg === '--force-download') out[arg.slice(2)] = true;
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

function sessionText(turns: Turn[]): string {
  return turns.map((t) => `${t.role}: ${t.content}`).join('\n');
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
  out['miss@50'] = ranks.every((r) => r === null) ? 1 : 0;
  return out as unknown as Omit<MetricSet, 'n'>;
}

function aggregate(rows: RawResult[]): MetricSet {
  const scored = rows.filter((r) => !r.error);
  const sums: Record<string, number> = {};
  for (const k of KS) {
    sums[`recall_any@${k}`] = 0;
    sums[`recall_all@${k}`] = 0;
    sums[`coverage@${k}`] = 0;
  }
  sums['miss@50'] = 0;
  for (const row of scored) {
    const m = metricsFor(row.retrieval_results.retrieved_session_ids, row.retrieval_results.gold_session_ids);
    for (const key of Object.keys(sums)) sums[key] += m[key as keyof typeof m] ?? 0;
  }
  const n = scored.length;
  const averaged: Record<string, number> = { n };
  for (const key of Object.keys(sums)) {
    averaged[key] = key === 'miss@50' ? sums[key] : n > 0 ? sums[key] / n : 0;
  }
  return averaged as unknown as MetricSet;
}

function effectiveType(row: RawResult): string {
  return row.is_abstention ? 'abstention' : row.question_type;
}

function summarize(rows: RawResult[], config: Record<string, unknown>) {
  const bases = {
    full: aggregate(rows),
    answerable: aggregate(rows.filter((r) => !r.is_abstention)),
    abstention: aggregate(rows.filter((r) => r.is_abstention)),
  };
  const types = new Map<string, RawResult[]>();
  for (const row of rows) {
    const key = effectiveType(row);
    const list = types.get(key) ?? [];
    list.push(row);
    types.set(key, list);
  }
  const by_type: Record<string, MetricSet> = {};
  for (const [key, list] of [...types.entries()].sort(([a], [b]) => (a < b ? -1 : 1))) {
    by_type[key] = aggregate(list);
  }
  return { config, bases, by_type };
}

async function sha256File(path: string): Promise<string> {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) {
    hash.update(chunk as Buffer);
  }
  return hash.digest('hex');
}

/**
 * Extracts the JSON texts of the selected instances from a top-level
 * JSON-array file WITHOUT materializing the parsed dataset (the 277 MB
 * LongMemEval-S file parsed whole costs multiple GB of heap per
 * process). True streaming scan: 1 MB chunks via readSync, byte-level
 * state machine (ASCII delimiters never collide with UTF-8 bytes),
 * and a persistent scan position — bytes are examined exactly once
 * (an earlier chunked version rescanned retained tails with evolved
 * state, double-counting braces and stalling at object ~130).
 * Only selected instances' texts are retained (~70 MB per shard);
 * peak transient memory is one chunk plus the current partial object.
 */
function loadSelectedInstanceTexts(
  dataPath: string,
  offset: number,
  limit: number,
  numShards: number,
  shardIndex: number,
): { texts: string[]; totalInstances: number } {
  const isSelected = (gi: number): boolean => {
    if (gi < offset) return false;
    const rel = gi - offset;
    if (limit > 0 && rel >= limit) return false;
    if (numShards > 1 && rel % numShards !== shardIndex) return false;
    return true;
  };
  const fd = openSync(dataPath, 'r');
  const raw = Buffer.alloc(1 << 20);
  const texts: string[] = [];
  let buf: Buffer = Buffer.alloc(0);
  let scanPos = 0;
  let globalIdx = 0;
  let started = false;
  let depth = 0;
  let inStr = false;
  let esc = false;
  let elemStart = -1;
  try {
    for (;;) {
      const bytes = readSync(fd, raw, 0, raw.length, null);
      if (bytes > 0) buf = Buffer.concat([buf, raw.subarray(0, bytes)]);
      while (scanPos < buf.length) {
        const code = buf[scanPos];
        if (!started) {
          if (code === 0x5b) started = true; // [
          scanPos++;
          continue;
        }
        if (elemStart < 0) {
          if (code === 0x7b) {
            // {
            elemStart = scanPos;
            depth = 1;
            inStr = false;
            esc = false;
          }
          scanPos++;
          continue;
        }
        if (inStr) {
          if (esc) esc = false;
          else if (code === 0x5c) esc = true; // backslash
          else if (code === 0x22) inStr = false; // "
          scanPos++;
          continue;
        }
        if (code === 0x22) {
          inStr = true;
          scanPos++;
          continue;
        }
        if (code === 0x7b) depth++;
        else if (code === 0x7d) {
          // }
          depth--;
          if (depth === 0) {
            if (isSelected(globalIdx)) {
              texts.push(buf.subarray(elemStart, scanPos + 1).toString('utf8'));
            }
            globalIdx++;
            elemStart = -1;
          }
        }
        scanPos++;
      }
      // Drop the consumed prefix; keep from the current element (or the
      // unscanned tail) and adjust indices so nothing is rescanned.
      const drop = elemStart >= 0 ? elemStart : scanPos;
      if (drop > 0) {
        buf = Buffer.from(buf.subarray(drop));
        scanPos -= drop;
        if (elemStart >= 0) elemStart = 0;
      }
      if (bytes === 0) break;
    }
  } finally {
    closeSync(fd);
  }
  if (elemStart >= 0) throw new Error(`Truncated JSON array in ${dataPath} (stream ended mid-instance)`);
  return { texts, totalInstances: globalIdx };
}

async function download(url: string, dest: string): Promise<void> {
  mkdirSync(dirname(dest), { recursive: true });
  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok || !res.body) throw new Error(`Download failed: HTTP ${res.status} ${url}`);
  await pipeline(res.body as never, createWriteStream(dest));
}

/** Deterministic bag-of-words hash embedder for plumbing smoke runs (no quality signal). */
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

function normalizeRaw(parsed: unknown): RawResult | null {
  if (!parsed || typeof parsed !== 'object') return null;
  const o = parsed as Record<string, unknown>;
  const inner = (o.retrieval_results ?? o) as Record<string, unknown>;
  const retrieved = Array.isArray(inner.retrieved_session_ids) ? (inner.retrieved_session_ids as string[]) : [];
  const gold = Array.isArray(inner.gold_session_ids)
    ? (inner.gold_session_ids as string[])
    : Array.isArray(o.answer_session_ids)
      ? (o.answer_session_ids as string[])
      : [];
  const qid = String(o.question_id ?? '');
  if (!qid) return null;
  return {
    question_id: qid,
    question_type: String(o.question_type ?? 'unknown'),
    is_abstention: typeof o.is_abstention === 'boolean' ? o.is_abstention : qid.endsWith('_abs'),
    retrieval_results: { retrieved_session_ids: retrieved, gold_session_ids: gold, gold_ranks: [] },
    ...(typeof o.error === 'string' ? { error: o.error } : {}),
  };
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
      .map((line) => (line.trim() ? normalizeRaw(JSON.parse(line)) : null))
      .filter((r): r is RawResult => r !== null);
    const summary = summarize(rows, { score_only: true, source: path });
    await Bun.write(summaryPath, JSON.stringify(summary, null, 2));
    printSummary(summary, rows);
    return 0;
  }

  const dataPath = str(args, 'data') ?? DEFAULT_DATA;
  if (args.download === true || !existsSync(dataPath)) {
    if (args.download === true || args['force-download'] === true || !existsSync(dataPath)) {
      console.log(`downloading dataset (${DATA_URL}) ...`);
      await download(DATA_URL, dataPath);
    }
  }
  const size = (await stat(dataPath)).size;
  console.log(`dataset: ${dataPath} (${size} bytes)`);
  // (dataset instances are loaded lazily below, after shard selection)
  let dataSha256: string;
  const shaSidecar = join(outputDir, '.data-sha256.json');
  const cachedSha = (() => {
    try {
      const parsed = JSON.parse(readFileSync(shaSidecar, 'utf8')) as { size?: number; sha256?: string };
      return parsed.size === size && typeof parsed.sha256 === 'string' ? parsed.sha256 : null;
    } catch {
      return null;
    }
  })();
  if (cachedSha) {
    dataSha256 = cachedSha;
  } else {
    dataSha256 = await sha256File(dataPath);
    try {
      Bun.write(shaSidecar, JSON.stringify({ size, sha256: dataSha256 }));
    } catch {
      /* sidecar is an optimization only */
    }
  }
  console.log(`sha256: ${dataSha256}`);

  const offset = num(args, 'offset', 0);
  const limit = num(args, 'limit', 0);
  const numShards = Math.max(1, Math.floor(num(args, 'num-shards', 1)));
  const shardIndex = Math.floor(num(args, 'shard-index', 0));
  const { texts: selectedTexts, totalInstances } = loadSelectedInstanceTexts(dataPath, offset, limit, numShards, shardIndex);
  console.log(`instances: ${totalInstances} total, ${selectedTexts.length} selected for shard ${shardIndex}/${numShards}`);
  const selectedTotal = selectedTexts.length;
  const strategy = (str(args, 'strategy') ?? 'fusion') as RecallStrategy;
  const granularity = str(args, 'granularity') ?? 'session';
  const turnLimit = Math.floor(num(args, 'turn-limit', 500));
  const providerKind = str(args, 'provider') ?? 'local';
  const device = (str(args, 'device') ?? process.env.RMEM_DEVICE ?? 'cpu') as 'cpu' | 'dml';
  const onnxThreads = Number(process.env.RMEM_ONNX_THREADS ?? '') || undefined;
  const provider: EmbeddingProvider =
    providerKind === 'fake'
      ? fakeProvider()
      : new LocalTextEmbeddingProvider({
          ...(onnxThreads ? { threads: onnxThreads } : {}),
          ...(device !== 'cpu' ? { device } : {}),
        });
  // Persistent per-run embedding cache: repeated filler sessions across
  // questions (and re-embeds after a killed shard) hit the cache instead
  // of ONNX. Vectors are identical to uncached embeds (same provider).
  const embeddingCachePath =
    args['no-embedding-cache'] === true
      ? undefined
      : (str(args, 'embedding-cache') ?? join(outputDir, `embed-cache-shard${shardIndex}.db`));

  const done = new Set<string>();
  if (args.resume === true && existsSync(resultsPath)) {
    for (const line of readFileSync(resultsPath, 'utf8').split(/\r?\n/)) {
      if (!line.trim()) continue;
      try {
        done.add(String((JSON.parse(line) as { question_id?: unknown }).question_id));
      } catch {
        /* ignore partial last line */
      }
    }
  }

  const started = Date.now();
  let passageEmbeds = 0;
  for (let idx = 0; idx < selectedTexts.length; idx++) {
    const q = JSON.parse(selectedTexts[idx]) as Instance;
    if (done.has(q.question_id)) continue;
    const t0 = Date.now();
    let row: RawResult;
    const dbPath = join(tmpdir(), `rmemory-lmeval-${process.pid}-${idx}.db`);
    const mem = new RMemory({
      dbPath,
      embeddingProvider: provider,
      embeddingCachePath,
      privacy: 'off',
      recall: { salienceWeight: 0, recencyWeight: 0 },
    });
    try {
      const inputs: Array<{ id: string; content: string; tags: string[]; type: 'context'; metadata: Record<string, unknown> }> = [];
      q.haystack_sessions.forEach((turns, i) => {
        const sid = q.haystack_session_ids[i] ?? `session-${i}`;
        const date = q.haystack_dates?.[i];
        if (granularity === 'turn') {
          turns.forEach((turn, j) => {
            if (!turn.content || !turn.content.trim()) return;
            inputs.push({
              id: `${q.question_id}#${i}:${j}`,
              content: `${turn.role}: ${turn.content}`,
              tags: ['longmemeval'],
              type: 'context',
              metadata: { session_id: sid, ...(date ? { date } : {}) },
            });
          });
        } else {
          const text = sessionText(turns);
          if (!text.trim()) return;
          inputs.push({
            id: `${q.question_id}#${i}`,
            content: text,
            tags: ['longmemeval'],
            type: 'context',
            metadata: { session_id: sid, ...(date ? { date } : {}) },
          });
        }
      });
      passageEmbeds += inputs.length;
      await mem.rememberMany(inputs, { autoLink: false });
      const recallLimit = granularity === 'turn' ? turnLimit : 50;
      const hits = await mem.recall({ query: q.question, limit: recallLimit, strategy, tags: ['longmemeval'], minScore: 0 });
      const seen = new Set<string>();
      const ranked: string[] = [];
      for (const hit of hits) {
        const sid = String(hit.memory.metadata.session_id ?? '');
        if (!sid || seen.has(sid)) continue;
        seen.add(sid);
        ranked.push(sid);
        if (ranked.length >= 50) break;
      }
      const gold = q.answer_session_ids ?? [];
      const rankOf = new Map(ranked.map((id, i) => [id, i + 1] as const));
      row = {
        question_id: q.question_id,
        question_type: q.question_type,
        is_abstention: q.question_id.endsWith('_abs'),
        retrieval_results: {
          retrieved_session_ids: ranked,
          gold_session_ids: gold,
          gold_ranks: gold.map((g) => rankOf.get(g) ?? null),
        },
      };
    } catch (error) {
      row = {
        question_id: q.question_id,
        question_type: q.question_type,
        is_abstention: q.question_id.endsWith('_abs'),
        retrieval_results: { retrieved_session_ids: [], gold_session_ids: q.answer_session_ids ?? [], gold_ranks: [] },
        error: error instanceof Error ? error.message : String(error),
      };
    } finally {
      // The provider is shared across all questions: keep its session loaded.
      mem.close({ disposeProvider: false });
      rmSync(dbPath, { force: true });
      rmSync(`${dbPath}-wal`, { force: true });
      rmSync(`${dbPath}-shm`, { force: true });
    }
    appendFileSync(resultsPath, JSON.stringify(row) + '\n');
    console.log(`[${idx + 1}/${selectedTotal}] ${q.question_id} ${q.question_type} ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  }
  await provider.dispose?.();

  const rows = existsSync(resultsPath)
    ? readFileSync(resultsPath, 'utf8')
        .split(/\r?\n/)
        .map((line) => (line.trim() ? normalizeRaw(JSON.parse(line)) : null))
        .filter((r): r is RawResult => r !== null)
    : [];
  const config: Record<string, unknown> = {
    strategy,
    granularity,
    provider: providerKind,
    device,
    offset,
    limit: limit || totalInstances,
    selected: selectedTotal,
    num_shards: numShards,
    shard_index: shardIndex,
    ks: [...KS],
    data_sha256: dataSha256,
    data_bytes: size,
    passage_embeds_approx: passageEmbeds,
    elapsed_s: Math.round((Date.now() - started) / 1000),
  };
  const summary = summarize(rows, config);
  await Bun.write(summaryPath, JSON.stringify(summary, null, 2));
  printSummary(summary, rows);
  return rows.some((r) => r.error) ? 1 : 0;
}

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function printSummary(summary: ReturnType<typeof summarize>, rows: RawResult[]): void {
  console.log(`\nn=${rows.length} errors=${rows.filter((r) => r.error).length}`);
  for (const [name, m] of Object.entries(summary.bases)) {
    console.log(
      `${name.padEnd(12)} n=${m.n} any@5=${pct(m['recall_any@5'])} any@10=${pct(m['recall_any@10'])} strict@5=${pct(m['recall_all@5'])} strict@10=${pct(m['recall_all@10'])} coverage@5=${pct(m['coverage@5'])} miss@50=${m['miss@50']}`,
    );
  }
  for (const [type, m] of Object.entries(summary.by_type)) {
    console.log(`  ${type.padEnd(24)} n=${m.n} any@5=${pct(m['recall_any@5'])} strict@5=${pct(m['recall_all@5'])}`);
  }
}

main()
  .then((code) => {
    process.exitCode = code;
  })
  .catch((error: unknown) => {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  });
