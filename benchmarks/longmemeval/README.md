# LongMemEval-S retrieval benchmark

`scripts/longmemeval.ts` evaluates r-memory retrieval on the public
LongMemEval-S dataset (500 questions), mirroring the published
session-as-one-memory methodology used by comparable systems:

- Each haystack session becomes **one memory** (turns joined as
  `role: content` lines), tagged `longmemeval`, with the session id in
  metadata. A fresh store is used per question.
- Recall uses the default **fusion** strategy (vector x1.7 + hybrid
  RRF) at limit 50, with salience/recency boosts disabled and privacy
  off, so the ranking is the pure fusion ranking. Zero LLM calls.
- Metrics are computed from ranked session ids vs `answer_session_ids`:
  `recall_any@k` (at least one gold in top-k), strict `recall_all@k`
  (all gold in top-k), `coverage@k` (fraction of gold found), and
  `miss@50` (questions with no gold in top-50), reported at k=5/10 on
  the full, answerable (470), and abstention (30) bases, plus a
  per-question-type breakdown.

## Run it

```bash
bun run eval:longmemeval -- --download --limit 10
bun run eval:longmemeval -- --data benchmarks/longmemeval/data/longmemeval_s_cleaned.json --offset 100 --limit 50 --resume
bun run eval:longmemeval -- --score-only --results benchmarks/longmemeval/results/retrieval_results.jsonl
```

Options: `--strategy`, `--granularity turn` (turn-level ablation,
deduplicated back to sessions), `--turn-limit`, `--num-shards` /
`--shard-index` (strided subsets for parallel runs), `--provider fake`
(plumbing smoke only — hash embeddings, no quality signal).
`--offset`/`--limit` slice the dataset first, then sharding strides.

Dataset: `xiaowu0162/longmemeval-cleaned` on Hugging Face
(`longmemeval_s_cleaned.json`, ~277 MB, downloaded to
`benchmarks/longmemeval/data/`, git-ignored). Raw per-question output
is appended to `retrieval_results.jsonl` immediately, so interrupted
runs resume with `--resume`. `summary.json` is recomputed from the raw
lines on every run; `--score-only` recomputes it without an embedder.

## Results

Pilot runs and full runs land in `results/<run-name>/` with committed
raw output. Numbers here are for the exact subset in each run's
`summary.json` config — subset pilots are not comparable to full-500
figures.

**Pilot (offset 0, limit 5, session granularity, fusion, local
EmbeddingGemma Q4, 2026-12-12)** — `results/pilot-5/`:

| Basis | n | recall_any@5 | recall_any@10 | strict@5 | strict@10 | coverage@5 | miss@50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full (subset) | 5 | 80.0% | 100.0% | 80.0% | 100.0% | 80.0% | 0 |

All five pilot questions are `single-session-user` (the dataset's
first slice). ~200 s/question serial on this machine (long-session
embedding dominates).

**Pilot 2 (offset 250, limit 5)** — `results/pilot-250/`, all
`temporal-reasoning`: recall_any@5 80.0%, recall_any@10 80.0%,
strict@5 60.0%, coverage@5 76.7%, miss@50 0.

**Combined pilots (n=10, rescored from raw with `--score-only`)**:
recall_any@5 80.0%, recall_any@10 90.0%, strict@5 70.0%,
strict@10 80.0%, coverage@5 78.3%, miss@50 0. These are subset
pilots (10 of 500), not full-500 figures.
