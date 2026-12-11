# LoCoMo retrieval benchmark (evidence recall)

`scripts/locomo.ts` measures the judge-free part of LoCoMo: each
conversation's turns are ingested as memories (turn-level, explicit
`dia_id`s), then every QA question is recalled at limit 50 with the
default fusion strategy (boosts disabled, privacy off). Gold evidence
is `qa[].evidence` (dia ids). Metrics mirror the LongMemEval harness:
`recall_any@k`, strict `recall_all@k`, `coverage@k`, `miss@50`,
overall excluding empty-gold questions, plus a per-category breakdown
(1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial).

End-to-end QA accuracy depends on the answering model and judge and
is intentionally not reported here.

```bash
bun run eval:locomo -- --download --limit 2
bun run eval:locomo -- --data benchmarks/locomo/data/locomo10.json --resume
bun run eval:locomo -- --score-only --results benchmarks/locomo/results/retrieval_results.jsonl
```

Dataset: `snap-research/locomo` (`data/locomo10.json`, ~2.8 MB,
downloaded to `benchmarks/locomo/data/`, git-ignored). Raw output is
appended per question to `results/retrieval_results.jsonl`;
`summary.json` is recomputed from raw on every run. `--provider fake`
is a plumbing smoke only (hash embeddings, no quality signal).
`RMEM_ONNX_THREADS` caps ONNX threads for parallel shard runs.

## Pilot results

**Pilot (2 conversations, 302 scored QA, local EmbeddingGemma Q4,
2026-12-12)** — `results/pilot-2/`:

| Set | n | recall_any@5 | strict@5 | coverage@5 |
|---|---:|---:|---:|---:|
| Overall | 302 | 57.9% | 49.7% | 53.7% |
| Cat 1 multi-hop | 43 | 48.8% | 4.7% | 26.3% |
| Cat 2 temporal | 63 | 79.4% | 79.4% | 79.4% |
| Cat 3 open-domain | 11 | 36.4% | 27.3% | 31.8% |
| Cat 4 single-hop | 114 | 61.4% | 57.9% | 59.6% |
| Cat 5 adversarial | 71 | 42.3% | 40.8% | 41.5% |

miss@50 = 34. Subset pilot (2 of 10 conversations), not a full
LoCoMo figure. Multi-hop questions need several evidence turns at
once, which is where coverage is lost first.
