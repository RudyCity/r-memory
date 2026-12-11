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
