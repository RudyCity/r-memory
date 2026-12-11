# r-rewrite

**Force bigger, measurably better changes instead of timid incremental patches.**

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green?style=flat-square"></a>
  <img alt="Skill version 3.11.0" src="https://img.shields.io/badge/skill-v3.11.0-blue?style=flat-square">
  <img alt="Format: Agent Skill (SKILL.md)" src="https://img.shields.io/badge/format-Agent%20Skill-lightgrey?style=flat-square">
  <img alt="30 graded eval iterations" src="https://img.shields.io/badge/eval_iterations-30-orange?style=flat-square">
</p>

`r-rewrite` is an [Agent Skill](https://agentskills.io) that breaks the default coding-agent habit of producing the smallest diff that compiles. When the root cause is structural — duplicated implementations, god-modules, legacy paths kept alive by inertia, the same bug recurring because the design invites it — the skill forbids another patch, forces a clean-slate replacement, and then demands quantitative proof that the replacement is better.

> **Patch the bug when the design is right. Rewrite when the design is the bug. Prove better or roll back.**

## Install

Copy this repository's contents into your agent's skills directory (the folder name must be `r-rewrite`):

```bash
# SuperAgent / project skills
git clone https://github.com/RudyCity/r-rewrite.git .agents/skills/r-rewrite

# or user-level skills directory (example)
git clone https://github.com/RudyCity/r-rewrite.git ~/.agents/skills/r-rewrite
```

Then invoke it by describing a rewrite-scale task ("rewrite this from scratch", "rombak total", "replace this subsystem properly, don't patch it") or load `SKILL.md` directly. No build step — the skill is `SKILL.md` plus bundled references and one PowerShell helper.

## What it does

**8 Laws of Forced Betterment** (full text in [`SKILL.md`](SKILL.md)):

| # | Law | Core rule |
|:-:|:---|:---|
| 1 | Ban patch mentality | Structure is the root cause → replace, don't wrap |
| 2 | Baseline before "better" | No metric captured = no improvement claim |
| 3 | First principles | Re-derive from requirements, not the old code shape |
| 4 | Delete before add | Net-negative default; survivors justify themselves |
| 5 | One implementation | No permanent dual paths, shims, or adapter-forever |
| 6 | Contract is sacred | External behavior locked by characterization tests; internals free |
| 7 | Prove it or revert it | Before/after table wins — or the rewrite rolls back |
| 8 | Finish the replacement | All callers migrated, old code deleted, docs updated |

**Rewrite-Justification Gate** — rewrites must be *earned* by structural evidence. Localized bugfixes, working well-tested code, and taste-driven overhauls are explicitly rejected with stated reasoning (and a surgical alternative). Force applies inside user-authorized scope only.

**Workflow (6 phases):** Baseline Capture → Characterization Lock → Clean-Slate Design (Kill List, quantified targets, migration strategy + blast-radius dial) → Build → Parity + Improvement Proof (including a second-pass simplification) → Cutover & Deletion.

**Modes:** Full rewrite · Component rewrite · Rewrite audit (judgment without code changes) · Rewrite rejected (with gate reasoning).

**Bundled resources:**

| Path | Contents |
|:---|:---|
| [`SKILL.md`](SKILL.md) | Doctrine, laws, gate, workflow, modes, completion checklist, measured-value evidence (§11) |
| [`references/rewrite-playbook.md`](references/rewrite-playbook.md) | Copy-paste templates (baseline sheet, Kill List, targets, proof table), metric catalog, concurrency evidence rule (≥5 runs, report minimum), dead-reference sweep commands, multi-session handoff template |
| [`references/strategy-matrix.md`](references/strategy-matrix.md) | Migration strategy selection (Parallel Build / Strangler / Vacuum / Big-Bang), blast-radius dial, failure-mode playbook F1–F5 |
| [`references/worked-example.md`](references/worked-example.md) | Miniature end-to-end run: three date formatters → one |
| [`scripts/baseline.ps1`](scripts/baseline.ps1) | Deterministic before/after metric capture (files, LOC, largest files, duplicate-basename signal) — Windows PowerShell 5.1+ / pwsh |
| [`evals/`](evals/) | Trigger prompts with gradeable assertions, 8 runnable fixtures, and 14 graded iteration reports |

## Evidence, honestly stated

This skill was developed across **14 graded iterations** (`evals/iteration-*-results.md`): prompt-level audits, weak-model vs strong-model (Muse Ember) baselines, and executable fixtures escalating from a single duplicated formatter (Dial 1) through a subsystem (Dial 2), a cross-cutting storage layer (Dial 3), real-fs persistence with restart semantics, multi-process concurrency races (store corruption → 90/90 survivors), HTTP multi-client contention (15/72 → 72/72), clock-skew + dropped-heal partitions, and a 3-session multi-day handoff chain.

The measured conclusion, recorded in `SKILL.md` §11: the skill's value is **variance reduction**. Strong baselines sometimes match its outcomes unaided; weak baselines reliably stop at permanent adapters with thin artifacts. `r-rewrite` makes the complete outcome — named gate, Kill List, characterization lock, quantified targets, proof table, deletion — the reproducible floor for every agent, model, and session. Remaining untested limits are stated there too (true multi-machine partitions, multi-day wall-clock, production dependency graphs).

## Requirements

- An Agent-Skills-compatible harness (SKILL.md discovery) or manual loading of `SKILL.md`
- `scripts/baseline.ps1` needs PowerShell 5.1+ (Windows) or pwsh; everything else is plain Markdown
- Fixture harnesses under `evals/` need Node.js 20+

## License

MIT — see [LICENSE](LICENSE). Developed by [RudyCity](https://github.com/RudyCity).

Original home: the skills library of [SuperAgent](https://github.com/RudyCity/superagent).
