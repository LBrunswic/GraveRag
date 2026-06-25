# Plan — the living plan (TabCL)

> Two altitudes: **(A) long-running objectives** (the trajectory toward intent) and **(B) current-stage
> detail** (the granular next-phase work). PLAN updates BOTH. Status: `[ ]` todo · `[~]` in progress ·
> `[x]` done (verification passed) · `[!]` blocked. Never `[x]` unless the gate actually passed.
> (PRINCE2 Plans theme; manage-by-stages — each cadence iteration is one stage.)
>
> **Migrated 2026-06-25** from `.claude/skills/project-manager/plan.md` (the S0–S16 sprint roadmap).
> The full sprint prose, the complete changelog, and the **2026-06-24 full audit** remain in that source
> file until the old project-scoped skill is retired; the completed sprints are compressed below to
> one objective+gate line each (history preserved, not dropped).

## A. Long-running objectives

The intent (charter/intent.md) names Phase 1 (PoC + product) and Phase 2 (chatbot API · QA-reward
benchmark · report). These objectives realize it; gates are the verification bar.

- **O1 — Reproduce TabICLv2 published benchmarks with released weights** `[x]` — *gate:* reproduced-vs-paper table on a compute-feasible subset (avg-rank ≤ 1.2). **MET** (avg rank 1.125, won 7/8; `tabicl_repro/`).
- **O2 — Train our own small TabICLv2-family model and serve it** `[x]` — *gate:* trained checkpoint + `/predict`; accuracy scales with model size. **MET** (0.54M→20.76M sweep; +0.213 smallest→largest, strictly monotone within the sweep recipe after the 2026-06-24 retrain).
- **O3 — Real, test-only accuracy-spread + size-scaling benchmark (zero-shot)** `[x]` — *gate:* MLflow-tracked per-dataset & per-class spread + accuracy-vs-params curve, **zero finetuning** asserted. **MET** (36-dataset CC18 suite; released mean 0.869; `weights_unchanged` on all runs).
- **O4 — Hybrid tabular RAG core** `[x]` — *gate:* clean `make` builds the index + serves; canonical query P@10 verified; TabICL channel ablatable. **MET** (7,492 rows; structured prefilters dominate; **TabICL channel: no detectable lift → OFF by default, ablation-only**).
- **O5 — Financial/legal demo corpus (synthetic primary + real sample)** `[x]` — *gate:* corpus generated, IDs 100% valid, desk↔instrument consistent, canon contract intact. **MET** (desk↔instrument 17.6%→100%; CDS/FRN economics fixed; SYNONYMS contract preserved).
- **O6 — End-to-end product: `make` + localhost web demo, fully offline** `[x]` — *gate:* offline `make serve`; localhost free-text search returns rows with provenance. **MET** (`HF_HUB_OFFLINE=1` verified end-to-end).
- **O7 — Experiment tracking: MLflow on node1** `[x]` — *gate:* a tracked run (params + metric curve + artifact) visible via the SSH tunnel from the laptop. **MET** (`make mlflow`; single local tracking system).
- **O8 — Grounded chatbot + RAG-fetch APIs (`/retrieve`, `/chat`)** `[x]` — *gate:* typed answers with resolving `citations[].row_uid`; Ollama-down → HTTP 200 `insufficient_context`. **MET** (citation contract enforced; never 500).
- **O9 — Agentic QA dataset + programmatic reward + single-pass-vs-agentic benchmark** `[x]` — *gate:* audited `dataset.jsonl` (gold sources resolve), `pytest` green, MLflow reward runs (answer + source-F1). **MET** (150 items; combined reward single-pass 0.651 → agentic 0.698).
- **O10 — LaTeX implementation report (two passes)** `[x]` — *gate:* `pdflatex` clean; architecture / table-representation / data-symmetry + figures render. **MET** (29 pp).
- **O11 — Trustworthiness: every load-bearing claim audited and honestly stated** `[~]` — *gate:* no un-evidenced headline; the QA dataset audited non-circularly; defects diagnosed with a gated remediation recommendation. **IN PROGRESS** — the 2026-06-24 full audit applied its corrections; the **current stage (S16)** is the non-circular QA-dataset quality audit. This objective embodies the `honesty-stance` vertex (a failing check = not done).

## B. Current stage (the next phase's granular plan)

**Stage S16 — QA dataset quality review (diagnostic, read-only)** · lead agent(s): chat-agent-expert, evaluation-expert, finance-data-expert

User-directed (2026-06-25). A full **independent** audit of `eval/qa/dataset.jsonl` answering: (1) well-formed
questions? (2) accurate answers? (3) several sources per answer? (4) consistent answers? — non-circular,
because the prior "0/150 mismatch" check re-derives gold from the same canonicalized records.
**Diagnose-only this pass — do NOT mutate `dataset.jsonl`** (remediation is a separate, gated follow-up).

- [~] **S16.1 — Well-formed** — `eval/qa/review/s16_1_*` — *acceptance:* LLM-judge (node1) grammaticality / single-interpretation / answerability / no answer-leakage + rephrase-vs-template constraint diff + programmatic checks.
- [~] **S16.2 — Accurate (independent)** — `eval/qa/review/s16_2_accurate.json` — *acceptance:* resolve each `gold_source_uid` → raw `.xlsx` cell (bypassing canonicalization), compare to gold with type/unit-aware tolerance. Non-circular.
- [~] **S16.3 — Several sources** — *acceptance:* cross-corpus probe over cross-ref keys (trade_id/instrument_id/counterparty) quantifying answer redundancy/corroboration.
- [~] **S16.4 — Consistent** — `eval/qa/review/s16_4_consistent.json` — *acceptance:* within-item gold⟷source re-verify + cross-source agreement + cross-item entity-conflict + format consistency.

**Verification gate (S16):** findings report `eval/qa/review/{REVIEW.md,review.json}` with per-dimension
defect counts + flagged examples + a severity-ranked remediation recommendation. Read-only (no
`dataset.jsonl` edits). Heavy LLM judging on node1.

## Deviations carried in (from the 2026-06-24 audit — remediation backlog, ⏳)

- **Weighted-RRF α** was retracted (never implemented/measured) → to claim it, implement weighted fusion + sweep config + result artifact, or leave dropped. *(owner: tabular-rag-expert; vertex `rag`)*
- **S9 significance/CD-diagram + report prose** still describe the refuted "8.09M dip" → recompute significance on the now-monotone curve and update `report.{md,tex}`. *(owner: tabicl-expert + evaluation-expert; vertices `tabicl-repro`, `eval`)*
- **Ensemble-seed axis** — the "3 seeds" vary only the support/query split → add an ensemble `random_state` axis so CIs don't understate variance. *(owner: evaluation-expert; vertex `rag-eval`)*
- **RAG-eval circularity** — GT built from the same canonicalization the prefilter uses → add ranking-discriminating queries (paraphrases, distractors, filter-unsatisfiable-but-relevant). *(owner: tabular-rag-expert; vertex `rag-eval`)*
- **Offline wheelhouse + node1 env rebuild** from `requirements.lock.txt` (deferred by design; do when airgapping). *(owner: mlops-serving-expert; vertices `mlops`, `conda-env`)*
- **Doc/KB staleness** — refresh stale counts/numbers in `data/MANIFEST.md`, `eval/results/run.log`, and several agent KBs (authoritative: filter-collapse P@5 0.920→0.473; TabICL iv−iii P@10 −0.033). *(owners: respective vertex owners)*

## Completed objectives (S0–S15 — compressed; full prose in the legacy plan.md)

- **S0 Bootstrap** `[x]` — env `tabcl` (py3.11, torch 2.12, tabicl 2.1.1) + repos + experts seeded; toy predict acc 0.965 on CUDA.
- **S1 Reproduce benchmarks** `[x]` — avg rank 1.125, won 7/8 (subset, single split — direction confirmed).
- **S2 Train + serve** `[x]` — ~2.57M-param model trained on node1; `/predict` wired.
- **S3 Demo corpus** `[x]` — 22 workbooks / 34 sheets / ~4,910 rows; IDs 100% valid.
- **S4 RAG core** `[x]` — full hybrid RAG; indexed 7,486 rows; canonical query P@10 = 10/10.
- **S5 RAG eval & ablation** `[x]` — TabICL channel **no detectable lift** (OFF by default); prefilters dominate precision.
- **S6 Product (`make` + web)** `[x]` — FastAPI + web demo; verified fully offline.
- **S7 MLflow on node1** `[x]` — local tracking server via SSH tunnel; `step-3000` back-filled.
- **S8 Real held-out spread benchmark** `[x]` — 36 CC18 datasets, per-class spread, zero finetuning (216 runs).
- **S9 Model-size scaling** `[x]` — accuracy scales with size (+0.213, monotone within the sweep recipe post-retrain).
- **S10 Eval rigor + honesty pass** `[x]` — significance/CIs (Friedman + Wilcoxon-Holm + bootstrap); suite relicensed/study-99-asserted.
- **S11 Product hardening** `[x]` — double-parse + tenor fixes; `/search` NaN→null 500 fix; corpus realism 100%; a11y pass (one residual: offline wheelhouse deferred).
- **S12 Chatbot + RAG-fetch APIs** `[x]` — `/retrieve` + `/chat` typed + cited; Ollama-down → 200.
- **S13 Agentic QA dataset + reward** `[x]` — 150 items, gold computed from corpus; `answer_text`-required fix (reward 0.550→0.681); pytest 13/13.
- **S14 LaTeX report** `[x]` — engineering report → 27-page PDF (architecture / table-rep / data-symmetry + figures).
- **S15 Agentic harness + single-pass-vs-iterative** `[x]` — source extracts on all 150; agentic ≤3 rounds; combined 0.651→0.698; PDF 29 pp.

## Changelog

- **2026-06-25** — Plan migrated into `.pm/charter/plan.md` (project-manager instantiation). S0–S15 → completed objectives O1–O10 with gates; S16 → current stage; 2026-06-24 audit ⏳ items → deviations carried in. Trustworthiness elevated to a first-class objective (O11). No project code changed.
