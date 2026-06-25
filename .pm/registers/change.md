# Change register (PRINCE2)

> Requests to change a baseline (intent/plan/ontology). The intent log is the append-only change
> baseline for *intent*; this register tracks change requests against the plan and ontology and their
> disposition. A PLAN disturbance that alters the long-running objectives is logged here.

| ID | Date | Change requested | Affects | Decision | Decided by | Status |
|---|---|---|---|---|---|---|
| C1 | 2026-06-25 | Instantiate the project-manager `.pm/` governance layer onto TabCL (additive; migrates the existing agent family + plan) | plan, ontology | approved | migration (MIGRATION-TabCL.md) | applied |
| C2 | 2026-06-25 | Elevate trustworthiness/honesty to a first-class long-running objective (O11), absorbing the 2026-06-24 audit corrections | plan | approved | PLAN (migration) | applied |
| C3 | 2026-06-25 | Re-open O9: add an agentic QA-mining path (`eval/qa/mine.py`) + 5 real-data QA sets (485 items); O5 extended to 12 corpus families | plan | approved | PLAN | applied |
| C4 | 2026-06-25 | Select stage **S18** — evaluate the agentic-mined QA datasets (honest real-data baseline, bold); renumbered to avoid the in-flight tiered S17 | plan | approved | PLAN | applied |
| C5 | 2026-06-25 | Govern the 5 new `data/<family>/` dirs under a data-curation vertex (test-only/never-train contract) + extend canon-check to all 12 families | ontology | deferred → maintenance | PLAN | open |
| C6 | 2026-06-25 | Extend O9 — scale the 5 mined QA sets to a 200-floor/300-stretch band (more items, same method) | plan | approved | PLAN (run 2) | applied |
| C7 | 2026-06-25 | New O13 — local chat-LLM answerer panel on the QA datasets (stage S19); paired stats + extraction-bias audit; exclude reasoning models | plan | approved | PLAN (run 2) | applied |
| C8 | 2026-06-25 | New O12 — TabICL size×checkpoint effect on the RAG retrieval channel (stage S20), **reframed** to channel-isolated LLM-free retrieval lift on a key-free query set, O4 null pre-registered; requires `tabicl_adapter` model_path/dim/B4 prereqs | plan | approved (reframed from user wording per owner review) | PLAN (run 2) | applied |
| C9 | 2026-06-25 | Update the `qa-reward-eval` vertex description ("150-item" → scaled multi-dataset agentic-mined panel) | ontology | deferred → maintenance | PLAN (run 2) | open |
| C10 | 2026-06-25 | New O14 — Hyper-Connections (multi-threaded orthogonal residual) in TabICL, capacity-per-FLOP; from-scratch, embedding-width-unchanged (zero RAG change); parallel HC-P1..P4 track gated by a CPU spectrum pre-screen | plan | approved | PLAN (run 3) | applied |
| C11 | 2026-06-25 | Declare `resnet-spectrum` (vendor/path-pin, numpy/scipy only) in conda-env + offline bundle; institute a single node1-GPU serialization lock across S19/S20/HC-P3 (one GPU, never concurrent train-loops) | conda-env, offline-scope, mlops | approved → execute in HC-P1/P3 | PLAN (run 3) | open |
| C12 | 2026-06-25 | **EVALUATE finding (E7 INCONSISTENT, crit 5):** `repro-benchmark→node1-gpu` edge is mis-bound — `make reproduce` runs locally on the laptop (~47s/16GB) by design. Retarget E7 → `laptop-gpu`; add a `spread-benchmark`/`size-scaling` experiment vertex bound to `node1-gpu` (the actual heavy node1 dispatch). | ontology | deferred → maintenance | PLAN (cadence/sprint) | open |
