# QA Report — cadence EVALUATE (2026-06-25, sprint → stage S18) · heartbeat 3110f5b

## PROGRAMMATIC
- **Unit/integration tests:** `pytest eval/qa/tests/` → **24 passed / 0 failed** (test_reward 18, test_refusal 5 incl. unanswerable→0, +1).
- **Backends / resources (read-only probes):**
  - Ollama (node1 `localhost:11434`): **UP** — `llama3:latest`, `llama3.2:3b`, `qwen2.5:1.5b/7b/32b`, `gemma2:9b`, `deepseek-r1:32b`.
  - conda env `tabcl` (node1): **OK** — torch 2.12.1+cu130, CUDA available.
  - node1 LanceDB index: **9,953 rows**; corpus_hash `321f6e7cce6b9303`.
  - node1 model server (`:8000`): 200; MLflow (`:5000`): up.
- **Verdict:** programmatic = clean.

## SEMANTIC (edge audit — 3 auditors, 9 edges / 11 checks)
| edge | check | status | crit | deviation |
|---|---|---|---|---|
| E1 | rag→intent realized, no orphan | CONSISTENT | 2 | none |
| E2 | serve→rag dependency | CONSISTENT | 2 | none (cosmetic: serve opens LanceDB directly for row count) |
| E3 | web→serve only | CONSISTENT | 2 | none (feature gap: web UI uses only `/search`, not `/chat`) |
| E4 | citations ⊆ retrieved (single-pass) | CONSISTENT | 8 | none — clamp+resolve, fabrication impossible |
| E4 | citations ⊆ retrieved (agentic) | CONSISTENT | 6 | none — renumber in lockstep |
| E5 | canon 12-family, 0 unmapped | CONSISTENT | 7 | none — **0 `x_` across all 12 families** |
| E5 | EDGAR `x_cik`/`x_segments` | AMBIGUOUS | 2 | drift — 2 *intentional* extension fields (captured, not dropped) |
| E6 | repro-benchmark ↔ tabicl_repro code | CONSISTENT | 2 | none — avg-rank 1.125 ≤ 1.2 |
| E7 | repro-benchmark runs on node1-gpu | **INCONSISTENT** | 5 | **drift** — runs locally on laptop (~47s/16GB) |
| E8 | qa-reward-eval invokes Ollama | CONSISTENT | 2 | none — 149/150 real grounded answers |
| E9 | serve stays offline (localhost) | CONSISTENT | 6 | drift — env-overridable `OLLAMA_HOST` (default loopback) |

- **Tally:** consistent=9, inconsistent=1, ambiguous=1; **deep=0**; max-crit on an open item = 5 (E7).
- **Deviation flags → PLAN (all drift, none deep):**
  1. **E7 mis-bound** → retarget E7 to `laptop-gpu`; add a node1-bound spread/size-scaling experiment vertex. Ontology edit → maintenance (change C12 / issue I7).
  2. **E5 wording** → bless the intentional `x_` EDGAR extension namespace (or canonicalize cik/segments). Low priority.
  3. **E9 hardening** → optionally assert `OLLAMA_HOST` is loopback in the offline serve path. Low priority.

## Business-justification re-check
Intent (SOTA local/offline tabular RAG on TabICLv2, make-built demo) remains fully justified; Phase 1 (O1–O8,O10) MET, Phase 2/3 active. No objective obsolete; no deep deviation challenges the business case. **justified = yes.**
