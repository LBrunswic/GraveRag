# Business Case (PRINCE2)

> Continued business justification (GOAL §2). Re-checked every EVALUATE phase: if the justification no
> longer holds, that is a deviation flag for PLAN. Derived 2026-06-25 from `charter/intent.md` + README.

## Reasons
Tabular data mixing text, dates, and numbers (spreadsheets) is the dominant format on a trading floor,
yet general RAG systems retrieve over prose, not heterogeneous tables. TabICLv2 (arXiv 2602.11139) is a
strong open tabular foundation model whose row representations are unexploited for retrieval. This
project proves, **fully locally/offline**, that a hybrid tabular RAG — structured filters + local text
embeddings, with the TabICL row-embedding channel as an ablatable add-on — can power trustworthy
free-text search over financial/legal spreadsheets, with every claim evidenced.

## Expected benefits (measurable)
| Benefit | Measure | Baseline | Target | Actual |
|---|---|---|---|---|
| Reproduce the paper's edge | avg rank on a subset | sklearn defaults | ≤ 1.2 | **1.125 (7/8)** |
| Retrieval precision | canonical-query P@10 | n/a | ≥ 0.9 | **1.0** |
| Grounded chatbot quality | combined QA reward (n=150) | — | improving | **0.651 → 0.698 agentic** |
| Locality | external network calls in serving | — | 0 | **0 (offline verified)** |
| Trustworthiness | un-evidenced load-bearing claims | — | 0 | **audit-corrected; S16 in progress** |

## Scope
- **In scope:** released-weights benchmark reproduction; a small from-scratch TabICLv2 model + serving;
  a real test-only spread + size-scaling benchmark (zero-shot); the hybrid tabular RAG; a synthetic
  trading-floor corpus + small real sample; the `make`-built offline web demo; MLflow-on-node1;
  `/retrieve` + `/chat` APIs; the agentic QA-reward benchmark; the LaTeX report; the QA-dataset audit.
- **Out of scope:** full SOTA-matching v2 pretraining (infeasible on the hardware; v2 pretrain code
  unreleased); any training on the laptop; cloud/external services; server-side aggregate answers.

## Options considered
- **Do nothing** — no evidence that tabular foundation embeddings help retrieval; the trading-floor
  search use-case stays unaddressed.
- **Chosen approach** — hybrid RAG with text embeddings as the cross-table-comparable core and the
  TabICL channel as an A/B-measured add-on; fully local. Lets the TabICL value be *measured*, not assumed.
- **Alternatives (rejected)** — TabICL-embeddings-only retrieval (vectors are not cross-table
  comparable); a cloud LLM/vector service (breaks the offline/locality requirement).

## Success criteria
A clean offline `make` that builds the index and serves a localhost page answering free-text queries over
the spreadsheet corpus with cited provenance; the benchmark, RAG-eval, and QA-reward claims each carry
evidence (MLflow runs, artifacts) and honest caveats; the implementation report compiles. Mirrors the
intent's "what good means".

## Major risks (summary — full register in registers/risk.md)
- Unofficial TabICL embedding hook (private API) → pin version, isolate behind an adapter, keep ablatable.
- Our trained model < released weights → framed explicitly as a method demo, not a SOTA claim.
- Local-LLM query parsing on the critical path → regex-first with soft-filter/LLM fallback.
- Tiny-scale size study → report as a method demo; compute-match points; carry CIs/significance.

## Justification verdict (updated each EVALUATE)
2026-06-25: **JUSTIFIED** — all 10 intent objectives delivered with evidence; the open work is a
trustworthiness audit (S16) + the 2026-06-24 remediation backlog, both of which *strengthen* the
justification rather than threaten it.
