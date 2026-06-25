# Risk register (PRINCE2)

> Threats to the objectives. Reviewed each EVALUATE; new risks raised by agents during EXECUTE.
> Probability/Impact: L/M/H. Response: avoid | reduce | transfer | accept | exploit.
> Seeded 2026-06-25 from the legacy plan.md "Risks" section.

| ID | Date | Risk | Prob | Impact | Response | Owner | Status |
|---|---|---|---|---|---|---|---|
| R1 | 2026-06-25 | Unofficial TabICL embedding hook (private `_model` API) may break on version bump | M | M | reduce: pin `tabicl` version, isolate behind `tabicl_adapter.py`, keep ablatable | tabicl-expert | open |
| R2 | 2026-06-25 | Our trained model is weaker than released weights | H | L | accept: framed explicitly as a method demo, not a SOTA claim | tabicl-expert | open |
| R3 | 2026-06-25 | Local-LLM query parsing on the critical path is slow/over-extracts | M | M | reduce: regex-first; LLM only when regex finds nothing; pinned allowed fields | chat-agent-expert | open |
| R4 | 2026-06-25 | Tiny-scale size→accuracy trend may be weak/noisy far below SOTA scale | M | M | reduce: compute-match points; report with CIs/significance; honest framing | evaluation-expert | open |
| R5 | 2026-06-25 | laptop↔node1 sync drift | M | M | reduce: single repo checkout is source of truth; checkpoints/results copied back | mlops-serving-expert | open |
| R6 | 2026-06-25 | MLflow 2.x pin caps pandas/pyarrow/protobuf | L | M | accept: re-verify the RAG+serve stack after any bump | mlops-serving-expert | open |
| R7 | 2026-06-25 | env parity laptop↔node1 is incidental, not pinned | M | M | reduce: add lockfile before any node1 rebuild (lockfile shipped; wheelhouse deferred) | mlops-serving-expert | open |
| R8 | 2026-06-25 | zero-shot eval could silently leak a gradient step | L | H | reduce: assert no-grad (`weights_unchanged` on all runs) | evaluation-expert | closed |
