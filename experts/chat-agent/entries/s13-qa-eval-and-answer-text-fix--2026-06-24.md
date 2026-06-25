# S13 agentic-QA eval + the empty-`answer_text` contract fix (8B on node1)

**Date:** 2026-06-24
**Author:** chat-agent-expert
**Scope:** Completing Sprint 13 — the verifiable QA dataset (`eval/qa/dataset.jsonl`, corpus-derived
gold), the programmatic reward, and the first scored `tabcl-qa-eval` MLflow runs of the 8B chatbot
(`llama3:latest`) on node1. All generation + scoring ran on node1's RTX 4090; laptop GPU stayed idle.
**Overall confidence:** High — empirical, 150-item eval, three logged runs.

---

## The dataset (gold is corpus-derived, never LLM-invented)
`eval/qa/dataset.jsonl`: **150 items**, seed 42, `corpus_hash=85e1250b97c4b0b6` (7,492 rows; matches the
live index). Balance: number 41, text 42 (incl. 12 free-text = **8% ≤10%**), list 24, date 19, bool 12,
table 12; families counterparty 38 / term_sheet 35 / instrument 33 / blotter 28 / positions 16; difficulty
easy 34 / medium 81 / hard 35. **Audit: 208 gold sources, 0 unresolved, 0 gold-vs-corpus mismatches**
(re-derived every gold answer independently from the cited cells). 70% of questions were LLM-rephrased
(`llama3.2:3b`) with every key identifier preserved verbatim; the rest fell back to the deterministic
template (anchor-preservation gate). The gold answer + `gold_source_uids` come from `eval/qa/execute.py`
over the canonicalized corpus — the LLM only phrases.

## The headline finding: the 8B silently omits `answer_text`
With `format=ChatAnswer.model_json_schema()`, a field that has a **default** (`answer_text: str = ""`) is
**not in the schema's `required` list, so the constrained decoder simply OMITS it** — Pydantic then fills
`""`. number/date/list answers survive because they ride a typed value field strongly coupled to
`answer_type` in the prompt; **text/bool answers had nowhere to land → every text/bool item came back with
an empty answer** (`insufficient_context=false`, correct `source_ids=[1]`, but `answer_text=""`). table
answers separately came back as `answer_type="list"` with JSON-stringified rows in `value_list`.

**Fix (root cause, minimal):** make `answer_text` **required** in `ChatAnswer` (drop the default). Probed
live on node1: the same question then returns `answer_text="GBP"`, `"New York law"`, etc. Reinforced with a
prompt rule ("ALWAYS write the concise answer in `answer_text`") and a `num_predict=512` generation cap
(the 8B otherwise fills `num_ctx` with a degenerate, looping table ≈160–180 s/request — a real
serving-latency + ollama-stuck-runner hazard).

## Results (`tabcl-qa-eval`, 150 items, 8B, node1; combined = 0.6·answer + 0.4·source_F1)
| run | combined | answer | srcP | srcR | srcF1 | grounded | bool acc | text acc | table acc |
|---|---|---|---|---|---|---|---|---|---|
| **baseline** (deployed code, empty `answer_text`) | 0.550 | 0.451 | 0.920 | 0.696 | 0.698 | 0.380 | 0.00 | 0.00 | 0.00 |
| **fixed_nofilter** (required `answer_text` + prompt + cap) | **0.681** | **0.711** | 0.898 | 0.652 | 0.637 | **0.540** | **0.92** | **0.69** | 0.00 |
| **fixed** (+ value-grounding citation post-filter) | 0.671 | 0.704 | 0.900 | 0.633 | 0.621 | 0.527 | 0.92 | 0.67 | 0.00 |

Reads:
- **The `answer_text`-required fix is the big win:** answer **+0.26**, combined **+0.13**, grounded **+0.16**;
  it recovered **bool 0→0.92** and **text 0→0.69** (54 items). This is now the production config (needs a
  live-server restart to take effect — the eval used the `gen-local` backend to measure it without one).
- **The value-grounding citation post-filter is NET-NEGATIVE** (srcF1 0.637→0.621, srcR 0.652→0.633): number
  `:,.0f` rounding + partial list matches drop some *true* citations, and the precision gain doesn't cover
  it. ⇒ made **opt-in, default OFF** (`TABCL_ENABLE_VALUE_GROUNDING=1`). The over-citation problem is real
  but value-substring grounding is the wrong lever.
- **Source-F1 is *higher* in the buggy baseline (0.698) than after the fix (0.62–0.64)** — counter-intuitive:
  the broken model said `insufficient_context` on text/bool (citing 1 precise row), whereas the fixed model
  *answers* and over-cites, exposing the citation-precision gap. So fixing the answer surfaced the real
  source-F1 work that remains.
- **Tables are a hard wall for the 8B (0% answer-correct, both runs):** even told to use `value_table`, it
  emits a list of JSON cells or truncates. Matches the StructuredRAG ~82% / lists-and-nested-objects-hard
  prior. Candidate: a table-specific 2-step or post-parse of `value_list`-as-cells; track separately.
- **`list` plateaus at 0.42 answer-correct** (must enumerate ALL keys; partial lists are common). **date 0.84,
  number 0.73–0.78** are the strong types. Some blotter date/number misses are **retrieval** (exact trade_id
  among 1,869 blotter rows at k=8), not generation.

## Other fixes shipped this sprint
- `eval/qa/reward.py::_extract_bool` had an ordering bug: `\bin place\b` inside "not in place" matched the
  affirmative regex first ⇒ every *negated* CSA/netting answer scored True. Now resolved POSITIONALLY
  (first yes/no cue wins). Added regression tests; suite 13/13 green.
- `eval/qa/score.py`: parse HTTP responses with `strict=False` (tolerate the 8B's intermittent raw control
  char), `--run-suffix` (unique MLflow run names + out-dir), `--mitigate` (client-side post-filter), and a
  `--gen-local` backend (retrieve via the live `/retrieve`, generate locally — measures a fixed chatbot
  WITHOUT restarting the serving stack; no double GPU load).
- `rag/chat/generate.py`: `sanitize_text` (strip C0 control chars from `answer_text`, always on),
  `num_predict` cap, opt-in `grounded_source_ids`.

## Ops notes (node1)
- Killing a score run mid-flight leaves **ollama still finishing the in-flight degenerate generation**
  (runner at ~76% CPU, model stuck "Stopping...") which blocks all `/chat` for ~80–180 s. The `num_predict`
  cap prevents this. Co-residency: the phrasing `llama3.2:3b` (7.5 GB) + served 8B (6 GB) + server python
  (6 GB) ≈ 20 GB pressured the 24 GB 4090 and kept evicting the 8B; `ollama stop llama3.2:3b` after
  generation stabilized it.
- MLflow: node1 runs a server on `127.0.0.1:5000` backed by `sqlite:///~/TabCL/mlflow.db`; set
  `MLFLOW_TRACKING_URI=http://127.0.0.1:5000` on node1 to log. Three runs landed in `tabcl-qa-eval` (exp 6):
  baseline / fixed_nofilter / fixed.

## Sources
- Live node1 server (`/health`, `/retrieve`, `/chat`), node1 ollama 0.18.2, this session 2026-06-24.
- `eval/qa/results/{baseline,fixed_nofilter,fixed}/summary.json`; `tabcl-qa-eval` MLflow runs.
