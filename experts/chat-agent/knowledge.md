# chat-agent-expert knowledge base

**Scope:** Grounded local-LLM generation over retrieved rows — prompt construction, schema-enforced
structured answers, citation grounding/verification, local chat-model selection (owns `rag/chat/` + the
`ChatAnswer` contract); plus agentic QA-question generation whose gold answers/sources are computed from
the corpus (never hallucinated; the LLM only phrases).

## Summary (what this expert currently knows)
**Grounded chat + citations + Ollama 8B structured output** (entry 2026-06-23):
- **Cite-by-index is mechanical, not trust-based.** Number context rows `[1..N]`; the model's only way to
  reference a source is the bracket integer; we **clamp `source_ids` to `[1..N]` and resolve to `row_uid`**
  by lookup, so fabricated citations are structurally impossible. Empty resolved citations ⇒ prefer
  `insufficient_context=true`.
- **Numeric hallucination is the dominant extraction error in finance** (~4-6% even for strong models; most
  errors are "picked the wrong/adjacent number" or "computed with a hallucinated denominator"). So the
  chatbot must **extract VERBATIM and NEVER compute/aggregate**. `SYS_GROUNDING` order of emphasis:
  only-the-numbered-context → copy numbers/dates/currencies verbatim → never infer/compute → cite by bracket
  → absent ⇒ `insufficient_context=true`. Decode at `temperature=0`.
- **Ollama `format=schema` gives valid JSON, not correct values.** StructuredRAG benchmarks our exact class
  (Llama-3-8B-instruct): **82.55% avg success, 0-100% range**, with **lists/nested/composite objects the
  hard cases**. ⇒ keep `value_table` **flat** (`columns:[...]`, `rows:[{cells:[...]}]`), validate with
  Pydantic + semantic checks, and **never raise** on bad JSON / Ollama-down (return `insufficient_context`,
  `llm_available=false`, HTTP 200). Avoid `<think>` reasoning models (deepseek-r1) — they break `format=`.
- Default chatbot model tag confirmed installed: **`llama3:latest`** (4.7 GB ≈ 8B); `llama3.2:3b` present
  as the per-request override. Optional numeric substring-grounding check can use `rag/ontology.py`
  `NUMERIC_FIELDS`.

Project anchors to reuse (verified during planning, 2026-06-23):
- Retrieval: `rag/retrieval/pipeline.py::search_with_parse(query,k,*,use_tabicl,use_reranker,db_path,device,use_llm) -> (list[dict], ParsedQuery)`; each row has `row_uid`, `file/sheet/row_index`, typed `fields{}`, `scores{}`, and a serialized `text` (the grounding context).
- Local LLM: `rag/query/parser.py::_ollama_pass` — `ollama.chat(model=…, format=Pydantic.model_json_schema(), options={"temperature":0})`, 20s timeout, graceful fallback. Default chatbot model `llama3:8b` (`TABCL_CHAT_MODEL`), `llama3.2:3b` override.
- Serving: `serve/model_server.py` — `STATE`, `_pick_device()`, `_json_safe()` (NaN/Inf→null), `_shape_result()`, static mount LAST.
- Programmatic GT: `eval/queries.py` (`predicate(fields,family)->bool`, `build_ground_truth`, `load_corpus_records`); stable `row_uid=file::sheet::row_index`; `eval/metrics.py` set P/R/F1; MLflow via `mlops/tracking.py` + `eval/log_metrics_mlflow.py`.

**node1 end-to-end verification** (entry 2026-06-23, live 8B on RTX 4090): full `/retrieve`+`/chat` contract
holds — number/list/date typing, verbatim values, mechanical citation resolution, HTTP-200
insufficient-context branch. (Over-citation + latency signals; superseded/extended by the S13 eval below.)

**S13 agentic-QA eval + the empty-`answer_text` fix** (entry 2026-06-24, 150-item eval, 8B on node1):
- **Dataset:** `eval/qa/dataset.jsonl` — 150 items, corpus-derived gold, `corpus_hash=85e1250b97c4b0b6`,
  8% free-text, audited (208 gold sources, 0 unresolved, 0 mismatches). Three `tabcl-qa-eval` MLflow runs.
- **THE bug: `format=schema` OMITS a defaulted field.** `answer_text: str = ""` was optional, so the
  constrained decoder skipped it ⇒ **every text/bool answer came back empty** (number/date/list survived via
  their typed value field). Fix = make `answer_text` **required** (no default) so it enters the schema's
  `required` list. Recovered **bool 0→0.92, text 0→0.69**; answer **0.451→0.711**, combined **0.550→0.681**,
  grounded **0.38→0.54**. (Measured via `score.py --gen-local` so the live server need not be restarted.)
- **The value-substring citation post-filter is NET-NEGATIVE** (srcF1 0.637→0.621): `:,.0f` rounding +
  partial-list matches drop *true* citations. Made **opt-in, default OFF** (`TABCL_ENABLE_VALUE_GROUNDING`).
  Over-citation is real but value-grounding is the wrong lever — surprisingly, source-F1 is *higher* in the
  buggy baseline (it said insufficient_context and cited 1 precise row) than after the fix (model answers +
  over-cites). Citation precision is the remaining source-F1 work.
- **Tables are a hard wall for the 8B (0% correct, both runs)** — emits list-of-JSON-cells or truncates;
  matches the StructuredRAG nested-object prior. `list` plateaus at 0.42 (must enumerate ALL keys).
- Also fixed: `_extract_bool` positional yes/no ("not in place" no longer scores True); `num_predict=512`
  cap (kills the degenerate ~180 s table generation + the resulting stuck-ollama-runner); `strict=False`
  HTTP parse; `sanitize_text` (always on). Suite 13/13 green.

**S17 Stage A — tiered phrasing-robustness QA** (entry 2026-06-25, 8B on node1):
- Built `eval/qa/dataset_tiered.jsonl` = **5 phrasing variants × 150 base = 750 records**,
  one per quality tier (`well_formed`/`hinted`/`vague`/`lazy`/`unanswerable`), sharing the
  base gold **by construction**. New code `eval/qa/gen_tiered.py` + `eval/qa/audit_tiered.py`.
  Base `dataset.jsonl` **untouched** (md5 `7fc324…` verified unchanged).
- **well_formed** = deterministic template reconstructed from intent+params (re-derived from
  the gold rows). **hinted** = pinned-glossary acronym expansion only (CSA→Credit Support
  Annex, etc.; never invent a name; 38 expand, 112 `hint=none`). **vague**/**lazy** = 8B,
  anchors verbatim, guarded + deterministic repair (restore-anchor-casing into lazy LLM
  output boosts yield). **unanswerable** = INVERSE guard: asked field → plausible-but-
  **corpus-absent** concept (gold = refusal `{"insufficient_context":true}`, sources `[]`).
- **The absence guarantee makes "refusal correct" rigorous:** `CorpusProbe` = lowercased
  blob of all `serialize_record` text + values + normalized `SYNONYMS` keys; concept absent
  iff not-a-synonym AND not-a-substring. All 150 (32 distinct) verified absent; `vega`/`carry`
  were correctly rejected. Mined the S16.1 CSA-gloss ("Custodial Account") as seed.
- **Audit: ALL 11 core checks PASS, 0 failures** — 750/paired, well_formed==template 150/150,
  tiers 1-4 gold byte-identical to base 150/150, entity-anchor verbatim 150/150, tier-5
  absent-verified 150/150, corpus_hash on every record, base md5 unchanged. Re-run on laptop
  reproduced all PASSes (transit check). Guard-repairs: vague 29, lazy 24, unanswerable 8.
- **8B judge stays noisy** (confirms S16.1): answerability spot-check vague 15/15, lazy 13/15
  but both lazy "misses" are clearly answerable — Stage B needs a bigger node1 judge
  (gemma2:9b / qwen2.5:32b, installed).
- **Stage B.1 (scoring + smoke) DONE 2026-06-25:** `reward.py` now has a refusal branch —
  `is_refusal_gold(gold)` (dict w/ truthy `insufficient_context`); a correct refusal scores
  **answer=1.0** + **srcF1=1.0** (cites nothing → `prf1(∅,∅)=1`), a confident/fabricated answer
  **0.0** (and srcF1=0 once it over-cites); runs before the typed scorers (no `float(dict)`),
  4 answerable tiers unchanged. `score.py` carries `phrasing_tier`/`base_id` and adds a
  `by_phrasing_tier` block with per-tier means + **`refusal_accuracy`** (unanswerable tier),
  MLflow `backend`+tier tags, `--data`/`--agent-max-iters` aliases. **24 pytest green.**
  node1 smoke (`--limit 10`, both backends, live :8000): rc=0, tier block populated, no tier-5
  crash; single-pass **2.05 s/item**, agentic **8.11 s/item**. Driver `eval/qa/run_tiered_bench.sh`
  handed back (full 750×2 **NOT launched** — PM runs it detached on node1, est. ~2-3 h total).

**Local answerer panel (`format=`-compatible) + cross-model extraction** (entry 2026-06-25):
- **Measure the QA reward across a panel, not one model.** ≥3 `format=`-compatible instruct families
  **already on node1** — `llama3:8b` (default, 4.7 GB), `qwen2.5:7b` (4.7 GB), `gemma2:9b` (5.4 GB);
  optional pulls `llama3.1:8b`/`qwen2.5:3b`. All are strong JSON/structured-output followers (Qwen2.5 tuned
  for "structured outputs especially JSON" + table understanding; Llama-3.1 native function-calling/JSON
  mode), but the StructuredRAG caveat (valid-JSON≠correct-values, lists/nested hardest) applies to **every**
  member ⇒ all still need Pydantic + semantic validation.
- **Hard exclusion: no reasoning/think-style models** (`deepseek-r1:*`, R1-distills). R1 emits
  `<think>…</think>` then JSON; the schema binds only the post-tag span, and the documented `response_format`
  workaround **suppresses the thinking tokens** — brittle either way. Rule: exclude any model that prepends
  free-form reasoning before the structured object. (node1's `deepseek-r1:32b` is judge-lane-ineligible too.)
- **Cross-model output style = a measurement-validity risk for `reward.py`** (separators, `$43M` vs
  `43,000,000` vs `USD…`, ISO vs prose dates, "Yes"/"Affirmative", casing, hedging) → uneven extraction of
  the *same* gold. Chat-agent's lever: grade the **typed value slot** (`value_number/date/list/bool`), not the
  prose. The bias quantification itself is the **evaluation-expert's reward extraction-bias audit** — coordinate,
  don't duplicate.
- **Sequential VRAM scheduling on node1:** one model resident at a time, short `OLLAMA_KEEP_ALIVE` (`30s`/`0`)
  + `OLLAMA_MAX_LOADED_MODELS=1`, `ollama stop` between models; **never** co-schedule the 19 GB
  `qwen2.5:32b`/`deepseek-r1:32b` judge with a training run on the single 24 GB GPU. **Zero new code**: the
  per-request override is `ChatReq.model` / `score.py --model <tag>` / `TABCL_CHAT_MODEL`, and `score.py`
  already tags MLflow `qa-eval--{model}--{corpus_tag}`; sweep with `--backend genlocal` (no live-server restart).

## Open questions
- **Run the panel sweep** (`llama3:8b` / `qwen2.5:7b` / `gemma2:9b`) over `dataset_tiered.jsonl` and compare
  per-`answer_type` + per-tier scores; does Qwen2.5's table/structured tuning beat the 8B `table` 0% wall?
  Pick the answerer(s) of record. Pair with the evaluation-expert's extraction-bias audit before trusting
  per-model deltas.
- **Lift citation precision / source-F1 on the FIXED model** (the answer fix exposed it; value-grounding
  doesn't work). Try: cite-the-row-with-the-copied-value as a *generation* constraint, or a learned/
  reranker-score citation cutoff. With evaluation-expert.
- **Tables on 8B:** a table-specific path (2-step, or parse `value_list`-of-cells into `value_table`) since
  `format=`-constrained nested tables fail outright. With mlops-serving (does a restart adopt the fix?).
- `list` recall: enumerate-all is hard for the 8B; is k=8 retrieval surfacing all gold rows for list/table?
- Best local 8B prompt to never compute aggregates (still untested — this phase is extract-only).
- Reward weighting (answer vs source-F1) + free-text matching threshold (with evaluation-expert).
- **Deploy:** the live server must be RESTARTED to adopt required-`answer_text` + prompt + `num_predict`
  (the gen-local eval proves the gain; the live `/chat` still serves the buggy contract).

## Entries index
| Date | Topic | File | Confidence |
|---|---|---|---|
| 2026-06-23 | Grounded chat, cite-by-index, numeric anti-hallucination, Ollama 8B structured output | [entries/grounded-chat-and-citations--2026-06-23.md](entries/grounded-chat-and-citations--2026-06-23.md) | High (principles) / Med (exact rates) |
| 2026-06-23 | node1 end-to-end `/retrieve`+`/chat` verification (live 8B, over-citation + latency findings) | [entries/node1-chat-api-verification--2026-06-23.md](entries/node1-chat-api-verification--2026-06-23.md) | High (empirical, live server) |
| 2026-06-24 | S13 QA eval (150 items, 3 runs) + the empty-`answer_text`-required fix; post-filter net-negative; tables fail | [entries/s13-qa-eval-and-answer-text-fix--2026-06-24.md](entries/s13-qa-eval-and-answer-text-fix--2026-06-24.md) | High (empirical, 150-item eval) |
| 2026-06-25 | S17 Stage A — tiered phrasing-robustness QA (5×150=750), absent-concept verification, 11/11 audit PASS, 8B judge noise | [entries/s17-tiered-phrasing-qa--2026-06-25.md](entries/s17-tiered-phrasing-qa--2026-06-25.md) | High (programmatic audit, 0 failures) |
| 2026-06-25 | Local answerer panel: ≥3 `format=`-compatible models (llama3:8b/qwen2.5:7b/gemma2:9b), reasoning-model exclusion, cross-model extraction bias, node1 sequential VRAM scheduling | [entries/local-answerer-panel-format-extraction--2026-06-25.md](entries/local-answerer-panel-format-extraction--2026-06-25.md) | High (model cards + installed-on-node1 verified) |
