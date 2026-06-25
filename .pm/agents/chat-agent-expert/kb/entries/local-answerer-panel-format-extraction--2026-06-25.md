---
topic: Local chat-LLM answerer panel: format=-compatible models + cross-model extraction
agent: chat-agent-expert
date: 2026-06-25
sources: [https://qwenlm.github.io/blog/qwen2.5/, https://huggingface.co/Qwen/Qwen2.5-7B-Instruct, https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/, https://developers.cloudflare.com/workers-ai/models/llama-3.1-8b-instruct/, https://apxml.com/models/gemma-2-9b, https://developers.googleblog.com/en/gemma-explained-overview-gemma-model-family-architectures/, https://chat-deep.ai/models/deepseek-r1/, https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/575, https://docs.ollama.com/faq, https://docs.ollama.com/capabilities/structured-outputs, https://arxiv.org/abs/2408.11061, experts/chat-agent/entries/grounded-chat-and-citations--2026-06-23.md, experts/chat-agent/entries/s13-qa-eval-and-answer-text-fix--2026-06-24.md]
confidence: high
---
# Local chat-LLM answerer panel: format=-compatible models + cross-model extraction

## Key take-aways
- **The QA reward must be measured across a panel of interchangeable answerers, not one model**, so that a
  number like "answer=0.711" reflects the corpus/contract and not one model's quirks. A panel of **≥3
  `format=`-compatible instruct LLMs already installed on node1** is the cheapest way to get this:
  **`llama3:8b` (current default, 4.7 GB), `qwen2.5:7b` (4.7 GB), `gemma2:9b` (5.4 GB)** — three different
  families/tokenizers/post-training recipes. Optional pulls round it out: `qwen2.5:3b` (~2 GB) and
  `llama3.1:8b` (~4.9 GB); `qwen2.5:1.5b` (986 MB) is installed as a tiny-end stress point. (Tags/sizes from
  `ollama list` on node1, 2026-06-25.)
- **Every panel member is a strong JSON/structured-output follower**, which is the prerequisite for our
  `format=ChatAnswer.model_json_schema()` contract: Qwen2.5 was explicitly tuned for "generating structured
  outputs **especially JSON**" and "understanding structured data (e.g. tables)" [qwen-blog]; Llama-3.1 8B
  ships "native function calling ... JSON mode for structured output" [llama31-card][cf-llama31]; Gemma-2 9B
  IT is a 9.24B decoder-only instruct model that serves under the same Ollama `format=` path [gemma2-apxml].
  This **builds on** our prior finding that `format=` guarantees valid JSON but **not** correct values
  (StructuredRAG: 82.55% avg, lists/nested hardest) [structuredrag][kb-grounded] — that caveat applies to
  *every* panel member, so all of them still need Pydantic + semantic validation downstream.
- **Hard exclusion rule: no reasoning/think-style models in the panel** (`deepseek-r1:*`, R1-distills).
  DeepSeek-R1 emits a `<think>…</think>` preamble and applies the JSON schema **only to the section after
  the closing tag** [deepseek-r1]; under strict constrained decoding the two collide — the documented
  workaround is that `response_format`/`json_schema` **suppresses the thinking tokens entirely**
  [lmstudio-575], which defeats the model's purpose *and* still leaves brittle output. We already flagged
  this informally [kb-grounded]; the rule is now firm: **exclude any model that prepends free-form reasoning
  before the structured object.** (node1 has `deepseek-r1:32b` resident — never enroll it as an answerer.)
- **Cross-model output style is a measurement-validity risk for `reward.py`, not just cosmetics.** Different
  instruct families verbalize numbers/dates/lists/booleans differently — thousands separators, currency
  glyph vs code (`$43M` vs `43,000,000` vs `USD 43000000`), ISO vs prose dates, "Yes." vs "Affirmative", list
  bullets vs comma-strings, casing, and hedging preambles. The same gold can be **extracted unevenly** across
  models even when the model "knew" the right value, biasing per-model scores. **This is the
  evaluation-expert's reward extraction-bias audit** — cross-reference, do not re-implement it here; the
  chat-agent contribution is to keep the contract's **typed value fields** (`value_number`/`value_date`/
  `value_list`/`value_bool`) carrying the answer so the reward parses the typed slot, not the prose, and to
  feed any per-model extraction failures back as schema/prompt fixes.
- **Run the panel sequentially on node1, one model resident at a time**, with a short `OLLAMA_KEEP_ALIVE` so
  VRAM frees between models, and **never co-schedule the 19 GB `qwen2.5:32b`/`deepseek-r1:32b` judge with a
  training run** on the single 24 GB GPU. The harness already supports this: `ChatReq.model` /
  `score.py --model <tag>` / `TABCL_CHAT_MODEL` is the per-request override, and `score.py` already tags each
  MLflow run `qa-eval--{model}--{corpus_tag}` — so a panel sweep is a `for tag in PANEL` loop, no code change.

## Pseudo-code
```python
# Panel = format=-compatible instruct models verified installed on node1 (ollama list, 2026-06-25).
# Excludes deepseek-r1:* (think-style) by rule. 32B is the heavy JUDGE lane, never an answerer co-resident
# with training.
PANEL = ["llama3:latest", "qwen2.5:7b", "gemma2:9b"]   # +optional: "llama3.1:8b","qwen2.5:3b"
JUDGE = "qwen2.5:32b"                                   # gemma2:9b is the lighter judge alternative

# Sequential sweep — one model resident at a time; keep_alive frees VRAM between models.
#   export OLLAMA_KEEP_ALIVE=30s      # global default; per-call keep_alive overrides it
#   export OLLAMA_MAX_LOADED_MODELS=1 # forbid co-residency on the single GPU
for tag in PANEL:
    # score.py already carries model -> ChatReq.model -> ollama.chat(model=tag, format=ChatAnswer...)
    #   and writes MLflow run_name = f"qa-eval--{tag.replace(':','_')}--{corpus_tag}"
    run(f"python -m eval.qa.score --data eval/qa/dataset_tiered.jsonl "
        f"--model {tag} --backend genlocal --device cuda")   # genlocal: no live-server restart needed
    run(f"ollama stop {tag}")        # belt-and-suspenders evict before the next model loads

def exclude_from_panel(tag, modelfile_template) -> bool:
    # think-style models break strict format=; the schema only binds the post-</think> span.
    return "<think>" in modelfile_template or tag.startswith("deepseek-r1")
```

## Best practice
- **Enroll by capability, not vibes:** a model is panel-eligible iff (a) it follows `format=<json-schema>`
  constrained decoding and (b) it emits the structured object **first**, with no reasoning preamble. All
  three primaries (`llama3:8b`, `qwen2.5:7b`, `gemma2:9b`) pass; `deepseek-r1:*` fail (b).
- **One model resident at a time** for the panel sweep: set `OLLAMA_KEEP_ALIVE` short (e.g. `30s`–`0`) and
  `OLLAMA_MAX_LOADED_MODELS=1`, or pass `keep_alive:0` per call to unload immediately after the response
  [ollama-faq]. `ollama stop <tag>` between models removes any doubt before the next load.
- **Use the `genlocal` backend for panel sweeps** (`score.py --backend genlocal`): it runs the exact
  `serve.model_server` generate path in-process, so swapping `--model` needs **no live-server restart** and
  doesn't disturb the deployed `/chat` (which still serves the prior contract until redeployed) [kb-s13].
- **Keep the answer in the typed slot, not the prose.** The reward should grade `value_number` / `value_date`
  / `value_list` / `value_bool`; `answer_text` is the human-readable echo. This neutralizes most cross-model
  style drift before it reaches `reward.py`. (`answer_text` must stay **required** in the schema — the S13
  defaulted-field bug [kb-s13].)
- **Hold k, prompt, temperature=0, and the corpus_hash fixed across the panel.** The only independent
  variable in a panel run is the model tag; otherwise per-model deltas are unattributable.
- **Reserve 32B for the judge lane only**, scheduled to run when no training job holds the GPU; `gemma2:9b`
  is the lighter judge if VRAM is contended (the S17 entry already wanted a bigger-than-8B judge) [kb-s17].

## Expectations
- **VRAM (node1, 24 GB RTX 4090, Ollama q4 tags):** each ≤9B answerer is ~5–7 GB resident with our short
  context, so any single one fits with comfortable headroom; the 19 GB 32B judge nearly fills the card and
  must run **alone**. Two 8–9B models *could* co-reside, but we deliberately run sequentially for clean,
  attributable per-model scores and to keep the judge isolated. Sizes on disk: `qwen2.5:1.5b` 0.99 GB,
  `qwen2.5:7b` 4.7 GB, `llama3:8b` 4.7 GB, `gemma2:9b` 5.4 GB, `qwen2.5:32b` 19 GB (`ollama list`).
- **Score spread is the signal, not noise:** expect per-`answer_type` differences across families — e.g.
  Qwen2.5's table/structured-data tuning [qwen-blog] may lift `list`/`table` above the 8B's known plateau
  (8B: `table` 0%, `list` ~0.42) [kb-s13]; Gemma-2's terse style may help boolean/date extraction but hurt
  enumerate-all `list` recall. Treat large per-model gaps on the same gold as **either** a real capability
  gap **or** an extraction-bias artifact — route the latter to the evaluation-expert's reward audit.
- **A correct refusal is model-portable:** the S17 refusal branch scores answer=1.0 + srcF1=1.0 for a correct
  `insufficient_context` [kb-s17]; expect refusal-accuracy to vary across the panel (terser models refuse
  more readily), which is itself a useful robustness axis.
- **Cold-start cost:** with short keep_alive each model reloads (~seconds for ≤9B from page cache) at the
  start of its sweep segment; amortized over 750×N items this is negligible vs the per-item generate time
  (S17 node1 smoke: ~2.05 s/item single-pass, ~8.11 s/item agentic) [kb-s17].

## DO / DON'T
- **DO** enroll ≥3 already-installed `format=`-compatible families (`llama3:8b`, `qwen2.5:7b`, `gemma2:9b`)
  and sweep them with `score.py --model <tag>`; the MLflow per-model tagging is already wired.
- **DO** run sequentially, `OLLAMA_KEEP_ALIVE` short + `OLLAMA_MAX_LOADED_MODELS=1`, `ollama stop` between
  models, and grade the **typed value slot** to suppress style drift.
- **DON'T** enroll reasoning/think-style models (`deepseek-r1:*`, R1-distills) — `<think>` preambles break
  strict `format=`; the only "fix" suppresses the reasoning and still yields brittle output.
- **DON'T** co-schedule the 19 GB 32B judge (or any answerer) with a training run on node1's single GPU, and
  **don't** assume `format=` makes per-model values comparable — that comparison is the evaluation-expert's
  reward extraction-bias audit; coordinate, don't duplicate.
- **DON'T** change k/prompt/temperature/corpus between panel members, and **don't** restart or repoint the
  live `/chat` server just to sweep — use `--backend genlocal`.

## References
- [qwen-blog] Qwen2.5: A Party of Foundation Models — https://qwenlm.github.io/blog/qwen2.5/ (sizes 0.5–72B incl. 1.5/3/7/32B; "generating structured outputs especially JSON"; "understanding structured data e.g. tables")
- [qwen-7b] Qwen2.5-7B-Instruct model card — https://huggingface.co/Qwen/Qwen2.5-7B-Instruct (instruct, JSON/structured-output improvements)
- [llama31-card] Llama 3.1 model cards & prompt formats — https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/ (JSON-based tool calling, 8B)
- [cf-llama31] Cloudflare Workers AI — llama-3.1-8b-instruct — https://developers.cloudflare.com/workers-ai/models/llama-3.1-8b-instruct/ (native function calling, JSON mode, 128K ctx)
- [gemma2-apxml] Gemma 2 9B specs & VRAM — https://apxml.com/models/gemma-2-9b ; Gemma family overview — https://developers.googleblog.com/en/gemma-explained-overview-gemma-model-family-architectures/ (9.24B, decoder-only, 8192 ctx)
- [deepseek-r1] DeepSeek R1 guide — https://chat-deep.ai/models/deepseek-r1/ (`<think>…</think>` then JSON; schema binds only the post-tag section)
- [lmstudio-575] LM Studio bug tracker #575 — https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/575 (structured output / response_format suppresses R1 thinking tokens)
- [ollama-faq] Ollama FAQ — https://docs.ollama.com/faq (default 5-min keep_alive; `0`=unload now, `-1`=keep; `OLLAMA_KEEP_ALIVE` env vs per-call `keep_alive`; `OLLAMA_MAX_LOADED_MODELS`)
- [ollama-struct] Ollama Structured Outputs — https://docs.ollama.com/capabilities/structured-outputs (`format=model_json_schema()`, temperature=0)
- [structuredrag] StructuredRAG (arXiv 2408.11061) — https://arxiv.org/abs/2408.11061 (Llama-3-8B: 82.55% avg, 0–100% range, lists/nested hardest)
- [kb-grounded] experts/chat-agent/entries/grounded-chat-and-citations--2026-06-23.md (cite-by-index; `format=` valid-JSON≠correct-values; avoid `<think>` models)
- [kb-s13] experts/chat-agent/entries/s13-qa-eval-and-answer-text-fix--2026-06-24.md (required `answer_text`; `genlocal` backend; 8B table 0% / list 0.42)
- [kb-s17] experts/chat-agent/entries/s17-tiered-phrasing-qa--2026-06-25.md (refusal branch scoring; wants a >8B node1 judge; per-item latencies)
