# Grounded local-RAG chat, cite-by-index citations, numeric anti-hallucination, and Ollama structured output on ~8B

**Date:** 2026-06-23
**Author:** chat-agent-expert
**Scope:** Seeding research for TabCL S12 (`rag/chat/` + `/retrieve` `/chat`). Covers (a) citation
grounding by numbered-context index, (b) preventing numeric hallucination in extraction QA, (c) reliability
of Ollama `format=<json-schema>` constrained decoding on ~8B local models.
**Overall confidence:** High on the design principles (multiple converging sources, incl. a paper that
benchmarks the *exact* Llama-3-8B family we serve); Medium on precise reliability numbers (they are
task/model-specific and our corpus differs).

---

## 1. Cite-by-index citation grounding

**Principle.** In RAG, fabricated/incorrect citations are a real failure mode even when the answer text is
correct: "Standard RAG does not prevent hallucination, as models may fabricate citations, reference
non-existent ... locations, or conflate memorized patterns with retrieved content"
([arxiv 2512.12117](https://arxiv.org/html/2512.12117v1)). The robust fix is **mechanical** rather than
trusting the model: make the model cite a discrete locator, then **validate the locator by arithmetic/lookup**
against what was actually retrieved.

- **Mechanical citation verification:** require the model to "cite specific line ranges that must overlap
  retrieved chunks, enforced through interval arithmetic rather than trusting model outputs"
  ([arxiv 2512.12117](https://arxiv.org/html/2512.12117v1)). The generalization for us: the model cites a
  **bracket index `[i]`** of a numbered context row; we range-check `i ∈ [1..N]` and map it back to the
  row's stable `row_uid`/provenance. An out-of-range or unknown index is *impossible to resolve to a fake
  source* because we resolve by lookup, not by trusting the model's text.
- **Citation-first / Index-RAG:** store only **location pointers** (file, page/sheet, line/row) as
  first-class data and "construct a fully qualified citation" from the winning result's metadata at
  retrieval time, so "retrieved results can be directly validated against the source"
  ([Index-RAG, Vadlapati](https://medium.com/@praneeth.v/index-rag-citation-first-approach-to-rag-0e948b9e12c1)).
  Maps cleanly onto our `context_index[]` (each entry already carries `row_uid` + file/sheet/row).
- **Citation-enforced prompting** (require an inline citation for every claim) measurably reduces
  hallucination in high-stakes RAG (medical) ([MDPI 16/6/3013](https://www.mdpi.com/2076-3417/16/6/3013)).

**Design takeaways for TabCL:**
1. Number context rows `[1..N]`; the **only** way the model can reference a source is the bracket integer.
2. After decoding, **clamp** `source_ids` to `[1..N]`, drop anything else, and resolve survivors to
   `citations[].row_uid` + provenance. Fabricated citations become structurally impossible.
3. If `source_ids` is empty after clamping, that is a strong signal the answer is ungrounded → prefer
   `insufficient_context=true`.

## 2. Preventing numeric hallucination in extraction QA

**Why this matters here.** Financial extraction errors are dominated by *numeric* mistakes, not invented
entities: studies report a large share of extraction errors stem from hallucinated numerical values, and
that "an LLM extracting data from a 10-K is far more likely to select an adjacent ... column or divide by a
hallucinated denominator than invent a fictitious ... acquisition"
([arxiv 2603.04663](https://arxiv.org/html/2603.04663v1)). Even strong models hallucinate ~4-6% of numeric
values ([same survey context, arxiv 2405.01769](https://arxiv.org/pdf/2405.01769)). **Implication: the
chatbot must extract verbatim and NEVER compute** — aggregation/division is exactly where numeric
hallucination is introduced.

**Prompt techniques that work** (converging across sources):
- **Explicit non-inference directive:** "Extract ONLY information explicitly present ... NEVER inferring,
  assuming, or generating content beyond what is written"
  ([dev.to/parthex](https://dev.to/parthex/reducing-hallucinations-when-extracting-data-from-pdf-using-llms-4nl5)).
- **Verbatim copy, not paraphrase:** "copy exact passages rather than paraphrasing" — for numbers/dates/
  currencies copy the characters as-is (same source).
- **Explicit absence handling:** if a field is not present, mark it "Not present"/null instead of inventing
  — pair this with a boolean `insufficient_context` (same source).
- **Source citation per field** + JSON output with null markers prevents inventing missing data.
- Reported effect: a verbatim-sourcing framework cut hallucination to **4.2%** vs **23.8%** baseline across
  15k docs (vendor benchmark, treat as directional)
  ([dev.to/parthex](https://dev.to/parthex/reducing-hallucinations-when-extracting-data-from-pdf-using-llms-4nl5)).
- **Deterministic post-check (optional, high-value):** the neuro-symbolic "fact ledger" idea — verify each
  emitted number actually appears in the cited source text before trusting it
  ([arxiv 2603.04663](https://arxiv.org/html/2603.04663v1)). For us: an optional check that
  `value_number` (or its formatted form) is a substring of a cited context row, using `NUMERIC_FIELDS`
  from `rag/ontology.py` to know which questions are numeric.

**Design takeaways:** `SYS_GROUNDING` must say, in order of emphasis: use ONLY the numbered CONTEXT rows;
copy numbers/currencies/dates VERBATIM; NEVER compute/sum/derive/infer; cite every used row by its bracket
number; if the answer is absent set `insufficient_context=true`. Decode at `temperature=0`.

## 3. Ollama `format=<json-schema>` reliability on ~8B models

**Most relevant primary source — StructuredRAG** ([arxiv 2408.11061](https://arxiv.org/abs/2408.11061))
benchmarks structured-output following on **Llama-3-8B-instruct (4-bit)** and Gemini-1.5-Pro — i.e. our exact
default-model class:
- **Average success rate 82.55%**, but **range 0-100%** — high variance by task/format. Do **not** assume
  reliable structured output; validate and have a fallback.
- **Lists and composite/nested objects are the hard cases** ("tasks involving lists or composite object
  outputs proving more challenging"). The smaller Llama-3-8B "often performs competitively with Gemini-1.5
  Pro" — an 8B is a reasonable choice, but the failure mode is concentrated in nested schemas.
- Recommends prompting strategy + validation over assuming success.

**Ollama specifics** ([official docs](https://docs.ollama.com/capabilities/structured-outputs),
[markaicode](https://markaicode.com/ollama-structured-output-pipeline/),
[jangwook](https://jangwook.net/en/blog/en/ollama-structured-outputs-pydantic-local-llm-guide-2026/)):
- Pass the schema via `format=Model.model_json_schema()` (since Ollama 0.3.0). Constrained decoding makes
  the output **syntactically** valid JSON, but **does NOT guarantee semantic correctness** — the *values*
  still depend on the model's instruction-following. Always `model_validate_json()` + semantic checks.
- **Set `temperature=0`** for maximum schema adherence (official docs).
- **Keep schemas simple / shallow** — "deeply nested or recursive JSON structures may cause issues"; nested
  schemas are where compliance and value-accuracy both degrade.
- Helps to also mention the JSON shape / "respond as JSON" in the prompt to ground the model.
- Llama-3/3.1/3.2 are noted as strong JSON instruction-followers; avoid reasoning models that emit
  `<think>` traces (e.g. deepseek-r1) — they break `format=` structured output (matches our local note).

**Design takeaways for the `ChatAnswer` contract:**
1. **Flatten `value_table`** to `{columns:[...], rows:[{cells:[...]}]}` (lists of scalars), NOT a list of
   per-row objects with named keys — minimizes nesting depth, the #1 8B failure mode (StructuredRAG).
2. Use a **single union schema** with an `answer_type` discriminator + optional typed value fields, rather
   than five separate calls; but **post-validate** that the field matching `answer_type` is populated.
3. **Never raise on bad JSON / Ollama down** — catch, return `insufficient_context=true`,
   `llm_available=false`, HTTP 200 (mirrors `rag/query/parser.py::_ollama_pass` graceful fallback).
4. Clamp/resolve `source_ids` post-hoc (Section 1) — never trust the raw indices.

---

## Open questions / gaps surfaced
- Empirical: on OUR corpus + `llama3:latest` (8B), what is the per-`answer_type` schema-compliance rate
  (esp. `table` vs `number`)? Needs the S13 QA set to measure.
- Is the optional numeric substring-grounding check worth its false-positive risk (formatting differences:
  `43,000,000` vs `43000000` vs `43M USD`)? Needs a normalization helper before enabling by default.
- Few-shot vs zero-shot for `SYS_GROUNDING` on 8B: StructuredRAG hints prompting strategy matters; untested
  here.

## Sources
- StructuredRAG: JSON Response Formatting with LLMs — https://arxiv.org/abs/2408.11061 (Llama-3-8B + Gemini benchmark; 82.55% avg, lists/nested hardest)
- Ollama Structured Outputs (official docs) — https://docs.ollama.com/capabilities/structured-outputs
- Reliable Structured Output from Local LLMs (markaicode) — https://markaicode.com/ollama-structured-output-pipeline/
- Ollama Structured Outputs w/ Pydantic (jangwook) — https://jangwook.net/en/blog/en/ollama-structured-outputs-pydantic-local-llm-guide-2026/
- Citation-Grounded Code Comprehension (mechanical citation verification) — https://arxiv.org/html/2512.12117v1
- Index-RAG: Citation-first approach to RAG — https://medium.com/@praneeth.v/index-rag-citation-first-approach-to-rag-0e948b9e12c1
- Citation-enforced prompting in medical RAG — https://www.mdpi.com/2076-3417/16/6/3013
- Neuro-Symbolic Financial Reasoning / fact ledgers (numeric error taxonomy) — https://arxiv.org/html/2603.04663v1
- Reducing hallucinations extracting data from PDF (verbatim/Not-present prompting) — https://dev.to/parthex/reducing-hallucinations-when-extracting-data-from-pdf-using-llms-4nl5
- LLMs for Critical Societal Domains survey (numeric hallucination rates) — https://arxiv.org/pdf/2405.01769
