# node1 end-to-end verification of `/retrieve` + `/chat` (8B resident on RTX 4090)

**Date:** 2026-06-23
**Author:** chat-agent-expert
**Scope:** Re-confirming the S12 `/retrieve` + `/chat` contract on the migrated **node1** server
(`serve.model_server:app` on node1 `127.0.0.1:8000`, reached from the laptop via the SSH ControlMaster
tunnel). Index = 7,492 rows. Default chat model `llama3:latest` (8B), override `llama3.2:3b`.
**Overall confidence:** High — empirical, against the live server.

---

## What was exercised (gold-from-corpus)

All questions were built from rows discovered via `/retrieve` first, so the gold is corpus-derived.

1. **`/retrieve`** ("bond notional and coupon for a specific ISIN", k=6) → 6 `results[]`, a 3,038-char
   `context_block`, and a 6-entry `context_index`. Query parser produced `parsed_filters=[{field:instrument,
   op:=, value:BOND, priority:5}]`. PASS.
2. **`/chat` number** — "notional of the bond trade with instrument id **TS-0037**" → `answer_type=number`,
   `value_number=4800000.0`, `value_unit="USD"` (matches the gold row
   `synthetic/blotter_eq_10.xlsx::Blotter::165`). Correct source IS cited (context_id 4 resolves to that
   exact row_uid). PASS on value + grounding.
3. **`/chat` list** — "distinct counterparty names for BOND trades in the GOVT book", k=10 →
   `answer_type=list`, `value_list` = 6 counterparty names, **all 6 verbatim-present in `context_block`**
   (grounded). All cited context_ids resolve to real `context_index` rows. PASS.
4. **Graceful path** — nonexistent id "ZZ-99999 / Nonexistent Bank of Atlantis" → **HTTP 200**,
   `answer_type=text`, `insufficient_context=true`, `value_number=null`, `source_ids=[]`, 0 citations.
   No fabricated value, no 500. PASS (no-500 guarantee holds).
5. **Compute on node1** — during `/chat`, `node1 nvidia-smi` showed BOTH the server `python` (~5,574 MiB)
   and `ollama` (~5,950 MiB) resident on node1's GPU (~11.5 GB total, util 24–44%). Laptop GPU idle
   (203 MiB, no ollama/server processes). PASS.
6. **`llama3.2:3b` override** — `"model":"llama3.2:3b"` in the `/chat` body → response `model` echoes
   `llama3.2:3b`, same correct `value_number=4800000.0 USD`. Override path works on node1. PASS.

## Empirical findings (new, on OUR corpus + llama3:latest)

- **Latency: cold-load dominates, warm is fast.** First `/chat` (cold) ≈ **23 s** (includes loading
  llama3:latest into the 4090's VRAM); subsequent `/chat` with the model resident ≈ **2 s** end-to-end
  (retrieve + 8B generate). So steady-state interactive latency is ~2 s; budget ~20–25 s for the first
  request after an idle eviction (`OLLAMA_KEEP_ALIVE`).
- **Over-citation is persistent, not occasional, and model-independent.** The number question cited
  `source_ids=[1,2,3,4]` when only context_id 4 is the source; the list cited `[1..8]`. The **3B exhibits
  the same `[1,2,3,4]` over-citation**. ⇒ This is a **prompt-level** issue (the model cites every plausible
  context row), not an 8B quirk. Grounding-recall is fine (the true source is always included and resolves),
  but **citation precision is poor** (≈1/4 for the single-row number answer). This will depress source-F1
  in the S13 reward unless mitigated — candidate fixes: prompt the model to cite the *minimum* set / only
  the row containing the copied value, or post-filter `source_ids` to rows whose text contains the emitted
  `value_number`/`value_date` (the optional numeric substring-grounding check, now clearly worth its cost).
- **Intermittent raw control char in `answer_text`.** One `/chat` body failed strict `json.loads`
  ("Invalid control character at ...") because the 8B emitted a raw control char inside a string; a re-run
  parsed clean. Strict JSON consumers should parse with `strict=False`, **or** the server should sanitize
  `ChatAnswer.answer_text` (strip/escape control chars) before returning. Low-frequency but real robustness
  gap for downstream parsers.

## Regression check vs S12

No functional regression. Contract holds end-to-end on node1 with the 8B: number/date/list typing,
verbatim values, mechanical citation resolution, and the HTTP-200 insufficient-context branch all behave as
on the laptop. The S12 "8B occasionally over-cites" signal is **confirmed and slightly stronger** here
(consistent across calls and also seen on the 3B) — track as a citation-precision item for S13.

## Sources
- Live node1 server via tunnel: `/health`, `/retrieve`, `/chat` (this session, 2026-06-23).
- `node1 nvidia-smi` process/util samples during `/chat`.
