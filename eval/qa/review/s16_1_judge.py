"""S16.1 well-formedness audit — LLM judge (run on node1; heavy).

Judges each stored question on 4 binary criteria with a compact JSON-output prompt:
  (a) grammatical  — fluent, well-formed English
  (b) unambiguous  — exactly one reasonable interpretation
  (c) answerable   — answerable from a financial-spreadsheet corpus (not under-specified)
  (d) no_leakage   — the question does NOT state/contain its own answer

The judge sees ONLY the question (never the gold), so leakage/answerability are judged
blind. ``llama3:latest`` (8B) at temperature 0, num_predict small. On invalid JSON we
retry once, then mark the item ``judge_inconclusive`` (never crash).

Run on node1:
    conda activate tabcl && cd ~/TabCL
    python eval/qa/review/s16_1_judge.py --out eval/qa/review/s16_1_judge.json
Then sync s16_1_judge.json back to the laptop.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)

DATASET = os.path.join(REPO, "eval", "qa", "dataset.jsonl")

CORPUS_DESC = (
    "a financial back-office spreadsheet corpus: trade blotters (trade_id, notional, "
    "price/rate, maturity, status, counterparty, currency), term sheets (instrument_id, "
    "fixed rate, spread, governing law, dates), a counterparty ISDA/CSA register "
    "(CSA = Credit Support Annex, close-out netting, thresholds, sectors, countries), "
    "instrument reference data (ISIN/CUSIP/FIGI/ticker/exchange MIC) and position "
    "snapshots (market value, PnL, quantity, desk commentary)"
)

SYS = (
    "You are a strict QA dataset auditor. You judge ONE question (you are NOT given and "
    "must NOT guess its answer). The question targets " + CORPUS_DESC + ". "
    "Score four independent yes/no criteria:\n"
    "  grammatical: is it fluent, well-formed English?\n"
    "  unambiguous: does it have exactly ONE reasonable interpretation (the asked field "
    "and the entity are clear and not vague)?\n"
    "  answerable: could it be answered by looking up cells in that corpus (a specific "
    "field of a specific identified row/group is asked, not under-specified)?\n"
    "  no_leakage: does the question AVOID stating or containing its own answer?\n"
    "Respond ONLY as JSON: {\"grammatical\":bool,\"unambiguous\":bool,\"answerable\":bool,"
    "\"no_leakage\":bool,\"reason\":\"<=15 words\"}."
)


def _schema() -> dict:
    from pydantic import BaseModel

    class Verdict(BaseModel):
        grammatical: bool
        unambiguous: bool
        answerable: bool
        no_leakage: bool
        reason: str

    return Verdict.model_json_schema()


def judge_one(client, model: str, question: str, schema: dict) -> dict:
    """Return a verdict dict, or {'judge_inconclusive': True} after a retry."""
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": f"Question: {question}"}]
    for attempt in range(2):
        try:
            resp = client.chat(model=model, messages=msgs, format=schema,
                               options={"temperature": 0, "num_predict": 220})
            raw = resp["message"]["content"]
            v = json.loads(raw)
            return {
                "grammatical": bool(v["grammatical"]),
                "unambiguous": bool(v["unambiguous"]),
                "answerable": bool(v["answerable"]),
                "no_leakage": bool(v["no_leakage"]),
                "reason": str(v.get("reason", ""))[:200],
            }
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(0.3)
    return {"judge_inconclusive": True, "error": last}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("TABCL_CHAT_MODEL", "llama3:latest"))
    ap.add_argument("--out", default=os.path.join(HERE, "s16_1_judge.json"))
    ap.add_argument("--limit", type=int, default=0, help="judge only first N (debug)")
    args = ap.parse_args()

    import ollama
    client = ollama.Client()
    schema = _schema()

    with open(DATASET) as fh:
        items = [json.loads(line) for line in fh if line.strip()]
    if args.limit:
        items = items[: args.limit]

    out = []
    t0 = time.time()
    for i, it in enumerate(items):
        v = judge_one(client, args.model, it["question"], schema)
        v["id"] = it["id"]
        out.append(v)
        flags = "INCONC" if v.get("judge_inconclusive") else "".join(
            "1" if v[k] else "0" for k in ("grammatical", "unambiguous", "answerable", "no_leakage"))
        if (i + 1) % 10 == 0 or i == 0:
            print(f"[{i+1}/{len(items)}] {it['id']:32s} {flags}  ({time.time()-t0:.0f}s)", flush=True)

    payload = {"model": args.model, "n": len(out), "verdicts": out}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    inc = sum(1 for v in out if v.get("judge_inconclusive"))
    passall = sum(1 for v in out if not v.get("judge_inconclusive")
                  and all(v[k] for k in ("grammatical", "unambiguous", "answerable", "no_leakage")))
    print(f"\ndone {len(out)} in {time.time()-t0:.0f}s  pass_all4={passall}  inconclusive={inc}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
