"""S16.1 well-formedness audit — LOCAL stages 1+2 (read-only).

Stage 1: programmatic checks on each stored question string (artifacts, encoding,
         malformation).
Stage 2: template-diff — reconstruct the deterministic template question from
         ``generating_intent`` + params recovered from the corpus, then diff the
         stored question against it to (a) classify template-phrased vs LLM-rephrased
         and (b) flag constraint drift (dropped identifier anchor, dropped unit
         qualifier).

Reads ``eval/qa/dataset.jsonl`` and the canonical corpus; writes
``eval/qa/review/s16_1_local.json``. Modifies nothing in the dataset/corpus.
"""
from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)

from eval.qa import intents as I
from eval.qa.execute import load_records, corpus_hash

DATASET = os.path.join(REPO, "eval", "qa", "dataset.jsonl")
OUT = os.path.join(HERE, "s16_1_local.json")

# --------------------------------------------------------------------------- #
# stage 1: programmatic defect detectors
# --------------------------------------------------------------------------- #
_MOJIBAKE = ("�", "Ã", "Â", "â€", "ï¿½", " Â", "Â", "Ã")
_C0 = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NAN_TOK = re.compile(r"(?<![A-Za-z])(nan|NaN|None|null|NULL)(?![A-Za-z])")
_PLACEHOLDER = re.compile(r"[{}]|<[a-z_]+>|\?\?")


def programmatic_defects(q: str) -> list[dict]:
    out: list[dict] = []
    if not q or not q.strip():
        out.append({"type": "empty", "detail": "empty/whitespace question"})
        return out
    if _PLACEHOLDER.search(q):
        m = _PLACEHOLDER.search(q)
        out.append({"type": "template_artifact",
                    "detail": f"placeholder/brace/doubled-? token {m.group(0)!r}"})
    nm = _NAN_TOK.search(q)
    if nm:
        out.append({"type": "template_artifact",
                    "detail": f"literal {nm.group(0)!r} token in question"})
    if _C0.search(q):
        out.append({"type": "encoding", "detail": "C0 control char present"})
    for tok in _MOJIBAKE:
        if tok in q:
            out.append({"type": "encoding", "detail": f"mojibake/replacement marker {tok!r}"})
            break
    return out


# qualifier concepts that MUST survive rephrasing because they fix the numeric
# scale / the exact field asked. (token-substring tests, case-insensitive)
UNIT_QUALIFIERS = {
    "lookup_ts_fixed_rate": (["percent", "%", "per cent"], "percent unit on fixed_rate"),
    "lookup_ts_spread": (["basis point", "bps", "b.p.", "basis-point"], "basis-points unit on spread"),
    "lookup_cp_ia": (["percent", "%", "per cent"], "percent unit on independent_amount_pct"),
}
# CSA == "Credit Support Annex". The phrasing LLM invented WRONG expansions
# (not param-anchors, so the generation gate let them pass). Detect fabricated glosses.
CSA_WRONG_GLOSS = ("custodial account", "centralized securities", "collective security",
                   "canadian securities", "central securities", "credit support agreement")
CSA_INTENTS = ("lookup_cp_csa", "ft_cp_clause")
# intents where the LLM may bolt a fabricated full-name onto an MIC/code anchor
GLOSS_INTENTS = ("list_ins_by_assetclass_exch", "table_ins_by_assetclass_exch")


def recover_params(item: dict, recs: dict) -> tuple[dict, str]:
    """Recover the template fill params from the gold source rows + corpus.

    lookup/free_text: key_fields read off the single gold row.
    list/table:       filter_fields read off any gold row (they share the group key).
    Returns (params, note).
    """
    t = I.TEMPLATES_BY_NAME.get(item["generating_intent"])
    if t is None:
        return {}, "unknown_template"
    uids = item.get("gold_source_uids") or []
    rows = [recs[u] for u in uids if u in recs]
    if not rows:
        return {}, "no_gold_rows_in_corpus"
    if t.op in ("lookup_field", "free_text_lookup"):
        r0 = rows[0]
        return {k: r0["fields"].get(k) for k in t.key_fields}, ""
    # list_field / cell_table: filter_fields shared across the group
    r0 = rows[0]
    return {f: r0["fields"].get(f) for f in t.filter_fields}, ""


def fill_template(t: I.IntentTemplate, params: dict) -> str:
    return t.question.format(**{k: str(v) for k, v in params.items()})


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def main() -> int:
    with open(DATASET) as fh:
        items = [json.loads(line) for line in fh if line.strip()]

    recs_list = load_records(None)
    chash = corpus_hash(recs_list)
    recs = {r["row_uid"]: r for r in recs_list}
    ds_hash = items[0].get("corpus_hash")
    hash_ok = (chash == ds_hash)
    print(f"corpus_hash local={chash} dataset={ds_hash} match={hash_ok}  rows={len(recs_list)}")

    results = []
    n_rephrased = 0
    n_drift = 0
    for it in items:
        t = I.TEMPLATES_BY_NAME.get(it["generating_intent"])
        params, pnote = recover_params(it, recs)
        tmpl_q = fill_template(t, params) if (t and params) else None

        q = it["question"]
        prog = programmatic_defects(q)

        # gold-answer leakage: does the question embed its own answer? (params are
        # identifiers, NOT the gold, so a gold token in the question is leakage.)
        ql_leak = q.lower()
        gold = it.get("gold_answer")
        leak = None
        if it["answer_type"] in ("text", "date") and isinstance(gold, str) and len(gold.strip()) >= 3:
            if gold.strip().lower() in ql_leak:
                leak = gold.strip()
        elif it["answer_type"] == "list" and isinstance(gold, list):
            hit = [g for g in gold if isinstance(g, str) and len(g) >= 3 and g.lower() in ql_leak]
            if hit:
                leak = hit
        if leak is not None:
            prog.append({"type": "answer_leakage",
                         "detail": f"gold answer token(s) present in question: {leak!r}"})

        rephrased = None
        anchor_ok = None
        missing_anchors = []
        drift = []  # list of dicts {type, detail, severity}
        if tmpl_q is not None:
            rephrased = norm(q) != norm(tmpl_q)
            if rephrased:
                n_rephrased += 1
                ql = q.lower()
                # anchor check (every param VALUE must survive verbatim)
                for k, v in params.items():
                    if v is None:
                        continue
                    if str(v).strip().lower() not in ql:
                        missing_anchors.append({"field": k, "value": str(v)})
                anchor_ok = len(missing_anchors) == 0
                if missing_anchors:
                    drift.append({"type": "constraint_drift", "severity": "high",
                                  "detail": "dropped identifier anchor(s): "
                                  + ", ".join(f"{m['field']}={m['value']!r}" for m in missing_anchors)})
                # unit-qualifier survival (numeric scale / exact field)
                uq = UNIT_QUALIFIERS.get(it["generating_intent"])
                if uq:
                    toks, what = uq
                    tmpl_has = any(tk in tmpl_q.lower() for tk in toks)
                    q_has = any(tk in ql for tk in toks)
                    if tmpl_has and not q_has:
                        drift.append({"type": "constraint_drift", "severity": "medium",
                                      "detail": f"dropped unit qualifier ({what}); answer scale now ambiguous"})
                # CSA mis-expansion (fabricated wrong gloss of "Credit Support Annex")
                if it["generating_intent"] in CSA_INTENTS:
                    wrong = next((g for g in CSA_WRONG_GLOSS if g in ql), None)
                    if wrong:
                        keeps_acr = "csa" in ql
                        sev = "medium" if keeps_acr else "high"
                        drift.append({"type": "constraint_drift", "severity": sev,
                                      "detail": f"CSA (Credit Support Annex) mis-glossed as {wrong!r}"
                                      + ("" if keeps_acr else " and acronym 'CSA' dropped entirely — asks about a concept absent from the corpus")})
                if drift:
                    n_drift += 1
            else:
                anchor_ok = True

        # malformation: deterministic template ends with '?' but stored doesn't,
        # or stored lacks any terminal sentence punctuation.
        if tmpl_q is not None and q.strip():
            tmpl_is_q = tmpl_q.strip().endswith("?")
            if tmpl_is_q and not q.strip().endswith("?"):
                prog.append({"type": "grammar",
                             "detail": "template is interrogative but stored question does not end with '?'"})
            if q.strip()[-1] not in ".?!":
                prog.append({"type": "grammar",
                             "detail": "no terminal sentence punctuation (possible truncation)"})

        results.append({
            "id": it["id"],
            "family": it["family"],
            "answer_type": it["answer_type"],
            "difficulty": it["difficulty"],
            "generating_intent": it["generating_intent"],
            "question": q,
            "template_question": tmpl_q,
            "params": {k: (None if v is None else str(v)) for k, v in params.items()},
            "param_note": pnote,
            "is_rephrased": rephrased,
            "anchor_ok": anchor_ok,
            "missing_anchors": missing_anchors,
            "programmatic_defects": prog,
            "drift": drift,
        })

    payload = {
        "corpus_hash_local": chash,
        "corpus_hash_dataset": ds_hash,
        "hash_match": hash_ok,
        "n_items": len(items),
        "n_rephrased": n_rephrased,
        "n_template_phrased": len(items) - n_rephrased,
        "n_constraint_drift": n_drift,
        "n_programmatic_defects": sum(1 for r in results if r["programmatic_defects"]),
        "items": results,
    }
    with open(OUT, "w") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print(f"rephrased={n_rephrased} template={len(items)-n_rephrased} "
          f"drift_items={n_drift} prog_defect_items={payload['n_programmatic_defects']}")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
