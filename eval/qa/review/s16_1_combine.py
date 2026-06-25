"""S16.1 well-formedness — combine local (template-diff + programmatic) with the
node1 LLM-judge into the final ``s16_1_wellformed.json``.

The authoritative drift findings come from the template-diff + manual review of every
rephrased pair (the curated map below). The 8B judge contributes only the aggregate
pass-rate signal + a noisy cross-check (it is unreliable per-item).
"""
from __future__ import annotations

import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL = os.path.join(HERE, "s16_1_local.json")
JUDGE = os.path.join(HERE, "s16_1_judge.json")
OUT = os.path.join(HERE, "s16_1_wellformed.json")

# Curated severity map: id -> (severity, defect_type, detail). Derived from the
# template-diff + a full manual read of all 105 rephrased pairs. Gold answers are
# corpus-derived and UNCHANGED by rephrasing; severity reflects how badly the
# rephrasing's *question* diverges from the asked field (scoring impact).
CURATED = {
    # HIGH — CSA acronym dropped AND replaced by a fabricated concept absent from the
    # corpus; a grounding model searching that concept can't reach the csa_in_place gold.
    "qa-0033-lookup_cp_csa": ("high", "constraint_drift",
        "CSA (Credit Support Annex) replaced by fabricated 'Custodial Account'; acronym dropped, concept not in corpus -> question asks something the gold (csa_in_place=bool) cannot answer."),
    "qa-0064-lookup_cp_csa": ("high", "constraint_drift",
        "CSA replaced by fabricated 'Centralized Securities Agreement'; acronym dropped, concept absent from corpus."),
    "qa-0125-lookup_cp_csa": ("high", "constraint_drift",
        "CSA replaced by fabricated 'Collective Security Agreement'; acronym dropped, concept absent from corpus."),
    # MEDIUM — wrong gloss but the '(CSA)' / 'CSA' anchor is retained (recoverable), or a
    # specified financial term re-interpreted.
    "qa-0075-lookup_cp_csa": ("medium", "constraint_drift",
        "CSA mis-glossed as 'Custodial Account (CSA)'; acronym retained so still resolvable, but the gloss is wrong."),
    "qa-0120-lookup_cp_csa": ("medium", "constraint_drift",
        "CSA mis-glossed as 'Custodial Account (CSA)'; acronym retained, gloss wrong."),
    "qa-0006-ft_cp_clause": ("medium", "constraint_drift",
        "CSA mis-glossed as 'Canadian Securities Administrator'; acronym retained, gloss wrong/misleading for a free-text clause lookup."),
    "qa-0143-ft_cp_clause": ("medium", "constraint_drift",
        "CSA mis-glossed as 'Canadian Securities Administrator'; acronym retained, gloss wrong."),
    "qa-0052-lookup_cp_mta": ("medium", "constraint_drift",
        "'minimum transfer amount' (a defined CSA field) re-interpreted as 'lowest amount that can be transferred to X'; drops the technical term and adds a direction."),
    # LOW — cosmetic/semantic blemish; the operative anchor is intact and the gold is recoverable.
    "qa-0000-lookup_cp_ia": ("low", "constraint_drift",
        "'independent amount percentage' -> 'independent percentage' drops 'amount' (the ISDA Independent Amount term)."),
    "qa-0038-lookup_cp_ia": ("low", "constraint_drift",
        "'independent amount percentage' -> 'independent percentage' (drops 'amount')."),
    "qa-0091-lookup_cp_ia": ("low", "constraint_drift",
        "'independent amount percentage' -> 'independent percentage' (drops 'amount')."),
    "qa-0015-table_ins_by_assetclass_exch": ("low", "constraint_drift",
        "MIC 'XTSE' bolted with fabricated name 'Taipei Exchange'; code retained verbatim so answer unaffected, but qa-0124 glosses the SAME code as 'Xeterna Securities Exchange' (mutually inconsistent hallucination)."),
    "qa-0124-list_ins_by_assetclass_exch": ("low", "constraint_drift",
        "MIC 'XTSE' bolted with fabricated name 'Xeterna Securities Exchange'; code retained so answer unaffected (cf. qa-0015 = 'Taipei Exchange')."),
    "qa-0105-list_ins_by_assetclass_exch": ("low", "constraint_drift",
        "MIC 'XNAS' glossed 'NASDAQ OMX Stock Market' (approx-correct); code retained."),
    "qa-0093-lookup_cp_country": ("low", "constraint_drift",
        "'In which country domiciled' -> 'Where headquartered'; gold is a country code ('US') so recoverable, but 'headquartered where' invites a city."),
    "qa-0101-lookup_cp_country": ("low", "constraint_drift",
        "'In which country domiciled' -> 'Where headquartered'; gold is country code, recoverable."),
    "qa-0044-lookup_blotter_counterparty": ("low", "ambiguous",
        "'Who is the counterparty' -> 'the identity of the party involved'; 'the party involved' is vague (a trade has two parties)."),
    "qa-0114-lookup_blotter_counterparty": ("low", "ambiguous",
        "'Who is the counterparty' -> 'the identity of the party involved' (vague which party)."),
    "qa-0063-list_blotter_by_book_cpty_date": ("low", "constraint_drift",
        "'book RATES' glossed 'RATES table', counterparty glossed 'account'; all three anchors (RATES, name, date) retained verbatim."),
    "qa-0104-list_blotter_by_book_cpty_date": ("low", "constraint_drift",
        "'book RATES' glossed 'RATES table', counterparty -> 'counterpart'; anchors retained."),
    "qa-0034-list_ins_by_sector_ccy": ("low", "grammar",
        "'denominated in EUR' -> 'have an exchange rate currency of EUR' (non-standard phrasing; EUR retained)."),
    "qa-0148-list_ts_by_product_ccy": ("low", "grammar",
        "'denominated in EUR' -> 'have an exchange rate denominated in Euros' (awkward; 'Euros' retains the EUR anchor)."),
}


def main() -> int:
    local = json.load(open(LOCAL))
    by_id = {r["id"]: r for r in local["items"]}
    judge = json.load(open(JUDGE)) if os.path.exists(JUDGE) else {"verdicts": []}
    jver = {v["id"]: v for v in judge.get("verdicts", [])}

    n = local["n_items"]
    # ---- judge aggregate (noisy 8B signal) ----
    valid = [v for v in jver.values() if not v.get("judge_inconclusive")]
    inconclusive = sum(1 for v in jver.values() if v.get("judge_inconclusive"))
    pass_all4 = sum(1 for v in valid if v["grammatical"] and v["unambiguous"]
                    and v["answerable"] and v["no_leakage"])
    fail_amb = sum(1 for v in valid if not v["unambiguous"])
    fail_unans = sum(1 for v in valid if not v["answerable"])
    fail_leak = sum(1 for v in valid if not v["no_leakage"])
    judge_pass_rate = round(pass_all4 / len(valid), 4) if valid else None

    # ---- counts over ALL 150 (severity = curated; clean = no defect) ----
    sev = {"high": 0, "medium": 0, "low": 0}
    by_defect: Counter = Counter()
    by_fam: Counter = Counter()
    by_atype: Counter = Counter()
    defects = []
    for qid, (s, dtype, detail) in CURATED.items():
        r = by_id[qid]
        sev[s] += 1
        by_defect[dtype] += 1
        by_fam[r["family"]] += 1
        by_atype[r["answer_type"]] += 1
        jr = jver.get(qid, {})
        ev = {"question": r["question"], "template_question": r["template_question"]}
        if not jr.get("judge_inconclusive"):
            ev["judge_reason"] = jr.get("reason", "")
            ev["judge_flags"] = {k: jr.get(k) for k in
                                 ("grammatical", "unambiguous", "answerable", "no_leakage")}
        defects.append({"item_id": qid, "severity": s, "defect_type": dtype,
                        "detail": detail, "evidence": ev})

    clean = n - sum(sev.values())
    sev_rank = {"high": 0, "medium": 1, "low": 2}
    defects.sort(key=lambda d: (sev_rank[d["severity"]], d["item_id"]))

    payload = {
        "dimension": "well_formed",
        "n_items": n,
        "method": (
            "Three passes: (1) programmatic regex checks for template artifacts, "
            "encoding/control chars, malformation and gold-answer leakage on all 150 "
            "stored questions; (2) template-diff: reconstructed each item's deterministic "
            "template question from generating_intent + params re-derived from the gold "
            "source rows in the canonical corpus (corpus_hash match confirmed), diffed vs "
            "the stored question to split 45 template-phrased (clean by construction) from "
            "105 LLM-rephrased, then manually reviewed every rephrased pair for dropped/"
            "added constraints (anchor-value survival is auto-checked; semantic drift is "
            "manual); (3) a llama3:8b judge on node1 scored 4 binary criteria per question "
            "(temperature 0, format=schema). The 8B judge is NOISY per-item (it marked a "
            "clearly grammatical question ungrammatical and conflated the word 'percentage' "
            "with answer-leakage), so it is used only for the aggregate pass-rate + as a "
            "cross-check; severity is driven by the template-diff, not the judge."
        ),
        "counts": {
            "clean": clean,
            "high": sev["high"], "medium": sev["medium"], "low": sev["low"],
            "by_defect_type": dict(by_defect),
            "by_family": dict(by_fam),
            "by_answer_type": dict(by_atype),
        },
        "metrics": {
            "n_programmatic_defects": local["n_programmatic_defects"],
            "n_template_constraint_drift": len(CURATED),
            "n_constraint_drift_defecttype": sum(1 for v in CURATED.values()
                                                 if v[1] == "constraint_drift"),
            "n_rephrased_total": local["n_rephrased"],
            "n_template_phrased": local["n_template_phrased"],
            "judge_model": judge.get("model"),
            "judge_pass_all4_rate": judge_pass_rate,
            "judge_pass_all4_n": pass_all4,
            "judge_valid_n": len(valid),
            "judge_fail_ambiguous": fail_amb,
            "judge_fail_unanswerable": fail_unans,
            "judge_fail_leakage": fail_leak,
            "judge_inconclusive": inconclusive,
        },
        "defects": defects,
        "summary": (
            f"All 150 questions are mechanically clean: 0 template artifacts, 0 encoding/"
            f"control-char issues, 0 malformation, 0 gold-answer leakage, and the "
            f"corpus_hash matches so every reconstructed template question is valid. The "
            f"45 deterministic-template questions are well-formed by construction. Among the "
            f"105 LLM-rephrased questions, {sum(sev.values())} drifted: the systemic defect "
            f"is the phrasing model inventing WRONG glosses for domain acronyms/codes that "
            f"are NOT param-anchors (so the generation gate, which only checks param values, "
            f"missed them) -- most damaging is CSA (Credit Support Annex) rendered as "
            f"'Custodial Account'/'Centralized Securities Agreement'/'Collective Security "
            f"Agreement'/'Canadian Securities Administrator', and MIC code XTSE glossed as two "
            f"different fabricated exchanges. {sev['high']} are high (CSA acronym dropped for a "
            f"fabricated concept absent from the corpus), {sev['medium']} medium, {sev['low']} "
            f"low. No rephrasing changed the corpus-derived gold value itself."
        ),
        "remediation": [
            {"rank": 1, "severity": "high", "action":
             "Re-phrase or revert to deterministic template the 3 high + 4 CSA-gloss medium items "
             "(qa-0033/0064/0125/0075/0120/0006/0143): never let the model expand 'CSA' -> always "
             "keep 'CSA' or 'Credit Support Annex'.",
             "rationale": "Fabricated acronym glosses make the question ask about a concept absent "
             "from the corpus, so a correct grounded answer is unreachable and the item mis-scores."},
            {"rank": 2, "severity": "medium", "action":
             "Harden the generation gate in eval/qa/generate.py::_phrase_with_llm: in addition to "
             "param-value survival, (a) forbid the model from expanding/glossing any acronym or code "
             "not present in the template, and (b) add an anti-gloss check that rejects a rephrasing "
             "introducing a parenthetical full-name for a code/acronym, OR pin a glossary "
             "(CSA=Credit Support Annex, MIC codes left bare).",
             "rationale": "The anchor gate only checks param VALUES; descriptive field nouns, units "
             "and acronyms are unprotected, which is exactly where every drift entered."},
            {"rank": 3, "severity": "low", "action":
             "Spot-fix the low-severity semantic drifts (MTA 'lowest amount transferable', country "
             "'headquartered where', MIC fabricated names, 'party involved') or accept as paraphrase "
             "noise; consider raising the template-phrased fraction above 30% for the highest-value "
             "fields.",
             "rationale": "These keep the gold recoverable but slightly under-specify the asked field "
             "or expected granularity; cheap to fix and they reduce free-text scoring variance."},
        ],
    }
    json.dump(payload, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"clean={clean} high={sev['high']} med={sev['medium']} low={sev['low']}")
    print(f"by_defect={dict(by_defect)} by_family={dict(by_fam)} by_atype={dict(by_atype)}")
    print(f"judge pass_all4_rate={judge_pass_rate} (valid={len(valid)}) "
          f"amb={fail_amb} unans={fail_unans} leak={fail_leak} inconc={inconclusive}")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
