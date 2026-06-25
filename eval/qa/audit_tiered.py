"""Sprint 17 Stage A — audit of ``eval/qa/dataset_tiered.jsonl``.

Proves, programmatically, the contract from the sprint brief and writes
``eval/qa/review/s17_audit.{json,md}``:

  * exactly 750 records, exactly 5 per base, all 150 base_ids present + paired;
  * tiers 1-4 ``gold_answer`` / ``gold_source_uids`` / ``gold_source_extract`` are
    **byte-identical to the base item** (deep diff);
  * the entity name/ID (every template param) survives **verbatim** in tiers 1-4;
  * each ``unanswerable`` concept is grep- + synonym-verified **absent** from corpus;
  * ``well_formed`` == the reconstructed deterministic template (intent + params);
  * ``corpus_hash`` == ``85e1250b97c4b0b6`` on every record; base md5 reported;
  * (optional, ``--llm-spotcheck`` on node1) a ~15 vague + ~15 lazy answerability
    spot-check with the local 8B.

Core checks are deterministic (laptop-runnable). Run ``--llm-spotcheck`` on node1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.qa.execute import load_records, corpus_hash               # noqa: E402
from eval.qa import gen_tiered as G                                 # noqa: E402

EXPECT_HASH = "85e1250b97c4b0b6"
EXPECT_BASE_MD5 = "7fc324f0a6bcd3c4e801f166cf1aceb6"
TIERS = set(G.TIERS)
COPY_TIERS = ["hinted", "well_formed", "vague", "lazy"]
CARRY = ("answer_type", "answer_unit", "family", "difficulty",
         "generating_intent", "tolerance", "corpus_hash")


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def jdiff(a, b) -> bool:
    """Deep equality via canonical JSON (handles dict/list ordering of values)."""
    return json.dumps(a, sort_keys=True, ensure_ascii=False) == \
           json.dumps(b, sort_keys=True, ensure_ascii=False)


def run_audit(base_path: Path, tiered_path: Path, data_dir=None,
              llm_spotcheck: bool = False, model: str = "llama3:latest") -> dict:
    records = load_records(data_dir)
    chash = corpus_hash(records)
    uid2rec = {r["row_uid"]: r for r in records}
    probe = G.CorpusProbe(records)

    base_items = [json.loads(l) for l in open(base_path) if l.strip()]
    base_by_id = {b["id"]: b for b in base_items}
    tiered = [json.loads(l) for l in open(tiered_path) if l.strip()]

    report: dict = {
        "tiered_path": str(tiered_path),
        "base_path": str(base_path),
        "corpus_hash_recomputed": chash,
        "corpus_hash_expected": EXPECT_HASH,
        "corpus_hash_ok": chash == EXPECT_HASH,
        "base_md5": md5(base_path),
        "base_md5_expected": EXPECT_BASE_MD5,
        "base_md5_unchanged": md5(base_path) == EXPECT_BASE_MD5,
        "n_tiered": len(tiered),
        "n_base": len(base_items),
        "checks": {},
        "failures": [],
    }
    fails: list[str] = report["failures"]

    # ---- 1. counts + pairing ----------------------------------------------- #
    report["checks"]["n_records_eq_750"] = (len(tiered) == 750)
    if len(tiered) != 750:
        fails.append(f"record count {len(tiered)} != 750")

    by_base: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in tiered:
        by_base[r["base_id"]][r["phrasing_tier"]] = r
    report["checks"]["n_base_groups_eq_150"] = (len(by_base) == 150)
    if len(by_base) != 150:
        fails.append(f"distinct base_id groups {len(by_base)} != 150")

    all_paired = all(set(g.keys()) == TIERS for g in by_base.values())
    report["checks"]["all_5_tiers_per_base"] = all_paired
    for bid, g in by_base.items():
        if set(g.keys()) != TIERS:
            fails.append(f"{bid}: tiers {sorted(g.keys())} != {sorted(TIERS)}")

    missing = sorted(set(base_by_id) - set(by_base))
    report["checks"]["all_150_base_ids_present"] = (not missing)
    if missing:
        fails.append(f"missing base_ids: {missing[:5]} (+{len(missing)-5})")

    # ---- 2. corpus_hash on every record ------------------------------------ #
    bad_hash = [r["id"] for r in tiered if r.get("corpus_hash") != EXPECT_HASH]
    report["checks"]["corpus_hash_on_every_record"] = (not bad_hash)
    if bad_hash:
        fails.append(f"{len(bad_hash)} records with wrong corpus_hash")

    # ---- 3-6. per-base deep checks ----------------------------------------- #
    n_wf_match = n_gold_pinned = n_anchor_ok = n_carry_ok = 0
    n_uns_absent = n_uns_refusal = 0
    uns_evidence: list[dict] = []
    anchor_fail_examples: list[dict] = []

    for bid, base in base_by_id.items():
        g = by_base.get(bid, {})
        if set(g.keys()) != TIERS:
            continue
        try:
            params, t = G.derive_params(base, uid2rec)
        except Exception as e:
            fails.append(f"{bid}: param re-derivation failed: {e}")
            continue
        anchors = G.anchors_of(params)
        wf_reconstructed = G.fill_template(t.question, params)

        # 5. well_formed == reconstructed template
        if g["well_formed"]["question"] == wf_reconstructed:
            n_wf_match += 1
        else:
            fails.append(f"{bid}: well_formed != reconstructed template")

        # carry-through metadata on all 5 tiers
        carry_ok = True
        for tier, rec in g.items():
            for k in CARRY:
                if rec.get(k) != base.get(k) and k != "corpus_hash":
                    carry_ok = False
                    fails.append(f"{bid}/{tier}: carry field {k} drifted")
                    break
        n_carry_ok += int(carry_ok)

        # 2. gold pinned + 3. anchors verbatim on tiers 1-4
        gold_ok = anchor_ok = True
        for tier in COPY_TIERS:
            rec = g[tier]
            if not (jdiff(rec["gold_answer"], base["gold_answer"]) and
                    jdiff(rec["gold_source_uids"], base["gold_source_uids"]) and
                    jdiff(rec.get("gold_source_extract") or {},
                          base.get("gold_source_extract") or {})):
                gold_ok = False
                fails.append(f"{bid}/{tier}: gold drifted from base")
            if not G.all_anchors_present(rec["question"], anchors):
                anchor_ok = False
                miss = [a for a in anchors if a not in rec["question"]]
                if len(anchor_fail_examples) < 20:
                    anchor_fail_examples.append(
                        {"id": rec["id"], "missing": miss, "q": rec["question"]})
                fails.append(f"{bid}/{tier}: anchor(s) {miss} not verbatim")
        n_gold_pinned += int(gold_ok)
        n_anchor_ok += int(anchor_ok)

        # 4. unanswerable absence + refusal gold
        u = g["unanswerable"]
        concept = u.get("unanswerable_concept", "")
        ok, why = probe.absent(concept)
        if ok:
            n_uns_absent += 1
        else:
            fails.append(f"{bid}/unanswerable: concept {concept!r} NOT absent ({why})")
        refusal_ok = (jdiff(u["gold_answer"], {"insufficient_context": True})
                      and u["gold_source_uids"] == []
                      and (u.get("gold_source_extract") or {}) == {}
                      and G.all_anchors_present(u["question"], anchors))
        if refusal_ok:
            n_uns_refusal += 1
        else:
            fails.append(f"{bid}/unanswerable: refusal-gold/anchor malformed")
        if len(uns_evidence) < 200:
            uns_evidence.append({
                "id": u["id"], "concept": concept, "absent": ok, "why": why,
                "question": u["question"],
            })

    report["checks"]["well_formed_eq_template_150"] = (n_wf_match == 150)
    report["checks"]["tiers1_4_gold_pinned_150"] = (n_gold_pinned == 150)
    report["checks"]["entity_anchor_verbatim_150"] = (n_anchor_ok == 150)
    report["checks"]["carry_metadata_pinned_150"] = (n_carry_ok == 150)
    report["checks"]["unanswerable_all_absent_150"] = (n_uns_absent == 150)
    report["checks"]["unanswerable_refusal_gold_150"] = (n_uns_refusal == 150)
    report["counts"] = {
        "well_formed_match": n_wf_match, "gold_pinned": n_gold_pinned,
        "anchor_ok": n_anchor_ok, "carry_ok": n_carry_ok,
        "unanswerable_absent": n_uns_absent, "unanswerable_refusal": n_uns_refusal,
    }
    report["anchor_fail_examples"] = anchor_fail_examples
    report["unanswerable_evidence"] = uns_evidence

    # phrasing-source distribution (how many needed deterministic repair)
    src = Counter()
    for r in tiered:
        if r["phrasing_tier"] in ("vague", "lazy", "unanswerable"):
            src[(r["phrasing_tier"], r.get("phrasing_source", "?"))] += 1
    report["phrasing_source"] = {f"{a}:{b}": n for (a, b), n in sorted(src.items())}
    hint_modes = Counter(r.get("hint", "n/a") for r in tiered
                         if r["phrasing_tier"] == "hinted")
    report["hint_modes"] = {"expanded": sum(n for h, n in hint_modes.items() if h != "none"),
                            "none": hint_modes.get("none", 0)}

    # side-by-side of 5 tiers for one example (CSA/Halcyon if present, else first)
    example_bid = next((b for b in base_by_id if b.startswith("qa-0033")), None) \
        or sorted(by_base)[0]
    report["example_sidebyside"] = {
        "base_id": example_bid,
        "tiers": {tier: by_base[example_bid][tier]["question"] for tier in G.TIERS},
        "unanswerable_concept": by_base[example_bid]["unanswerable"].get("unanswerable_concept"),
        "gold_answer_base": base_by_id[example_bid]["gold_answer"],
    }

    # ---- 7. LLM answerability spot-check (optional; node1) ------------------ #
    if llm_spotcheck:
        report["llm_spotcheck"] = _llm_spotcheck(by_base, base_by_id, uid2rec, model)

    report["all_core_checks_pass"] = all(report["checks"].values())
    report["n_failures"] = len(fails)
    return report


def _llm_spotcheck(by_base, base_by_id, uid2rec, model: str) -> dict:
    """Sample ~15 vague + ~15 lazy, ask the 8B if each still points at the gold row."""
    import ollama
    from pydantic import BaseModel

    class Verdict(BaseModel):
        answerable_from_row: bool
        refers_to_this_entity: bool

    rng = random.Random(17)
    bids = sorted(by_base)
    sample = rng.sample(bids, min(30, len(bids)))
    out = {"vague": {"yes": 0, "n": 0, "items": []},
           "lazy": {"yes": 0, "n": 0, "items": []}}
    for tier in ("vague", "lazy"):
        picks = sample[:15] if tier == "vague" else sample[15:30]
        for bid in picks:
            rec = by_base[bid][tier]
            base = base_by_id[bid]
            extract = "\n".join((base.get("gold_source_extract") or {}).values())
            sys_p = ("You judge whether a user question can be answered from ONE database "
                     "row and refers to that row's entity. Respond JSON "
                     '{"answerable_from_row": bool, "refers_to_this_entity": bool}.')
            usr = f"DATABASE ROW:\n{extract}\n\nUSER QUESTION:\n{rec['question']}"
            try:
                resp = ollama.chat(model=model,
                                   messages=[{"role": "system", "content": sys_p},
                                             {"role": "user", "content": usr}],
                                   format=Verdict.model_json_schema(),
                                   options={"temperature": 0, "num_ctx": 2048})
                v = Verdict.model_validate_json(resp["message"]["content"])
                yes = bool(v.answerable_from_row and v.refers_to_this_entity)
            except Exception as e:
                yes = False
                v = None
            out[tier]["n"] += 1
            out[tier]["yes"] += int(yes)
            out[tier]["items"].append({"id": rec["id"], "q": rec["question"], "ok": yes})
    for tier in out:
        n = out[tier]["n"]
        out[tier]["yes_rate"] = round(out[tier]["yes"] / n, 3) if n else None
    return out


# --------------------------------------------------------------------------- #
def write_markdown(report: dict, md_path: Path) -> None:
    c = report["checks"]
    ex = report["example_sidebyside"]
    lines = [
        "# Sprint 17 Stage A — Tiered QA dataset audit",
        "",
        f"**Tiered dataset:** `{report['tiered_path']}` — {report['n_tiered']} records",
        f"**Base dataset:** `{report['base_path']}` — {report['n_base']} items",
        f"**corpus_hash:** `{report['corpus_hash_recomputed']}` "
        f"(expected `{report['corpus_hash_expected']}`) — "
        f"{'OK' if report['corpus_hash_ok'] else 'MISMATCH'}",
        f"**base md5:** `{report['base_md5']}` "
        f"({'UNCHANGED' if report['base_md5_unchanged'] else 'CHANGED!'})",
        "",
        f"## Verdict: {'ALL CORE CHECKS PASS' if report['all_core_checks_pass'] else 'FAILURES PRESENT'} "
        f"({report['n_failures']} failures)",
        "",
        "| check | result |",
        "|---|---|",
    ]
    for k, v in c.items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    cnt = report["counts"]
    lines += [
        "",
        "## Counts (out of 150 base items)",
        f"- well_formed == reconstructed template: **{cnt['well_formed_match']}/150**",
        f"- tiers 1-4 gold pinned (answer+uids+extract identical to base): **{cnt['gold_pinned']}/150**",
        f"- entity anchors survive verbatim in tiers 1-4: **{cnt['anchor_ok']}/150**",
        f"- carry-through metadata pinned: **{cnt['carry_ok']}/150**",
        f"- unanswerable concept grep+synonym ABSENT: **{cnt['unanswerable_absent']}/150**",
        f"- unanswerable refusal-gold well-formed: **{cnt['unanswerable_refusal']}/150**",
        "",
        "## Phrasing provenance (vague/lazy/unanswerable)",
    ]
    for k, v in report["phrasing_source"].items():
        lines.append(f"- {k}: {v}")
    lines += [
        f"- hinted expanded: {report['hint_modes']['expanded']} · hint=none: {report['hint_modes']['none']}",
        "",
        f"## Side-by-side — `{ex['base_id']}` (gold answer: `{ex['gold_answer_base']}`)",
    ]
    for tier in G.TIERS:
        lines.append(f"- **{tier}**: {ex['tiers'][tier]}")
    lines.append(f"- *(unanswerable substitutes the absent concept "
                 f"`{ex['unanswerable_concept']}`)*")

    if "llm_spotcheck" in report:
        sc = report["llm_spotcheck"]
        lines += ["", "## LLM answerability spot-check (8B on node1)",
                  f"- vague: {sc['vague']['yes']}/{sc['vague']['n']} "
                  f"still point at gold (yes_rate={sc['vague']['yes_rate']})",
                  f"- lazy:  {sc['lazy']['yes']}/{sc['lazy']['n']} "
                  f"still point at gold (yes_rate={sc['lazy']['yes_rate']})"]

    if report["failures"]:
        lines += ["", "## Failures (first 30)"]
        for f in report["failures"][:30]:
            lines.append(f"- {f}")
    md_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=str(G.BASE_DATASET))
    ap.add_argument("--tiered", default=str(G.OUT_DATASET))
    ap.add_argument("--out-json", default=str(REPO / "eval/qa/review/s17_audit.json"))
    ap.add_argument("--out-md", default=str(REPO / "eval/qa/review/s17_audit.md"))
    ap.add_argument("--llm-spotcheck", action="store_true",
                    help="run the 8B answerability spot-check (node1)")
    ap.add_argument("--model", default="llama3:latest")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    report = run_audit(Path(args.base), Path(args.tiered), args.data_dir,
                       llm_spotcheck=args.llm_spotcheck, model=args.model)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    write_markdown(report, Path(args.out_md))

    print(f"corpus_hash_ok={report['corpus_hash_ok']}  "
          f"base_md5_unchanged={report['base_md5_unchanged']}  "
          f"n_tiered={report['n_tiered']}")
    print(f"core checks pass: {report['all_core_checks_pass']}  "
          f"failures: {report['n_failures']}")
    for k, v in report["checks"].items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"-> {args.out_json}\n-> {args.out_md}")
    return 0 if report["all_core_checks_pass"] and report["n_failures"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
