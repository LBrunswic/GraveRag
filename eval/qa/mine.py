"""Agentic QA mining: a local LLM PROPOSES questions, the corpus VERIFIES the gold.

This is the corpus-mining counterpart to the templated generator (``eval/qa/intents.py``
+ ``execute.py``). Where that path enumerates hand-written ``IntentTemplate``s, this one
lets a local Ollama model *read a row and discover natural questions* about it — which
field is worth asking, and how a trader/lawyer would phrase it (slang included). But the
**gold answer is never taken from the LLM**.

To stay reliable, the harness owns the two things a small model gets wrong:

  * **anchoring** — the harness picks the row's *unique identifier* (the minimal field /
    field-pair that resolves to exactly ONE row in the family, preferring a human-readable
    name over an opaque id) and requires the model to embed that phrase verbatim. So every
    mined question is answerable and points at exactly one row.
  * **the answer** — read straight from the row's canonical ``fields[answer_field]``, typed
    (number/date/bool/text), and the question is rejected if that value leaks into it.

The model only chooses *what to ask* and *how to word it*; the value is computed from the
data — the same guarantee the templated path gives, applied to LLM-discovered questions.

v1 scope = single-row ``lookup`` + ``free_text`` questions (covers every onboarded
dataset). List/table/multi-hop mining is a documented follow-up.

Usage (run inside the ``tabcl`` conda env):
    python -m eval.qa.mine --family fund_fee --out eval/qa/datasets/fund_fee.jsonl --n 80
    python -m eval.qa.mine --family glossary --out /tmp/g.jsonl --no-llm   # deterministic
    python -m eval.qa.mine --verify --out eval/qa/datasets/fund_fee.jsonl  # re-check gold
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rag.ingest.spreadsheet_loader import parse_number          # noqa: E402
from rag.ontology import (                                      # noqa: E402
    DATE_FIELDS, NUMERIC_FIELDS, FREE_TEXT_FIELDS,
)
from eval.qa.execute import (                                   # noqa: E402
    load_records, corpus_hash, parse_bool, _present, _group, _ISO_RE, FT_MIN_LEN,
)
from eval.qa.schema import QAItem                               # noqa: E402

DEFAULT_MODEL = os.environ.get("TABCL_MINE_MODEL", "llama3.2:3b")

# Field-name hints for picking a row's identifier: prefer a readable NAME over an opaque ID.
NAME_HINTS = ("name", "title", "term", "legal_name")
ID_HINTS = ("id", "lei", "isin", "cusip", "figi", "ticker", "symbol", "adsh")
_BOOL_TOKENS = {"y", "n", "yes", "no", "true", "false"}
_NUM_RE = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")
_NUMERIC_STR_RE = re.compile(r"^[\$£€]?[+-]?[\d,]*\.?\d+%?$")


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _canon(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _contains(question: str, value) -> bool:
    """True if ``value`` appears in ``question`` (case-insensitive, then alnum-canonical)."""
    v = str(value).strip()
    if not v:
        return False
    if v.lower() in question.lower():
        return True
    cv = _canon(v)
    return bool(cv) and cv in _canon(question)


def _present_fields(record: dict) -> dict[str, str]:
    """Non-null ``field -> str(value)`` for one row (the LLM sees only these)."""
    return {k: str(v).strip() for k, v in record["fields"].items() if _present(v)}


def _infer_answer_type(field: str, value) -> str:
    """Type the gold from the field + value (never from the LLM)."""
    s = str(value).strip()
    if field in DATE_FIELDS and _ISO_RE.match(s):
        return "date"
    if _ISO_RE.match(s):
        return "date"
    if field in FREE_TEXT_FIELDS:
        return "text"
    if field in NUMERIC_FIELDS and parse_number(s) is not None:
        return "number"
    if s.lower() in _BOOL_TOKENS:
        return "bool"
    if field not in NUMERIC_FIELDS and parse_number(s) is not None \
            and _NUMERIC_STR_RE.match(s):
        return "number"
    return "text"


def _value_leaks(question: str, gold, atype: str) -> bool:
    """True if the gold answer is visible in the question (would make it trivial)."""
    if atype == "number":
        g = float(gold)
        for m in _NUM_RE.finditer(question):
            n = parse_number(m.group(0))
            if n is not None and abs(float(n) - g) <= max(1e-6 * abs(g), 1e-9):
                return True
        return False
    if atype == "date":
        return str(gold) in question
    if atype == "text":
        cg = _canon(gold)
        return len(cg) >= 3 and cg in _canon(question)
    return False        # bool: yes/no may appear legitimately -> never treat as leak


def _tolerance(field: str) -> float:
    fl = field.lower()
    rate_like = ("rate", "ratio", "pct", "percent", "fee", "spread", "bps",
                 "coupon", "dv01", "cs01", "delta", "waiver", "example")
    return 1e-3 if any(k in fl for k in rate_like) else 1e-4


def _unit(field: str, record: dict, atype: str) -> Optional[str]:
    if atype != "number":
        return None
    fl = field.lower()
    if "bps" in fl or "spread" in fl:
        return "bps"
    if any(k in fl for k in ("ratio", "pct", "percent", "fee", "rate", "waiver")):
        return "%"
    for cf in ("currency", "base_currency"):
        v = record["fields"].get(cf)
        if _present(v):
            return str(v)
    return None


# --------------------------------------------------------------------------- #
# anchor selection: the minimal UNIQUE identifier of a row (harness-owned)
# --------------------------------------------------------------------------- #
def _row_unique_by(record: dict, fields: list[str], fam_rows: list[dict],
                   cache: dict) -> bool:
    akey = tuple(fields)
    groups = cache.get(akey)
    if groups is None:
        groups = _group(fam_rows, akey)
        cache[akey] = groups
    bucket = groups.get(tuple(str(record["fields"][f]) for f in fields), [])
    return len(bucket) == 1 and bucket[0]["row_uid"] == record["row_uid"]


def _constant_fields(fam_rows: list[dict]) -> set[str]:
    """Fields that are constant (or absent) across the family — useless as answers.

    A question whose answer is the same for every row (e.g. ``source = 'CFTC
    Glossary'``) is trivially guessable and usually a mis-fit; we never let those be
    the ``answer_field``.
    """
    from collections import defaultdict
    vals: dict[str, set] = defaultdict(set)
    for r in fam_rows:
        for kk, vv in r["fields"].items():
            if _present(vv):
                vals[kk].add(str(vv))
    return {kk for kk, s in vals.items() if len(s) <= 1}


def _pick_anchor(record: dict, fam_rows: list[dict],
                 cache: dict) -> Optional[list[str]]:
    """Smallest field-set that uniquely identifies this row, preferring a readable name."""
    present = [f for f in record["fields"] if _present(record["fields"][f])]
    name_like = [f for f in present if any(h in f.lower() for h in NAME_HINTS)]
    id_like = [f for f in present
               if f not in name_like and any(h in f.lower() for h in ID_HINTS)]

    def uniq(fs):
        return _row_unique_by(record, fs, fam_rows, cache)

    # Prefer readable + small anchors: name single -> name pair -> id single ->
    # id pair -> any single -> any pair. (deal_point's key is an id-pair like
    # (agreement_id, deal_point); legal_clause's is (contract_title, clause_category).)
    for f in name_like:                                   # 1) readable single
        if uniq([f]):
            return [f]
    for a in name_like:                                   # 2) readable pair
        for b in present:
            if b != a and uniq([a, b]):
                return [a, b]
    for f in id_like:                                     # 3) id single
        if uniq([f]):
            return [f]
    for a in id_like:                                     # 4) id pair
        for b in present:
            if b != a and uniq([a, b]):
                return [a, b]
    for f in present:                                     # 5) any single
        if f not in name_like and f not in id_like and uniq([f]):
            return [f]
    for i, a in enumerate(present):                       # 6) any pair (bounded)
        for b in present[i + 1:]:
            if uniq([a, b]):
                return [a, b]
    return None


# --------------------------------------------------------------------------- #
# proposal: the LLM discovers which field to ask + how to phrase it
# --------------------------------------------------------------------------- #
_PROPOSE_SYS = (
    "You write natural questions a finance/legal professional would ask about ONE "
    "spreadsheet row. You receive the row's fields and the row's UNIQUE IDENTIFIER "
    "phrase. For EACH question you MUST:\n"
    "  - include the identifier phrase EXACTLY/verbatim, so the question points to this "
    "row;\n"
    "  - choose ONE `answer_field` from the allowed list whose value answers it;\n"
    "  - NOT state, reveal, paraphrase, or hint at the answer value anywhere;\n"
    "  - never invent facts not in the row.\n"
    "Vary the wording naturally (how a trader or lawyer would actually ask). "
    "Respond with JSON only matching the schema."
)


def _propose_llm(record: dict, family: str, anchor_fields: list[str],
                 anchor_phrase: str, model: str, k: int, temperature: float,
                 excluded: set[str] = frozenset()):
    """Return a list of objects with .question/.answer_field (or [] on failure)."""
    try:
        import ollama
        from pydantic import BaseModel

        class MinedQuestion(BaseModel):
            question: str
            answer_field: str

        class MinedBatch(BaseModel):
            questions: list[MinedQuestion]

        fields = _present_fields(record)
        answerable = [f for f in fields
                      if f not in anchor_fields and f not in excluded]
        if not answerable:
            return []
        field_lines = "\n".join(f"  {kk}: {vv}" for kk, vv in fields.items())
        user = (
            f"TABLE FAMILY: {family}\n"
            f"ROW FIELDS:\n{field_lines}\n\n"
            f"UNIQUE IDENTIFIER PHRASE (put this verbatim in every question): "
            f"{anchor_phrase}\n"
            f"Allowed answer_field values: {', '.join(answerable)}\n\n"
            f"Propose {k} diverse, natural questions about THIS row. Each must contain "
            f"the identifier phrase verbatim, be answerable by exactly one answer_field, "
            f"and must NOT reveal the answer. "
            f"JSON {{\"questions\":[{{\"question\":..,\"answer_field\":..}}]}}."
        )
        resp = ollama.chat(
            model=model,
            messages=[{"role": "system", "content": _PROPOSE_SYS},
                      {"role": "user", "content": user}],
            format=MinedBatch.model_json_schema(),
            options={"temperature": temperature, "num_ctx": 4096, "num_predict": 700},
        )
        return MinedBatch.model_validate_json(resp["message"]["content"]).questions
    except Exception as e:                       # ollama down / bad JSON / validation
        print(f"[mine] LLM propose failed ({type(e).__name__}: {e})")
        return []


class _DetQ:
    """Deterministic stand-in for a proposed question (--no-llm mode)."""
    def __init__(self, question: str, answer_field: str):
        self.question = question
        self.answer_field = answer_field


def _propose_templated(record: dict, anchor_fields: list[str], anchor_phrase: str,
                       k: int, excluded: set[str] = frozenset()) -> list[_DetQ]:
    """Deterministic proposals (no Ollama): one per non-anchor field."""
    out: list[_DetQ] = []
    for f in _present_fields(record):
        if f in anchor_fields or f in excluded or len(out) >= k:
            continue
        out.append(_DetQ(f"What is the {f.replace('_', ' ')} of {anchor_phrase}?", f))
    return out


# --------------------------------------------------------------------------- #
# verification: build a QAItem only if the gold is corpus-derived + clean
# --------------------------------------------------------------------------- #
def _verify(record: dict, question: str, answer_field: str, anchors: list[str],
            chash: str, family: str, idx: int, seed: int,
            discards: Counter, excluded: set[str] = frozenset()) -> Optional[QAItem]:
    fields = record["fields"]
    af = (answer_field or "").strip()
    if af not in fields or not _present(fields.get(af)):
        discards["bad_or_null_answer_field"] += 1
        return None
    if af in anchors:
        discards["answer_is_anchor"] += 1
        return None
    if af in excluded:
        discards["constant_answer_field"] += 1
        return None

    raw = fields[af]
    atype = _infer_answer_type(af, raw)
    if atype == "number":
        g = parse_number(raw)
        if g is None:
            discards["unparseable_number"] += 1
            return None
        gold = float(g)
    elif atype == "date":
        s = str(raw).strip()
        if not _ISO_RE.match(s):
            discards["bad_date"] += 1
            return None
        gold = s
    elif atype == "bool":
        b = parse_bool(raw)
        if b is None:
            discards["bad_bool"] += 1
            return None
        gold = b
    else:
        gold = str(raw).strip()
        if af in FREE_TEXT_FIELDS and len(gold) < FT_MIN_LEN:
            discards["free_text_too_short"] += 1
            return None
        if not gold:
            discards["empty_text"] += 1
            return None

    q = (question or "").strip()
    if len(q) < 8:
        discards["question_too_short"] += 1
        return None
    if not all(_contains(q, fields[a]) for a in anchors):
        discards["anchor_not_in_question"] += 1
        return None
    if _value_leaks(q, gold, atype):
        discards["answer_leak"] += 1
        return None

    return QAItem(
        id=f"qa-mine-{family}-{idx:04d}",
        question=q,
        answer_type=atype,
        gold_answer=gold,
        gold_source_uids=[record["row_uid"]],
        family=family,
        answer_unit=_unit(af, record, atype),
        tolerance=_tolerance(af) if atype == "number" else 0.0,
        difficulty="medium",
        generating_intent=f"mined:{family}:{af}",
        corpus_hash=chash,
        seed=seed,
    )


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def mine_family(family: str, *, data_dir: Optional[str], model: str, use_llm: bool,
                k: int, max_rows: int, n: Optional[int], seed: int,
                temperature: float) -> tuple[list[QAItem], Counter]:
    records = load_records(data_dir)
    chash = corpus_hash(records)
    fam_rows = [r for r in records if r["table_family"] == family]
    if not fam_rows:
        fams = sorted({r["table_family"] for r in records})
        raise SystemExit(f"[mine] no rows for family {family!r}. Present: {fams}")

    rng = random.Random(seed)
    rows = fam_rows[:]
    rng.shuffle(rows)
    rows = rows[:max_rows]
    print(f"[mine] family={family}  fam_rows={len(fam_rows)}  "
          f"proposing over {len(rows)} rows  (llm={use_llm}, model={model})")

    excluded = _constant_fields(fam_rows)
    if excluded:
        print(f"[mine] constant fields excluded as answers: {sorted(excluded)}")

    cache: dict = {}
    items: list[QAItem] = []
    seen: set[tuple] = set()                       # (row_uid, answer_field) de-dup
    discards: Counter = Counter()
    idx = 0
    for r in rows:
        anchors = _pick_anchor(r, fam_rows, cache)
        if not anchors:
            discards["no_unique_anchor"] += 1
            continue
        anchor_phrase = " / ".join(str(r["fields"][a]) for a in anchors)
        proposals = (_propose_llm(r, family, anchors, anchor_phrase, model, k,
                                  temperature, excluded) if use_llm
                     else _propose_templated(r, anchors, anchor_phrase, k, excluded))
        for mq in proposals:
            key = (r["row_uid"], (mq.answer_field or "").strip())
            if key in seen:
                discards["dup_same_row_field"] += 1
                continue
            item = _verify(r, mq.question, mq.answer_field, anchors, chash,
                           family, idx, seed, discards, excluded)
            if item is not None:
                seen.add(key)
                items.append(item)
                idx += 1

    rng.shuffle(items)
    if n is not None and len(items) > n:
        items = items[:n]
    for i, it in enumerate(items):                 # stable ids after sampling
        it.id = f"qa-mine-{family}-{i:04d}"
    return items, discards


def write_dataset(items: list[QAItem], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        for it in items:
            fh.write(it.to_json() + "\n")


def _typed_equal(a, b, atype: str, tol: float) -> bool:
    if atype == "number":
        try:
            x, y = float(a), float(b)
        except (TypeError, ValueError):
            return False
        return abs(x - y) <= max(tol * abs(y), 1e-9)
    if atype == "bool":
        return bool(a) == bool(b)
    return str(a).strip() == str(b).strip()


def verify_file(out_path: str, data_dir: Optional[str]) -> int:
    """Re-extract every gold from its source row + re-check corpus_hash. Returns rc."""
    import json
    records = {r["row_uid"]: r for r in load_records(data_dir)}
    chash = corpus_hash(list(records.values()))
    n = ok = hash_mismatch = 0
    bad: list[str] = []
    with open(out_path) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            it = json.loads(ln)
            n += 1
            if it.get("corpus_hash") != chash:
                hash_mismatch += 1
            uids = it["gold_source_uids"]
            gi = it.get("generating_intent", "")
            af = gi.split(":", 2)[2] if gi.count(":") >= 2 else None
            rec = records.get(uids[0]) if uids else None
            if rec is None or af is None:
                bad.append(f"{it['id']}: missing row/answer_field")
                continue
            re_raw = rec["fields"].get(af)
            atype = it["answer_type"]
            if atype == "number":
                rg = parse_number(re_raw)
                got = float(rg) if rg is not None else None
            elif atype == "bool":
                got = parse_bool(re_raw)
            else:
                got = None if re_raw is None else str(re_raw).strip()
            if got is not None and _typed_equal(it["gold_answer"], got, atype,
                                                it.get("tolerance", 0.0)):
                ok += 1
            else:
                bad.append(f"{it['id']}: gold={it['gold_answer']!r} != row[{af}]={got!r}")
    print(f"[verify] {out_path}")
    print(f"[verify] items={n}  gold_reverified={ok}/{n}  "
          f"corpus_hash_mismatch={hash_mismatch}")
    if bad:
        print(f"[verify] {len(bad)} FAILED:")
        for b in bad[:20]:
            print("   ", b)
    rc = 0 if (ok == n and hash_mismatch == 0 and not bad) else 1
    print(f"[verify] {'PASS' if rc == 0 else 'FAIL'}")
    return rc


def _report(items: list[QAItem], discards: Counter) -> None:
    by_type: Counter = Counter(it.answer_type for it in items)
    print(f"\n[mine] kept {len(items)} items   answer_types={dict(by_type)}")
    if discards:
        print("[mine] discards:")
        for reason, c in discards.most_common():
            print(f"   {c:5d}  {reason}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", help="table_family to mine (e.g. fund_fee)")
    ap.add_argument("--out", required=True, help="output jsonl path")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--no-llm", action="store_true",
                    help="deterministic templated proposals (no Ollama)")
    ap.add_argument("--k", type=int, default=3, help="proposals per row")
    ap.add_argument("--max-rows", type=int, default=200,
                    help="cap rows sent to the proposer")
    ap.add_argument("--n", type=int, default=80, help="target items after sampling")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--verify", action="store_true",
                    help="re-verify an existing --out file against the corpus")
    args = ap.parse_args()

    if args.verify:
        return verify_file(args.out, args.data_dir)
    if not args.family:
        ap.error("--family is required unless --verify")

    items, discards = mine_family(
        args.family, data_dir=args.data_dir, model=args.model,
        use_llm=not args.no_llm, k=args.k, max_rows=args.max_rows,
        n=args.n, seed=args.seed, temperature=args.temperature)
    write_dataset(items, args.out)
    _report(items, discards)
    print(f"[mine] wrote {len(items)} items -> {args.out}")
    print("[mine] next: add gold_source_extract + verify:")
    print(f"       python -m eval.qa.add_source_extracts --dataset {args.out}")
    print(f"       python -m eval.qa.mine --verify --out {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
