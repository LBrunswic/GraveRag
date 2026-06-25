"""Execute intent templates over the corpus to derive gold answers + gold sources.

The gold is **constructed from the canonicalized records** (the same
``load_corpus_records`` the index is built from), so it is correct by construction
and never depends on an LLM. For every concrete template instance we:

  1. match the rows (unique key for lookups; a filtered group for list/table),
  2. apply **keep-gates** (unique lookups must hit exactly one row; list/table
     cardinality caps; null/NaN targets discarded; every discard logged with a
     reason), and
  3. emit the gold answer (typed) + ``gold_source_uids`` (the matched rows).

``generate.py`` samples a balanced subset of these raw items and lets the LLM phrase
the question. ``--inspect <id>`` loads a generated ``dataset.jsonl``, then prints the
gold rows (resolved from ``gold_source_uids``) next to the computed gold answer so a
human can audit that "the answer matches the cited cells".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from typing import Iterable, Optional

from rag.ingest.spreadsheet_loader import parse_number
from eval.qa import intents as I

# cardinality caps for the enumerable list/table ops
LIST_MIN, LIST_MAX = 2, 8
TABLE_MIN, TABLE_MAX = 2, 5
FT_MIN_LEN = 10                       # free-text must be a real note, not a stub

_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TRUE_TOKENS = {"y", "yes", "true", "t", "1"}
_FALSE_TOKENS = {"n", "no", "false", "f", "0"}


# --------------------------------------------------------------------------- #
# corpus loading + hashing
# --------------------------------------------------------------------------- #
def load_records(data_dir: Optional[str] = None) -> list[dict]:
    """Load + canonicalize every corpus row (reuses the retrieval-eval loader)."""
    from eval.queries import load_corpus_records
    return load_corpus_records(data_dir)


def corpus_hash(records: list[dict]) -> str:
    """Deterministic 16-hex digest of the canonicalized corpus (uid + fields).

    Stamped on every ``QAItem`` so a dataset can be checked against the corpus it
    was generated from (a regenerated corpus -> a different hash -> stale dataset).
    """
    h = hashlib.sha256()
    for r in sorted(records, key=lambda x: x["row_uid"]):
        h.update(r["row_uid"].encode())
        for k in sorted(r["fields"]):
            v = r["fields"][k]
            if v is None or v == "":
                continue
            h.update(f"|{k}={v}".encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def parse_bool(v) -> Optional[bool]:
    """Map Y/N/Yes/No/True/False/1/0 -> bool; everything else -> None."""
    if isinstance(v, bool):
        return v
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in _TRUE_TOKENS:
        return True
    if s in _FALSE_TOKENS:
        return False
    return None


def _present(v) -> bool:
    return v is not None and str(v).strip() != ""


def _group(records: Iterable[dict], fields: tuple[str, ...]) -> dict[tuple, list[dict]]:
    """Group rows by the tuple of ``fields`` values (only fully-populated keys)."""
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        vals = tuple(r["fields"].get(f) for f in fields)
        if all(_present(v) for v in vals):
            out[tuple(str(v) for v in vals)].append(r)
    return out


# --------------------------------------------------------------------------- #
# per-op execution (returns a raw-item dict, or None + a logged discard reason)
# --------------------------------------------------------------------------- #
def _raw(template: I.IntentTemplate, params: dict, gold, uids: list[str],
         unit: Optional[str]) -> dict:
    return {
        "template": template.name,
        "op": template.op,
        "family": template.family,
        "answer_type": template.answer_type,
        "difficulty": template.difficulty,
        "params": params,
        "question_template": template.question,
        "gold_answer": gold,
        "gold_source_uids": sorted(uids),
        "answer_unit": unit,
        "tolerance": template.tolerance,
    }


def _exec_lookup(t: I.IntentTemplate, key: tuple, rows: list[dict],
                 discards: Counter) -> Optional[dict]:
    if len(rows) != 1:
        discards[f"{t.name}:not_unique"] += 1
        return None
    row = rows[0]
    raw_val = I.op_lookup_field(rows, t.target_field)
    if not _present(raw_val):
        discards[f"{t.name}:null_target"] += 1
        return None
    params = {k: row["fields"].get(k) for k in t.key_fields}

    if t.answer_type == "number":
        num = parse_number(raw_val)
        if num is None:
            discards[f"{t.name}:unparseable_number"] += 1
            return None
        unit = t.unit or (row["fields"].get(t.unit_field) if t.unit_field else None)
        return _raw(t, params, num, [row["row_uid"]], unit)

    if t.answer_type == "date":
        s = str(raw_val).strip()
        if not _ISO_RE.match(s):
            discards[f"{t.name}:bad_date"] += 1
            return None
        return _raw(t, params, s, [row["row_uid"]], None)

    if t.answer_type == "bool":
        b = parse_bool(raw_val)
        if b is None:
            discards[f"{t.name}:bad_bool"] += 1
            return None
        return _raw(t, params, b, [row["row_uid"]], None)

    # text
    return _raw(t, params, str(raw_val).strip(), [row["row_uid"]], None)


def _exec_free_text(t: I.IntentTemplate, key: tuple, rows: list[dict],
                    discards: Counter) -> Optional[dict]:
    if len(rows) != 1:
        discards[f"{t.name}:not_unique"] += 1
        return None
    row = rows[0]
    val = I.op_free_text(rows, t.target_field)
    if not _present(val) or len(str(val).strip()) < FT_MIN_LEN:
        discards[f"{t.name}:empty_or_short"] += 1
        return None
    params = {k: row["fields"].get(k) for k in t.key_fields}
    return _raw(t, params, str(val).strip(), [row["row_uid"]], None)


def _exec_list(t: I.IntentTemplate, key: tuple, rows: list[dict],
               discards: Counter) -> Optional[dict]:
    values = I.op_list_field(rows, t.target_field)
    if len(values) < LIST_MIN:
        discards[f"{t.name}:too_few"] += 1
        return None
    if len(values) > LIST_MAX:
        discards[f"{t.name}:over_cap"] += 1
        return None
    # gold sources: every row whose target value is in the (distinct) gold list.
    # Require 1:1 (no cross-file duplicate of the same key in this group) so the
    # gold list and gold sources are unambiguous.
    valset = set(values)
    src_rows = [r for r in rows if str(r["fields"].get(t.target_field)) in valset]
    if len(src_rows) != len(values):
        discards[f"{t.name}:dup_rows"] += 1
        return None
    params = {f: v for f, v in zip(t.filter_fields, key)}
    return _raw(t, params, values, [r["row_uid"] for r in src_rows], None)


def _exec_table(t: I.IntentTemplate, key: tuple, rows: list[dict],
                discards: Counter) -> Optional[dict]:
    if not (TABLE_MIN <= len(rows) <= TABLE_MAX):
        discards[f"{t.name}:card_{len(rows)}"] += 1
        return None
    # require the key column (columns[0]) to be 1:1 across the group — discard
    # groups with cross-file duplicates of the same logical row.
    keycol = t.columns[0]
    keyvals = [str(r["fields"].get(keycol)) for r in rows]
    if len(set(keyvals)) != len(keyvals):
        discards[f"{t.name}:dup_rows"] += 1
        return None
    # require every selected cell present (clean, fully-verbatim table)
    for r in rows:
        if any(not _present(r["fields"].get(c)) for c in t.columns):
            discards[f"{t.name}:null_cell"] += 1
            return None
    table = I.op_cell_table(rows, t.columns)
    uids = [r["row_uid"] for r in rows]
    params = {f: v for f, v in zip(t.filter_fields, key)}
    return _raw(t, params, table, uids, None)


# --------------------------------------------------------------------------- #
# public: execute one template instance
# --------------------------------------------------------------------------- #
def execute_intent(template: I.IntentTemplate, key: tuple, rows: list[dict],
                   discards: Counter) -> Optional[dict]:
    """Derive the gold for one concrete instance, applying the op's keep-gates.

    Returns a raw-item dict (gold answer + ``gold_source_uids`` + params) or
    ``None`` (and increments ``discards`` with a per-reason key).
    """
    if template.op == "lookup_field":
        return _exec_lookup(template, key, rows, discards)
    if template.op == "free_text_lookup":
        return _exec_free_text(template, key, rows, discards)
    if template.op == "list_field":
        return _exec_list(template, key, rows, discards)
    if template.op == "cell_table":
        return _exec_table(template, key, rows, discards)
    raise ValueError(f"unknown op {template.op!r}")


def enumerate_raw_items(records: list[dict]) -> tuple[list[dict], Counter]:
    """Run every template over the corpus and return all kept raw items + discards.

    Raw items are unphrased (they carry the deterministic ``question_template`` +
    ``params``); ``generate.py`` samples and phrases them.
    """
    by_family: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_family[r["table_family"]].append(r)

    kept: list[dict] = []
    discards: Counter = Counter()
    for t in I.TEMPLATES:
        fam_rows = by_family.get(t.family, [])
        group_fields = t.key_fields if t.op in ("lookup_field", "free_text_lookup") \
            else t.filter_fields
        groups = _group(fam_rows, group_fields)
        for key, rows in groups.items():
            item = execute_intent(t, key, rows, discards)
            if item is not None:
                kept.append(item)
    return kept, discards


# --------------------------------------------------------------------------- #
# --inspect : audit one generated item against the corpus
# --------------------------------------------------------------------------- #
def _load_dataset(path: str) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def inspect(item_id: str, dataset_path: str, data_dir: Optional[str] = None) -> int:
    items = _load_dataset(dataset_path)
    item = next((it for it in items if it.get("id") == item_id), None)
    if item is None:
        print(f"[inspect] id {item_id!r} not found in {dataset_path}")
        return 1
    records = {r["row_uid"]: r for r in load_records(data_dir)}

    print("=" * 78)
    print(f"id               : {item['id']}")
    print(f"generating_intent: {item['generating_intent']}")
    print(f"family / type    : {item['family']} / {item['answer_type']}  "
          f"(difficulty={item['difficulty']})")
    print(f"question         : {item['question']}")
    print(f"answer_unit      : {item.get('answer_unit')}   tolerance={item.get('tolerance')}")
    print(f"corpus_hash      : {item.get('corpus_hash')}")
    print("-" * 78)
    print("GOLD ANSWER:")
    print(f"  {json.dumps(item['gold_answer'], ensure_ascii=False)}")
    print("-" * 78)
    print(f"GOLD SOURCE ROWS ({len(item['gold_source_uids'])}):")
    for uid in item["gold_source_uids"]:
        rec = records.get(uid)
        if rec is None:
            print(f"  [MISSING] {uid}")
            continue
        print(f"  uid: {uid}")
        flds = {k: v for k, v in rec["fields"].items() if _present(v)}
        print(f"      {json.dumps(flds, ensure_ascii=False, default=str)}")
    print("=" * 78)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect/execute QA intents over the corpus.")
    ap.add_argument("--inspect", metavar="ID", help="audit one item by id from --dataset")
    ap.add_argument("--dataset", default="eval/qa/dataset.jsonl",
                    help="dataset.jsonl to inspect (default: eval/qa/dataset.jsonl)")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--stats", action="store_true",
                    help="print kept/discard counts for every template")
    args = ap.parse_args()

    if args.inspect:
        return inspect(args.inspect, args.dataset, args.data_dir)

    records = load_records(args.data_dir)
    kept, discards = enumerate_raw_items(records)
    print(f"corpus_hash = {corpus_hash(records)}  ({len(records)} rows)")
    by_t = Counter(it["template"] for it in kept)
    print(f"\nKEPT raw items by template ({len(kept)} total):")
    for t in I.TEMPLATES:
        print(f"  {t.name:34s} op={t.op:16s} kept={by_t.get(t.name, 0)}")
    if args.stats and discards:
        print("\nDISCARDS by reason:")
        for reason, n in discards.most_common():
            print(f"  {reason:44s} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
