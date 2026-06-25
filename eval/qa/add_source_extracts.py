"""Attach the human-readable source extract to every QA item (no LLM, deterministic).

Each ``QAItem`` carries only ``gold_source_uids`` (row pointers like
``synthetic/foo.xlsx::Sheet::12``), so the *actual* text the answer was extracted
from is invisible. This script resolves every gold uid to its **serialized row
text** via the SAME path the corpus/index was built with — the LanceDB ``text``
column keyed by ``row_uid`` (the identical string ``/retrieve`` and the embedding /
BM25 channels see) — and writes it back as ``gold_source_extract`` (a dict
``{row_uid: text}``).

Guarantees:
  * **gold is untouched** — ``gold_answer`` and ``gold_source_uids`` are byte-identical
    after the rewrite; ``corpus_hash`` is preserved.
  * **re-runnable / idempotent** — running it again reproduces the same bytes.
  * **audited** — it asserts every gold uid resolves (0 unresolved) or aborts.

Usage:
    python -m eval.qa.add_source_extracts                 # rewrite dataset.jsonl in place
    python -m eval.qa.add_source_extracts --check         # audit only, do not write
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rag.retrieval.pipeline import DEFAULT_DB, TABLE_NAME  # noqa: E402

DATASET = REPO / "eval" / "qa" / "dataset.jsonl"


def load_uid_text_map(db_path: str = DEFAULT_DB,
                      table: str = TABLE_NAME) -> dict[str, str]:
    """Map every ``row_uid`` -> its serialized ``text`` from the LanceDB index.

    This is the single source of truth for the grounding context: the same ``text``
    column ``rag.chat.retrieve.shape_result`` surfaces and the model is grounded on.
    """
    import lancedb

    db = lancedb.connect(db_path)
    tbl = db.open_table(table)
    # full table scan, projecting only the two columns we need (no vectors).
    rows = (tbl.search().select(["row_uid", "text"])
            .limit(tbl.count_rows() + 1).to_list())
    return {r["row_uid"]: r["text"] for r in rows}


def add_extracts(dataset_path: Path, uid_text: dict[str, str], *,
                 write: bool) -> tuple[int, int, list[str]]:
    """Add ``gold_source_extract`` to every line. Returns
    ``(n_items, n_sources, unresolved_uids)``. Writes only if ``write`` and there
    are 0 unresolved uids."""
    out_lines: list[str] = []
    unresolved: list[str] = []
    n_items = n_sources = 0
    with open(dataset_path) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            item = json.loads(ln)
            n_items += 1
            extract: dict[str, str] = {}
            for uid in item["gold_source_uids"]:
                n_sources += 1
                text = uid_text.get(uid)
                if text is None:
                    unresolved.append(uid)
                    continue
                extract[uid] = text
            item["gold_source_extract"] = extract
            # sort_keys keeps the file byte-stable + slots the new key in place;
            # matches eval.qa.schema.QAItem.to_json (ensure_ascii=False, sort_keys).
            out_lines.append(json.dumps(item, ensure_ascii=False, sort_keys=True))

    if write and not unresolved:
        dataset_path.write_text("\n".join(out_lines) + "\n")
    return n_items, n_sources, unresolved


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--check", action="store_true",
                    help="audit only; do not rewrite the dataset")
    args = ap.parse_args()

    uid_text = load_uid_text_map(args.db)
    print(f"loaded {len(uid_text)} row_uid->text entries from {args.db}")

    n_items, n_sources, unresolved = add_extracts(
        Path(args.dataset), uid_text, write=not args.check)

    print(f"items={n_items}  gold_sources={n_sources}  "
          f"unresolved={len(unresolved)}")
    if unresolved:
        print("UNRESOLVED gold uids (dataset NOT written):")
        for u in unresolved[:20]:
            print(f"  {u}")
        return 1
    if args.check:
        print("audit OK (0 unresolved) — not written (--check).")
    else:
        print(f"wrote gold_source_extract into {args.dataset} "
              f"(gold_answer/gold_source_uids/corpus_hash untouched).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
