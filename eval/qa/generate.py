"""Generate the agentic QA dataset: enumerate -> execute -> verify -> phrase.

Pipeline (the gold is corpus-derived; the LLM only *phrases*):

  1. ``enumerate_raw_items`` runs every template over the corpus and keeps only the
     cleanly-determined instances (the keep-gates in ``execute.py``).
  2. A **balanced** subset is sampled with a fixed ``seed`` — quotas per answer-type
     *category* (number/date/bool/list/table/text/free_text), round-robin across the
     templates (hence families + difficulties) inside each category, with free-text
     held to ≤10% of the set.
  3. Each item's deterministic question template is filled from its params, then
     (unless ``--no-llm``) ``llama3.2:3b`` rephrases it into natural English — and we
     **verify** the rephrasing still contains every key identifier verbatim, else we
     keep the deterministic phrasing. The LLM never sees or influences the gold.

Writes ``eval/qa/dataset.jsonl`` (one ``QAItem`` per line), corpus-hash stamped.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from typing import Optional

from eval.qa import intents as I
from eval.qa.execute import corpus_hash, enumerate_raw_items, load_records
from eval.qa.schema import QAItem

# answer-type *categories* used for balancing (free_text is its own bucket so the
# ≤10% soft-text constraint is enforceable). Proportions sum to 1.0.
CATEGORY_PROPORTIONS = {
    "number": 0.27,
    "text": 0.20,
    "list": 0.16,
    "date": 0.13,
    "table": 0.08,
    "bool": 0.08,
    "free_text": 0.08,
}
PHRASE_MODEL = os.environ.get("TABCL_PHRASE_MODEL", "llama3.2:3b")


def _category(raw: dict) -> str:
    return "free_text" if raw["op"] == "free_text_lookup" else raw["answer_type"]


# --------------------------------------------------------------------------- #
# balanced sampling
# --------------------------------------------------------------------------- #
def _largest_remainder(props: dict[str, float], n: int) -> dict[str, int]:
    """Apportion ``n`` across categories by proportion (sums to exactly ``n``)."""
    raw = {k: p * n for k, p in props.items()}
    base = {k: int(v) for k, v in raw.items()}
    rem = n - sum(base.values())
    order = sorted(props, key=lambda k: raw[k] - base[k], reverse=True)
    for k in order[:rem]:
        base[k] += 1
    return base


def sample_balanced(raw_items: list[dict], n: int, seed: int) -> list[dict]:
    """Pick ``n`` items balanced by category, round-robin across templates."""
    rng = random.Random(seed)
    by_cat: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for it in raw_items:
        by_cat[_category(it)][it["template"]].append(it)
    for cat in by_cat:
        for tmpl in by_cat[cat]:
            rng.shuffle(by_cat[cat][tmpl])

    quota = _largest_remainder(CATEGORY_PROPORTIONS, n)
    picked: list[dict] = []
    for cat, want in quota.items():
        templates = list(by_cat.get(cat, {}).keys())
        rng.shuffle(templates)
        cursors = {t: 0 for t in templates}
        got = 0
        # round-robin one item per template until the category quota is met
        while got < want and templates:
            progressed = False
            for t in list(templates):
                if got >= want:
                    break
                pool = by_cat[cat][t]
                c = cursors[t]
                if c < len(pool):
                    picked.append(pool[c])
                    cursors[t] = c + 1
                    got += 1
                    progressed = True
                else:
                    templates.remove(t)
            if not progressed:
                break
    rng.shuffle(picked)
    return picked


# --------------------------------------------------------------------------- #
# question phrasing
# --------------------------------------------------------------------------- #
def _fill_template(raw: dict) -> str:
    return raw["question_template"].format(**{k: str(v) for k, v in raw["params"].items()})


def _phrase_with_llm(deterministic_q: str, params: dict, model: str) -> Optional[str]:
    """Rephrase into natural English, keeping every identifier verbatim.

    Returns the rephrased question only if it still contains every param value as a
    substring (case-insensitive) — otherwise ``None`` so the caller keeps the
    deterministic phrasing. Never raises (Ollama down -> ``None``).
    """
    try:
        import ollama
        from pydantic import BaseModel

        class Phrasing(BaseModel):
            question: str

        sys = (
            "You rephrase a database lookup question into fluent, natural English a "
            "trader might ask. STRICT RULES: keep every identifier, code, date, "
            "currency and amount EXACTLY as given (character for character); do NOT "
            "answer the question; do NOT add or remove any constraint; output one "
            "single question. Respond as JSON {\"question\": ...}."
        )
        user = f"Rephrase this question:\n{deterministic_q}"
        resp = ollama.chat(
            model=model,
            messages=[{"role": "system", "content": sys},
                      {"role": "user", "content": user}],
            format=Phrasing.model_json_schema(),
            options={"temperature": 0.3, "num_ctx": 2048},
        )
        q = Phrasing.model_validate_json(resp["message"]["content"]).question.strip()
    except Exception as e:  # ollama down / bad JSON
        print(f"[phrase] LLM unavailable ({type(e).__name__}: {e}) -> deterministic")
        return None

    if not q or len(q) < 8:
        return None
    ql = q.lower()
    for v in params.values():
        if str(v).strip().lower() not in ql:
            return None          # dropped an anchor -> reject, keep deterministic
    return q


# --------------------------------------------------------------------------- #
# build QAItems
# --------------------------------------------------------------------------- #
def build_items(raw_items: list[dict], chash: str, seed: int, *, use_llm: bool,
                model: str) -> list[QAItem]:
    items: list[QAItem] = []
    for i, raw in enumerate(raw_items):
        det_q = _fill_template(raw)
        question = det_q
        if use_llm:
            phrased = _phrase_with_llm(det_q, raw["params"], model)
            if phrased:
                question = phrased
        items.append(QAItem(
            id=f"qa-{i:04d}-{raw['template']}",
            question=question,
            answer_type=raw["answer_type"],
            gold_answer=raw["gold_answer"],
            gold_source_uids=raw["gold_source_uids"],
            family=raw["family"],
            answer_unit=raw["answer_unit"],
            tolerance=raw["tolerance"],
            difficulty=raw["difficulty"],
            generating_intent=raw["template"],
            corpus_hash=chash,
            seed=seed,
        ))
    return items


def write_dataset(items: list[QAItem], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        for it in items:
            fh.write(it.to_json() + "\n")


def _print_stats(items: list[QAItem], discards: Counter, n_raw: int) -> None:
    print(f"\nwrote {len(items)} items  (from {n_raw} kept raw candidates)")
    by_type = Counter(it.answer_type for it in items)
    by_fam = Counter(it.family for it in items)
    by_diff = Counter(it.difficulty for it in items)
    ft = sum(1 for it in items
             if I.TEMPLATES_BY_NAME[it.generating_intent].op == "free_text_lookup")
    print(f"  answer_type : {dict(by_type)}")
    print(f"  family      : {dict(by_fam)}")
    print(f"  difficulty  : {dict(by_diff)}")
    print(f"  free_text   : {ft} ({100*ft/max(len(items),1):.0f}%)")
    n_disc = sum(discards.values())
    print(f"  discard rate (enumeration keep-gates): {n_disc} discarded "
          f"vs {n_raw} kept ({100*n_disc/max(n_disc+n_raw,1):.0f}%)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate the agentic QA dataset.")
    ap.add_argument("--n", type=int, default=150, help="target number of items")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="eval/qa/dataset.jsonl")
    ap.add_argument("--model", default=PHRASE_MODEL, help="LLM phrasing model")
    ap.add_argument("--no-llm", action="store_true",
                    help="skip LLM phrasing (deterministic question templates)")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    records = load_records(args.data_dir)
    chash = corpus_hash(records)
    raw_items, discards = enumerate_raw_items(records)
    print(f"corpus_hash={chash}  rows={len(records)}  kept_raw={len(raw_items)}")

    picked = sample_balanced(raw_items, args.n, args.seed)
    items = build_items(picked, chash, args.seed, use_llm=not args.no_llm,
                        model=args.model)
    write_dataset(items, args.out)
    _print_stats(items, discards, len(raw_items))
    print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
