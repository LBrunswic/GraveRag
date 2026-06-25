"""Dataclasses for the agentic QA benchmark (``QAItem``) and its reward (``RewardResult``).

A ``QAItem`` is one verifiable extraction question. Its ``gold_answer`` and
``gold_source_uids`` are **derived from the canonicalized corpus** by
``eval.qa.execute`` (never produced by an LLM — the LLM only phrases the question).
Everything needed to score a ``/chat`` response deterministically is on the item:
the typed ``answer_type``, the typed ``gold_answer``, the numeric ``tolerance`` and
``answer_unit``, and the gold source rows the answer was extracted from.

``answer_type`` is a **superset** of the chatbot's ``ChatAnswer.answer_type``
({number,date,list,table,text}); we add ``bool`` for ``csa_in_place`` / ``netting``
style yes-no facts (the chatbot answers those as ``text``/``number`` and the reward's
``score_bool`` extracts the boolean).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

# QAItem.answer_type values (superset of the ChatAnswer contract; +bool).
ANSWER_TYPES = ("number", "date", "bool", "list", "table", "text")


@dataclass
class QAItem:
    """One verifiable extraction question with corpus-derived gold.

    ``gold_answer`` is typed by ``answer_type``:
      * number -> ``float``
      * date   -> ISO ``"YYYY-MM-DD"`` string
      * bool   -> ``bool``
      * list   -> ``list[str]`` (distinct key values, order-insensitive when scored)
      * table  -> ``{"columns": [str], "rows": [[str, ...], ...]}`` (verbatim cells)
      * text   -> ``str`` (free-text; scored softly)
    """
    id: str
    question: str
    answer_type: str
    gold_answer: Any
    gold_source_uids: list[str]
    # Human-readable serialized text of each gold source row, keyed by row_uid
    # (the SAME ``text`` column the index/`/retrieve` serve). Populated by
    # ``eval/qa/add_source_extracts.py`` so each item is self-contained
    # (question -> gold answer -> the actual source extract). Never affects gold.
    gold_source_extract: Optional[dict] = None
    family: str = ""
    answer_unit: Optional[str] = None
    tolerance: float = 0.0          # relative tolerance for numbers (0 -> exact)
    difficulty: str = "medium"      # easy | medium | hard
    generating_intent: str = ""     # the template name that produced this item
    corpus_hash: str = ""
    seed: int = 42
    # S17 tiered phrasing-robustness benchmark (eval/qa/dataset_tiered.jsonl):
    # ``phrasing_tier`` in {well_formed,hinted,vague,lazy,unanswerable}; ``base_id`` is
    # the shared base item id across the 5 phrasings. Empty on the base dataset.
    phrasing_tier: str = ""
    base_id: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict) -> "QAItem":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class RewardResult:
    """Every reward component, logged for analysis (nothing hidden)."""
    qa_id: str
    answer_type: str
    family: str
    difficulty: str
    answer_score: float          # typed correctness in [0,1] (soft for list/table/text)
    answer_correct: bool         # answer_score passes the per-type correctness bar
    source_precision: float
    source_recall: float
    source_f1: float
    combined_reward: float       # 0.6*answer_score + 0.4*source_f1
    grounded_correct: bool       # answer_correct AND source_recall > 0
    insufficient_context: bool   # the chatbot declared it could not answer
    # S17 tiered benchmark: which phrasing tier this item came from, and whether the
    # gold was the unanswerable/refusal tier (gold ``{"insufficient_context": true}``,
    # no gold sources). ``is_refusal`` is True iff a correct REFUSAL is the gold answer.
    phrasing_tier: str = ""
    base_id: str = ""
    is_refusal: bool = False
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


__all__ = ["QAItem", "RewardResult", "ANSWER_TYPES"]
