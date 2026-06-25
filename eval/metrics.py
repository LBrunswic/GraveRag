"""Standard binary-relevance IR metrics for the retrieval eval.

Relevance is binary (a row_uid is either in the gold set or not). All functions
take ``ranked`` (an ordered list of row_uids, best-first) and ``gold`` (a set of
relevant row_uids).
"""
from __future__ import annotations

import math


def precision_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    if k == 0:
        return 0.0
    topk = ranked[:k]
    return sum(1 for u in topk if u in gold) / k


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    topk = ranked[:k]
    return sum(1 for u in topk if u in gold) / len(gold)


def hit_rate_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return 1.0 if any(u in gold for u in ranked[:k]) else 0.0


def reciprocal_rank(ranked: list[str], gold: set[str], k: int | None = None) -> float:
    lst = ranked if k is None else ranked[:k]
    for i, u in enumerate(lst, start=1):
        if u in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    dcg = 0.0
    for i, u in enumerate(ranked[:k]):
        if u in gold:
            dcg += 1.0 / math.log2(i + 2)  # i is 0-based -> position i+1
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def prf1(pred: set, gold: set) -> tuple[float, float, float]:
    """Set-based precision / recall / F1 (shared by the QA reward, S13).

    ``pred`` and ``gold`` are sets of comparable, hashable items (row_uids for
    source-F1; normalized cell/list tokens for list/table-F1). Empty-set edge
    cases follow the IR convention used across TabCL:

      * gold empty  & pred empty  -> (1, 1, 1)  (nothing expected, nothing wrong)
      * gold empty  & pred given   -> (0, 1, 0)  (everything predicted is a false +)
      * gold given  & pred empty   -> (1, 0, 0)  (nothing retrieved)
    """
    pset, gset = set(pred), set(gold)
    if not gset and not pset:
        return (1.0, 1.0, 1.0)
    if not pset:
        return (1.0, 0.0, 0.0)
    if not gset:
        return (0.0, 1.0, 0.0)
    tp = len(pset & gset)
    precision = tp / len(pset)
    recall = tp / len(gset)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return (precision, recall, f1)


def all_metrics(ranked: list[str], gold: set[str], ks=(5, 10)) -> dict:
    m: dict[str, float] = {}
    for k in ks:
        m[f"precision@{k}"] = precision_at_k(ranked, gold, k)
        m[f"recall@{k}"] = recall_at_k(ranked, gold, k)
        m[f"ndcg@{k}"] = ndcg_at_k(ranked, gold, k)
        m[f"hit@{k}"] = hit_rate_at_k(ranked, gold, k)
    m["mrr@10"] = reciprocal_rank(ranked, gold, 10)
    return m
