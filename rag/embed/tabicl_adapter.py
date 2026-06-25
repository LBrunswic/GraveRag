"""ISOLATED TabICL row-embedding channel (private-API hook, ablatable).

This is the *only* file that touches TabICL internals. Everything here is wrapped
so that if the private API shifts, the channel simply disables itself (returns no
embeddings) and the rest of the RAG system is unaffected.

What it does
------------
Per physical table (``table_id`` = ``file::sheet``) we extract a fixed 512-d row
embedding from the released v2 weights:
  * the embedding is the output of ``clf.model_.row_interactor`` — the CLS
    aggregation of the column-then-row set-transformer stage, BEFORE the ICL
    predictor (``(B, T, C*E)`` with ``C=4, E=128`` -> 512). [KB: tabicl entry]
  * ``n_estimators=1`` + fixed ``random_state`` -> a single deterministic forward;
  * we fit on the table itself (a frozen context with a deterministic pseudo-label
    derived from a low-cardinality column) and read the row embeddings via a
    forward hook fired by ``predict`` on the table's rows.

Cross-table caveat (documented design choice)
----------------------------------------------
TabICL embeddings are **context-dependent and NOT comparable across tables**
(the column embedder is target-aware and standardizes on the train context). So
we tag every vector with its ``table_id`` and only ever compare TabICL vectors
*within the same table* at query time. The retrieval pipeline uses this channel
as a within-table "more-like-the-top-hit" neighbour expansion (see
``rag/retrieval/pipeline.py``), never as a global, cross-table index.
"""
from __future__ import annotations

import collections
from typing import Optional

import numpy as np

TABICL_DIM = 512  # released v2: row_num_cls(4) * embed_dim(128)

# Feature columns used to build the per-table TabICL input matrix.
_NUM_FEATS = [
    "notional", "price_or_rate", "fixed_rate", "coupon", "spread_bps", "dv01",
    "cs01", "delta", "market_value", "quantity", "unrealized_pnl", "realized_pnl",
    "independent_amount_pct", "threshold", "value_num", "maturity_year", "fy",
]
_CAT_FEATS = [
    "currency", "instrument", "product", "instrument_type", "status", "direction",
    "book", "governing_law", "asset_class", "sector", "internal_rating",
    "isda_version", "tenor", "float_index", "country", "form", "fp",
]
# Priority order for choosing a pseudo-label (low-cardinality categorical).
_LABEL_PREF = [
    "currency", "instrument", "status", "book", "direction", "asset_class",
    "internal_rating", "product", "form", "sector",
]


def tabicl_available() -> bool:
    try:
        import tabicl  # noqa: F401
        return True
    except Exception:
        return False


def _build_feature_matrix(recs: list[dict]) -> Optional[np.ndarray]:
    n = len(recs)
    cols: list[np.ndarray] = []
    for feat in _NUM_FEATS:
        vals = [r["fields"].get(feat) for r in recs]
        if all(v is None for v in vals):
            continue
        arr = np.array([float(v) if v is not None else np.nan for v in vals],
                       dtype=np.float64)
        med = np.nanmedian(arr) if np.any(~np.isnan(arr)) else 0.0
        arr = np.where(np.isnan(arr), med, arr)
        cols.append(arr)
    for feat in _CAT_FEATS:
        vals = [r["fields"].get(feat) for r in recs]
        if all(v is None for v in vals):
            continue
        cats = {c: i for i, c in enumerate(sorted({str(v) for v in vals if v is not None}))}
        arr = np.array([cats.get(str(v), -1) if v is not None else -1 for v in vals],
                       dtype=np.float64)
        cols.append(arr)
    if not cols:
        return None
    return np.column_stack(cols)


def _build_pseudo_labels(recs: list[dict], X: np.ndarray) -> Optional[np.ndarray]:
    n = len(recs)
    for feat in _LABEL_PREF:
        vals = [r["fields"].get(feat) for r in recs]
        uniq = sorted({str(v) for v in vals if v is not None})
        if 2 <= len(uniq) <= 10:
            enc = {c: i for i, c in enumerate(uniq)}
            # missing -> most common class
            counts = collections.Counter(str(v) for v in vals if v is not None)
            fallback = enc[counts.most_common(1)[0][0]]
            y = np.array([enc.get(str(v), fallback) if v is not None else fallback
                          for v in vals], dtype=np.int64)
            if len(np.unique(y)) >= 2:
                return y
    # numeric quantile bins fallback
    for feat in ("notional", "value_num", "market_value"):
        vals = np.array([r["fields"].get(feat) for r in recs], dtype=object)
        mask = np.array([v is not None for v in vals])
        if mask.sum() >= n * 0.5 and mask.sum() >= 4:
            arr = np.array([float(v) if v is not None else np.nan for v in vals])
            try:
                import pandas as pd
                y = pd.qcut(arr, q=min(4, mask.sum()), labels=False, duplicates="drop")
                y = np.where(np.isnan(y), 0, y).astype(np.int64)
                if len(np.unique(y)) >= 2:
                    return y
            except Exception:
                pass
    # last resort: alternating labels (still a valid 2-class target)
    y = (np.arange(n) % 2).astype(np.int64)
    return y if len(np.unique(y)) >= 2 else None


def _extract_one_table(recs: list[dict], max_ctx: int, qchunk: int,
                       device: str, random_state: int = 0
                       ) -> Optional[dict[str, np.ndarray]]:
    """Return {row_uid: 512-d vector} for one table, or None on any failure."""
    from tabicl import TabICLClassifier
    import torch

    n = len(recs)
    X = _build_feature_matrix(recs)
    if X is None or X.shape[1] == 0:
        return None
    y_all = _build_pseudo_labels(recs, X)
    if y_all is None:
        return None

    rng = np.random.default_rng(random_state)
    if n > max_ctx:
        ctx_idx = np.sort(rng.choice(n, size=max_ctx, replace=False))
    else:
        ctx_idx = np.arange(n)
    X_ctx, y_ctx = X[ctx_idx], y_all[ctx_idx]
    if len(np.unique(y_ctx)) < 2:
        return None  # need >=2 classes in the frozen context

    dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    clf = TabICLClassifier(n_estimators=1, random_state=random_state, device=dev,
                           allow_auto_download=True)
    clf.fit(X_ctx, y_ctx)
    train_size = len(X_ctx)

    captured: list[torch.Tensor] = []

    def _hook(_m, _inp, out):
        captured.append(out.detach())

    handle = clf.model_.row_interactor.register_forward_hook(_hook)
    out_vecs = np.zeros((n, TABICL_DIM), dtype=np.float32)
    try:
        for start in range(0, n, qchunk):
            stop = min(start + qchunk, n)
            captured.clear()
            clf.predict(X[start:stop])
            # collect the query-row embeddings from this predict call
            chunk_rows: list[np.ndarray] = []
            for t in captured:
                if t.ndim != 3 or t.shape[-1] != TABICL_DIM:
                    continue
                if t.shape[1] <= train_size:
                    continue
                q = t[:, train_size:, :]            # (B, n_query_in_fire, 512)
                chunk_rows.append(q.reshape(-1, TABICL_DIM).float().cpu().numpy())
            if not chunk_rows:
                return None
            mat = np.concatenate(chunk_rows, axis=0)
            if mat.shape[0] != (stop - start):
                # fall back: take the last (stop-start) rows of the fire
                if mat.shape[0] < (stop - start):
                    return None
                mat = mat[-(stop - start):]
            out_vecs[start:stop] = mat
    finally:
        handle.remove()

    # L2-normalize for cosine comparability within the table
    norms = np.linalg.norm(out_vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    out_vecs = out_vecs / norms
    return {recs[i]["row_uid"]: out_vecs[i] for i in range(n)}


def extract_corpus_embeddings(records: list[dict], *, max_ctx: int = 1024,
                              qchunk: int = 512, min_rows: int = 8,
                              device: str = "cuda", verbose: bool = True
                              ) -> dict[str, np.ndarray]:
    """Extract per-table TabICL row embeddings for the whole corpus.

    Returns ``{row_uid: 512-d float32}`` only for tables that succeed. Tables that
    are too small or fail extraction are silently omitted (their rows get a zero
    vector + ``has_tabicl=False`` at index-build time). Never raises: any error
    disables the channel for that table.
    """
    if not tabicl_available():
        if verbose:
            print("[tabicl] package unavailable -> channel disabled")
        return {}

    by_table: dict[str, list[dict]] = collections.OrderedDict()
    for r in records:
        by_table.setdefault(r["table_id"], []).append(r)

    out: dict[str, np.ndarray] = {}
    n_ok = n_skip = n_fail = 0
    for table_id, recs in by_table.items():
        if len(recs) < min_rows:
            n_skip += 1
            continue
        try:
            emb = _extract_one_table(recs, max_ctx, qchunk, device)
        except Exception as e:
            emb = None
            if verbose:
                print(f"[tabicl] WARN {table_id}: {type(e).__name__}: {e}")
        if emb is None:
            n_fail += 1
            continue
        out.update(emb)
        n_ok += 1
        if verbose:
            print(f"[tabicl] {table_id}: {len(recs)} rows -> embedded")
    if verbose:
        print(f"[tabicl] tables embedded={n_ok} skipped(small)={n_skip} failed={n_fail}; "
              f"rows with TabICL vec={len(out)}")
    return out


def free_tabicl():
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
