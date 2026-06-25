"""Hybrid retrieval pipeline over the LanceDB index.

Flow (per the agreed architecture):
    query
      -> parse  (rag.query.parser: Ollama JSON + regex fallback)
      -> hard structured prefilters  (.where(pred, prefilter=True)), made SOFT
         (progressively relaxed, least-important filter first, on empty results)
      -> LanceDB hybrid search (dense bge-m3 vector + native FTS) fused with the
         built-in RRFReranker  [the 2 core channels]
      -> OPTIONAL TabICL channel: within-table "more-like-the-top-hit" neighbour
         expansion, fused into the result via manual RRF  [ablatable add-on]
      -> CrossEncoder rerank (BAAI/bge-reranker-v2-m3) of the fused candidates
      -> top-k rows with provenance + per-channel score breakdown

``search(query, k, use_tabicl=...)`` is the import surface for the Sprint-6 server.
The TabICL channel is fully ablatable: with ``use_tabicl=False`` (or when no rows
carry a TabICL vector) the pipeline is exactly the 2-channel hybrid + rerank.
"""
from __future__ import annotations

import os
import time
from typing import Optional

import numpy as np

from rag import ontology as O
from rag.query.parser import parse_query, ParsedQuery, QueryFilter

DEFAULT_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "index", "tabcl_lancedb")
DEFAULT_DB = os.path.abspath(DEFAULT_DB)
TABLE_NAME = "rows"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RRF_K = 60

# scalar columns we surface as reconstructed `fields` in results
_ALL_SCALARS = (O.STR_SCALAR_COLS + O.FLOAT_SCALAR_COLS +
                O.DATE_SCALAR_COLS + O.INT_SCALAR_COLS)


def _sql_escape(v: str) -> str:
    return str(v).replace("'", "''")


def _filter_clause(f: QueryFilter) -> Optional[str]:
    field = f.field
    if field not in (_ALL_SCALARS + ["maturity_year"]):
        return None
    if f.op == "contains":
        return f"{field} LIKE '%{_sql_escape(f.value)}%'"
    if isinstance(f.value, str):
        return f"{field} {f.op} '{_sql_escape(f.value)}'"
    return f"{field} {f.op} {f.value}"


def _rrf_fuse(ranked_lists: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for lst in ranked_lists:
        for rank, uid in enumerate(lst, start=1):
            scores[uid] = scores.get(uid, 0.0) + 1.0 / (k + rank)
    return scores


class RetrievalEngine:
    """Caches the DB connection + embedder + cross-encoder for repeated queries."""

    def __init__(self, db_path: str = DEFAULT_DB, table: str = TABLE_NAME,
                 device: str = "cuda"):
        import lancedb
        self.db_path = db_path
        self.device = device
        self.db = lancedb.connect(db_path)
        self.tbl = self.db.open_table(table)
        self._embedder = None
        self._reranker = None
        self._rrf = None

    # -- lazy model loaders --------------------------------------------------
    def embedder(self):
        if self._embedder is None:
            from rag.embed.text_serializer import load_embedder
            self._embedder = load_embedder(device=self.device)
        return self._embedder

    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            import torch
            dev = self.device if (self.device != "cuda" or torch.cuda.is_available()) else "cpu"
            self._reranker = CrossEncoder(RERANKER_MODEL, device=dev)
        return self._reranker

    def rrf_reranker(self):
        if self._rrf is None:
            from lancedb.rerankers import RRFReranker
            self._rrf = RRFReranker(K=RRF_K)
        return self._rrf

    # -- core search ---------------------------------------------------------
    def _channel_search(self, qvec, qtext, pred: Optional[str], limit: int,
                        mode: str = "hybrid") -> list[dict]:
        """Single retrieval call. ``mode`` selects the channel(s):

          * ``"hybrid"`` — dense bge-m3 vector + native FTS fused by RRFReranker
            (the 2 core channels; default, production behaviour).
          * ``"fts"``    — BM25/native FTS over the ``text`` column only.
          * ``"vector"`` — dense bge-m3 cosine vector search only.

        ``pred`` (if given) is applied as a hard ``.where(prefilter=True)``. All
        modes return rows ordered best-first with a ``_relevance_score``-like key.
        """
        if mode == "fts":
            qb = self.tbl.search(qtext, query_type="fts", fts_columns="text")
        elif mode == "vector":
            qb = self.tbl.search(qvec, query_type="vector",
                                 vector_column_name="vector").metric("cosine")
        else:  # hybrid
            qb = (self.tbl.search(query_type="hybrid", vector_column_name="vector",
                                  fts_columns="text")
                  .vector(qvec).text(qtext))
        if pred:
            qb = qb.where(pred, prefilter=True)
        if mode == "hybrid":
            qb = qb.rerank(self.rrf_reranker())
        return qb.limit(limit).to_list()

    def _apply_soft_filters(self, qvec, qtext, filters: list[QueryFilter],
                            limit: int, mode: str = "hybrid"):
        """Try the full predicate; relax the lowest-priority clause on empty."""
        clauses = []
        for f in filters:
            c = _filter_clause(f)
            if c:
                clauses.append((f.priority, c, f))
        clauses.sort(key=lambda x: -x[0])          # most important first
        active = clauses[:]
        dropped: list[QueryFilter] = []
        while True:
            pred = " AND ".join(c for _, c, _ in active) or None
            cands = self._channel_search(qvec, qtext, pred, limit, mode=mode)
            if cands or not active:
                return cands, pred, dropped
            dropped.append(active[-1][2])           # drop lowest-priority clause
            active = active[:-1]

    def _tabicl_expand(self, seeds: list[dict], pred: Optional[str],
                       n_neighbors: int = 25) -> dict[str, dict]:
        """Within-table nearest-neighbour expansion around the best text hits.

        Returns {row_uid: {'sim':best_cosine, 'row':rowdict}} for rows that are
        TabICL-close to a seed row *in the same table*.
        """
        out: dict[str, dict] = {}
        for s in seeds:
            tvec = s.get("tabicl_vector")
            if tvec is None or not s.get("has_tabicl"):
                continue
            tid = _sql_escape(s["table_id"])
            where = f"table_id = '{tid}' AND has_tabicl = true"
            try:
                res = (self.tbl.search(np.asarray(tvec, dtype=np.float32),
                                       query_type="vector",
                                       vector_column_name="tabicl_vector")
                       .metric("cosine")
                       .where(where, prefilter=True)
                       .limit(n_neighbors).to_list())
            except Exception:
                continue
            for row in res:
                sim = 1.0 - float(row.get("_distance", 1.0))  # normalized -> cosine
                uid = row["row_uid"]
                if uid not in out or sim > out[uid]["sim"]:
                    out[uid] = {"sim": sim, "row": row}
        return out

    def search(self, query: str, k: int = 10, *, use_tabicl: bool = False,
               use_reranker: bool = True, candidate_k: int = 50,
               use_llm: bool = True, n_seeds: int = 5,
               retrieval_mode: str = "hybrid", apply_filters: bool = True,
               return_parse: bool = False, parsed: Optional[ParsedQuery] = None,
               verbose: bool = False):
        """Run the pipeline. See module/​top-level ``search`` for the params.

        ``retrieval_mode`` ∈ {hybrid, fts, vector} selects the core channel(s)
        (for ablation). ``apply_filters=False`` disables the structured prefilters
        (pure-semantic baseline). ``parsed`` lets a caller pass a pre-parsed query
        so the pipeline does NOT parse again (single-parse path). ``return_parse``
        makes ``search`` return ``(results, parsed)`` instead of just ``results``.
        """
        t0 = time.time()
        if parsed is None:
            parsed = parse_query(query, use_llm=use_llm)
        t_parse = time.time() - t0

        t1 = time.time()
        qvec = self.embedder().encode([parsed.semantic_string or query],
                                      normalize_embeddings=True,
                                      convert_to_numpy=True)[0].astype(np.float32)
        t_embed = time.time() - t1

        t2 = time.time()
        active_filters = parsed.filters if apply_filters else []
        cands, pred, dropped = self._apply_soft_filters(
            qvec, parsed.semantic_string or query, active_filters, candidate_k,
            mode=retrieval_mode)
        # uid -> row data (the canonical candidate set)
        rowmap = {c["row_uid"]: c for c in cands}
        core_order = [c["row_uid"] for c in cands]  # already RRF-ordered

        tabicl_used = False
        tabicl_sims: dict[str, float] = {}
        if use_tabicl:
            seeds = [c for c in cands if c.get("has_tabicl")][:n_seeds]
            neigh = self._tabicl_expand(seeds, pred)
            if neigh:
                tabicl_used = True
                tabicl_order = sorted(neigh, key=lambda u: -neigh[u]["sim"])
                tabicl_sims = {u: neigh[u]["sim"] for u in neigh}
                for u, d in neigh.items():       # pull in tabicl-only rows
                    rowmap.setdefault(u, d["row"])
                fused = _rrf_fuse([core_order, tabicl_order])
            else:
                fused = _rrf_fuse([core_order])
        else:
            fused = _rrf_fuse([core_order])
        t_retrieve = time.time() - t2

        fused_order = sorted(fused, key=lambda u: -fused[u])
        # cross-encoder rerank the fused candidate union
        t3 = time.time()
        cross_scores: dict[str, float] = {}
        if use_reranker and fused_order:
            topM = fused_order[:candidate_k]
            pairs = [[query, rowmap[u]["text"]] for u in topM]
            scores = self.reranker().predict(pairs, convert_to_numpy=True)
            cross_scores = {u: float(s) for u, s in zip(topM, scores)}
            final_order = sorted(topM, key=lambda u: -cross_scores[u])
            # any non-reranked tail keeps fused order after the reranked head
            final_order += [u for u in fused_order if u not in cross_scores]
        else:
            final_order = fused_order
        t_rerank = time.time() - t3

        results = []
        for rank, uid in enumerate(final_order[:k], start=1):
            row = rowmap[uid]
            fields = {c: row[c] for c in _ALL_SCALARS
                      if c in row and row[c] is not None}
            results.append({
                "rank": rank,
                "row_uid": uid,
                "file": row["file"], "sheet": row["sheet"],
                "row_index": row["row_index"],
                "table_family": row["table_family"], "table_id": row["table_id"],
                "text": row["text"],
                "fields": fields,
                "scores": {
                    "hybrid_rrf": round(float(row.get("_relevance_score", 0.0)), 5),
                    "tabicl_sim": round(tabicl_sims.get(uid, 0.0), 4),
                    "fused_rrf": round(float(fused.get(uid, 0.0)), 5),
                    "cross": round(cross_scores.get(uid, float("nan")), 4),
                },
            })

        if verbose:
            print(f"[search] mode={retrieval_mode} parse={t_parse:.2f}s "
                  f"embed={t_embed:.3f}s retrieve={t_retrieve:.3f}s "
                  f"rerank={t_rerank:.3f}s total={time.time()-t0:.2f}s "
                  f"| filters={[ (f.field,f.op,f.value) for f in parsed.filters]} "
                  f"| pred={pred} | dropped={[d.field for d in dropped]} "
                  f"| tabicl_used={tabicl_used} | candidates={len(rowmap)}")
        if return_parse:
            return results, parsed
        return results


# Module-level singleton for the import-friendly `search()` surface.
_ENGINE: Optional[RetrievalEngine] = None


def _engine(db_path: str = DEFAULT_DB, device: str = "cuda") -> RetrievalEngine:
    global _ENGINE
    if _ENGINE is None or _ENGINE.db_path != db_path:
        _ENGINE = RetrievalEngine(db_path=db_path, device=device)
    return _ENGINE


def search(query: str, k: int = 10, *, use_tabicl: bool = False,
           use_reranker: bool = True, db_path: str = DEFAULT_DB,
           device: str = "cuda", use_llm: bool = True,
           retrieval_mode: str = "hybrid", apply_filters: bool = True,
           candidate_k: int = 50, return_parse: bool = False,
           parsed: Optional[ParsedQuery] = None, verbose: bool = False):
    """Top-level search entry point (Sprint-6 server imports this).

    Returns a ranked list of dicts: rank, row_uid, file/sheet/row_index +
    table_family/table_id (provenance), the serialized text, reconstructed typed
    ``fields``, and a per-channel ``scores`` breakdown.

    Backward-compatible: the original positional/keyword surface
    ``search(query, k, use_tabicl=, use_reranker=, db_path=, device=, use_llm=,
    verbose=)`` is unchanged and still returns a ``list[dict]``. New **optional**
    keyword args:

      * ``retrieval_mode`` ∈ {"hybrid","fts","vector"} — ablation channel select.
      * ``apply_filters`` — set False for a pure-semantic (no structured prefilter)
        baseline.
      * ``candidate_k`` — fused/rerank candidate-pool size.
      * ``parsed`` — pass a pre-parsed ``ParsedQuery`` to AVOID re-parsing (lets a
        caller parse once and reuse it; see ``search_with_parse``).
      * ``return_parse`` — when True, return ``(results, parsed)`` so the caller
        gets the structured filters/semantic string WITHOUT a second parse.
    """
    return _engine(db_path, device).search(
        query, k=k, use_tabicl=use_tabicl, use_reranker=use_reranker,
        use_llm=use_llm, retrieval_mode=retrieval_mode, apply_filters=apply_filters,
        candidate_k=candidate_k, return_parse=return_parse, parsed=parsed,
        verbose=verbose)


def search_with_parse(query: str, k: int = 10, *, use_tabicl: bool = False,
                      use_reranker: bool = True, db_path: str = DEFAULT_DB,
                      device: str = "cuda", use_llm: bool = True,
                      verbose: bool = False):
    """Single-parse convenience: returns ``(results, parsed)``.

    The query is parsed exactly **once** inside the pipeline and the resulting
    ``ParsedQuery`` (filters + semantic_string + ``used_llm``) is returned alongside
    the ranked rows. The Sprint-6 server currently parses once for display and the
    pipeline parses again internally — it can switch to this function to drop that
    duplicate parse (NB: do not edit ``serve/`` here; this is the drop-in it will
    call). Equivalent to ``search(..., return_parse=True)``.
    """
    return _engine(db_path, device).search(
        query, k=k, use_tabicl=use_tabicl, use_reranker=use_reranker,
        use_llm=use_llm, return_parse=True, verbose=verbose)
