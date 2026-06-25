#!/usr/bin/env python
"""Build the TabCL hybrid retrieval index from a folder of spreadsheets.

Pipeline:  ingest -> serialize -> bge-m3 embed (+ optional TabICL channel) ->
write a LanceDB table (dense vector + FTS text + typed scalar metadata +
provenance + optional tabicl_vector/table_id) -> create vector/FTS/scalar
indexes -> optimize() -> print stats.

Usage:
    python -m rag.build_index --data data --db rag/index/tabcl_lancedb
    python -m rag.build_index --data data --no-tabicl          # base index only
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pyarrow as pa

from rag import ontology as O
from rag.ingest import discover_files, load_folder
from rag.embed.text_serializer import (serialize_record, embed_texts,
                                       free_embedder, EMB_DIM)
from rag.embed.tabicl_adapter import TABICL_DIM

DEFAULT_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "index", "tabcl_lancedb")
TABLE_NAME = "rows"


# --------------------------------------------------------------------------- #
# Arrow table assembly
# --------------------------------------------------------------------------- #
def _scalar(rec: dict, col: str):
    return rec["fields"].get(col)


def _build_arrow_table(records, texts, vecs, tvecs, has_tabicl) -> pa.Table:
    n = len(records)
    arrays: list[pa.Array] = []
    names: list[str] = []

    def add(name, values, typ):
        arrays.append(pa.array(values, type=typ))
        names.append(name)

    # provenance + text
    add("row_uid", [r["row_uid"] for r in records], pa.string())
    add("file", [r["file"] for r in records], pa.string())
    add("sheet", [r["sheet"] for r in records], pa.string())
    add("row_index", [int(r["row_index"]) for r in records], pa.int64())
    add("table_family", [r["table_family"] for r in records], pa.string())
    add("table_id", [r["table_id"] for r in records], pa.string())
    add("schema_id", [r["schema_id"] for r in records], pa.string())
    add("text", list(texts), pa.string())

    # typed scalar columns
    for c in O.STR_SCALAR_COLS:
        add(c, [None if _scalar(r, c) is None else str(_scalar(r, c)) for r in records],
            pa.string())
    for c in O.FLOAT_SCALAR_COLS:
        vals = []
        for r in records:
            v = _scalar(r, c)
            vals.append(float(v) if v is not None else None)
        add(c, vals, pa.float64())
    for c in O.DATE_SCALAR_COLS:
        add(c, [None if _scalar(r, c) is None else str(_scalar(r, c)) for r in records],
            pa.string())
    for c in O.INT_SCALAR_COLS:
        vals = []
        for r in records:
            v = _scalar(r, c)
            vals.append(int(v) if v is not None else None)
        add(c, vals, pa.int64())

    # dense vector (fixed-size list)
    flat = np.ascontiguousarray(vecs.reshape(-1), dtype=np.float32)
    add_vec = pa.FixedSizeListArray.from_arrays(pa.array(flat, type=pa.float32()), EMB_DIM)
    arrays.append(add_vec)
    names.append("vector")

    # tabicl vector + flag
    tflat = np.ascontiguousarray(tvecs.reshape(-1), dtype=np.float32)
    tarr = pa.FixedSizeListArray.from_arrays(pa.array(tflat, type=pa.float32()), TABICL_DIM)
    arrays.append(tarr)
    names.append("tabicl_vector")
    add("has_tabicl", [bool(b) for b in has_tabicl], pa.bool_())

    return pa.Table.from_arrays(arrays, names=names)


# --------------------------------------------------------------------------- #
# Main build
# --------------------------------------------------------------------------- #
def build(data_dir: str, db_path: str, use_tabicl: bool = True,
          batch_size: int = 64, device: str = "cuda",
          tabicl_max_ctx: int = 1024, max_rows: int | None = None) -> dict:
    import lancedb

    t0 = time.time()
    files = discover_files(data_dir)
    print(f"[build] {len(files)} files under {data_dir}")
    records = list(load_folder(data_dir, files=files))
    if max_rows:
        records = records[:max_rows]
    t_ingest = time.time() - t0
    print(f"[build] ingested {len(records)} rows in {t_ingest:.1f}s")

    # serialize + dense embed
    t1 = time.time()
    texts = [serialize_record(r) for r in records]
    vecs = embed_texts(texts, batch_size=batch_size, device=device,
                       show_progress=True)
    free_embedder()
    t_embed = time.time() - t1
    print(f"[build] bge-m3 embedded {len(texts)} rows ({EMB_DIM}-d) in {t_embed:.1f}s")

    # optional TabICL channel
    tvecs = np.zeros((len(records), TABICL_DIM), dtype=np.float32)
    has_tabicl = np.zeros(len(records), dtype=bool)
    n_tabicl = 0
    t_tabicl = 0.0
    if use_tabicl:
        from rag.embed.tabicl_adapter import extract_corpus_embeddings, free_tabicl
        t2 = time.time()
        emb_map = extract_corpus_embeddings(records, max_ctx=tabicl_max_ctx,
                                            device=device, verbose=True)
        uid_to_idx = {r["row_uid"]: i for i, r in enumerate(records)}
        for uid, v in emb_map.items():
            i = uid_to_idx.get(uid)
            if i is not None:
                tvecs[i] = v
                has_tabicl[i] = True
        n_tabicl = int(has_tabicl.sum())
        free_tabicl()
        t_tabicl = time.time() - t2
        print(f"[build] TabICL channel: {n_tabicl} rows embedded in {t_tabicl:.1f}s")

    # write LanceDB
    t3 = time.time()
    tbl_arrow = _build_arrow_table(records, texts, vecs, tvecs, has_tabicl)
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    db = lancedb.connect(db_path)
    # mode="overwrite" atomically replaces any existing table. (The earlier
    # list_tables()+drop_table guard could leave a stale table that made
    # create_table raise "Table 'rows' already exists" on rebuild.)
    try:
        tbl = db.create_table(TABLE_NAME, data=tbl_arrow, mode="overwrite")
    except TypeError:  # very old lancedb without mode= : drop then create
        if TABLE_NAME in db.list_tables():
            db.drop_table(TABLE_NAME)
        tbl = db.create_table(TABLE_NAME, data=tbl_arrow)

    # indexes
    try:
        tbl.create_index(metric="cosine", vector_column_name="vector")
        ann = "IVF_PQ(cosine)"
    except Exception as e:
        ann = f"skipped ({type(e).__name__})"
        print(f"[build] vector ANN index skipped (flat search will be used): {e}")
    tbl.create_fts_index("text", use_tantivy=False, replace=True)
    n_scalar = 0
    for c in O.SCALAR_INDEX_COLS:
        if c in tbl_arrow.column_names:
            try:
                tbl.create_scalar_index(c, replace=True)
                n_scalar += 1
            except Exception as e:
                print(f"[build] scalar index on {c} skipped: {e}")
    tbl.optimize()
    t_index = time.time() - t3
    total = time.time() - t0

    import collections
    fam = dict(collections.Counter(r["table_family"] for r in records))
    n_tables = len({r["table_id"] for r in records})
    stats = {
        "rows": len(records), "files": len(files), "tables": n_tables,
        "by_family": fam, "emb_dim": EMB_DIM,
        "tabicl_rows": n_tabicl, "tabicl_enabled": bool(use_tabicl),
        "vector_index": ann, "scalar_indexes": n_scalar,
        "timings_s": {"ingest": round(t_ingest, 1), "embed": round(t_embed, 1),
                      "tabicl": round(t_tabicl, 1), "index_write": round(t_index, 1),
                      "total": round(total, 1)},
        "db_path": db_path, "table": TABLE_NAME,
    }
    with open(os.path.join(db_path, "build_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print("\n[build] ===== STATS =====")
    print(json.dumps(stats, indent=2))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--no-tabicl", dest="tabicl", action="store_false")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tabicl-max-ctx", type=int, default=1024)
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()
    build(args.data, args.db, use_tabicl=args.tabicl, batch_size=args.batch_size,
          device=args.device, tabicl_max_ctx=args.tabicl_max_ctx,
          max_rows=args.max_rows)


if __name__ == "__main__":
    main()
