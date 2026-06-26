#!/usr/bin/env python
"""Grounded chat over a TabCL index — a terminal REPL (or one-shot) for the
``/chat`` engine, pointed at ANY LanceDB index, so you can chat over your own
folder of spreadsheets.

Usage:
    # interactive REPL over a folder you indexed yourself
    python -m rag.chat_cli --db /path/to/index

    # one-shot question (no REPL), useful for scripts
    python -m rag.chat_cli --db /path/to/index "What is the notional of trade SWP-0001?"

    # quick start over the default demo corpus
    python -m rag.chat_cli

Typically launched by ``make chat DATA=/my/folder``, which builds the index over
your folder first. Answers are grounded in the retrieved rows and cite their
source (file / sheet / row). If the local Ollama chat model is unavailable, the
reply says so (insufficient context) instead of guessing — the same contract the
``/chat`` HTTP endpoint uses (``rag.chat.generate.generate_answer``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from rag.retrieval.pipeline import DEFAULT_DB

DEFAULT_CHAT_MODEL = "llama3:latest"


def _detect_device(requested: str) -> str:
    """Resolve ``auto`` to cuda when a GPU is present, else cpu (so the CLI runs
    unchanged on a CPU-only machine)."""
    if requested != "auto":
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _row_count(db: str) -> int | None:
    """Best-effort indexed-row count from the index's ``build_stats.json``."""
    try:
        with open(os.path.join(db, "build_stats.json")) as f:
            return int(json.load(f)["rows"])
    except Exception:
        return None


def _provenance(c: dict) -> str:
    row = c.get("row")
    parts = [c.get("file"), c.get("sheet"),
             (f"row {row}" if row is not None else None)]
    return " · ".join(str(p) for p in parts if p)


def _print_answer(resp: dict) -> None:
    """Print the grounded answer text followed by its resolved citations."""
    ans = resp.get("answer", {}) or {}
    text = (ans.get("answer_text") or "").strip()
    if not resp.get("llm_available", True):
        # Ollama down / invalid output: answer_text already explains it.
        print(text or "(the local chat model is unavailable — start 'ollama serve' "
                       "and pull the chat model)")
        return
    if ans.get("insufficient_context"):
        print(text or "I couldn't find that in the indexed rows.")
    else:
        print(text or "(no answer)")
    for c in resp.get("citations", []) or []:
        print(f"  [{c.get('context_id')}] {_provenance(c)}")


def _answer_once(question: str, *, db: str, k: int, model: str, device: str,
                 use_tabicl: bool, use_rerank: bool, use_llm: bool,
                 temperature: float, history: list[dict]) -> dict:
    # Imported lazily so --help / arg errors don't pay the heavy import cost.
    from rag.chat.retrieve import build_retrieve_payload
    from rag.chat.generate import generate_answer
    from rag.chat.schemas import ChatReq, ChatTurn

    retrieved = build_retrieve_payload(
        question, k=k, use_tabicl=use_tabicl, use_reranker=use_rerank,
        use_llm=use_llm, device=device, db_path=db,
    )
    req = ChatReq(
        question=question, k=k, model=model, temperature=temperature,
        use_tabicl=use_tabicl, use_reranker=use_rerank, use_llm=use_llm,
        history=[ChatTurn(**t) for t in history] or None,
    )
    return generate_answer(req, retrieved, model=model, device=device)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("question", nargs="?",
                    help="one-shot question; omit for an interactive REPL")
    ap.add_argument("--db", default=DEFAULT_DB,
                    help="LanceDB index to ground on (default: the demo corpus index)")
    ap.add_argument("-k", type=int, default=8, help="rows retrieved per question")
    ap.add_argument("--model", default=None,
                    help="ollama chat model (default $TABCL_CHAT_MODEL or "
                         f"{DEFAULT_CHAT_MODEL})")
    ap.add_argument("--device", default="auto", help="auto|cuda|cpu")
    ap.add_argument("--tabicl", action="store_true",
                    help="enable the TabICL within-table channel")
    ap.add_argument("--no-rerank", dest="rerank", action="store_false")
    ap.add_argument("--no-llm", dest="llm", action="store_false",
                    help="disable the LLM query-parser (regex pre-filter only)")
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    device = _detect_device(args.device)
    model = args.model or os.environ.get("TABCL_CHAT_MODEL", DEFAULT_CHAT_MODEL)

    if not os.path.isdir(args.db):
        print(f"[chat] no index at {args.db}\n"
              f"       build one first:  make chat DATA=/path/to/your/spreadsheets",
              file=sys.stderr)
        sys.exit(2)

    common = dict(db=args.db, k=args.k, model=model, device=device,
                  use_tabicl=args.tabicl, use_rerank=args.rerank,
                  use_llm=args.llm, temperature=args.temperature)

    # One-shot mode: answer and exit (no banner — pipe-friendly).
    if args.question:
        _print_answer(_answer_once(args.question, history=[], **common))
        return

    # Interactive REPL.
    n = _row_count(args.db)
    rows = f" ({n:,} rows)" if isinstance(n, int) else ""
    print(f"[chat] grounded over {args.db}{rows}. Ask a question; Ctrl-D to exit.")
    if device == "cpu":
        print("[chat] running on CPU (no GPU detected) — the first answer may be slow.")
    print(f"[chat] model={model}  k={args.k}  tabicl={args.tabicl}")

    history: list[dict] = []
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in (":q", ":quit", ":exit"):
            break
        try:
            resp = _answer_once(q, history=history[-8:], **common)
        except Exception as e:  # keep the REPL alive on a transient failure
            print(f"[chat] error: {type(e).__name__}: {e}")
            continue
        _print_answer(resp)
        atext = (resp.get("answer", {}) or {}).get("answer_text") or ""
        history += [{"role": "user", "content": q},
                    {"role": "assistant", "content": atext.strip()}]


if __name__ == "__main__":
    main()
