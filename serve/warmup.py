#!/usr/bin/env python
"""One-time model warm-up for the offline TabCL demo.

Populates the project-local HuggingFace cache (``$HF_HOME``, set by the Makefile
to ``./.hfcache``) with the two retrieval models the server needs:

    * ``BAAI/bge-m3``              (dense embedder, must match the built index)
    * ``BAAI/bge-reranker-v2-m3``  (cross-encoder reranker)

This is the ONLY step that may touch the network. After it runs once, the same
``$HF_HOME`` serves every later run with ``HF_HUB_OFFLINE=1``.

Efficiency: if a model already exists in another local HF cache (by default the
user cache ``~/.cache/huggingface/hub``), we **hardlink** it into ``$HF_HOME/hub``
instead of re-downloading — instant and near-zero extra disk. Falls back to a
normal download when no local copy is found.

Ollama (``llama3.2:3b``) is pulled by the Makefile, not here.

Usage:
    HF_HOME=./.hfcache python serve/warmup.py
    HF_HOME=./.hfcache python serve/warmup.py --no-seed   # force fresh download
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# Loaded + verified (sentence-transformers).
MODELS = ["BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"]
# Seed-only (hardlinked if locally present): the released TabICL weights, so the
# /predict "released" path also works offline. Not load-verified here (loaded by
# the `tabicl` library, not sentence-transformers); harmless if absent.
SEED_ONLY = ["jingang/TabICL"]


def _repo_dir(repo_id: str) -> str:
    return "models--" + repo_id.replace("/", "--")


def _hub_dir() -> Path:
    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        hf_home = str(Path(__file__).resolve().parent.parent / ".hfcache")
        os.environ["HF_HOME"] = hf_home
    return Path(hf_home) / "hub"


def _seed_from_local(repo_id: str, target_hub: Path, source_hub: Path) -> bool:
    """Hardlink an already-cached model dir into target_hub. Returns True on success."""
    src = source_hub / _repo_dir(repo_id)
    dst = target_hub / _repo_dir(repo_id)
    if dst.exists():
        return True
    if not src.is_dir():
        return False

    def _link(s, d):
        try:
            os.link(s, d)            # hardlink: share blob storage, instant
        except OSError:
            shutil.copy2(s, d)       # cross-device fallback

    target_hub.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(src, dst, symlinks=True, copy_function=_link)
        print(f"  seeded {repo_id} from {src} (hardlinked)")
        return True
    except Exception as e:
        print(f"  seed failed for {repo_id} ({type(e).__name__}: {e}); will download")
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-seed", action="store_true",
                    help="skip seeding from an existing local cache; download fresh")
    ap.add_argument("--seed-from", default=str(Path.home() / ".cache" / "huggingface" / "hub"),
                    help="source HF hub cache to hardlink from (default: user cache)")
    args = ap.parse_args()

    hub = _hub_dir()
    print(f"[warmup] HF_HOME={os.environ['HF_HOME']}  (hub={hub})")
    source_hub = Path(args.seed_from)

    if not args.no_seed and source_hub.is_dir():
        for m in MODELS + SEED_ONLY:
            _seed_from_local(m, hub, source_hub)

    # Loading the models validates the cache is complete. Force CPU here so the
    # warm-up never contends with a concurrent GPU training job.
    print("[warmup] loading models to verify the cache (CPU)…")
    from sentence_transformers import SentenceTransformer, CrossEncoder

    emb = SentenceTransformer("BAAI/bge-m3", device="cpu")
    _ = emb.encode(["warmup"], normalize_embeddings=True)
    print("  bge-m3 OK")

    rr = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu")
    _ = rr.predict([["q", "d"]])
    print("  bge-reranker-v2-m3 OK")

    print("[warmup] done — models cached under $HF_HOME; offline serving ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
