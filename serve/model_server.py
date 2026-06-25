"""TabCL serving layer — one FastAPI app for the one-`make` demo.

Endpoints
---------
* ``GET  /``        -> serves ``web/index.html`` (the search page).
* ``POST /search``  -> hybrid RAG search over the spreadsheet corpus.
                       Body: ``{"query": str, "k"?: int, "use_tabicl"?: bool,
                       "use_reranker"?: bool, "use_llm"?: bool}``.
                       Returns ``{results, parsed_filters, semantic_string, ...}``.
* ``POST /predict`` -> a tiny TabICL in-context-learning demo (named dataset or a
                       small JSON {X_train,y_train,X_test}). Showcases the
                       "train our own + serve" milestone.
* ``GET  /health``  -> ``{status, index_rows, tabicl_checkpoint_in_use,
                       models_loaded, device}``.

Design notes (mlops-serving-expert):
* The heavy models (bge-m3 embedder, bge-reranker-v2-m3 cross-encoder, TabICL)
  are loaded **lazily** so an idle server holds ~no VRAM and never fights a
  concurrent training job. The RAG models are owned by ``rag.retrieval.pipeline``
  (a module-level singleton); the TabICL predictor is cached in ``STATE`` on the
  first ``/predict`` call.
* **GPU-memory-aware:** at startup we probe free VRAM. If less than
  ``MIN_CUDA_FREE_GB`` is free (e.g. the trainer is mid-run), we fall back to CPU
  for the RAG models so the demo still works. Override with ``TABCL_DEVICE``.
* Offline: this module never forces network on/off — the Makefile exports
  ``HF_HOME`` / ``HF_HUB_OFFLINE`` / ``TRANSFORMERS_OFFLINE`` so a warmed cache
  serves with the network down. Run directly and it uses whatever HF cache exists.

Run (localhost only):
    uvicorn serve.model_server:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# repo_root/serve/model_server.py -> repo_root
_REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = _REPO_ROOT / "web"
INDEX_HTML = WEB_DIR / "index.html"

# Minimum free VRAM (GB) below which we serve the RAG models on CPU.
MIN_CUDA_FREE_GB = float(os.environ.get("TABCL_MIN_CUDA_FREE_GB", "5"))

# Default local chat model for /chat (the installed llama 8B tag). A per-request
# ``model`` (e.g. "llama3.2:3b") overrides it. Resolved at request time so the env
# var can change between runs without re-importing.
DEFAULT_CHAT_MODEL = "llama3:latest"


def _chat_model() -> str:
    return os.environ.get("TABCL_CHAT_MODEL", DEFAULT_CHAT_MODEL)


def _ollama_probe() -> dict:
    """Best-effort Ollama liveness probe via its ``/api/version`` endpoint.

    Never raises; returns ``{"available": bool, "version": str|None}``. Used by
    ``/health`` so an operator can see whether the local chat model can be served.
    """
    import json
    import urllib.request

    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip()
    if not host.startswith("http"):
        host = "http://" + host
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/version", timeout=1.5) as r:
            data = json.loads(r.read().decode("utf-8"))
        return {"available": True, "version": data.get("version")}
    except Exception:
        return {"available": False, "version": None}

STATE: dict[str, Any] = {
    "device": "cpu",
    "index_rows": None,
    "tabicl_checkpoint": None,
    "tabicl_source": None,
    "predictors": {},          # cache keyed by f"{checkpoint}|{n_estimators}"
}

# numpy float/int scalar types (LanceDB rows / TabICL outputs may carry them);
# captured once so the JSON sanitizer below can coerce them at the leaves.
try:                                # numpy is a hard dep, but stay defensive
    import numpy as _np
    _NP_FLOATING = (_np.floating,)
    _NP_INTEGER = (_np.integer,)
except Exception:                   # pragma: no cover
    _NP_FLOATING = ()
    _NP_INTEGER = ()


def _json_safe(obj: Any) -> Any:
    """Recursively make a payload strict-JSON serialisable.

    Starlette's ``JSONResponse`` (FastAPI's default) renders with
    ``allow_nan=False``, so a single ``NaN``/``+Inf``/``-Inf`` float anywhere in
    the response raises ``ValueError: Out of range float values are not JSON
    compliant`` -> HTTP 500. These non-finite values legitimately occur in a
    ``/search`` result (an empty numeric cell surfaced in ``fields``; a channel
    score such as ``cross`` that defaults to ``NaN`` when a row wasn't reranked).

    This cleaner walks dicts/lists and replaces every non-finite float with
    ``None`` (-> JSON ``null``, which the web UI already renders as an em-dash).
    The **shape is unchanged** — only NaN/Inf scalars become null. numpy float/int
    scalars are coerced to plain Python at the leaves so they serialise too.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if _NP_FLOATING and isinstance(obj, _NP_FLOATING):
        f = float(obj)
        return f if math.isfinite(f) else None
    if _NP_INTEGER and isinstance(obj, _NP_INTEGER):
        return int(obj)
    return obj


# --------------------------------------------------------------------------- #
# device / startup helpers
# --------------------------------------------------------------------------- #
def _pick_device() -> str:
    """Choose cuda/cpu for the RAG models, being a polite GPU citizen."""
    override = os.environ.get("TABCL_DEVICE")
    if override:
        return override
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        free_b, _total_b = torch.cuda.mem_get_info()
        free_gb = free_b / (1024 ** 3)
        return "cuda" if free_gb >= MIN_CUDA_FREE_GB else "cpu"
    except Exception:
        return "cpu"


def _index_row_count() -> Optional[int]:
    """Authoritative row count straight from the LanceDB table (cheap)."""
    try:
        from rag.retrieval import pipeline as P
        import lancedb

        db = lancedb.connect(P.DEFAULT_DB)
        return db.open_table(P.TABLE_NAME).count_rows()
    except Exception:
        # fall back to the build stats file
        try:
            import json
            from rag.retrieval import pipeline as P

            with open(os.path.join(P.DEFAULT_DB, "build_stats.json")) as f:
                return int(json.load(f)["rows"])
        except Exception:
            return None


def _resolve_tabicl() -> tuple[Optional[str], str]:
    try:
        from serve.tabicl_predict import resolve_checkpoint

        path, source = resolve_checkpoint("auto")
        return (str(path) if path else None), source
    except Exception as e:  # pragma: no cover - informational only
        return None, f"unresolved ({type(e).__name__})"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Lightweight startup only: probe device, count index rows, resolve the
    # TabICL checkpoint. Heavy models load lazily on first use.
    STATE["device"] = _pick_device()
    STATE["index_rows"] = _index_row_count()
    ckpt, src = _resolve_tabicl()
    STATE["tabicl_checkpoint"] = ckpt
    STATE["tabicl_source"] = src
    print(f"[server] device={STATE['device']} index_rows={STATE['index_rows']} "
          f"tabicl={src}:{ckpt}")
    yield
    # release cached predictors on shutdown
    STATE["predictors"] = {}


app = FastAPI(title="TabCL — hybrid RAG over spreadsheets", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# request models
# --------------------------------------------------------------------------- #
# RAG-fetch + chat request bodies live with the chat contract (schemas.py only
# imports pydantic, so this top-level import is cheap; the heavy retrieve/generate
# code is still imported lazily inside the endpoints).
from rag.chat.schemas import RetrieveReq, ChatReq  # noqa: E402


class SearchReq(BaseModel):
    query: str
    k: int = 10
    use_tabicl: bool = False
    use_reranker: bool = True
    use_llm: bool = True


class PredictReq(BaseModel):
    # Either give a named demo dataset...
    dataset: Optional[str] = None          # "iris" | "wine" | "breast_cancer"
    test_size: float = 0.4
    # ...or supply your own tiny in-context support set + query rows.
    X_train: Optional[list[list[float]]] = None
    y_train: Optional[list[Union[int, str]]] = None
    X_test: Optional[list[list[float]]] = None
    n_estimators: int = 4
    # "auto" -> our latest from-scratch checkpoint (else released);
    # "released" -> the strong published v2 weights.
    checkpoint: str = "auto"


# --------------------------------------------------------------------------- #
# routes
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health():
    loaded = {}
    try:
        from rag.retrieval import pipeline as P

        eng = P._ENGINE
        loaded = {
            "retrieval_engine": eng is not None,
            "embedder": bool(eng and eng._embedder is not None),
            "reranker": bool(eng and eng._reranker is not None),
        }
    except Exception:
        loaded = {"retrieval_engine": False, "embedder": False, "reranker": False}
    loaded["tabicl_predictor"] = bool(STATE["predictors"])
    # /health carries no float fields today (ints/strings/bools only), so it is
    # NaN-safe; run it through the cleaner anyway for uniform, future-proof safety.
    return JSONResponse(_json_safe({
        "status": "ok",
        "index_rows": STATE["index_rows"],
        "tabicl_checkpoint_in_use": STATE["tabicl_checkpoint"],
        "tabicl_source": STATE["tabicl_source"],
        "models_loaded": loaded,
        "device": STATE["device"],
        "chat_model": _chat_model(),
        "ollama": _ollama_probe(),
    }))


def _shape_result(r: dict) -> dict:
    """Reshape a pipeline result into the demo's API contract.

    Delegates to the single shared shaper in ``rag.chat.retrieve`` so ``/search``,
    ``/retrieve`` and ``/chat`` never drift apart.
    """
    from rag.chat.retrieve import shape_result

    return shape_result(r)


@app.post("/search")
def search(req: SearchReq):
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="query must be non-empty")
    try:
        from rag.retrieval.pipeline import search_with_parse
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"pipeline import failed: {e}")

    device = STATE["device"]
    # Parse EXACTLY ONCE. ``search_with_parse`` parses the query a single time
    # inside the pipeline and returns ``(results, parsed)``. This replaces the
    # former pattern (a standalone ``parse_query()`` for display + a second parse
    # inside ``search()``), which fired the Ollama 3B call TWICE on thin/semantic
    # queries. The returned ``ParsedQuery`` carries the same ``semantic_string`` +
    # filters, so the ``parsed_filters``/``semantic_string`` JSON shape below is
    # unchanged (stable contract for the web UI).
    try:
        results, parsed = search_with_parse(
            req.query, k=req.k, use_tabicl=req.use_tabicl,
            use_reranker=req.use_reranker, device=device, use_llm=req.use_llm,
        )
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"search failed: {e}")

    # Sanitize NaN/Inf -> null across the WHOLE payload before serialization.
    # Non-finite floats legitimately appear here (empty numeric cells in a row's
    # ``fields``; a ``cross`` score that defaults to NaN when a row wasn't
    # reranked, e.g. ``use_reranker=False``). Starlette's JSONResponse uses
    # ``allow_nan=False``, so without this a single NaN -> HTTP 500. Shape is
    # preserved: NaN/Inf just become null (the UI renders that as an em-dash).
    return JSONResponse(_json_safe({
        "query": req.query,
        "k": req.k,
        "use_tabicl": req.use_tabicl,
        "device": device,
        "semantic_string": parsed.semantic_string,
        "parsed_filters": [
            {"field": f.field, "op": f.op, "value": f.value, "priority": f.priority}
            for f in parsed.filters
        ],
        "results": [_shape_result(r) for r in results],
    }))


def _named_dataset(name: str):
    import sklearn.datasets as ds

    loaders = {
        "iris": ds.load_iris,
        "wine": ds.load_wine,
        "breast_cancer": ds.load_breast_cancer,
    }
    if name not in loaders:
        raise HTTPException(status_code=400,
                            detail=f"unknown dataset '{name}'; choose one of {sorted(loaders)}")
    X, y = loaders[name](return_X_y=True)
    return X, y, list(getattr(ds, f"load_{name}")().target_names)


@app.post("/predict")
def predict(req: PredictReq):
    """Tiny TabICL in-context-learning demo (showcases train-our-own + serve)."""
    import numpy as np

    # Build the in-context support set + query rows.
    target_names = None
    if req.X_train is not None and req.y_train is not None and req.X_test is not None:
        X_train = np.asarray(req.X_train, dtype=float)
        y_train = np.asarray(req.y_train)
        X_test = np.asarray(req.X_test, dtype=float)
        meta = {"dataset": "custom"}
    else:
        from sklearn.model_selection import train_test_split

        name = req.dataset or "iris"
        X, y, target_names = _named_dataset(name)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=req.test_size, random_state=0, stratify=y
        )
        meta = {"dataset": name, "test_accuracy_available": True}

    # Lazy-load + cache the predictor, keyed by (checkpoint, n_estimators).
    key = f"{req.checkpoint}|{req.n_estimators}"
    clf = STATE["predictors"].get(key)
    if clf is None:
        try:
            from serve.tabicl_predict import TabICLPredictor

            dev = STATE["device"] if STATE["device"] in ("cuda", "cpu") else None
            clf = TabICLPredictor(
                checkpoint=req.checkpoint, n_estimators=req.n_estimators, device=dev,
            )
            STATE["predictors"][key] = clf
        except Exception as e:  # pragma: no cover
            raise HTTPException(status_code=500, detail=f"TabICL load failed: {e}")
    try:
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"TabICL predict failed: {e}")

    out: dict[str, Any] = {
        "predictions": np.asarray(preds).tolist(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "classes": np.asarray(clf.classes_).tolist(),
        "checkpoint": clf.info(),
        **meta,
    }
    if target_names is not None:
        out["target_names"] = list(map(str, target_names))
    # If we made the split ourselves, report accuracy so the demo is meaningful.
    if "test_accuracy_available" in meta:
        from sklearn.metrics import accuracy_score

        out["test_accuracy"] = round(float(accuracy_score(y_test, preds)), 4)
    # Predictions are class labels and accuracy is finite, so /predict is low-risk,
    # but route it through the same NaN/Inf cleaner for uniform JSON safety.
    return JSONResponse(_json_safe(out))


# --------------------------------------------------------------------------- #
# RAG-fetch + grounded chatbot (S12)
# --------------------------------------------------------------------------- #
@app.post("/retrieve")
def retrieve(req: RetrieveReq):
    """RAG-fetch: numbered, citable retrieval rows (no LLM). Body == ``RetrieveReq``."""
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="query must be non-empty")
    try:
        from rag.chat.retrieve import build_retrieve_payload
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"chat module import failed: {e}")
    try:
        payload = build_retrieve_payload(
            req.query, k=req.k, use_tabicl=req.use_tabicl,
            use_reranker=req.use_reranker, use_llm=req.use_llm,
            device=STATE["device"],
        )
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"retrieve failed: {e}")
    return JSONResponse(_json_safe(payload))


@app.post("/chat")
def chat(req: ChatReq):
    """Grounded structured answer over retrieved rows. Body == ``ChatReq``.

    Always answers HTTP 200: if the local LLM is down or returns invalid JSON, the
    reply carries ``insufficient_context=true`` and ``llm_available=false`` (never 500).
    """
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="question must be non-empty")
    try:
        from rag.chat.retrieve import build_retrieve_payload
        from rag.chat.generate import generate_answer
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"chat module import failed: {e}")

    device = STATE["device"]
    model = req.model or _chat_model()
    # Retrieval failing IS a hard error (the index is required); generation never is.
    try:
        retrieved = build_retrieve_payload(
            req.question, k=req.k, use_tabicl=req.use_tabicl,
            use_reranker=req.use_reranker, use_llm=req.use_llm, device=device,
        )
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"retrieve failed: {e}")
    resp = generate_answer(req, retrieved, model=model, device=device)
    return JSONResponse(_json_safe(resp))


# Mount static assets LAST so explicit routes above win. ``html=True`` lets a
# bare directory URL serve index.html. web/ holds only index.html today.
if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR), html=True), name="static")
