"""sklearn-style TabICL predict helper for the TabCL serving layer.

Loads a TabICL **classifier** checkpoint and exposes a tiny ``fit(context)`` /
``predict`` / ``predict_proba`` interface. Designed to be imported by the
Sprint 6 FastAPI server.

Checkpoint resolution (``checkpoint=`` argument):
  * ``"auto"`` (default) — use the latest local checkpoint under
    ``tabicl_train/checkpoints/`` (our from-scratch small model) if one exists;
    otherwise fall back to the RELEASED weights (auto-downloaded from HF Hub,
    repo ``jingang/TabICL``).
  * ``"released"`` — always use the released weights.
  * a path to a ``*.ckpt`` file — load it directly (``allow_auto_download=False``).
  * a path to a directory — load the latest ``step-<N>.ckpt`` inside it.

Both our trainer's checkpoints (see ``tabicl_train/train_small.py``) and the
released weights are ``{"config": ..., "state_dict": ...}`` dicts, which
``TabICLClassifier(model_path=...)`` consumes directly — so the same code path
loads either.

NOTE: our small from-scratch model is an explicitly scaled-down method demo and
is substantially weaker than the released weights. For real accuracy use
``checkpoint="released"``.

Example
-------
    from serve.tabicl_predict import TabICLPredictor
    clf = TabICLPredictor(checkpoint="released")   # or "auto"
    clf.fit(X_context, y_context)                   # in-context "training" set
    proba = clf.predict_proba(X_query)
    preds = clf.predict(X_query)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import numpy as np

from tabicl import TabICLClassifier

# repo_root/serve/tabicl_predict.py -> repo_root/tabicl_train/checkpoints
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_DIR = _REPO_ROOT / "tabicl_train" / "checkpoints"

PathLike = Union[str, "os.PathLike[str]", Path]


def find_latest_checkpoint(ckpt_dir: PathLike) -> Optional[Path]:
    """Return the highest-step ``step-<N>.ckpt`` in ``ckpt_dir``, or ``None``.

    Mirrors ``tabicl.train._run.Trainer.get_latest_checkpoint``.
    """
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return None
    ckpts = [f for f in ckpt_dir.iterdir() if f.name.startswith("step-") and f.suffix == ".ckpt"]
    if not ckpts:
        return None
    try:
        return max(ckpts, key=lambda p: int(p.name.split("-")[1].split(".")[0]))
    except (IndexError, ValueError):
        # Fall back to mtime if a filename doesn't parse.
        return max(ckpts, key=lambda p: p.stat().st_mtime)


def resolve_checkpoint(
    checkpoint: Union[str, PathLike] = "auto",
    ckpt_dir: PathLike = DEFAULT_CKPT_DIR,
) -> tuple[Optional[Path], str]:
    """Resolve the ``checkpoint`` argument to a concrete source.

    Returns ``(model_path, source)`` where ``model_path`` is a ``Path`` to a
    local checkpoint file or ``None`` (meaning: use released weights), and
    ``source`` is one of ``"local"`` / ``"released"`` for logging.
    """
    if checkpoint == "released":
        return None, "released"

    if checkpoint == "auto":
        latest = find_latest_checkpoint(ckpt_dir)
        if latest is not None:
            return latest, "local"
        return None, "released"

    # explicit path (file or directory)
    p = Path(checkpoint)
    if p.is_dir():
        latest = find_latest_checkpoint(p)
        if latest is None:
            raise FileNotFoundError(f"No 'step-<N>.ckpt' found in directory: {p}")
        return latest, "local"
    if p.is_file():
        return p, "local"
    raise FileNotFoundError(f"Checkpoint path does not exist: {p}")


class TabICLPredictor:
    """Thin sklearn-style wrapper around :class:`tabicl.TabICLClassifier`.

    Parameters
    ----------
    checkpoint : str | path, default "auto"
        See module docstring for resolution rules.
    device : str | None, default None
        Torch device ("cuda"/"cpu"). ``None`` lets TabICL auto-select.
    n_estimators : int, default 8
        Number of ensemble members (feature/class shuffles). Use 1 for a single
        deterministic forward (e.g. when also extracting row embeddings).
    random_state : int, default 42
    use_amp : "auto" | bool, default "auto"
        Mixed-precision inference; "auto" enables fp16 on CUDA.
    ckpt_dir : path, default tabicl_train/checkpoints
        Where "auto" looks for our locally trained checkpoints.
    allow_auto_download : bool, default True
        Whether the released-weights fallback may download from HF Hub.
    **clf_kwargs
        Forwarded to :class:`tabicl.TabICLClassifier`.
    """

    def __init__(
        self,
        checkpoint: Union[str, PathLike] = "auto",
        *,
        device: Optional[str] = None,
        n_estimators: int = 8,
        random_state: int = 42,
        use_amp: Union[str, bool] = "auto",
        ckpt_dir: PathLike = DEFAULT_CKPT_DIR,
        allow_auto_download: bool = True,
        **clf_kwargs,
    ) -> None:
        model_path, source = resolve_checkpoint(checkpoint, ckpt_dir)
        self.checkpoint_path: Optional[Path] = model_path
        self.source: str = source

        # Local checkpoints must exist on disk: never silently download over them.
        # Released fallback (model_path None) keeps the caller's download policy.
        eff_auto_download = allow_auto_download if model_path is None else False

        self.clf = TabICLClassifier(
            model_path=str(model_path) if model_path is not None else None,
            allow_auto_download=eff_auto_download,
            device=device,
            n_estimators=n_estimators,
            random_state=random_state,
            use_amp=use_amp,
            **clf_kwargs,
        )
        self._fitted = False

    # --- sklearn-style API ------------------------------------------------
    def fit(self, X, y) -> "TabICLPredictor":
        """Set the in-context support set. (TabICL does no gradient training here.)"""
        X = np.asarray(X)
        y = np.asarray(y)
        self.clf.fit(X, y)
        self._fitted = True
        return self

    def predict(self, X) -> np.ndarray:
        self._check_fitted()
        return self.clf.predict(np.asarray(X))

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        return self.clf.predict_proba(np.asarray(X))

    # --- conveniences -----------------------------------------------------
    @property
    def classes_(self):
        self._check_fitted()
        return self.clf.classes_

    @property
    def model_config(self) -> dict:
        """The architecture config of the loaded checkpoint (after fit)."""
        return getattr(self.clf, "model_config_", {})

    def info(self) -> dict:
        return {
            "source": self.source,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
            "fitted": self._fitted,
            "n_estimators": self.clf.n_estimators,
            "device": self.clf.device,
        }

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit(X_context, y_context) before predict/predict_proba.")

    def __repr__(self) -> str:
        ck = str(self.checkpoint_path) if self.checkpoint_path else "<released>"
        return f"TabICLPredictor(source={self.source!r}, checkpoint={ck!r}, fitted={self._fitted})"


def load_predictor(checkpoint: Union[str, PathLike] = "auto", **kwargs) -> TabICLPredictor:
    """Convenience factory mirroring ``TabICLPredictor(checkpoint, **kwargs)``."""
    return TabICLPredictor(checkpoint, **kwargs)


# ---------------------------------------------------------------------------
# Self-test / validation: `python serve/tabicl_predict.py`
# ---------------------------------------------------------------------------
def _selftest() -> int:
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    X, y = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.4, random_state=0, stratify=y
    )
    rng = np.random.default_rng(0)
    rand_acc = accuracy_score(yte, rng.integers(0, 3, size=len(yte)))
    print(f"[baseline] random-guess accuracy on iris test = {rand_acc:.3f}")

    results = []

    # 1) Released weights (the validated path the Sprint 6 server relies on).
    print("\n=== Released weights ===")
    pred = TabICLPredictor(checkpoint="released", n_estimators=4)
    print("  info:", pred.info())
    pred.fit(Xtr, ytr)
    acc = accuracy_score(yte, pred.predict(Xte))
    proba = pred.predict_proba(Xte)
    print(f"  loaded config: embed_dim={pred.model_config.get('embed_dim')} "
          f"col_feature_group={pred.model_config.get('col_feature_group')}")
    print(f"  accuracy={acc:.3f}  proba.shape={proba.shape}")
    assert acc > 0.8, "released weights should easily exceed 0.8 on iris"
    results.append(("released", acc))

    # 2) Auto-resolution: report what it picks (local trained ckpt if present).
    print("\n=== Auto resolution ===")
    mp, src = resolve_checkpoint("auto")
    print(f"  auto -> source={src} path={mp}")

    # 3) Our small from-scratch checkpoint, if one exists yet (smoke or real).
    print("\n=== Local small checkpoint (if available) ===")
    candidate = None
    for d in (DEFAULT_CKPT_DIR, _REPO_ROOT / "tabicl_train" / "checkpoints_smoke"):
        latest = find_latest_checkpoint(d)
        if latest is not None:
            candidate = latest
            break
    if candidate is None:
        print("  (no local checkpoint yet — skipping; train via tabicl_train/train_small.py)")
    else:
        pred2 = TabICLPredictor(checkpoint=candidate, n_estimators=4)
        print("  info:", pred2.info())
        pred2.fit(Xtr, ytr)
        acc2 = accuracy_score(yte, pred2.predict(Xte))
        print(f"  loaded config: embed_dim={pred2.model_config.get('embed_dim')} "
              f"col_feature_group={pred2.model_config.get('col_feature_group')}")
        print(f"  accuracy={acc2:.3f}  (random baseline {rand_acc:.3f})")
        results.append((f"local:{candidate.name}", acc2))

    print("\n=== SUMMARY ===")
    for name, acc in results:
        print(f"  {name:32s} acc={acc:.3f}")
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
