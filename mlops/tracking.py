"""Tiny MLflow logging helper for TabCL (Sprint 7).

A single context manager, :func:`track_run`, wraps an MLflow run so callers log
params / periodic metrics / final artifacts in three lines. It is **safe to call
unconditionally**: if no tracking server is configured (``MLFLOW_TRACKING_URI``
unset and no ``tracking_uri`` arg) it returns a **no-op handle** so training is
NEVER blocked by a missing/unreachable MLflow server.

Design notes (see experts/mlops-serving/entries/mlflow-local-tracking--2026-06-23.md):
- We log to the node1 tracking server over the SSH tunnel
  (``MLFLOW_TRACKING_URI=http://127.0.0.1:5000``). Artifacts are proxied
  (``mlflow-artifacts:/``), so ``log_artifact`` uploads through the server.
- Telemetry is disabled defensively (no egress; mlflow 2.22.5 has none anyway).
- We use explicit ``log_metric(step=...)`` (NOT ``autolog``): the TabICL trainer
  is a hand-rolled tqdm loop, so explicit logging is exact and offline-safe.

Usage
-----
    from mlops.tracking import track_run

    with track_run("step-3000", params={"lr": 1e-4, "max_steps": 3000},
                   experiment="tabcl-train") as run:
        for step in range(max_steps):
            ...
            run.log_metric("accuracy", acc, step=step)
            run.log_metric("ce", loss, step=step)
        run.log_artifact("checkpoints/step-3000.ckpt", artifact_path="checkpoints")

If ``MLFLOW_TRACKING_URI`` is unset the block runs identically but logs nothing.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator, Mapping

# Disable telemetry/egress before mlflow is imported anywhere (belt-and-suspenders;
# 2.22.5 has no telemetry, but a future 3.x bump would otherwise phone home).
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

__all__ = ["track_run", "RunHandle"]


class RunHandle:
    """Thin wrapper around the active MLflow run.

    When ``active`` is False every method is a no-op, so call sites need no
    ``if mlflow:`` guards.
    """

    def __init__(self, active: bool, mlflow_mod: Any = None, run: Any = None):
        self.active = active
        self._mlflow = mlflow_mod
        self.run = run

    @property
    def run_id(self) -> str | None:
        if self.active and self.run is not None:
            return self.run.info.run_id
        return None

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        if not self.active:
            return
        try:
            self._mlflow.log_metric(key, float(value), step=step)
        except Exception:  # never let logging crash training
            pass

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        if not self.active:
            return
        try:
            self._mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)
        except Exception:
            pass

    def log_params(self, params: Mapping[str, Any]) -> None:
        if not self.active:
            return
        try:
            self._mlflow.log_params({k: _stringify(v) for k, v in params.items()})
        except Exception:
            pass

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        if not self.active:
            return
        try:
            self._mlflow.set_tags({k: _stringify(v) for k, v in tags.items()})
        except Exception:
            pass

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        if not self.active:
            return
        try:
            if os.path.exists(local_path):
                self._mlflow.log_artifact(local_path, artifact_path=artifact_path)
        except Exception:
            pass

    def log_artifacts(self, local_dir: str, artifact_path: str | None = None) -> None:
        if not self.active:
            return
        try:
            if os.path.isdir(local_dir):
                self._mlflow.log_artifacts(local_dir, artifact_path=artifact_path)
        except Exception:
            pass


def _stringify(v: Any) -> str:
    """MLflow params are strings; keep them short and readable."""
    s = str(v)
    return s if len(s) <= 250 else s[:247] + "..."


def _resolve_uri(tracking_uri: str | None) -> str | None:
    return tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or None


@contextmanager
def track_run(
    run_name: str,
    params: Mapping[str, Any] | None = None,
    experiment: str = "tabcl-train",
    tags: Mapping[str, Any] | None = None,
    tracking_uri: str | None = None,
) -> Iterator[RunHandle]:
    """Open an MLflow run (or a no-op if no tracking server is configured).

    Parameters
    ----------
    run_name : human-readable run name (e.g. ``"step-3000"``).
    params   : one-shot config/hyperparams (stringified, immutable once set).
    experiment : experiment name; created if absent.
    tags     : optional run tags (e.g. host, git sha, prior type).
    tracking_uri : overrides ``MLFLOW_TRACKING_URI`` if given.

    Yields a :class:`RunHandle`. On a clean exit the run is marked FINISHED; on
    an exception it is marked FAILED and the exception re-raised.
    """
    uri = _resolve_uri(tracking_uri)
    if not uri:
        # No server configured -> no-op. Print once so it's obvious in logs.
        print("[tracking] MLFLOW_TRACKING_URI unset — MLflow logging disabled (no-op).", flush=True)
        yield RunHandle(active=False)
        return

    try:
        import mlflow  # imported lazily so the dep is optional at import time
    except Exception as e:  # pragma: no cover
        print(f"[tracking] mlflow import failed ({e}) — logging disabled (no-op).", flush=True)
        yield RunHandle(active=False)
        return

    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment)
    except Exception as e:
        print(f"[tracking] could not reach MLflow at {uri} ({e}) — logging disabled (no-op).", flush=True)
        yield RunHandle(active=False)
        return

    run = mlflow.start_run(run_name=run_name)
    print(f"[tracking] MLflow run '{run_name}' -> {uri} (experiment='{experiment}', "
          f"run_id={run.info.run_id})", flush=True)
    handle = RunHandle(active=True, mlflow_mod=mlflow, run=run)
    if params:
        handle.log_params(params)
    if tags:
        handle.set_tags(tags)
    try:
        yield handle
    except Exception:
        mlflow.end_run(status="FAILED")
        raise
    else:
        mlflow.end_run(status="FINISHED")
