---
topic: MLflow local/offline tracking server on a remote host, reached via SSH tunnel
expert: mlops-serving-expert
date: 2026-06-23
sources:
  - https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/
  - https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/
  - https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/
  - https://mlflow.org/docs/latest/ml/tracking/tutorials/remote-server/
  - https://mlflow.org/docs/latest/community/usage-tracking/
  - https://github.com/mlflow/mlflow/issues/16944
  - https://mlflow.org/docs/latest/ml/tracking/tracking-api/
  - https://mlflow.org/docs/latest/api_reference/cli.html
confidence: high
---

# MLflow local/offline tracking server on a remote host, reached via SSH tunnel

## Key takeaways
- **Pin `mlflow==2.22.5` (latest 2.x), NOT a 3.x.** Starting in **3.2.0** MLflow collects
  anonymized telemetry **by default** (egress to `https://config.mlflow-telemetry.io`). 2.22.5
  has **zero telemetry/egress**, supports the same modern proxied-artifact serving, and is the
  safest choice for an airgapped box. (If 3.x is ever required, set `MLFLOW_DISABLE_TELEMETRY=true`
  or `DO_NOT_TRACK=true` and block that host.) We export both env vars anyway as belt-and-suspenders.
- **Backend store vs artifact store are separate.** Backend store = run metadata, params, metrics,
  tags (SQLite or a file dir). Artifact store = the big files (checkpoints, plots). Start the server
  with **both**:
  `mlflow server --backend-store-uri sqlite:////abs/path/mlflow.db --artifacts-destination file:///abs/path/mlruns --host 127.0.0.1 --port 5000`.
- **Use SQLite for the backend, not the bare `./mlruns` file store.** SQLite (`sqlite:///abs.db`) is
  required for the model registry and gives concurrency-safe metric logging; the file store cannot
  do registry. Use **4 slashes** for an absolute path: `sqlite:////home/.../mlflow.db`.
- **Proxied artifact access is the key to tunnel-reachable artifacts.** `mlflow server` enables
  `--serve-artifacts` **by default**. When you pass `--artifacts-destination file:///abs/mlruns`,
  new experiments get artifact location `mlflow-artifacts:/<exp_id>` and **all artifact upload/
  download flows through the server's HTTP endpoint** (`/api/2.0/mlflow-artifacts/...`). Over an SSH
  tunnel that means the laptop can both view AND download the checkpoint with no filesystem access to
  node1. **Do NOT use `--default-artifact-root <local path>`** for this: it hands the client a raw
  `file:///` URI on node1 that the laptop cannot read (the classic "artifacts won't download" trap).
- **Bind to localhost on the remote host + SSH tunnel; never `--host 0.0.0.0`.** Keeps it fully
  offline / no LAN exposure. node1: `--host 127.0.0.1 --port 5000`. Laptop opens
  `ssh -N -f -L 5000:127.0.0.1:5000 node1`, then everything points at
  `MLFLOW_TRACKING_URI=http://127.0.0.1:5000`. The `-L localPort:127.0.0.1:remotePort` forwards the
  laptop's loopback to node1's loopback through the existing passwordless SSH.
- **Server health endpoint:** `GET /health` returns `OK` (200) once up — use it for idempotent
  start + readiness polling. `GET /api/2.0/mlflow/experiments/search` is a quick REST sanity check.
- **Minimal logging API** (all you need):
  `mlflow.set_tracking_uri(uri)` → `mlflow.set_experiment(name)` →
  `with mlflow.start_run(run_name=...) as run:` →
  `mlflow.log_params({...})` (one-shot config; values are stringified, immutable once set) →
  `mlflow.log_metric(key, value, step=N)` **inside a loop** to build a time-series curve (the UI plots
  metric-vs-step) → `mlflow.log_artifact(local_path, artifact_path="subdir")` for files /
  `log_artifacts(dir)` for a whole dir. The `with` block sets run status to FINISHED/FAILED on exit.
- **Avoid `mlflow.autolog()` for this project.** Autolog hooks framework callbacks (sklearn/torch
  Lightning/etc.); the TabICL trainer is a hand-rolled loop with a tqdm postfix, so autolog would
  capture little and can pull in unexpected imports. Explicit `log_metric(step=...)` is exact and
  offline-safe.

## Details
- **Why 2.22.5 over 3.x (telemetry):** GitHub issue #16944 announced telemetry-by-default from 3.2.0.
  The opt-out is `MLFLOW_DISABLE_TELEMETRY=true` / `DO_NOT_TRACK=true`, and airgapped sites are told to
  block `config.mlflow-telemetry.io`. Pinning 2.x removes the question entirely. 2.22.5 still ships the
  Flask+gunicorn server, SQLAlchemy backend, and `mlflow-artifacts:` proxy — feature-complete for us.
- **Recommended server command (on node1):**
  ```bash
  MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true \
  mlflow server \
    --backend-store-uri    sqlite:////home/maxbrain/TabCL/mlflow.db \
    --artifacts-destination file:///home/maxbrain/TabCL/mlruns \
    --host 127.0.0.1 --port 5000
  ```
  Detach with `setsid ... >mlruns/mlflow_server.log 2>&1 < /dev/null &` and record the PID. On Linux the
  server runs under gunicorn (multiple worker procs) — kill the **process group** (`kill -- -PGID` or
  `pkill -f "mlflow server"`) to fully stop it; killing only the parent PID can orphan workers.
- **Tunnel (on laptop):** `ssh -N -f -L 5000:127.0.0.1:5000 node1` (`-N` no remote command, `-f`
  background). Track the local PID to tear down. Idempotency: before opening, check
  `curl -sf http://127.0.0.1:5000/health`; if already OK, reuse it.
- **Client/laptop env:** `export MLFLOW_TRACKING_URI=http://127.0.0.1:5000`. Because of proxied
  artifacts, no object-store creds are needed; the client uploads/downloads via the tunnel.
- **Back-fill pattern (zero-compute validation):** create a run, `log_params` from the config,
  replay the historical metric series with `log_metric(key, v, step=i)` in a loop, and
  `log_artifact(checkpoint)`. Run the back-fill **on node1 against `http://127.0.0.1:5000`** so the
  31 MB checkpoint uploads over node1's loopback (instant) rather than across the tunnel; it lands in
  `~/TabCL/mlruns` and is then downloadable from the laptop through the proxy.
- **Schema upgrades:** the server auto-creates the SQLite schema on first start; `mlflow db upgrade
  <uri>` exists for migrations after a version bump — back up `mlflow.db` first.
- **gitignore:** `mlflow.db*` and `mlruns/` must be ignored (DB + 31 MB checkpoints).

## Open questions / to verify
- gunicorn worker count on node1 (default 1 in 2.x? `--workers N` available) — single worker is plenty
  for one user; verify it doesn't hold the GPU or much RAM. (Server is CPU-only; no GPU touch.)
- Whether to auto-start the node1 server lazily from the trainer wiring vs. requiring `make mlflow`
  first. Current design: trainer logs to `MLFLOW_TRACKING_URI` if set, else no-ops (never blocks
  training) — server lifecycle stays an explicit `make mlflow`.
- Long-run metric volume: logging every step (3000 pts × 2 keys) is fine for SQLite; if a future run
  is 100k+ steps, log every k-th step to keep the DB light.

## Sources
- [Backend Stores](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/) — SQLite vs file store, URI forms, `db upgrade`.
- [Artifact Stores](https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/) — `--serve-artifacts`/`--artifacts-destination`, `mlflow-artifacts:` proxy vs `--default-artifact-root` trap.
- [Tracking Server](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/) — localhost binding, `--host`, server roles.
- [Remote server tutorial](https://mlflow.org/docs/latest/ml/tracking/tutorials/remote-server/) — set_tracking_uri to an HTTP server; SSH-tunnel pattern to a localhost-bound server.
- [Usage Tracking](https://mlflow.org/docs/latest/community/usage-tracking/) + [#16944](https://github.com/mlflow/mlflow/issues/16944) — telemetry-by-default in 3.2.0; opt-out env vars; airgap block host.
- [Tracking APIs](https://mlflow.org/docs/latest/ml/tracking/tracking-api/) — start_run/log_params/log_metric(step)/log_artifact; autolog behavior.
- [CLI reference](https://mlflow.org/docs/latest/api_reference/cli.html) — `mlflow server` flags.
