#!/usr/bin/env bash
# =============================================================================
# mlflow_ctl.sh — bring the MLflow tracking server up/down for TabCL.
#
# Decision (locked): the server runs on node1 bound to localhost; the laptop
# reaches the UI/REST through an SSH tunnel. No LAN exposure -> fully offline.
#
#   mlops/mlflow_ctl.sh up      # start node1 server (idempotent) + open tunnel
#   mlops/mlflow_ctl.sh down    # close tunnel + stop node1 server
#   mlops/mlflow_ctl.sh status  # report both ends
#
# After `up`:  UI at http://127.0.0.1:5000   and on the laptop export
#   MLFLOW_TRACKING_URI=http://127.0.0.1:5000
#
# Knobs (env): NODE1 (default node1), MLFLOW_PORT (5000), REMOTE_REPO (~/TabCL).
# =============================================================================
set -uo pipefail

NODE1="${NODE1:-node1}"
PORT="${MLFLOW_PORT:-5000}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="$PROJECT/.mlflow"
CTL_SOCK="$RUNTIME_DIR/tunnel.sock"
URI="http://127.0.0.1:${PORT}"

mkdir -p "$RUNTIME_DIR"

log() { echo "[mlflow_ctl] $*"; }

# --- node1 server ----------------------------------------------------------- #
# Idempotent start: if /health already answers on node1's localhost, reuse it.
# SQLite backend + proxied artifact store under ~/TabCL/mlruns. Telemetry off.
start_node1_server() {
  log "ensuring MLflow server on ${NODE1} (localhost:${PORT})"
  ssh "$NODE1" 'bash -s' "$PORT" <<'REMOTE'
set -uo pipefail
PORT="$1"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tabcl
cd "$HOME/TabCL" || exit 1
mkdir -p mlruns
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true
if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "[node1] MLflow already healthy on :${PORT}"
  exit 0
fi
echo "[node1] starting MLflow server ..."
setsid mlflow server \
    --backend-store-uri    "sqlite:///$HOME/TabCL/mlflow.db" \
    --artifacts-destination "file://$HOME/TabCL/mlruns" \
    --host 127.0.0.1 --port "${PORT}" \
    > "$HOME/TabCL/mlruns/mlflow_server.log" 2>&1 < /dev/null &
echo $! > "$HOME/TabCL/.mlflow_server.pid"
for i in $(seq 1 40); do
  curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && break
  sleep 1
done
if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "[node1] MLflow up (pid $(cat "$HOME/TabCL/.mlflow_server.pid"))"
else
  echo "[node1] MLflow FAILED to start; last log lines:"
  tail -n 25 "$HOME/TabCL/mlruns/mlflow_server.log"
  exit 1
fi
REMOTE
}

stop_node1_server() {
  log "stopping MLflow server on ${NODE1} (port-scoped to :${PORT})"
  # PORT-SCOPED teardown. The earlier version matched by name
  # (`pkill -f "mlflow server"`), which would nuke ANY mlflow server on node1 —
  # including one on an unrelated port. Instead we resolve the PID(s) that hold
  # the LISTEN socket on *exactly* this port, verify they really are
  # mlflow/gunicorn (defensive), then kill that process group only.
  ssh "$NODE1" 'bash -s' "$PORT" <<'REMOTE'
set -uo pipefail
PORT="$1"

# PIDs holding the LISTEN socket on this exact port (ss -> lsof -> fuser).
port_pids() {
  local pids=""
  if command -v ss >/dev/null 2>&1; then
    pids=$(ss -ltnp "sport = :${PORT}" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2)
  fi
  if [ -z "$pids" ] && command -v lsof >/dev/null 2>&1; then
    pids=$(lsof -tiTCP:"${PORT}" -sTCP:LISTEN 2>/dev/null)
  fi
  if [ -z "$pids" ] && command -v fuser >/dev/null 2>&1; then
    pids=$(fuser "${PORT}/tcp" 2>/dev/null | tr -s ' ' '\n' | grep -E '^[0-9]+$')
  fi
  printf '%s\n' $pids | grep -E '^[0-9]+$' | sort -u
}

kill_port_group() {  # $1 = signal (TERM/KILL)
  local sig="$1" pid cmd pgid hit=0
  for pid in $(port_pids); do
    cmd=$(ps -o args= -p "$pid" 2>/dev/null || true)
    case "$cmd" in
      *mlflow*|*gunicorn*) ;;
      *) echo "[node1] :${PORT} held by non-mlflow pid $pid ($cmd) — NOT killing"; continue ;;
    esac
    # mlflow's gunicorn master + workers share one process group (server started
    # under setsid), so kill the group to take the workers too — nothing else.
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
    if [ -n "$pgid" ]; then kill -"$sig" "-${pgid}" 2>/dev/null && hit=1
    else                    kill -"$sig" "$pid"     2>/dev/null && hit=1; fi
  done
  return $((1 - hit))   # 0 if we killed something, 1 otherwise
}

killed=0
kill_port_group TERM && killed=1
# Wait for the port to actually free (gunicorn workers take a moment to exit).
for i in $(seq 1 15); do
  curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 || break
  sleep 1
done
# Escalate to SIGKILL (still port-scoped) if it is somehow still up.
if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  kill_port_group KILL && killed=1
  sleep 1
fi

if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "[node1] WARNING: server still responding on :${PORT} after stop"
elif [ "$killed" = 1 ]; then
  echo "[node1] mlflow server on :${PORT} stopped"
else
  echo "[node1] no mlflow server was listening on :${PORT}"
fi
rm -f "$HOME/TabCL/.mlflow_server.pid"
REMOTE
}

# --- laptop SSH tunnel (ControlMaster socket for clean teardown) ------------ #
tunnel_up() {
  if ssh -S "$CTL_SOCK" -O check "$NODE1" >/dev/null 2>&1; then
    log "tunnel already open ($CTL_SOCK)"
    return 0
  fi
  rm -f "$CTL_SOCK"
  log "opening SSH tunnel  localhost:${PORT} -> ${NODE1}:127.0.0.1:${PORT}"
  ssh -M -S "$CTL_SOCK" -fNT -L "${PORT}:127.0.0.1:${PORT}" "$NODE1"
}

tunnel_down() {
  if ssh -S "$CTL_SOCK" -O check "$NODE1" >/dev/null 2>&1; then
    ssh -S "$CTL_SOCK" -O exit "$NODE1" >/dev/null 2>&1 && log "tunnel closed"
  else
    log "no tunnel open"
  fi
  rm -f "$CTL_SOCK"
}

# --- commands --------------------------------------------------------------- #
case "${1:-}" in
  up)
    start_node1_server || { log "server start failed"; exit 1; }
    tunnel_up
    sleep 1
    if curl -sf "$URI/health" >/dev/null 2>&1; then
      log "READY  UI: $URI   (set MLFLOW_TRACKING_URI=$URI on the laptop)"
    else
      log "ERROR: server up on node1 but not reachable through the tunnel at $URI"
      exit 1
    fi
    ;;
  down)
    tunnel_down
    stop_node1_server
    ;;
  status)
    echo "--- laptop tunnel ---"
    ssh -S "$CTL_SOCK" -O check "$NODE1" >/dev/null 2>&1 && echo "tunnel: OPEN ($CTL_SOCK)" || echo "tunnel: closed"
    curl -sf "$URI/health" >/dev/null 2>&1 && echo "laptop $URI/health: OK" || echo "laptop $URI/health: unreachable"
    echo "--- node1 server ---"
    ssh "$NODE1" "curl -sf http://127.0.0.1:${PORT}/health >/dev/null 2>&1 && echo 'node1 :${PORT}/health: OK' || echo 'node1 :${PORT}/health: down'"
    ;;
  *)
    echo "usage: $0 {up|down|status}" >&2
    exit 2
    ;;
esac
