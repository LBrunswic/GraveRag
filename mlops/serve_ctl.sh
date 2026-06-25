#!/usr/bin/env bash
# =============================================================================
# serve_ctl.sh — bring the TabCL RAG/chat FastAPI server up/down on node1.
#
# Decision (locked): the laptop's RTX 4090 *Laptop* (16 GB) overheats running the
# full serve stack (bge-m3 + bge-reranker-v2-m3 + TabICL + the Ollama chat LLM all
# co-resident). So the serving runs on node1 (desktop RTX 4090, 24 GB) bound to
# localhost; the laptop reaches it through an SSH tunnel — no LAN exposure, fully
# offline. This is the *exact* pattern of mlops/mlflow_ctl.sh, retargeted to the
# uvicorn server. The two tunnels coexist (distinct runtime dir + socket).
#
#   mlops/serve_ctl.sh up         # start node1 server (idempotent) + open tunnel
#   mlops/serve_ctl.sh down       # close tunnel + stop node1 server (port-scoped)
#   mlops/serve_ctl.sh status     # report both ends (+ chat_model / Ollama)
#   mlops/serve_ctl.sh provision  # one-time: rsync code+data -> node1, warm caches
#
# After `up`:  browse http://127.0.0.1:8000  (same-origin /search /chat /predict).
# node1's server reaches node1's OWN Ollama on localhost:11434 — no second tunnel.
#
# Knobs (env): NODE1 (default node1), SERVE_PORT (8000),
#              TABCL_CHAT_MODEL (llama3:latest), REMOTE_REPO (~/TabCL),
#              SERVE_HOST (127.0.0.1) — uvicorn bind address on node1. The
#              default keeps the locked localhost-only posture (reach via the SSH
#              tunnel). Set SERVE_HOST=0.0.0.0 to expose the server on node1's LAN
#              IP directly (NO AUTH — anyone who can reach node1 can query it).
# =============================================================================
set -uo pipefail

NODE1="${NODE1:-node1}"
PORT="${SERVE_PORT:-8000}"
CHAT_MODEL="${TABCL_CHAT_MODEL:-llama3:latest}"
REMOTE_REPO="${REMOTE_REPO:-~/TabCL}"
SERVE_HOST="${SERVE_HOST:-127.0.0.1}"   # uvicorn --host on node1; 0.0.0.0 = LAN-exposed
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="$PROJECT/.serve"          # distinct from .mlflow/ so both tunnels coexist
CTL_SOCK="$RUNTIME_DIR/tunnel.sock"
URI="http://127.0.0.1:${PORT}"

mkdir -p "$RUNTIME_DIR"

log() { echo "[serve_ctl] $*"; }

# --- node1 server ----------------------------------------------------------- #
# Idempotent start: if /health already answers on node1's localhost, reuse it.
# Replicates the Makefile `serve` env exactly: project-local HF cache + offline
# flags + TABCL_CHAT_MODEL, run under the tabcl conda env. Also ensures node1's
# own Ollama daemon is up first (the server talks to it on localhost, no tunnel).
start_node1_server() {
  log "ensuring TabCL server on ${NODE1} (localhost:${PORT}, chat_model=${CHAT_MODEL})"
  ssh "$NODE1" 'bash -s' "$PORT" "$REMOTE_REPO" "$CHAT_MODEL" <<'REMOTE'
set -uo pipefail
PORT="$1"; REPO="${2/#\~/$HOME}"; CHAT_MODEL="$3"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tabcl
cd "$REPO" || { echo "[node1] repo $REPO missing — run 'make serve-node1-provision' first"; exit 1; }

# Ensure node1's own Ollama daemon is up (the chat LLM runs there on :11434).
if ! curl -sf "http://127.0.0.1:11434/api/version" >/dev/null 2>&1; then
  echo "[node1] Ollama daemon down — starting 'ollama serve' (detached)"
  setsid ollama serve > "$HOME/ollama.log" 2>&1 < /dev/null &
  for i in $(seq 1 20); do
    curl -sf "http://127.0.0.1:11434/api/version" >/dev/null 2>&1 && break
    sleep 1
  done
  curl -sf "http://127.0.0.1:11434/api/version" >/dev/null 2>&1 \
    && echo "[node1] Ollama up" || echo "[node1] WARNING: Ollama still down — /chat will fail, /search degrades to regex"
fi

# Reuse a healthy server (idempotent).
if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "[node1] TabCL server already healthy on :${PORT}"
  exit 0
fi

# Offline serving env — mirror the Makefile `serve` recipe ($(OFFLINE) + HF_HOME).
export HF_HOME="$REPO/.hfcache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TABCL_CHAT_MODEL="$CHAT_MODEL"

echo "[node1] starting uvicorn serve.model_server:app on :${PORT} ..."
# `python -m uvicorn` (NOT the bare `uvicorn` shim, which a stray ~/.local copy can
# shadow). setsid -> its own process group so the port-scoped teardown is precise.
setsid python -m uvicorn serve.model_server:app \
    --host 127.0.0.1 --port "${PORT}" \
    > "$REPO/serve.log" 2>&1 < /dev/null &
echo $! > "$REPO/.serve_server.pid"
# Startup is light (probe VRAM, count index rows, resolve checkpoint), but the
# first torch/lancedb import takes a few seconds — poll generously.
for i in $(seq 1 60); do
  curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && break
  sleep 1
done
if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "[node1] TabCL server up (pid $(cat "$REPO/.serve_server.pid"))"
else
  echo "[node1] TabCL server FAILED to start; last log lines:"
  tail -n 30 "$REPO/serve.log"
  exit 1
fi
REMOTE
}

stop_node1_server() {
  log "stopping TabCL server on ${NODE1} (port-scoped to :${PORT})"
  # PORT-SCOPED teardown (mirrors mlflow_ctl). We resolve the PID(s) holding the
  # LISTEN socket on *exactly* this port, verify they really are our uvicorn/
  # model_server/python process (defensive), then kill that process group only —
  # never a blanket `pkill uvicorn`, which would nuke an unrelated server.
  ssh "$NODE1" 'bash -s' "$PORT" "$REMOTE_REPO" <<'REMOTE'
set -uo pipefail
PORT="$1"; REPO="${2/#\~/$HOME}"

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
      *uvicorn*|*model_server*|*python*) ;;
      *) echo "[node1] :${PORT} held by non-uvicorn pid $pid ($cmd) — NOT killing"; continue ;;
    esac
    # uvicorn (started under setsid) is its own process-group leader; kill the
    # group to take any child too — and nothing else on the box.
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
    if [ -n "$pgid" ]; then kill -"$sig" "-${pgid}" 2>/dev/null && hit=1
    else                    kill -"$sig" "$pid"     2>/dev/null && hit=1; fi
  done
  return $((1 - hit))   # 0 if we killed something, 1 otherwise
}

killed=0
kill_port_group TERM && killed=1
# Wait for the port to actually free (uvicorn takes a moment to release it).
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
  echo "[node1] TabCL server on :${PORT} stopped"
else
  echo "[node1] no TabCL server was listening on :${PORT}"
fi
rm -f "$REPO/.serve_server.pid"
REMOTE
}

# --- one-time provisioning -------------------------------------------------- #
# rsync code+data laptop -> node1 (state/cache dirs excluded), then warm the
# offline caches on node1: env deps, HF weights, the two Ollama chat models, and
# the LanceDB index over data/. NETWORK on node1 for warmup + the ollama pulls.
provision() {
  log "rsync code+data  ${PROJECT}/ -> ${NODE1}:${REMOTE_REPO}/"
  # Established excludes (caches/build output) + state dirs that must stay node1's
  # own: .make stamps (else node1 would skip the index build), the MLflow tracking
  # store, and the serve/mlflow tunnel runtime dirs.
  rsync -az --info=stats1 \
    --exclude='.hfcache' \
    --exclude='tabicl_train/checkpoints*' \
    --exclude='rag/index' \
    --exclude='__pycache__' \
    --exclude='.git' \
    --exclude='*.log' \
    --exclude='.make' \
    --exclude='mlflow.db*' \
    --exclude='mlruns' \
    --exclude='.mlflow' \
    --exclude='.serve' \
    --exclude='.pytest_cache' \
    "$PROJECT/" "$NODE1:$REMOTE_REPO/" || { log "rsync failed"; return 1; }

  log "warming caches on ${NODE1} (deps -> HF weights -> ollama models -> index)"
  ssh "$NODE1" 'bash -s' "$REMOTE_REPO" <<'REMOTE'
set -uo pipefail
REPO="${1/#\~/$HOME}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tabcl
cd "$REPO" || exit 1
echo "[node1] make setup  (verify env + deps)"
make setup
echo "[node1] make warmup (HF weights -> .hfcache + ollama pull llama3.2:3b) [NETWORK]"
make warmup
echo "[node1] ollama pull llama3:latest (default chat model) [NETWORK]"
ollama pull llama3:latest
echo "[node1] ollama pull llama3.2:3b (query-parse model) [NETWORK]"
ollama pull llama3.2:3b
echo "[node1] make index  (build LanceDB over data/) [OFFLINE]"
make index
echo "[node1] provision summary:"
ls .hfcache/hub >/dev/null 2>&1 && echo "  .hfcache/hub: present" || echo "  .hfcache/hub: MISSING"
if [ -f rag/index/tabcl_lancedb/build_stats.json ]; then
  python - <<'PY'
import json
print("  index rows:", json.load(open("rag/index/tabcl_lancedb/build_stats.json")).get("rows"))
PY
else
  echo "  index: MISSING"
fi
echo "  ollama models:"; ollama list | grep -E 'llama3' || echo "    (no llama3 tags!)"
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
      log "READY  browse: $URI   (search box + chat, served from $NODE1)"
    else
      log "ERROR: server up on node1 but not reachable through the tunnel at $URI"
      exit 1
    fi
    ;;
  down)
    tunnel_down
    stop_node1_server
    ;;
  provision)
    provision || { log "provision failed"; exit 1; }
    ;;
  status)
    echo "--- laptop tunnel ---"
    ssh -S "$CTL_SOCK" -O check "$NODE1" >/dev/null 2>&1 && echo "tunnel: OPEN ($CTL_SOCK)" || echo "tunnel: closed"
    if curl -sf "$URI/health" >/dev/null 2>&1; then
      echo "laptop $URI/health: OK"
      curl -s "$URI/health" | python -c "import sys,json; d=json.load(sys.stdin); o=d.get('ollama',{}); \
print('  index_rows :', d.get('index_rows')); print('  device     :', d.get('device')); \
print('  chat_model :', d.get('chat_model')); print('  ollama     :', 'up '+str(o.get('version')) if o.get('available') else 'down')" 2>/dev/null
    else
      echo "laptop $URI/health: unreachable"
    fi
    echo "--- node1 server ---"
    ssh "$NODE1" "curl -sf http://127.0.0.1:${PORT}/health >/dev/null 2>&1 && echo 'node1 :${PORT}/health: OK' || echo 'node1 :${PORT}/health: down'"
    ;;
  *)
    echo "usage: $0 {up|down|status|provision}" >&2
    exit 2
    ;;
esac
