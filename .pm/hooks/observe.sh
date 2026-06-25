#!/usr/bin/env bash
# PostToolUse hook — append ONE JSON line per tool call to .pm/logs/observability.ndjson.
#
# The observability substrate (GOAL §10, BLUEPRINT.md §6): every action an agent takes is recorded so
# the human can audit *what happened* from artifacts alone. Non-blocking: always exits 0.
set -uo pipefail

input="$(cat)"   # the PostToolUse JSON payload arrives on stdin
root="${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
[ -d "$root/.pm/logs" ] || exit 0     # not a PM-managed project (or not scaffolded) → do nothing
log="$root/.pm/logs/observability.ndjson"
ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

if command -v jq >/dev/null 2>&1; then
  printf '%s' "$input" | jq -c --arg ts "$ts" '{
    ts:    $ts,
    tool:  (.tool_name // "unknown"),
    cwd:   (.cwd // ""),
    brief: ((.tool_input.command // .tool_input.file_path // .tool_input.description // "")
              | tostring | .[0:200]),
    ok:    (.tool_response.success // true)
  }' >> "$log" 2>/dev/null \
    || printf '{"ts":"%s","tool":"unknown","note":"unparseable payload"}\n' "$ts" >> "$log"
else
  printf '{"ts":"%s","note":"jq unavailable — install jq for full observability"}\n' "$ts" >> "$log"
fi
exit 0
