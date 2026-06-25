#!/usr/bin/env bash
# Stop hook — when the agent finishes a turn, run a lightweight programmatic-QA probe in the BACKGROUND
# and, if it fails (drift), leave a nudge that a cadence/QA is due (BLUEPRINT.md §6). The commit
# heartbeat is deliberately NOT a hook — it stays a ceremony step so commits are evaluable.
# Non-blocking: always exits 0; never fails the turn.
set -uo pipefail

root="${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
[ -d "$root/.pm" ] || exit 0
nudge="$root/.pm/logs/qa-nudge.log"
ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# A project declares its probe in .pm/hooks/qa.env, e.g.:  PM_QA_PROBE="pytest -q --co"  (a fast,
# read-only check — collection only, lint, type-check; NOT the full suite). Absent ⇒ this hook no-ops.
PM_QA_PROBE=""
[ -f "$root/.pm/hooks/qa.env" ] && . "$root/.pm/hooks/qa.env"

if [ -n "${PM_QA_PROBE:-}" ]; then
  (
    cd "$root" || exit 0
    if ! eval "$PM_QA_PROBE" >/dev/null 2>&1; then
      printf '%s DRIFT: QA probe failed — run `/project-manager qa` (or a cadence)\n' "$ts" >> "$nudge"
    fi
  ) &
fi
exit 0
