# Action: `review-plan`

Reconcile `plan.md` with the *actual* state of the project and improve it. This action does **not** write
code — it only updates `plan.md` (and, if needed, flags intent drift to the user).

## Procedure
1. **Read** `intent.md` (the goal) and `plan.md` (the current plan).
2. **Observe reality.** Scan the repo for ground truth, e.g.:
   - What exists: `git status`/`ls` of `rag/`, `serve/`, `tabicl_repro/`, `tabicl_train/`, `data/`,
     `experts/`, `eval/`.
   - What works: run cheap verification probes where safe (imports, `--help`, a unit test, a dry run).
     Do not start long/expensive jobs here.
   - Knowledge bases: which experts exist and how fresh their entries are.
3. **Diff plan vs reality.** For each `plan.md` item: is it actually done (gate passed)? in progress?
   blocked? no longer needed? Has new information (e.g. a `seek_knowledge` entry) changed the right
   approach?
4. **Improve the plan.** Update statuses honestly (`[x]` only if verified). Re-order for the current
   critical path. Add newly-discovered work; cut obsolete items; split items that proved too big. Keep
   it scannable. Append a dated changelog entry summarizing the changes.
5. **Check intent alignment.** If the plan has drifted from `intent.md`, or if reality forces a change to
   intent (e.g. an infeasible requirement), **surface it to the user** with options — do not silently
   change intent.
6. **Report** the diff: what you marked done, what changed order, what was added/cut, and the
   recommended next `sprint`.

## Honesty rules
- A failing test/gate means the item is **not** done.
- A skipped or partial step is recorded as such.
- Prefer fewer, accurate status flags over optimistic ones.
