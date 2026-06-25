# Action: `sprint`

Decide the next batch of work and dispatch experts to do it.

## Procedure
1. **Re-orient.** Read `intent.md` and `plan.md`. Run a quick state scan of the repo (what files/dirs
   exist, what the last changelog entry says, any failing/blocked items). If `plan.md` looks stale vs
   reality, run `review-plan` first (or inline a quick reconciliation).
2. **Pick the batch.** Choose the smallest coherent set of next items that (a) are unblocked, (b) move a
   verification gate forward, and (c) can run in parallel where independent. Prefer finishing the current
   sprint before opening the next. State the batch explicitly to the user (1–4 items).
3. **Match experts to items.** For each item pick the lead expert (see roster in `SKILL.md`). If two
   items are independent, dispatch their experts concurrently (multiple Agent calls in one message).
4. **Check grounding.** For each expert+item, decide whether the expert's KB already covers what's
   needed. If not, run `manage-expert seek_knowledge <expert> <topic>` first so the expert acts on
   current, sourced knowledge.
5. **Dispatch.** Launch each expert (see "How to dispatch an expert" in `SKILL.md`). Give each a tight
   brief: the goal, the relevant files/paths, the acceptance check, and "report results + new knowledge
   gaps + any plan changes you'd recommend." Experts may write code/files within their scope.
6. **Integrate.** Collect results. Run the relevant verification gate (build/test/predict/curl). If a gate
   fails, keep the item in progress and either re-dispatch with the failure context or escalate.
7. **Record.** Update `plan.md` (statuses, changelog) and the TaskList. Report to the user: what ran,
   what passed, what's next. Recommend the next `sprint` or a `review-plan`.

## Dispatch guidance
- Keep batches small enough to verify. A sprint is one batch, not the whole roadmap.
- Independent work → parallel agents in a single message. Dependent work → sequence it.
- Heavy/long jobs (training, large installs, benchmark runs) → run via background Bash and let the
  expert poll/report, so the PM loop stays responsive.
- Never mark a `plan.md` item `[x]` unless its verification check actually passed. Use `[!]` when blocked
  and note why.

## Output to the user (every sprint)
- Batch chosen (and why).
- Experts dispatched and to what.
- Results + verification outcomes.
- `plan.md` diff (what changed).
- Recommended next action.
