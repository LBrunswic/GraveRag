# Action: `review-expertise`

Audit whether the **expert roster** actually covers the project and is **grounded** enough to act on it,
then close the gaps by proposing new experts and running `seek_knowledge`. Like `review-plan`, this is a
**governance action**: it does **not** write project code. It changes only the *expert layer* — agent
files, knowledge bases, the `SKILL.md` roster — and appends a coverage-audit entry to `plan.md`'s changelog.

Optional argument: `<focus>` — restrict the audit to one aspect/sprint (e.g. `review-expertise S12`). With
no argument, audit the whole project.

## What it answers
For every aspect of the project, the user's three questions:
1. **Coverage** — is this aspect inside *some* expert's scope? (find uncovered aspects + ambiguous/overlapping ownership)
2. **Competence** — is the scope-owner actually knowledgeable about it, or does it own the aspect only on paper?
3. **Grounding** — does the owner's KB need enhancing to lift uncertainties / lack of grounding (open
   questions, stale, low-confidence, or unsourced entries)?

## Procedure
1. **Re-orient & enumerate aspects.** Read `intent.md` and `plan.md`. Build the list of project *aspects*
   from two sources:
   - the **codebase** — top-level modules/dirs (`rag/`, `serve/`, `tabicl_repro/`, `tabicl_train/`, `eval/`,
     `data/`, `web/`, `mlops/`, `report/`, `scripts/`, `Makefile`) and notable sub-areas;
   - the **plan** — each sprint / phase workstream (including open Phase-2 S12–S14).
   Build the current **roster**: experts in `SKILL.md`, `experts/<name>/`, and `.claude/agents/<name>-expert.md`,
   plus each KB's open-questions list and entry freshness.
2. **Dispatch the assessment (read-only, parallel).** Two complementary passes — neither writes files:
   - **Per-expert self-assessment.** Dispatch each existing expert (see "How to dispatch an expert" in
     `SKILL.md`; read-only) with: *"Given `intent.md` + `plan.md` and your scope — (a) which current project
     aspects fall in your scope? (b) Are you grounded to act on them now, or does your KB have open questions /
     stale / low-confidence / unsourced areas? (c) What `seek_knowledge` topics would lift those uncertainties?
     (d) Which adjacent aspects do you see that nobody clearly owns? Report only — do not edit files."*
   - **Coverage synthesis.** Map every aspect → owning expert, using the experts' replies plus a direct read
     of the roster. Flag: **uncovered** aspects (no owner), **ambiguous** (two-plus plausible owners / unclear
     boundary), and **under-grounded** (an owner exists but its KB doesn't actually cover the aspect).
   Independent dispatches go in **one message** (parallel). Read-only repo sweeps can use `Explore`.
3. **Build the coverage map.** A table: `aspect | owner | coverage (covered/uncovered/ambiguous) | grounding
   (grounded/needs-knowledge) | recommended action`. This is the action's core artifact — include it in the
   report and the changelog entry.
4. **Decide actions** (prefer the smallest change that closes each gap):
   - **Uncovered / ambiguous aspect** → **propose a new expert** (kebab `<name>` + a 1-2-sentence `<scope>`)
     *or* re-scope / extend an existing one. **Prefer extending an existing expert** unless the domain is
     genuinely distinct (precedent: `frontend-webui` was lifted out of `mlops-serving`; `data-curation` is
     distinct from `finance-data`). Avoid redundant experts.
   - **Under-grounded scope** (open questions, stale / low-confidence / unsourced entries, or a self-assessed
     "not grounded") → a focused **`seek_knowledge <expert> <topic>`**.
   - **Scope fork.** If a gap implies a genuinely *new project domain* (one that reshapes intent/plan),
     **surface it to the user** with options before creating the expert — do not silently expand the project.
     Pure grounding gaps and obviously in-scope experts proceed without asking.
5. **Enact.** Carry out the decided actions by following `references/manage-expert.md`:
   - For each approved new expert: `manage-expert new <name> <scope>` (creates the agent file + KB and
     registers it in the `SKILL.md` roster), then an initial `manage-expert seek_knowledge <name> <topic>`
     to ground it.
   - For each under-grounded existing scope: `manage-expert seek_knowledge <name> <topic>`.
   Batch independent `seek_knowledge` dispatches in **one message** (parallel). Verify each new entry has
   real sources before counting it done.
6. **Record & report.** `manage-expert new` already updates the roster; in addition, append a dated
   **coverage-audit** entry to `plan.md`'s changelog with the coverage map, experts created, topics
   researched, and residual gaps. Report to the user: the coverage map, what was created/researched (with
   verification outcomes), unresolved uncertainties, and the recommended next action (usually `sprint`, or
   `review-plan` if reality has drifted from the plan).

## Relationship to the other actions
- `review-plan` reconciles *the plan with reality*; `review-expertise` reconciles *the roster with the
  plan/codebase*. Natural order before a big push: `review-plan` → `review-expertise` → `sprint`.
- This action **consumes** `manage-expert new` and `manage-expert seek_knowledge` as its enactment
  primitives — it does not reimplement them.
- Precedent: the 2026-06-23 ad-hoc *"coverage analysis → +3 experts → full seek_knowledge sweep"* changelog
  entry is exactly this action, run by hand. This formalizes it as a repeatable action.

## Honesty & scope rules
- **No project code.** Only the expert layer (agent files, KBs, roster) and the `plan.md` changelog change.
- A scope counts as **grounded** only if its KB has dated, *sourced* entries that actually cover the aspect.
  Open questions, unsourced claims, and stale entries mean **needs-knowledge** — record them as such; don't
  round up.
- Prefer **fewer, well-scoped experts**. Extend before you create; don't manufacture coverage with redundant
  agents.
- An expert "owns" an aspect only if its scope genuinely includes it — paper coverage backed by an empty or
  irrelevant KB is **under-grounded**, not covered.
