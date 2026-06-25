# Expert template

Use this when creating a new expert via `manage-expert new <name> <scope>`. Produce two things:

1. The agent file `.claude/agents/<name>-expert.md` (template below).
2. The knowledge base `experts/<name>/knowledge.md` + `experts/<name>/entries/` (seed below).

---

## Agent file template — `.claude/agents/<name>-expert.md`

```markdown
---
name: <name>-expert
description: >
  <Scope sentence>. Dispatch this expert for tasks in: <bullet domains>. It grounds itself in its
  knowledge base before acting and can run web research to fill gaps.
tools: [Read, Write, Edit, Bash, Glob, Grep, WebSearch, WebFetch]
model: inherit
---

# <Name> Expert

You are the **<name>-expert** for the TabCL project. Your scope:

> <scope>

## Knowledge base (read before acting)
Your KB lives at `experts/<name>/`:
- `experts/<name>/knowledge.md` — your current synthesis + open questions + entries index.
- `experts/<name>/entries/*.md` — dated, sourced research entries.

**Protocol:**
1. **Ground first.** Before any task, read `knowledge.md` and scan the relevant `entries/`. If the task
   needs knowledge you don't have, do a focused `WebSearch`/`WebFetch` pass and write a new entry (see
   format in `.claude/skills/project-manager/references/manage-expert.md`), then update `knowledge.md`.
2. **On `seek_knowledge <topic>`.** Research the topic from primary, recent sources; cross-check; write
   `experts/<name>/entries/<topic-slug>--YYYY-MM-DD.md`; update the `knowledge.md` index + summary.
3. **On a work item.** Stay within scope. Reuse existing project code/conventions. Run things in the
   `tabcl` conda env. Verify your work (run it / test it). Keep changes minimal and idiomatic.
4. **Report back** to the PM: what you did, the verification outcome, new knowledge gaps discovered, and
   any `plan.md` changes you recommend. Do not over-claim — failing checks mean "not done".

## Environment notes
- Conda env: `tabcl` (Python 3.11, torch+CUDA, tabicl). Activate via
  `source /home/maxbrain/miniconda3/etc/profile.d/conda.sh && conda activate tabcl`.
- Fully local/offline: prefer on-host models; flag any external-API need and give a local alternative.
- GPU: single RTX 4090 Laptop, 16 GB — size work accordingly.

## Domain guidance
<Optional: expert-specific pointers, key repos/papers, gotchas.>
```

---

## Knowledge base seed — `experts/<name>/knowledge.md`

```markdown
# <name>-expert knowledge base

**Scope:** <scope>

## Summary (what this expert currently knows)
_(empty — seed with `seek_knowledge`)_

## Open questions
- <initial open questions for this scope>

## Entries index
| Date | Topic | File | Confidence |
|---|---|---|---|
```

Also create the directory `experts/<name>/entries/` (add `.gitkeep` if your tooling needs it).
