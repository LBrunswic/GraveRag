# Action: `manage-expert`

Two options: `new` and `seek_knowledge`.

---

## `manage-expert new <name> <scope>`

Create a new expert: a custom agent file + a knowledge base.

1. **Validate.** `<name>` is kebab-case (the agent will be `<name>-expert`). `<scope>` is a one-to-two
   sentence description of the expert's domain and responsibilities. If an expert with that name exists,
   stop and report (use `seek_knowledge` to extend it instead).
2. **Create the agent file** `.claude/agents/<name>-expert.md` from `references/expert-template.md`,
   substituting the name and scope. Frontmatter: `name: <name>-expert`, a `description` covering the
   scope and when to dispatch it, `tools: [Read, Write, Edit, Bash, Glob, Grep, WebSearch, WebFetch]`,
   `model: inherit`.
3. **Create the knowledge base** `experts/<name>/`:
   - `experts/<name>/knowledge.md` — seeded with: the scope, a short "open questions" list, and an empty
     "Entries index" table.
   - `experts/<name>/entries/` — empty directory (add a `.gitkeep` if needed).
4. **Register** the expert in the roster section of `SKILL.md` and note it in `plan.md`'s changelog.
5. **Report** the created paths and recommend an initial `seek_knowledge <name> <topic>` to ground it.

---

## `manage-expert seek_knowledge <name> <topic>`

Have an expert ground itself by researching `<topic>` online and recording a durable, sourced entry.

1. **Locate** `.claude/agents/<name>-expert.md` and `experts/<name>/`. If missing, stop and suggest
   `manage-expert new`.
2. **Dispatch the expert** (see "How to dispatch an expert" in `SKILL.md`) with this brief:
   - Research `<topic>` using `WebSearch`/`WebFetch`. Prefer primary sources (papers, official docs,
     repos) and recent material (this is a fast-moving field).
   - Cross-check claims; note disagreements and uncertainty. Do not fabricate.
   - Write a new entry file `experts/<name>/entries/<topic-slug>--YYYY-MM-DD.md` using the entry format
     below.
   - Update `experts/<name>/knowledge.md`: add a row to the Entries index and fold the key takeaways +
     any new open questions into the summary.
3. **Verify** the entry exists and has real sources (URLs), then report a one-paragraph digest to the
   user.

### Entry file format
```markdown
---
topic: <topic>
expert: <name>-expert
date: YYYY-MM-DD
sources:
  - <url>
  - <url>
confidence: high | medium | low
---

# <Topic>

## Key takeaways
- <distilled, actionable findings — what to do, what to avoid, exact names/versions/params>

## Details
<concise notes, code/config snippets, numbers, caveats>

## Open questions / to verify
- <what remains uncertain or needs hands-on confirmation>

## Sources
- [<title>](<url>) — <one-line why it matters>
```

### `knowledge.md` format
```markdown
# <name>-expert knowledge base

**Scope:** <scope>

## Summary (what this expert currently knows)
<rolling synthesis, updated as entries are added>

## Open questions
- <...>

## Entries index
| Date | Topic | File | Confidence |
|---|---|---|---|
| YYYY-MM-DD | <topic> | entries/<file>.md | high |
```
