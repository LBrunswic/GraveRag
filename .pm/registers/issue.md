# Issue register (PRINCE2)

> Things that have happened (not future threats): problems, requests for change, off-specifications.
> A deviation flag from EVALUATE not yet planned lands here until PLAN consumes it.
> Seeded 2026-06-25 from the 2026-06-24 audit backlog + known walls.

| ID | Date | Type | Description | Severity | Owner | Status |
|---|---|---|---|---|---|---|
| I1 | 2026-06-25 | off-spec | `table` answer-type is a 0.00 reward wall (Ollama nested-object schema constraint) | M | chat-agent-expert | open |
| I2 | 2026-06-25 | problem | S9 report prose + significance/CD-diagram still describe the refuted "8.09M dip" (now monotone) | M | tabicl-expert | open |
| I3 | 2026-06-25 | off-spec | Weighted-RRF α "+0.030 measured" was unbacked (no code/config/artifact) — retracted in plan | L | tabular-rag-expert | resolved |
| I4 | 2026-06-25 | problem | RAG-eval GT is built from the same canonicalization the prefilter uses → too weak to *prove* no TabICL lift | M | tabular-rag-expert | open |
| I5 | 2026-06-25 | problem | Doc/KB staleness: `data/MANIFEST.md` counts, `eval/results/run.log`, several agent KBs (auth: P@5 0.920→0.473; TabICL iv−iii P@10 −0.033) | L | mlops-serving-expert | open |
| I6 | 2026-06-25 | RFC | QA dataset is mostly single-source (114/150) + ~122/150 template-phrased → independent quality audit | M | chat-agent-expert | in progress (S16) |
