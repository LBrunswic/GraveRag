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
| I7 | 2026-06-25 | off-spec | `repro-benchmark→node1-gpu` ontology edge mis-bound — `make reproduce` runs on the laptop (~47s/16GB) by design (E7 INCONSISTENT, crit 5) | L | master (ontology) | open → maintenance (C12) |
| I8 | 2026-06-25 | problem | Synthetic + tiered QA sets' stamped `corpus_hash` (`85e1…`) is stale vs the live corpus (`321f…`) after S18.1 scalar typing; the 5 per-family mined sets already match (S18 unaffected) | L | evaluation-expert / chat-agent-expert | open |
| I9 | 2026-06-25 | off-spec | CUAD `governing_law` value is paragraph-polluted at the data-fetcher layer (`scripts/fetch_cuad.py`, 393/395 rows >60 chars); MAUD `governing_law` 100% NaN by design. Gold still valid; affects field readability/categorical prefilter for legal_clause | L | data-curation-expert / finance-data-expert | open |
