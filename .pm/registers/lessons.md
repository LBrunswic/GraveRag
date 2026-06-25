# Lessons log (PRINCE2 — learn from experience)

> Durable *process* lessons that should change how this (or a future) project is run. Distinct from
> agent knowledge bases (which hold sourced *domain* knowledge). `close.yaml` harvests these.
> Seeded 2026-06-25 from the 2026-06-24 full audit.

| ID | Date | Lesson | Trigger | How to apply next time |
|---|---|---|---|---|
| L1 | 2026-06-25 | A single off-recipe checkpoint can masquerade as a real effect (the "8.09M dip") | Audit A2 — the 2.57M point was the only non-sweep checkpoint | Hold the training recipe fixed across a sweep; vary one axis only; flag any off-recipe point before drawing a curve |
| L2 | 2026-06-25 | A "measured" number with no committed code/config/artifact is a hypothesis, not a result | Audit A1 — retracted weighted-RRF "+0.030 P@10" | A result claim must point to committed code + config + a result artifact, or it is labeled a hypothesis |
| L3 | 2026-06-25 | Circular evaluation overstates quality | Audit B3 + the S16 trigger — gold re-derived from the same canonicalization the system uses | Audit against the raw source, bypassing the system under test (S16.2 re-reads raw `.xlsx`) |
| L4 | 2026-06-25 | A defaulted schema field was silently dropped by a constrained decoder | S13 — `ChatAnswer.answer_text` default → empty answers behind HTTP 200 | Make load-bearing answer fields required; explicitly test the empty-output / failure path |
| L5 | 2026-06-25 | Metric-mixing (ROC-AUC + balanced-acc, different chance baselines) reached headline magnitudes | Audit B1 | De-mix metrics with different chance baselines before headlining magnitudes; rank tests are robust, magnitudes are not |
