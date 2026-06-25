# dag-expert — KB index

> Navigation only — cite entries directly, never this index. Append-only; one row per entry.

## Summary
The DAG/SCM theory behind the TabICLv2-family synthetic prior (the "distribution over DAGs embedded into
tables" rationale of arXiv 2602.11139). Seeded 2026-06-25 with the charter competency areas: DAG
parameterizations, iterative/ancestral construction, probability distributions over DAGs, Z^2/lattice
embeddings, and the DAG->table embedding. The prior code stays under tabicl-train; this expert advises.

Grounded findings (2026-06-25): the project's nanoprior (`prior.py:rand_cauchy_graph`) samples an **ordered,
Cauchy-tilted Erdős–Rényi DAG** — Cauchy per-node in/out importances -> Bernoulli edge logits via `sigmoid`,
parents restricted to lower indices => strictly-upper-triangular (acyclic by construction); the natural index
is one topological order. It is realized by **ancestral sampling** (index-order node loop) with 8 mechanism
families, then **columns=nodes / rows=samples** with a random subset of nodes as features and one as target,
plus an ExtraTrees-OOB + common-ancestor learnability filter — implementing arXiv:2602.11139 App. E.4. Upstream
tabicl `MLPSCM`/`TreeSCM` instead use an **implicit layered-cascade DAG** (sparsity via block-wise dropout),
mixed 0.7/0.3, reading X/y from flattened hidden activations. The 2-D table grid offers only a 1-D column-order
axis, so the causal poset (usually order-dimension > 2) is not faithfully `Z^2`-embeddable — motivating learned
column-then-row attention over fixed grid coordinates (medium-confidence synthesis).

## Entries
| date | topic | entry | confidence |
|---|---|---|---|
| 2026-06-25 | DAG distributions & parameterizations | [dag-distributions-and-parameterizations](entries/dag-distributions-and-parameterizations--2026-06-25.md) | high |
| 2026-06-25 | Ancestral construction & SCM->table embedding | [ancestral-construction-and-scm-to-table](entries/ancestral-construction-and-scm-to-table--2026-06-25.md) | high |
| 2026-06-25 | Z^2 / lattice order-embeddings & the table grid | [z2-lattice-order-embeddings-of-dags](entries/z2-lattice-order-embeddings-of-dags--2026-06-25.md) | medium |
