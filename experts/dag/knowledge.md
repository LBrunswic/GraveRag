# DAG / Synthetic-Prior Expert — knowledge synthesis

> The DAG/SCM theory behind the TabICLv2-family synthetic prior. Owns the `dag-prior` knowledge scope in
> the `.pm` ontology. The prior *code* stays under tabicl-train (tabicl-expert); this expert advises.

## Scope & rationale
The rationale of TabICLv2 (arXiv 2602.11139) is that its synthetic pretraining data emulates a
**distribution over DAGs embedded into tables**: sample a random structural causal model — a DAG with
random per-edge mechanisms — propagate root noise through it, and read the node values off as table
columns (columns = nodes, rows = i.i.d. samples). Understanding and shaping that prior is this expert's
domain. Competency areas (charter 2026-06-25):
1. DAG **parameterizations**.
2. **Iterative / ancestral construction** of DAGs.
3. **Probability distributions over DAGs**.
4. **Z^2 / integer-lattice embeddings** of DAGs.
5. **DAG embedded in tabular data** (columns = nodes, rows = samples).

## Upstream prior code (read-only, not owned)
- `external/tabicl/src/tabicl/prior/_tree_scm.py` — tree-structured SCM prior.
- `external/tabicl/src/tabicl/prior/_mlp_scm.py` — MLP-structured SCM prior.
- `external/tabicl/src/tabicl/prior/_prior_config.py` — prior configuration.
- `external/nanotabicl/prior.py` — the project's nanoprior.

## Open questions
- (seeded 2026-06-25) Which DAG distribution + parameterization the TabICL prior actually samples, and how
  faithfully nanoprior matches it; how the DAG->table embedding interacts with the HC/O14 work. Refine as
  the entries below are consumed by from-scratch training and the architecture track.
- (2026-06-25, partly resolved by the entries below) The project's nanoprior samples an **ordered, Cauchy-
  tilted Erdős–Rényi DAG** (`rand_cauchy_graph`): per-node Cauchy in/out importances set edge logits, edges
  kept i.i.d. by `sigmoid`, and parents restricted to lower indices -> strictly-upper-triangular adjacency,
  acyclic by construction, natural index = one topological order. It is evaluated by **ancestral sampling**
  (node loop in index order), with 8 random mechanism families, then **columns=nodes / rows=samples** with a
  random subset of nodes designated as features and one as target; an ExtraTrees OOB + common-ancestor filter
  enforces learnability. Upstream tabicl `MLPSCM`/`TreeSCM` instead use an **implicit layered-cascade DAG**
  (sparsity via block-wise dropout), mixed 0.7/0.3, reading X/y from flattened hidden activations.
  Still open: poset-dimension framing of the column axis (medium-confidence hypothesis) and quantifying how
  closely nanoprior reproduces TabICLv2's full engine; whether the HC/O14 column-then-row attention is best
  understood as compensating for the 1-D column order's insufficiency.

## Entries
| date | topic | entry | confidence |
|---|---|---|---|
| 2026-06-25 | DAG distributions & parameterizations | [dag-distributions-and-parameterizations](entries/dag-distributions-and-parameterizations--2026-06-25.md) | high |
| 2026-06-25 | Ancestral construction & SCM->table embedding | [ancestral-construction-and-scm-to-table](entries/ancestral-construction-and-scm-to-table--2026-06-25.md) | high |
| 2026-06-25 | Z^2 / lattice order-embeddings & the table grid | [z2-lattice-order-embeddings-of-dags](entries/z2-lattice-order-embeddings-of-dags--2026-06-25.md) | medium |
