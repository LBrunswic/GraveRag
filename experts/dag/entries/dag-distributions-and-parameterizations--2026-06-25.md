---
topic: DAG distributions and parameterizations for the synthetic-SCM prior
agent: dag-expert
date: 2026-06-25
sources: [arXiv:2602.11139, https://arxiv.org/html/2602.11139v1, arXiv:2502.05564, arXiv:2207.01848, "Friedman & Koller 2003, Being Bayesian about Network Structure, Machine Learning 50", https://www.tandfonline.com/doi/full/10.1080/10618600.2021.2020127, arXiv:2305.17277, external/nanotabicl/prior.py:rand_cauchy_graph, external/nanotabicl/prior.py:rand_dataset_plain, external/tabicl/src/tabicl/prior/_mlp_scm.py:MLPSCM, external/tabicl/src/tabicl/prior/_tree_scm.py:TreeSCM, external/tabicl/src/tabicl/prior/_prior_config.py]
confidence: high
---
# DAG distributions and parameterizations for the synthetic-SCM prior

## Key take-aways
- **What the project's nanoprior actually samples.** `prior.py:rand_dataset_plain` draws `n_nodes = randlogint(2, 32+1)` (log-uniform on 2..32 nodes) and calls `rand_cauchy_graph(n_nodes)`. That function is the heart of the DAG distribution: it samples per-node `output_importances` and `input_importances` i.i.d. from a **Cauchy** distribution, forms edge logits `logit(i_in -> i_out) = standard_cauchy() + output_importances[i_out] + input_importances[i_in]`, and keeps each edge with probability `sigmoid(logit)` (independent Bernoulli). This is the project's instantiation of TabICLv2's "**random Cauchy graph**" (arXiv:2602.11139, App. E.4), introduced to "model different global and local node connectivities," replacing the tree-only sampler of TabICLv1.
- **The parameterization is order-based / strictly-upper-triangular.** The returned adjacency is `[[i_in for i_in in range(i_out) if A[i_in,i_out]] for i_out in range(n_nodes)]` — a parent of node `i_out` may only be a node `i_in < i_out`. So the **integer index 0..n-1 IS a fixed topological order**, the adjacency matrix is strictly upper-triangular, and the graph is **acyclic by construction** (`prior.py:rand_cauchy_graph`). This is the canonical DAG parameterization: order the nodes so parents precede children, then any left-to-right edges are automatically acyclic; the weighted-adjacency `W` is a (permuted) strictly-triangular matrix (NOTEARS topological-order property, arXiv:2305.17277).
- **Heavy-tailed edge logits = hubs + heterogeneity.** Because the per-node importances are Cauchy (not Gaussian), a few nodes get extreme in/out importances and become hubs (dense fan-in/out), while most edges are sparse — giving the "global and local connectivity" the paper wants. This is an **ordered Erdős–Rényi** graph (fixed order + independent Bernoulli edges) with Cauchy-tilted edge probabilities, not a uniform-degree ER graph.
- **Taxonomy of distributions over DAGs** (so we can place the prior): (a) **uniform over labelled DAGs** — combinatorially awkward (Robinson recursion), rarely used as a generative prior; (b) **Erdős–Rényi** with expected degree `d` — common simulation baseline; (c) **order-based / ordered priors** — fix a topological order, then sample each node's parent set; a uniform prior over orders plus a flat parent-set prior induces a **highly non-uniform** prior over DAGs (Friedman & Koller 2003 order-MCMC; partition-MCMC, Kuipers & Moffa 2017); (d) **preferential-attachment / random-growing-network** — used by the original TabPFN v1 (arXiv:2207.01848). The nano/TabICLv2 Cauchy-graph is type (c)+(b): a fixed order with independent Cauchy-tilted Bernoulli edges.
- **Upstream tabicl's MLP/Tree SCMs use a different parameterization — a layered feed-forward "DAG."** `MLPSCM.__init__` and `TreeSCM.__init__` do NOT sample an explicit sparse adjacency. They stack `num_layers` blocks (`nn.Linear` of `hidden_dim`, or a `TreeLayer`) so the **computation graph itself is the DAG**: every hidden unit of layer L feeds every unit of layer L+1 (a complete bipartite cascade). Sparsity is injected by **block-wise dropout** (`MLPSCM.initialize_with_block_dropout`): the weight matrix is zeroed, then `n_blocks = randint(1, ceil(sqrt(min(shape)))) ` diagonal blocks are filled with `N(0, init_std)` — zeroing most entries prunes edges. `SCMPrior` mixes the two families with `mix_probs = (0.7, 0.3)` (MLP, Tree) per `_prior_config.py`.
- **Config knobs that shape the distribution** (`_prior_config.py`): `num_layers` ~ log-scaled trunc-normal, mean 1..6, lower bound 2 (graph depth); `hidden_dim` mean 5..130, lower 4 (width / node count per layer); `num_causes` mean 1..12 (number of root variables); `is_causal`, `y_is_effect`, `in_clique`, `sort_features` are Bernoulli meta-choices that change how the graph is read out (see the construction/embedding entries).

## Pseudo-code
```python
# external/nanotabicl/prior.py:rand_cauchy_graph  (the project's real DAG distribution)
def rand_cauchy_graph(n_nodes):
    out_imp = cauchy(n_nodes)            # per-node "is a source of edges" weight (heavy-tailed)
    in_imp  = cauchy(n_nodes)            # per-node "is a sink of edges" weight
    logits  = standard_cauchy() + out_imp[None, :] + in_imp[:, None]   # (n,n) edge logits
    A = rand_like(logits) <= sigmoid(logits)                          # independent Bernoulli edges
    # parents of i_out must precede it in the natural order -> strictly upper-triangular -> acyclic
    return [[i_in for i_in in range(i_out) if A[i_in, i_out]] for i_out in range(n_nodes)]

# n_nodes is log-uniform on [2,32]:  rand_dataset_plain ->  n_nodes = randlogint(2, 33)

# Contrast: upstream tabicl _mlp_scm.py — the "DAG" is an implicit layered cascade
layers = [Linear(num_causes, hidden_dim)]
for _ in range(num_layers-1): layers += [Tanh, Linear(hidden_dim, hidden_dim), GaussianNoise]
# block-wise dropout prunes edges to make each Linear sparse (initialize_with_block_dropout)
```

## Best practice
- **Guarantee acyclicity structurally, not by penalty.** Sample a topological order first (here, the natural index order) and only allow forward edges; this is cheaper and exact compared with continuous acyclicity constraints (NOTEARS-style) and is what both nanoprior and the layered SCMs rely on.
- **Use heavy-tailed (Cauchy) per-node importances** to get a realistic mix of hub and leaf nodes in one distribution rather than a single fixed edge probability; this is the concrete lever the paper added over tree-only sampling.
- **Sample graph size log-uniformly** (`randlogint`) so small DAGs dominate but large ones still appear — matches real tabular feature counts.
- **Decouple "distribution over orders" from "distribution over parent sets."** Order-MCMC literature shows a uniform-over-orders prior is already strongly non-uniform over DAGs; if you ever want closer-to-uniform DAG coverage, perturb the order, not just the edges.

## Expectations
- Typical sampled graphs are **small** (2..32 nodes) and **sparse with occasional hubs**; expect most nodes to have 0-2 parents with a few high-degree exceptions from the Cauchy tails.
- The layered MLP/Tree SCMs produce **denser, regularly-structured** graphs (full bipartite layers minus block-dropout) — qualitatively different topology from the nano Cauchy-graph even though both are called "SCM priors."
- Roughly 70% of upstream SCM draws are MLP-type, 30% Tree-type (`mix_probs`).
- The fixed index ordering means the model never sees the "true" topological order at the node level — column permutation later (`permute_features=True`) deliberately hides it.

## DO / DON'T
- DO cite `rand_cauchy_graph` as the project's authoritative DAG distribution and note it implements arXiv:2602.11139 §E.4; DON'T describe the prior as a generic uniform-random DAG.
- DO state that acyclicity here is enforced by the `range(i_out)` index restriction (strictly-upper-triangular adjacency); DON'T claim there is a rejection-sampling or NOTEARS penalty step — there is none.
- DO distinguish the explicit-sparse-DAG nanoprior from the implicit layered-cascade MLP/Tree SCMs; DON'T conflate `num_layers`/`hidden_dim` (layered-cascade knobs) with the Cauchy-graph's `n_nodes`.
- DON'T call the Cauchy-graph "Erdős–Rényi" without the qualifier "ordered, Cauchy-tilted edge probabilities" — the per-node importances make degrees heavy-tailed, not Binomial.

## References
- arXiv:2602.11139 — *TabICLv2: A better, faster, scalable, and open tabular foundation model* (App. E.4 "random Cauchy graph"; §5 synthetic engine). HTML: https://arxiv.org/html/2602.11139v1
- arXiv:2502.05564 — *TabICL: A Tabular Foundation Model for In-Context Learning on Large Data* (TabICLv1 tree-structured prior that v2 replaces).
- arXiv:2207.01848 — Hollmann et al., *TabPFN* (original SCM prior; preferential-attachment / random-growing-network DAGs).
- Friedman & Koller 2003, *Being Bayesian about Network Structure*, Machine Learning 50 — order-MCMC; uniform-over-orders ≠ uniform-over-DAGs.
- Kuipers & Moffa, *Efficient Sampling and Structure Learning of Bayesian Networks* — https://www.tandfonline.com/doi/full/10.1080/10618600.2021.2020127 (order/partition MCMC; ER simulation DAGs).
- arXiv:2305.17277 — *Optimizing NOTEARS Objectives via Topological Swaps* (topological-order / triangular-adjacency parameterization of DAGs).
- `external/nanotabicl/prior.py:rand_cauchy_graph`, `:rand_dataset_plain`, `:randlogint` — the project's real DAG sampler.
- `external/tabicl/src/tabicl/prior/_mlp_scm.py:MLPSCM` (`__init__`, `initialize_with_block_dropout`); `_tree_scm.py:TreeSCM`; `_prior_config.py` (`mix_probs=(0.7,0.3)`, `num_layers`, `hidden_dim`, `num_causes`).
</content>
</invoke>
