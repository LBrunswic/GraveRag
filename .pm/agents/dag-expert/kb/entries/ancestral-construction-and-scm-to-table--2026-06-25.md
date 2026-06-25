---
topic: Ancestral construction of the SCM-DAG and the DAG-to-table embedding
agent: dag-expert
date: 2026-06-25
sources: [arXiv:2602.11139, https://arxiv.org/html/2602.11139v1, arXiv:2207.01848, https://mindfulmodeler.substack.com/p/how-tabular-foundation-models-are, external/nanotabicl/prior.py:rand_dataset_plain, external/nanotabicl/prior.py:rand_node_func, external/nanotabicl/prior.py:rand_func, external/nanotabicl/prior.py:rand_dataset_filtered, external/tabicl/src/tabicl/prior/_mlp_scm.py:MLPSCM.forward, external/tabicl/src/tabicl/prior/_mlp_scm.py:MLPSCM.handle_outputs, external/tabicl/src/tabicl/prior/_tree_scm.py:TreeSCM.handle_outputs]
confidence: high
---
# Ancestral construction of the SCM-DAG and the DAG-to-table embedding

## Key take-aways
- **Construction is ancestral / topological-order.** Once `rand_cauchy_graph` fixes the DAG (parents always have a lower index than their child), `rand_dataset_plain` evaluates it with a single forward sweep: `for node_idx in range(n_nodes): parent_values = [node_values[p] for p in graph[node_idx]]; node_values[node_idx], cols = rand_node_func(...)`. Because the loop runs in index order and parents precede children, every parent is already computed when its child is reached — this is textbook **ancestral sampling**: visit nodes in a topological order, sample each conditioned only on its (already-realized) parents.
- **Root nodes inject the exogenous noise; internal nodes apply random mechanisms.** In `rand_node_func`, a node with no parents (`len(xs)==0`) draws fresh `rand_points(n_samples, n_features)` (the root/exogenous variables); a node with parents applies `rand_multi_func(parent_values, ...)`. Each node's output is standardized, L2-normalized, scaled by random per-dimension weights, and finally multiplied by `randlognum(0.1, 10.0)` — the SCM's mechanism + scale. (The layered SCMs add explicit `GaussianNoise(noise_std)` after each layer instead.)
- **The mechanisms are 8 random-function families, matching the paper.** `rand_func` chooses uniformly from `[rand_lin_func, rand_quad_func, rand_gp_func, rand_tree_func, rand_discretization_func]` and (for non-cheap calls) `+ [rand_mlp_func, rand_em_func, rand_prod_func]` — i.e. **linear, quadratic, GP, tree-ensemble, discretization, MLP, EM (Gaussian-mixture/softmax), product** — exactly the eight categories in arXiv:2602.11139 Fig. 4d. Multiple parents are combined either by **concatenate-then-one-function** or **per-parent-function-then-aggregate** with `sum / prod / max / logsumexp` (`rand_multi_func`).
- **The DAG-to-table embedding: columns = nodes, rows = samples.** All `n_samples` rows are propagated **in parallel** (the batch/sample dim), so a node's value is a length-`n_samples` column. `rand_dataset_plain` assigns the requested feature columns and the target to **randomly chosen nodes**: for each group `('x', x_cat_sizes)` and `('y', y_cat_sizes)` it picks `feature_nodes = permutation(n_nodes)[:randint(1,n_nodes+1)]` then `feature_node_idxs = choice(feature_nodes, size=len(cat_sizes))` — so several features may live on the **same** node (replicated/derived columns), and the target `y` is just another designated node. The realized columns are read off as the table. This is the literal "**distribution over DAGs embedded into tables**" of arXiv:2602.11139.
- **In the upstream MLP/Tree SCMs the embedding reads flattened hidden states.** `MLPSCM.forward`/`TreeSCM.forward` run the layered cascade, then `handle_outputs` (when `is_causal`) concatenates all intermediate layer outputs into `outputs_flat` and **samples** the table from it: `indices_X = random_perm[num_outputs : num_outputs+num_features]` as features; `indices_y = last num_outputs dims` when `y_is_effect` (terminal effects) else early dims; `in_clique` instead takes a **contiguous block** (denser inter-dependence); `sort_features` optionally re-sorts the chosen feature indices. When `not is_causal`, `X = causes` (the roots) and `y = last layer output` — a direct predictive map rather than a sampled-from-the-graph map.
- **Learnability is enforced by post-hoc filtering.** `rand_dataset_filtered` re-draws until an **ExtraTrees** (25 trees, depth 6, OOB) bootstrap test shows the features predict the target with `pval < 0.05` (i.e. the OOB MSE beats the mean baseline). The paper adds a structural rejection: graphs where the x-nodes share **no common ancestor** with the y-node are discarded because then `y ⟂ x`. Roughly 35% (classification) / 25% (regression) of raw datasets are filtered out (arXiv:2602.11139). NaN/inf node values are zero-filled before emission.

## Pseudo-code
```python
# external/nanotabicl/prior.py:rand_dataset_plain  (ancestral evaluation + column read-off)
n_nodes = randlogint(2, 33)
graph   = rand_cauchy_graph(n_nodes)            # parents[i] all < i  (topological order)

# assign feature columns x_* and target y_* onto randomly chosen nodes (columns = nodes)
for group, cat_sizes in [('x', x_cat_sizes), ('y', y_cat_sizes)]:
    nodes = permutation(n_nodes)[:randint(1, n_nodes+1)]
    for k, csz in enumerate(cat_sizes):
        node_cat_sizes[choice(nodes)][f'{group}_{k}'] = csz

node_values = [None]*n_nodes
for i in range(n_nodes):                         # ANCESTRAL: parents already done
    parents = [node_values[p] for p in graph[i]]
    node_values[i], out_cols = rand_node_func(node_cat_sizes[i], parents, n_samples)
    columns.update(out_cols)                      # rows = the n_samples dimension
# => table = columns dict; x_* are features, y_0 is the target

# external/tabicl/src/tabicl/prior/_mlp_scm.py:handle_outputs (causal read-off variant)
outputs_flat = cat(intermediate_layer_outputs, dim=-1)         # "nodes" = hidden units
indices_X = random_perm[num_outputs : num_outputs+num_features]
indices_y = range(-num_outputs, 0) if y_is_effect else random_perm[:num_outputs]
X, y = outputs_flat[:, sorted(indices_X)], outputs_flat[:, indices_y]
```

## Best practice
- **Always evaluate in topological order** so each node sees realized parents; never recompute parents per child. The index-ordered loop is the cheapest correct ancestral pass.
- **Separate root-noise sampling from mechanism application** (roots = `rand_points`, internals = `rand_func`) so the exogenous distribution and the structural equations are independently controllable.
- **Read features as a random subset of nodes, not "all nodes,"** and allow features to share a node — this produces correlated/duplicated columns that mirror real spreadsheets and forces the downstream model to handle redundancy.
- **Filter for learnability** (ExtraTrees OOB + common-ancestor check) so pretraining is not dominated by datasets where `y ⟂ x`; this materially changes the effective prior.

## Expectations
- Expect the realized table to be a **subset** of node values; many internal/root nodes are "unobserved" latent variables, exactly as in SCM-based priors (Hollmann TabPFN; mindfulmodeler overview).
- With `y_is_effect=True`, the target sits at the **deep/terminal** end of the graph (long causal chain from features); with `y_is_effect=False` it sits near the roots (features are downstream of `y`).
- `in_clique=True` yields **denser feature-target coupling** (contiguous block) than the default independent random selection.
- A non-trivial fraction (~25-35%) of raw graphs are rejected; the emitted distribution is the **filtered** one, which is noticeably more predictable than the raw SCM output.

## DO / DON'T
- DO describe the construction as ancestral sampling over a fixed topological order; DON'T call it iterative MCMC or rejection over structures — structure is fixed once `rand_cauchy_graph` returns.
- DO state columns=nodes / rows=samples and that features may be replicated onto one node; DON'T assume a bijection between nodes and columns (it is a random many-to-one selection).
- DO note the upstream MLP/Tree SCMs read the table from **flattened hidden activations** via `handle_outputs`, a different (implicit-node) embedding than nanoprior's explicit nodes; DON'T transcribe one as the other.
- DO mention the ExtraTrees learnability filter and the common-ancestor rejection as part of the effective prior; DON'T quote raw (unfiltered) SCM behavior as the training distribution.

## References
- arXiv:2602.11139 — *TabICLv2* (§5 / Fig. 4d eight function types; concatenate-or-aggregate parents; feature/target node assignment; ExtraTrees + common-ancestor filtering, ~35%/25% discarded). HTML: https://arxiv.org/html/2602.11139v1
- arXiv:2207.01848 — Hollmann et al., *TabPFN* (SCM prior: sample DAG, attach mechanisms `f(Pa(c))+ε`, ancestral propagation, designate features/target; unobserved latent nodes).
- https://mindfulmodeler.substack.com/p/how-tabular-foundation-models-are — overview: only a subsample of nodes become features/target; others are unobserved.
- `external/nanotabicl/prior.py:rand_dataset_plain`, `:rand_node_func`, `:rand_func`, `:rand_multi_func`, `:rand_dataset_filtered` — the project's real ancestral construction, mechanisms, embedding, and filter.
- `external/tabicl/src/tabicl/prior/_mlp_scm.py:MLPSCM.forward`/`:handle_outputs`; `_tree_scm.py:TreeSCM.handle_outputs` — flattened-hidden-state read-off (`is_causal`, `y_is_effect`, `in_clique`, `sort_features`).
</content>
