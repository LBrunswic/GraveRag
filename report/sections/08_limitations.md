# Limitations

We report these limitations explicitly so the results are not over-read. The
headline finding of this work is a *methodology* demonstration at deliberately tiny
scale, far below the state of the art; several constraints bound how far the
numbers in Section 6 can be pushed.

**Toy training scale.** Our from-scratch models are trained for a fixed **3000
steps** on a CPU-bound synthetic prior, and top out at $\approx$20.76M trainable
parameters versus the released TabICLv2's $\approx$27.55M. At these scales per-step
wall-clock is bound by the `mix_scm` prior generator, so all sizes saw the same
3000 steps. The trained models are weak by design; the step-3000 demo collapses to
balanced accuracy 0.428 on multiclass tasks
(`tabicl_repro/results/spread_benchmark.md`). None of this approaches a competitive
tabular foundation model.

**The released anchor is not the endpoint of our trained curve.** The released
weights conflate *four* changes at once relative to our models — more parameters,
many more steps, a different and stronger **v2 nanoprior**, and different/more
training data. The size-scaling study (Section 6c) is compute-matched on **steps
and prior, not FLOPs**; within that fixed budget zero-shot accuracy rises
**monotonically** with size ($0.473 \to 0.552 \to 0.592 \to 0.686$, all six pairwise
comparisons significant — an earlier apparent 8.09M dip was traced to one off-recipe
checkpoint and removed). Consequently the best-trained$\rightarrow$released
gap of $0.183$ **cannot be attributed to scale**, and the scaling result is a
*paired-consistency* statement (size changes accuracy in a consistent, monotone
direction), **not** a fittable scaling exponent (`tabicl_repro/results/size_scaling.md`).

**Small-$N$ evaluation.** The benchmark reproduction uses only **8** subsampled
datasets with a single seeded split and untuned sklearn baselines — a weaker bar
than the paper's tuned ensembles, and indicative of *direction* only
(`tabicl_repro/results/results.md`). The spread and scaling studies use **36**
datasets, a solid base for paired non-parametric tests but still small: unpaired
across-dataset bootstrap CIs are wide ($\pm0.07$–$0.09$) and overlap between adjacent
sizes, so the size signal is only visible in paired tests. The RAG ablation has
just **30 queries**, well below the IR rule-of-thumb floor, giving wide
paired-bootstrap CIs that can detect only large effects — consistent with, but not
proof of, the "TabICL channel washes out" conclusion.

**No proper scoring rule (log-loss / Brier).** The eval harness persisted
`roc_auc`, `balanced_accuracy`, and per-class recall but **no predicted
probabilities**, so log-loss and Brier score cannot be computed retroactively
(`significance_stats.json`, key `S8_log_loss`). All probabilistic-quality claims
therefore rest on ROC-AUC, which is **rank-only** and not calibration-aware. The
recommended fix is to persist `predict_proba` in the harness so the next run can
report a proper scoring rule (TabArena's multiclass metric) and a calibration view.

**The TabICL-channel null result is scoped.** The retrieval ablation shows the
within-table TabICL row-embedding channel adds no quality lift *as a cross-table
fusion channel* (P@10 $-0.033$, every CI across zero;
`eval/results/metrics.md`). This is consistent with TabICL embeddings being
context-dependent and not cross-table comparable, but it does **not** rule out
value from a different objective — e.g. within-table re-ranking — which was not
tested here.

**Observational, not causal.** The minority-collapse correlations (Section 6b) are
descriptive Spearman associations on 36 datasets where class imbalance and number
of classes are themselves confounded; they should not be read causally.

**QA / chatbot is local-only and small-model.** The conversational layer remains a
fully local, small-model deployment (no external API), which bounds answer quality
and is not benchmarked against larger hosted models in this report.
