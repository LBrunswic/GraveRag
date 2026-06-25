# Data-Symmetry Handling

A tabular dataset carries two orderings that are *nuisances*: the order of the rows
(samples are exchangeable) and, to a large extent, the order of the columns (a feature
keeps its meaning regardless of its position). A good tabular model should be invariant
to row order and equivariant to column order. TabICLv2 builds these symmetries into the
architecture through its column $\rightarrow$ row $\rightarrow$ dataset factorisation,
with one deliberate exception (RoPE) that is marginalised at inference time. References
are to `external/tabicl/src/tabicl/_model/`.

## Building block: MAB and induced attention (ISAB)

The column embedder is a **Set Transformer** (Lee et al., *Set Transformer: A Framework
for Attention-based Permutation-Invariant Neural Networks*, ICML 2019 — cited directly
in the code at `encoders.py:267` and `layers.py:586`). Its primitive is the
**multi-head attention block** (MAB), a pre-norm cross-attention block. For a query set
$X$ and a key/value set $Y$:

$$
\operatorname{MAB}(X, Y) \;=\; H + \operatorname{FF}(\operatorname{LN}(H)),
\qquad
H \;=\; X + \operatorname{MultiHead}\!\bigl(\operatorname{LN}(X),\,\operatorname{LN}(Y),\,\operatorname{LN}(Y)\bigr),
$$

implemented as `MultiheadAttentionBlock` (`layers.py:289`). MAB is **equivariant in the
query set** $X$ (permuting the rows of $X$ permutes the output rows identically) and
**invariant to the order of the key/value set** $Y$ (attention is a sum over $Y$, which
is order-free).

Running full self-attention over the $T$ rows of a column would cost $O(T^2)$. The Set
Transformer avoids this with the **induced self-attention block** (ISAB), which routes
all interaction through $m$ = `num_inds` learnable inducing points
$I \in \mathbb{R}^{m\times E}$ (`layers.py:526`, `induced_attention` at `:622`):

$$
\operatorname{ISAB}_m(X) \;=\; \operatorname{MAB}\bigl(X,\, \underbrace{\operatorname{MAB}(I, X)}_{H \,\in\, \mathbb{R}^{m\times E}}\bigr).
$$

Concretely the code computes `hidden = MAB(I, X)` then `out = MAB(X, hidden)`
(`layers.py:643-647`). The cost drops to $O(Tm)$ with $m \ll T$, and — because $H$
depends on $X$ only through an order-free attention sum, and the outer MAB is
query-equivariant — **ISAB is permutation-equivariant in the rows**:
$\operatorname{ISAB}_m(\pi X) = \pi\,\operatorname{ISAB}_m(X)$ for any row permutation
$\pi$. The inducing points also decouple capacity from set size, letting one column of
*any* length $T$ be summarised by the same $m$ points.

## Row-permutation invariance

Row (sample) exchangeability is enforced in two places:

1. **Column stage (equivariant).** Each column is embedded by ISAB, which is
   permutation-equivariant in the rows — reordering the samples reorders the per-cell
   embeddings identically, with no spurious order signal. There is **no positional
   encoding on the sample axis** in the Set Transformer.
2. **ICL stage (invariant prediction).** The in-context transformer
   (`ICLearning`, `learning.py:93`) is an `Encoder` built **without RoPE**
   (`use_rope` defaults to `False`), so it has *no positional encoding over the row
   axis* either. The support set is therefore an unordered bag of labelled examples:
   permuting the support rows leaves every query prediction unchanged, and permuting the
   query rows permutes the outputs identically.

To prevent the (unlabelled) query rows from leaking into the support representation, the
inducing points attend **only to the first `train_size` rows** during embedding
(`induced_attention(..., train_size)`, `layers.py:644-645`), and ICL queries attend only
to support positions (`train_size=` masking, `learning.py:270`). Symmetry is thus
preserved separately within the support block and within the query block.

## Column-permutation equivariance

Column equivariance comes from the **factorised design**, not from any explicit
mechanism:

- The per-cell projection (`embedding.py:152`) and the Set Transformer
  (`embedding.py:154`) are **shared across all columns** — there are no per-column
  weights and no column-position embedding. Reordering the columns simply reorders the
  identically-computed per-cell embeddings. The column stage is exactly
  column-equivariant.
- Feature grouping (Section 3) preserves this: `"same"`-mode circular grouping is
  defined purely by relative offsets $2^k \bmod H$ (`embedding.py:231-234`), so it is
  itself equivariant to column order.

The one place a column-order signal enters is **RoPE in the row-interaction transformer**.
`RowInteraction` treats a row as a length-$(H{+}C)$ sequence of feature+CLS tokens and
applies rotary position encoding *to that token axis* (`use_rope=True`,
`interaction.py:97-99`). RoPE imposes a soft relative ordering on the feature tokens, so
the row embedding is **not strictly invariant to column permutation** — it is only
approximately so. This is intentional: a small amount of order-sensitivity lets the row
transformer bind specific feature-CLS interactions, and the residual sensitivity is
**marginalised at inference** by the ensemble of feature shuffles. The released wrapper
generates several feature orderings per table (`feature_shuffles`, plumbed through
`tabicl.py:436` and `embedding.py:_inference_without_feature_group`), runs the model on
each, and averages — recovering approximate column equivariance empirically. Note that
RoPE is the *only* positional encoding in the whole model: the column Set Transformer and
the ICL transformer are both positional-encoding-free, so the row axis (samples) and the
column axis (features, at the dataset level) carry no learned absolute position.

## Feature grouping and exchangeability

Grouping (`col_feature_group`, Section 3) is an exchangeability-aware compression: it
maps the $H$ exchangeable columns into $G$ tokens while keeping the construction
order-equivariant (circular offsets for `"same"`, contiguous reshape for `"valid"`).
The intent is to let the model co-embed small bundles of features cheaply without
introducing a fixed, non-exchangeable column layout. Our small models disable grouping
(`col_feature_group=False`, required by the v1 trainer — Section 5), which falls back to
one token per column (`in_dim=1`); the released weights use `"same"`.

## Consequence: context-dependent, within-table embeddings

Because (i) the column embedding is conditioned on the support set through shared
inducing points, (ii) it is target-aware (support labels are added before the Set
Transformer, `embedding.py:387`), and (iii) the inference ensemble averages over feature
shuffles and normalisation views, the resulting row embedding $r_i \in \mathbb{R}^{C\cdot
E}$ is a function of *the whole fitted table*, not of row $i$ alone. Two consequences for
downstream use:

- **Within-table only.** Row embeddings are comparable inside one fitted context but
  **not across different tables / context sets** — the same raw row embedded against two
  different support sets yields two different vectors.
- **Determinism requires pinning.** To get a canonical vector we force
  `n_estimators=1` with a fixed `random_state` (so a single feature-shuffle /
  normalisation view is used) and freeze the support set, then read `row_interactor`'s
  output; optional robustness averages L2-normalised per-member vectors over the
  ensemble (see
  `experts/tabicl/entries/row-embedding-aggregation-nestimators--2026-06-23.md`).
