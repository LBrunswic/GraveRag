# Representing a Table for the Model: the In-Context Channel

TabICLv2 never consumes a row as a flat feature vector. Instead, a table is encoded
through the column $\rightarrow$ row factorisation so that the model can ingest any
width, length, and column type while remaining (approximately) symmetric to the
orderings that carry no information (Section 4). This subsection traces a single table
$X \in \mathbb{R}^{T \times H}$ (one batch element) from raw cells to the per-row
vector that the in-context transformer reads. All references are to
`external/tabicl/src/tabicl/_model/`.

## 1. Per-cell linear projection

Every scalar cell $x_{ij}$ (row $i$, column $j$) is lifted to the model width $E$ =
`embed_dim` by **one shared** projection
`in_linear = SkippableLinear(in_dim, embed_dim)` (`embedding.py:152`, applied at
`:370`):

$$
e_{ij} \;=\; W_{\text{in}}\, \phi(x_{ij}) + b_{\text{in}} \;\in\; \mathbb{R}^{E},
\qquad W_{\text{in}} \in \mathbb{R}^{E \times \text{in\_dim}}.
$$

`in_dim` is $1$ when feature grouping is off (our small model) and `feature_group_size`
($=3$) when it is on (released model, Section 4 below). The *same* weights are used for
every cell of every column — there are no per-column parameters anywhere in the model.

## 2. Column standardisation and the distribution-aware embedding

Two complementary mechanisms make the embedding "distribution-aware":

**(a) Preprocessing in the sklearn wrapper.** Before a tensor ever reaches the raw
`TabICL` module, `TabICLClassifier`/`TabICLRegressor` run their `EnsembleGenerator`
preprocessing: categorical columns are ordinal/one-hot encoded, missing values imputed,
and numeric columns power-transformed and standardised. (Our reproduction harness mirrors
this — ordinal-encode categoricals, median-impute NaNs — see
`experts/tabicl/entries/benchmark-repro-subset--2026-06-22.md`.) This is per-column
normalisation external to the network.

**(b) Set-Transformer conditioning inside the network.** The $T$ projected cells of one
column are treated as an unordered set and passed through a `SetTransformer`
(`encoders.py:208`) of `col_num_blocks` induced self-attention blocks with
`col_num_inds` inducing points (`embedding.py:154-166`). The inducing points act as an
$O(T)$ bottleneck that aggregates the column's empirical distribution and broadcasts it
back to every cell. Consequently the embedding of a cell encodes its value *relative to
the rest of its column* (its rank/spread within that column) rather than as a raw
magnitude — the model learns column statistics on the fly, for a column it has never
seen, with no per-column weights. With `col_affine=False` (released default,
`tabicl.py:152`) the Set-Transformer output **is** the embedding; the affine variant
would instead emit per-cell scale/shift $W,b$ and return $\text{features}\times W + b$
(`embedding.py:412-415`).

## 3. Target-aware embedding

With `col_target_aware=True` (released default), label information enters already at the
column stage. The support labels are embedded —
`OneHotAndLinear(max_classes, embed_dim)` for classification, `Linear(1, embed_dim)` for
regression (`embedding.py:168-172`) — and **added to the support cells before the Set
Transformer** (`embedding.py:381-388`):

$$
e_{ij} \;\leftarrow\; e_{ij} + \operatorname{enc}_y(y_i)
\quad\text{for support rows } i < \text{train\_size}.
$$

Query rows receive no target term, so their cell embeddings are conditioned only on the
support set's labels (through the shared inducing points), not on their own unknown
label. This is the first of two label injections — the second happens in the ICL stage
(`learning.py:268`). When a dataset has more classes than `max_classes` ($=10$),
target-aware embedding switches to *mixed-radix ensembling*: the label is written in a
balanced mixed-radix base, the Set Transformer is run once per digit, and the outputs
are averaged (`embedding.py:389-410`).

## 4. Feature grouping (`col_feature_group`)

Feature grouping bundles several columns into one token so the column axis is shorter and
groups of correlated features can be co-embedded. `feature_grouping`
(`embedding.py:206-242`) supports three modes:

- **`False`** (our small model): no grouping; each column is its own token,
  `in_dim = 1`, output shape $(B,T,H,1)$ via `unsqueeze` (`embedding.py:222-223`).
- **`"same"` / `True`** (released model): *circular-permutation* grouping. For group
  size $s$ = `feature_group_size` ($=3$) the $k$-th member of a group is the column at
  offset $2^k \bmod H$, so the output keeps $H$ groups
  (`embedding.py:231-234`); `in_dim = s`.
- **`"valid"`**: pad the column axis to a multiple of $s$ and reshape into $\lceil
  H/s\rceil$ disjoint groups (`embedding.py:235-240`).

Grouping changes only the per-cell projection's input width and the number of tokens; the
rest of the pipeline is unchanged. (Our small models disable grouping — required by the
v1 trainer — see Section 5; the released weights use `"same"`.)

## 5. From feature embeddings to the $C\cdot E$ row vector

After Stage 1, a row is a sequence of $H+C$ token embeddings: $H$ (or $G$, with
grouping) feature tokens plus $C$ = `row_num_cls` reserved CLS slots
(padded with $-100$ at `embedding.py:467, :484`). `RowInteraction` (`interaction.py`)
collapses this sequence into the row embedding:

1. Overwrite the $C$ reserved slots with learnable CLS vectors
   `cls_tokens` $\in \mathbb{R}^{C\times E}$ (`interaction.py:103`, `:193-194`).
2. Run `row_num_blocks` pre-norm attention blocks over the $H+C$ tokens, with RoPE on
   the token axis (`interaction.py:88-101`); all but the last block do full
   self-attention, so the CLS tokens absorb information from every feature.
3. In the final block, **only the CLS tokens query** the full sequence
   (`q = embeddings[..., :num_cls, :]`, `interaction.py:160-162`), producing $C$ pooled
   vectors.
4. Layer-normalise (`out_ln`, `:164`) and flatten:

$$
\boxed{\,r_i \;=\; \operatorname{concat}\bigl(\text{cls}_1,\dots,\text{cls}_C\bigr)
\;\in\; \mathbb{R}^{C\cdot E}\,}
\qquad(\texttt{interaction.py:166}).
$$

For the released config $C{\cdot}E = 4\times128 = 512$; for our small model
$4\times64 = 256$. The stack $\{r_i\}_{i=1}^{T}$ — one fixed-width vector per row,
*independent of how many columns the table had* — is exactly the sequence the in-context
transformer consumes (Stage 3). It is also the tensor exposed by the embedding hook on
`row_interactor`: the canonical TabICL "row embedding". Because $r_i$ is built from a
shared, context-conditioned (support-set-aware) encoding, these vectors are
**context-dependent and only comparable within one fitted table**, not across tables
(see `experts/tabicl/entries/row-embedding-aggregation-nestimators--2026-06-23.md`).
