# TabICLv2 Architecture

TabICLv2 is a transformer-based tabular foundation model that makes predictions by
*in-context learning* (ICL): a labelled support set and an unlabelled query set are
fed together through a single forward pass, and the model emits predictions for the
query rows without any gradient step. The released checkpoints
(`tabicl-classifier-v2-20260212.ckpt`, `tabicl-regressor-v2-20260212.ckpt`) wrap the
raw PyTorch module `tabicl._model.tabicl.TabICL`
(`external/tabicl/src/tabicl/_model/tabicl.py`), which composes three sequential
stages (assembled at `tabicl.py:229-277`, chained in the forward at `tabicl.py:334-345`):

1. **Column-wise embedding** — `ColEmbedding` (`embedding.py`): a distribution-aware,
   target-aware, *shared* Set Transformer that turns every scalar cell into an
   $E$-dimensional vector while accounting for the statistics of its column.
2. **Row-wise interaction** — `RowInteraction` (`interaction.py`): a per-row
   transformer with learnable CLS tokens and rotary position encoding (RoPE) that
   mixes a row's feature embeddings into a single fixed-width **row embedding**.
3. **Dataset-wise in-context learning** — `ICLearning` (`learning.py`): a transformer
   over the row embeddings of the whole table that performs the actual ICL prediction.

The factorisation column $\rightarrow$ row $\rightarrow$ dataset is what gives TabICL
its symmetry properties (Section 4) and lets it accept tables of arbitrary width $H$,
arbitrary length $T$, and arbitrary class count.

## Notation and tensor shapes

A batch of tables is $X \in \mathbb{R}^{B \times T \times H}$ ($B$ tables, $T$ rows,
$H$ feature columns); the first `train_size` rows carry labels
$y_{\text{train}} \in \mathbb{R}^{B \times \text{train\_size}}$. The pipeline transforms
shapes as

$$
\underbrace{(B,T,H)}_{\text{table}}
\;\xrightarrow{\;\text{ColEmbedding}\;}\;
\underbrace{(B,T,H{+}C,E)}_{\text{per-cell embeddings}}
\;\xrightarrow{\;\text{RowInteraction}\;}\;
\underbrace{(B,T,C{\cdot}E)}_{\text{row embeddings}}
\;\xrightarrow{\;\text{ICLearning}\;}\;
\underbrace{(B,\text{test\_size},\text{out\_dim})}_{\text{predictions}}
$$

where $E$ = `embed_dim`, $C$ = `row_num_cls` (number of CLS tokens), and
`out_dim` = `max_classes` for classification or `num_quantiles` for regression.

## Stage 1 — `ColEmbedding` (distribution-aware, column-wise)

Each column is processed independently and *identically* by one shared network, so the
module sees a column as an unordered **set** of its $T$ cell values.

- **Per-cell projection.** Every scalar cell is linearly lifted to $E$ dimensions by a
  single shared `SkippableLinear(1, embed_dim)` (`embedding.py:152`,
  applied at `:370`). When feature grouping is on, the input dimension is
  `feature_group_size` instead of 1 (Section 3).
- **Distribution-aware encoding.** The $T$ projected cells of a column are passed
  through a `SetTransformer` (`encoders.py:208`) of `col_num_blocks` *induced
  self-attention blocks* (ISAB), each using `col_num_inds` learnable inducing points
  (`embedding.py:154-166`). The inducing points form an $O(T)$ bottleneck that
  summarises the column's empirical distribution; the output therefore encodes each
  cell *relative to its column's statistics* rather than as a raw number.
- **Target awareness.** With `col_target_aware=True` (released default), the label of
  each support row is embedded — `OneHotAndLinear(max_classes, embed_dim)` for
  classification, `Linear(1, embed_dim)` for regression (`embedding.py:168-172`) — and
  **added to the support rows' projected cells before the Set Transformer**
  (`embedding.py:387`). Query rows receive no target. The column embeddings are thus
  conditioned on the support labels.
- **CLS slots reserved.** `reserve_cls_tokens = row_num_cls` extra slots are padded
  onto the feature axis with the sentinel value $-100$ (`embedding.py:467, :484`;
  reserved via `tabicl.py:244`). These placeholders are overwritten by learnable CLS
  tokens in Stage 2, avoiding a later concatenation. Hence the feature axis grows from
  $H$ to $H+C$.

The output is the per-cell embedding tensor $(B, T, H{+}C, E)$. The released model uses
`col_affine=False` (`tabicl.py:152`), so the embedding is the Set Transformer output
directly; the alternative affine mode would instead emit per-column weights/biases
$W,b$ and return $\text{features}\times W + b$ (`embedding.py:412-415`).

## Stage 2 — `RowInteraction` (context-aware, row-wise)

`RowInteraction` (`interaction.py:16`) operates on one row at a time, treating the
$H+C$ token embeddings of that row as a short sequence.

- **Learnable CLS tokens.** $C$ = `row_num_cls` learnable vectors
  `cls_tokens` $\in \mathbb{R}^{C \times E}$ (`interaction.py:103`) are written into the
  $C$ reserved slots (`interaction.py:193-194`, inference `:235-236`).
- **Per-row transformer with RoPE.** The sequence passes through an `Encoder`
  (`interaction.py:88-101`) of `row_num_blocks` standard pre-norm multi-head attention
  blocks, with **rotary position encoding applied to the within-row token axis**
  (`use_rope=True`, base `row_rope_base`).
- **CLS-query final block.** All blocks but the last run full self-attention; the
  **last block uses only the CLS tokens as queries** while keys/values are the full
  $H+C$ sequence (`q = embeddings[..., :num_cls, :]`, `k = v = embeddings`,
  `interaction.py:160-162`). This pools the whole row into the $C$ CLS outputs.
- **Aggregation to a row embedding.** The CLS outputs are layer-normalised
  (`out_ln`, `interaction.py:106, :164`) and **flattened**:

$$
r_i \;=\; \operatorname{concat}\bigl(\text{cls}_1, \dots, \text{cls}_C\bigr)
\;\in\; \mathbb{R}^{C\cdot E},
\qquad \text{(\texttt{interaction.py:166}, } \texttt{flatten(-2)} \text{)}.
$$

The output $(B, T, C{\cdot}E)$ is the table's stack of fixed-width **row embeddings**.
This is the tensor harvested by the embedding-extraction hook (Section on embeddings):
it is produced *before* `icl_predictor` and *before* the ICL stage injects labels, but
note that for support rows it already encodes the target via Stage 1's target-aware
column embedding. With the released config ($E=128$, $C=4$) the row embedding is
$C\cdot E = 512$-dimensional.

## Stage 3 — `ICLearning` (dataset-wise in-context learning)

`ICLearning` (`learning.py:16`) consumes the row embeddings
$R \in \mathbb{R}^{B \times T \times (C\cdot E)}$ and performs the prediction.

- **Working dimension** `d_model = embed_dim * row_num_cls` ($= C\cdot E$,
  set at `tabicl.py:193`).
- **Label injection (second target injection).** Support-row labels are embedded
  (`OneHotAndLinear` / `Linear`, `learning.py:108-111`) and added to the support row
  embeddings: $R[:, :\text{train\_size}]\mathrel{+}= \text{enc}(y_{\text{train}})$
  (`learning.py:268`).
- **In-context transformer.** $R$ passes through an `Encoder` of `icl_num_blocks`
  blocks (`learning.py:93`). Crucially this encoder has **no positional encoding over
  the sample axis** (`use_rope` defaults to `False`), and query rows attend only to the
  first `train_size` (support) positions (`train_size=` masking, `learning.py:270`).
  The context is therefore an unordered set of labelled examples.
- **Decoder.** An MLP head `Linear(d_model, 2·d_model) → GELU → Linear(2·d_model,
  out_dim)` (`learning.py:113`) emits logits (classification) or quantiles
  (regression) for the query rows.
- **Many classes.** When a dataset has more than `max_classes` classes, the column
  stage uses *mixed-radix ensembling* (`embedding.py:389-410`) and the ICL stage uses
  *hierarchical* (tree-structured) classification (`learning.py:_grouping`,
  `_fit_hierarchical`).

## Architecture knobs

All hyper-parameters are constructor arguments of `TabICL` (`tabicl.py:144-191`). The
released defaults and our scaled-down values:

| Knob | Meaning | Released (v2) | Ours (small) |
|---|---|---|---|
| `embed_dim` ($E$) | column/row model width | 128 | 64 |
| `col_num_blocks` | ISAB blocks in ColEmbedding | 3 | 2 |
| `col_nhead` | heads in ColEmbedding | 8 | 4 |
| `col_num_inds` | inducing points (ISAB) | 128 | 64 |
| `col_feature_group` | feature grouping mode | `"same"` | `False` |
| `col_target_aware` | inject labels in col stage | `True` | `True` |
| `row_num_blocks` | blocks in RowInteraction | 3 | 2 |
| `row_nhead` | heads in RowInteraction | 8 | 4 |
| `row_num_cls` ($C$) | CLS tokens / row | 4 | 4 |
| `row_rope_base` | RoPE base (row tokens) | 100000 | 100000 |
| `icl_num_blocks` | blocks in ICLearning | 12 | 4 |
| `icl_nhead` | heads in ICLearning | 8 | 4 |
| `ff_factor` | FFN expansion (all stages) | 2 | 2 |
| `norm_first` | pre-norm transformers | `True` | `True` |
| row embedding dim $C\cdot E$ | | **512** | **256** |

`col_ssmax` / `icl_ssmax` default to `"qassmax-mlp-elementwise"` (a query-aware
*scalable softmax* that rescales attention logits with sequence length, applied in the
first attention layer of each ISAB / in the ICL encoder).

## Parameter budgets

Counts below are exact (built with `tabicl_train/count_params.py`, which mirrors
`SmallTrainer.build_model`; the released figure is the runtime trainable-parameter
count of the loaded checkpoint).

| Model | `embed_dim` | blocks (col/row/icl) | row-emb dim | Trainable params |
|---|---|---|---|---|
| Released v2 (anchor) | 128 | 3 / 3 / 12 | 512 | **27,552,250** |
| Ours — small (`step-3000`, demo) | 64 | 2 / 2 / 4 | 256 | **2,571,882** |
| Sweep — tiny | 32 | 2 / 2 / 3 | 128 | **535,194** |
| Sweep — small (`p2019690`) | 64 | 2 / 2 / 3 | 256 | **2,019,690** |
| Sweep — mid | 96 | 2 / 2 / 6 | 384 | **8,093,914** |
| Sweep — large | 128 | 2 / 2 / 9 | 512 | **20,756,106** |

The ICL transformer dominates the budget at larger widths (it operates at
$d_{\text{model}} = C\cdot E$ with `icl_num_blocks` blocks), which is why the size sweep
mainly scales `embed_dim` and `icl_num_blocks` (Section 5).

## The factorised pipeline at a glance

Figure 1 shows the three stages of one forward pass and the two points where support
labels are injected, together with the dashed *row-embedding hook* reused by the
retrieval system (Section: retrieval table representation).

```{=latex}
\begin{figure}[t]
\centering
\begin{tikzpicture}[
  font=\small, >=stealth, node distance=1.0cm and 1.15cm,
  box/.style={draw, rounded corners, align=center, minimum height=1.25cm, minimum width=2.5cm, fill=blue!5},
  io/.style={draw, align=center, minimum height=1.25cm, minimum width=1.7cm, fill=black!6},
  tap/.style={draw, rounded corners, align=center, minimum height=1.0cm, minimum width=2.5cm, fill=orange!12},
  ann/.style={font=\footnotesize\itshape, text=black!55, align=center}]
  \node[io]            (in)  {Table $X$\\$(T\times H)$\\$+\,y_{\text{train}}$};
  \node[box, right=of in]  (col) {\textbf{ColEmbedding}\\shared Set\\Transformer (ISAB)};
  \node[box, right=of col] (row) {\textbf{RowInteraction}\\per-row Tx\\$+$ RoPE, CLS};
  \node[box, right=of row] (icl) {\textbf{ICLearning}\\in-context\\transformer};
  \node[io, right=of icl]  (out) {Query\\predictions};
  \draw[->] (in)  -- (col);
  \draw[->] (col) -- node[above, font=\footnotesize]{$(T,H{+}C,E)$} (row);
  \draw[->] (row) -- node[above, font=\footnotesize]{$r_i\!\in\!\mathbb{R}^{C\cdot E}$} (icl);
  \draw[->] (icl) -- (out);
  \node[ann, above=0.1cm of col] {$+\,y$ (support)};
  \node[ann, above=0.1cm of icl] {$+\,y$ (support)};
  \node[ann, below=0.12cm of col, text width=2.7cm] {column-equivariant;\\row set-invariant};
  \node[ann, below=0.12cm of row, text width=2.7cm] {RoPE on tokens;\\CLS pooling};
  \node[ann, below=0.12cm of icl, text width=2.7cm] {set over samples\\(no sample PE)};
  \node[tap, above=1.0cm of row] (hook) {row embedding\\($C\cdot E=512$) hook};
  \draw[->, dashed] (row) -- (hook);
\end{tikzpicture}
\caption{TabICLv2's factorised forward pass: column-wise embedding $\rightarrow$ row-wise
interaction $\rightarrow$ dataset-wise in-context learning. Support-row labels are injected
twice (column and ICL stages). The dashed tap marks the row-embedding hook the RAG channel
reuses.}
\label{fig:arch}
\end{figure}
```
