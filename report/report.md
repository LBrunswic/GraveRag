---
title: "TabCL — A Fully-Local Tabular Foundation-Model RAG: Implementation Report"
author: "TabCL Project"
date: "June 2026"
---

# Introduction

TabCL is a fully local, offline-capable system that lets a user **free-text search a corpus
of messy financial/legal spreadsheets** and get back ranked rows with full provenance
(file / sheet / row) and a per-channel score breakdown. It is built around **TabICLv2**
(arXiv:2602.11139, SODA/Inria), an in-context tabular foundation model, used two ways:
(i) we reproduce its headline benchmark claim with the *released* weights, and (ii) we train
our own scaled-down TabICLv2-family models from scratch on synthetic data and serve them as a
method demo. On top of TabICLv2 we build a **hybrid retrieval pipeline** — structured
pre-filters parsed from the query, a dense text-embedding channel, a lexical (BM25) channel,
an optional TabICL row-embedding channel, reciprocal-rank-fusion, and a cross-encoder
reranker — over a **7,492-row** trading-floor corpus (deterministic synthetic workbooks plus a
license-clean SEC EDGAR sample).

This report documents the **implementation**. Section 2 details the TabICLv2
**neural-network architecture**. Sections 3–4 explain **how tables are represented** — both
the in-context tabular encoding fed to the model and the row-embedding extracted for
retrieval — and the **data-symmetry handling** (row-permutation invariance, column-permutation
equivariance, and the positional-encoding choices) that underpins it. Section 5 covers how we
train the small models; Section 6 reports results (benchmark reproduction, zero-shot accuracy
spread on real data, model-size scaling with statistical significance, and the retrieval
ablation); Section 7 describes the hybrid RAG system; and Section 8 gives the honest
limitations of a method demo at a fraction of SOTA scale.

## System stack (for orientation)

Everything runs on one host and is offline after a one-time model warm-up. The text embedder is
`BAAI/bge-m3` (1024-d); the reranker is `BAAI/bge-reranker-v2-m3`; query parsing uses a local
`llama3.2:3b` via Ollama (with a deterministic regex fallback); the vector store is embedded
**LanceDB** (dense vector + native full-text + typed scalar columns + an optional per-row TabICL
vector). Serving is a **FastAPI** app exposing `/search`, `/predict`, and (Phase 2) `/retrieve`
and `/chat`; experiment tracking is **MLflow** on a separate 24 GB compute host. Training, the
size sweep, and the real-data benchmark all run on that compute host; the laptop drives
orchestration and serves the demo.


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


# Representing a Table Row for Retrieval

The retrieval index is **row-level**: the atomic unit returned to a query is a single
spreadsheet row, carrying full provenance (file, sheet, row index, table family). Each
ingested and canonicalized row is materialized into *three* parallel representations that
are stored side-by-side in one LanceDB record:

1. a **typed scalar projection** (currency, instrument, notional, ISO maturity date,
   status, ... ) used for exact structured pre-filters (see Section 7);
2. a **dense text embedding** of a templated serialization of the row — the
   cross-table-comparable global semantic channel;
3. an **optional TabICL row embedding** — a per-table, context-dependent embedding used
   only as a within-table neighbour-expansion signal.

This section describes (2) and (3): the two *vector* views of a row, why both exist, and
how they fundamentally differ. The scalar projection is covered with the filter machinery
in Section 7.

### 3b.1 Text serialization and the dense channel

The dense channel is produced by `rag/embed/text_serializer.py::serialize_record`. Rather
than embedding raw cells, each row is rendered into a compact, self-describing
`key: value` string joined by ` | `. The template is deliberately uniform across all six
families so that the resulting vectors are **comparable across heterogeneous tables**:

```
<table_family> <sheet>. | notional: <amount> <ccy> | maturing <ISO-date> |
  <label>: <value> | ... | <free text appended verbatim>
```

A real serialized term-sheet row looks like:

```
term_sheet TermSheet. | notional: 150,000,000 USD | maturing 2027-01-29 |
  instrument: IRS | float index: SOFR | tenor: 10Y | governing law: New York | ...
```

The construction encodes several design decisions (`serialize_record`, lines 53-90):

- **Family + sheet prefix.** The string leads with `f"{record['table_family']} {record['sheet']}."`
  so the embedding carries coarse table context (a blotter row, a term sheet, an EDGAR
  fact) — this is what lets a single global index route a free-text query toward the right
  kind of table without a separate router model.
- **Amount and currency travel together.** `notional` is formatted with thousands
  separators and immediately followed by its currency code (`"notional: 150,000,000 USD"`),
  so BM25 can match `USD` and the embedder sees the magnitude and denomination as one unit.
  The *authoritative* numeric value lives separately in the `notional` float scalar column —
  the text is for semantics, the scalar is for `> 50M` predicates.
- **ISO dates.** Maturity is emitted as `"maturing 2027-01-29"`; all dates are
  ISO-normalized at ingest, so a `2027` token is lexically matchable and the parallel
  date scalar column supports lexical range filters.
- **Ordered, labelled fields.** A fixed `_FIELD_ORDER` gives a stable, human-readable
  column ordering; large monetary fields (`market_value`, `dv01`, `spread_bps`, `value_num`)
  are comma-formatted; any remaining canonical fields are appended generically.
- **Free text appended verbatim.** `comments`, `desk_commentary`, and `clause_text` are
  appended last, unmodified, so semantic terms (e.g. "novation", "compression") reach the
  dense and lexical channels — these terms exist only in free-text columns and drive the
  free-text query class.

The serialized string is embedded with **bge-m3** (`BAAI/bge-m3`,
`EMB_MODEL_NAME`/`EMB_DIM` in `text_serializer.py`): a multilingual model producing a
**1024-dimensional** vector, **L2-normalized** at encode time (`embed_texts` passes
`normalize_embeddings=True`, so cosine similarity reduces to a dot product). The same model
embeds the query's semantic string at search time, making this the single
**cross-table-comparable global index** — any row's text vector can be meaningfully compared
to any other row's.

### 3b.2 The TabICL row-embedding channel

The second vector view is the optional TabICL channel, implemented in isolation in
`rag/embed/tabicl_adapter.py`. It is the *only* file that touches TabICL internals, and it
is wrapped so that any private-API drift simply disables the channel (returns no
embeddings) without affecting the rest of the system.

For each *physical* table (`table_id = file::sheet`), the adapter:

- builds a per-table feature matrix from the row's numeric and categorical fields
  (`_build_feature_matrix`) and derives a deterministic pseudo-label from a low-cardinality
  categorical, falling back to notional quantile bins (`_build_pseudo_labels`);
- fits a `TabICLClassifier(n_estimators=1, random_state=0)` on that table as its own
  **frozen in-context-learning context** — a single deterministic forward pass, no training
  of weights;
- registers a **forward hook on `clf.model_.row_interactor`** (`_extract_one_table`,
  line 156) and reads the query-segment output of the column-then-row set-transformer stage.
  This is the **CLS aggregation taken *before* the ICL predictor head**, of shape
  `(B, T, C*E)` with `C=4`, `E=128`, i.e. a **512-dimensional** row embedding
  (`TABICL_DIM = 512`);
- L2-normalizes each vector for within-table cosine comparison.

The critical property — documented at the top of `tabicl_adapter.py` and confirmed by the
ablation — is that **these embeddings are NOT cross-table comparable**. TabICL's column
embedder is target-aware and standardizes against the per-table train context, so a vector's
geometry only has meaning *relative to the other rows of the same table*. Every vector is
therefore tagged with its `table_id`, and at query time it is compared **only within the
same table**. The retrieval pipeline uses it strictly as a within-table
"more-like-the-top-hit" neighbour expansion (`pipeline.py::_tabicl_expand`, which constrains
every nearest-neighbour search with `where("table_id = '...' AND has_tabicl = true")`),
never as a global index. This is the structural reason it cannot be the retrieval backbone,
and (Section 7) the empirical reason it is off by default.

### 3b.3 Why two channels, and how they differ

The two vector views answer different questions and are intentionally not interchangeable.
The dense text channel is the *global semantic backbone*: it is what makes a free-text query
find the relevant rows anywhere in the corpus. The TabICL channel is a *local structural
signal*: given a row already known to be relevant, it can surface structurally-similar rows
*in the same table*. Their properties contrast sharply:

| property | dense text (bge-m3) | TabICL row embedding |
|---|---|---|
| source | serialized `key: value` string | `row_interactor` CLS hook (pre-predictor) |
| dimension | 1024 | 512 |
| normalization | L2 (cosine) | L2 (cosine, within-table only) |
| comparability | **cross-table / global** | **per-table only** (context-dependent) |
| built from | text semantics + free text | numeric + categorical feature matrix |
| role in retrieval | core global channel | optional within-table neighbour expansion |
| default state | always on | **off** (ablation toggle) |

Keeping the channels separate, rather than concatenating them, is deliberate: a 512-d vector
whose coordinates are only meaningful per-table cannot be fused into a global nearest-neighbour
index without corrupting it. By storing TabICL as its own column with a `has_tabicl` flag and
only ever searching it under a `table_id` predicate, the system preserves the dense channel's
global comparability while still being able to A/B-measure whether the structural signal adds
anything. Section 7 reports that, on this corpus, it does not — so the production path runs on
the dense text channel plus structured filters alone.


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


# Training the Small Models

Full TabICLv2 pretraining is out of scope: the published recipe costs roughly
24.5 H100-80GB-GPU-days (a $\sim$ 500K + $\sim$ 40K + $\sim$ 10K dataset curriculum over
three stages with the Muon optimizer), and the v2 synthetic prior and training protocol
are **not released**. What *is* public is (a) the v2 architecture class
`tabicl._model.tabicl.TabICL`, and (b) the **v1** pretraining loop and `mix_scm`
synthetic prior shipped inside the same package. Our "train our own" line therefore
reuses the v1 trainer on the v2 architecture to produce explicitly scaled-down *method
demos* — useful for the size-scaling study (Section 5.3) but weaker than, and not a
substitute for, the released weights. Published benchmark numbers are reproduced with the
*released* checkpoints, never with these models.

Code: `tabicl_train/train_small.py` (runner + `SmallTrainer`), `tabicl_train/config.md`
(exact recipe), `tabicl_train/count_params.py`, `tabicl_train/sweep_sizes.sh`.

## 5.1 Reusing the v1 `mix_scm` trainer on the v2 architecture

`train_small.py` drives the shipped trainer **in-process**: it instantiates a
`SmallTrainer` (a subclass of `tabicl.train._run.Trainer`) that pairs the v1
`PriorDataset` with `prior_type=mix_scm` (a structural-causal-model synthetic generator)
and feeds batches to the v2 `TabICL` module. The prior is generated on-the-fly on CPU;
with `DataLoader(num_workers=1, prefetch_factor=4)` the generation overlaps the GPU step,
so for the $\sim$ 2.5M model the GPU forward/backward dominates wall-clock (for the tiny
0.5M model the CPU prior becomes the per-step bottleneck instead — see Section 5.3). Key
recipe values (full list in `tabicl_train/config.md`):

| Group | Setting |
|---|---|
| Prior | `mix_scm`, on-the-fly, `min_features 2`, `max_features 50`, `max_classes 10`, `max_seq_len 1024`, train fraction $0.1–0.9$ |
| Optimisation | `lr 1e-4`, `cosine_warmup` (warmup $0.1$), `gradient_clipping 1.0`, fp16 + AMP |
| Batching | `batch_size 32`, `micro_batch_size 2` |
| Budget | `max_steps 3000` ($\approx$ 2 h on the RTX 4090 Laptop, $\approx$ 3.7 GB VRAM) |
| Seeds | `np_seed 42`, `torch_seed 42` |

The checkpoint stores the full resolved `config` plus the model `state_dict`, so the
ckpt$\rightarrow$sklearn bridge (`serve/tabicl_predict.py`) can rebuild the exact
architecture and load it as a `TabICLClassifier(model_path=...)`.

**Honest caveat on the prior.** Keeping `mix_scm` is deliberate — it lets us reuse the
turnkey loop, the ckpt$\rightarrow$sklearn bridge, and MLflow, and makes model size the
only varied axis. But the TabICLv2 paper reports that the v1 prior *fails* the v2
architecture *at full scale* (validation loss degrades; the new v2 prior is the single
largest ablation effect). So the gap from our trained curve to the released anchor
conflates **size + steps + prior + data + scale**, not size alone. (See
`experts/tabicl/entries/nanoprior-vs-mixscm-small-scale--2026-06-23.md`.)

## 5.2 The `col_feature_group=False` fix

Out of the box, `python -m tabicl.train` with `tabicl==2.1.1` **fails on training step 1**:

```
AssertionError: d is not supported when feature grouping is enabled.
```

Root cause: the v1 `Trainer.build_model` does not expose `col_feature_group`, so the v2
`TabICL` inherits its default `"same"` (feature grouping ON). The v1 loop, however,
passes `d` — the per-table feature counts that let one batch mix tables of different
widths — and `ColEmbedding._train_forward` asserts `d is None` whenever grouping is
enabled (`external/tabicl/src/tabicl/_model/embedding.py:457`). Grouping and the
variable-width `d` path are mutually exclusive.

`SmallTrainer.build_model` (`tabicl_train/train_small.py:173-191`) mirrors the parent
exactly but injects `col_feature_group=False` into `model_config`, restoring the v1-style
variable-feature path: `in_linear` becomes `Linear(1, embed_dim)` and the per-table `d`
mask is honoured. The value is written into the checkpoint `config`, so
`TabICLClassifier(model_path=...)` rebuilds the matching (grouping-off) architecture
automatically. This is the one architectural difference from the released weights, which
use `"same"` grouping; our `count_params.py` confirms a released-shape, grouping-off
build still totals $\approx$ 27.55M, matching the $\sim$ 27.6M anchor.

## 5.3 The size sweep and the fixed-budget caveat

The size-scaling study (Section S9) trains four models that vary **only** the
architecture knobs (`embed_dim`, `*_num_blocks`, `*_nhead`) and hold **everything else
identical** to the standard small-model `config.md` recipe — same `mix_scm` prior, `max_steps 3000`,
`batch_size 32`, `micro_batch_size 2`, `max_seq_len 1024`, `max_classes 10`,
`lr 1e-4` cosine-warmup, seed 42, `col_feature_group=False`. The exact configs and
param counts live in `tabicl_train/sweep_sizes.sh`; counts are verified with
`count_params.py` (which mirrors `SmallTrainer.build_model`):

| Tag | `embed_dim` | col/row/icl blocks | row-emb dim | Params |
|---|---|---|---|---|
| tiny | 32 | 2 / 2 / 3 | 128 | 535,194 |
| small (`p2019690`) | 64 | 2 / 2 / 3 | 256 | 2,019,690 |
| mid | 96 | 2 / 2 / 6 | 384 | 8,093,914 |
| large | 128 | 2 / 2 / 9 | 512 | 20,756,106 |
| released (no training) | 128 | 3 / 3 / 12 | 512 | 27,552,250 |

**Compute is matched on steps, not FLOPs.** Every model gets exactly 3000 steps of the
same prior. Because per-step time is dominated by the CPU `mix_scm` generation at small
sizes, wall-clock is nearly size-insensitive (only VRAM grows: smoke peaks 1775 / 3229 /
4619 MiB on a 24 GB card), so all four models genuinely saw the *same* step/prior budget.
This matches compute on **steps, not FLOPs** — a caveat for reading the curve as a scaling
law — but within this fixed budget accuracy still rises **monotonically** with size.

Evaluated through the shared S8 36-dataset OpenML-CC18 harness (same seeds, same
`n_estimators=8`, same support/query splits; `weights_unchanged=True` asserted on all
540 runs), the held-out suite means are:

| Model | Params | Suite mean (ROC-AUC / bal-acc) | Mean min per-class recall |
|---|---|---|---|
| tiny | 0.535M | 0.473 | 0.100 |
| small | 2.02M | 0.552 | 0.166 |
| mid | 8.09M | 0.592 | 0.301 |
| large | 20.76M | 0.686 | 0.317 |
| released | 27.55M | 0.869 | 0.665 |

Accuracy **does** scale with model size at this toy scale and the effect is far above
seed noise (paired tiny$\rightarrow$large $+0.213 \approx 7\times$ SE, larger model wins
on 35/36 datasets; across-seed noise floor $\approx 0.013$). The curve is **strictly
monotone increasing** (0.473 $\rightarrow$ 0.552 $\rightarrow$ 0.592 $\rightarrow$ 0.686;
step diffs $+0.079 / +0.040 / +0.094$): every larger model beats the next-smaller one. An
earlier version of this sweep showed an apparent 8.09M dip, but that was traced to a single
**off-recipe checkpoint** — the old 2.57M point used `step-3000.ckpt`, trained by a different
pipeline than the rest of the sweep; replacing it with the on-recipe 2.02M sibling
(`p2019690`) removes the dip and the curve is monotone. Minority-class recall improves
monotonically too (0.100 $\rightarrow$ 0.317). The best trained model sits $0.183$ below the
released anchor, which (per Section 5.1) is a reference ceiling conflating size, steps, the v2
prior, and data scale — **not** the endpoint of the trained curve. Whether matching compute on
FLOPs (scaling steps with size) would steepen the curve, and whether the v2 nanoprior would
close the remaining gap at toy scale, both require new training runs.


# Results

This section reports four studies, each with a fixed, pre-declared protocol and a
paired significance backbone. We first define the metrics and statistical tests
used throughout, then present (a) a reproduction of the released TabICLv2 headline
claim, (b) a test-only zero-shot accuracy-spread benchmark, (c) a model-size
scaling study, and (d) a retrieval ablation for the RAG pipeline. Every number
below is taken verbatim from the result artifacts cited inline; nothing is
re-estimated in prose.

## Metrics and statistical methods

**Classification quality.** We report task-appropriate primary metrics rather than
raw accuracy, which is misleading under class imbalance:

- **Balanced accuracy (macro-recall)** for multiclass tasks:
  $\mathrm{bacc} = \frac{1}{C}\sum_{c=1}^{C}\mathrm{recall}_c$, the unweighted mean
  of per-class recalls over $C$ classes. Chance level is $1/C$.
- **ROC-AUC** for binary tasks: the rank-based area under the ROC curve, chance
  level $0.5$. ROC-AUC is threshold-free but is *rank-only* and **not** a proper
  scoring rule.
- **Adjusted balanced accuracy** for any aggregate that mixes binary and multiclass
  tasks, which otherwise have different chance baselines:
  $$\mathrm{adj\text{-}bacc} = \frac{\mathrm{bacc} - 1/C}{1 - 1/C},$$
  rescaling so that $0 =$ chance and $1 =$ perfect for every task regardless of
  $C$. We use this as the only legitimate cross-task scalar.
- **Per-class / minority-class recall** is reported alongside every headline,
  because a strong macro average can still hide a collapsed minority class.

Binary and multiclass scores are **never averaged directly**; where a single
spread number is shown for continuity we flag the scale mismatch and provide the
de-mixed split. **Log-loss / Brier are not reported**: the harness stored
`roc_auc`, `balanced_accuracy`, and per-class recall but **no predicted
probabilities**, so a proper scoring rule cannot be computed retroactively
(`tabicl_repro/results/significance_stats.json`, key `S8_log_loss`).

**Retrieval quality.** For the RAG ablation we report **precision@$k$** (fraction
of the top-$k$ that are relevant), **nDCG@$k$** (rank-discounted gain normalised by
the ideal ordering), and **MRR** (mean reciprocal rank of the first relevant hit).
Recall@$k$ is reported but de-emphasised because many queries have
$|\mathrm{GT}| \gg k$, capping recall@10 at $k/|\mathrm{GT}|$ by construction
(`eval/results/metrics.md`).

**Significance.** Two models are compared with the **Wilcoxon signed-rank test**
over per-dataset (or per-query) paired scores. For $k \geq 3$ models we run the
**Friedman** omnibus test, then make pairwise claims with **Wilcoxon tests under
Holm step-down correction** (more powerful and pool-independent than a Nemenyi
mean-ranks post-hoc; a critical-difference diagram is shown as a visual summary
only). All confidence intervals are **percentile bootstrap** (paired bootstrap for
A/B deltas), $B = 10{,}000$ resamples, RNG seed 0, $\alpha = 0.05$
(`significance_stats.json`, `_meta`). With our small dataset counts these
non-parametric tests have limited power, so we caveat tiny-scale trends explicitly
and never claim significance the sample size cannot support.

## (a) Benchmark reproduction: released TabICLv2

We first confirm the *direction* of the TabICLv2 headline claim — that the released
weights, used **with no per-dataset tuning**, top strong tabular baselines on
average rank. This is a deliberately cheap **subset** run (8 OpenML datasets
subsampled to $\leq 6000$ rows, single seeded split, 48 s wall-clock on one
RTX 4090 Laptop GPU), not the full TabArena/TALENT benchmark
(`tabicl_repro/results/results.md`).

| Model | Average rank | Wins (rank-1 datasets) |
|---|---|---|
| **TabICLv2 (released)** | **1.125** | **7 / 8** |
| RandomForest | 2.250 | 1 / 8 |
| HistGradientBoosting | 2.625 | 0 / 8 |

Out of the box, TabICLv2 achieved the best average rank (**1.125**), winning 7 of 8
datasets — all 4 regression tasks (R$^2$ on `cpu_act`, `houses`, `wine_quality`,
`abalone`) and 3 of 4 classification tasks, losing only `credit-g` to RandomForest.
This reproduces the qualitative claim of arXiv 2602.11139. The result is
**directional only**: baselines are sklearn defaults (a weaker bar than the paper's
tuned AutoGluon/RealTabPFN ensembles), with a single split per dataset and no CV
(`results.md`, caveats).

## (b) Zero-shot accuracy spread (36 OpenML-CC18 datasets)

This is the core honesty benchmark: a **test-only, zero-shot, no-finetune**
evaluation over 36 license-documented OpenML-CC18 datasets spanning 2–26 classes
and class imbalance 1.0–18.6:1, seeds $[0,1,2]$, 216 runs. Every run asserts the
model weights are byte-identical before and after fit+predict (`weights_unchanged`
$=$ True on all runs — zero gradient updates), so this measures pure in-context
inference (`tabicl_repro/results/spread_benchmark.md`). We compare the **released**
weights ($\approx$ 27.55M params) against our from-scratch **step-3000** demo model
($\approx$ 2.57M).

| Model | $n$ | mean | std | min | median | IQR | max | mean min-class recall |
|---|---|---|---|---|---|---|---|---|
| released | 36 | **0.869** | 0.164 | 0.224 | 0.910 | 0.139 | 0.999 | 0.665 |
| step-3000 | 36 | **0.626** | 0.242 | 0.192 | 0.685 | 0.442 | 0.983 | 0.256 |

We report the *distribution*, not just the mean: the released model is both higher
and far tighter (IQR 0.139 vs 0.442). The worst dataset for both is
`analcatdata_dmft` (released 0.224, step-3000 0.192). Paired over the 36
seed-averaged per-dataset scores, the released model beats step-3000 by
$\Delta = +0.242$, paired-bootstrap 95% CI $[+0.168, +0.322]$, **Wilcoxon
$p = 5.8\times10^{-11}$**, win/tie/loss $= 35/0/1$
(`significance_stats.json`, `S8_overall_primary`).

**De-mixed — the gap is almost entirely multiclass.** The "primary" mean above
mixes ROC-AUC (binary, chance 0.5) with balanced accuracy (multiclass, chance
$1/C$). Splitting by task type tells the real story:

| Task slice | $n$ | metric (chance) | released | step-3000 | paired $\Delta$ (95% CI) | Wilcoxon $p$ | W/T/L |
|---|---|---|---|---|---|---|---|
| binary | 17 | ROC-AUC (0.5) | 0.895 [0.855, 0.932] | 0.848 [0.808, 0.890] | **+0.047** [+0.032, +0.064] | $3.1\times10^{-5}$ | 16/0/1 |
| multiclass | 19 | bal-acc ($1/C$) | 0.845 [0.744, 0.929] | 0.428 [0.365, 0.495] | **+0.417** [+0.325, +0.507] | $3.8\times10^{-6}$ | 19/0/0 |

On binary AUC the under-trained model is only $-0.047$ behind — already a strong
ranker. On multiclass it **collapses to balanced accuracy 0.428** (barely above
chance on the many-class sets) against released 0.845, a $+0.417$ gap that is
significant on all 19/19 datasets. The single 0.626 spread mean hides a competent
binary ranker bolted to a multiclass collapse
(`significance_stats.json`, `S8_demixed`).

The chance-corrected cross-task aggregate (**adjusted balanced accuracy**)
confirms this without the scale mismatch: released $0.681$ $[0.581, 0.775]$ vs
step-3000 $0.350$ $[0.280, 0.423]$, paired $\Delta = +0.331$ $[+0.248, +0.419]$,
$p = 9.6\times10^{-10}$ (`S8_adjusted_balanced_acc_all_tasks`).

**Minority collapse has two distinct drivers** (Spearman, 36 datasets, reported as
separate, observational correlations because imbalance and $C$ are themselves
confounded in this suite):

| Model | $\rho$(imbalance, min-recall) | $\rho$(#classes, min-recall) |
|---|---|---|
| released | $-0.42$, $p=0.011$ | $+0.35$, $p=0.036$ |
| step-3000 | $+0.01$, $p=0.95$ | $-0.75$, $p<10^{-4}$ |

The released model's minority recall tracks **class imbalance**; the under-trained
step-3000 model instead abandons minority classes as the task becomes more
**multiclass** ($\rho = -0.75$) — exactly mirroring the multiclass balanced-accuracy
collapse above (`significance_stats.json`, `S8_minority_collapse_spearman`).

![Zero-shot accuracy spread across 36 OpenML-CC18 datasets: per-dataset distribution and minority-class recall for the released weights vs the step-3000 demo model.](figures/spread_benchmark.png)

## (c) Model-size scaling

Holding prior, step budget, suite, context, and seeds fixed and varying **only the
trainable parameter count**, we sweep four from-scratch models through the same
Sprint-8 test-only harness (36 datasets, seeds $[0,1,2]$, 540 runs), plus the
released anchor (`tabicl_repro/results/size_scaling.md`).

| Model | kind | params | mean primary | std | IQR | mean min-class recall |
|---|---|---|---|---|---|---|
| p535194 | trained | 535,194 | 0.473 | 0.282 | 0.551 | 0.100 |
| p2019690 | trained | 2,019,690 | 0.552 | 0.276 | 0.555 | 0.166 |
| p8093914 | trained | 8,093,914 | 0.592 | 0.251 | 0.436 | 0.301 |
| p20756106 | trained | 20,756,106 | 0.686 | 0.207 | 0.335 | 0.317 |
| released | anchor | 27,552,250 | 0.869 | 0.164 | 0.139 | 0.665 |

**Accuracy scales with size.** The paired smallest$\rightarrow$largest gain (same 36
datasets, $0.54$M $\rightarrow$ $20.76$M) is $+0.213$ (SE $0.030$, $\approx 7.0\times$
SE), with the larger model winning on **35/36** datasets (one tie). The across-seed
noise floor is only $0.013$, so the effect is far above seed noise. The **Friedman**
omnibus over the four trained sizes rejects equality decisively:
$\chi^2(3) = 70.6$, $p = 3.1\times10^{-15}$. Average ranks are **monotone in size** —
$20.76$M $1.31 <$ $8.09$M $2.17 <$ $2.02$M $2.75 <$ $0.54$M $3.78$
(`significance_stats.json`, `S9`).

All six pairwise Wilcoxon-Holm comparisons are significant ($\alpha = 0.05$):

| Pair (A vs B) | $\Delta$ (A $-$ B) | 95% CI | W/T/L | $p_{\mathrm{Holm}}$ | Verdict |
|---|---|---|---|---|---|
| 0.54M vs 2.02M | $-0.079$ | $[-0.110, -0.051]$ | 3/0/33 | $<10^{-4}$ | 2.02M $\gg$ 0.54M |
| 0.54M vs 8.09M | $-0.119$ | $[-0.165, -0.075]$ | 4/1/31 | $<10^{-4}$ | 8.09M $\gg$ 0.54M |
| 0.54M vs 20.76M | $-0.213$ | $[-0.272, -0.157]$ | 0/1/35 | $<10^{-4}$ | 20.76M $\gg$ 0.54M |
| 2.02M vs 8.09M | $-0.040$ | $[-0.069, -0.009]$ | 9/0/27 | $<10^{-3}$ | **8.09M $>$ 2.02M (monotone, no dip)** |
| 2.02M vs 20.76M | $-0.134$ | $[-0.181, -0.088]$ | 3/0/33 | $<10^{-4}$ | 20.76M $\gg$ 2.02M |
| 8.09M vs 20.76M | $-0.094$ | $[-0.135, -0.055]$ | 7/1/28 | $<10^{-3}$ | 20.76M $>$ 8.09M |

**The curve is strictly monotone in size; the earlier "8.09M dip" was an off-recipe
artefact.** Every one of the six pairs is significant under Wilcoxon-Holm and **each
larger model beats each smaller one** — including the middle pair, where 8.09M now beats
2.02M ($-0.040$, 27/9 wins, $p_{\mathrm{Holm}} < 10^{-3}$). The previously reported dip
came from a single **off-recipe checkpoint**: the old 2.57M curve point (`step-3000`) was
trained by a different pipeline than the rest of the sweep; replacing it with the
on-recipe 2.02M sibling (`p2019690`) removes the apparent non-monotonicity (the size
signal is carried by the multiclass tasks, where balanced accuracy scales
$0.228 \to 0.323 \to 0.400 \to 0.538$; the lone $-0.002$ binary-AUC wobble at 8.09M is
inside the $0.013$ seed-noise floor). Reassuringly, **minimum per-class recall also rises
monotonically with size** ($0.100 \to 0.166 \to 0.301 \to 0.317$): bigger models recover
the minority classes the small ones abandon. The best trained model (20.76M, 0.686) still
trails the released anchor (0.869) by $0.183$, but that gap conflates size with steps,
the v2 nanoprior, and data — it is **not** size alone.

The unpaired across-dataset bootstrap CIs ($\pm0.07–0.09$) overlap between
adjacent sizes because the suite spans easy and hard datasets; the size signal is
visible only in the **paired** tests. This is a paired-*consistency* result, **not**
a fittable scaling exponent.

![Zero-shot accuracy vs trainable parameters (log-x), released anchor shown as a separate marker at a different compute budget.](figures/size_scaling.png)

![Critical-difference diagram (Nemenyi CD = 0.782) for the four trained sizes; average ranks are monotone in size (20.76M 1.31 < 8.09M 2.17 < 2.02M 2.75 < 0.54M 3.78). The Nemenyi bar (low power) ties only the two middle sizes (2.02M and 8.09M); the Wilcoxon-Holm tests above separate all six pairs.](figures/cd_diagram_size_scaling.png)

## (d) RAG retrieval ablation

We ablate the retrieval pipeline over **30 diverse labelled queries** with
deterministic, regex-derived programmatic ground truth, parsed once and reused so
configs differ *only* in the retrieval channel/fusion (`eval/results/metrics.md`).

| config | P@5 | P@10 | MRR@10 | nDCG@5 | nDCG@10 | hit@10 | lat (s) |
|---|---|---|---|---|---|---|---|
| i_fts (FTS/BM25, filters on) | 0.947 | 0.923 | 0.944 | 0.948 | 0.955 | 0.967 | 0.024 |
| ii_dense (bge-m3, filters on) | 0.907 | 0.870 | 0.911 | 0.911 | 0.907 | 0.933 | 0.024 |
| iii_hybrid (dense+FTS RRF) | 0.920 | 0.893 | 0.939 | 0.929 | 0.931 | 0.967 | 0.027 |
| iv_hybrid_tabicl (+TabICL channel) | 0.920 | 0.860 | 0.933 | 0.929 | 0.908 | 0.933 | 0.093 |
| s_hybrid_nofilter (filters OFF) | 0.473 | 0.473 | 0.543 | 0.483 | 0.481 | 0.700 | 0.031 |

**The TabICL row-embedding channel washes out.** Adding it on top of the hybrid
baseline (iv $-$ iii) changes nothing at the top and slightly hurts deeper:
P@5 $+0.000$, **P@10 $-0.033$**, MRR@10 $-0.006$, nDCG@5 $+0.000$, nDCG@10
$-0.023$. It reshuffles every result (mean top-10 overlap 6.5/10, list changed on
30/30 queries) yet the aggregate barely moves, lowers P@10 on 6 queries and raises
it on none, and costs $\approx 3.4\times$ latency (27 ms $\to$ 93 ms). Paired-bootstrap
over the 30 queries puts every iv $-$ iii CI across zero (e.g. P@10 $[-0.05, +0.007]$)
and no sign test is significant (min $p = 0.22$), so we report **no detectable
TabICL lift** (`significance_stats.json`, `S5_tabicl_channel_iv_vs_iii`).

**Structured pre-filters are the dominant precision lever.** Turning them off
(`s_hybrid_nofilter`) collapses P@5 from 0.920 to 0.473 and hit@10 from 0.967 to
0.700. The two core channels — structured pre-filters plus the dense/FTS hybrid —
carry essentially all the retrieval quality; the cross-table TabICL fusion channel
is kept **off by default** and retained as an ablation-only toggle.


# The Hybrid Retrieval System

The retrieval system turns a folder of heterogeneous spreadsheets into a single searchable
index and answers a free-text query with the most relevant rows plus full provenance. It is
a hybrid of three retrieval signals — exact **structured pre-filters**, a **dense text**
channel, and a **lexical (BM25) FTS** channel — fused by Reciprocal Rank Fusion and
optionally refined by a cross-encoder. This section describes the index, the query path, the
fusion and rerank stages, and the evaluation that locked the system's two defining design
decisions: structured pre-filters are the dominant precision lever, and the TabICL channel
washes out and is off by default.

### 7.1 The index

The corpus is ingested, canonicalized, serialized, and embedded by `rag/build_index.py` into
a single LanceDB table (`rows`). On the current build (`rag/index/tabcl_lancedb/build_stats.json`):

- **7,492 rows** from **24 files / 36 physical tables**, deduplicated across families:
  `edgar_facts` 2426, `blotter` 2340, `positions` 1980, `term_sheet` 364, `instrument` 170,
  `edgar_submissions` 150, `counterparty` 62.
- One LanceDB record per row holds, together: the 1024-d **dense `vector`** (bge-m3), the
  **`text`** serialization, **typed scalar columns** (string/float/ISO-date/int — see
  `rag/ontology.py`), the 512-d **`tabicl_vector`** + `has_tabicl` flag, and provenance
  (`row_uid`, `file`, `sheet`, `row_index`, `table_family`, `table_id`).
- Three index types coexist (`build_index.py`, lines 159-174): a vector ANN index
  (`IVF_PQ(cosine)`) on `vector`; a **native Lance FTS** index on `text`
  (`create_fts_index(use_tantivy=False)`, which supports pre-filtering); and **11 scalar
  indexes** (`O.SCALAR_INDEX_COLS`: currency, instrument, status, book, governing_law,
  table_family, table_id, notional, maturity_date, maturity_year, isin). `tbl.optimize()`
  finalizes the writes.

Build time on an uncontended RTX 4090 was 147 s, dominated by bge-m3 embedding (135 s);
the index is ~98 MB on disk (including TabICL vectors). At this scale, vector scans are
sub-10 ms, so retrieval cost is dominated by the models, not the search.

### 7.2 Query parsing: regex-first, Ollama soft fallback

A free-text query is parsed into `{filters, semantic_string}` by `rag/query/parser.py`. The
parser is **regex-first**:

- A deterministic **regex/heuristic pass** (`_regex_pass`) owns every precision-critical
  field — currency, instrument kind (phrase map, e.g. "interest-rate swap" → `IRS`),
  notional threshold ("over 50M" → `notional > 5e7`), maturity year, **tenor** ("10Y" /
  "10-year" → `tenor = '10Y'`, via `_TENOR_RE`), float index (SOFR/SONIA/EURIBOR/€STR/...),
  governing law, status, and explicit identifiers (ISIN/CUSIP). These are authoritative;
  embeddings are unreliable on exactly this class of constraint.
- A local **Ollama `llama3.2:3b`** call is invoked **only as a fallback** — when the regex
  pass found *nothing* (a thin, purely-semantic query). It may add only low-priority **soft
  categoricals** (pinned to `priority 0`) and a cleaned semantic string; it is forbidden
  from emitting precision-critical fields (`_normalize_llm_filter`). This removes the
  earlier failure mode where the 3B model inferred `book=RATES` for "rate swaps" and silently
  excluded term sheets (which have a null `book`), and it eliminates the ~7-14 s LLM latency
  on the majority of queries that carry an explicit currency/instrument/threshold.

If Ollama is unavailable, the regex pass alone yields a usable structured query (graceful
degradation).

### 7.3 Structured pre-filters (soft)

Parsed filters become SQL predicates over the typed scalar columns and are applied as hard
`.where(pred, prefilter=True)` clauses on the LanceDB search (`pipeline.py::_filter_clause`,
`_channel_search`). Pre-filtering — narrowing *before* vector/FTS scoring — is what makes the
returned rows actually satisfy the structured intent (a USD IRS maturing 2027 with notional
> 50M), and it is the system's main precision lever.

Filters are made **soft** by progressive relaxation (`_apply_soft_filters`, lines 128-145):
clauses are sorted by `priority` (instrument > currency/float_index > year/tenor > notional >
governing_law > status), the full conjunction is tried first, and if it returns no rows the
**lowest-priority clause is dropped** and the search retried, until a non-empty result is
found or no clauses remain. So "EUR fixed bonds > 10M under English law", when no such row
exists, drops `governing_law` and returns the best EUR fixed-bond > 10M rows rather than
nothing.

### 7.4 Channels and RRF fusion

The two core text channels run inside a single LanceDB hybrid call
(`_channel_search(mode="hybrid")`): dense bge-m3 cosine search over `vector` and native FTS
over `text`, fused by the built-in `RRFReranker(K=60)`. The (optional) TabICL channel is a
separate within-table neighbour expansion (`_tabicl_expand`) fused by the repo's own
`_rrf_fuse`. All fusion is **Reciprocal Rank Fusion**:

$$\mathrm{score}(d) \;=\; \sum_{c}\frac{w_c}{K + \mathrm{rank}_c(d)},\qquad K = 60,$$

where $c$ ranges over the active channels and $\mathrm{rank}_c(d)$ is the 1-based rank of
document $d$ in channel $c$. The current build uses **unweighted** fusion ($w_c = 1$); a
weighted dense-vs-FTS sweep is identified as future work but unmeasured. RRF is rank-based,
so it fuses BM25 scores and cosine similarities without score normalization, and a document
missing from a channel simply contributes nothing from that channel.

### 7.5 Reranking and output

The fused candidate union (pool size `candidate_k = 50`) is optionally reranked by a local
**cross-encoder, `BAAI/bge-reranker-v2-m3`** (`pipeline.py::reranker`, `RERANKER_MODEL`),
which scores each `(query, row-text)` pair directly and reorders the head; any non-reranked
tail keeps fused order. The top-$k$ rows are returned with provenance (file / sheet /
row_index / table_family / table_id), the serialized text, reconstructed typed `fields`, and
a **per-channel score breakdown** (`hybrid_rrf`, `tabicl_sim`, `fused_rrf`, `cross`) for
auditability (lines 245-264). The public surface is
`rag.search(query, k, use_tabicl=..., use_reranker=..., retrieval_mode=..., apply_filters=...)`.

Retrieval core latency (warm, parse reused) is ~25-30 ms for the hybrid text path; the
cross-encoder rerank adds roughly 1.3 s (5 candidates) to 6.9 s (50 candidates) and is the
main end-to-end cost when enabled.

### 7.6 Evaluation and the locked ablation findings

The system is evaluated on a **30-query labelled set** (`eval/queries.py`) whose ground truth
is derived **programmatically** from the canonicalized corpus — each query carries a
`predicate(fields, family)` over the same normalization the index is built from, so the
predicate *is* the documented intent (no hand-picked row ids). The set spans instrument /
currency / maturity-year / notional-threshold / float-index / governing-law / status /
counterparty / tenor / free-text dimensions, with a deliberate small-to-large $|GT|$ mix
($|GT|$ from 4 to 274). All configs reuse a single regex-only parse and differ *only* in the
retrieval channel / fusion (`eval/run_eval.py`); the reported run is **rerank-off** (the
cross-encoder A/B is wired but deferred to node1 for thermal safety on the laptop). Results
are in `eval/results/metrics.{md,json}`; $k = 10$, candidate pool 50.

**Aggregate (mean over 30 queries, $k = 10$):**

| config | P@5 | P@10 | MRR@10 | nDCG@10 | lat (s) |
|---|---|---|---|---|---|
| i_fts (BM25 + filters) | 0.947 | 0.923 | 0.944 | 0.955 | 0.024 |
| ii_dense (bge-m3 + filters) | 0.907 | 0.870 | 0.911 | 0.907 | 0.024 |
| iii_hybrid (dense+FTS, RRF, filters) | 0.920 | 0.893 | 0.939 | 0.931 | 0.027 |
| iv_hybrid_tabicl (iii + TabICL) | 0.920 | 0.860 | 0.933 | 0.908 | 0.093 |
| s_hybrid_nofilter (filters OFF) | 0.473 | 0.473 | 0.543 | 0.481 | 0.031 |

Recall@k is small by construction (many queries have $|GT| \gg k$) and is reported in
`metrics.md` but is not the primary signal; precision@k, MRR and nDCG are.

**Finding 1 — structured pre-filters are the dominant precision lever.** Turning the
pre-filters off (`s_hybrid_nofilter`, a pure-semantic baseline) **collapses precision@5 from
0.920 to 0.473** (P@10 0.893 → 0.473; nDCG@10 0.931 → 0.481). No embedding or fusion choice
comes close to this effect: precision on this corpus comes from applying the parsed query's
exact metadata predicates, exactly as the architecture intended. Note also that on this
lexically-rich serialization, BM25-plus-filters (`i_fts`) marginally *edges* the full hybrid;
dense only helps on free-text queries (e.g. q18 "novation": FTS 1.0 / dense 0.0 / hybrid 0.5),
which is why the hybrid is retained.

**Finding 2 — the TabICL channel washes out and is OFF by default.** Adding the within-table
TabICL neighbour-expansion channel (`iv − iii`) is **slightly negative**: **P@10 −0.033**,
P@5 +0.000, MRR@10 −0.006, nDCG@10 −0.023. It **reshuffles every result** (mean top-10
overlap 6.5/10; the top-10 changed on 30/30 queries) yet the aggregate barely moves; it
*lowers* P@10 on 6 queries (mostly free-text / counterparty — q11, q18, q20, q21, q25, q29,
where a precise dense hit is diluted by same-table neighbours) and *raises* it on none, while
costing **~3.4× retrieval latency** (27 ms → 93 ms). This matches the structural caveat from
Section 3b and arXiv 2511.14276: TabICL vectors are context-dependent and not cross-table
comparable, so down-weighting the channel only slides `iv` back toward `iii`, i.e. the optimal
RRF fusion weight is effectively **0**. **Conclusion (locked): keep TabICL off by default
(`use_tabicl=False`), retained only as an ablation toggle.** Revisiting it would require a
different objective (within-table *re-ranking*, not cross-table fusion).

**Tenor fix (q12/q24).** The two tenor queries were previously hard failures (P@10 = 0):
"10Y" / "30Y" were serialized but not parsed, and do not match "10-year" lexically. Adding a
tenor pattern to the regex parser (`_TENOR_RE`, canonicalizing to `<n>Y` to equal the stored
`tenor` scalar) fixed both: in the current run **q12 (10Y IRS) reaches P@10 = 1.000** and
**q24 (30Y, $|GT|$ = 5) reaches P@10 = 0.500 with all 5 ground-truth rows recovered** (its
P@10 is capped at 0.5 because only 5 relevant rows exist for $k = 10$). The remaining
free-text weak spot is **q30 ("unwound")**, still P@10 = 0 due to a stem/vocabulary mismatch
("unwound" in the query vs "unwind" in the data) — a candidate target for the deferred
cross-encoder rerank A/B.


# The Chatbot and RAG-Fetch APIs

Phase 2 turns the retrieval index into a conversational layer, delivered as two composable,
fully-local HTTP APIs on the same FastAPI app as `/search`. Like the rest of serving they
execute on the 24 GB compute host (`node1`), reached from the laptop over an SSH tunnel; no
data or prompt leaves the machine.

## `/retrieve` — the RAG-fetch building block

`/retrieve` is `/search` reshaped for a language model rather than a human. It runs the
identical hybrid pipeline (structured pre-filters + dense + BM25, parsed once via
`search_with_parse`) and returns three things: the ranked `results[]` with full provenance, a
flat **`context_block`** — the retrieved rows rendered as a compact, numbered, copy-safe text
block — and a **`context_index`** mapping each context id back to its `row_uid` and source
location. The split lets a caller build any prompt it likes while keeping a verifiable
id→row mapping for citation checking. It is the clean seam between retrieval and generation.

## `/chat` — grounded, schema-constrained generation

`/chat` answers a question over the corpus with a typed, cited answer. It retrieves with
`/retrieve`, then makes a **single** `ollama.chat` call constrained by
`format=ChatAnswer.model_json_schema()` so the local model must emit a valid `ChatAnswer`: an
`answer_type` $\in$ {number, date, list, table, text, bool}, a human-readable `answer_text`,
the typed payload (`value_number` / `value_unit`, `value_list`, …), and `source_ids` into the
context block. The server clamps and resolves those ids to `citations[].row_uid` (so every
citation points at a real indexed row), enforces the typed fields, and sets
`insufficient_context` when the context does not support an answer. A grounding system prompt
(`SYS_GROUNDING`) instructs the model to answer **only** from the context and cite the rows it
used. The path is **fail-soft — it never returns 500**: if the model is unavailable or emits
malformed JSON it degrades to `insufficient_context` with `llm_available=false`. The default
model is `llama3:8b` (`TABCL_CHAT_MODEL`); `llama3.2:3b` is a per-request latency override.

## A schema-constraint contract bug (and the lesson)

Building the QA benchmark (next section) surfaced a subtle, dominant bug. `answer_text` had
been declared with a default (`= ""`); under JSON-schema-constrained decoding a defaulted
field is **optional**, and the constrained decoder simply **omitted it** from every
generation. Typed answers (number/date/list) survived through their value field, but **text
and boolean answers came back empty** — a silent, type-dependent failure invisible behind a
clean HTTP 200. Making `answer_text` **required** (dropping the default so it enters the
schema's `required` set) restored it, lifting the benchmark's combined reward from 0.550 to
0.681 and recovering bool (0 → 0.92) and text (0 → 0.69) answers outright. The general lesson
for `format=`-constrained local decoding: **optional fields are not merely defaulted, they are
liable to be dropped** — every field the answer must contain has to be required in the schema.
The same pass added a `num_predict` cap (the 8B otherwise loops to fill the context window at
~160 s/request) and control-character sanitisation of `answer_text` (which otherwise broke
strict JSON parsing).

# An Agentic QA Benchmark with Programmatic Reward

The chatbot is evaluated by an **agentic, verifiable QA benchmark** whose gold answers are
*computed from the corpus, never hallucinated*, and whose reward scores both the answer **and**
the citations programmatically (`eval/qa/`).

## Construction: gold-by-construction, LLM only phrases

Each item is built predicate-first, not answer-first. Intent templates (`intents.py`) —
`lookup_field` (single-row number/date/bool), `list_field` (a multi-row key list), `cell_table`
(verbatim cells), and a capped `free_text_lookup` — are instantiated against the canonicalized
corpus; `execute.py` runs the predicate to **derive the gold answer and the gold source rows
(`gold_source_uids`) by construction**, and keep-gates discard any item that is empty,
ambiguous, or over-cardinality. By design there are **no server-side aggregates** this phase —
answers are values copied verbatim from specific rows. Only after the gold is fixed does a
small local model (`llama3.2:3b`) **rephrase the question text**, with all identifiers
preserved verbatim; a deterministic template is the fallback.

The released set is **150 items**, seed 42, stamped with the corpus hash (`85e1250b…`, matching
the 7,492-row index). An independent audit re-derived every gold answer from the cited cells:
**208 gold sources, 0 unresolved, 0 gold-vs-corpus mismatches**. Each item also carries its
**source extract** — the exact serialized row(s) the gold was read from (the same `text` the
index and `/retrieve` expose, attached deterministically by `eval/qa/add_source_extracts.py`) —
so every item is self-contained: *question → typed gold → the actual source row*. The type and
family mix:

| Answer type | $n$ | Family | $n$ |
|---|---|---|---|
| number | 41 | counterparty | 38 |
| text (12 free-text, 8%) | 42 | term_sheet | 35 |
| list | 24 | instrument | 33 |
| date | 19 | blotter | 28 |
| bool | 12 | positions | 16 |
| table | 12 | | |

## Reward: typed answer + citation F1

`reward.py` scores each response with a **typed** scorer per `answer_type` (numeric tolerance,
date normalisation, set overlap for lists, verbatim match for tables, positional yes/no for
booleans) and a **source precision/recall/F1** over cited vs. gold `row_uid`s. The headline
reward is $\mathrm{combined} = 0.6\cdot\mathrm{answer} + 0.4\cdot\mathrm{source\_F1}$, with a
`grounded_correct` flag (right answer *and* right sources). The scorer is unit-tested
(`pytest eval/qa/tests`, 13 cases incl. injected-error round-trips).

## Results

Scoring the 8B chatbot over the 150 items (`tabcl-qa-eval`, logged to MLflow on `node1`):

| Config | combined | answer | src-P | src-R | src-F1 | grounded |
|---|---|---|---|---|---|---|
| baseline (pre-fix) | 0.550 | 0.451 | 0.920 | 0.696 | 0.698 | 0.380 |
| **fixed (deployed)** | **0.681** | **0.711** | 0.898 | 0.652 | 0.637 | **0.540** |
| + value-grounding filter | 0.671 | 0.704 | 0.900 | 0.633 | 0.621 | 0.527 |

The required-`answer_text` fix (previous section) is the decisive lever: **+0.26 answer
accuracy, +0.13 combined, +0.16 grounded**. By type the fixed model is strong on **date
(0.84)** and **number (0.73–0.78)**, recovers **bool (0.92)** and **text (0.69)**, but **list
plateaus at 0.42** (it must enumerate *every* key) and **`table` is a hard wall (0.00)** — the
8B emits lists-of-cells or truncates under the nested-object schema constraint. A
counter-intuitive artefact: source-F1 is *higher* for the buggy baseline (0.698 vs 0.637)
because the broken model said `insufficient_context` and cited one precise row, whereas the
fixed model answers and **over-cites** — exposing citation precision as the real open lever.
A value-substring citation filter was tried and is **net-negative** (rounding and partial-list
matches drop true citations), so it ships **off by default**. Honest scope: this is a small
local 8B, extraction-only; the benchmark measures grounded extraction fidelity, not reasoning
or aggregation.

## Worked examples

Because each item carries its **source extract**, one line traces *question → typed gold → the
exact source row → what each chatbot variant did*. The four items below span answer types and
contrast the **single-pass** answer with the **agentic** answer (and its query trace, next
section).

| Question (type) | Gold — source cell | Single-pass $\rightarrow$ citation | Agentic $\rightarrow$ citation (rounds) |
|---|---|---|---|
| CSA threshold for Northgate Investment Bank? (number) | `0.0` — `threshold: 0.0` in `…ISDA_CSA::4` | value `0.0`, but flags `insufficient_context` and **cites nothing** (ungrounded) | value `0.0`, **cites the correct row** (grounded); trace `CSA threshold …` $\rightarrow$ `threshold … CSA` (2 rounds) |
| Close-out netting applicable to Northgate Capital? (bool) | Yes — `netting: Y` in `…Counterparties::1` | "Yes", but flags `insufficient_context`, cites nothing | "Yes", **cites the correct row** (grounded, 1 round) |
| Maturity date of trade TRD-2025-000664? (date) | `2038-09-27` — `maturing 2038-09-27` in `…blotter_eq_04::33` | **`2026-06-12`** — wrong row (a trade-id collision) | abstains (`insufficient_context`) after 3 refinements — no fabricated date |
| Tickers of GOVT instruments on XASX? (list) | `[BRUN49, VANG28]` — two `Instruments` rows | `[VANG28]` (1 of 2; correct row cited) | `[TS-0041, TS-0108]` — wrong: a structured `exchange:XASX` query mis-retrieved blotter rows |

The first two rows are the agentic win: when the first retrieval under-grounds a single-fact
lookup, a refined query recovers the exact gold row and converts an ungrounded /
`insufficient_context` reply into a cited one. The last two are the cost: on the date the extra
rounds still miss the row (but the agent at least *abstains* rather than hallucinating, as
single-pass does), and on the list a "clever" structured refinement query retrieves the wrong
table entirely.

## Single-pass vs. agentic (iterative) retrieval

The chatbot above is **single-pass** — one retrieve, one generate. We also built a small
**agentic** harness (`rag/chat/agent.py`): the model proposes an initial search query, reads
the retrieved rows, and either emits a grounded `ChatAnswer` or — when it flags
`insufficient_context` — proposes a *refined* query and retrieves again, accumulating context
across up to three rounds (a deterministic ReAct-style loop; the answer schema is unchanged, so
the same reward scores it). Both variants share the **identical** retrieval and the same
`llama3:8b`, isolating exactly what iteration buys. Over the 150 items (`tabcl-qa-eval`, logged
on `node1`):

| Config | combined | answer | src-P | src-R | src-F1 | grounded | insuf. | latency (s) | rounds |
|---|---|---|---|---|---|---|---|---|---|
| single-pass | 0.651 | 0.691 | 0.878 | 0.605 | 0.591 | 0.507 | 0.280 | 2.0 | 1.00 |
| **agentic** ($\le 3$) | **0.698** | **0.708** | 0.878 | **0.698** | **0.683** | **0.633** | 0.193 | 9.0 | 1.51 |

Iteration's gain is concentrated in **grounding**: source-recall $+0.09$, grounded-rate $+0.13$,
and `insufficient_context` $-0.09$ — a refined query frequently surfaces the gold row the first
retrieval missed, lifting **number** ($0.68\rightarrow0.80$), **text** ($0.71\rightarrow0.86$)
and **bool** ($0.92\rightarrow1.00$) answer-correctness. It is neither free nor uniformly
positive: mean latency rises **4.5$\times$** (45/150 items refine, 32 exhaust the three-round
budget), and it **regresses** on **date** ($0.74\rightarrow0.63$) and the soft **list** score,
where the accumulated extra rows add distractors (an adjacent date is picked, or a mis-parsed
structured query retrieves the wrong table) and longer outputs occasionally truncate under the
`num_predict` cap. The headline $+0.05$ combined sits **within overlapping bootstrap CIs**
($[0.587, 0.712]$ vs. $[0.632, 0.764]$); the honest paired summary is **37 items improve, 29
regress, 84 unchanged**, with **105/150 needing no iteration at all**. On this corpus of mostly
single-row lookups, agentic retrieval is a real but modest, grounding-driven win that mainly
rescues the items single-pass *failed to ground* — at a multiple of the latency.

# Limitations

We report these limitations explicitly so the results are not over-read. The
headline finding of this work is a *methodology* demonstration at deliberately tiny
scale, far below the state of the art; several constraints bound how far the
numbers in Section 6 can be pushed.

**Toy training scale.** Our from-scratch models are trained for a fixed **3000
steps** on a CPU-bound synthetic prior, and top out at $\approx$ 20.76M trainable
parameters versus the released TabICLv2's $\approx$ 27.55M. At these scales per-step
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
across-dataset bootstrap CIs are wide ($\pm0.07–0.09$) and overlap between adjacent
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

**QA / chatbot is local-only and small-model.** The conversational layer is a fully
local, small-model deployment (no external API). Section 9 benchmarks it
programmatically (combined reward 0.681), but it is not compared against larger hosted
models, and structured `table` answers are currently a hard wall for the 8B.


# Conclusion

TabCL turns a fast-moving tabular foundation model into a working, fully-local retrieval
product and an honest method demo. With the *released* TabICLv2 weights we reproduce the
direction of the paper's headline claim (best average rank on a defensible OpenML subset) and
characterise its zero-shot behaviour on a real, test-only suite of 36 datasets, where it
attains a mean primary score of 0.869 but degrades on minority classes under imbalance. Our
own from-scratch models — trained on synthetic priors at a fraction of SOTA scale — show that
held-out accuracy **does** scale with parameter count (a statistically significant,
**monotone** smallest-to-largest gain at a fixed step/prior budget), and remain
well below the released anchor as expected for a method demo.

On the retrieval side, the locked ablation shows the **structured pre-filters plus the
dense/BM25 hybrid carry essentially all of the quality**, while the TabICL within-table
row-embedding channel washes out and is therefore off by default but retained as an ablatable
toggle. The architecture's value for retrieval is the *representation* — a permutation-aware,
distribution-aware row embedding — rather than a cross-table similarity signal, which its
context-dependent construction does not support.

The implementation choices that make this work — the factorised column→row→ICL pipeline, the
set-attention that gives row-permutation invariance, the CLS-token row embedding, and the
deliberately conservative text serialization — are documented above so the system can be
reproduced and extended.

# References

1. SODA/Inria. *TabICLv2: A better, faster, scalable, and open tabular foundation model.*
   arXiv:2602.11139, 2026.
2. J. Lee, Y. Lee, J. Kim, A. R. Kosiorek, S. Choi, Y. W. Teh. *Set Transformer: A Framework for
   Attention-based Permutation-Invariant Neural Networks.* ICML 2019.
3. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. *RoFormer: Enhanced Transformer with Rotary
   Position Embedding.* arXiv:2104.09864, 2021.
4. N. Hollmann, S. Müller, K. Eggensperger, F. Hutter. *TabPFN: A Transformer That Solves Small
   Tabular Classification Problems in a Second.* ICLR 2023 (and the Nature 2025 follow-up).
5. *Task-agnostic tabular embeddings from tabular foundation models.* arXiv:2511.14276, 2025.
6. G. V. Cormack, C. L. A. Clarke, S. Büttcher. *Reciprocal Rank Fusion Outperforms Condorcet and
   Individual Rank Learning Methods.* SIGIR 2009.


