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
