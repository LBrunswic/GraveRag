---
topic: "Openly-licensed real tabular classification eval suites (OpenML-CC18 / TabArena / TALENT): per-dataset licensing, a class-count + class-balance candidate shortlist with OpenML data_ids, offline fetch/caching via the openml package, subsampling for 24 GB, and a manifest pattern for Sprint 8"
expert: data-curation-expert
date: 2026-06-23
sources:
  - "OpenML Benchmarking Suites docs: https://docs.openml.org/benchmark/ (CC18 = study 99, get_suite('OpenML-CC18'))"
  - "Bischl et al., 'OpenML Benchmarking Suites', arXiv 1708.03731 (HMLR 2021) — CC18 curation criteria + Table 1 (data ids, cl, p, n, MinMaj): https://arxiv.org/abs/1708.03731 / https://ar5iv.labs.arxiv.org/html/1708.03731"
  - "Erickson, Purucker et al., 'TabArena: A Living Benchmark for ML on Tabular Data', arXiv 2506.16791 (NeurIPS 2025 D&B spotlight): https://arxiv.org/abs/2506.16791 ; per-dataset curation sheet: https://tabarena.ai/dataset-curation"
  - "Ye et al., 'A Closer Look at Deep Learning Methods on Tabular Datasets' (TALENT, 300 datasets), arXiv 2407.00956: https://arxiv.org/abs/2407.00956 ; toolkit: https://github.com/LAMDA-Tabular/TALENT"
  - "OpenML python config / caching: https://docs.openml.org/reference/config/ ; get_dataset API: https://openml.github.io/openml-python/main/generated/openml.datasets.get_dataset.html ; OpenML data licensing (CC0/public-domain recommended): https://docs.openml.org/concepts/data/ + https://github.com/openml/openml.org/issues/316"
  - "UCI ML Repository terms (CC BY 4.0 for datasets on archive.ics.uci.edu): https://archive.ics.uci.edu/"
  - "Local probe (this entry): conda tabcl, openml 0.15.1, cache ~/.cache/openml/org/openml/www; metadata-only get_dataset(download_data=False) on 22 candidate ids"
confidence: high
---

# Openly-licensed real tabular classification eval suites for Sprint 8

Scope reminder: this is *what to measure on* — sourcing/curating the real, openly-licensed,
non-artificial classification datasets + licenses + a #classes/class-balance spread + a reproducible
manifest. Methodology (scoring, no-gradient protocol) is the tabicl-expert/evaluation-expert's lane
(see `experts/tabicl/entries/zeroshot-spread-benchmark--2026-06-23.md`); this entry deliberately does
**not** redo it.

## Key takeaways
- **Use OpenML-CC18 (study id 99) as the primary pool.** It is exactly the right shape for S8: **72
  classification datasets**, curated to be real (artificial/simulated datasets are *explicitly
  excluded*), 500–100,000 rows, <5000 features, ≥2 classes, ≥20 obs/class, minority/majority ratio
  > 0.05, no time-series/text/multilabel/derived/unknown-origin. Pure-OpenML fetch → fully
  offline-cacheable. Access: `openml.study.get_suite("OpenML-CC18").data` → list of data ids.
- **Licensing — the honest picture.** CC18 admitted only "verified and **publicly licenced**" OpenML
  datasets, and OpenML's own policy recommends **CC0 / public-domain** for tabular data (raw tabular
  facts are largely not copyrightable). My metadata probe of 22 candidate ids returned
  `licence == "Public"` for **all 22**. Caveat: OpenML's `licence` field is **coarse** — "Public" /
  `None` can mean "public domain *or* don't-know/care", so it is reassuring but not a clearance.
  Most CC18 datasets are **UCI-origin**, and UCI's current archive licenses datasets **CC BY 4.0**
  (DOIs `10.24432/C5…`) → attribution-only, redistribution-OK. **Safe project stance:** redistribute
  our **manifest** (ids + our derived metadata = facts, not the data) freely; **fetch raw rows from
  OpenML at runtime** rather than vendoring ARFFs into the repo, unless a dataset is clearly CC0/CC BY.
- **Concrete shortlist already verified locally (real numbers below).** 22 CC18 datasets spanning
  binary→26-class and balanced→18:1-skewed, **none overlapping the S1 subset** (credit-g 31,
  phoneme 1489, qsar-biodeg 1494, jannis 41168, + the regression ones). All `licence="Public"`.
- **Offline:** point `openml.config.set_root_cache_directory("<repo>/data/openml_cache")` at a
  project-local dir, warm-fetch once online, sync the dir to `node1`; cached datasets/tasks load
  without the server. **Pin the exact version by passing `data_id`** (stable id), never a bare name.
- **Subsampling for 24 GB × ~30 datasets × the S9 size sweep:** keep it tight — support (in-context
  "train") cap ≈ **3–4k rows**, query cap ≈ **1–2k**. Reuse the existing harness caps
  (`subsample 6000`, `test_size 0.30`). Two real gotchas surfaced by the probe: a **feature cap**
  (released TabICL + the harness `FEATURE_CAP=200` truncate) bites mfeat-factors (217), semeion (257),
  isolet (618); and **>10 classes** (letter/isolet = 26) exceeds released v2 `max_classes=10` → either
  set `support_many_classes=True` or cap the suite at ≤10 classes (decision for the tabicl-expert).

## Details

### 1. The three suites — what each is, size, selection, licensing

**OpenML-CC18** ("Curated Classification 2018", study **99**, `https://openml.org/s/99`).
- **72 classification datasets** (the docs page renders "73" incl. a header row; the paper says 72).
- Curation (Bischl et al., arXiv 1708.03731): from *all verified & publicly-licenced OpenML datasets
  to mid-2018*, keep those with **500–100,000 instances**, **≤5000 features** (post one-hot), **≥2
  classes** each with **≥20 obs**, **minority:majority > 0.05**, **≤100 categories** per categorical
  feature, **not trivially solvable** (a single feature / decision stump can't be near-perfect).
  **Excluded:** artificial/simulated, time-series/streams, text, multilabel, sparse, grouped, subsets
  of other datasets, and unknown-origin. This is the cleanest off-the-shelf "real & non-artificial"
  guarantee for S8.
- **Per-dataset licensing:** paper Table 1 gives `task id, data id, name, cl, p, n, MinMaj`. License is
  not in the paper table; it lives in each dataset's OpenML `licence` field (probe: all "Public"; see §2)
  and upstream is overwhelmingly **UCI → CC BY 4.0** or StatLib/public-domain.

**TabArena** (arXiv 2506.16791, NeurIPS 2025 D&B spotlight; `tabarena.ai`).
- A **living** benchmark: **51 datasets in v0.1**, *manually* curated from **1,053** across 13 prior
  benchmarks (rejects "automatically collecting datasets without any sanity check"). Filter stages:
  duplicates, non-tabular, non-predictive, tiny, **quality/license issues**, non-IID → 51 remain
  (38 clf + 13 reg per its companion materials). Sizes ~500–250k.
- **Licensing is a first-class criterion:** a dataset is kept only if it was "originally published with
  a **license allowing for scientific usage**" and a non-leaky version is available. The per-dataset
  **curation sheet** (`tabarena.ai/dataset-curation`, a public Google Sheet) records sources
  (UCI/StatLib/DELVE/OpenML, UCI DOIs `10.24432/C5…`) and **flags problem cases** — e.g.
  *colleges_usnews* "copyright problems", *boston_corrected* / *analcatdata_dmft* "ethical issues"
  (Boston-housing's race feature). Take-away: TabArena is the stronger *real-world* curation but the
  license column is **mostly empty / citation-based** → verify upstream. It needs the
  `tabarena`/`tabrepo` package + HF/Kaggle for some fetches → an **upgrade path**, not the S8 starter.

**TALENT** (Ye et al., arXiv 2407.00956; `github.com/LAMDA-Tabular/TALENT`).
- A toolkit + **300 datasets** (≈120 binary / 80 multiclass / 100 regression), plus a **TALENT-tiny**
  45-dataset core and a stress "extension" (high-dim / many-class / very-large). Broadest coverage.
- **Licensing is the weak point for us:** 300 datasets aggregated from many repos (OpenML/UCI/Kaggle/…)
  with **no consolidated per-dataset license manifest**; some are Kaggle-origin with non-redistributable
  terms. Use TALENT as an *idea source* for many-class / high-dim picks, but **clear each license
  individually** before adding. Not the S8 pool.

**Verdict for S8:** **OpenML-CC18 as the pool** (pure OpenML, offline-cacheable, real, license field
present), **TabArena as the documented upgrade**, **TALENT for stress-test ideas only**.

### 2. Candidate shortlist — REAL metadata (probed locally, `licence` field included)

`openml 0.15.1`, `get_dataset(id, download_data=False, download_qualities=True)` — no row data fetched.
`IR = MajorityClassPercentage / MinorityClassPercentage` (1.0 = perfectly balanced). **None overlap S1.**
All returned `licence = "Public"` (OpenML field; upstream mostly UCI CC BY 4.0 / public-domain).

| data_id | name | n | p | classes | maj% | min% | IR | balance | tier |
|---|---|---|---|---|---|---|---|---|---|
| 3 | kr-vs-kp | 3196 | 37 | 2 | 52.2 | 47.8 | 1.09 | balanced | binary |
| 15 | breast-w | 699 | 10 | 2 | 65.5 | 34.5 | 1.90 | mild | binary |
| 29 | credit-approval | 690 | 16 | 2 | 55.5 | 44.5 | 1.25 | balanced | binary |
| 37 | diabetes (pima) | 768 | 9 | 2 | 65.1 | 34.9 | 1.87 | mild | binary |
| 4534 | PhishingWebsites | 11055 | 31 | 2 | 55.7 | 44.3 | 1.26 | balanced | binary |
| 1480 | ilpd | 583 | 11 | 2 | 71.4 | 28.6 | 2.50 | skewed | binary |
| 1464 | blood-transfusion | 748 | 5 | 2 | 76.2 | 23.8 | 3.20 | skewed | binary |
| 1590 | adult | 48842 | 15 | 2 | 76.1 | 23.9 | 3.18 | skewed (large) | binary |
| 1461 | bank-marketing | 45211 | 17 | 2 | 88.3 | 11.7 | 7.55 | very skewed (large) | binary |
| 54 | vehicle | 846 | 19 | 4 | 25.8 | 23.5 | 1.10 | balanced | multi 3–7 |
| 23 | cmc | 1473 | 10 | 3 | 42.7 | 22.6 | 1.89 | mild | multi 3–7 |
| 188 | eucalyptus | 736 | 20 | 5 | 29.1 | 14.3 | 2.03 | skewed | multi 3–7 |
| 36 | segment | 2310 | 20 | 7 | 14.3 | 14.3 | 1.00 | perfectly balanced | multi 3–7 |
| 1497 | wall-robot-navigation | 5456 | 25 | 4 | 40.4 | 6.0 | 6.73 | skewed | multi 3–7 |
| 40975 | car | 1728 | 7 | 4 | 70.0 | 3.8 | 18.4 | very skewed | multi 3–7 |
| 28 | optdigits | 5620 | 65 | 10 | 10.2 | 9.9 | 1.03 | balanced | many (10) |
| 32 | pendigits | 10992 | 17 | 10 | 10.4 | 9.6 | 1.08 | balanced | many (10) |
| 16 | mfeat-karhunen | 2000 | 65 | 10 | 10.0 | 10.0 | 1.00 | balanced | many (10) |
| 12 | mfeat-factors | 2000 | 217† | 10 | 10.0 | 10.0 | 1.00 | balanced | many (10, hi-p) |
| 1501 | semeion | 1593 | 257† | 10 | 10.2 | 9.7 | 1.05 | balanced | many (10, hi-p) |
| 6 | letter | 20000 | 17 | 26‡ | 4.1 | 3.7 | 1.11 | balanced | many (26) |
| 300 | isolet | 7797 | 618† | 26‡ | 3.8 | 3.8 | 1.00 | balanced | many (26, hi-p) |

† `p` exceeds the harness `FEATURE_CAP=200` (and released-TabICL's effective feature budget) → will be
truncated; either raise the cap deliberately or drop the hi-p ones. ‡ `classes > 10` exceeds released
v2 `max_classes=10` → needs `support_many_classes=True` or exclusion.

**Recommended "start the S8 suite" set (~10, grid-covering, all `licence=Public`):**
binary balanced **kr-vs-kp(3)**; binary mild **diabetes(37)**; binary skewed **blood-transfusion(1464)**;
binary very-skewed+large **bank-marketing(1461)**; 4-class balanced **vehicle(54)**; 7-class perfectly-
balanced **segment(36)**; 4-class very-skewed **car(40975)**; 10-class balanced **optdigits(28)** &
**pendigits(32)**; and one **stress** 26-class **letter(6)** *only if* `support_many_classes=True`.
This already spans IR 1.0→18.4 and 2→26 classes for a genuine accuracy spread. Scale to 30+ by adding
the remaining rows above plus more CC18 ids (full list via `get_suite`).

### 3. Offline fetch & caching via the `openml` package (node1-airgapped)

```python
import openml
# 1) project-local cache (sync this dir laptop -> node1)
openml.config.set_root_cache_directory("/home/<user>/TabCL/data/openml_cache")
#    data lands under  <root>/org/openml/www/{datasets,tasks,...}
# 2) suite -> ids (pins the curated list)
suite = openml.study.get_suite("OpenML-CC18")          # study 99
ids = suite.data                                        # list[int] of data_ids
# 3) per dataset: metadata is light (laptop-side, no rows)
d = openml.datasets.get_dataset(did, download_data=False,
        download_qualities=True, download_features_meta_data=True)
q = d.qualities    # NumberOfInstances/Features/Classes, Majority/MinorityClassPercentage
lic = d.licence    # license string for the manifest
# 4) WARM the rows once online (caches ARFF/parquet locally):
X, y, cat, names = d.get_data(target=d.default_target_attribute, dataset_format="dataframe")
```
- **Default cache** is `~/.cache/openml/org/openml/www` (probe-confirmed on this box); override with
  `set_root_cache_directory`. After a warm fetch every `get_dataset(...).get_data()` reads from cache →
  works airgapped. Verify offline by unsetting the network and re-running.
- **Version pinning = pass `data_id`** (a *specific version*), never a bare `name` (which resolves to
  "active" and can drift). The S1 harness already does this (`fetch_openml(data_id=…)`) → keep it.
- **Two cache systems, don't confuse them.** `tabicl_repro/run_benchmark.py` uses **sklearn**'s
  `fetch_openml(data_id=…)`, which caches to `~/scikit_learn_data` (or `data_home=`), *not* the openml
  package cache. For S8 either (a) keep sklearn `fetch_openml` and pre-warm `~/scikit_learn_data` on
  node1, or (b) switch the loader to the `openml` package for one cache + the `licence`/`qualities`
  metadata in the same call (preferred — it gives us the manifest fields for free). Pick one and pin it.

### 4. Subsampling guidance (24 GB, ~30 datasets × S9 sweep, leakage-safe)

- **Caps:** reuse `DEFAULT_SUBSAMPLE_N=6000`, `DEFAULT_TEST_SIZE=0.30` → support ≤4200 / query ≤1800.
  For the heavier ~30×sweep budget, a tighter `--subsample 4000` (support ≤2800) is the safer default;
  small datasets (≤~2k) use all rows. Demo GPU peak was ~8.5 GB at these sizes → 24 GB has headroom,
  but **memory grows with `n_features`** too (isolet 618-d, mfeat 217-d) — that's why the feature cap
  matters; cap or down-select hi-p datasets rather than blowing the budget.
- **Stratified subsample + split** (the harness already stratifies) so minority classes survive into
  both support and query — essential for the per-class spread analysis and for honest skewed-dataset
  numbers.
- **Leakage / honesty:** TabICL never trains on real data, so every dataset is held-out by construction;
  still (a) keep the **artificial-exclusion** guarantee by drawing only from CC18 (no synthetic ids),
  (b) **dedupe vs S1** (exclude 31/1489/1494/41168 and the regression ids), (c) one stratified
  support/query split per seed, repeat seeds for spread, no per-dataset gradient step.

### 5. Manifest pattern (model on `data/MANIFEST.md`)

Emit `data/eval_suite/MANIFEST.md` (+ machine-readable `manifest.json`) generated from the probe so
numbers are never hand-typed. Columns:

| data_id | name | version | task | n_rows | n_features | n_classes | maj% | min% | imbalance_ratio | licence (OpenML) | upstream_license | source_url |
|---|---|---|---|---|---|---|---|---|---|---|---|---|

- `licence` = OpenML `d.licence`; `upstream_license` = e.g. "UCI → CC BY 4.0" / "public domain" once
  verified; `source_url` = `https://www.openml.org/d/<id>` (+ UCI DOI when known).
- Add provenance header: openml version, suite id (99), fetch date, cache path, and the **S1-dedup**
  + **artificial-excluded** assertions. Keep it test-only (no train split persisted) and note
  "raw rows fetched from OpenML at runtime; only ids+metadata stored in-repo" for license hygiene.

## Open questions / to verify
- **`max_classes` decision (blocks the many-class tier):** confirm released v2 `max_classes=10` and
  whether `support_many_classes=True` is acceptable + not pathologically slow on letter/isolet (26).
  Default suite design: ship a ≤10-class core; treat 26-class as an opt-in stress tier. (Owner: tabicl-expert.)
- **Feature cap:** decide whether to raise `FEATURE_CAP` for mfeat-factors/semeion/isolet or drop them;
  measure 24 GB headroom at 600-d × ~3k support on node1.
- **OpenML "Public" ≠ clearance:** spot-verify upstream license for the ~10 starter ids (UCI DOI page)
  before any raw-data redistribution; manifest-only redistribution is safe regardless.
- **Loader unification:** pick sklearn `fetch_openml` (current) vs the `openml` package (gives
  `licence`+`qualities` in one cached call) for S8 and pin it; pre-warm the chosen cache on node1.
- **TabArena upgrade:** later, swap/extend to the curated 38-clf TabArena list (needs `tabarena`/`tabrepo`
  + HF/Kaggle) for a stronger real-world curation; reconcile its license flags (colleges_usnews,
  boston_corrected) against ours.

## Sources
- [OpenML Benchmarking Suites docs](https://docs.openml.org/benchmark/) — CC18 = study 99; `get_suite('OpenML-CC18')`; criteria summary.
- [Bischl et al., OpenML Benchmarking Suites (arXiv 1708.03731)](https://arxiv.org/abs/1708.03731) — CC18 curation rules + Table 1 (data ids, cl/p/n/MinMaj); "verified and publicly licenced".
- [TabArena (arXiv 2506.16791)](https://arxiv.org/abs/2506.16791) + [curation sheet](https://tabarena.ai/dataset-curation) — 51/1053 manual curation, license-allowing-scientific-use criterion, per-dataset license/ethics flags.
- [TALENT toolkit](https://github.com/LAMDA-Tabular/TALENT) + [paper (arXiv 2407.00956)](https://arxiv.org/abs/2407.00956) — 300 datasets / tiny-45 core; broad but no consolidated license manifest.
- [openml config docs](https://docs.openml.org/reference/config/) + [get_dataset API](https://openml.github.io/openml-python/main/generated/openml.datasets.get_dataset.html) — cache dir, offline caching, metadata-only fetch.
- [OpenML data concepts](https://docs.openml.org/concepts/data/) + [license options issue #316](https://github.com/openml/openml.org/issues/316) — CC0/public-domain recommendation; coarse `licence` field semantics.
- [UCI ML Repository](https://archive.ics.uci.edu/) — current datasets licensed CC BY 4.0 (attribution; redistribution allowed) with DOIs.
