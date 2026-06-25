# data-curation-expert knowledge base

**Scope:** Sourcing real, openly-licensed tabular classification datasets for zero-shot / held-out
evaluation (OpenML-CC18, TabArena, TALENT): dataset ids, licenses, class-count and class-balance
diversity, row/feature sizes, offline fetch via OpenML, and manifest/provenance tracking. Owns *what to
measure on* for the S8 suite — distinct from the finance RAG corpus (finance-data-expert) and the
methodology (evaluation-expert).

## Summary (what this expert currently knows)
**S8 dataset curation is researched and a concrete starter suite is ready** (entry
`openly-licensed-tabular-eval-suites--2026-06-23.md`, high confidence). **S10.4 honesty pass is done**
(entry `s8-suite-license-provenance-audit--2026-06-23.md`): the 36-dataset suite is relabeled
**"openly licensed" (not Public-Domain)**, the builder asserts CC18 study-99 membership, exclusions are
corrected, and a provenance header is written.

- **S10.4 verified licensing breakdown (36 datasets):** OpenML `licence` is coarse (all "Public").
  Verified upstream = **27 UCI -> CC BY 4.0** (attribution; redistribution OK) + **4 genuinely
  public-domain** (NASA-MDP/PROMISE defect sets jm1/kc1/pc1, StatLib/Simonoff analcatdata_dmft) +
  **5 open-but-license-not-stated** (electricity/phoneme/texture/eucalyptus/churn — flag before
  vendoring rows). Manifest stores ids+metadata only; raw rows fetched from OpenML at runtime.
- **CC18 study-99 membership:** all 36 are members (asserted by the builder; raises otherwise).
- **S1<->S8 overlap:** NOT disjoint — **3 reappear** (credit-g 31, phoneme 1489, qsar-biodeg 1494);
  jannis 41168 + the 4 regression sets do not. No leakage (zero-shot both), now flagged per-row.
- **cap=2000 kept; support-N surfaced** (`n_support_approx` ranges 270–1000 ≈3.7x). Read spread
  conditioned on n_support; raise cap only if all models re-run together.
- **Exclusion correction:** isolet(618 *audio*) / cnae-9(857 *text*) were excluded for **feature count**
  (>200), NOT for being images; optdigits/satimage/pendigits are **kept** low-`p` pixel/derived tasks;
  raw-pixel image sets (MNIST/CIFAR/Fashion/Devnagari/mfeat-pixel/Bioresponse/Internet-Ads) + artificial
  madelon are the genuine image/artificial exclusions.

- **Pool decision:** use **OpenML-CC18** (study **id 99**, 72 classification datasets) as the S8 pool —
  it is curated to be *real & non-artificial* (artificial/simulated/text/time-series/derived all
  *excluded*), 500–100k rows, ≤5000 feats, ≥2 classes, minority:majority > 0.05. Pure-OpenML →
  offline-cacheable. **TabArena** (51/1053 manually curated, 38 clf; license-allowing-scientific-use is
  an explicit criterion, per-dataset curation sheet with copyright/ethics flags) = documented **upgrade
  path** (needs `tabarena`/`tabrepo`+HF/Kaggle). **TALENT** (300 datasets / tiny-45 core) = stress-test
  *idea source* only — no consolidated per-dataset license manifest, some Kaggle-origin.
- **Licensing — honest picture:** OpenML's `licence` field is **coarse** ("Public"/None can mean
  public-domain *or* don't-know). Probed 22 candidate ids → **all `licence="Public"`**; upstream is
  overwhelmingly **UCI → CC BY 4.0** (attribution, redistribution OK) or StatLib/public-domain. Safe
  stance: redistribute the **manifest** (ids+derived metadata = facts) freely; **fetch raw rows from
  OpenML at runtime** rather than vendoring ARFFs, unless clearly CC0/CC BY.
- **Verified candidate shortlist (real probed numbers), none overlapping S1** (31/1489/1494/41168): 22
  CC18 datasets spanning **2→26 classes** and **IR 1.0→18.4**. Starter ~10: kr-vs-kp(3), diabetes(37),
  blood-transfusion(1464), bank-marketing(1461, IR7.6), vehicle(54), segment(36, 7cl balanced),
  car(40975, IR18.4), optdigits(28), pendigits(32), + letter(6, 26cl stress, gated on
  `support_many_classes`).
- **Offline fetch:** `openml.config.set_root_cache_directory("<repo>/data/openml_cache")`, warm-fetch
  once, sync dir to node1 → airgapped reads. **Pin version via `data_id`**, never bare name. NB the S1
  harness uses **sklearn** `fetch_openml` (caches to `~/scikit_learn_data`) — a *different* cache than
  the `openml` package; unify+pre-warm one of them on node1 (prefer the `openml` package — gives
  `licence`+`qualities` in the same cached call).
- **Subsample for 24 GB × ~30 datasets × S9 sweep:** support cap ≈3–4k, query ≈1–2k (reuse
  `subsample 6000`/`test_size 0.30`; tighten to 4000 for the sweep). Stratify so minority classes
  survive into support+query. Two gotchas: `FEATURE_CAP=200` truncates mfeat-factors(217)/semeion(257)/
  isolet(618); **>10 classes** (letter/isolet=26) exceeds released v2 `max_classes=10`.
- **Manifest:** generate `data/eval_suite/{MANIFEST.md,manifest.json}` from the probe (never hand-typed):
  data_id, name, version, n_rows, n_features, n_classes, maj%/min%, imbalance_ratio, OpenML licence +
  upstream license + source_url, with S1-dedup + artificial-excluded assertions; test-only (no train split).

## Open questions
- **`max_classes=10` gate** (blocks the many-class tier): confirm released v2 max + whether
  `support_many_classes=True` is acceptable/not-too-slow on letter/isolet(26). Default: ≤10-class core,
  26-class as opt-in stress. *(Owner: tabicl-expert.)*
- **Feature cap:** raise `FEATURE_CAP` for mfeat-factors/semeion/isolet (217/257/618-d) or drop them?
  Measure 24 GB headroom at ~600-d × ~3k support on node1.
- **License clearance:** OpenML "Public" ≠ cleared — spot-verify upstream (UCI DOI page) for the ~10
  starter ids before any raw-row redistribution; manifest-only redistribution is safe regardless.
- **Loader unification:** sklearn `fetch_openml` (current S1) vs the `openml` package (one cache +
  `licence`/`qualities` in one call) — pick + pin one for S8 and pre-warm its cache on node1.
- **Scale to 30+ and TabArena upgrade:** fill from the full CC18 `get_suite` list; later reconcile to the
  curated 38-clf TabArena set (and its colleges_usnews/boston_corrected flags).

## Entries index
| Date | Topic | File | Confidence |
|---|---|---|---|
| 2026-06-23 | Openly-licensed real tabular classification eval suites (CC18 / TabArena / TALENT): per-dataset licensing, #classes+balance shortlist with OpenML data_ids, offline fetch/caching, subsampling, manifest pattern | entries/openly-licensed-tabular-eval-suites--2026-06-23.md | high |
| 2026-06-23 | S10.4 license + provenance audit of the S8 suite: verified upstream licensing (27 UCI CC BY 4.0 / 4 public-domain / 5 unstated), CC18 study-99 membership asserted (all 36), exclusion-wording correction, S1<->S8 overlap (3 reappear), cap=2000 decision | entries/s8-suite-license-provenance-audit--2026-06-23.md | high |
