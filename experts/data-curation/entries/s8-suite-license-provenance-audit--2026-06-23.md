---
topic: "S10.4 license + provenance audit of the S8 real test-only suite: verified per-dataset upstream licensing (UCI CC BY 4.0 vs public-domain vs unstated), CC18 study-99 membership for all 36, exclusion-wording correction, S1<->S8 overlap reconciliation, cap=2000 decision"
expert: data-curation-expert
date: 2026-06-23
sources:
  - "Local OpenML metadata probe (online): conda tabcl, openml 0.15.1; openml.study.get_suite('OpenML-CC18') (study 99, 72 datasets) + get_dataset(id, download_data=False) for licence/original_data_url/qualities on all 36 ids + the 36 excluded CC18 members"
  - "UCI ML Repository current terms (datasets licensed CC BY 4.0): https://archive.ics.uci.edu/"
  - "Builder + manifest: tabicl_repro/build_suite_manifest.py, tabicl_repro/real_suite_manifest.{json,md}; S1 subset: tabicl_repro/run_benchmark.py DATASETS"
  - "Bischl et al., OpenML Benchmarking Suites (CC18 = study 99), arXiv 1708.03731"
confidence: high
---

# S10.4 — S8 suite license + provenance audit (honesty pass)

The S8 36-dataset suite had been labeled blanket **"Public-Domain"**, which overstates it. This entry
records the verified correction (relabel), the CC18 study-99 membership assertion, the corrected
exclusion accounting, the S1<->S8 overlap, and the cap decision. The builder
`tabicl_repro/build_suite_manifest.py` now enforces these and writes a provenance header.

## 1. Licensing — verified upstream (the honest picture)
OpenML's per-dataset `licence` field is **coarse**: all 36 return `"Public"`/`"public"`. Probing each
dataset's `original_data_url` + dataset identity gives the **real upstream** license:

- **27 / 36 = UCI -> CC BY 4.0** (attribution; redistribution OK). 19 carry an explicit
  `archive.ics.uci.edu` URL; 8 are UCI by unambiguous dataset identity though OpenML's
  `original_data_url` is empty (qsar-biodeg 1494, wdbc 1510, wilt 40983, climate 40994,
  wall-robot 1497, satimage 182, steel-plates 40982, MiceProtein 40966).
- **4 / 36 = genuinely public domain:** the NASA-MDP software-defect sets **jm1 (1053), kc1 (1067),
  pc1 (1068)** (U.S. Gov work, 17 USC 105, hosted via the PROMISE repo) + **analcatdata_dmft (469)**
  (StatLib / Simonoff book-companion data).
- **5 / 36 = open but NO formal license stated -> FLAG:** electricity (151, elec2/INESC-Porto),
  phoneme (1489, KEEL/ELENA), texture (40499, KEEL/ELENA-Brodatz), eucalyptus (188, WEKA/NZ-forestry),
  churn (40701, provenance unclear). Openly redistributed for research but verify before vendoring raw rows.

**Stance (unchanged, now documented in the manifest header):** redistribute only **ids + derived
metadata** in-repo; **fetch raw rows from OpenML at runtime** (not vendored) -> redistribution risk is
minimal regardless of the per-dataset upstream license. "Public-Domain" softened to **"openly licensed"**.

## 2. CC18 study-99 membership — ASSERTED, all 36 pass
`set(suite.data)` for study 99 has 72 ids; **all 36 curated ids are members** (0 missing). The builder
now asserts this (raises if any id is not in study-99), asserts **no duplicate ids**, and asserts the
artificial `madelon` + raw-pixel image ids never leak into the suite (non-artificial guard).

## 3. Exclusion wording — corrected
The old text lumped `isolet`/`cnae` under "image-in-disguise pixel datasets" and implied only
images+madelon were excluded. Verified reality (feature counts from the 36 excluded CC18 members):
- **Artificial:** `madelon` (1485, synthetic).
- **Raw-pixel image sets (out of scope):** MNIST(554,785), Fashion-MNIST(40996,785), CIFAR-10(40927,3073),
  Devnagari-Script(40923,1025), mfeat-pixel(40979,241), Bioresponse(4134,1777), Internet-Advertisements(40978,1559).
- **High-feature NON-image sets dropped on FEATURE_CAP=200:** `isolet`(300, **618 AUDIO** spoken-letter
  feats — NOT an image set), `cnae-9`(1468, **857 TEXT** bag-of-words), `har`(1478, 562 sensor),
  `semeion`(1501, 257), `mfeat-factors`(12, 217).
- **KEPT** low-`p` pixel/derived tasks: `optdigits`(28, 64), `satimage`(182, 36), `pendigits`(32, 16),
  `mfeat-fourier`(14, 76), `texture`(40499, 40). Pixel/feature-derived but small-`p` standard tabular.
- **Not selected** (expansion pool, not excluded for cause): breast-w, credit-approval, sick,
  tic-tac-toe, banknote, ilpd, nomao, dna, ... (36 CC18 members total are not in the curated 36).

## 4. S1 <-> S8 overlap — reconciled (NOT disjoint)
S1 (`run_benchmark.py`) used 8 OpenML datasets: 4 clf (credit-g 31, phoneme 1489, qsar-biodeg 1494,
jannis 41168) + 4 reg (197, 537, 287, 44956). **3 reappear in S8: 31, 1489, 1494.** jannis(41168) and
the regression sets do **not**. No leakage (TabICL is zero-shot/test-only on both S1 and S8), but the
two suites are **not disjoint** — the earlier KB shortlist's "none overlap S1" no longer holds for the
final 36. Each overlapping row is flagged `overlaps_s1: true` in the manifest.

## 5. cap=2000 decision (settled)
Keep `SUBSAMPLE_CAP=2000` (comparable to the recorded S8 run). The flat cap makes the per-dataset
support size vary **270–1000 (~3.7x)** — now SURFACED as `n_support_approx` per dataset + a
`support_size_spread_x` summary stat. Read accuracy spread **conditioned on n_support**. Only raise the
cap if ALL models are re-run together for apples-to-apples (out of scope for this metadata pass — no GPU).

## Open / KB gaps
- The 5 "license not stated" sets (electricity/phoneme/texture/eucalyptus/churn) are fine for
  fetch-at-runtime eval but would need explicit clearance before vendoring rows; KEEL/WEKA terms not yet pinned.
- UCI "CC BY 4.0" applies to the *current* archive.ics.uci.edu hosting; a few donors predate it — CC BY 4.0
  is the operative redistribution license today, but attribution strings per dataset are not yet collected.
- Support-N confound: spread should ideally be reported at a held-constant n_support; revisit if/when all
  5 models are re-run (S9/eval territory).
