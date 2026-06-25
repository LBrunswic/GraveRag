# Sprint-8 real test-only classification suite (manifest)

**36 OpenML-CC18 datasets** (17 binary + 19 multiclass), #classes **2-26**, imbalance ratio (majority%/minority%) **1.0-18.61**.

## Provenance

- **Pool:** OpenML-CC18 (Bischl et al. 2019), suite **study 99**, 72 datasets total; this is a curated **36-subset**. All 36 are **asserted CC18 study-99 members** by the builder.
- **Built with:** openml **0.15.1**, fetch date **2026-06-23** (metadata only, `download_data=False`).
- **Non-artificial:** asserted -- the artificial `madelon` and the raw-pixel image sets are excluded and guarded against (see Exclusions).

## Licensing (openly licensed -- NOT uniformly public-domain)

OpenML's per-dataset `licence` field is **coarse** (all `Public`/`public`). The **verified upstream** licensing: **27x UCI CC BY 4.0, 5x open; license not stated, 4x public domain**. Most are **UCI -> CC BY 4.0** (attribution; redistribution OK); a few are genuinely **public domain** (NASA-MDP/PROMISE defect sets, StatLib/Simonoff); a few are **open but with no formal license stated** (flagged). We store only **ids + derived metadata** in-repo and **fetch raw rows from OpenML at runtime** (not vendored), so redistribution risk is minimal regardless.

## Subsampling & support size

- **Subsample cap:** 2000 rows/dataset before a stratified 50/50 support/query split (tight for the S8xS9 budget). **Cap kept at 2000** for comparability with the recorded Sprint-8 run.
- **Support size varies** with the flat cap: `n_support_approx` ranges **270-1000** (~3.7x). Read the accuracy spread **conditioned on `n_support`**; raise the cap only if all models are re-run together.
- **Many-class:** model max_classes=10 -> vowel/texture/letter need `support_many_classes=True`.

## Exclusions from CC18's 72

- **Artificial:** `madelon` (synthetic).
- **Raw-pixel image sets (out of scope for low-dim tabular):** MNIST, Fashion-MNIST, CIFAR-10, Devnagari-Script, mfeat-pixel, Bioresponse, Internet-Advertisements.
- **High-feature non-image sets (>200 cols, harness FEATURE_CAP=200):** `isolet` (618 **audio** spoken-letter features -- NOT an image set), `cnae-9` (857 **text** bag-of-words features), `har` (562 sensor), `semeion` (257), `mfeat-factors` (217).
- **Kept** conventional low-`p` pixel/derived tasks: `optdigits` (64), `satimage` (36), `pendigits` (16), `mfeat-fourier` (76), `texture` (40).
- **Not selected** (expansion pool, not excluded for cause): remaining CC18 members (breast-w, credit-approval, sick, tic-tac-toe, banknote, ilpd, nomao, dna, ...).

## S1<->S8 overlap

S1 (`run_benchmark.py`) used 8 OpenML datasets (4 clf + 4 reg). **3 reappear here:** 31, 1489, 1494 (credit-g, phoneme, qsar-biodeg). jannis(41168) and the 4 regression sets do not. No leakage (zero-shot/test-only on both), but the suites are **not disjoint** -- recorded here honestly.

## Datasets

| id | name | group | classes | n_rows | n_feat | maj% | min% | imbalance | missing | n_support~ | openml_licence | upstream_license | source_url | S1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | kr-vs-kp | binary | 2 | 3196 | 37 | 52.222 | 47.778 | 1.09 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/3 |  |
| 31 | credit-g | binary | 2 | 1000 | 21 | 70.0 | 30.0 | 2.33 | 0 | 500 | Public | UCI CC BY 4.0 | https://www.openml.org/d/31 | yes |
| 37 | diabetes | binary | 2 | 768 | 9 | 65.104 | 34.896 | 1.87 | 0 | 384 | Public | UCI CC BY 4.0 | https://www.openml.org/d/37 |  |
| 44 | spambase | binary | 2 | 4601 | 58 | 60.596 | 39.404 | 1.54 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/44 |  |
| 151 | electricity | binary | 2 | 45312 | 9 | 57.545 | 42.455 | 1.36 | 0 | 1000 | Public | open; license not stated | https://www.openml.org/d/151 |  |
| 1053 | jm1 | binary | 2 | 10885 | 22 | 80.652 | 19.348 | 4.17 | 5 | 1000 | Public | public domain | https://www.openml.org/d/1053 |  |
| 1067 | kc1 | binary | 2 | 2109 | 22 | 84.542 | 15.458 | 5.47 | 0 | 1000 | Public | public domain | https://www.openml.org/d/1067 |  |
| 1068 | pc1 | binary | 2 | 1109 | 22 | 93.057 | 6.943 | 13.4 | 0 | 554 | Public | public domain | https://www.openml.org/d/1068 |  |
| 1461 | bank-marketing | binary | 2 | 45211 | 17 | 88.302 | 11.698 | 7.55 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/1461 |  |
| 1464 | blood-transfusion-service-center | binary | 2 | 748 | 5 | 76.203 | 23.797 | 3.2 | 0 | 374 | Public | UCI CC BY 4.0 | https://www.openml.org/d/1464 |  |
| 1489 | phoneme | binary | 2 | 5404 | 6 | 70.651 | 29.349 | 2.41 | 0 | 1000 | Public | open; license not stated | https://www.openml.org/d/1489 | yes |
| 1494 | qsar-biodeg | binary | 2 | 1055 | 42 | 66.256 | 33.744 | 1.96 | 0 | 528 | Public | UCI CC BY 4.0 | https://www.openml.org/d/1494 | yes |
| 1510 | wdbc | binary | 2 | 569 | 31 | 62.742 | 37.258 | 1.68 | 0 | 284 | Public | UCI CC BY 4.0 | https://www.openml.org/d/1510 |  |
| 1590 | adult | binary | 2 | 48842 | 15 | 76.072 | 23.928 | 3.18 | 3620 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/1590 |  |
| 40701 | churn | binary | 2 | 5000 | 21 | 85.86 | 14.14 | 6.07 | 0 | 1000 | public | open; license not stated | https://www.openml.org/d/40701 |  |
| 40983 | wilt | binary | 2 | 4839 | 6 | 94.606 | 5.394 | 17.54 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/40983 |  |
| 40994 | climate-model-simulation-crashes | binary | 2 | 540 | 21 | 91.481 | 8.519 | 10.74 | 0 | 270 | Public | UCI CC BY 4.0 | https://www.openml.org/d/40994 |  |
| 11 | balance-scale | multi_low | 3 | 625 | 5 | 46.08 | 7.84 | 5.88 | 0 | 312 | Public | UCI CC BY 4.0 | https://www.openml.org/d/11 |  |
| 23 | cmc | multi_low | 3 | 1473 | 10 | 42.702 | 22.607 | 1.89 | 0 | 736 | Public | UCI CC BY 4.0 | https://www.openml.org/d/23 |  |
| 46 | splice | multi_low | 3 | 3190 | 61 | 51.881 | 24.044 | 2.16 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/46 |  |
| 40668 | connect-4 | multi_low | 3 | 67557 | 43 | 65.83 | 9.546 | 6.9 | 0 | 1000 | public | UCI CC BY 4.0 | https://www.openml.org/d/40668 |  |
| 54 | vehicle | multi_low | 4 | 846 | 19 | 25.768 | 23.522 | 1.1 | 0 | 423 | Public | UCI CC BY 4.0 | https://www.openml.org/d/54 |  |
| 1497 | wall-robot-navigation | multi_low | 4 | 5456 | 25 | 40.414 | 6.012 | 6.72 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/1497 |  |
| 40975 | car | multi_low | 4 | 1728 | 7 | 70.023 | 3.762 | 18.61 | 0 | 864 | Public | UCI CC BY 4.0 | https://www.openml.org/d/40975 |  |
| 188 | eucalyptus | multi_low | 5 | 736 | 20 | 29.076 | 14.266 | 2.04 | 95 | 368 | Public | open; license not stated | https://www.openml.org/d/188 |  |
| 182 | satimage | multi_low | 6 | 6430 | 37 | 23.81 | 9.72 | 2.45 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/182 |  |
| 469 | analcatdata_dmft | multi_low | 6 | 797 | 5 | 19.448 | 15.433 | 1.26 | 0 | 398 | Public | public domain | https://www.openml.org/d/469 |  |
| 40982 | steel-plates-fault | multi_low | 7 | 1941 | 28 | 34.673 | 2.834 | 12.23 | 0 | 970 | Public | UCI CC BY 4.0 | https://www.openml.org/d/40982 |  |
| 40984 | segment | multi_low | 7 | 2310 | 20 | 14.286 | 14.286 | 1.0 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/40984 |  |
| 40966 | MiceProtein | multi_mid | 8 | 1080 | 82 | 13.889 | 9.722 | 1.43 | 528 | 540 | Public | UCI CC BY 4.0 | https://www.openml.org/d/40966 |  |
| 28 | optdigits | multi_mid | 10 | 5620 | 65 | 10.178 | 9.858 | 1.03 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/28 |  |
| 32 | pendigits | multi_mid | 10 | 10992 | 17 | 10.408 | 9.598 | 1.08 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/32 |  |
| 14 | mfeat-fourier | multi_mid | 10 | 2000 | 77 | 10.0 | 10.0 | 1.0 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/14 |  |
| 307 | vowel | multi_mid | 11 | 990 | 13 | 9.091 | 9.091 | 1.0 | 0 | 495 | Public | UCI CC BY 4.0 | https://www.openml.org/d/307 |  |
| 40499 | texture | many_class | 11 | 5500 | 41 | 9.091 | 9.091 | 1.0 | 0 | 1000 | Public | open; license not stated | https://www.openml.org/d/40499 |  |
| 6 | letter | many_class | 26 | 20000 | 17 | 4.065 | 3.67 | 1.11 | 0 | 1000 | Public | UCI CC BY 4.0 | https://www.openml.org/d/6 |  |
