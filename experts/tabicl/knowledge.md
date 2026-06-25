# tabicl-expert knowledge base

**Scope:** TabICLv2 / TabICL / TabPFN family — benchmark reproduction (TabArena, TALENT) with released
weights, training a small model from scratch on synthetic data (nanotabicl + nanoTabPFN-speedrun), row
embedding extraction (CLS forward hook), fine-tuning, and serving inference.

## Summary (what this expert currently knows)
_Seeded from project research; deepen with `seek_knowledge`._
- Paper: arXiv 2602.11139 (TabICLv2, SODA/Inria, ICML 2026). Repo: github.com/soda-inria/tabicl
  (`pip install tabicl`, v2.1.1 installed). v2 inference code + weights released; v2 pretraining code not
  yet released; v1 pretraining + synthetic data gen public. Minimal v2 reimpl: github.com/soda-inria/
  nanotabicl (arch + nanoprior, no training loop → use nanoTabPFN/speedrun loop).
- Architecture: column-wise embedding → row-wise attention (row embedding = CLS, pre-target) → ICL
  transformer. Full pretraining ≈24.5 H100-80GB-GPU-days (stage1 ~20 + stage2 ~2.5 + stage3 ~2; v2 uses
  Muon, not AdamW) — out of scope. Embeddings: no public API; CLS forward hook per arXiv 2511.14276; not
  cross-table comparable.
- **Embedding hook point (verified):** the 512-d per-row embedding is the output of
  `clf.model_.row_interactor` (`tabicl._model.interaction.RowInteraction`, the `representations` tensor of
  shape `(B, T, C*E)=(B,T,512)`), produced BEFORE `clf.model_.icl_predictor`. Released v2 config:
  `embed_dim=128, row_num_cls=4` → 512; arXiv 2511.14276 cross-confirms dim=512. Hook
  `clf.model_.row_interactor.register_forward_hook(...)` with `n_estimators=1` (private/unofficial API;
  context-dependent embeddings). nanotabicl equivalent: `model.py:NanoTabICLv2.forward` line
  `emb = self.row_ln(emb).flatten(-2,-1)`.
- **Benchmark claim reproduced (subset, verified 2026-06-22):** released TabICLv2 weights, defaults,
  NO tuning, on 8 OpenML datasets (4 clf + 4 reg, subsampled ≤6000 rows) → **best average rank 1.125**
  vs RandomForest 2.250 / HistGradientBoosting 2.625; #1 on **7/8** (only loss: credit-g ROC-AUC by a
  hair). Matches the paper's avg-rank framing. **Total ≈48 s** on the 4090; TabICL ~1.2–6 s/dataset
  (jannis multiclass slowest), sklearn baselines <0.3 s. Code+results: `experts/tabicl_repro/`. Recipe:
  pick stable OpenML data_ids (credit-g 31, phoneme 1489, qsar-biodeg 1494, jannis 41168, cpu_act 197,
  houses 537, wine_quality 287, abalone 44956); probe metadata with
  `openml.datasets.get_dataset(id, download_data=False)`; shared preproc (ordinal-encode cats,
  median-impute NaNs) so RandomForest works; rank by ROC-AUC(binary)/balanced-acc(multiclass)/R²(reg).
  Gotcha: `tabicl.__version__` raises (use `importlib.metadata.version`); regressor ckpt
  `tabicl-regressor-v2-20260212.ckpt` auto-downloads on first `TabICLRegressor.fit`.
- **Training our own (verified end-to-end, ran a real bounded job 2026-06-22):** the cloned `tabicl`
  repo SHIPS a single-GPU-capable trainer `python -m tabicl.train` (`tabicl/train/_run.py:Trainer` +
  `tabicl/prior/_dataset.py:PriorDataset`, `prior_type=mix_scm`) — **v1** pre-training code training the
  **v2 architecture** class (v2 prior/protocol unreleased). Lowest-effort path. Our small (`embed_dim=64`,
  col 2/row 2/icl 4) = **2,571,882 params** (256-d row emb); released ≈27.6M. Code in `tabicl_train/`
  (`train_small.py` runner + `config.md` + `README.md`). Predict helper: `serve/tabicl_predict.py`
  (`TabICLPredictor`, sklearn fit/predict; `checkpoint="auto"` → latest `tabicl_train/checkpoints/` else
  released; validated: released weights → iris acc 0.983).
  - **CRITICAL GOTCHA:** `python -m tabicl.train` with installed `tabicl==2.1.1` defaults **fails on step 1**
    — `AssertionError: d is not supported when feature grouping is enabled.` The v1 `Trainer.build_model`
    doesn't expose `col_feature_group`, so it inherits the v2 default `"same"` (grouping ON), but the v1
    loop passes `d` (per-table feature counts) → TabICL asserts `d is None`. FIX: subclass `Trainer` and set
    `col_feature_group=False` in `model_config` (done in `train_small.py:SmallTrainer`). Saved into the ckpt
    `config`, so `TabICLClassifier(model_path=...)` reloads the matching arch. (Differs from released, which
    uses `"same"`.)
  - **Install extras:** `pip install "tabicl[pretrain]"` pulls `xgboost` (3.2.0; used by the v1 prior),
    `wandb` (0.27.2) + git/protobuf/sentry deps; `transformers` (LR schedules) was already present. Set
    `--wandb_log False` (default in our runner) to skip wandb.
  - **Measured step time / wall-clock (RTX 4090 Laptop 16 GB, fp16+amp):** batch_size 64 → ~5.0 s/step
    (32 micro-batches); **batch_size 32 → ~2.4 s/step avg (chosen)**, high variance (~1.2-2.7) because
    `max_seq_len 1024` is sampled per step and ICL attention is O(T²). 3000 steps ≈ **~2 hours** (a 12-step
    probe under-estimated at ~2.1 s/step). VRAM ≈3.7 GB for the training process (safe alongside a concurrent
    GPU sprint). ~2.57M-param model builds instantly; startup <10 s. Shorten via lower `--max_steps` or
    `--max_seq_len 512`.
  - **CPU prior gen is NOT the bottleneck** (corrects the prior hypothesis): with `DataLoader(num_workers=1,
    prefetch_factor=4)` the `mix_scm` generation overlaps the GPU step (`prior_time` often reported as 0).
    The GPU forward/backward dominates. Keep `--prior_device cpu` (frees VRAM); a disk dump / `--prior_device
    cuda` are unnecessary at this batch size.
  - Learning signal: synthetic-task `accuracy` climbs and `ce` falls from ~2.3 within ~50 steps. A 50-step
    smoke ckpt still predicts at chance on iris transfer (0.333) — too few steps; evaluate a fuller ckpt.
  - Alt path B (closest to v2 prior): nanotabicl `NanoTabICLv2`+nanoprior + adapted nanoTabPFN/speedrun
    loop (needs glue). Not needed for the demo.
- **S8/S9 decisions (2026-06-23 seek_knowledge):**
  - **Prior for the S9 sweep: keep v1 `mix_scm`** (what `train_small.py` uses) so model size is the only
    varied axis and we reuse the turnkey `python -m tabicl.train` loop + ckpt→sklearn bridge + MLflow.
    At 3000 steps the prior isn't the dominant axis. Caveat to write honestly: the paper shows the v1
    prior **fails** the v2 arch *at full scale* (val loss degrades; the v2 prior is the **largest** single
    ablation effect, ~>200 Elo) — so the gap to the released ~27.6M anchor conflates **size+steps+prior**,
    not size alone. Switching to the v2 nanoprior is a real glue cost (nanotabicl has no loop / no sklearn
    iface / no `TabICLClassifier` bridge). Curriculum for context: stage1 500K@1024, stage2 40K@400–10240,
    stage3 10K@400–60K, ~35M synthetic datasets.
  - **Row-embedding aggregation:** canonical = **force `n_estimators=1` + fixed `random_state`** + hook
    `row_interactor` (deterministic; `rag/embed/tabicl_adapter.py` already does this). Each ensemble
    member is a different feature-shuffle/normalization view → different 512-d vectors; if robustness
    wanted, **average L2-normalized per-member vectors** (mirrors 2511.14276's TabPFN "average per
    component"). Don't hand-feed `model_`; route through `fit/predict` for official `EnsembleGenerator`
    preprocessing; L2-normalize; freeze context+seed (context-dependent, not cross-table comparable).
  - **`TabICLUnsupervised`** (importable via `__getattr__`): `fit/score_samples(n_permutations=4)/
    impute(temperature,n_iterations)/generate(temperature)`; chain-rule density (higher=more normal).
    **Exploratory only** (anomaly / data-quality / `impute` missing cells), **default OFF**, A/B-measure —
    NOT a retrieval-channel revival (S5 locked that OFF). Temper anomaly hopes: 2511.14276 found TabICL
    *embeddings* lose to TableVectorizer on ADBench outlier detection (the density is a different method,
    still worth a small probe vs IsolationForest). It's expensive (one conditional per feature × perms ×
    estimators) → per-table, capped context, on `node1`.

- **S9 size sweep LAUNCHED (2026-06-23):** 3 NEW trained sizes spanning ~0.5M→~20M, varying ONLY the arch
  knobs, EVERYTHING else identical to the step-3000 config (mix_scm, max_steps 3000, bs 32, micro 2,
  max_seq 1024, max_classes 10, lr 1e-4 cosine_warmup, seeds 42, col_feature_group=False). Exact param
  counts (built via `tabicl_train/count_params.py`, which mirrors `SmallTrainer.build_model`):
  - **535,194** (~0.535M): `embed_dim 32, col2/row2/icl3, nhead c4/r4/i4, col_inds 64, row_cls 4, ff 2`
  - **8,093,914** (~8.09M): `embed_dim 96, col2/row2/icl6, nhead c4/r4/i6, ...`
  - **20,756,106** (~20.76M): `embed_dim 128, col2/row2/icl9, nhead c4/r4/i4, ...`
  (validation: helper reproduces small=2,571,882 and released-shape grouping-off=27.55M ≈ the ~27.6M anchor.)
  Trained points on the curve = {0.535M, **2.57M = existing step-3000**, 8.09M, 20.76M}; released ~27.6M =
  no-train upper anchor. Driver `tabicl_train/run_sweep_node1.sh` (sequential, robust, MLflow exp
  **`tabcl-size-sweep`**, run names `sweep-<params>`, per-size `.markers/<tag>.{done,failed}` +
  `.sweep_all_done`); sizes in `tabicl_train/sweep_sizes.sh`; smoke `tabicl_train/smoke_sweep_node1.sh`.
  - **Smoke (node1, 25 steps each):** all built EXACT param counts; **peak VRAM 1775 / 3229 / 4619 MiB**
    (huge 24 GB headroom, no OOM, no trim needed); smoke s/step ≈ 2.49 / 2.05 / 2.22; **ETA(3000) ≈ 124 /
    103 / 111 min** → total sequential **~5.5–6.5 h** (widen smoke estimate for O(T²) seq-length variance).
  - **NEW timing refinement (corrects the earlier "GPU step dominates" note, which held for 2.57M):** at
    the **0.5M** size the GPU `train_time` is only ~0.25 s while `prior_time` is 1–4.6 s/step, so **CPU
    `mix_scm` prior generation becomes the per-step bottleneck** for tiny models (prefetch no longer fully
    hides it because the GPU step is so cheap). Step time is thus roughly size-INsensitive (~2–2.5 s) across
    the sweep — model size barely moves wall-clock at 3000 steps, only VRAM. Caveat for the S9 finding:
    accuracy is the axis of interest; all sizes are compute-matched on steps, not on FLOPs.

- **S9 size scaling RESOLVED (2026-06-23, eval through the S8 harness on node1):** all 4 trained sizes
  + the released anchor evaluated through the SAME 36-dataset OpenML-CC18 test-only suite, SAME seeds
  {0,1,2}, SAME n_estimators=8, SAME stratified support/query split (driver
  `tabicl_repro/run_size_scaling.py` reuses the S8 `run_spread_benchmark.py` primitives → apples-to-apples).
  540 runs, **`weights_unchanged=True` on all 540** (per-model param-checksum no-gradient assertion held).
  Runtime ~242 s on the 4090. MLflow exp **`tabcl-size-scaling`** (108 runs/model + 1 summary run;
  artifacts: curve png + md + json). **Measured trainable params** (runtime, matches nominal exactly):
  0.535M / 2.572M / 8.094M / 20.756M trained + **released 27,552,250**.
  - **Suite-mean primary (ROC-AUC binary / bal-acc multiclass):** 0.535M→**0.473**, 2.57M→**0.626**,
    8.09M→**0.592**, 20.76M→**0.686**; released anchor→**0.869**.
  - **VERDICT — accuracy DOES scale with size at our toy scale, and it is NOT seed noise.** Paired
    smallest→largest over the same 36 datasets = **+0.213** (SE 0.030 ≈ **7× SE**), larger model wins on
    **35/36 datasets**; the real across-**seed** noise floor is only **~0.013** (the earlier "within seed
    noise" read was a bug — it compared to the across-*dataset* spread ~0.25, not the seed std).
    **[SUPERSEDED by AUDIT A2, 2026-06-24]** This block's apparent "8.09M dip below 2.57M (0.592<0.626)" was
    a **training-recipe artifact**: the 2.57M point was the off-recipe `step-3000.ckpt`. Replaced by the
    on-recipe `p2019690` (2.02M→0.552), the curve is **strictly monotone increasing** (0.473→0.552→0.592→
    0.686). See the "S9 AUDIT A2 — RESOLVED" block below for the corrected curve + de-mixed breakdown.
  - **Minority-class recall collapse EASES monotonically with size:** mean min per-class recall
    0.100→0.256→0.301→0.317 (released 0.665) — clean monotone improvement, directly answering the S8
    minority-collapse follow-up.
  - **Gap to released:** best trained (20.76M, 0.686) sits **0.183** below the released anchor (0.869).
    Honest caveat: the anchor conflates size + steps + **v2 nanoprior** + data + scale (our trained
    points use v1 `mix_scm`, 3000 steps) — it is a reference ceiling, NOT the endpoint of the trained
    curve. Artifacts: `tabicl_repro/results/size_scaling.{md,json,png}`. The driver supports
    `--reaggregate <json>` to regenerate verdict/plot/report/MLflow-summary from saved runs (CPU-only,
    no GPU, no re-inference) — used to correct the noise-floor metric without re-running.

- **S9 AUDIT A2 — RESOLVED 2026-06-24: the "8.09M dip" WAS a training-recipe confound; CONFIRMED.** The
  audit found 3 of the 4 trained curve points ({0.535M, 8.09M, 20.76M}, strictly monotone 0.473→0.592→
  0.686) came from `run_sweep_node1.sh`, but the ~2.57M point was the **off-recipe `step-3000.ckpt`**
  (standalone S2 `python -m tabicl.train` run, scored 0.626) — it sat ABOVE 8.09M and was the *only*
  source of non-monotonicity. FIX: trained a same-recipe sibling **`p2019690`** = `embed_dim 64,
  col2/row2/icl3, c4/r4/i4, col_inds 64, row_cls 4, ff 2` → **2,019,690 params** (embed_dim 64 sits
  between the 32→icl3/p535194 and 96→icl6/p8093914 points; icl3 lands in 2.0–2.6M, deliberately distinct
  from step-3000's embed_dim-64/icl4=2,571,882). Trained through the IDENTICAL pipeline (mix_scm, 3000
  steps, bs32/micro2, max_seq 1024, max_classes 10, lr 1e-4 cosine_warmup, fp16, seed 42,
  col_feature_group=False) via `SWEEP_SIZES_FILE=tabicl_train/sweep_sizes_p2019690.sh bash
  run_sweep_node1.sh` (new backward-compatible `SWEEP_SIZES_FILE` driver override; final train acc 0.679/
  ce 0.816). Smoke: built 2,019,690 exactly, peak 7952 MiB total, 2.02 s/step. ckpt
  `tabicl_train/checkpoints/sweep/p2019690/step-3000.ckpt`; MLflow train run `sweep-2019690` in exp
  `tabcl-size-sweep`.
  - **NEW monotone curve (re-eval through the SAME S8 harness, 540 runs, `weights_unchanged=True` on all
    540, runtime 242 s, exp `tabcl-size-scaling`):** suite-mean primary 0.535M→**0.473**, 2.02M→**0.552**,
    8.09M→**0.592**, 20.76M→**0.686**; released anchor→**0.869**. Step diffs **all positive**
    (+0.079/+0.040/+0.094) → **STRICTLY MONOTONE INCREASING** (the old curve was non-monotone only because
    the off-recipe 0.626 outranked 8.09M). Paired smallest→largest **+0.213** (SE 0.030, **35/36** wins) vs
    seed-noise floor 0.013. Min per-class recall also monotone: 0.100→0.166→0.301→0.317 (released 0.665).
    Gap best-trained→released = **0.183** (still conflates size+steps+v2-prior+data).
  - **De-mixed (17 binary ROC-AUC / 19 multiclass bal-acc):** binary 0.747→0.809→0.807→0.851→0.895
    (one −0.002 wobble at 8.09M, **well inside** the 0.013 seed-noise floor → effectively flat, not a real
    dip); multiclass 0.228→0.323→0.400→0.538→0.845 (**clean monotone**, the dominant driver of the size
    effect). So the headline mixed curve is strictly monotone and the only residual non-monotonicity is a
    statistically-zero binary wobble. **A2 CONFIRMED: the dip was an off-recipe artifact, not real
    fixed-step undertraining.** Artifacts regenerated: `tabicl_repro/results/size_scaling.{md,json,png}`
    (synced to laptop; new png copied to `report/figures/size_scaling.png`). NOTE: report prose in
    `report/sections/06_results.md`, `08_limitations.md`, `report.tex/md` still describes the OLD
    non-monotone "dip" and is now STALE — flagged for the report owner.

- **HC pre-screen onboarded (2026-06-25 seek_knowledge, NEW objective from `i-want-to-envision-silly-kay.md`):**
  JPmHC orthogonal Hyper-Connections (arXiv 2602.18308) replace the single residual stream with `n` streams
  mixed by an `n×n` matrix (cost O(n²), independent of width d), constrained orthogonal via a Cayley transform
  of a skew param (Stiefel, near-I init). The CPU Phase-1 spectrum pre-screen maps the mixer `A = A_q ⊗ I_p`
  (q=n streams, p=d) onto the local `resnet-spectrum` library: **call the unified `compute_spectrum(A_q,
  sigma_sq, L, x_grid)` passing the n×n twist `A_q` directly** — it auto-dispatches to the Kronecker solver
  (`compute_spectrum_kronecker` L=1 / `compute_spectrum_kronecker_ov` L>1), which decomposes the q⊗p structure
  (q×q solve, p-free); **never form `np.kron(A_q,I_p)`** (that forces the scalar O((np)³) path). Readouts κ, m₀,
  Var[log s] off `SpectralResult.sv_density`, validated by `monte_carlo_multilayer(...,p=64)` L1<0.1 (use
  **linear MC** for a clean per-cell check; ReLU MC needs `sigma_sq=psi(q)`, `q_variance_list=lr.q`). **Honest
  caveat:** TabICL is zero-init/ReZero (`layers.py:354-360` zeros out_proj+linear2) ⇒ init Jacobian = identity
  ⇒ orthogonal **cannot** beat identity at toy depth (row L=2/ICL L=4) ⇒ likely **Gate-A null**; the decisive
  signal is the `L∈{8,12}` extrapolation + the idempotent uniform-bistochastic foil degrading (`(J/n)²=J/n`,
  m₀≈(n−1)/n for all L). See `entries/jpmhc-hyperconnections-resnet-spectrum--2026-06-25.md`.

## Scope coverage (2026-06-23, PM coverage analysis)
- **Code in scope:** `tabicl_train/` (train_small.py + SmallTrainer + config.md/README + run_node1.sh —
  small-model training, S9 size sweep), `serve/tabicl_predict.py` (ckpt→sklearn predict bridge; the
  model-agnostic harness entry point), `tabicl_repro/` (run_benchmark.py + results — S8 zero-shot
  harness extends this), `rag/embed/tabicl_adapter.py` (the **only** private-`_model` hook;
  n_estimators=1 + row_interactor + L2), `mlops/tracking.py` (MLflow wiring consumed by S8/S9),
  `external/{tabicl,nanotabicl,nanoTabPFN}` (prior/arch references). NOT in scope: RAG retrieval
  pipeline, ontology, query parser, finance corpus, FastAPI/web product.
- **Plan items in scope:** S1 (done), S2 (done), **S8 zero-shot accuracy-spread benchmark (lead)**,
  **S9 model-size scaling study (lead, with mlops)**. The S5 TabICL-retrieval-channel conclusion is
  locked OFF and is a constraint, not an open item.
- **Refined uncertainties warranting future research:** (a) ~~does size→accuracy show any trend at our
  toy scale (≥3 sizes) or is it seed-noise; where it plateaus vs the released anchor~~ **RESOLVED 2026-06-23:
  real upward trend (+0.213, 7× SE, 35/36 wins), not seed noise, but non-monotone (8.09M dip) and 0.183
  below the released anchor — see S9 RESOLVED block**; (b) `support_many_
  classes` behaviour + cost on letter/26-class for both released and `step-3000` (small model trained
  with `col_feature_group=False`, embed_dim 64); (c) per-class recall collapse pattern on minority/
  many-class (the S8 headline); (d) whether the v2 nanoprior helps even at toy scale (needs a glued loop
  + bridge — costly); (e) K-member embedding averaging vs n_estimators=1 (untested downstream); (f)
  whether `TabICLUnsupervised.impute`/`score_samples` move any measurable metric (exploratory, default
  OFF). See entries dated 2026-06-23.

## Open questions
- ~~TabArena & TALENT harness: how to run a small subset and which metric/ranking to compare to the paper.~~
  **Answered (2026-06-22):** used known OpenML data_ids via `fetch_openml`, single seeded stratified
  split, avg-rank over ROC-AUC/balanced-acc/R² — see `entries/benchmark-repro-subset--2026-06-22.md`.
  Remaining: scale to the real `tabarena` curated suite + add tuned/ensemble baselines + CV for a
  stronger bar than sklearn defaults.
- ~~Does `TabICLUnsupervised` (score_samples/impute/generate) help as a re-ranking signal?~~ **Answered
  (2026-06-23):** API confirmed (score_samples=density/outlier higher=normal, impute, generate). NOT a
  retrieval-channel revival (S5 locked that OFF) — frame as exploratory per-table anomaly/data-quality/
  imputation tooling, default OFF, A/B-measure before wiring. 2511.14276 found TabICL *embeddings* lose
  to TableVectorizer on ADBench outlier detection → temper expectations. See
  `entries/tabicl-unsupervised-reranking-signal--2026-06-23.md`. Open: does `impute` move retrieval
  recall on missing-field queries; does `score_samples` beat IsolationForest on our corpus.
- ~~With `n_estimators>1`, how should we aggregate the per-member row embeddings into one canonical
  vector?~~ **Answered (2026-06-23):** canonical = **force `n_estimators=1` + fixed `random_state`**
  (deterministic, what `tabicl_adapter.py` does); optional robustness = average L2-normalized per-member
  vectors (mirrors 2511.14276's TabPFN "average per component"); avoid calling `model_` directly. Go
  through `fit/predict` so the official `EnsembleGenerator` preprocessing runs; L2-normalize; freeze
  context+seed. See `entries/row-embedding-aggregation-nestimators--2026-06-23.md`. Open: does K-member
  averaging beat n_estimators=1 downstream (untested).
- ~~Actual wall-clock of the proposed small config on the RTX 4090 Laptop (CPU prior-gen is the bottleneck;
  is `--prior_device cuda` or a pre-generated disk dump faster?). Needs a timed smoke run.~~ **Answered
  (2026-06-22):** batch_size 32 → ~2.4 s/step avg (high variance), 3000 steps ≈ ~2 h, ≈3.7 GB VRAM. Prior gen is
  hidden by prefetch (NOT the bottleneck — GPU step dominates), so `--prior_device cpu` is best; disk dump /
  `cuda` prior unnecessary. Also found+fixed the `col_feature_group` step-1 assertion (see Summary).
- ~~Is the v1 `mix_scm` prior good enough for our demo, or is the v2 nanoprior materially better at small
  scale?~~ **Answered (2026-06-23):** for the **S9 sweep, keep `mix_scm`** (size = only varied axis;
  reuse turnkey loop + ckpt→sklearn bridge + MLflow). At 3000 steps the prior is not the dominant axis.
  BUT the paper shows the v1 prior **fails** the v2 arch *at full scale* (val loss degrades; new prior =
  largest ablation effect) → record honestly that the gap to the released anchor conflates size+steps+
  prior. Switching to nanoprior = real glue cost (no loop, no sklearn iface in nanotabicl). See
  `entries/nanoprior-vs-mixscm-small-scale--2026-06-23.md`.
- ~~**S9:** does held-out accuracy show any monotone trend over the 4 trained sizes {0.535M, 2.57M, 8.09M,
  20.76M} at our toy scale, or is it within seed noise, and where vs the ~27.6M released anchor?~~
  **RESOLVED (2026-06-23):** accuracy **does scale with size** and the effect is **far above seed noise**
  (paired smallest→largest +0.213 ≈ 7× SE, wins 35/36 datasets; seed-noise floor ~0.013) — but the curve is
  **NOT strictly monotone** (8.09M dips below 2.57M, consistent with undertraining the bigger model at a
  fixed 3000-step/prior budget). Min per-class recall improves **monotonically** with size. Best trained
  (20.76M=0.686) is **0.183** below the released anchor (0.869), which conflates size+steps+v2-prior+data.
  Evaluated through the S8 harness; exp `tabcl-size-scaling`; artifacts `tabicl_repro/results/size_scaling.*`.
  See the S9 RESOLVED block in the Summary. Remaining open: would equalizing the compute budget on FLOPs
  (scale steps with size) sharpen the curve into strict monotonicity, and does the v2 nanoprior close the
  gap to released at toy scale (both need new training runs).
- **S8 (new):** confirm released v2 `max_classes=10` and decide cap-vs-`support_many_classes=True` for
  letter/26-class (cost + does `step-3000` handle multiclass>its trained max gracefully?).

## Entries index
| Date | Topic | File | Confidence |
|---|---|---|---|
| 2026-06-22 | Per-row embedding extraction (column-then-row CLS hook) + minimal from-scratch training on 16GB | `entries/embeddings-and-small-training--2026-06-22.md` | high |
| 2026-06-22 | Benchmark claim reproduced on OpenML subset (released weights, no tuning → best avg rank) | `entries/benchmark-repro-subset--2026-06-22.md` | high |
| 2026-06-23 | Zero-shot accuracy-spread benchmark protocol (OpenML-CC18/TabArena, per-dataset + per-class, no-finetune assertion) | `entries/zeroshot-spread-benchmark--2026-06-23.md` | high |
| 2026-06-23 | v1 mix_scm vs v2 nanoprior at small scale — keep mix_scm for the S9 sweep; switching cost | `entries/nanoprior-vs-mixscm-small-scale--2026-06-23.md` | medium |
| 2026-06-23 | Row-embedding aggregation under n_estimators>1 (n_estimators=1 canonical / avg / model_) + preprocessing | `entries/row-embedding-aggregation-nestimators--2026-06-23.md` | high |
| 2026-06-23 | TabICLUnsupervised as exploratory anomaly/data-quality/imputation signal (NOT a retrieval revival) | `entries/tabicl-unsupervised-reranking-signal--2026-06-23.md` | medium |
| 2026-06-25 | JPmHC orthogonal hyper-connections → resnet-spectrum CPU pre-screen (compute_spectrum on n×n twist A_q; Gate-A null at zero-init toy depth) | `entries/jpmhc-hyperconnections-resnet-spectrum--2026-06-25.md` | medium |
