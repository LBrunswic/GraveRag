---
topic: JPmHC orthogonal hyper-connections + resnet-spectrum integration
agent: tabicl-expert
date: 2026-06-25
sources: [https://arxiv.org/abs/2602.18308, https://arxiv.org/html/2409.19606v1, resnet_spectrum/dispatch.py:compute_spectrum, resnet_spectrum/pipeline_matrix.py:compute_spectrum_kronecker, resnet_spectrum/pipeline_matrix.py:compute_spectrum_kronecker_ov, resnet_spectrum/signal_propagation_v2.py:compute_layerwise_parameters, resnet_spectrum/montecarlo.py:monte_carlo_multilayer, external/tabicl/src/tabicl/_model/layers.py:init_weights, plan:i-want-to-envision-silly-kay.md]
confidence: medium
---
# JPmHC orthogonal hyper-connections + resnet-spectrum integration

## Key take-aways
- **What JPmHC is.** Hyper-Connections (HC, arXiv 2409.19606) replace the single residual stream with an
  `n×d` "hyper hidden matrix" of `n` parallel streams; each layer aggregates the streams to one `d`-vector
  via a width-connection (`h0 = Amᵀ H`), runs the *unchanged* layer F at width `d`, scales the output back
  across streams (`B`), and mixes streams with an `n×n` matrix. Extra params are **O(n²), independent of d**;
  HC init reduces exactly to the Pre-Norm residual (`B=1`, `Am=e_(k mod n)`, dynamic terms zero)
  [2409.19606 §eq 2,6,7,14]. **JPmHC** (arXiv 2602.18308) constrains that mixer on operator-norm-bounded
  manifolds — bistochastic (Birkhoff), **Stiefel/orthogonal via a Cayley transform of a skew-symmetric param
  (orthogonality with no post-hoc normalization)**, and rank-p Grassmann — and adds a **free-probability
  analysis that predicts the Jacobian spectrum** to give "design rules for mixer selection." On ARC-AGI,
  **orthogonal > bistochastic** (faster convergence, higher accuracy, lower cost); the Grassmann rank-p
  variant tracks between, consistent with the spectral theory [2602.18308 abstract].
- **The exact mapping to resnet-spectrum.** The HC mixer is `A = A_q ⊗ I_p` with `q = n` streams,
  `p = d` width. The local library's Kronecker path takes the **n×n twist matrix `A_q` directly** and never
  forms the full product — the limiting Jacobian spectral density depends only on the eigenvalues of
  `A_qᵀA_q` and is independent of `p` (isotropic Gaussian noise in the `p` block, `p→∞`).
- **API answer (Q1): call the unified `compute_spectrum(A_q, sigma_sq, L, x_grid)`** and pass the **n×n
  twist matrix**, NOT `A_q ⊗ I_p`. `compute_spectrum` reads `q = A.shape[0]`; with `q=n>1` it auto-dispatches
  to the Kronecker solver (`compute_spectrum_kronecker` for L=1, `compute_spectrum_kronecker_ov` for L>1)
  [dispatch.py:`compute_spectrum`, `_dispatch_matrix_single`, `_dispatch_matrix_multi`]. The Kronecker variant
  **decomposes** the q⊗p structure (q×q solve, p-free); forming the full product would route to the scalar
  path and waste an O((np)³) dense solve. Our HC mixer is **identical across layers**, so even the L>1 OV
  entry point hits the cheap `all_identical` z₁-mapping branch (not the expensive non-commuting twisted
  S-transform) [pipeline_matrix.py:`compute_spectrum_kronecker_ov` lines 765-769].
- **The honest caveat (Q4).** TabICL blocks are **zero-init / ReZero** — `init_weights` zeros `attn.out_proj`
  and `linear2` (weights + biases) so at init every block branch outputs 0 and its Jacobian is **identity**
  [layers.py:354-360]. At init σ²≈0 ⇒ `J = (A_q⊗I)^L`; for **both** orthogonal and identity `A_q` all singular
  values = 1 ⇒ already perfectly isometric ⇒ **orthogonal cannot beat identity → NULL at toy depth**. The
  contrast only appears as σ² grows (the gate wakes during training) and with depth `L`. At TabICL's shallow
  config (row L=2, ICL L=4) Gate A is a near-tie; the `L∈{8,12}` extrapolation is the load-bearing signal.

## Pseudo-code
```python
import numpy as np
from resnet_spectrum import (compute_spectrum, compute_layerwise_parameters,
                             create_relu, monte_carlo_multilayer,
                             sinkhorn_knopp_bistochastic, random_bistochastic)
from scipy.integrate import trapezoid

def cayley(S):                      # skew S -> orthogonal (Stiefel), no exported helper
    I = np.eye(S.shape[0]); return np.linalg.solve(I + S, I - S)   # (I-S)(I+S)^-1

def make_mixer(kind, n, scale=1e-2, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "identity":            return np.eye(n)
    if kind == "cayley_near_I":       T = rng.standard_normal((n,n))*scale; return cayley(T - T.T)
    if kind == "haar_orthogonal":     Q,_ = np.linalg.qr(rng.standard_normal((n,n))); return Q
    if kind == "bistochastic_near_I": return sinkhorn_knopp_bistochastic(np.eye(n) + scale*rng.random((n,n)))
    if kind == "uniform_bistochastic":return np.ones((n,n))/n      # idempotent foil

def readouts(res, eps=0.05):         # res = SpectralResult; integrate over sv-density
    s, rho = res.sv_grid, res.sv_density
    pos = s > 1e-9
    s_lo, s_hi = s[pos & (rho > 0.01*rho.max())][[0,-1]]   # support edges
    kappa = s_hi / max(s_lo, 1e-12)
    m0    = trapezoid(rho[s < eps], s[s < eps])            # mass near zero
    logs  = np.log(s[pos]); w = rho[pos]
    E1 = trapezoid(w*logs, s[pos]); E2 = trapezoid(w*logs**2, s[pos])
    return dict(s_min=s_lo, s_max=s_hi, kappa=kappa, m0=m0, var_log_s=E2 - E1**2)

# ---- one pre-screen cell (mixer, n, L, sigma_sq) ----
relu = create_relu()
A_q  = make_mixer("cayley_near_I", n=4)
L, s2 = 4, 0.2
# Spec flow: derive ReLU-consistent per-layer effective variance from a weight std sigma_w ...
lr   = compute_layerwise_parameters(relu, sigma_w=1.0, A_matrices=A_q, L=L)  # -> lr.sigma_sq, lr.q
# ... but for ReZero the swept knob IS the effective residual variance, so drive directly:
x_grid = np.linspace(0.0, 4.0, 600)            # x = eigenvalues of J^T J (= s^2)
res    = compute_spectrum(A_q, [s2]*L, L, x_grid)   # n>1 -> Kronecker OV z1-mapping (identical layers)
stats  = readouts(res)

# ---- MC validation (Q3): linear mode is the clean self-consistent check ----
mc = monte_carlo_multilayer([A_q], [s2]*L, L, n_samples=200, p=64,
                            activation=None, seed=0)          # forms kron(A_q, I_64), N = n*64
emp_sq_sv = np.sort(mc.squared_singular_values.ravel())       # compare emp sv-density vs res.sv_density, L1<0.1
# ReLU cross-check once: activation=relu, q_variance_list=list(lr.q), sigma_sq = list(lr.e)=psi(q)  [sigma_w=1]
```

## Best practice
- **Use `compute_spectrum` (the unified public entry), pass `A_q` (n×n).** It resolves backend + scalar/matrix
  dispatch and forwards `eta` via `PipelineConfig().solver.eta`. Only drop to `compute_spectrum_kronecker_ov`
  directly if you need `method=`/`n_jobs=` (not forwarded by `compute_spectrum`); for our identical near-I
  mixers the defaults are correct and cheap.
- **Drive the sweep by the effective residual variance σ² directly** (`sigma_sq=[s2]*L`, `s2∈{1e-3…0.8}`):
  this is faithful to ReZero (the learned gate scales the branch, so σ² is the real knob) **and** matches the
  *linear* Monte-Carlo exactly, giving a clean per-cell L1<0.1 gate. Run `compute_layerwise_parameters(relu,
  sigma_w, A_q, L)` once per cell as the principled ReLU mapping (`sigma_sq = sigma_w²·psi(q)`) and to obtain
  `lr.q` (pre-activation variances) for the nonlinear MC cross-check.
- **MC-vs-theory matching gotcha.** The nonlinear MC builds `D = diag(phi'(√q·z))` with **sigma_w absorbed to
  1** (effective per-layer variance = `psi(q)`) [montecarlo.py:`_make_layer_matrix`]. To compare ReLU MC to
  theory you must feed `compute_spectrum` `sigma_sq = psi(q)` (i.e. `sigma_w=1` → `lr.e`) and pass
  `q_variance_list = list(lr.q)`. For the primary validation use **linear MC** (`activation=None`,
  `Y = A_q⊗I + √σ²·W`) — it matches `compute_spectrum(A_q, σ², L, ·)` with no ReLU bookkeeping.
- **Readouts:** edge of spectrum (s_min,s_max), **κ = s_max/s_min**, **m₀ = ∫₀^ε ρ_sv ds**, **Var[log s]** —
  all by trapezoid/simpson over `res.sv_density` (matching the library's scipy.integrate usage). Dynamical
  isometry ⟺ κ→1, m₀→0, Var[log s]→0. Cross-check each against the pooled empirical SVs from
  `monte_carlo_multilayer(..., p=64)`.
- **Compute is trivial:** the q×q solve is `n∈{2,4}` → milliseconds per cell, p-independent; the whole
  `mixer×n×L×σ²` grid is a CPU minutes-job. MC at `p=64`, `N=n·64≤256`, 200 samples is the only nontrivial
  cost and is what bounds wall-clock — keep `n_samples≤500`.

## Expectations
- **Predicted mixer ordering on κ/m₀/Var[log s] (worse → better):**
  `uniform-bistochastic ≪ bistochastic-near-I < {orthogonal/Cayley ≈ identity}` (the latter pair isometric).
  - **uniform-bistochastic `J/n` is idempotent** (`(J/n)²=J/n`) ⇒ `(A_q⊗I)^L` has a rank-1 deterministic part
    for **all L≥1** ⇒ `(n−1)` zero singular values ⇒ `m₀≈(n−1)/n`, `κ→∞` even at L=1. Robust guaranteed foil
    ("uniform-bistochastic visibly degrades").
  - **bistochastic-near-I** eigenvalues `(1, <1, …)` ⇒ `A_q^L` decays the non-Perron modes slowly ⇒ mild,
    **L-growing** degradation (intermediate).
  - **orthogonal/Cayley vs identity:** at σ²≈0 (zero-init) and small L they **tie** (both SVs=1). The
    orthogonal advantage — rotating/averaging accumulated noise across the n decoupled streams that an identity
    mixer leaves block-diagonal — **grows with L and with σ²**; it is latent at row L=2 / ICL L=4.
- **Gate A PASS** = orthogonal/Cayley ≥ identity on κ/m₀/Var[log s] at **L=4** AND the `L∈{8,12}` extrapolation
  shows orthogonal separating from identity AND uniform-bistochastic visibly degraded (reproducing the paper's
  ordering = pipeline-validity check). **Honest forecast:** at TabICL's shallow zero-init depth Gate A is most
  likely a **marginal pass / FAIL** at L=4 (a tie satisfies "≥" only trivially); the decisive evidence is the
  depth extrapolation. If the extrapolation shows a real orthogonal advantage only at L≥8, the correct call is
  **STOP at toy scale and recommend the deeper scale-up config** (ICL 8–12 blocks) as the only meaningful test —
  matching the spec's risk register ("HC doesn't help the shallow tiny model — High/likely").
- MC L1 < 0.1 vs theory is expected to hold comfortably in linear mode for `n∈{2,4}`, `L≤12`; the OV
  z₁-mapping can emit a convergence warning and interpolate at a few grid points for large L — treat >10%
  NaN-interpolated points as a soft fail and raise `eta`.

## DO / DON'T
- **DO** pass the **n×n twist `A_q`** to `compute_spectrum`; let it dispatch to the Kronecker solver.
- **DON'T** build `np.kron(A_q, np.eye(p))` and pass it to `compute_spectrum` — that forces the scalar (q=1)
  path and an O((np)³) dense solve for the same p-independent answer. (`np.kron` belongs ONLY inside
  `monte_carlo_multilayer`, which does it for you via `p=`.)
- **DO** sweep the **effective residual variance σ²** directly for the ReZero-faithful screen, and validate
  with **linear** MC at the same σ².
- **DON'T** compare ReLU MC to theory without setting `sigma_sq = psi(q)` (sigma_w=1) and
  `q_variance_list = lr.q` — the MC absorbs sigma_w into D, so a mismatched σ² breaks the L1 gate.
- **DO** treat L=4 as a likely tie and lean on the `L∈{8,12}` extrapolation + uniform-bistochastic degradation
  for the Gate-A decision.
- **DON'T** expect orthogonal to beat identity at init: zero-init/ReZero makes the init Jacobian exactly the
  identity, so there is no isometry gap to close until σ² grows and depth accumulates.
- **DON'T** edit `external/tabicl` — `layers.py` is a read-only contract; the HC modules live new-files-only in
  `tabicl_train/` per the integration plan.

## References
- arXiv 2602.18308 — *JPmHC: Dynamical Isometry via Orthogonal Hyper-Connections* (B. Sengupta et al.):
  manifold-constrained mixer (bistochastic / Stiefel-orthogonal-via-Cayley / Grassmann), free-probability
  Jacobian-spectrum design rules, orthogonal>bistochastic on ARC-AGI, Grassmann rank-p between.
  https://arxiv.org/abs/2602.18308
- arXiv 2409.19606 — *Hyper-Connections* (ByteDance): `n×d` hyper hidden matrix, depth/width connections,
  aggregate `h0=AmᵀH` → F → scale `B` → mix, O(n²) params independent of d, init = Pre-Norm residual.
  https://arxiv.org/html/2409.19606v1
- `resnet_spectrum/dispatch.py:compute_spectrum` (+ `_dispatch_matrix_single`/`_dispatch_matrix_multi`,
  `_resolve_backend`): unified entry, `q=A.shape[0]` dispatch; q>1 → Kronecker; q>1∧L=1 →
  `compute_spectrum_kronecker`, q>1∧L>1 → `compute_spectrum_kronecker_ov`.
- `resnet_spectrum/pipeline_matrix.py:compute_spectrum_kronecker` / `compute_spectrum_kronecker_ov` /
  `KroneckerDysonAdapter`: q×q twist-matrix solve (p-free); identical-layer `all_identical` z₁-mapping
  (`_z1_mapping_greens_ov`) vs heterogeneous non-commuting twisted S-transform.
- `resnet_spectrum/signal_propagation_v2.py:compute_layerwise_parameters(activation, sigma_w, A_matrices, L,
  v0=1.0, e0=None) -> LayerwiseResult(q,v,e,sigma_sq)`; `sigma_sq = sigma_w²·psi(q)`, recursion uses
  `frob_sq/p · v_prev` with `p=A_q.shape[0]=n`.
- `resnet_spectrum/montecarlo.py:monte_carlo_multilayer(A_list, sigma_sq_list, L, n_samples, p, activation,
  q_variance_list, seed)` + `_make_layer_matrix` (Kronecker `np.kron(A,I_p)`, `D=diag(phi'(√q·z))`,
  sigma_w absorbed=1) + `empirical_density`/`empirical_histogram`.
- `external/tabicl/src/tabicl/_model/layers.py:354-360` (`init_weights`): zeros `attn.out_proj.weight/bias`
  and `linear2.weight/bias` → ReZero/zero-init residual, Jacobian=identity at init.
- Integration plan (project context, not an external source):
  `/home/maxbrain/.claude/plans/i-want-to-envision-silly-kay.md` — Phase-1 spectrum pre-screen, mixer set,
  sweep, Gate A, and the new-files-only `tabicl_train/` seam.
