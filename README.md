# Local gradient neural operator for learning partial differential equations

PyTorch reference implementation, self-contained benchmark suite, ablation scripts, statistical verification, and per-seed numerical records for **Local gradient neural operator for learning partial differential equations** (**LGNO**).

LGNO uses a compact shared three-layer SiLU MLP $\Phi_{\boldsymbol{\theta}}$ to predict state-dependent stencil coefficients and applies them linearly to neighboring primary field values without an additive output bias:

$$\widehat{\bm y}_i = \sum_{j \in \mathcal{S}(i)} \bm G_{i,j}^{\theta}(\mathbf z_i) \cdot \bm u_{i,j}$$

This structure guarantees exact zero response at the zero state ($\widehat{\mathcal F}^{\theta}(\mathbf z^0)=\bm 0$), produces readable finite-difference-like weights compatible with optional derivative-moment constraints for cross-grid transfer, supports component weight sharing across symmetry-related channels (such as real and imaginary parts), and empirically stabilizes explicit RK4 time-stepping rollouts.

---

## Ten-Benchmark Summary

Every benchmark compares LGNO against six parameter-matched neural baselines (`Local MLP / MLPConv`, `LOINN`, `GNO`, `FNO`, `CNO`, and `DeepONet`), each having at least as many real-valued trainable parameters as LGNO (complex weights counted as 2 real parameters) under identical data splits and random seeds (`42–46`). Relative $L^2$ error reports five-seed mean $\pm$ population SD on the primary held-out or unseen-IC evaluation (Tables 1 and D.1 of the paper).

| # | Benchmark | Grid | LGNO Params | Rel. $L^2$ (%) | Best Baseline (%) | Welch $p$ / MW $p$ |
| :-: | :--- | :---: | :---: | :---: | :--- | :---: |
| 1 | 1D Analytic Laplacian | `64` | 51 | `0.299 ± 0.029` | Local MLP (`0.428`) | `0.041` / `0.151` |
| 2 | 1D Dissipative Wave (RK4, 8 unseen ICs) | `256` | 588 | `14.044 ± 0.663` | DeepONet (`248.2`, CNO med. `102.9`) | `0.0022` / `0.0079` |
| 3 | 2D Analytic Laplacian | `32²` | 165 | `0.399 ± 0.134` | LOINN (`0.555`) | `0.195` / `0.222` |
| 4 | 2D Burgers (1 field $\to$ 4 held-out fields) | `512²` | 233 | `25.816 ± 24.619` (med. `20.67`) | Local MLP (`42.75`) | `0.244` / `0.151` |
| 5 | 2D Gross–Pitaevskii (shared, FP64) | `64²` | 370 | `4.810 ± 1.167` | CNO (`19.70`) | `0.021` / `0.0079` |
| 6 | 2D Navier–Stokes ($\omega$–$\psi$ RK4) | `32²` | 617 | `2.487 ± 0.249` | Local MLP (`3.421`) | `0.013` / `0.0079` |
| 7 | 2D Gray–Scott (80 unseen-IC rollouts, $T=150$) | `64²` | 1,556 | `47.502 ± 9.876` (80/80) | LOINN (`53.83`, 80/80) | `0.329` / `0.548` |
| 8 | 2D Saturable Nonlinear Schrödinger (FFT, 4 unseen ICs) | `24²` | 417 | `2.949 ± 0.529` | GNO (`7.30`) | `0.00076` / `0.0079` |
| 9 | 3D Spectral Schrödinger (FFT, 4 unseen ICs) | `16³` | 655 | `18.901 ± 2.163` | GNO (`38.61`) | `8.9e-7` / `0.0079` |
| 10 | 3D Discrete Graph Schrödinger (frames 1,000–4,999) | `16³` | 927 | `0.431 ± 0.088` | GNO (`8.104`) | `0.00048` / `0.0079` |

*Statistical note:* Across the ten primary benchmarks, LGNO achieves Welch $p < 0.05$ on **7/10**, exact two-sided Mann–Whitney $U$ $p < 0.05$ on **6/10**, and Holm–Bonferroni adjusted Welch $p < 0.05$ on **4/10** (Cases 2, 8, 9, and 10; at $n=5$, the minimum attainable exact Mann–Whitney $p$-value is `0.00794`).

### Additional Controls, Scaling, and Supplementary Diagnostics

- **2D Navier–Stokes (Tables D.5–D.6):** Multi-trajectory resampling ($M \in \{1, 2, 4, 8\}$) over 20 unseen ICs (`0.0357 → 0.0101`) and model-size scaling (`~1k → ~100k` params, `0.0235 → 0.0151` at `0.23–0.27 ms` GPU inference; a `977`-parameter LGNO matches a `100,906`-parameter LOINN).
- **2D Saturable Nonlinear Schrödinger (Tables D.3–D.6, S.3):** 18-model comparison including 7 closed-form OLS/spline regressions (26-parameter amplitude spline with 16 uniformly spaced knots on $[0, |\psi|_{\mathrm{tr},\max}]$), 9 neural baselines (including single-step adapted PDE-Net and STENCIL-NET), 2 internal LGNO ablations, zero-state-subtracted MLP controls, weak-field sweep (`1.0× → 0.01×` and `0.1×` RK4), multi-trajectory resampling ($M \in \{1, 2, 4\}$), and model-size scaling (`~0.5k → ~50k` params).
- **Additional diagnostics (Table D.2, Supplementary Tables S.1–S.2, S.4–S.6):** Unconfounded 1D cross-grid transfer (`N = 32 → 256`), 1D Wave $512 \times 512$ Jacobian stability spectra and energy drift, 1D/2D analytic Laplacian stencil weight recovery, 3D capacity/weight-decay ablation, 3D observation-noise robustness (Protocols A, B1, and B2), and FP64 OLS / mechanism ablations.

---

## Repository Layout

```text
LGNO/
├── run_lgno.py                            # Unified CLI launcher
├── lgno_common.py                         # Case registry & argument forwarding
├── aligned_baseline_common.py             # Shared parameter-matched baseline architectures
├── matched_baselines_common.py            # Shared matched-capacity wrappers & real_dof()
├── run_ablations_and_audits.py            # FP64 OLS audits, Wave stability spectra & mechanism ablations
├── run_controls_and_scaling.py            # Zero-subtracted MLP controls, 20-IC resampling & capacity scaling
├── compute_statistics.py                  # Welch t-test, exact Mann-Whitney U & Holm-Bonferroni checker
├── 1D & 2D Analytic Laplacian/
│   └── run_laplacian_lbfgs.py             # Cases 1 & 3 + unconfounded 1D cross-grid transfer
├── 1D Dissipative Wave/
│   ├── wave_core.py
│   └── run_dissipative_wave.py            # Case 2 + frozen-weight Euler / Heun / RK4 sweep
├── 2D Burgers/
│   ├── generate_data.py                   # Synthetic 512^2 dataset generator (Case 4)
│   └── run_burgers_2d.py                  # Case 4 (5 seeds, 25k OneCycleLR)
├── 2D Gross-Pitaevskii/
│   ├── generate_data.py                   # Periodic 64^2 dataset generator (Case 5)
│   ├── _lgno_impl.py                      # Component-shared LGNO architecture for Case 5
│   └── run_gpe_2d.py                      # Case 5 (FP64 Adam + L-BFGS, 5 seeds)
├── 2D Navier-Stokes/
│   └── run_autonomous_ns_2d.py            # Case 6 (closed-loop FFT vorticity-streamfunction RK4)
├── 2D Gray-Scott/
│   ├── gray_scott_core.py
│   └── run_gray_scott.py                  # Case 7 (FP32, u - 1 shift, T = 150)
├── 2D Saturable Nonlinear Schrodinger/
│   └── run_snlse_2d.py                    # Case 8 (18-model comparison + --low-amp sweep)
├── 3D Spectral Schrodinger/
│   ├── schrodinger_3d_core.py
│   ├── run_spectral_schrodinger.py        # Case 9 (matched-DOF + capacity ablation)
│   └── run_noise_robustness.py            # Observation-noise robustness (Protocols A, B1, B2)
├── 3D Schrodinger (Perturbed Harmonic)/
│   ├── generate_data.py                   # Discrete 7-pt 16^3 dataset generator (Case 10)
│   └── run_discrete_schrodinger_3d.py     # Case 10 (shared 7-pt LGNO, held-out frames 1000-4999)
└── results/                               # Cleaned per-seed JSON records
```

---

## Installation

Minimal runtime dependencies (no plotting packages required):

```bash
pip install -r requirements.txt
```

Requires `numpy>=1.24`, `scipy>=1.10`, and `torch>=2.1` (CUDA recommended for 2D/3D benchmarks).

---

## Reproducing Benchmarks and Diagnostics

List all registered tasks:

```bash
python run_lgno.py --list
```

Generate datasets for the file-backed benchmarks (Cases 4, 5, and 10):

```bash
python "2D Burgers/generate_data.py"
python "2D Gross-Pitaevskii/generate_data.py"
python "3D Schrodinger (Perturbed Harmonic)/generate_data.py"
```

Run any benchmark, ablation, control suite, or statistical verification (append `--help` after any key for native options):

```bash
# Cases 1 & 3: 1D / 2D Analytic Laplacian (CPU, FP64 Adam + L-BFGS) & 1D cross-grid transfer (Tables D.1, D.2)
python run_lgno.py laplacian-1d-2d

# Case 2: 1D Dissipative Wave & frozen-weight integrator/step-size sweep (Table D.1)
python run_lgno.py wave-1d
python run_lgno.py wave-1d --integrator-sweep

# Case 4: 2D Burgers (512x512, 5 seeds, Table D.1)
python run_lgno.py burgers-2d --train-data "2D Burgers/dataset/train" --test-data "2D Burgers/dataset/test"

# Case 5: 2D Gross-Pitaevskii (64x64, FP64 Adam + L-BFGS, 5 seeds, Table D.1)
python run_lgno.py gpe-2d-folded --train-data "2D Gross-Pitaevskii/train/train_dataset.pt" --test-data "2D Gross-Pitaevskii/test/test_dataset.pt"

# Case 6: 2D Navier-Stokes (32x32 closed-loop vorticity-streamfunction RK4, Table D.1)
python run_lgno.py navier-stokes-2d

# Case 7: 2D Gray-Scott (64x64, 5 seeds, Table D.1)
python run_lgno.py gray-scott-2d

# Case 8: 2D Saturable NLSE (24x24 FFT, 18 models + weak-field sweep, Tables D.3, S.3)
python run_lgno.py snlse-2d
python run_lgno.py snlse-2d --low-amp

# Case 9: 3D Spectral Schrodinger (5-seed main; 3-seed capacity & noise sweeps, Tables D.1, S.4, S.5)
python run_lgno.py spectral-schrodinger-3d
python run_lgno.py spectral-schrodinger-3d --with-capacity-ablation --seeds 42 43 44
python run_lgno.py noise-robustness-3d --seeds 42 43 44

# Case 10: 3D Discrete Graph Schrodinger (held-out frames 1000-4999, Table D.1)
python run_lgno.py perturbed-harmonic-3d --train-data "3D Schrodinger (Perturbed Harmonic)/dataset/train" --test-data "3D Schrodinger (Perturbed Harmonic)/dataset/test"

# Exact FP64 OLS audits, Wave Jacobian diagnostics & mechanism ablations (Supplementary Tables S.1, S.6)
python run_lgno.py ablations-audits --discrete-data "3D Schrodinger (Perturbed Harmonic)/dataset"

# Zero-subtracted MLP controls, 20-IC resampling & multi-capacity scaling (Tables D.4-D.6)
python run_lgno.py controls-scaling --part all

# Verify independent Welch / Mann-Whitney / Holm-Bonferroni statistics against saved JSON
python run_lgno.py statistics --check
```

---

## Saved Numerical Records (`results/`)

| File | Contents |
| :--- | :--- |
| `results/cases_1_3_6_10_and_sweeps.json` | Cases 1, 3, 6, Case 10 LGNO, Case 8 OLS/spline audits, 1D cross-grid transfer (Table D.2), 1D Wave integrator sweep |
| `results/laplacian_weights.json` | Learned 1D/2D dimensionless stencil weights and state-dependent SD (Supplementary Table S.2) |
| `results/case2_wave1d_baselines_5seed.json` | Case 2 (1D Dissipative Wave) 5-seed external baselines (`LOINN`, `CNO`, `DeepONet`, `FNO`, `GNO`; LGNO and Local MLP live in `case9_spectral3d_and_ablations_5seed.json`) |
| `results/case4_burgers2d_5seed.json` | Case 4 (2D Burgers) 5-seed 7-model cohort |
| `results/case5_gpe_and_case10_baselines.json` | Case 5 (2D GPE), Case 7 LGNO (`hidden=20`), Case 10 5-seed external baselines |
| `results/case7_gray_scott_baselines_5seed.json` | Case 7 (2D Gray–Scott) 5-seed external baselines (`LOINN`, `CNO`, `GNO`, `MLPConv`, `DeepONet`, `FNO`) |
| `results/case8_snlse_and_audits_5seed.json` | Case 8 (2D SNLSE) 18-model comparison (Table D.3), OLS audits (Table S.6) & Wave Jacobian diagnostics (Table S.1) |
| `results/case8_snlse_lowamp_zero.json` | Case 8 weak-field (`1.0× → 0.01×`) and 200-step `0.1×` RK4 sweep (Supplementary Table S.3) |
| `results/case9_spectral3d_and_ablations_5seed.json` | Case 9 (3D Spectral Schrödinger) & 1D Wave / 3D mechanism ablations (Supplementary Table S.6) |
| `results/case9_3d_capacity_ablation_3seed.json` | Case 9 capacity sweep & AdamW weight-decay ablation (Supplementary Table S.4: `fno3d_wd0` `37,250` params at `wd=0`, `wd=1e-2`, `wd=1e-1`, sub-LGNO `fno3d_tiny` `578` params, medium `fno3d_small` `4,010`, `lgno7_large`, and `mlp7_large`) |
| `results/case9_3d_noise_robustness_3seed.json` | Case 9 observation-noise robustness, Protocols A, B1 & B2 (Supplementary Table S.5) |
| `results/case10_ols_and_case8_envelope.json` | Case 10 exact FP64 7-pt OLS ceilings (`8.89e-8`, Table S.6) & Case 8 $|\psi|$ amplitude envelope |
| `results/controls_zero_cal_mlp.json` | Zero-state-subtracted MLP controls, Cases 2 & 8 (Table D.4) |
| `results/resampling_20ic_cases6_8.json` | Independent multi-trajectory resampling over 20 unseen ICs, Cases 6 & 8 (Table D.5) |
| `results/capacity_scaling_cases6_8.json` | Multi-capacity scaling (`0.5k–100k` params) & GPU latency, Cases 6 & 8 (Table D.6) |
| `results/statistical_tests.json` | Welch $t$-tests, exact Mann–Whitney $U$ tests, 95% CIs & Holm–Bonferroni $p$-values |

---

## License

See [LICENSE](LICENSE).
