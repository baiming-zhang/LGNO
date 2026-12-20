# Local Gradient Neural Operator (LGNO)

PyTorch reference implementation, self-contained benchmark suite, ablation scripts, statistical verification, and per-seed numerical records for **Local Gradient Neural Operator (LGNO)** — a lightweight, bias-free, state-dependent local stencil architecture for PDE operator-response reconstruction and autonomous temporal evolution.

LGNO uses a shared micro-network $\Phi_{\boldsymbol{\theta}}$ to predict state-dependent stencil coefficients and contracts them directly against neighboring primary field values without additive output biases:

$$\widehat{\bm y}_i = \sum_{j \in \mathcal{S}(i)} \bm G_{i,j}^{\theta}(\mathbf z_i) \cdot \bm u_{i,j}$$

This factorization enforces exact zero-state equilibrium ($\widehat{\mathcal F}^{\theta}(\mathbf z^0)=\bm 0$), yields inspectable local weights compatible with optional derivative-moment projection, supports component folding across symmetric field channels, and empirically improves rollout stability via linear-in-value contraction.

---

## Ten-Benchmark Summary

Every benchmark compares LGNO against six pre-specified external neural baselines (`LOINN`, `Local MLP / MLPConv`, `GNO`, `FNO`, `CNO`, `DeepONet`) at equal or larger parameter count under identical splits and random seeds (`42–46`; complex weights counted as 2 real DOF). Rel. $L^2$ reports mean $\pm$ population SD on the primary unseen-IC or held-out evaluation.

| # | Benchmark | Grid | LGNO DOF | Rel. $L^2$ (%) | Runner-up | Welch $p$ / MW $p$ |
| :-: | :--- | :---: | :---: | :---: | :--- | :---: |
| 1 | 1D Analytic Laplacian | `64` | 51 | `0.299 ± 0.029` | Local MLP (`0.428%`) | `0.041` / `0.151` |
| 2 | 1D Dissipative Wave (RK4, 8 unseen ICs) | `256` | 588 | `14.044 ± 0.663` | DeepONet (`248.2%`, CNO med. `102.9%`) | `0.0022` / `0.0079` |
| 3 | 2D Analytic Laplacian | `32²` | 165 | `0.399 ± 0.134` | LOINN (`0.555%`) | `0.195` / `0.222` |
| 4 | 2D Burgers (1 field $\to$ 4 held-out fields) | `512²` | 233 | `25.816 ± 24.619` (med `20.675%`) | MLPConv (`42.75%`) | `0.244` / `0.151` |
| 5 | 2D Gross–Pitaevskii (folded, FP64) | `64²` | 370 | `4.810 ± 1.167` | CNO (`19.70%`) | `0.021` / `0.0079` |
| 6 | 2D Autonomous Navier–Stokes ($\omega$–$\psi$ RK4) | `32²` | 617 | `2.487 ± 0.249` | MLPConv (`3.421%`) | `0.013` / `0.0079` |
| 7 | 2D Gray–Scott (80 unseen-IC rollouts, $T=150$) | `64²` | 1,556 | `47.502 ± 9.876` (80/80) | LOINN (`53.83%`, 80/80) | `0.329` / `0.548` |
| 8 | 2D Saturable NLSE (FFT, 4 unseen ICs) | `24²` | 417 | `2.949 ± 0.529` | GNO (`7.299%`) | `0.00076` / `0.0079` |
| 9 | 3D Spectral Schrödinger (FFT, 4 unseen ICs) | `16³` | 655 | `18.901 ± 2.163` | GNO (`38.61%`) | `8.9e-7` / `0.0079` |
| 10 | 3D Discrete Graph Schrödinger (frames 1,000–4,999) | `16³` | 927 | `0.431 ± 0.088` | GNO (`8.104%`) | `0.00048` / `0.0079` |

*Statistical note:* Across the ten primary cohorts, LGNO achieves Welch $p < 0.05$ on **7/10**, exact two-sided Mann–Whitney $U$ $p < 0.05$ on **6/10**, and Holm–Bonferroni adjusted Welch $p < 0.05$ on **4/10** (Cases 2, 8, 9, and 10; at $n=5$, the minimum attainable exact Mann–Whitney $p$-value is `0.00794`, giving minimum 10-test Holm `0.0794 > 0.05`).

### Highlights of Additional Controls & Ablations

- **Case 6 (2D Autonomous Navier–Stokes):** Leads every training-trajectory budget $M \in \{1, 2, 4, 8\}$ over 20 unseen ICs (`0.0357 → 0.0101`) and every capacity tier `1k → 100k` DOF (`0.0235 → 0.0151` at `0.23–0.27 ms` GPU latency; a `1k`-DOF LGNO matches a `100k`-DOF LOINN).
- **Case 8 (2D Saturable NLSE):** Full 18-evaluation comparison including 7 closed-form OLS / spline regressions (with uniformly spaced knots on $[0, |\psi|_{\mathrm{tr},\max}]$ for the 26-param amplitude spline: `0.0039` future, `0.0076` unseen, `0.0135` `1.3×` OOD, `0.0107` RK4), weak-field equilibrium sweep (`1.0× → 0.01×`), multi-trajectory resampling, capacity scaling (`0.5k → 50k`), and factorial zero-calibrated MLP controls.
- **Additional diagnostics:** Unconfounded 1D cross-grid transfer (`N = 32 → 256`), 1D Wave $512 \times 512$ Jacobian stability spectra, 3D bidirectional capacity & weight-decay ablation, and 3D observation-noise robustness (Protocols A, B1, and B2).

---

## Repository Layout

```text
LGNO/
├── run_lgno.py                            # Unified CLI launcher
├── lgno_common.py                         # Case registry & argument forwarding
├── aligned_baseline_common.py             # Shared parameter-matched baseline architectures
├── matched_baselines_common.py            # Shared matched-capacity wrappers & real_dof()
├── run_ablations_and_audits.py            # FP64 OLS audits, Wave stability spectra & mechanism ablations
├── run_controls_and_scaling.py            # Zero-cal MLP controls, 20-IC resampling & capacity scaling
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
│   ├── generate_data.py                   # Periodic 64^2 optical/held-out dataset generator (Case 5)
│   ├── _lgno_impl.py                      # Folded LGNO architecture for Case 5
│   └── run_gpe_2d.py                      # Case 5 (FP64 Adam + L-BFGS, 5 seeds)
├── 2D Navier-Stokes/
│   └── run_autonomous_ns_2d.py            # Case 6 (autonomous FFT vorticity-streamfunction RK4)
├── 2D Gray-Scott/
│   ├── gray_scott_core.py
│   └── run_gray_scott.py                  # Case 7 (FP32, q = u - 1, T = 150)
├── 2D Saturable Nonlinear Schrodinger/
│   └── run_snlse_2d.py                    # Case 8 (18-evaluation comparison + --low-amp sweep)
├── 3D Spectral Schrodinger/
│   ├── schrodinger_3d_core.py
│   ├── run_spectral_schrodinger.py        # Case 9 (matched-DOF + capacity ablation)
│   └── run_noise_robustness.py            # Observation-noise robustness (Protocols A, B1, B2)
├── 3D Schrodinger (Perturbed Harmonic)/
│   ├── generate_data.py                   # Discrete 7-pt 16^3 dataset generator (Case 10)
│   └── run_discrete_schrodinger_3d.py     # Case 10 (folded 7-pt LGNO, held-out frames 1000-4999)
└── results/                               # Cleaned per-seed JSON records for all tables
```

---

## Installation

Minimal runtime dependencies (no plotting packages required):

```bash
pip install -r requirements.txt
```

Requires `numpy>=1.24`, `scipy>=1.10`, and `torch>=2.1` (CUDA recommended for 2D/3D dynamical benchmarks).

---

## Reproducing Benchmarks and Diagnostics

List all registered tasks:

```bash
python run_lgno.py --list
```

Generate datasets for the file-backed cases (Cases 4, 5, and 10):

```bash
python "2D Burgers/generate_data.py"
python "2D Gross-Pitaevskii/generate_data.py"
python "3D Schrodinger (Perturbed Harmonic)/generate_data.py"
```

Run any benchmark, ablation, control suite, or statistical verification (append `--help` after any key for native options):

```bash
# Cases 1 & 3: 1D / 2D Analytic Laplacian (Adam + L-BFGS) & 1D cross-grid transfer
python run_lgno.py laplacian-1d-2d

# Case 2: 1D Dissipative Wave & frozen-weight integrator/step-size sweep
python run_lgno.py wave-1d
python run_lgno.py wave-1d --integrator-sweep

# Case 4: 2D Burgers (512x512, 5 seeds)
python run_lgno.py burgers-2d --train-data "2D Burgers/dataset/train" --test-data "2D Burgers/dataset/test"

# Case 5: 2D Gross-Pitaevskii (64x64, FP64 Adam + L-BFGS, 5 seeds)
python run_lgno.py gpe-2d-folded --train-data "2D Gross-Pitaevskii/train/train_dataset.pt" --test-data "2D Gross-Pitaevskii/test/test_dataset.pt"

# Case 6: 2D Autonomous Navier-Stokes (32x32 vorticity-streamfunction RK4)
python run_lgno.py navier-stokes-2d

# Case 7: 2D Gray-Scott (64x64, 5 seeds)
python run_lgno.py gray-scott-2d

# Case 8: 2D Saturable NLSE (24x24 FFT, 18 evaluations + weak-field sweep)
python run_lgno.py snlse-2d
python run_lgno.py snlse-2d --low-amp

# Case 9: 3D Spectral Schrodinger (5-seed main; 3-seed capacity & noise sweeps)
python run_lgno.py spectral-schrodinger-3d
python run_lgno.py spectral-schrodinger-3d --with-capacity-ablation --seeds 42 43 44
python run_lgno.py noise-robustness-3d --seeds 42 43 44

# Case 10: 3D Discrete Graph Schrodinger (held-out frames 1000-4999)
python run_lgno.py perturbed-harmonic-3d --train-data "3D Schrodinger (Perturbed Harmonic)/dataset/train" --test-data "3D Schrodinger (Perturbed Harmonic)/dataset/test"

# Exact FP64 OLS audits, Wave Jacobian diagnostics & mechanism ablations (Tables D.3, D.9)
python run_lgno.py ablations-audits --discrete-data "3D Schrodinger (Perturbed Harmonic)/dataset"

# Zero-cal MLP controls, 20-IC resampling & multi-capacity scaling (Tables D.10-D.12)
python run_lgno.py controls-scaling --part all

# Verify independent Welch / Mann-Whitney / Holm-Bonferroni statistics against saved JSON
python run_lgno.py statistics --check
```

---

## Saved Numerical Records (`results/`)

| File | Contents |
| :--- | :--- |
| `results/cases_1_3_6_10_and_sweeps.json` | Cases 1, 3, 6, Case 10 LGNO, Case 8 OLS/spline audits, 1D cross-grid transfer, 1D Wave integrator sweep |
| `results/laplacian_weights.json` | Learned 1D/2D dimensionless stencil weights and state-dependent SD (Table D.4) |
| `results/case2_wave1d_baselines_5seed.json` | Case 2 (1D Dissipative Wave) 5-seed external baselines |
| `results/case4_burgers2d_5seed.json` | Case 4 (2D Burgers) 5-seed all-7 cohort |
| `results/case5_gpe_and_case10_baselines.json` | Case 5 (2D GPE), Case 7 LGNO (`h=20`), Case 10 5-seed external baselines |
| `results/case7_gray_scott_baselines_5seed.json` | Case 7 (2D Gray–Scott) 5-seed external baselines |
| `results/case8_snlse_and_audits_5seed.json` | Case 8 (2D SNLSE) 18-evaluation comparison (Table D.5), OLS audits & Wave Jacobian diagnostics |
| `results/case8_snlse_lowamp_zero.json` | Case 8 weak-field (`1.0× → 0.01×`) and 200-step `0.1×` RK4 sweep (Table D.6) |
| `results/case9_spectral3d_and_ablations_5seed.json` | Case 9 (3D Spectral Schrödinger) & 1D Wave / 3D mechanism ablations |
| `results/case9_3d_capacity_ablation_3seed.json` | Case 9 bidirectional capacity & AdamW weight-decay ablation (Table D.7) |
| `results/case9_3d_noise_robustness_3seed.json` | Case 9 observation-noise robustness, Protocols A, B1 & B2 (Table D.8) |
| `results/case10_ols_and_case8_envelope.json` | Case 10 exact FP64 7-pt OLS ceilings (`8.89e-8`) & Case 8 $|\psi|$ amplitude envelope |
| `results/controls_zero_cal_mlp.json` | Factorial zero-state-consistent MLP controls, Cases 2 & 8 (Table D.10) |
| `results/resampling_20ic_cases6_8.json` | Independent multi-trajectory resampling over 20 unseen ICs, Cases 6 & 8 (Table D.11) |
| `results/capacity_scaling_cases6_8.json` | Multi-capacity scaling (`0.5k–100k` DOF) & GPU latency, Cases 6 & 8 (Table D.12) |
| `results/statistical_tests.json` | Welch $t$-tests, exact Mann–Whitney $U$ tests, 95% CIs & Holm–Bonferroni $p$-values |

---

## License

See [LICENSE](LICENSE).
