# AdaSigBoost

**Adaptive Signal-Adaptive Gradient Boosting** (`AdaSigBoost`) is a closed-loop boosting framework that couples per-stage out-of-fold spectral filterbank optimization (PyTorch) with a fast C++17 / OpenMP histogram-tree and proximal group Elastic-Net solver (`pybind11`), exposed through a `scikit-learn`-compatible Python API.

[![CI](https://github.com/Vishal442005/AdaSigBoost/actions/workflows/ci.yml/badge.svg)](https://github.com/Vishal442005/AdaSigBoost/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Vishal442005/AdaSigBoost/blob/main/notebooks/AdaSigBoost_GPU_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Key Highlights

- **Closed-Loop Joint Adaptation (OOF Block 1 $\leftrightarrow$ Block 2):** Unlike decoupled pipelines (`DWT+LightGBM`, `VMD+CatBoost`, `MultiRocket+Ridge`), `AdaSigBoost` refines a compact parametric filterbank (Gabor-Morlet + Trend + Rational atoms) against out-of-fold second-order boosting residuals at each stage.
- **Exact Group-Sparse Mode Pruning in C++17/OpenMP:** Block 2 fits mode-specific histogram trees alongside block-coordinate proximal group Elastic-Net shrinkage ($\ell_1 / \ell_2$), automatically pruning distractor spectral bands.
- **Calibrated & Causal Mode Attribution:** Achieves the lowest average rank (`5.125`, Friedman $p = 0.0283$) across 17 baselines on 8 multi-domain datasets, lower mean ECE (`0.0824`) and Brier (`0.1717`) than competing high-rank ensembles, and verified causal Deletion/Insertion mode faithfulness on CWRU bearing and ECG5000 signals.
- **Scikit-Learn Native API:** Drop-in `AdaSigBoostClassifier` and `AdaSigBoostRegressor` for both univariate `(N, T)` and multivariate `(N, C, T)` time series with optional auxiliary tabular features.

---

## Installation

Install the prebuilt Linux `cp310` wheel from [GitHub Releases](https://github.com/Vishal442005/AdaSigBoost/releases) or build directly from source (requires a C++17 compiler, OpenMP, and CMake):

```bash
# Option A: Install prebuilt wheel (Linux Python 3.10)
pip install https://github.com/Vishal442005/AdaSigBoost/releases/download/v0.1.2/adasigboost-0.1.2-cp310-cp310-linux_x86_64.whl

# Option B: Build and install from source
git clone https://github.com/Vishal442005/AdaSigBoost.git
cd AdaSigBoost
pip install --no-build-isolation .
```

Minimal Python quickstart:

```python
import numpy as np
from adasigboost import AdaSigBoostClassifier

rng = np.random.default_rng(42)
X = rng.normal(size=(120, 2, 256))
y = (X[:, 0, :].std(axis=1) > 1.0).astype(int)

clf = AdaSigBoostClassifier(n_estimators=20, n_modes=6, random_state=42).fit(X, y)
probs = clf.predict_proba(X)
```

---

## 1-Minute Reproducible Benchmark

Run `python examples/benchmark_1min.py` on CPU (~11s total) to compare `AdaSigBoost` against raw `LightGBM` and `DWT+LightGBM` on the synthetic colored-noise regime (`N=600`, `T=512`, `SNR=15 dB`):

```text
Model                |  Fit(s) | Infer(ms/ex) | Test RMSE | Test R^2
--------------------------------------------------------------------
AdaSigBoost          |   10.23 |        4.149 |    0.8696 |   0.8797
LightGBM (Raw)       |    0.18 |        0.007 |    2.1121 |   0.2906
DWT+LightGBM         |    0.05 |        0.110 |    1.9355 |   0.4043

AdaSigBoost Mode Deletion R^2 AUC (lower = sharper causal drop): 0.3631
```

Raw GBDTs and fixed DWT features stall below $R^2 = 0.41$ when discriminative chirps and damped transients co-occur with colored noise, whereas closed-loop filter adaptation reaches $R^2 = 0.8797$ with sharp mode-deletion faithfulness (`0.3631`).

---

## Multi-Domain Benchmark (8 Datasets × 17 Models)

All results below are measured across multi-seed cross-validation folds in [`results/real_benchmark.json`](results/real_benchmark.json). Primary metrics are Accuracy ($\uparrow$) on `ECG5000`, `Epilepsy`, `cwru_bearing`, `InsectWingbeatSound`; AUROC ($\uparrow$) on `eeg_eyestate`, `Wafer`, `FordA`; and MAE ($\downarrow$) on `etth1_energy`.

| Model | `ECG5000` (Acc $\uparrow$) | `eeg_eyestate` (AUROC $\uparrow$) | `Epilepsy` (Acc $\uparrow$) | `cwru_bearing` (Acc $\uparrow$) | `Wafer` (AUROC $\uparrow$) | `etth1_energy` (MAE $\downarrow$) | `FordA` (AUROC $\uparrow$) | `InsectWingbeat` (Acc $\uparrow$) | Avg Rank $\downarrow$ | Mean ECE $\downarrow$ | Mean Brier $\downarrow$ | Mean Train (s) | Mean Infer (ms/ex) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AdaSigBoost** | 0.936 ± 0.003 | 0.599 ± 0.045 | 0.971 ± 0.010 | **1.000 ± 0.000** | 0.996 ± 0.004 | 4.255 ± 0.343 | 0.950 ± 0.025 | 0.584 ± 0.023 | **5.125** | 0.0824 | **0.1717** | 9.86 | 3.986 |
| `InceptionTime` | 0.941 ± 0.012 | 0.519 ± 0.085 | 0.978 ± 0.015 | **1.000 ± 0.000** | **0.999 ± 0.001** | 8.507 ± 2.625 | **0.971 ± 0.008** | 0.595 ± 0.082 | 6.000 | 0.1119 | 0.1940 | 31.52 | 0.864 |
| `MultiRocket+LightGBM` | 0.944 ± 0.000 | 0.509 ± 0.029 | 0.938 ± 0.010 | **1.000 ± 0.000** | **0.999 ± 0.001** | 5.495 ± 1.340 | 0.968 ± 0.005 | 0.655 ± 0.020 | 6.125 | 0.0987 | 0.1783 | 2.18 | 1.615 |
| `MultiRocket+Ridge` | **0.949 ± 0.005** | 0.489 ± 0.024 | 0.953 ± 0.005 | **1.000 ± 0.000** | **1.000 ± 0.000** | 6.558 ± 1.043 | 0.917 ± 0.011 | 0.636 ± 0.009 | 7.125 | 0.2711 | 0.2590 | 0.92 | 1.890 |
| `PatchTST` | 0.931 ± 0.007 | 0.570 ± 0.040 | **0.989 ± 0.009** | **1.000 ± 0.000** | 0.994 ± 0.004 | 6.826 ± 1.132 | 0.923 ± 0.024 | 0.512 ± 0.009 | 7.500 | 0.0952 | 0.1971 | 8.70 | 0.194 |
| `LightGBM` | 0.935 ± 0.004 | 0.522 ± 0.062 | 0.942 ± 0.010 | 0.892 ± 0.106 | **0.999 ± 0.001** | 4.861 ± 1.738 | 0.696 ± 0.003 | 0.669 ± 0.014 | 8.125 | 0.1297 | 0.2295 | 0.93 | 0.021 |
| `CatBoost` | 0.935 ± 0.007 | 0.580 ± 0.039 | 0.938 ± 0.013 | 0.891 ± 0.105 | **0.999 ± 0.001** | 5.460 ± 2.034 | 0.700 ± 0.033 | 0.675 ± 0.005 | 8.312 | 0.0992 | 0.2187 | 3.75 | 0.014 |
| `XGBoost` | 0.935 ± 0.004 | 0.529 ± 0.048 | 0.920 ± 0.005 | 0.843 ± 0.057 | 0.998 ± 0.002 | 5.068 ± 1.917 | 0.721 ± 0.021 | **0.676 ± 0.011** | 8.562 | 0.1154 | 0.2314 | 2.09 | 0.013 |
| `1D-ResNet` | 0.927 ± 0.010 | 0.492 ± 0.095 | 0.982 ± 0.014 | **1.000 ± 0.000** | 0.979 ± 0.029 | 7.695 ± 4.493 | **0.971 ± 0.007** | 0.525 ± 0.034 | 8.688 | 0.1105 | 0.2096 | 25.08 | 0.872 |
| `DWT+LightGBM` | 0.891 ± 0.011 | **0.617 ± 0.071** | 0.975 ± 0.005 | **1.000 ± 0.000** | 0.940 ± 0.013 | 5.139 ± 0.865 | 0.910 ± 0.013 | 0.201 ± 0.012 | 9.125 | 0.1144 | 0.2553 | 0.39 | 0.668 |
| `TimesNet` | 0.923 ± 0.004 | 0.449 ± 0.072 | 0.956 ± 0.039 | **1.000 ± 0.000** | 0.995 ± 0.004 | 7.152 ± 2.375 | 0.955 ± 0.012 | 0.561 ± 0.013 | 9.500 | 0.1091 | 0.2039 | 0.77 | 0.037 |
| `VMD+CatBoost` | 0.899 ± 0.010 | 0.418 ± 0.026 | **0.989 ± 0.009** | 0.998 ± 0.002 | 0.988 ± 0.002 | 6.344 ± 1.320 | 0.946 ± 0.012 | 0.469 ± 0.014 | 10.250 | **0.0667** | 0.1839 | 9.81 | 22.871 |
| `LearnableFilter+LightGBM` | 0.869 ± 0.007 | 0.473 ± 0.038 | 0.960 ± 0.005 | **1.000 ± 0.000** | 0.960 ± 0.002 | **3.896 ± 0.680** | 0.891 ± 0.003 | 0.223 ± 0.008 | 10.500 | 0.1060 | 0.2550 | 0.41 | 0.030 |
| `ModernTCN` | 0.927 ± 0.002 | 0.439 ± 0.037 | 0.971 ± 0.023 | **1.000 ± 0.000** | 0.920 ± 0.030 | 6.436 ± 1.511 | 0.925 ± 0.005 | 0.460 ± 0.012 | 10.562 | 0.1110 | 0.2298 | 6.82 | 0.412 |
| `EMD+XGBoost` | 0.751 ± 0.008 | 0.515 ± 0.043 | 0.953 ± 0.018 | 0.920 ± 0.029 | 0.983 ± 0.022 | 4.685 ± 0.256 | 0.808 ± 0.022 | 0.247 ± 0.008 | 11.125 | 0.1466 | 0.2840 | 5.64 | 15.026 |
| `iTransformer` | 0.919 ± 0.012 | 0.498 ± 0.029 | 0.687 ± 0.036 | 0.652 ± 0.080 | 0.998 ± 0.002 | 8.332 ± 2.253 | 0.724 ± 0.009 | 0.624 ± 0.021 | 12.250 | 0.2261 | 0.3979 | 0.83 | 0.014 |
| `LearnableFilter+MLP` | 0.732 ± 0.014 | 0.525 ± 0.067 | 0.916 ± 0.026 | **1.000 ± 0.000** | 0.506 ± 0.036 | 17.525 ± 0.745 | 0.602 ± 0.039 | 0.157 ± 0.027 | 14.125 | 0.0876 | 0.2782 | 0.39 | 0.011 |

- **Statistical Test:** Friedman $\chi^2 = 28.40$, $p = 0.0283$, Nemenyi critical difference $\mathrm{CD}_{0.05} = 8.56$ ($N=8$ datasets, $k=17$ models). `AdaSigBoost` places #1 in average rank (`5.125`), achieves the lowest mean Brier score (`0.1717`), trains `3.2x` faster than `InceptionTime` (`9.86s` vs `31.52s`), and runs `5.7x` faster at inference than `VMD+CatBoost` (`3.99` vs `22.87 ms/ex`).
- **Tradeoffs & Limitations:** On `ECG5000`, `FordA`, and `InsectWingbeatSound`, `MultiRocket` / `InceptionTime` / raw GBDTs retain a slight accuracy edge or sub-millisecond inference throughput. `AdaSigBoost` gains the largest margin on non-stationary spectral/regression regimes (`etth1_energy`, `cwru_bearing`, `FordA` vs tabular GBDTs) and probability calibration (`ECE = 0.0824` vs `MultiRocket+Ridge = 0.2711`).

<p align="center">
  <img src="assets/fig_cd_diagram.png" alt="Critical Difference Diagram (17 models, 8 datasets)" width="49%"/>
  <img src="assets/fig_pareto.png" alt="Rank vs Inference Latency Pareto" width="49%"/>
</p>

---

## Compute-Matched Optuna Protocol (3.5 s / Fold Budget)

All 7 models tuned with equal Optuna wall-clock time (`3.5s` per fold) across 5 datasets in [`results/matched_optuna_benchmark.json`](results/matched_optuna_benchmark.json):

| Model | `ECG5000` (Acc $\uparrow$) | `eeg_eyestate` (AUROC $\uparrow$) | `cwru_bearing` (Acc $\uparrow$) | `etth1_energy` (MAE $\downarrow$) | `FordA` (AUROC $\uparrow$) | Avg Rank $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AdaSigBoost** | 0.932 ± 0.007 | 0.578 ± 0.047 | 0.912 ± 0.088 | **4.430 ± 0.589** | 0.949 ± 0.010 | **2.80** |
| `DWT+LightGBM` | 0.887 ± 0.010 | **0.601 ± 0.058** | **1.000 ± 0.000** | 5.081 ± 0.788 | 0.910 ± 0.012 | 3.50 |
| `MultiRocket+Ridge` | **0.940 ± 0.000** | 0.479 ± 0.020 | **1.000 ± 0.000** | 6.643 ± 1.316 | 0.927 ± 0.007 | 3.70 |
| `InceptionTime` | 0.923 ± 0.010 | 0.489 ± 0.119 | **1.000 ± 0.000** | 13.688 ± 14.352 | **0.980 ± 0.001** | 3.90 |
| `LightGBM` | 0.937 ± 0.005 | 0.517 ± 0.061 | 0.892 ± 0.106 | 4.980 ± 1.995 | 0.701 ± 0.028 | 4.20 |
| `VMD+CatBoost` | 0.897 ± 0.012 | 0.393 ± 0.031 | 0.997 ± 0.003 | 6.591 ± 1.620 | 0.948 ± 0.014 | 4.80 |
| `1D-ResNet` | 0.881 ± 0.022 | 0.516 ± 0.069 | **1.000 ± 0.000** | 8.283 ± 0.685 | 0.897 ± 0.089 | 5.10 |

---

## Colored-Noise Degradation, OOD Drift & Data Efficiency

### Synthetic SNR Sweep (`results/synthetic_suite.json`, Test RMSE $\downarrow$)

| Model | `+20 dB` | `+10 dB` | `+5 dB` | `0 dB` | `-5 dB` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AdaSigBoost** | **0.649** | **1.280** | **1.638** | **2.228** | 2.565 |
| `MultiRocket+Ridge` | 1.545 | 2.180 | 2.868 | 3.469 | 3.974 |
| `LightGBM (Raw)` | 1.923 | 2.073 | 2.212 | 2.378 | **2.481** |
| `XGBoost (Raw)` | 1.967 | 2.126 | 2.224 | 2.373 | 2.497 |
| `DWT+LightGBM` | 2.011 | 2.162 | 2.487 | 2.551 | 2.622 |
| `LearnableFilter+MLP` | 2.354 | 2.394 | 2.511 | 2.574 | 2.603 |

### OOD Noise & Drift Stress Test (`results/ood_stress.json`)

Trained clean, evaluated under unseen $1/f$ pink noise, $1/f^2$ Brownian drift, and ramp+step regime shifts:

| Model | Synth Clean (`+20 dB` RMSE $\downarrow$) | Synth Pink (`+5 dB` RMSE $\downarrow$) | Synth Drift (`0 dB` RMSE $\downarrow$) | Synth Ramp+Step (RMSE $\downarrow$) | `FordA` Clean (AUROC $\uparrow$) | `FordA` Colored `+5 dB` (AUROC $\uparrow$) | `FordA` Ramp+Step (AUROC $\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AdaSigBoost** | **0.678** | 2.553 | **2.390** | **2.478** | **0.973** | **0.942** | **0.959** |
| `PatchTST` | 2.582 | 2.582 | 2.583 | 2.584 | 0.952 | 0.764 | 0.723 |
| `MultiRocket+Ridge` | 1.665 | 6.419 | 5.051 | 14.832 | 0.909 | 0.766 | 0.711 |
| `LightGBM` | 2.035 | **2.307** | 3.115 | 5.159 | 0.694 | 0.641 | 0.564 |

<p align="center">
  <img src="assets/fig_snr_curve.png" alt="Synthetic Colored-Noise SNR Curve" width="32%"/>
  <img src="assets/fig_ood_stress.png" alt="OOD Stress Degradation" width="32%"/>
  <img src="assets/fig_low_data.png" alt="Low-Data Sample Efficiency" width="32%"/>
</p>

---

## Component Ablations (`results/ablations.json`)

| Variant | `+20 dB` RMSE $\downarrow$ | `+20 dB` $R^2$ $\uparrow$ | `+5 dB` RMSE $\downarrow$ | `+5 dB` $R^2$ $\uparrow$ | Active Modes (`+20 dB`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full AdaSigBoost** | **0.618 ± 0.010** | **0.935** | 1.575 ± 0.049 | 0.578 | 6.30 |
| `ABL-1` (Open-Loop Freeze) | 1.284 ± 0.048 | 0.720 | 2.114 ± 0.007 | 0.240 | 7.91 |
| `ABL-2` (Uniform Mode Weights) | 0.855 ± 0.022 | 0.876 | 1.611 ± 0.009 | 0.559 | 8.00 |
| `ABL-3` (Global Shared Tree) | 0.648 ± 0.043 | 0.928 | 1.551 ± 0.019 | 0.591 | 8.00 |
| `ABL-4` (No Sparsity $\lambda_1 = 0$) | 0.627 ± 0.020 | 0.933 | 1.593 ± 0.016 | 0.569 | 8.00 |
| `ABL-5` (No Orthogonality $\alpha_1 = 0$) | 0.623 ± 0.005 | 0.934 | 1.560 ± 0.002 | 0.587 | 6.34 |
| `ABL-6` (In-Sample Residuals) | 0.631 ± 0.001 | 0.932 | **1.548 ± 0.022** | **0.592** | 6.14 |
| `ABL-7` (Energy-Only Block 1) | 0.671 ± 0.021 | 0.923 | 1.650 ± 0.050 | 0.537 | 6.30 |

- **Closed-Loop & Mode-Weight Necessity:** Freezing Block 1 open-loop (`ABL-1`) more than doubles `+20 dB` RMSE (`0.618 -> 1.284`) and collapses `+5 dB` $R^2$ (`0.578 -> 0.240`). Dropping Block 3 weights (`ABL-2`) degrades `+20 dB` RMSE by `+38%` (`0.618 -> 0.855`).
- **Orthogonality & Shared-Tree Regime Tradeoff:** At `+20 dB`, **Full AdaSigBoost** (`\alpha_1=0.05`, per-mode trees) strictly outperforms every ablation, improving over `ABL-5` (`0.618` vs `0.623` RMSE) and `ABL-3` (`0.618` vs `0.648` RMSE) while pruning `8.0 -> 6.3` active modes. Under heavy `+5 dB` colored noise, all 8 modes share broad spectral noise floors, so unconstrained (`ABL-5`, `1.560`) or shared-tree pooling (`ABL-3`, `1.551`) performs within ~1 SD (`0.015–0.024` RMSE) of Full AdaSigBoost (`1.575`).

---

## Mode Faithfulness & Case Studies

Measured via progressive mode deletion and insertion curves ([`results/cwru_case_study.json`](results/cwru_case_study.json), [`results/ecg_case_study.json`](results/ecg_case_study.json)):

- **CWRU Bearing Fault Diagnosis (`cwru_bearing`, $f_s = 12\text{ kHz}$):** `1.000` load-disjoint accuracy; Mode Deletion AUC = `0.7486`; Mode Insertion AUC = `0.9235`; learned atom weights: `gabor = 0.535`, `trend = 0.426`, `rational = 0.040`. Against the 4 target fault/carrier bands `[107.4, 162.2, 2800.0, 3500.0] Hz`, Mode 0 (`220.6 Hz`) locks within `5.8 Hz` of the `2×BPFO` harmonic (`214.8 Hz`) while Modes 1–3 (`1868.7–2576.0 Hz`) track the `2.5–2.8 kHz` bearing housing structural resonance band; the `329.90 Hz` mean nearest-band error (`5.5%` of the `6,000 Hz` Nyquist band) is driven by the `3500.0 Hz` upper carrier reference (`|2576.0 - 3500.0| = 924.0 Hz`).
- **ECG5000 Arrhythmia (`ECG5000`):** `0.9267` test accuracy; Mode Deletion AUC = `0.8336`; Mode Insertion AUC = `0.8875`; learned atom weights: `gabor = 0.673`, `trend = 0.165`, `rational = 0.162`.

---

## Repository Structure & Verification

- [`adasigboost/`](adasigboost/) — C++17/OpenMP backend (`csrc/`) + `scikit-learn`-compatible core (`core/`), spectral filterbank (`decomposition/`), differentiable descriptors (`descriptors/`), and causal attribution (`interpretability/`).
- [`benchmarks/`](benchmarks/) — Synthetic colored-noise generator, multi-domain loaders, 17-baseline harness, compute-matched Optuna runner, `ABL-1`–`ABL-7` ablations, OOD stress tests, and figure generation.
- [`examples/`](examples/) — End-to-end quickstart (`quickstart.py`) and CPU 1-minute benchmark (`benchmark_1min.py`).
- [`notebooks/`](notebooks/) — Self-contained Colab benchmark notebook (`AdaSigBoost_GPU_Colab.ipynb`).
- [`tests/`](tests/) — Unit and integration test suite covering KKT optimality, descent guarantees, distractor pruning, losses/attribution, benchmarks, and `sklearn` `check_estimator` compliance.

Run local verification:

```bash
make test       # Full pytest suite (PYTEST_DISABLE_PLUGIN_AUTOLOAD=1)
make lint       # ruff check on adasigboost, tests, benchmarks
make typecheck  # mypy type checks on adasigboost
```
