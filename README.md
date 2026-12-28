# Bayesian Attention Quantile Network (BAQN)

Official implementation of the manuscript:

> **Probabilistic Multi-Step Forecasting of Rare and Extreme Events Using a Bayesian Attention Quantile Network for Aleatoric and Epistemic Uncertainty: An Application to Severe PM<sub>2.5</sub> Pollution**

This repository contains the self-contained script (`baqn_pm25.py`) to reproduce all experiments, ablation studies, tables (Tables 4–9, Table B1), and figures (Figures 2–3) reported in the paper.

---

## Overview & Key Highlights

Unanticipated rare and extreme events cause disproportionate harm to human health, and high-stakes prevention decisions require knowing in advance both **how severe** an event could become and **how far** its forecast can be trusted.

**BAQN** is a fully Bayesian attention quantile network for probabilistic multi-step forecasting that learns **aleatoric** and **epistemic** uncertainty jointly from extreme observations:

- **Pinball Loss as Variational Likelihood:** Optimizes a fully Bayesian attention network with the pinball (quantile) loss as its negative log-likelihood (asymmetric Laplace) plus an annealed KL divergence penalty, learning the severe-event upper bound and weight uncertainty together.
- **Non-Crossing Multi-Step Quantiles:** Jointly outputs `q5`, `q50`, `q95`, and `q99` at lead times of 3 h, 6 h, and 9 h using cumulative `softplus` increments.
- **Sigmoid Temporal Self-Attention:** Uses scaled dot-product attention with sigmoid activation so multiple separated precursor signals can contribute simultaneously.
- **Mixture Predictive Distribution:** Combines $S = 100$ sampled networks at inference time, so the upper bound rises both when an extreme is likely (aleatoric) and when conditions are rarely seen in training (epistemic, measured by `q50_epi_sd`).

### Headline Results (Hat Yai Station 44t, 10-Year Expanding-Window CV; >7 Years Test)

- Achieved the **highest extreme-hour coverage** across every recurrent architecture (`RNN`, `GRU`, `LSTM`).
- **Epistemic uncertainty approximately doubled** during extreme PM<sub>2.5</sub> hours (> 37.5 µg/m³).
- With the most compact architecture (`RNN`), adding Bayesian weights increased extreme-hour coverage from **82.51% to 88.71%** overall and from **77.69% to 87.33%** at the longest lead time (9 h).
- Achieved significantly lower pinball loss than baselines (Diebold–Mariano test, $p < 0.0001$) while keeping calibration error **below 0.02**.

---

## Software Availability

- **Name of software:** Bayesian-Attention-Quantile-Network
- **Developer:** Bukhoree Sahoh and Thanyabun Phutson
- **Contact:** `<bukhoree.sa@wu.ac.th>` and `<thanyabun.ph@mail.wu.ac.th>`
- **Program language:** Python (3.10+)
- **Software required:** PyTorch, NumPy, pandas, SciPy, scikit-learn, Matplotlib, Optuna (CUDA-capable GPU optional)
- **Source code:** https://github.com/AIinMedicineWU/Bayesian-Attention-Quantile-Network
- **Documentation:** https://github.com/AIinMedicineWU/Bayesian-Attention-Quantile-Network/blob/main/README.md

---

## Repository Structure

```text
Bayesian-Attention-Quantile-Network/
├── baqn_pm25.py                                          # Main script (train, run-all, evaluate)
├── data/
│   └── songkhla_44t_3h_pollutant_with_meteorological.csv # Input 3-hourly station data
├── results/                                              # Full experiment outputs (generated)
│   ├── <CELL>_<CONFIG>/                                  # Seed 42 results & Optuna study DB
│   │   └── seed_<43..46>/                                # Additional random seeds
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/AIinMedicineWU/Bayesian-Attention-Quantile-Network.git
cd Bayesian-Attention-Quantile-Network
```

### 2. Create a Python environment (Python 3.10+)

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

Install PyTorch for your system (CPU or CUDA) from [pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining packages:

```bash
pip install numpy pandas scipy scikit-learn matplotlib torch optuna
```

> **Hardware note:** CUDA GPU acceleration is detected automatically (`torch.cuda.is_available()`); the script runs on CPU if no GPU is found.

---

## Data Preparation

`baqn_pm25.py` reads the 3-hourly station dataset (UTF-8 encoded CSV) from:

```text
data/songkhla_44t_3h_pollutant_with_meteorological.csv
```

> **Note:** If `songkhla_44t_3h_pollutant_with_meteorological.csv` is located in the repository root, move or copy it into `data/` before running the script.

### Required CSV Columns

| Column Name | Description |
| :--- | :--- |
| `datetime` | Timestamp of the 3-hourly observation |
| `PM2.5 (µg/m3)_mean` | 3-hour mean PM<sub>2.5</sub> concentration (target) |
| `PM2.5 (µg/m3)_max` | 3-hour maximum PM<sub>2.5</sub> concentration |
| `TEMP (°C)` | Air temperature |
| `RH (%)` | Relative humidity |
| `WD (°)` | Wind direction |
| `WS (m/s)` | Wind speed |
| `Pressure MSL (hPa)` | Mean sea-level pressure |
| `Rain (mm)` | Daily rainfall total |

The preprocessing pipeline in `baqn_pm25.py` automatically filters physically impossible readings, computes eastward/northward wind components (`wind_u`, `wind_v`), adds cyclical calendar features (hour, weekday, season), and guarantees that input windows never cross data gaps.

---

## Testing (Quick Verification)

Append `--smoke` to any command to run a fast end-to-end verification (3 Optuna trials, 1 epoch, folds through August 2019, seeds 42–43). Smoke-test outputs are isolated in `results_smoke/`.

```bash
# Quick test of a single configuration (proposed BAQN with RNN)
python baqn_pm25.py train --cell RNN --config ATT+PINBALL+BAYES --smoke

# Quick end-to-end test of all 18 configurations and evaluation
python baqn_pm25.py run-all --smoke
python baqn_pm25.py evaluate --smoke
```

---

## Reproducing the Manuscript Experiments

All **18 configurations** (3 recurrent cells × 6 configurations) are evaluated across **5 seeds** (`42`–`46`) via expanding-window monthly cross-validation (January 2016 – November 2026; test period June 2019 – November 2026; extreme threshold PM<sub>2.5</sub> > 37.5 µg/m³).

### Model Configurations

| `--config` | Attention | Loss | Bayesian Weights | Role |
| :--- | :---: | :---: | :---: | :--- |
| `MSE` | — | MSE | — | Deterministic point baseline |
| `PINBALL` | — | Pinball | — | Deterministic quantile baseline |
| `ATT+MSE` | Sigmoid | MSE | — | Attention point model |
| `ATT+PINBALL` | Sigmoid | Pinball | — | Attention quantile model |
| `ATT+MSE+BAYES` | Sigmoid | MSE | Yes | Bayesian attention point model |
| `ATT+PINBALL+BAYES` | Sigmoid | Pinball | Yes | **Proposed BAQN** |

Supported recurrent cells (`--cell`): `RNN`, `GRU`, `LSTM`.

### 1. Train a Single Configuration

Hyperparameters are tuned once on seed `42` (Optuna TPE + Wilcoxon pruner, 20 trials, resumable via `optuna_study.db`) and reused for seeds `43`–`46`:

```bash
# Hyperparameter tuning + expanding-window CV (seed 42)
python baqn_pm25.py train --cell RNN --config ATT+PINBALL+BAYES

# Run an additional seed using tuned hyperparameters from seed 42
python baqn_pm25.py train --cell RNN --config ATT+PINBALL+BAYES --seed 43
```

### 2. Run All Experiments (18 Configurations × 5 Seeds)

```bash
python baqn_pm25.py run-all
```

> Completed runs (with an existing `predictions.csv`) are automatically skipped, so interrupted runs can be resumed safely.

### 3. Generate All Manuscript Tables and Figures

```bash
python baqn_pm25.py evaluate
```

---

## Outputs

- **Per-configuration results** (`results/<CELL>_<CONFIG>/` and `results/<CELL>_<CONFIG>/seed_<N>/`):
  - `predictions.csv` — Multi-step forecasts (`predicted`, `q5`, `q50`, `q95`, `q99`), epistemic uncertainty (`q50_epi_sd`), and observed PM<sub>2.5</sub>.
  - `best_params.json` — Selected hyperparameters, parameter count (`n_weights`), and runtime.
  - `optuna_study.db`, `trial_log.csv` — Hyperparameter search database and trial summary (seed 42).
  - `run.log` — Execution log.
- **Manuscript tables and figures** (`results/paper/`):
  - `table4_point_error.csv` — RMSE, MAE, and $\text{MAE}_{\text{tail}}$.
  - `table5_spread_error_correlation.csv` — Spearman correlation ($r_s$) between uncertainty spread and forecast error.
  - `table6_epistemic_ratio.csv` — Epistemic uncertainty ratio ($R^{\text{epi}}$) on extreme vs. non-extreme hours.
  - `table7_extreme_hour_coverage.csv` — Extreme-hour coverage $C$ (five-seed mean ± SD).
  - `table8_coverage_by_lead.csv` — Extreme-hour coverage $C$ by lead time (3 h, 6 h, 9 h).
  - `table9_calibration_pinball_dm.csv` — Calibration error (CE), pinball loss (PL), and Diebold–Mariano test $p$-values.
  - `tableB1_hyperparameters.csv` — Tuned hyperparameters, weight counts, and training times.
  - `figure2_coverage.{png,pdf}` — Extreme-hour coverage across architectures and lead times.
  - `figure3_haze_episodes.{png,pdf}` — 6 h-ahead forecasts across three 2019 haze episodes (RNN-based models).
