"""
Bayesian Attention Quantile Network (BAQN) for probabilistic multi-step forecasting of rare and extreme
events, with aleatoric and epistemic uncertainty. Application: severe PM2.5 pollution, Hat Yai station 44t,
Songkhla, Thailand (3-hourly records, January 2016 - November 2026).

This single script reproduces the experiments of the manuscript:
  train      one configuration (recurrent cell x configuration), Optuna search + expanding-window chain
  run-all    all 18 configurations (RNN, GRU, LSTM x 6 configurations) with seed 42, then seeds 43-46
  evaluate   Tables 4-9, Table B1, Figure 2 and Figure 3 from the saved forecasts

Configurations (Section 4.4)
  MSE                 recurrent cell, mean-squared-error loss
  PINBALL             recurrent cell, pinball (quantile) loss
  ATT+MSE             cell + sigmoid self-attention, MSE loss
  ATT+PINBALL         cell + attention, pinball loss
  ATT+MSE+BAYES       cell + attention, MSE loss, Bayesian weights
  ATT+PINBALL+BAYES   cell + attention, pinball loss, Bayesian weights (proposed)

Method (Section 4.3, Appendix A)
  * Inputs: past 3-h mean and 3-h maximum PM2.5, temperature, relative humidity, eastward and northward wind
    components, wind speed, sea-level pressure, previous day's rain, and sine-cosine pairs of time of day,
    day of week and day of year. Windows of T past steps never cross a data gap.
  * Output: quantiles q5, q50, q95, q99 of PM2.5 at all lead times (3, 6, 9 h) jointly. The lowest quantile
    is free and each higher one adds a softplus step, so quantiles never cross.
  * Attention: scaled dot-product scores passed through a sigmoid (not a softmax), so several separated
    precursors can count at once; the context is the mean over time steps.
  * Bayesian weights (Bayes by Backprop): every weight w ~ N(mu, softplus(rho)^2), prior N(0, sigma_p^2).
    The pinball loss is the negative log-likelihood of the asymmetric Laplace distribution, so the training
    loss is the negative ELBO: mean pinball + beta * KL / N, with the KL weight rising from 0 over the first
    30 % of the epochs. Prediction: S = 100 weight samples combined as a mixture; q50_epi_sd = standard
    deviation of the median over the samples (epistemic uncertainty).
  * Validation (Section 4.4): expanding-window cross-validation with monthly folds. Each month is forecast
    by a network trained on all earlier data. Hyperparameters are tuned once (Optuna TPE + Wilcoxon pruner,
    20 trials, every third tuning month before June 2019) and reused for seeds 42-46.
    Test period: June 2019 - November 2026. Extreme hours: PM2.5 > 37.5 ug/m3.

Data: put the station file in  data/songkhla_44t_3h_pollutant_with_meteorological.csv
Requirements: Python 3.10+, numpy, pandas, scipy, scikit-learn, matplotlib, torch, optuna

Examples
  python baqn_pm25.py train --cell RNN --config ATT+PINBALL+BAYES            # tune + seed 42
  python baqn_pm25.py train --cell RNN --config ATT+PINBALL+BAYES --seed 43  # reuse tuned settings
  python baqn_pm25.py run-all                                                # all 18 x 5 seeds
  python baqn_pm25.py evaluate                                               # tables and figures
  add --smoke to any command for a quick test on a few folds
Outputs: results/<CELL>_<CONFIG>/ (seed 42) and results/<CELL>_<CONFIG>/seed_<N>/, results/paper/
"""
import argparse
import gc
import json
import logging
import math
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from optuna.trial import TrialState
from pandas.api.indexers import FixedForwardWindowIndexer
from scipy import stats
from sklearn.preprocessing import StandardScaler
from torch.func import functional_call

# ============================================================
# Settings of the manuscript
# ============================================================
ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / 'data' / 'songkhla_44t_3h_pollutant_with_meteorological.csv'
RESULTS_DIR = ROOT / 'results'

TARGET = 'PM25'
BASE_FEATURES = ['PM25_max', 'TEMP', 'RH', 'wind_u', 'wind_v', 'WS', 'PRESSURE', 'RAIN_PREV']
CALENDAR_FEATURES = ['hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos', 'season_sin', 'season_cos']
FEATURES = [TARGET] + BASE_FEATURES + CALENDAR_FEATURES          # 15 inputs

FREQ = '3h'                          # one step = 3 h
LEAD_HOURS = [3, 6, 9]               # reported lead times
STEPS_PER_HOUR = 1 / 3
LEADS = {f'{h}h': int(round(h * STEPS_PER_HOUR)) for h in LEAD_HOURS}   # {'3h': 1, '6h': 2, '9h': 3}
HORIZON = max(LEADS.values())        # all lead times are forecast jointly
WIND_GAP_FILL = 2                    # wind components interpolated over gaps of at most 2 steps

DATA_START = pd.Timestamp('2016-01-10')
FIRST_FOLD = pd.Timestamp('2016-03-01')
LAST_FOLD = pd.Timestamp('2026-11-01')
TEST_START = pd.Timestamp('2019-06-01')   # tuning folds before, test folds from this date
TUNE_FOLD_STEP = 3                         # Optuna uses every third tuning month (10 of 30)
MIN_TRAIN_DAYS = 45                        # a fold needs at least 45 days of complete data before it

QUANTILES = [0.05, 0.5, 0.95, 0.99]
Q_COLS = ['q5', 'q50', 'q95', 'q99']
MEDIAN = QUANTILES.index(0.5)
EPI_COL = 'q50_epi_sd'
EXTREME_THRESHOLD = 37.5                   # ug/m3, Thai 24-h PM2.5 standard applied to 3-h means

# Search space (Table 3); sequence_length in 3-h steps = 12, 24, 48, 72 h
PARAM_SPACE = {'sequence_length': [4, 8, 16, 24], 'hidden_size': [16, 32, 64], 'num_layers': (1, 2),
               'learning_rate': (0.001, 0.01), 'batch_size': [64, 128, 256, 512], 'n_epochs': [10, 20, 30],
               'weight_decay': [0.0001, 0.001, 0.01, 0.05]}          # weight decay: deterministic only
BAYES_SPACE = {'prior_sigma': [0.1, 0.5, 1.0], 'kl_beta': [0.01, 0.1, 1.0, 10.0], 'rho_init': [-5.0, -4.0, -3.0]}
EVAL_HISTORY = max(PARAM_SPACE['sequence_length'])  # every model is scored on the same forecasts

N_TRIALS = 20
N_STARTUP_TRIALS = max(3, min(15, N_TRIALS // 3))   # 6 random trials before TPE models the search
WILCOXON_P = 0.1
KL_WARMUP = 0.3
MC_SAMPLES_TUNE = 20
MC_SAMPLES_FINAL = 100
SEEDS = [42, 43, 44, 45, 46]
TUNING_SEED = 42

# configuration -> (Bayesian weights, loss, attention)
CONFIGURATIONS = {
    'MSE': (False, 'mse', False),
    'PINBALL': (False, 'pinball', False),
    'ATT+MSE': (False, 'mse', True),
    'ATT+PINBALL': (False, 'pinball', True),
    'ATT+MSE+BAYES': (True, 'mse', True),
    'ATT+PINBALL+BAYES': (True, 'pinball', True),
}
PROPOSED = 'ATT+PINBALL+BAYES'
QUANTILE_CONFIGS = ['PINBALL', 'ATT+PINBALL', 'ATT+PINBALL+BAYES']
BAYES_CONFIGS = ['ATT+MSE+BAYES', 'ATT+PINBALL+BAYES']
CELLS = ['RNN', 'GRU', 'LSTM']

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger = logging.getLogger('baqn')


class Setup:
    """The configuration being trained (set once per run by configure())."""
    cell, config, bayes, loss, attention = 'RNN', PROPOSED, True, 'pinball', True
    quantiles, tau, seed = QUANTILES, None, TUNING_SEED


S = Setup()


def configure(cell: str, config: str, seed: int) -> None:
    S.cell, S.config, S.seed = cell, config, seed
    S.bayes, S.loss, S.attention = CONFIGURATIONS[config]
    S.quantiles = [0.5] if S.loss == 'mse' else QUANTILES   # MSE head: one output per step (the mean)
    S.tau = torch.tensor(S.quantiles, device=DEVICE)


def run_folder(cell: str, config: str, seed: int = TUNING_SEED) -> Path:
    base = RESULTS_DIR / f"{cell}_{config.replace('+', '_')}"
    return base if seed == TUNING_SEED else base / f'seed_{seed}'


# ============================================================
# Data (Section 4.1) and feature engineering (Section 4.2)
# ============================================================
def load_data() -> pd.DataFrame:
    """3-hourly station file -> regular 3-h index (missing steps = NaN rows), cleaned values, wind
    components, previous day's rain and calendar features."""
    df = pd.read_csv(DATA_CSV, encoding='utf-8-sig')
    df = df.rename(columns={'TEMP (°C)': 'TEMP', 'RH (%)': 'RH', 'WD (°)': 'WD', 'WS (m/s)': 'WS',
                            'Pressure MSL (hPa)': 'PRESSURE', 'Rain (mm)': 'RAIN_DAY',
                            'PM2.5 (µg/m3)_mean': 'PM25', 'PM2.5 (µg/m3)_max': 'PM25_max'})
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.set_index('datetime').sort_index()
    df = df[~df.index.duplicated(keep='first')]
    # physically impossible readings -> missing (high but plausible PM2.5 is kept)
    limits = {'TEMP': (10, 45), 'RH': (0, 100), 'PM25': (0, 999), 'PM25_max': (0, 999), 'WS': (0, 60),
              'PRESSURE': (950, 1050), 'RAIN_DAY': (0, 999)}
    for col, (low, high) in limits.items():
        bad = (df[col] < low) | (df[col] > high)
        if bad.any():
            logger.info(f'Data check: {int(bad.sum())} impossible {col} values set to missing')
            df.loc[bad, col] = np.nan
    df.loc[(df['WD'] < 0) | (df['WD'] > 360), 'WD'] = np.nan
    # rain in the file is the day's total copied to every row: use the previous day's total only
    rain_day = df['RAIN_DAY'].groupby(df.index.normalize()).first()
    df = df.asfreq(FREQ)
    df = df[df.index >= DATA_START]
    df['RAIN_PREV'] = (df.index.normalize() - pd.Timedelta(days=1)).map(rain_day).to_numpy(dtype=float)
    # wind as eastward / northward components (calm: WD 0, WS 0 -> u = v = 0)
    rad = np.radians(df['WD'])
    df['wind_u'] = -df['WS'] * np.sin(rad)
    df['wind_v'] = -df['WS'] * np.cos(rad)
    df[['wind_u', 'wind_v']] = df[['wind_u', 'wind_v']].interpolate(limit=WIND_GAP_FILL, limit_area='inside')
    no_dir = df['WS'].notna() & df['wind_u'].isna()   # speed but no direction: direction unknown
    if no_dir.any():
        logger.info(f'Data check: {int(no_dir.sum())} steps with wind speed but no direction -> u = v = 0')
        df.loc[no_dir, ['wind_u', 'wind_v']] = 0.0
    for name, value, period in [('hour', df.index.hour, 24), ('weekday', df.index.dayofweek, 7),
                                ('season', df.index.dayofyear, 365.25)]:
        df[f'{name}_sin'] = np.sin(2 * np.pi * value / period)
        df[f'{name}_cos'] = np.cos(2 * np.pi * value / period)
    return df


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """history = number of complete input rows right before each row, so a window never crosses a gap."""
    ok = df[FEATURES].notna().all(axis=1).astype(int)
    df['history'] = ok.groupby((ok == 0).cumsum()).cumsum().shift(1, fill_value=0)
    return df


def forecast_origins(df: pd.DataFrame, in_period: np.ndarray, min_history: int) -> np.ndarray:
    """Origins t whose whole horizon t..t+HORIZON-1 lies in in_period, with >= min_history complete input
    rows before t and at least one observed target in the horizon."""
    valid = df[TARGET].notna().astype(float)
    target_in_horizon = valid.rolling(FixedForwardWindowIndexer(window_size=HORIZON),
                                      min_periods=1).max().to_numpy() > 0
    t = np.arange(len(df) - HORIZON + 1)
    ok = (in_period[t] & in_period[t + HORIZON - 1] & target_in_horizon[t]
          & (df['history'].to_numpy()[t] >= min_history))
    return t[ok]


def make_folds() -> list:
    """Monthly folds (start, end), end exclusive."""
    return [(start, start + pd.offsets.MonthBegin(1))
            for start in pd.date_range(FIRST_FOLD, LAST_FOLD, freq='MS')]


def fold_label(start, end) -> str:
    return f'{start:%Y-%m-%d}/{end - pd.Timedelta(days=1):%m-%d}'


def input_windows(X: torch.Tensor, origins: torch.Tensor, seq_len: int) -> torch.Tensor:
    return X[origins[:, None] + torch.arange(-seq_len, 0, device=X.device)]


def target_windows(y: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
    return y[origins[:, None] + torch.arange(HORIZON, device=y.device)]


class WindowBatches:
    """Mini-batches of (input window, target window), reshuffled every epoch."""

    def __init__(self, X, y, origins, seq_len, batch_size):
        self.X, self.y, self.origins, self.seq_len, self.batch_size = X, y, origins, seq_len, batch_size

    def __iter__(self):
        order = self.origins[torch.randperm(len(self.origins), device=self.origins.device)]
        for batch in order.split(self.batch_size):
            yield input_windows(self.X, batch, self.seq_len), target_windows(self.y, batch)


# ============================================================
# Network (Section 4.3, Appendix A)
# ============================================================
class TemporalAttention(nn.Module):
    """Scaled dot-product self-attention with sigmoid scores; context = mean over time steps."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.W_q = nn.Linear(hidden_size, hidden_size)
        self.W_k = nn.Linear(hidden_size, hidden_size)
        self.W_v = nn.Linear(hidden_size, hidden_size)
        self.scale = hidden_size ** 0.5

    def forward(self, h: torch.Tensor):
        scores = torch.bmm(self.W_q(h), self.W_k(h).transpose(1, 2)) / self.scale
        weights = torch.sigmoid(scores)
        return torch.bmm(weights, self.W_v(h)).mean(dim=1), weights


class MultiStepQuantileRNN(nn.Module):
    """Recurrent encoder (RNN / GRU / LSTM) -> attention (or last state) -> LayerNorm -> all quantiles of
    all lead times; non-crossing quantiles by cumulative softplus steps."""

    def __init__(self, input_size, hidden_size, num_layers, cell, use_attn, n_quantiles):
        super().__init__()
        self.rnn = {'LSTM': nn.LSTM, 'GRU': nn.GRU, 'RNN': nn.RNN}[cell](
            input_size, hidden_size, num_layers, batch_first=True)
        self.attn = TemporalAttention(hidden_size) if use_attn else None
        self.norm = nn.LayerNorm(hidden_size)
        self.fc = nn.Linear(hidden_size, HORIZON * n_quantiles)
        self.n_quantiles = n_quantiles

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        context = self.attn(out)[0] if self.attn is not None else out[:, -1]
        raw = self.fc(self.norm(context)).view(-1, HORIZON, self.n_quantiles)
        steps = torch.cumsum(F.softplus(raw[..., 1:]), dim=-1)
        return torch.cat([raw[..., :1], raw[..., :1] + steps], dim=-1)


class BayesianNet(nn.Module):
    """Bayes by Backprop on every weight of the base network: q(w) = N(mu, softplus(rho)^2),
    prior N(0, sigma_p^2). One weight sample per mini-batch, shared over all time steps."""

    def __init__(self, base: nn.Module, prior_sigma: float, rho_init: float):
        super().__init__()
        self.base = base
        self.names = [n for n, _ in base.named_parameters()]
        self.mu = nn.ParameterList([nn.Parameter(p.detach().clone()) for p in base.parameters()])
        self.rho = nn.ParameterList([nn.Parameter(torch.full_like(p, rho_init)) for p in base.parameters()])
        for p in base.parameters():
            p.requires_grad_(False)
        self.prior_sigma = prior_sigma
        self.fixed = None

    def draw(self) -> dict:
        return {n: mu + F.softplus(rho) * torch.randn_like(mu)
                for n, mu, rho in zip(self.names, self.mu, self.rho)}

    def kl(self) -> torch.Tensor:
        """KL(q || p) in closed form, summed over all weights (Eq. A.4)."""
        log_prior, two_var = math.log(self.prior_sigma), 2 * self.prior_sigma ** 2
        total = 0.0
        for mu, rho in zip(self.mu, self.rho):
            sigma = F.softplus(rho)
            total = total + (log_prior - torch.log(sigma) + (sigma ** 2 + mu ** 2) / two_var - 0.5).sum()
        return total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = (self.fixed if self.fixed is not None else
                   self.draw() if self.training else dict(zip(self.names, self.mu)))
        return functional_call(self.base, weights, (x,))


def masked_pinball(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Pinball loss over quantiles and observed steps (Eq. A.3)."""
    mask = ~torch.isnan(target)
    diff = torch.nan_to_num(target).unsqueeze(-1) - pred
    loss = torch.where(mask.unsqueeze(-1), torch.maximum(S.tau * diff, (S.tau - 1) * diff), 0.0)
    return loss.sum() / (mask.sum() * len(S.quantiles))


def masked_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mask = ~torch.isnan(target)
    diff = torch.nan_to_num(target).unsqueeze(-1) - pred
    loss = torch.where(mask.unsqueeze(-1), diff ** 2, 0.0)
    return loss.sum() / (mask.sum() * pred.shape[-1])


def data_loss():
    return masked_mse if S.loss == 'mse' else masked_pinball


def draw_cdf(x: torch.Tensor, q: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """CDF of each weight sample at x: linear between quantiles, asymmetric-Laplace tails outside."""
    eps = 1e-6
    x = x.unsqueeze(0).unsqueeze(-1)
    b_low = (q[..., 1:2] - q[..., :1]).clamp_min(eps) / math.log(tau[1] / tau[0])
    b_up = (q[..., -1:] - q[..., -2:-1]).clamp_min(eps) / math.log((1 - tau[-2]) / (1 - tau[-1]))
    lower = tau[0] * torch.exp(((x - q[..., :1]) / b_low).clamp(max=0))
    upper = 1 - (1 - tau[-1]) * torch.exp(-((x - q[..., -1:]) / b_up).clamp(min=0))
    seg = ((x >= q).sum(-1, keepdim=True) - 1).clamp(0, len(tau) - 2)
    q_lo, q_hi = q.gather(-1, seg), q.gather(-1, seg + 1)
    t_lo, t_hi = tau[seg], tau[seg + 1]
    inner = t_lo + (t_hi - t_lo) * (x - q_lo) / (q_hi - q_lo).clamp_min(eps)
    return torch.where(x < q[..., :1], lower, torch.where(x > q[..., -1:], upper, inner)).squeeze(-1)


def mixture_quantiles(draws: torch.Tensor, n_iter: int = 40) -> torch.Tensor:
    """Quantiles of the equal-weight mixture of the S samples' predictive distributions (Eq. A.5),
    solved by bisection. draws (S, N, HORIZON, K) -> (N, HORIZON, K)."""
    tau = S.tau.to(draws.dtype)
    out = []
    for k in range(len(S.quantiles)):
        lo, hi = draws[..., k].min(dim=0).values, draws[..., k].max(dim=0).values
        for _ in range(n_iter):
            mid = (lo + hi) / 2
            below = draw_cdf(mid, draws, tau).mean(dim=0) < tau[k]
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        out.append((lo + hi) / 2)
    return torch.stack(out, dim=-1)


@torch.no_grad()
def predict_scaled(model, X, origins, seq_len, n_samples=0, chunk=4096) -> tuple:
    """Forecasts (scaled units). Bayesian with n_samples > 0: mixture of n_samples weight samples and the
    standard deviation of the median over the samples (epistemic uncertainty)."""
    model.eval()

    def one_pass():
        return torch.cat([model(input_windows(X, c, seq_len)) for c in origins.split(chunk)])

    if not isinstance(model, BayesianNet) or n_samples <= 0:
        return one_pass(), None
    with torch.random.fork_rng(devices=[DEVICE] if DEVICE.type == 'cuda' else []):
        torch.manual_seed(S.seed + 1)   # own random stream: prediction never changes later training
        try:
            draws = []
            for _ in range(n_samples):
                model.fixed = model.draw()
                draws.append(one_pass())
        finally:
            model.fixed = None
    draws = torch.stack(draws)
    epi_sd = draws[..., MEDIAN if len(S.quantiles) > 1 else 0].std(dim=0)
    if len(S.quantiles) == 1:          # MSE head: the forecast is the mean over the samples
        return draws.mean(dim=0), epi_sd
    return torch.cat([mixture_quantiles(d) for d in draws.split(1024, dim=1)], dim=0), epi_sd


class Trainer:
    """Fits one network on the training origins (fixed epochs, no early stopping)."""

    def __init__(self, input_size, hidden_size, num_layers, sequence_length, batch_size, learning_rate,
                 n_epochs, weight_decay=0.0, prior_sigma=1.0, kl_beta=1.0, rho_init=-5.0, seed=TUNING_SEED):
        self.input_size, self.hidden_size, self.num_layers = input_size, hidden_size, num_layers
        self.sequence_length, self.batch_size, self.learning_rate = sequence_length, batch_size, learning_rate
        self.n_epochs, self.weight_decay = n_epochs, 0.0 if S.bayes else weight_decay
        self.prior_sigma, self.kl_beta, self.rho_init, self.seed = prior_sigma, kl_beta, rho_init, seed

    def build(self) -> nn.Module:
        net = MultiStepQuantileRNN(self.input_size, self.hidden_size, self.num_layers, S.cell, S.attention,
                                   len(S.quantiles))
        return (BayesianNet(net, self.prior_sigma, self.rho_init) if S.bayes else net).to(DEVICE)

    def fit(self, X: np.ndarray, y: np.ndarray, train_idx: np.ndarray) -> 'Trainer':
        rows_end = train_idx[-1] + HORIZON
        self.y_scaler = StandardScaler().fit(y[:rows_end].reshape(-1, 1))
        X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        y_t = torch.tensor(self.y_scaler.transform(y.reshape(-1, 1)).ravel(), dtype=torch.float32, device=DEVICE)
        train_t = torch.as_tensor(train_idx, device=DEVICE)
        torch.manual_seed(self.seed)
        model = self.build()
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                     lr=self.learning_rate, weight_decay=self.weight_decay)
        loader = WindowBatches(X_t, y_t, train_t, self.sequence_length, self.batch_size)
        base_loss = data_loss()
        if S.bayes:   # negative ELBO per observed term (Eq. A.2) with KL warm-up
            n_obs = float((~torch.isnan(target_windows(y_t, train_t))).sum()) * len(S.quantiles)
            kl_weight = [self.kl_beta / n_obs]
            loss_fn = lambda pred, target: base_loss(pred, target) + kl_weight[0] * model.kl()
            warmup_epochs = max(1, round(KL_WARMUP * self.n_epochs))
        else:
            loss_fn = base_loss
        for epoch in range(self.n_epochs):
            if S.bayes:
                kl_weight[0] = self.kl_beta / n_obs * min(1.0, (epoch + 1) / warmup_epochs)
            model.train()
            total, n = 0.0, 0
            for inputs, targets in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(inputs), targets)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total, n = total + loss.detach(), n + 1
            if not np.isfinite(float(total / n)):
                raise FloatingPointError('training diverged')
        self.model = model
        return self

    def predict(self, X: np.ndarray, idx: np.ndarray, n_samples: int = 0) -> tuple:
        X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        pred, sd = predict_scaled(self.model, X_t, torch.as_tensor(idx, device=DEVICE),
                                  self.sequence_length, n_samples)
        pred = pred.cpu().numpy()
        pred = self.y_scaler.inverse_transform(pred.reshape(-1, 1)).reshape(pred.shape)
        if sd is not None:
            sd = sd.cpu().numpy() * self.y_scaler.scale_[0]
        return pred, sd


def count_weights(params: dict) -> int:
    """Number of network weights N_w (Table B1); a Bayesian network learns a mean and a spread for each."""
    net = MultiStepQuantileRNN(len(FEATURES), params['hidden_size'], params['num_layers'], S.cell,
                               S.attention, len(S.quantiles))
    return int(sum(p.numel() for p in net.parameters()))


# ============================================================
# Expanding-window cross-validation and hyperparameter search
# ============================================================
def to_long(df, origins, pred, epi_sd) -> pd.DataFrame:
    """One row per (forecast origin, lead); lead in steps (1 = 3 h, 2 = 6 h, 3 = 9 h)."""
    times = (origins[:, None] + np.arange(HORIZON)).ravel()
    out = pd.DataFrame({'forecast_time': np.repeat(df.index[origins - 1], HORIZON),
                        'lead': np.tile(np.arange(1, HORIZON + 1), len(origins)),
                        'target_time': df.index[times],
                        'predicted': pred[..., MEDIAN if pred.shape[-1] > 1 else 0].ravel(),
                        TARGET: df[TARGET].to_numpy()[times]})
    if pred.shape[-1] > 1:
        for i, c in enumerate(Q_COLS):
            out[c] = pred[..., i].ravel()
    if epi_sd is not None:
        out[EPI_COL] = epi_sd.ravel()
    return out


def fold_objective(d: pd.DataFrame) -> float:
    """Tuning objective of one fold: mean pinball loss (quantile models) or RMSE of the forecast (MSE)."""
    d = d.dropna(subset=[TARGET])
    y = d[TARGET].to_numpy()
    if S.loss == 'mse':
        return float(np.sqrt(np.mean((d['predicted'].to_numpy() - y) ** 2)))
    diff = y[:, None] - d[Q_COLS].to_numpy()
    tau = np.array(QUANTILES)
    return float(np.maximum(tau * diff, (tau - 1) * diff).mean())


class Experiment:
    def __init__(self, df: pd.DataFrame, out_dir: Path):
        self.df, self.out_dir = add_history(df), out_dir
        complete = (self.df[FEATURES].notna().all(axis=1) & self.df[TARGET].notna()).to_numpy()
        self.folds = []
        for start, end in make_folds():
            in_fold = np.asarray((self.df.index >= start) & (self.df.index < end))
            train_days = complete[np.asarray(self.df.index < start)].sum() / (24 * STEPS_PER_HOUR)
            if len(forecast_origins(self.df, in_fold, EVAL_HISTORY)) and train_days >= MIN_TRAIN_DAYS:
                self.folds.append((start, end))
        tune = [f for f in self.folds if f[1] <= TEST_START]
        self.tune_folds = tune[::-1][::TUNE_FOLD_STEP][::-1]   # every third tuning month, last one kept
        logger.info(f'Folds: {len(self.folds)} ({len(tune)} tuning, {len(self.folds) - len(tune)} test); '
                    f'Optuna uses {len(self.tune_folds)} tuning folds')

    def run_chain(self, params, folds, seed, mc_samples, on_fold=None) -> pd.DataFrame:
        """For each month: train on all earlier data, then forecast the month."""
        preds, L, idx = [], params['sequence_length'], self.df.index
        for k, (start, end) in enumerate(folds, start=1):
            train_idx = forecast_origins(self.df, np.asarray(idx < start), L)
            eval_idx = forecast_origins(self.df, np.asarray((idx >= start) & (idx < end)), EVAL_HISTORY)
            rows_end = train_idx[-1] + HORIZON
            x_scaler = StandardScaler().fit(self.df[FEATURES].iloc[:rows_end])
            X = x_scaler.transform(self.df[FEATURES])
            y = self.df[TARGET].to_numpy(dtype=float)
            model = Trainer(input_size=X.shape[1], **params, seed=seed).fit(X, y, train_idx)
            pred, epi_sd = model.predict(X, eval_idx, mc_samples)
            long = to_long(self.df, eval_idx, pred, epi_sd).assign(fold=k, fold_label=fold_label(start, end))
            preds.append(long)
            logger.info(f'    fold {k:3d}/{len(folds)} {fold_label(start, end)} | objective '
                        f'{fold_objective(long):.4f}')
            if on_fold is not None:
                on_fold(k, fold_objective(long))
        return pd.concat(preds, ignore_index=True)

    def search(self, n_trials: int) -> dict:
        """Optuna TPE + Wilcoxon pruner on the tuning folds; resumes from optuna_study.db."""
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        warnings.filterwarnings('ignore', category=optuna.exceptions.ExperimentalWarning)
        n_startup = max(3, min(15, n_trials // 3))
        study = optuna.create_study(
            study_name=f'{S.cell}_{S.config}', load_if_exists=True, direction='minimize',
            storage=f"sqlite:///{(self.out_dir / 'optuna_study.db').as_posix()}",
            sampler=optuna.samplers.TPESampler(multivariate=True, n_startup_trials=n_startup, seed=TUNING_SEED),
            pruner=optuna.pruners.WilcoxonPruner(p_threshold=WILCOXON_P))
        if study.trials:
            study.sampler = optuna.samplers.TPESampler(multivariate=True, n_startup_trials=n_startup,
                                                       seed=TUNING_SEED + len(study.trials))
        for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
            study.tell(t.number, state=TrialState.FAIL)
        counted = (TrialState.COMPLETE, TrialState.PRUNED)

        def objective(trial: optuna.Trial) -> float:
            s = PARAM_SPACE
            params = {'sequence_length': trial.suggest_categorical('sequence_length', s['sequence_length']),
                      'hidden_size': trial.suggest_categorical('hidden_size', s['hidden_size']),
                      'num_layers': trial.suggest_int('num_layers', *s['num_layers']),
                      'learning_rate': trial.suggest_float('learning_rate', *s['learning_rate'], log=True),
                      'batch_size': trial.suggest_categorical('batch_size', s['batch_size']),
                      'n_epochs': trial.suggest_categorical('n_epochs', s['n_epochs'])}
            if S.bayes:
                for name, values in BAYES_SPACE.items():
                    params[name] = trial.suggest_categorical(name, values)
            else:
                params['weight_decay'] = trial.suggest_categorical('weight_decay', s['weight_decay'])
            logger.info(f'[Trial {trial.number}] {params}')
            scores = []

            def on_fold(k, value):
                scores.append(value)
                trial.report(value, k)       # the pruner pairs each fold with the same fold of the best trial
                if k < len(self.tune_folds) and trial.should_prune():
                    raise optuna.TrialPruned()

            try:
                self.run_chain(params, self.tune_folds, TUNING_SEED, MC_SAMPLES_TUNE, on_fold)
            except (FloatingPointError, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
                raise optuna.TrialPruned()
            finally:
                gc.collect()
            return float(np.mean(scores))

        done = len(study.get_trials(deepcopy=False, states=counted))
        if done < n_trials:
            study.optimize(objective, callbacks=[optuna.study.MaxTrialsCallback(n_trials, states=counted)])
        pd.DataFrame([{'trial': t.number, 'state': t.state.name, 'value': t.value, **t.params}
                      for t in study.trials]).to_csv(self.out_dir / 'trial_log.csv', index=False)
        logger.info(f'Best trial {study.best_trial.number}: {study.best_value:.4f} {study.best_params}')
        return {'trial': study.best_trial.number, 'objective': study.best_value, 'params': study.best_params}


# ============================================================
# Commands: train, run-all
# ============================================================
def setup_logging(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, force=True, format='%(asctime)s %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S',
                        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / 'run.log', encoding='utf-8')])


def train(cell: str, config: str, seed: int = TUNING_SEED, n_trials: int = N_TRIALS) -> None:
    """Seed 42: Optuna search, then the expanding-window chain over all folds.
    Other seeds: the chain only, with the settings tuned under seed 42."""
    configure(cell, config, seed)
    out_dir = run_folder(cell, config, seed)
    if (out_dir / 'predictions.csv').exists():
        print(f'already done, skipped: {out_dir}')
        return
    setup_logging(out_dir)
    logger.info(f'{cell} + {config} | seed {seed} | device {DEVICE}')
    experiment = Experiment(load_data(), out_dir)
    if seed == TUNING_SEED:
        tuned = experiment.search(n_trials)
    else:
        tuned_file = run_folder(cell, config) / 'best_params.json'
        if not tuned_file.exists():
            sys.exit(f'tune seed {TUNING_SEED} first: {tuned_file} is missing')
        tuned = json.loads(tuned_file.read_text(encoding='utf-8'))
    start = time.time()
    preds = experiment.run_chain(tuned['params'], experiment.folds, seed,
                                 MC_SAMPLES_FINAL if S.bayes else 0)
    minutes = (time.time() - start) / 60
    preds.to_csv(out_dir / 'predictions.csv', index=False)
    info = {**tuned, 'cell': cell, 'configuration': config, 'seed': seed, 'features': FEATURES,
            'n_weights': count_weights(tuned['params']), 'training_minutes': round(minutes, 2)}
    (out_dir / 'best_params.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    logger.info(f'Saved {out_dir} ({minutes:.2f} min)')


def run_all(n_trials: int) -> None:
    for seed in SEEDS:
        for cell in CELLS:
            for config in CONFIGURATIONS:
                train(cell, config, seed, n_trials)


# ============================================================
# Command: evaluate (Section 5.2 metrics, Tables 4-9, Table B1, Figures 2-3)
# ============================================================
def read_forecasts(cell: str, configs: list, seeds: list) -> dict:
    """Test-period forecasts, on the rows that every listed configuration and seed forecast."""
    tables = {}
    for config in configs:
        for seed in seeds:
            d = pd.read_csv(run_folder(cell, config, seed) / 'predictions.csv',
                            parse_dates=['forecast_time', 'target_time'])
            d = d[d['target_time'] >= TEST_START].dropna(subset=[TARGET])
            tables[(config, seed)] = d.set_index(['forecast_time', 'lead']).sort_index()
    common = None
    for d in tables.values():
        common = d.index if common is None else common.intersection(d.index)
    return {key: d.loc[common].reset_index() for key, d in tables.items()}


def pinball_rows(d: pd.DataFrame) -> np.ndarray:
    diff = d[TARGET].to_numpy()[:, None] - d[Q_COLS].to_numpy()
    tau = np.array(QUANTILES)
    return np.maximum(tau * diff, (tau - 1) * diff).mean(axis=1)


def coverage(d: pd.DataFrame) -> float:
    """Extreme-hour coverage C: share of extreme hours at or below the 99th percentile (Eq. 6)."""
    e = d[TARGET] > EXTREME_THRESHOLD
    return float((d.loc[e, TARGET] <= d.loc[e, 'q99']).mean())


def calibration_error(d: pd.DataFrame) -> float:
    """CE: mean |observed share below each quantile - its level| (Eq. 8)."""
    return float(np.mean([abs((d[TARGET] <= d[c]).mean() - q) for c, q in zip(Q_COLS, QUANTILES)]))


def diebold_mariano(differential: np.ndarray, h: int) -> tuple:
    """Diebold-Mariano statistic with the Harvey et al. (1997) correction -> (statistic, p-value) (Eq. 9)."""
    n, mean = len(differential), differential.mean()
    gamma = [np.sum((differential[k:] - mean) * (differential[:n - k] - mean)) / n for k in range(min(h, n - 1))]
    variance = (gamma[0] + 2 * sum(gamma[1:])) / n
    if variance <= 0:
        return np.nan, np.nan
    statistic = mean / np.sqrt(variance) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(statistic), float(2 * stats.t.sf(abs(statistic), df=n - 1))


def dm_text(baseline: pd.DataFrame, proposed: pd.DataFrame, name: str) -> str:
    """Pinball-loss differential averaged over the leads of each origin; > 0 favours the proposed model."""
    diff = pd.Series(pinball_rows(baseline) - pinball_rows(proposed))
    per_origin = diff.groupby(baseline['forecast_time'].to_numpy()).mean().to_numpy()
    _, p = diebold_mariano(per_origin, HORIZON)
    if p >= 0.05:
        return f'{p:.4f} (no significant difference)'
    winner = 'proposed' if per_origin.mean() > 0 else name
    return f"{'< 0.0001' if p < 0.0001 else f'{p:.4f}'} ({winner} better)"


def build_tables(cells: list) -> dict:
    t4, t5, t6, t7, t8, t9, b1 = [], [], [], [], [], [], []
    for cell in cells:
        five = read_forecasts(cell, list(CONFIGURATIONS), SEEDS)            # Table 4: five-seed mean
        for config in CONFIGURATIONS:
            scores = []
            for seed in SEEDS:
                d = five[(config, seed)]
                y, p = d[TARGET].to_numpy(), d['predicted'].to_numpy()
                e = y > EXTREME_THRESHOLD
                scores.append((np.sqrt(np.mean((p - y) ** 2)), np.mean(np.abs(p - y)), np.mean(np.abs(p - y)[e])))
            rmse, mae, mae_tail = np.mean(scores, axis=0)
            t4.append({'Architecture': cell, 'Configuration': config, 'RMSE (µg/m³)': rmse,
                       'MAE (µg/m³)': mae, 'MAE_tail (µg/m³)': mae_tail})
        one = read_forecasts(cell, list(CONFIGURATIONS), [TUNING_SEED])     # seed 42
        for config in QUANTILE_CONFIGS + ['ATT+MSE+BAYES']:                 # Table 5: r_s
            d = one[(config, TUNING_SEED)]
            spread = d[EPI_COL] if config == 'ATT+MSE+BAYES' else d['q95'] - d['q5']
            t5.append({'Configuration': config, 'Architecture': cell,
                       'r_s': stats.spearmanr(spread, np.abs(d[TARGET] - d['predicted'])).correlation})
        for config in BAYES_CONFIGS:                                         # Table 6: R^epi
            d = one[(config, TUNING_SEED)]
            e = d[TARGET] > EXTREME_THRESHOLD
            t6.append({'Architecture': cell, 'Configuration': config,
                       'R_epi': d.loc[e, EPI_COL].mean() / d.loc[~e, EPI_COL].mean()})
        quant5 = read_forecasts(cell, QUANTILE_CONFIGS, SEEDS)              # Tables 7, 9 (PL): five seeds
        for config in QUANTILE_CONFIGS:
            c = [coverage(quant5[(config, s)]) for s in SEEDS]
            t7.append({'Configuration': config, 'Architecture': cell, 'C mean': np.mean(c),
                       'C SD': np.std(c, ddof=1)})
            d = one[(config, TUNING_SEED)]
            t8.append({'Architecture': cell, 'Configuration': config,
                       **{f'C of {h}': coverage(d[d['lead'] == lead]) for h, lead in LEADS.items()}})
            t9.append({'Architecture': cell, 'Configuration': config, 'CE': calibration_error(d),
                       'PL': np.mean([pinball_rows(quant5[(config, s)]).mean() for s in SEEDS]),
                       'DM p-value': 'Reference (proposed)' if config == PROPOSED else
                       dm_text(d, one[(PROPOSED, TUNING_SEED)], config)})
        for config in CONFIGURATIONS:                                        # Table B1
            info = json.loads((run_folder(cell, config) / 'best_params.json').read_text(encoding='utf-8'))
            configure(cell, config, TUNING_SEED)
            p = info['params']
            b1.append({'Configuration': f'{cell}+{config}', 'T': f"{p['sequence_length']} "
                       f"({int(p['sequence_length'] / STEPS_PER_HOUR)} h)", 'H': p['hidden_size'],
                       'N_L': p['num_layers'], 'eta': p['learning_rate'], 'B': p['batch_size'],
                       'E': p['n_epochs'], 'lambda': p.get('weight_decay', '–'),
                       'sigma_p': p.get('prior_sigma', '–'), 'beta': p.get('kl_beta', '–'),
                       'psi_0': p.get('rho_init', '–'), 'N_w': count_weights(p),
                       't (min)': info.get('training_minutes', np.nan)})
    wide = lambda rows, index, value: (pd.DataFrame(rows).pivot(index=index, columns='Architecture', values=value)
                                       .reindex(columns=cells).add_prefix(f'{value} of '))
    t7_wide = pd.DataFrame(t7).assign(C=lambda d: d['C mean'].map('{:.4f}'.format) + ' ± '
                                      + d['C SD'].map('{:.4f}'.format))
    return {
        'table4_point_error': pd.DataFrame(t4),
        'table5_spread_error_correlation': wide(t5, 'Configuration', 'r_s').reindex(
            QUANTILE_CONFIGS + ['ATT+MSE+BAYES']).reset_index(),
        'table6_epistemic_ratio': pd.DataFrame(t6),
        'table7_extreme_hour_coverage': wide(t7_wide.to_dict('records'), 'Configuration', 'C').reindex(
            QUANTILE_CONFIGS).reset_index(),
        'table8_coverage_by_lead': pd.DataFrame(t8),
        'table9_calibration_pinball_dm': pd.DataFrame(t9),
        'tableB1_hyperparameters': pd.DataFrame(b1),
        '_coverage_five_seeds': pd.DataFrame(t7),
    }


STYLE = {'PINBALL': ('#009E73', ':', 'o', 'PINBALL'), 'ATT+PINBALL': ('#D55E00', '--', 's', 'ATT+PINBALL'),
         PROPOSED: ('#0072B2', '-', 'D', 'ATT+PINBALL+BAYES (proposed)')}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 10,
                     'axes.linewidth': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'savefig.dpi': 600})
FIGURE3_CELL, FIGURE3_LEAD = 'RNN', LEADS['6h']
FIGURE3_PANELS = {'a': ('Early haze-season episode', '2019-08-02', '2019-08-14'),
                  'b': ('Persistent high concentrations', '2019-08-30', '2019-09-11'),
                  'c': ('Rapid build-up with abrupt peaks', '2019-09-12', '2019-09-24')}


def figure2(tables: dict, cells: list, out_dir: Path) -> None:
    """(a) C of the nine quantile models, five-seed mean ± SD; (b)-(d) C by lead time per architecture."""
    five, by_lead = tables['_coverage_five_seeds'], tables['table8_coverage_by_lead']
    fig = plt.figure(figsize=(7.2, 5.2))
    grid = fig.add_gridspec(2, len(cells), height_ratios=[1.15, 1], hspace=0.55, wspace=0.12)
    ax = fig.add_subplot(grid[0, :])
    rows = five.sort_values('C mean').reset_index(drop=True)
    for i, r in rows.iterrows():
        colour, _, marker, _ = STYLE[r['Configuration']]
        ax.errorbar(r['C mean'], i, xerr=r['C SD'], fmt=marker, color=colour, capsize=3, markersize=5)
    ax.set_yticks(range(len(rows)), [f"{r.Architecture}+{r.Configuration}" for r in rows.itertuples()])
    for label, r in zip(ax.get_yticklabels(), rows.itertuples()):
        if r.Configuration == PROPOSED:
            label.set_fontweight('bold')
    ax.set_xlabel('Extreme-hour coverage C (five-seed mean ± SD)')
    ax.set_title('(a) Coverage of extreme hours', loc='left')
    first = None
    for letter, cell in zip('bcd', cells):
        ax = fig.add_subplot(grid[1, cells.index(cell)], sharey=first)
        first = first or ax
        for config in QUANTILE_CONFIGS:
            r = by_lead[(by_lead['Architecture'] == cell) & (by_lead['Configuration'] == config)].iloc[0]
            colour, style, marker, _ = STYLE[config]
            ax.plot(range(len(LEADS)), [r[f'C of {h}'] for h in LEADS], color=colour, linestyle=style,
                    marker=marker, markersize=4, linewidth=1.2)
        ax.set_xticks(range(len(LEADS)), [h.replace('h', ' h') for h in LEADS])
        ax.set_xlabel('Lead time')
        ax.set_title(f'({letter}) {cell}-based model', loc='left')
        if letter == 'b':
            ax.set_ylabel('C')
        else:
            ax.tick_params(labelleft=False)
    handles = [plt.Line2D([], [], color=STYLE[c][0], linestyle=STYLE[c][1], marker=STYLE[c][2], label=STYLE[c][3])
               for c in [PROPOSED, 'ATT+PINBALL', 'PINBALL']]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.02))
    for ext in ('png', 'pdf'):
        fig.savefig(out_dir / f'figure2_coverage.{ext}', bbox_inches='tight')


def figure3(out_dir: Path) -> None:
    """Observed PM2.5, upper bounds (q99) of the three quantile models and the proposed 90 % interval,
    RNN-based models, 6 h ahead, in three periods of the 2019 haze season (seed 42)."""
    forecasts = read_forecasts(FIGURE3_CELL, QUANTILE_CONFIGS, [TUNING_SEED])
    fig, axes = plt.subplots(len(FIGURE3_PANELS), 1, figsize=(7.2, 7.8))
    for ax, (letter, (title, first_day, last_day)) in zip(axes, FIGURE3_PANELS.items()):
        start, end = pd.Timestamp(first_day), pd.Timestamp(last_day) + pd.Timedelta(hours=23)
        sel = {c: d[(d['lead'] == FIGURE3_LEAD) & d['target_time'].between(start, end)].sort_values('target_time')
               for (c, _), d in forecasts.items()}
        p = sel[PROPOSED]
        ax.fill_between(p['target_time'], p['q5'], p['q95'], color='#0072B2', alpha=0.15, linewidth=0,
                        label='Proposed 90% interval')
        ax.plot(p['target_time'], p[TARGET], color='black', linewidth=1.2, label='Observed PM$_{2.5}$')
        for config in QUANTILE_CONFIGS:
            colour, style, _, name = STYLE[config]
            ax.plot(sel[config]['target_time'], sel[config]['q99'], color=colour, linestyle=style, linewidth=1.2,
                    label=f'Upper bound: {name}')
        ax.axhline(EXTREME_THRESHOLD, color='grey', linewidth=0.8, linestyle='-.', label='Extreme threshold')
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.set_title(f'({letter}) {title}', loc='left')
        ax.set_ylabel('PM$_{2.5}$ (µg m$^{-3}$)')
    axes[-1].set_xlabel('Target time (2019), forecast 6 h ahead')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False)
    for ext in ('png', 'pdf'):
        fig.savefig(out_dir / f'figure3_haze_episodes.{ext}', bbox_inches='tight')


def evaluate() -> None:
    out_dir = RESULTS_DIR / 'paper'
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = [c for c in CELLS if all((run_folder(c, k, s) / 'predictions.csv').exists()
                                     for k in CONFIGURATIONS for s in SEEDS)]
    if not cells:
        sys.exit(f'no complete set of 6 configurations x 5 seeds under {RESULTS_DIR}; run run-all first')
    tables = build_tables(cells)
    pd.set_option('display.width', 220)
    for name, table in tables.items():
        if not name.startswith('_'):
            table.to_csv(out_dir / f'{name}.csv', index=False, float_format='%.4f')
            print(f'\n{name}\n' + table.round(4).to_string(index=False))
    figure2(tables, cells, out_dir)
    if FIGURE3_CELL in cells:
        figure3(out_dir)
    print(f'\nTables and figures: {out_dir}')
    plt.show()


# ============================================================
# main
# ============================================================
def main() -> None:
    global N_TRIALS, MC_SAMPLES_TUNE, MC_SAMPLES_FINAL, LAST_FOLD, RESULTS_DIR, SEEDS
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    sub = parser.add_subparsers(dest='command', required=True)
    p_train = sub.add_parser('train', help='one configuration')
    p_train.add_argument('--cell', choices=CELLS, required=True)
    p_train.add_argument('--config', choices=list(CONFIGURATIONS), required=True)
    p_train.add_argument('--seed', type=int, default=TUNING_SEED)
    sub.add_parser('run-all', help='all 18 configurations, seeds 42-46')
    sub.add_parser('evaluate', help='Tables 4-9, Table B1, Figures 2-3')
    for p in sub.choices.values():
        p.add_argument('--smoke', action='store_true', help='quick test: few folds, trials and epochs')
    args = parser.parse_args()
    warnings.filterwarnings('ignore', message='RNN module weights are not part of single contiguous')
    torch.set_flush_denormal(True)
    if args.smoke:
        N_TRIALS, MC_SAMPLES_TUNE, MC_SAMPLES_FINAL = 3, 4, 10
        PARAM_SPACE['n_epochs'] = [1]
        LAST_FOLD = pd.Timestamp('2019-08-01')
        RESULTS_DIR = ROOT / 'results_smoke'
        SEEDS = [42, 43]
    if args.command == 'train':
        train(args.cell, args.config, args.seed, N_TRIALS)
    elif args.command == 'run-all':
        run_all(N_TRIALS)
    else:
        evaluate()


if __name__ == '__main__':
    main()
