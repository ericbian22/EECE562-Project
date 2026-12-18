# EECE 562 Project: HMM Regime Detection and MDP Stock Allocation

Simulation code for a course project in EECE 562 (Statistical Signal Processing, UBC).
A two-state Gaussian hidden Markov model (HMM) is fitted to daily S&P 500 returns to
detect calm and turbulent market regimes, and a Markov decision process (MDP) uses the
HMM filter to choose the share of money held in stocks.

## Setup

Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Daily prices come from Yahoo Finance through `yfinance`. The files used for the
reported results are cached in `data/`, so no download is needed. To download fresh
data, delete the CSV files in `data/` and run the experiments again.

## Running the experiments

Run the scripts from the repository root, in this order. Later experiments read the
results saved by earlier ones.

```
python exp1_synthetic.py      # 1. test the HMM estimator on simulated data
python exp2_spy_fit.py        # 2. fit the HMM to SPY returns (train before 2016)
python exp3_policy.py         # 3. solve the allocation MDP for a grid of trading costs
python exp4_backtest.py       # 4. backtest the policies on 2016-2026
python exp5_robustness.py     # 5. other split dates, risk settings and the S&P 500 index
python exp6_belief_grid.py    # 6. MDP on the binned filter probability
python exp7_checks.py         # 7. checks: one-day rule, value of the true state, bootstrap
```

Experiments 1 to 6 print their numbers, save them to `results/`, and write figures to
`figures/`; experiment 7 only prints. Experiments 1, 2, 3, 4 and 6 accept `--plot-only` to redraw the figures
from the saved results without recomputing:

```
python exp4_backtest.py --plot-only
```

Two extra scripts are optional:

```
python check_hmm_synthetic.py   # quick sanity check of hmm.py
python explore_datasets.py      # compares candidate tickers (SPY, QQQ, IWM, TLT, ^GSPC)
```

## Files

| File | Purpose |
|---|---|
| `hmm.py` | HMM filter, smoother, Viterbi algorithm and EM (Baum-Welch) estimation |
| `mdp.py` | Allocation MDP, value iteration and policy iteration |
| `data.py` | Price download and caching, log returns, train/test split |
| `plotstyle.py` | Shared figure style |
| `exp1_synthetic.py` – `exp7_checks.py` | The seven experiments |
| `data/` | Cached price data |
| `results/` | Saved numerical results (`.npz`) |
| `figures/` | Figures produced by the experiments |
