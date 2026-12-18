"""Experiment 2: two-state Gaussian HMM fitted to SPY daily log returns.

Parameters are estimated by Baum-Welch on the training period only (before
2016-01-01) and then held fixed. Outputs:

  results/spy_hmm.npz      fitted parameters and the filtered / smoothed
                           regime probabilities for the whole sample
  figures/fig2_regimes     price with turbulent periods shaded, and the
                           filtered vs smoothed probability of turbulence
  printed table            parameters, bootstrap standard errors, fit quality,
                           filter lag and switching counts

Run:  python exp2_spy_fit.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import data
import hmm
from plotstyle import TEXT_W, SERIES, save

RESULTS = Path(__file__).parent / "results"
SPLIT = "2016-01-01"
N_BOOT = 40


def episodes(flag):
    """(start, end) index pairs of runs where the boolean array is True."""
    d = np.diff(np.concatenate([[0], flag.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def gaussian_loglik(y, m, v):
    return (-0.5 * (np.log(2 * np.pi * v) + (y - m)**2 / v)).sum()


def main():
    rng = np.random.default_rng(562)
    prices = data.load_prices("SPY")
    r = data.log_returns(prices)
    train, test = data.train_test_split(r, SPLIT)
    ytr, yte, y = train.values, test.values, r.values
    ntr = len(ytr)

    est, hist, finals = hmm.baum_welch(ytr, X=2, n_init=10, rng=rng)
    pinf = hmm.stationary_distribution(est.P)

    # Whole-sample inference with the training-period parameters.
    # pi_k (filter) uses y_{1:k} only; gamma_k (smoother) and Viterbi use the
    # whole sample and are after-the-fact references, not tradable signals.
    gamma, _, pi, _ = hmm.hmm_smoother(y, est)
    vit = hmm.viterbi(y, est)
    f_map, s_map = pi.argmax(1), gamma.argmax(1)

    # Fit quality: training and held-out log-likelihood vs a single Gaussian
    _, _, ll_tr = hmm.hmm_filter(ytr, est)
    _, _, ll_te = hmm.hmm_filter(yte, hmm.HMMParams(est.P, est.q, est.sigma2, pinf))
    m, v = ytr.mean(), ytr.var()

    # Parametric bootstrap standard errors: simulate from the fitted model,
    # refit, and take the spread of the re-estimates.
    boot = np.zeros((N_BOOT, 6))
    for b in range(N_BOOT):
        _, yb = hmm.simulate(est, ntr, rng)
        eb, _, _ = hmm.baum_welch(yb, X=2, n_init=2, rng=rng, init=est)
        boot[b] = np.concatenate([np.diag(eb.P), 252 * eb.q, np.sqrt(252 * eb.sigma2)])
    se = boot.std(axis=0)

    # Residual tails: y standardised by its smoothed-state mean and std
    z = (y - est.q[s_map]) / np.sqrt(est.sigma2[s_map])
    kurt = lambda a: ((a - a.mean())**4).mean() / a.var()**2

    # Filter lag: days from the start of each smoothed turbulent episode
    # (lasting at least 5 days) until the filter's MAP state is turbulent.
    lags = []
    for s, e in episodes(s_map == 1):
        if e - s >= 5:
            hit = np.flatnonzero(f_map[s:e] == 1)
            lags.append(hit[0] if len(hit) else np.nan)
    lags = np.array(lags, dtype=float)

    np.savez(RESULTS / "spy_hmm.npz", P=est.P, q=est.q, sigma2=est.sigma2, pi0=est.pi0,
             pinf=pinf, dates=r.index.values.astype("datetime64[D]").astype(str),
             y=y, price=prices.loc[r.index].values, pi=pi, gamma=gamma, viterbi=vit,
             n_train=ntr, boot=boot)

    np.set_printoptions(precision=4, suppress=True)
    sw = lambda a: int((np.diff(a) != 0).sum())
    print(f"train {train.index[0].date()} to {train.index[-1].date()} (N={ntr}), "
          f"test {test.index[0].date()} to {test.index[-1].date()} (N={len(yte)})")
    print(f"EM iterations = {len(hist)}, starts at best log-lik = "
          f"{int((finals > finals.max() - 1e-2).sum())}/10")
    print("                      calm      turbulent")
    print(f"P_ii                : {est.P[0,0]:.4f}    {est.P[1,1]:.4f}    (s.e. {se[0]:.4f}, {se[1]:.4f})")
    print(f"expected duration   : {1/(1-est.P[0,0]):.1f}      {1/(1-est.P[1,1]):.1f}   days")
    print(f"ann. mean q         : {252*est.q[0]:+.3f}    {252*est.q[1]:+.3f}    (s.e. {se[2]:.3f}, {se[3]:.3f})")
    print(f"ann. vol sigma      : {np.sqrt(252*est.sigma2[0]):.3f}     {np.sqrt(252*est.sigma2[1]):.3f}     (s.e. {se[4]:.3f}, {se[5]:.3f})")
    print(f"stationary pi_inf   : {pinf[0]:.3f}     {pinf[1]:.3f}")
    print(f"log-lik/day train   : HMM {ll_tr/ntr:.4f}   Gaussian {gaussian_loglik(ytr, m, v)/ntr:.4f}")
    print(f"log-lik/day test    : HMM {ll_te/len(yte):.4f}   Gaussian {gaussian_loglik(yte, m, v)/len(yte):.4f}")
    print(f"kurtosis            : raw returns {kurt(y):.1f}, standardised by smoothed state {kurt(z):.1f} (Gaussian = 3)")
    for name, sl in [("train", slice(0, ntr)), ("test", slice(ntr, None))]:
        print(f"{name}: share of days turbulent  filter {f_map[sl].mean():.3f}  smoother {s_map[sl].mean():.3f}  "
              f"Viterbi {vit[sl].mean():.3f};  switches  filter {sw(f_map[sl])}  smoother {sw(s_map[sl])}  Viterbi {sw(vit[sl])};  "
              f"filter/smoother disagreement {np.mean(f_map[sl] != s_map[sl]):.3f}")
    print(f"filter lag at onset of turbulent episodes (>=5 days, n={len(lags)}): "
          f"median {np.nanmedian(lags):.0f} days, mean {np.nanmean(lags):.1f}, "
          f"90th pct {np.nanpercentile(lags, 90):.0f}, never detected {int(np.isnan(lags).sum())}")
    print(f"realised ann. mean of y by smoothed state, TEST period: "
          f"calm {252*yte[s_map[ntr:]==0].mean():+.3f}, turbulent {252*yte[s_map[ntr:]==1].mean():+.3f}")
    print(f"realised ann. mean of y_(k+1) by FILTER state at k, TEST period: "
          f"calm {252*yte[1:][f_map[ntr:-1]==0].mean():+.3f}, turbulent {252*yte[1:][f_map[ntr:-1]==1].mean():+.3f}")

    make_figure()


def make_figure():
    d = np.load(RESULTS / "spy_hmm.npz")
    dates = pd.to_datetime(d["dates"])
    ntr = int(d["n_train"])
    split = dates[ntr]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(TEXT_W, 3.4),
                                   gridspec_kw=dict(height_ratios=[1.4, 1], hspace=0.5))
    ax1.semilogy(dates, d["price"], color="#222222", linewidth=0.7)
    # shading: Viterbi path (after the fact) in training, filter MAP (online) in test
    shade = np.where(np.arange(len(dates)) < ntr, d["viterbi"] == 1, d["pi"].argmax(1) == 1)
    for s, e in episodes(shade):
        ax1.axvspan(dates[s], dates[min(e, len(dates) - 1)], color=SERIES[1]["color"], alpha=0.22, linewidth=0)
    ax1.set_ylabel("SPY (log scale)")
    ax1.grid(False)
    ax1.set_xlim(dates[0], dates[-1])
    ax1.axvline(split, color="#555555", linewidth=0.8, linestyle=":")
    top = ax1.get_ylim()[1]
    ax1.text(split, top, "train (shading: Viterbi) ", fontsize=7, ha="right", va="bottom")
    ax1.text(split, top, " test (shading: filter)", fontsize=7, ha="left", va="bottom")

    # Detail window in the test period: the filter lags the smoother at the
    # start and end of each turbulent episode.
    z0, z1 = pd.Timestamp("2019-07-01"), pd.Timestamp("2021-01-01")
    m = (dates >= z0) & (dates < z1)
    ax1.axvspan(z0, z1, ymin=0, ymax=0.03, color="#222222", linewidth=0)
    ax2.plot(dates[m], d["pi"][m, 1], label="filter $\\pi_k$ (online)",
             color=SERIES[0]["color"], linewidth=1.0)
    ax2.plot(dates[m], d["gamma"][m, 1], label="smoother $\\pi_{k|N}$ (after the fact)",
             color=SERIES[1]["color"], linewidth=1.0, linestyle="--")
    ax2.set_xlim(z0, z1)
    ax2.set_ylabel("Pr(turbulent)")
    ax2.set_ylim(-0.03, 1.03)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig2_regimes")


if __name__ == "__main__":
    import sys
    make_figure() if "--plot-only" in sys.argv else main()
