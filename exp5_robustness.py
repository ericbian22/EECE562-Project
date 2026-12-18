"""Experiment 5: robustness of the backtest conclusions.

Re-runs the whole pipeline (Baum-Welch on the training period, HMM filter,
MDP by policy iteration, backtest on the test period) while varying
  (a) the risk-aversion parameter lambda,
  (b) the train/test split date,
  (c) the data set: S&P 500 index (^GSPC, price only) with training from 1950.
Prints tables and writes results/robustness.npz.

Run:  python exp5_robustness.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

import data
import hmm
import mdp
from exp4_backtest import U, RHO, run_policy, run_weights, metrics

RESULTS = Path(__file__).parent / "results"
KAPPA = 5e-4
_fit_cache = {}


def fit(ticker, start, split):
    """HMM fitted on returns before `split`; cached per (ticker, split)."""
    key = (ticker, split)
    if key not in _fit_cache:
        prices = data.load_prices(ticker, start=start)
        r = data.log_returns(prices)
        ntr = int((r.index < split).sum())
        y = r.values
        est, _, finals = hmm.baum_welch(y[:ntr], X=2, n_init=8, rng=np.random.default_rng(562))
        gamma, _, pi, _ = hmm.hmm_smoother(y, est)
        irx = data.load_prices("^IRX", start="1993-01-29")
        # the cached T-bill series starts in 1993; earlier dates take its first value
        rf = irx.reindex(r.index).ffill().bfill().values / 100 / 252
        _fit_cache[key] = dict(dates=r.index, y=y, ntr=ntr, est=est, f=pi.argmax(1),
                               s=gamma.argmax(1), rf=rf,
                               n_best=int((finals > finals.max() - 1e-2).sum()))
    return _fit_cache[key]


def pipeline(ticker="SPY", start="1993-01-29", split="2016-01-01", lam=3.0):
    d = fit(ticker, start, split)
    y, ntr, est, rf = d["y"], d["ntr"], d["est"], d["rf"]
    rf_train = rf[:ntr].mean()
    q_shared = np.full(2, y[:ntr].mean())
    pol = {}
    for name, q in [("fit", est.q), ("shr", q_shared)]:
        Pu, c = mdp.build_mdp(est.P, q, est.sigma2, U, rf_train, lam, KAPPA)
        pol[name] = mdp.policy_iteration(Pu, c, RHO)[1]
    sl = slice(ntr - 1, None)
    R = np.exp(y) - 1
    Rt, rft, ft, st = R[sl], rf[sl], d["f"][sl], d["s"][sl]
    runs = {
        "buy & hold": run_weights(np.ones(len(Rt) - 1), Rt, rft, KAPPA),
        "MDP shared": run_policy(pol["shr"], ft, Rt, rft, KAPPA),
        "MDP fitted": run_policy(pol["fit"], ft, Rt, rft, KAPPA),
        "shared/smoothed*": run_policy(pol["shr"], st, Rt, rft, KAPPA),
    }
    wbar = runs["MDP shared"][1].mean()
    runs["static mix"] = run_weights(np.full(len(Rt) - 1, wbar), Rt, rft, 0.0, w0=wbar)
    info = dict(years=(len(Rt) - 1) / 252, ntr=ntr, n_best=d["n_best"],
                vol=np.sqrt(252 * est.sigma2), mean=252 * est.q, stay=np.diag(est.P))
    return {n: metrics(net, w, rft[1:]) for n, (net, w) in runs.items()}, info


def show(title, res, info):
    print(f"\n--- {title} | train N = {info['ntr']}, test {info['years']:.1f} yr | "
          f"vol {info['vol'].round(3)}, mean {info['mean'].round(3)}, P_ii {info['stay'].round(4)}, "
          f"EM starts at best {info['n_best']}/8")
    print(f"{'strategy':18s} {'ret':>7s} {'vol':>7s} {'Sharpe':>7s} {'maxDD':>7s} {'trades':>7s} {'avg w':>6s}")
    for n, m in res.items():
        print(f"{n:18s} {m['ret']:7.1%} {m['vol']:7.1%} {m['sharpe']:7.2f} {m['mdd']:7.1%} "
              f"{m['trades']:7d} {m['avg_w']:6.2f}")


def main():
    rows = []

    def record(label, res):
        for n, m in res.items():
            rows.append((label, n, m["ret"], m["vol"], m["sharpe"], m["mdd"], m["trades"], m["avg_w"]))

    print("=== (a) risk aversion lambda, SPY, split 2016 ===")
    for lam in [1.0, 2.0, 3.0, 5.0, 8.0]:
        res, info = pipeline(lam=lam)
        show(f"lambda = {lam:g}", res, info)
        record(f"lambda={lam:g}", res)

    print("\n=== (b) train/test split date, SPY, lambda = 3 ===")
    for split in ["2006-01-01", "2011-01-01", "2016-01-01", "2021-01-01"]:
        res, info = pipeline(split=split)
        show(f"split {split}", res, info)
        record(f"split={split}", res)

    print("\n=== (c) S&P 500 index from 1950 (price only), split 2016, lambda = 3 ===")
    res, info = pipeline(ticker="^GSPC", start="1950-01-03")
    show("^GSPC", res, info)
    record("GSPC", res)

    arr = np.array(rows, dtype=object)
    np.savez(RESULTS / "robustness.npz", case=arr[:, 0].astype(str), strategy=arr[:, 1].astype(str),
             values=arr[:, 2:].astype(float), columns=["ret", "vol", "sharpe", "mdd", "trades", "avg_w"])


if __name__ == "__main__":
    main()
