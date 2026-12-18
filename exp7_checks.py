"""Experiment 7: checks on the interpretation of the backtest.

  A. One-day rule. Compares the MDP policy with (i) the rule that minimises
     today's cost including the trading cost and (ii) the MDP solved at zero
     trading cost.
  B. Value of the true state. Simulates return paths from the fitted HMM with
     equal state means, where the true state is known, and runs the same
     policy on the true state and on the filter estimate.
  C. Fitted means. Bootstrap spread of the fitted mean gap, and the mean
     next-day return after each filter estimate on the TRAINING period.
  D. Sharpe difference. Paired block bootstrap of the difference between the
     shared-mean MDP and buy and hold.
  E. Smaller numbers quoted in the paper.

Run:  python exp7_checks.py     (after exp2, exp4 and exp6)
"""

from pathlib import Path

import numpy as np
import pandas as pd

import data
import hmm
import mdp
from exp4_backtest import U, LAM, RHO, run_policy, run_weights, metrics

RESULTS = Path(__file__).parent / "results"
N_PATHS = 200
N_BOOT = 4000
BLOCK = 21


def myopic_policy(c):
    """Rule that minimises today's cost c(s, u), trading cost included."""
    return c.argmin(axis=0)


def sharpe(net, rf):
    ex = net - rf
    return ex.mean() / ex.std() * np.sqrt(252)


def main():
    rng = np.random.default_rng(562)
    d = np.load(RESULTS / "spy_hmm.npz")
    dates = pd.to_datetime(d["dates"])
    ntr = int(d["n_train"])
    y = d["y"]
    P, q, sigma2 = d["P"], d["q"], d["sigma2"]
    f_map, s_map = d["pi"].argmax(1), d["gamma"].argmax(1)
    R = np.exp(y) - 1
    irx = data.load_prices("^IRX", start="1993-01-29").reindex(dates).ffill().bfill()
    rf = irx.values / 100 / 252
    rf_train = rf[:ntr].mean()
    q_shared = np.full(2, y[:ntr].mean())
    sl = slice(ntr - 1, None)
    Rt, rft, ft = R[sl], rf[sl], f_map[sl]
    np.set_printoptions(precision=3, suppress=True)

    # ---------------------------------------------------------------- A
    print("A. One-day rule")
    kbs = [0, 1, 2, 5, 10, 25, 50, 100, 200]
    for name, qq in [("fitted", q), ("shared", q_shared)]:
        pol0 = mdp.policy_iteration(*mdp.build_mdp(P, qq, sigma2, U, rf_train, LAM, 0.0), RHO)[1]
        print(f"  {name} means: cost (bp) | MDP = today's-cost rule | MDP = MDP at zero cost | "
              f"trades MDP / today's-cost rule (test)")
        for kb in kbs:
            k = kb * 1e-4
            Pu, c = mdp.build_mdp(P, qq, sigma2, U, rf_train, LAM, k)
            pol = mdp.policy_iteration(Pu, c, RHO)[1]
            my = myopic_policy(c)
            t_mdp = metrics(*run_policy(pol, ft, Rt, rft, k), rft[1:])
            t_my = metrics(*run_policy(my, ft, Rt, rft, k), rft[1:])
            print(f"    {kb:4d} | {str(np.array_equal(pol, my)):5s} | {str(np.array_equal(pol, pol0)):5s} | "
                  f"{t_mdp['trades']:4d} / {t_my['trades']:4d}   Sharpe {t_mdp['sharpe']:.2f} / {t_my['sharpe']:.2f}")

    # ---------------------------------------------------------------- B
    print("\nB. Value of the true state (simulated, equal means)")
    T = len(Rt)
    par = hmm.HMMParams(P, q_shared, sigma2, hmm.stationary_distribution(P))
    k5 = 5e-4
    pol = mdp.policy_iteration(*mdp.build_mdp(P, q_shared, sigma2, U, rf_train, LAM, k5), RHO)[1]
    rfs = np.full(T, rf_train)
    res = np.zeros((N_PATHS, 5))
    for n in range(N_PATHS):
        x, ys = hmm.simulate(par, T, rng)
        Rs = np.exp(ys) - 1
        gam, _, pi, _ = hmm.hmm_smoother(ys, par)
        m_true = metrics(*run_policy(pol, x, Rs, rfs, k5), rfs[1:])
        m_filt = metrics(*run_policy(pol, pi.argmax(1), Rs, rfs, k5), rfs[1:])
        m_smo = metrics(*run_policy(pol, gam.argmax(1), Rs, rfs, k5), rfs[1:])
        m_bh = metrics(*run_weights(np.ones(T - 1), Rs, rfs, k5), rfs[1:])
        res[n] = [m_true["sharpe"], m_filt["sharpe"], m_smo["sharpe"], m_bh["sharpe"],
                  m_filt["trades"] / max(m_true["trades"], 1)]
    mean, se = res.mean(0), res.std(0) / np.sqrt(N_PATHS)
    print(f"  {N_PATHS} paths of {T} days, trading cost 5 bp")
    for lab, i in [("true state", 0), ("filter estimate", 1), ("smoother estimate", 2), ("buy and hold", 3)]:
        print(f"  Sharpe, {lab:18s}: {mean[i]:.2f}  (s.e. of the mean {se[i]:.2f})")
    dd = res[:, 0] - res[:, 1]
    print(f"  true minus filter      : {dd.mean():.3f}  (s.e. {dd.std() / np.sqrt(N_PATHS):.3f})")
    dd = res[:, 2] - res[:, 0]
    print(f"  smoother minus true    : {dd.mean():.3f}  (s.e. {dd.std() / np.sqrt(N_PATHS):.3f})")
    print(f"  trades, filter / true  : {mean[4]:.1f}")

    # ---------------------------------------------------------------- C
    print("\nC. Fitted means")
    boot = d["boot"]
    gap = boot[:, 2] - boot[:, 3]
    print(f"  fitted gap q1 - q2 = {252 * (q[0] - q[1]):+.3f} a year, bootstrap s.e. {gap.std():.3f} "
          f"({len(gap)} resamples)")
    for lab, a, b in [("train", 0, ntr), ("test", ntr, len(y))]:
        yy, ff, ss = y[a:b], f_map[a:b], s_map[a:b]
        print(f"  {lab}: mean of y_k+1 after filter estimate at k: calm {252 * yy[1:][ff[:-1] == 0].mean():+.3f}, "
              f"turbulent {252 * yy[1:][ff[:-1] == 1].mean():+.3f};  "
              f"mean of y_k by smoother state: calm {252 * yy[ss == 0].mean():+.3f}, "
              f"turbulent {252 * yy[ss == 1].mean():+.3f}")

    # ---------------------------------------------------------------- D
    print("\nD. Sharpe difference, shared-mean MDP minus buy and hold (test, 5 bp)")
    net_m, w_m = run_policy(pol, ft, Rt, rft, k5)
    net_b, _ = run_weights(np.ones(T - 1), Rt, rft, k5)
    r1 = rft[1:]
    n = len(net_m)
    diff0 = sharpe(net_m, r1) - sharpe(net_b, r1)
    nb = int(np.ceil(n / BLOCK))
    diffs, singles = np.empty(N_BOOT), np.empty(N_BOOT)
    for b in range(N_BOOT):
        starts = rng.integers(0, n, size=nb)
        idx = ((starts[:, None] + np.arange(BLOCK)[None, :]) % n).ravel()[:n]
        s_m, s_b = sharpe(net_m[idx], r1[idx]), sharpe(net_b[idx], r1[idx])
        diffs[b], singles[b] = s_m - s_b, s_b
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"  daily correlation of the two return series: {np.corrcoef(net_m, net_b)[0, 1]:.2f}")
    print(f"  difference {diff0:+.2f}, s.e. {diffs.std():.2f}, 95% interval [{lo:+.2f}, {hi:+.2f}]  "
          f"(circular block bootstrap, blocks of {BLOCK} days, {N_BOOT} resamples)")
    print(f"  for comparison, s.e. of the single buy-and-hold Sharpe ratio: {singles.std():.2f}")

    # ---------------------------------------------------------------- E
    print("\nE. Smaller numbers")
    print(f"  cash rate, training mean: {252 * rf_train:.3%} a year;  shared mean: {252 * q_shared[0]:.3%} a year (log return)")
    m_m, m_b = metrics(net_m, w_m, r1), metrics(net_b, np.ones(n), r1)
    tdates = dates[sl][1:]

    def dd_dates(net):
        wealth = np.cumprod(1 + net)
        dd = 1 - wealth / np.maximum.accumulate(wealth)
        t = dd.argmax()
        return dd.max(), tdates[wealth[:t + 1].argmax()].date(), tdates[t].date()

    for lab, w in [("average-share mix", w_m.mean()), ("volatility-matched mix", m_m["vol"] / m_b["vol"])]:
        net_s, w_s = run_weights(np.full(n, w), Rt, rft, 0.0, w0=w)
        ms = metrics(net_s, w_s, r1)
        print(f"  {lab}: {w:.2f} stocks, vol {ms['vol']:.1%}, Sharpe {ms['sharpe']:.2f}, "
              f"max drawdown {ms['mdd']:.1%} (peak {dd_dates(net_s)[1]}, low {dd_dates(net_s)[2]})")
    print(f"  MDP shared mean: vol {m_m['vol']:.1%}, max drawdown {m_m['mdd']:.1%} "
          f"(peak {dd_dates(net_m)[1]}, low {dd_dates(net_m)[2]})")
    print(f"  buy and hold max drawdown: peak {dd_dates(net_b)[1]}, low {dd_dates(net_b)[2]}")
    for lab, net in [("MDP shared mean", net_m), ("buy and hold", net_b)]:
        print(f"  {lab}: compound return {np.prod(1 + net) ** (252 / n) - 1:.1%}, "
              f"mean daily return x 252 {252 * net.mean():.1%}, mean excess x 252 {252 * (net - r1).mean():.1%}")
    g = np.load(RESULTS / "belief_grid.npz")
    print("  belief grid, trades by cost (bp)", list(g["kappa_bps"]))
    for K, tr, te in zip(g["Ks"], g["trades_train"], g["trades_test"]):
        print(f"    K = {K:2d}  train {tr}   test {te}")
    print(f"  years: train {ntr / 252:.1f}, test {(len(y) - ntr) / 252:.1f}")


if __name__ == "__main__":
    main()
