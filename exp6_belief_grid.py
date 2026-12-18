"""Experiment 6: MDP on a discretised filter belief.

The certainty-equivalent policy of Experiment 4 sees only the filter's MAP
regime and so cannot tell a confident reading from a marginal one. Here the
MDP state is the filter belief b_k = pi_k(turbulent) quantised into K
equal-width bins (a deterministic grid approximation, cf. Part 3 slide 40):

    z_k = bin of b_k,  k = 1..K
    P_hat[z, z']   transition matrix of z_k, by transition counts (training)
    s_z^2          variance of y_{k+1} given z_k = z (training)
    m_z            the shared training-sample mean (same in every bin)

K = 2 reproduces the "MDP on filter-state chain" of Experiment 4. The bin
edges are fixed in advance (equal width); nothing is tuned on the test period,
and all K are reported.

Run:  python exp6_belief_grid.py
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import data
import mdp
from exp4_backtest import U, LAM, RHO, run_policy, run_weights, metrics
from plotstyle import TEXT_W, SERIES, save

RESULTS = Path(__file__).parent / "results"
KS = [2, 3, 5, 10]
KAPPA_BPS = [0, 1, 2, 5, 10, 25, 50]


def count_matrix(z, K):
    J = np.zeros((K, K))
    np.add.at(J, (z[:-1], z[1:]), 1)
    J += 1e-3                      # keeps rows of never-visited bins well defined
    return J / J.sum(axis=1, keepdims=True)


def main():
    d = np.load(RESULTS / "spy_hmm.npz")
    ntr = int(d["n_train"])
    y, b = d["y"], d["pi"][:, 1]
    dates = np.array(d["dates"]).astype("datetime64[D]")
    R = np.exp(y) - 1
    import pandas as pd
    irx = data.load_prices("^IRX", start="1993-01-29").reindex(pd.to_datetime(d["dates"])).ffill().bfill()
    rf = irx.values / 100 / 252
    rf_train, m_shared = rf[:ntr].mean(), y[:ntr].mean()

    sl_te = slice(ntr - 1, None)          # test: first decision at the last training close
    sl_tr = slice(0, ntr)                 # training period, for an in-sample comparison
    np.set_printoptions(precision=3, suppress=True)

    out = {}
    for K in KS:
        edges = np.linspace(0, 1, K + 1)[1:-1]
        z = np.digitize(b, edges)
        ztr = z[:ntr]
        P_hat = count_matrix(ztr, K)
        nxt = y[1:ntr]
        s2 = np.array([nxt[ztr[:-1] == j].var() if (ztr[:-1] == j).sum() > 1 else y[:ntr].var()
                       for j in range(K)])
        occ = np.bincount(ztr, minlength=K) / ntr
        print(f"\n=== K = {K} belief bins ===")
        print("share of training days per bin :", occ)
        print("P_hat diagonal                 :", np.diag(P_hat))
        print("next-day ann. vol by bin       :", np.sqrt(252 * s2))
        res = {"test": [], "train": []}
        for kb in KAPPA_BPS:
            Pu, c = mdp.build_mdp_from_moments(P_hat, np.full(K, m_shared), s2, U, rf_train, LAM, kb * 1e-4)
            pol = mdp.policy_iteration(Pu, c, RHO)[1]
            for name, sl in [("test", sl_te), ("train", sl_tr)]:
                net, w = run_policy(pol, z[sl], R[sl], rf[sl], kb * 1e-4)
                res[name].append(metrics(net, w, rf[sl][1:]))
            if kb == 5:
                print("policy at 5 bp (rows: bin, calm -> turbulent; columns: weight held 0..1):")
                print(mdp.policy_table(pol, U, K))
                w5 = run_policy(pol, z[sl_te], R[sl_te], rf[sl_te], 5e-4)[1]
        out[K] = res
        out[(K, "w")] = w5

    # reference: buy & hold
    bh = {name: metrics(*run_weights(np.ones(len(R[sl]) - 1), R[sl], rf[sl], 0.0), rf[sl][1:])
          for name, sl in [("test", sl_te), ("train", sl_tr)]}

    for name in ["test", "train"]:
        print(f"\n--- {name.upper()} period: Sharpe / max drawdown / trades by transaction cost (bp) {KAPPA_BPS}")
        print(f"buy & hold   Sharpe {bh[name]['sharpe']:.2f}, max drawdown {bh[name]['mdd']:.1%}")
        for K in KS:
            r = out[K][name]
            print(f"K = {K:2d}  Sharpe", " ".join(f"{m['sharpe']:5.2f}" for m in r),
                  "| maxDD", " ".join(f"{100*m['mdd']:4.1f}" for m in r),
                  "| trades", " ".join(f"{m['trades']:4d}" for m in r))
    print("\nTest period at 5 bp:")
    print(f"{'state':12s} {'ret':>7s} {'vol':>7s} {'Sharpe':>7s} {'maxDD':>7s} {'trades':>7s} {'avg w':>6s}")
    i5 = KAPPA_BPS.index(5)
    for K in KS:
        m = out[K]["test"][i5]
        print(f"K = {K:<8d} {m['ret']:7.1%} {m['vol']:7.1%} {m['sharpe']:7.2f} {m['mdd']:7.1%} {m['trades']:7d} {m['avg_w']:6.2f}")

    grab = lambda name, key: np.array([[m[key] for m in out[K][name]] for K in KS])
    np.savez(RESULTS / "belief_grid.npz", Ks=KS, kappa_bps=KAPPA_BPS,
             sharpe_test=grab("test", "sharpe"), mdd_test=grab("test", "mdd"),
             trades_test=grab("test", "trades"), ret_test=grab("test", "ret"),
             sharpe_train=grab("train", "sharpe"), trades_train=grab("train", "trades"),
             bh_sharpe_test=bh["test"]["sharpe"], bh_sharpe_train=bh["train"]["sharpe"],
             years_test=(len(y) - ntr) / 252)
    make_figure()


def make_figure():
    d = np.load(RESULTS / "belief_grid.npz")
    kb = d["kappa_bps"]
    x = np.arange(len(kb))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_W, 2.5), gridspec_kw=dict(wspace=0.28))
    for j, (K, st) in enumerate(zip(d["Ks"], SERIES)):
        lab = f"$K={K}$" + (" (filter estimate)" if K == 2 else "")
        ax1.plot(x, d["sharpe_test"][j], label=lab, **st)
        ax2.plot(x, d["trades_test"][j] / float(d["years_test"]), label=lab, **st)
    ax1.axhline(float(d["bh_sharpe_test"]), color="#222222", linewidth=0.9)
    ax1.text(0, float(d["bh_sharpe_test"]), "buy & hold", fontsize=7, va="bottom", ha="left")
    ax1.set_ylabel("Sharpe ratio (test period)")
    ax2.set_ylabel("trades per year (test period)")
    ax2.set_ylim(bottom=0)
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(kb)
        ax.set_xlabel("trading cost $\\kappa$ (basis points)")
    ax2.legend(loc="upper right", title="bins of filter probability")
    save(fig, "fig6_belief_grid")


if __name__ == "__main__":
    import sys
    make_figure() if "--plot-only" in sys.argv else main()
