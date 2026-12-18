"""Experiment 4: out-of-sample backtest of the regime-based allocation policies.

Everything that drives a decision is estimated on the training period
(before 2016-01-01) and then frozen. Timing: at the close of day k the policy
sees the filter output pi_k (data through day k) and the weight it holds, and
chooses the equity weight u held over day k+1.

    portfolio return on day k+1 = u R_{k+1} + (1 - u) rf_{k+1} - kappa |u - u_prev|

Strategies
    buy & hold        u = 1 always
    MA-200            u = 1 if price_k > 200-day moving average, else 0
    one-step          myopic rule that ignores kappa (the MDP solved at kappa = 0)
    MDP / HMM         MDP solved on the HMM transition matrix P, fed the
                      filter's MAP state (certainty equivalence)
    MDP / filter      MDP solved on the transition matrix of the filter's MAP
                      state itself, estimated by transition counts on the
                      training period (Markov-chain MLE, Part 4 slide 6)
    * / smoothed      the same policy fed the smoothed MAP state: uses future
                      data, an upper bound and NOT a tradable strategy
Reward models: "fit" = fitted regime means, "shr" = one shared mean.

Run:  python exp4_backtest.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import data
import mdp
from plotstyle import TEXT_W, COL_W, SERIES, save

RESULTS = Path(__file__).parent / "results"
U = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
LAM, RHO = 3.0, 0.999
KAPPA_BPS = [0, 1, 2, 5, 10, 25, 50]
MAIN_KAPPA = 5


def count_transition_matrix(x, X=2):
    """Markov-chain MLE: P_ij = (# jumps i -> j) / (# visits to i)."""
    J = np.zeros((X, X))
    np.add.at(J, (x[:-1], x[1:]), 1)
    return J / J.sum(axis=1, keepdims=True)


def run_policy(policy, state, R, rf, kappa, nU=len(U), a0=len(U) - 1):
    """Simulate a state-feedback policy.

    policy[i * nU + a] is the action index in state (i, a); state[k] is the
    regime estimate available at the close of day k; R[k+1], rf[k+1] are the
    simple returns earned over day k+1. Returns (net returns, weights), both
    aligned with days 1..T-1 of the inputs.
    """
    T = len(state)
    w = np.empty(T - 1)
    a = a0
    for k in range(T - 1):
        a_new = policy[state[k] * nU + a]
        w[k] = U[a_new]
        a = a_new
    prev = np.concatenate([[U[a0]], w[:-1]])
    net = w * R[1:] + (1 - w) * rf[1:] - kappa * np.abs(w - prev)
    return net, w


def run_weights(w, R, rf, kappa, w0=1.0):
    prev = np.concatenate([[w0], w[:-1]])
    return w * R[1:] + (1 - w) * rf[1:] - kappa * np.abs(w - prev), w


def metrics(net, w, rf):
    """Annualised performance statistics for a daily net-return series."""
    T = len(net)
    wealth = np.cumprod(1 + net)
    ex = net - rf
    prev = np.concatenate([[1.0], w[:-1]])
    return dict(
        ret=wealth[-1] ** (252 / T) - 1,
        vol=net.std() * np.sqrt(252),
        sharpe=ex.mean() / ex.std() * np.sqrt(252),
        mdd=(1 - wealth / np.maximum.accumulate(wealth)).max(),
        turnover=np.abs(w - prev).sum() * 252 / T,
        trades=int((np.abs(w - prev) > 1e-12).sum()),
        avg_w=w.mean(),
    )


def main():
    d = np.load(RESULTS / "spy_hmm.npz")
    dates = pd.to_datetime(d["dates"])
    ntr = int(d["n_train"])
    y, price = d["y"], d["price"]
    P, q, sigma2 = d["P"], d["q"], d["sigma2"]
    f_map, s_map = d["pi"].argmax(1), d["gamma"].argmax(1)

    R = np.exp(y) - 1
    irx = data.load_prices("^IRX", start="1993-01-29").reindex(dates).ffill().bfill()
    rf = irx.values / 100 / 252
    rf_train = rf[:ntr].mean()

    # --- everything below is estimated on the training period only ---------
    q_shared = np.full(2, y[:ntr].mean())
    ftr = f_map[:ntr]
    P_f = count_transition_matrix(ftr)
    nxt = y[1:ntr]
    m_f = np.array([nxt[ftr[:-1] == i].mean() for i in (0, 1)])
    s2_f = np.array([nxt[ftr[:-1] == i].var() for i in (0, 1)])
    m_f_shared = np.full(2, y[:ntr].mean())
    np.set_printoptions(precision=4, suppress=True)
    print("HMM P            :", P.ravel(), " expected durations", 1 / (1 - np.diag(P)))
    print("filter-state P   :", P_f.ravel(), " expected durations", 1 / (1 - np.diag(P_f)))
    print("next-day ann. mean given filter state (train):", 252 * m_f,
          " ann. vol:", np.sqrt(252 * s2_f))

    def solve(kind, kappa):
        if kind == "hmm_fit":
            Pu, c = mdp.build_mdp(P, q, sigma2, U, rf_train, LAM, kappa)
        elif kind == "hmm_shr":
            Pu, c = mdp.build_mdp(P, q_shared, sigma2, U, rf_train, LAM, kappa)
        elif kind == "flt_fit":
            Pu, c = mdp.build_mdp_from_moments(P_f, m_f, s2_f, U, rf_train, LAM, kappa)
        elif kind == "flt_shr":
            Pu, c = mdp.build_mdp_from_moments(P_f, m_f_shared, s2_f, U, rf_train, LAM, kappa)
        return mdp.policy_iteration(Pu, c, RHO)[1]

    # --- test period -------------------------------------------------------
    # index ntr-1 is the last training day: its close is the first decision
    sl = slice(ntr - 1, None)
    Rt, rft, ft, st = R[sl], rf[sl], f_map[sl], s_map[sl]
    tdates = dates[sl][1:]
    ma = pd.Series(price).rolling(200).mean().values
    w_ma = (price > ma).astype(float)[sl][:-1]

    def all_strategies(kb):
        k = kb * 1e-4
        out = {}
        out["buy & hold"] = run_weights(np.ones(len(Rt) - 1), Rt, rft, k)
        out["MA-200"] = run_weights(w_ma, Rt, rft, k)
        out["one-step fit"] = run_policy(solve("hmm_fit", 0.0), ft, Rt, rft, k)
        out["one-step shr"] = run_policy(solve("hmm_shr", 0.0), ft, Rt, rft, k)
        out["MDP/HMM fit"] = run_policy(solve("hmm_fit", k), ft, Rt, rft, k)
        out["MDP/HMM shr"] = run_policy(solve("hmm_shr", k), ft, Rt, rft, k)
        out["MDP/filter fit"] = run_policy(solve("flt_fit", k), ft, Rt, rft, k)
        out["MDP/filter shr"] = run_policy(solve("flt_shr", k), ft, Rt, rft, k)
        out["fit / smoothed*"] = run_policy(solve("hmm_fit", k), st, Rt, rft, k)
        out["shr / smoothed*"] = run_policy(solve("hmm_shr", k), st, Rt, rft, k)
        return out

    table = {kb: {n: metrics(net, w, rft[1:]) for n, (net, w) in all_strategies(kb).items()}
             for kb in KAPPA_BPS}
    main_run = all_strategies(MAIN_KAPPA)
    # static mix with the same average equity weight as the main strategy
    for ref in ["MDP/HMM shr", "MDP/filter shr"]:
        wbar = main_run[ref][1].mean()
        net, w = run_weights(np.full(len(Rt) - 1, wbar), Rt, rft, 0.0, w0=wbar)
        table[MAIN_KAPPA][f"static {wbar:.2f}"] = metrics(net, w, rft[1:])

    years = len(tdates) / 252
    print(f"\nTest period {tdates[0].date()} to {tdates[-1].date()} ({years:.1f} years), "
          f"kappa = {MAIN_KAPPA} bps, lambda = {LAM}")
    print(f"{'strategy':18s} {'ret':>7s} {'vol':>7s} {'Sharpe':>7s} {'maxDD':>7s} {'turn/yr':>8s} {'trades':>7s} {'avg w':>6s}")
    for n, mt in table[MAIN_KAPPA].items():
        print(f"{n:18s} {mt['ret']:7.1%} {mt['vol']:7.1%} {mt['sharpe']:7.2f} {mt['mdd']:7.1%} "
              f"{mt['turnover']:8.1f} {mt['trades']:7d} {mt['avg_w']:6.2f}")
    sr = table[MAIN_KAPPA]["buy & hold"]["sharpe"]
    print(f"(* uses future data.  Approx. s.e. of a Sharpe ratio over {years:.1f} years: "
          f"{np.sqrt((1 + 0.5 * sr**2) / years):.2f})")

    print("\nSharpe ratio by transaction cost (bps):", KAPPA_BPS)
    for n in table[0]:
        print(f"{n:18s}", " ".join(f"{table[kb][n]['sharpe']:6.2f}" for kb in KAPPA_BPS))
    print("\nTrades in the test period by transaction cost (bps):", KAPPA_BPS)
    for n in table[0]:
        print(f"{n:18s}", " ".join(f"{table[kb][n]['trades']:6d}" for kb in KAPPA_BPS))

    names = list(table[0])
    np.savez(RESULTS / "backtest.npz", dates=tdates.values.astype("datetime64[D]").astype(str),
             names=names, kappa_bps=KAPPA_BPS,
             wealth=np.array([np.cumprod(1 + main_run[n][0]) for n in names]),
             weights=np.array([main_run[n][1] for n in names]),
             sharpe=np.array([[table[kb][n]["sharpe"] for kb in KAPPA_BPS] for n in names]),
             ret=np.array([[table[kb][n]["ret"] for kb in KAPPA_BPS] for n in names]),
             trades=np.array([[table[kb][n]["trades"] for kb in KAPPA_BPS] for n in names]))
    make_figures()


def make_figures():
    d = np.load(RESULTS / "backtest.npz")
    dates = pd.to_datetime(d["dates"])
    names = list(d["names"])
    idx = names.index

    # wealth curves at the main transaction cost
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(TEXT_W, 3.4), sharex=True,
                                   gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.12))
    show = [("buy & hold", dict(color="#222222", linestyle="-", linewidth=1.0)),
            ("MA-200", dict(color=SERIES[2]["color"], linestyle="-.", linewidth=1.0)),
            ("MDP/HMM shr", dict(color=SERIES[0]["color"], linestyle="-", linewidth=1.0)),
            ("MDP/HMM fit", dict(color=SERIES[1]["color"], linestyle="--", linewidth=1.0)),
            ("fit / smoothed*", dict(color="#888888", linestyle=":", linewidth=1.0))]
    labels = {"buy & hold": "buy & hold", "MA-200": "MA-200", "MDP/HMM shr": "MDP, shared mean",
              "MDP/HMM fit": "MDP, fitted means", "fit / smoothed*": "fitted means, smoother state (uses future data)"}
    for n, st in show:
        ax1.semilogy(dates, d["wealth"][idx(n)], label=labels[n], **st)
    ax1.set_ylabel("wealth (start = 1, log scale)")
    ax1.legend(loc="upper left", ncol=2)
    ax1.set_yticks([1, 2, 4, 8])
    ax1.set_yticklabels(["1", "2", "4", "8"])
    ax1.minorticks_off()
    ax2.fill_between(dates, d["weights"][idx("MDP/HMM shr")], step="post",
                     color=SERIES[0]["color"], alpha=0.35, linewidth=0)
    ax2.set_ylabel("share of stocks\n(MDP, shared)")
    ax2.set_ylim(0, 1.05)
    ax2.set_xlim(dates[0], dates[-1])
    save(fig, "fig4_wealth")

    # Sharpe ratio against transaction cost
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    kb = d["kappa_bps"]
    x = np.arange(len(kb))
    for (n, lab), st in zip([("one-step shr", "one-step rule"), ("MDP/HMM shr", "MDP on HMM $P$"),
                             ("MDP/filter shr", "MDP on filter-state $\\hat P$")], SERIES):
        ax.plot(x, d["sharpe"][idx(n)], label=lab, **st)
    ax.plot(x, d["sharpe"][idx("buy & hold")], color="#222222", linewidth=0.9, label="buy & hold")
    ax.set_xticks(x)
    ax.set_xticklabels(kb)
    ax.set_xlabel("trading cost $\\kappa$ (basis points)")
    ax.set_ylabel("Sharpe ratio (test period)")
    ax.legend(loc="lower left")
    save(fig, "fig5_cost_sensitivity")


if __name__ == "__main__":
    import sys
    make_figures() if "--plot-only" in sys.argv else main()
