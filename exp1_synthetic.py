"""Experiment 1: validation of the HMM estimator on synthetic data.

Ground truth is a two-state Gaussian HMM on the scale of daily equity returns.
Produces three figures and a results file:

  fig1a_param_error   RMSE of the estimated parameters vs sequence length T
  fig1b_state_error   state error rate of filter / smoother / Viterbi vs T,
                      with estimated and with true parameters
  fig1c_em_loglik     log-likelihood per EM iteration for several random starts
  fig1d_separation    state error rate vs volatility ratio sigma_2 / sigma_1

Run:  python exp1_synthetic.py            (about 5-10 minutes)
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import hmm
from plotstyle import COL_W, SERIES, save

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

P_TRUE = np.array([[0.98, 0.02],
                   [0.05, 0.95]])
Q_TRUE = np.array([0.0006, -0.0008])
SIG_TRUE = np.array([0.007, 0.020])
LENGTHS = [250, 500, 1000, 2000, 4000, 8000]
RATIOS = [1.25, 1.5, 2.0, 3.0, 4.0]
N_TRIALS = 40
N_INIT = 3


def true_params(sig=SIG_TRUE):
    return hmm.HMMParams(P=P_TRUE, q=Q_TRUE, sigma2=sig**2,
                         pi0=hmm.stationary_distribution(P_TRUE))


def state_errors(x, y, params):
    """Error rates of the three state estimators under `params`."""
    gamma, _, pi, _ = hmm.hmm_smoother(y, params)
    return (np.mean(pi.argmax(1) != x), np.mean(gamma.argmax(1) != x),
            np.mean(hmm.viterbi(y, params) != x))


def run_length_sweep(rng):
    truth = true_params()
    out = {k: np.zeros((len(LENGTHS), N_TRIALS, n)) for k, n in
           [("P", 2), ("q", 2), ("sig", 2), ("err_est", 3), ("err_true", 3)]}
    for a, T in enumerate(LENGTHS):
        for m in range(N_TRIALS):
            x, y = hmm.simulate(truth, T, rng)
            est, _, _ = hmm.baum_welch(y, X=2, n_init=N_INIT, rng=rng)
            out["P"][a, m] = np.diag(est.P) - np.diag(P_TRUE)
            out["q"][a, m] = est.q - Q_TRUE
            out["sig"][a, m] = np.sqrt(est.sigma2) / SIG_TRUE - 1
            out["err_est"][a, m] = state_errors(x, y, est)
            out["err_true"][a, m] = state_errors(x, y, truth)
        print(f"T = {T:5d} done", flush=True)
    return out


def run_separation_sweep(rng, T=2000):
    err = np.zeros((len(RATIOS), N_TRIALS, 3))
    for a, ratio in enumerate(RATIOS):
        truth = true_params(np.array([SIG_TRUE[0], ratio * SIG_TRUE[0]]))
        for m in range(N_TRIALS):
            x, y = hmm.simulate(truth, T, rng)
            est, _, _ = hmm.baum_welch(y, X=2, n_init=N_INIT, rng=rng)
            err[a, m] = state_errors(x, y, est)
        print(f"ratio = {ratio} done", flush=True)
    return err


def em_histories(rng, T=4000, n_starts=6, max_iter=60):
    _, y = hmm.simulate(true_params(), T, rng)
    floor = 1e-4 * y.var()
    hists = []
    for _ in range(n_starts):
        params, h = hmm._random_init(y, 2, rng), []
        for _ in range(max_iter):
            params, ll = hmm.em_step(y, params, floor)
            h.append(ll)
        hists.append(h)
    _, _, ll_true = hmm.hmm_filter(y, true_params())
    return np.array(hists) / T, ll_true / T


def rmse(e):
    return np.sqrt((e**2).mean(axis=1))


def main():
    rng = np.random.default_rng(562)
    sweep = run_length_sweep(rng)
    sep = run_separation_sweep(rng)
    hists, ll_true = em_histories(rng)
    np.savez(RESULTS / "exp1.npz", lengths=LENGTHS, ratios=RATIOS, sep=sep,
             hists=hists, ll_true=ll_true, **sweep)
    make_figures()


def make_figures():
    d = np.load(RESULTS / "exp1.npz")
    T = d["lengths"]

    # (a) parameter error vs T, each normalised to be dimensionless
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    curves = [
        (rmse(d["P"]).mean(axis=1), r"$P_{ii}$ (absolute)"),
        (rmse(d["sig"]).mean(axis=1), r"$\sigma_v(i)$ (relative)"),
        (rmse(d["q"]).mean(axis=1) / abs(Q_TRUE[0] - Q_TRUE[1]), r"$q_i$ (relative to $|q_1-q_2|$)"),
    ]
    for (v, lab), st in zip(curves, SERIES):
        ax.loglog(T, v, label=lab, **st)
    ref = curves[1][0][0] * np.sqrt(T[0] / T)
    ax.loglog(T, ref, color="#999999", linewidth=0.8, label=r"$\propto T^{-1/2}$")
    ax.set_xlabel("sequence length $T$ (days)")
    ax.set_ylabel("RMSE")
    ax.set_xticks(T)
    ax.set_xticklabels([str(t) for t in T])
    ax.minorticks_off()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0)
    save(fig, "fig1a_param_error")

    # (b) state error rate vs T
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    names = ["filter", "smoother", "Viterbi"]
    for j, (name, st) in enumerate(zip(names, SERIES)):
        ax.semilogx(T, 100 * d["err_est"][:, :, j].mean(axis=1), label=name, **st)
        ax.semilogx(T, 100 * d["err_true"][:, :, j].mean(axis=1), color=st["color"],
                    linewidth=0.7, alpha=0.6)
    ax.plot([], [], color="#777777", linewidth=0.7, label="thin: true parameters")
    ax.set_xlabel("sequence length $T$ (days)")
    ax.set_ylabel("state error rate (%)")
    ax.set_xticks(T)
    ax.set_xticklabels([str(t) for t in T])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.legend()
    save(fig, "fig1b_state_error")

    # (c) EM log-likelihood per iteration
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    for h in d["hists"]:
        ax.plot(np.arange(1, len(h) + 1), h, color=SERIES[0]["color"], linewidth=0.9, alpha=0.8)
    ax.axhline(float(d["ll_true"]), color=SERIES[1]["color"], linestyle="--", linewidth=0.9)
    ax.set_xlim(1, 20)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.text(20, float(d["ll_true"]), "true parameters ", ha="right", va="top", fontsize=7)
    lo = np.percentile(d["hists"][:, 2], 5)
    ax.set_ylim(lo, d["hists"].max() + 0.1 * (d["hists"].max() - lo))
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("log-likelihood per observation")
    save(fig, "fig1c_em_loglik")

    # (d) state error rate vs volatility ratio
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    for j, (name, st) in enumerate(zip(names, SERIES)):
        ax.plot(d["ratios"], 100 * d["sep"][:, :, j].mean(axis=1), label=name, **st)
    ax.set_xlabel(r"volatility ratio $\sigma_2/\sigma_1$")
    ax.set_ylabel("state error rate (%)")
    ax.set_ylim(bottom=0)
    ax.legend()
    save(fig, "fig1d_separation")

    # Text summary for the paper
    np.set_printoptions(precision=4, suppress=True)
    print("T                :", T)
    print("RMSE P_ii        :", rmse(d["P"]).mean(axis=1))
    print("rel RMSE sigma   :", rmse(d["sig"]).mean(axis=1))
    print("RMSE q / |dq|    :", rmse(d["q"]).mean(axis=1) / abs(Q_TRUE[0] - Q_TRUE[1]))
    print("err est  (f,s,v) :\n", 100 * d["err_est"].mean(axis=1))
    print("err true (f,s,v) :\n", 100 * d["err_true"].mean(axis=1))
    print("ratios           :", d["ratios"])
    print("err vs ratio     :\n", 100 * d["sep"].mean(axis=1))
    print("min EM step      :", np.diff(d["hists"], axis=1).min())


if __name__ == "__main__":
    import sys
    make_figures() if "--plot-only" in sys.argv else main()
