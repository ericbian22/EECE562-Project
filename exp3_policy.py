"""Experiment 3: optimal allocation policy from the regime MDP.

Solves the discounted MDP built from the SPY-fitted HMM for a grid of
transaction costs kappa, under two reward models:

  fitted   regime means q_i as estimated by Baum-Welch
  shared   one common mean for both regimes (the training-sample mean), so
           that only the variance differs between regimes

Value iteration and policy iteration are run on every case and must agree.
Outputs figures/fig3_policy and results/policies.npz.

Run:  python exp3_policy.py
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import data
import mdp
from plotstyle import TEXT_W, save

RESULTS = Path(__file__).parent / "results"
U = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
KAPPA_BPS = [0, 5, 10, 25, 50, 100, 200]
LAM = 3.0
RHO = 0.999
REGIMES = ["calm", "turbulent"]


def reward_models():
    """Regime parameters for the two reward models, plus the cash rate."""
    d = np.load(RESULTS / "spy_hmm.npz")
    ntr = int(d["n_train"])
    P, q, sigma2 = d["P"], d["q"], d["sigma2"]
    q_shared = np.full_like(q, d["y"][:ntr].mean())
    # daily cash rate: mean 13-week T-bill yield over the training period
    irx = data.load_prices("^IRX", start="1993-01-29")
    rf = irx[irx.index < "2016-01-01"].mean() / 100 / 252
    return P, sigma2, {"fitted": q, "shared": q_shared}, rf


def main():
    P, sigma2, qs, rf = reward_models()
    np.set_printoptions(precision=2, suppress=True)
    print(f"lambda = {LAM}, rho = {RHO}, daily rf = {rf:.6f} ({252*rf:.3%} a year)")
    out = {}
    for name, q in qs.items():
        m, s2 = mdp.next_day_moments(P, q, sigma2)
        myopic = np.clip((m - rf) / (LAM * s2), 0, 1)
        print(f"\n=== reward model: {name} ===")
        print(f"next-day ann. mean by regime {252*m}, ann. vol {np.sqrt(252*s2)}, "
              f"unconstrained one-step weight {(m - rf) / (LAM * s2)}, clipped {myopic}")
        tables = []
        for kb in KAPPA_BPS:
            Pu, c = mdp.build_mdp(P, q, sigma2, U, rf=rf, lam=LAM, kappa=kb * 1e-4)
            V_vi, pol_vi, n_vi = mdp.value_iteration(Pu, c, RHO)
            V_pi, pol_pi, n_pi = mdp.policy_iteration(Pu, c, RHO)
            # Compare by value, not by action index: exact ties between two
            # actions are possible and harmless.
            V_of_vi_policy = mdp.evaluate_policy(Pu, c, pol_vi, RHO)
            agree = np.abs(V_vi - V_pi).max() < 1e-9 and np.abs(V_of_vi_policy - V_pi).max() < 1e-9
            resid = np.abs(mdp.q_factors(Pu, c, V_pi, RHO).min(axis=0) - V_pi).max()
            tab = mdp.policy_table(pol_pi, U, len(q))
            tables.append(tab)
            print(f"kappa = {kb:3d} bps | VI iters {n_vi:5d}, PI iters {n_pi} | VI = PI: {agree} | "
                  f"Bellman residual {resid:.1e} | calm row {tab[0]} | turbulent row {tab[1]}")
        out[name] = np.array(tables)
    np.savez(RESULTS / "policies.npz", U=U, kappa_bps=KAPPA_BPS, lam=LAM, rho=RHO, rf=rf,
             fitted=out["fitted"], shared=out["shared"],
             q_fitted=qs["fitted"], q_shared=qs["shared"])
    make_figure()


def make_figure():
    d = np.load(RESULTS / "policies.npz")
    U, kb = d["U"], d["kappa_bps"]
    cmap = LinearSegmentedColormap.from_list("w", ["#F2F6FA", "#0072B2"])   # one hue, light to dark
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_W, 3.1), sharex=True, sharey=True,
                             gridspec_kw=dict(hspace=0.25, wspace=0.06))
    for col, name in enumerate(["fitted", "shared"]):
        for row in range(2):
            ax = axes[row, col]
            tab = d[name][:, row, :].T            # rows: weight held, columns: kappa
            ax.imshow(tab, cmap=cmap, vmin=0, vmax=1, aspect="auto", origin="lower")
            for a in range(len(U)):
                for k in range(len(kb)):
                    v = tab[a, k]
                    moved = abs(v - U[a]) > 1e-9
                    ax.text(k, a, f"{v:.2f}".rstrip("0").rstrip(".") if v else "0",
                            ha="center", va="center", fontsize=7,
                            color="white" if v > 0.6 else "#222222",
                            fontweight="bold" if moved else "normal")
            ax.set_xticks(range(len(kb)))
            ax.set_xticklabels(kb)
            ax.set_yticks(range(len(U)))
            ax.set_yticklabels([f"{u:g}" for u in U])
            ax.set_xticks(np.arange(-0.5, len(kb)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(U)), minor=True)
            ax.grid(False)
            ax.grid(which="minor", color="white", linewidth=1.5)
            ax.tick_params(which="both", length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{REGIMES[row]} regime, {name} means" if name == "fitted"
                         else f"{REGIMES[row]} regime, shared mean", pad=3)
            if col == 0:
                ax.set_ylabel("share held $a$")
            if row == 1:
                ax.set_xlabel("trading cost $\\kappa$ (basis points)")
    save(fig, "fig3_policy")


if __name__ == "__main__":
    import sys
    make_figure() if "--plot-only" in sys.argv else main()
