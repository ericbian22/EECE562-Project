"""Sanity check for hmm.py on synthetic data with known ground truth.

Simulates a two-state Gaussian HMM with parameters on the scale of daily
equity returns, re-estimates them with Baum-Welch, and reports
  * true vs estimated parameters,
  * whether the EM log-likelihood is non-decreasing,
  * state error rates of the filter, the smoother and Viterbi.
Run:  python check_hmm_synthetic.py
"""

import numpy as np

import hmm

rng = np.random.default_rng(562)

P = np.array([[0.98, 0.02],
              [0.05, 0.95]])
true = hmm.HMMParams(P=P, q=np.array([0.0006, -0.0008]),
                     sigma2=np.array([0.007, 0.020])**2,
                     pi0=hmm.stationary_distribution(P))
T = 5000
x, y = hmm.simulate(true, T, rng)

est, hist, finals = hmm.baum_welch(y, X=2, n_init=10, rng=rng)

np.set_printoptions(precision=4, suppress=True)
print(f"T = {T}, EM iterations (best run) = {len(hist)}")
print("P true      :", true.P.ravel())
print("P est       :", est.P.ravel())
print("q true      :", true.q)
print("q est       :", est.q)
print("sigma true  :", np.sqrt(true.sigma2))
print("sigma est   :", np.sqrt(est.sigma2))
print("final log-lik of each start:", np.round(np.sort(finals), 2))

_, _, ll_true = hmm.hmm_filter(y, true)
print(f"log-lik at true params = {ll_true:.2f}, at estimate = {hist[-1]:.2f}")

min_step = np.diff(hist).min()
print(f"smallest log-lik change between EM iterations = {min_step:.3e}",
      "(monotone)" if min_step >= -1e-8 else "(NOT monotone)")

gamma, _, pi, _ = hmm.hmm_smoother(y, est)
err = lambda xh: np.mean(xh != x)
print(f"state error rate  filter: {err(pi.argmax(1)):.4f}   "
      f"smoother: {err(gamma.argmax(1)):.4f}   Viterbi: {err(hmm.viterbi(y, est)):.4f}")

# Brute-force check of the filter and smoother on a short sequence:
# enumerate all 2^T state paths and compare posteriors exactly.
Ts = 10
ys = y[:Ts]
paths = np.array(np.meshgrid(*[[0, 1]] * Ts, indexing="ij")).reshape(Ts, -1).T
logB = hmm.log_emission(ys, true)
logp = np.log(true.pi0[paths[:, 0]]) + logB[0, paths[:, 0]]
for k in range(1, Ts):
    logp += np.log(true.P[paths[:, k - 1], paths[:, k]]) + logB[k, paths[:, k]]
w = np.exp(logp)
g_exact = np.array([[w[paths[:, k] == i].sum() for i in (0, 1)] for k in range(Ts)]) / w.sum()
g_fb, _, pi_fb, ll_fb = hmm.hmm_smoother(ys, true)
print(f"brute force (T={Ts}): max |smoother - exact| = {np.abs(g_fb - g_exact).max():.2e}, "
      f"|loglik - exact| = {abs(ll_fb - np.log(w.sum())):.2e}, "
      f"Viterbi path is the exact MAP path: {np.array_equal(hmm.viterbi(ys, true), paths[w.argmax()])}")
