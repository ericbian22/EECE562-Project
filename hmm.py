"""Gaussian-emission hidden Markov model: simulation, filtering, smoothing,
Viterbi decoding and Baum-Welch (EM) parameter estimation.

Notation follows EECE 562 (Part 3 slides 22-28, Part 4 slides 16-17):

    x_k in {0, ..., X-1}      hidden Markov chain (regime), MC{P, pi0}
    P[i, j]                   = Pr(x_{k+1} = j | x_k = i), rows sum to 1
    y_k = q[x_k] + v_k        observation, v_k ~ N(0, sigma2[x_k])
    B[k, i]                   = p(y_k | x_k = i)
    pi_k[i]                   = Pr(x_k = i | y_{1:k})        (HMM filter)
    beta_{k|N}[i]             prop. to p(y_{k+1:N} | x_k = i) (backward variable)
    gamma_k[i]                = Pr(x_k = i | y_{1:N})        (smoother)

Two departures from the main lecture slides, both stated in the paper:
  * each state has its own noise variance sigma2[i] (the slides use one shared
    sigma_v^2; the per-state update is in Part3-hmm_viterbi.pdf);
  * pi0 is the distribution of the state at the FIRST observation, so the
    filter starts with pi_1 prop. to B_{y_1} pi0 rather than B_{y_1} P' pi0.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class HMMParams:
    P: np.ndarray       # (X, X) transition matrix
    q: np.ndarray       # (X,)  state levels (mean of y in each state)
    sigma2: np.ndarray  # (X,)  observation noise variance in each state
    pi0: np.ndarray     # (X,)  distribution of the state at the first observation

    @property
    def X(self):
        return len(self.q)


def stationary_distribution(P):
    """pi_inf solving pi_inf = P' pi_inf, 1' pi_inf = 1 (Part 1a slide 57)."""
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1.0))])
    return pi / pi.sum()


def simulate(params, T, rng):
    """Draw a state path x_{1:T} and observations y_{1:T} from the HMM."""
    X = params.X
    x = np.empty(T, dtype=int)
    x[0] = rng.choice(X, p=params.pi0)
    for k in range(1, T):
        x[k] = rng.choice(X, p=params.P[x[k - 1]])
    y = params.q[x] + np.sqrt(params.sigma2[x]) * rng.standard_normal(T)
    return x, y


def log_emission(y, params):
    """log B[k, i] = log N(y_k; q_i, sigma2_i), shape (T, X)."""
    d = y[:, None] - params.q[None, :]
    return -0.5 * (np.log(2 * np.pi * params.sigma2)[None, :] + d**2 / params.sigma2[None, :])


def _scaled_emission(y, params):
    """Emission likelihoods with each row divided by its maximum.

    Returns (B, log_row_scale). Rescaling a row of B leaves the normalised
    filter and smoother unchanged; the log scale is added back to the
    log-likelihood. This keeps B away from underflow on extreme observations.
    """
    logB = log_emission(y, params)
    scale = logB.max(axis=1)
    return np.exp(logB - scale[:, None]), scale


def hmm_filter(y, params):
    """HMM filter (forward algorithm), Part 3 slides 24-25.

        pi_{k+1} = B_{y_{k+1}} P' pi_k / (1' B_{y_{k+1}} P' pi_k)

    Returns
        pi      (T, X) filtered probabilities pi_k
        c       (T,)   normalising constants sigma(pi_k, y_{k+1}) for the
                       row-scaled B (used by the backward pass)
        loglik  log p(y_{1:T} | theta)
    """
    B, scale = _scaled_emission(y, params)
    T, X = B.shape
    pi = np.empty((T, X))
    c = np.empty(T)
    a = params.pi0 * B[0]
    c[0] = a.sum()
    pi[0] = a / c[0]
    Pt = params.P.T
    for k in range(1, T):
        a = B[k] * (Pt @ pi[k - 1])
        c[k] = a.sum()
        pi[k] = a / c[k]
    loglik = np.log(c).sum() + scale.sum()
    return pi, c, loglik


def predict(pi_k, P, steps=1):
    """HMM predictor pi_{k+Delta|k} = (P')^Delta pi_k (Part 3 slide 26)."""
    return np.linalg.matrix_power(P.T, steps) @ pi_k


def hmm_smoother(y, params):
    """Fixed-interval smoother (forward-backward), Part 3 slide 28.

        beta_{k|N} = P B_{y_{k+1}} beta_{k+1|N},   beta_{N|N} = 1
        gamma_k(i) = pi_k(i) beta_{k|N}(i) / sum_l pi_k(l) beta_{k|N}(l)

    Returns gamma (T, X), xi_sum (X, X) = sum_k Pr(x_k=i, x_{k+1}=j | y_{1:N}),
    the filtered pi (T, X) and the log-likelihood.
    """
    B, _ = _scaled_emission(y, params)
    pi, c, loglik = hmm_filter(y, params)
    T, X = B.shape
    beta = np.ones((T, X))
    for k in range(T - 2, -1, -1):
        beta[k] = params.P @ (B[k + 1] * beta[k + 1]) / c[k + 1]
    gamma = pi * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    # xi_k(i,j) = pi_k(i) P_ij B_{k+1}(j) beta_{k+1}(j) / c_{k+1}
    xi_sum = params.P * (pi[:-1].T @ (B[1:] * beta[1:] / c[1:, None]))
    return gamma, xi_sum, pi, loglik


def viterbi(y, params):
    """Most likely state sequence arg max p(x_{1:T}, y_{1:T}), log domain
    (Part 3 slides 31-35)."""
    logB = log_emission(y, params)
    T, X = logB.shape
    with np.errstate(divide="ignore"):
        logP = np.log(params.P)
        delta = np.log(params.pi0) + logB[0]
    back = np.zeros((T, X), dtype=int)
    for k in range(1, T):
        cand = delta[:, None] + logP          # cand[i, j]: come from i, go to j
        back[k] = cand.argmax(axis=0)
        delta = cand.max(axis=0) + logB[k]
    x_hat = np.empty(T, dtype=int)
    x_hat[-1] = delta.argmax()
    for k in range(T - 2, -1, -1):
        x_hat[k] = back[k + 1, x_hat[k + 1]]
    return x_hat


def _random_init(y, X, rng):
    """Random starting point for EM, scaled to the data."""
    m, v = y.mean(), y.var()
    P = np.full((X, X), 0.0)
    stay = rng.uniform(0.7, 0.99, size=X)
    for i in range(X):
        P[i] = (1 - stay[i]) / (X - 1)
        P[i, i] = stay[i]
    q = m + np.sqrt(v) * rng.normal(0, 0.5, size=X)
    sigma2 = v * np.exp(rng.uniform(np.log(0.2), np.log(5.0), size=X))
    return HMMParams(P=P, q=q, sigma2=sigma2, pi0=np.full(X, 1.0 / X))


def _sort_by_variance(params):
    """Relabel states so that state 0 has the smallest variance (calm)."""
    order = np.argsort(params.sigma2)
    return HMMParams(P=params.P[np.ix_(order, order)], q=params.q[order],
                     sigma2=params.sigma2[order], pi0=params.pi0[order])


def em_step(y, params, var_floor):
    """One Baum-Welch iteration. Returns (new_params, loglik of OLD params)."""
    gamma, xi_sum, _, loglik = hmm_smoother(y, params)
    occ = gamma.sum(axis=0)                                   # expected visits
    P = xi_sum / xi_sum.sum(axis=1, keepdims=True)            # a_ij update
    q = (gamma * y[:, None]).sum(axis=0) / occ                # level update
    sigma2 = (gamma * (y[:, None] - q[None, :])**2).sum(axis=0) / occ
    sigma2 = np.maximum(sigma2, var_floor)
    return HMMParams(P=P, q=q, sigma2=sigma2, pi0=gamma[0]), loglik


def baum_welch(y, X=2, n_init=10, max_iter=500, tol=1e-6, var_floor_frac=1e-4,
               rng=None, init=None):
    """EM for the Gaussian HMM with several random starts.

    Stops a run when the log-likelihood gain falls below `tol`. Each state
    variance is floored at var_floor_frac * var(y) so that a state cannot
    collapse onto a single observation (the likelihood is unbounded there).

    Returns (best_params, best_loglik_history, all_final_logliks).
    `init` may be an HMMParams used as the first start.
    """
    rng = np.random.default_rng() if rng is None else rng
    var_floor = var_floor_frac * y.var()
    best, best_hist, finals = None, None, []
    for r in range(n_init):
        params = init if (init is not None and r == 0) else _random_init(y, X, rng)
        hist = []
        for _ in range(max_iter):
            new_params, ll = em_step(y, params, var_floor)
            hist.append(ll)
            if len(hist) > 1 and ll - hist[-2] < tol:
                break
            params = new_params
        finals.append(hist[-1])
        if best is None or hist[-1] > best_hist[-1]:
            best, best_hist = params, hist
    return _sort_by_variance(best), np.array(best_hist), np.array(finals)
