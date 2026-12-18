"""Finite-state discounted-cost MDP for regime-dependent equity allocation.

Notation follows EECE 562 Part 5 (full-MDP slides 18-20 and 29-33):

    state  s = (i, a)   i = regime in {0..X-1} (fully observed in the MDP),
                        a = equity weight held coming into the decision
    action u in U       new equity weight for the next day
    P(u)[s, s']         transition matrix under action u:
                        (i, a) -> (j, u) with probability P_ij
                        (the action moves the position, never the regime)
    c(u)[s]             one-step cost
    V = min_u [ c(u) + rho P(u) V ]          Bellman's equation

One-step cost (to be minimised):

    c((i, a), u) = -[ u (m_i - rf) - (lam / 2) u^2 s_i^2 ] + kappa |u - a|

    m_i   = E{ y_{k+1} | x_k = i }   = sum_j P_ij q_j
    s_i^2 = var{ y_{k+1} | x_k = i } = sum_j P_ij (sigma_j^2 + q_j^2) - m_i^2

so the reward is next-day expected excess return minus a variance penalty,
and kappa is the proportional transaction cost per unit of weight traded.
"""

import numpy as np


def next_day_moments(P, q, sigma2):
    """Mean and variance of y_{k+1} given the regime at time k."""
    m = P @ q
    s2 = P @ (sigma2 + q**2) - m**2
    return m, s2


def build_mdp(P, q, sigma2, U, rf=0.0, lam=3.0, kappa=0.0):
    """Return (Pu, c): Pu[u] is the S x S transition matrix and c[u] the
    S-vector of one-step costs for action index u. States are ordered
    s = i * len(U) + a, i.e. regime-major."""
    m, s2 = next_day_moments(P, q, sigma2)
    return build_mdp_from_moments(P, m, s2, U, rf=rf, lam=lam, kappa=kappa)


def build_mdp_from_moments(P, m, s2, U, rf=0.0, lam=3.0, kappa=0.0):
    """As build_mdp, but with the next-day mean m_i and variance s_i^2 given
    directly for each state i of the chain with transition matrix P."""
    U = np.asarray(U, dtype=float)
    X, nU = len(m), len(U)
    S = X * nU
    Pu = np.zeros((nU, S, S))
    c = np.zeros((nU, S))
    for u in range(nU):
        for i in range(X):
            for a in range(nU):
                s = i * nU + a
                Pu[u, s, np.arange(X) * nU + u] = P[i]
                c[u, s] = -(U[u] * (m[i] - rf) - 0.5 * lam * U[u]**2 * s2[i]) + kappa * abs(U[u] - U[a])
    return Pu, c


def q_factors(Pu, c, V, rho):
    """Q(s, u) = c(s, u) + rho * sum_s' P_ss'(u) V(s'), shape (nU, S)."""
    return c + rho * Pu @ V


def value_iteration(Pu, c, rho, tol=1e-12, max_iter=200_000):
    """Successive approximation V_{k+1} = T V_k = min_u [c(u) + rho P(u) V_k].

    Stops when the contraction bound rho/(1-rho) * ||V_{k+1} - V_k||_inf,
    which bounds ||V_{k+1} - V*||_inf, falls below tol.
    Returns (V, policy, iterations)."""
    V = np.zeros(c.shape[1])
    for k in range(1, max_iter + 1):
        V_new = q_factors(Pu, c, V, rho).min(axis=0)
        gap = np.abs(V_new - V).max()
        V = V_new
        if rho / (1 - rho) * gap < tol:
            break
    return V, q_factors(Pu, c, V, rho).argmin(axis=0), k


def evaluate_policy(Pu, c, policy, rho):
    """Cost of a stationary policy: solve [I - rho P(mu)] V_mu = c(mu)."""
    S = c.shape[1]
    idx = np.arange(S)
    return np.linalg.solve(np.eye(S) - rho * Pu[policy, idx], c[policy, idx])


def policy_iteration(Pu, c, rho, max_iter=1000):
    """Policy evaluation (linear solve) alternated with policy improvement.
    Returns (V, policy, iterations)."""
    policy = np.zeros(c.shape[1], dtype=int)
    for k in range(1, max_iter + 1):
        V = evaluate_policy(Pu, c, policy, rho)
        Q = q_factors(Pu, c, V, rho)
        # keep the current action on ties so that the iteration terminates
        new = np.where(Q.min(axis=0) < Q[policy, np.arange(len(policy))] - 1e-15,
                       Q.argmin(axis=0), policy)
        if np.array_equal(new, policy):
            break
        policy = new
    return V, policy, k


def policy_table(policy, U, X):
    """Chosen weight as an (X, len(U)) array: rows = regime, columns = weight held."""
    return np.asarray(U)[policy].reshape(X, len(U))
