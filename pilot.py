"""
Pilot: exact episode-length and exit statistics from x0 under the known law,
plus the best epsilon-soft value (the floor on the gap for on-policy MC control).
"""

import numpy as np

from market import PortfolioMDP, create_default_mdp
from pi import policy_iteration
from utils import epsilon_greedy_matrix


def exit_stats(mdp: PortfolioMDP, policy: np.ndarray) -> tuple[float, float, float, float]:
    """Return (P(Low), P(High), E[tau], Std[tau]) from x0 via the absorbing-chain equations."""
    pol = np.asarray(policy)
    if pol.ndim == 1:
        M = np.zeros((mdp.n_states, mdp.n_actions))
        M[np.arange(mdp.n_states), pol] = 1.0
    else:
        M = pol
    P = np.einsum("sa,sat->st", M, mdp.P)
    A = np.eye(mdp.n_states) - P
    x0 = mdp.grid.x0_idx
    p_low = np.linalg.solve(A, (M * mdp.P_low).sum(axis=1))[x0]
    p_high = np.linalg.solve(A, (M * mdp.P_high).sum(axis=1))[x0]
    e_tau = np.linalg.solve(A, np.ones(mdp.n_states))
    e_tau2 = 2.0 * np.linalg.solve(A, e_tau) - e_tau
    return float(p_low), float(p_high), float(e_tau[x0]), float(np.sqrt(e_tau2[x0] - e_tau[x0] ** 2))


def best_epsilon_soft(mdp: PortfolioMDP, epsilon: float, max_rounds: int = 1_000) -> tuple[np.ndarray, np.ndarray]:
    """Policy iteration over epsilon-greedy policies; returns (greedy actions, values)."""
    g = np.zeros(mdp.n_states, dtype=int)
    for _ in range(max_rounds):
        v = mdp.evaluate_policy(epsilon_greedy_matrix(mdp, g, epsilon))
        q = np.where(np.isnan(mdp.expected_rewards), -np.inf, mdp.expected_rewards + mdp.gamma * mdp.P @ v)
        new_g = np.argmax(q, axis=1)
        if np.array_equal(new_g, g):
            return g, v
        g = new_g
    raise RuntimeError("epsilon-soft policy iteration did not converge")


if __name__ == "__main__":
    mdp = create_default_mdp()
    n = mdp.n_states
    x0 = mdp.grid.x0_idx
    pi_res = policy_iteration(mdp)
    v_star_x0 = float(pi_res.v[x0])

    policies = {
        "max-feasible": np.array([mdp.feasible_actions[s].max() for s in range(n)]),
        "pi*": pi_res.policy,
        "always-P1": np.zeros(n, dtype=int),
    }
    print(f"Exact exit statistics from x0 = {mdp.grid.x0:.0f}:")
    for name, pol in policies.items():
        p_low, p_high, e_tau, sd_tau = exit_stats(mdp, pol)
        print(f"  {name:13s} P(Low)={p_low:.4%}  P(High)={p_high:.4%}  E[tau]={e_tau:.1f}  Std[tau]={sd_tau:.1f}")

    print(f"\nBest epsilon-soft policies (v*(x0) = {v_star_x0:.6f}):")
    for eps in (0.05, 0.20):
        g, v = best_epsilon_soft(mdp, eps)
        print(f"  eps={eps:.2f}: v(x0)={v[x0]:.6f}, floor gap={v_star_x0 - v[x0]:.6f}, greedy at x0={mdp.menu.names[g[x0]]}")
