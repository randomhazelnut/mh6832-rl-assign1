"""
Shared RL utilities: Bellman lookahead, policy evaluation/improvement,
reporting helpers, and plotting helpers used across Tasks 1-3.
"""

from pathlib import Path
from typing import Sequence
import numpy as np

from market import PortfolioMDP


def compute_action_values(
    mdp: PortfolioMDP,
    state_idx: int,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-step lookahead action values q(s, a) for all feasible a in A(g_s).

    Returns:
        feasible: 1D array of feasible action indices at state_idx.
        q_vals:   1D array of E_Z[U_alpha(y) + gamma * v(Phi_G(y))] aligned with feasible.
    """
    feasible = mdp.feasible_actions[state_idx]
    q_vals = mdp.expected_rewards[state_idx, feasible] + mdp.gamma * (mdp.P[state_idx, feasible] @ v)
    return feasible, q_vals


def bellman_optimality_backup(mdp: PortfolioMDP, v: np.ndarray) -> np.ndarray:
    """Apply one synchronous Bellman optimality sweep (B_* v)(x) for all x in G."""
    v_next = np.empty_like(v)
    for s in range(mdp.n_states):
        _, q_vals = compute_action_values(mdp, s, v)
        v_next[s] = float(np.max(q_vals))
    return v_next


def compute_state_values(mdp: PortfolioMDP, policy: np.ndarray) -> np.ndarray:
    """Compute exact state values v_pi under the known market law.

    Accepts either a 1D deterministic policy (m,) or 2D stochastic policy (m, n_actions).
    """
    return mdp.evaluate_policy(policy)


def greedy_policy(
    mdp: PortfolioMDP,
    v: np.ndarray,
    current_policy: np.ndarray | None = None,
    tie_tol: float = 1e-12,
) -> np.ndarray:
    """Return a greedy deterministic policy with respect to value function v.

    If current_policy is provided, keeps current_policy[s] whenever it achieves
    within tie_tol of the maximum action value (implements "keep current portfolio
    in a tie" for Policy Iteration).
    """
    policy = np.empty(mdp.n_states, dtype=int)
    for s in range(mdp.n_states):
        feasible, q_vals = compute_action_values(mdp, s, v)
        max_q = float(np.max(q_vals))

        if current_policy is not None:
            curr_a = int(current_policy[s])
            matches = np.where(feasible == curr_a)[0]
            if len(matches) == 1 and q_vals[matches[0]] >= max_q - tie_tol:
                policy[s] = curr_a
                continue

        policy[s] = int(feasible[np.argmax(q_vals)])
    return policy


def epsilon_greedy_matrix(
    mdp: PortfolioMDP,
    greedy_actions: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """Build stochastic policy matrix pi(a | s) for an epsilon-greedy policy."""
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")

    pi = np.zeros((mdp.n_states, mdp.n_actions), dtype=float)
    for s in range(mdp.n_states):
        feasible = mdp.feasible_actions[s]
        pi[s, feasible] = epsilon / len(feasible)
        pi[s, int(greedy_actions[s])] += 1.0 - epsilon
    return pi


def state_index_for_wealth(mdp: PortfolioMDP, wealth: float) -> int:
    """Return the grid state index corresponding to a wealth level x in G."""
    matches = np.where(np.isclose(mdp.grid.values, wealth))[0]
    if len(matches) != 1:
        raise ValueError(f"Wealth {wealth} is not on the grid")
    return int(matches[0])


def format_policy_summary(
    mdp: PortfolioMDP,
    v: np.ndarray,
    policy: np.ndarray,
    sample_wealths: Sequence[float] = (60, 70, 80, 90, 100, 110, 118),
) -> str:
    """Format portfolio usage counts and values/actions at selected wealth levels."""
    lines = ["Portfolio usage across grid states:"]
    for a, name in enumerate(mdp.menu.names):
        count = int(np.sum(policy == a))
        lines.append(f"  {name:16s}: {count:2d} states")

    lines.append("\nSelected wealth levels:")
    for w in sample_wealths:
        idx = state_index_for_wealth(mdp, w)
        lines.append(f"  x={w:3.0f}: v={v[idx]:.6f}, action={mdp.menu.names[policy[idx]]}")
    return "\n".join(lines)


def plot_curves(
    curves: Sequence[dict],
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str | Path | None = None,
    hline: tuple[float, str] | None = None,
    figsize: tuple[float, float] = (7.0, 4.2),
) -> None:
    """Plot one or more (x, y) series with consistent formatting.

    Each entry in curves is a dict with keys:
        'x': array-like, 'y': array-like, 'label': str (optional),
        'marker': str (optional), 'linestyle': str (optional).
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    for c in curves:
        ax.plot(
            c["x"],
            c["y"],
            label=c.get("label"),
            marker=c.get("marker"),
            linestyle=c.get("linestyle", "-"),
            linewidth=c.get("linewidth", 2.0),
        )

    if hline is not None:
        y_val, label = hline
        ax.axhline(y_val, linestyle="--", linewidth=1.0, alpha=0.7, label=label)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if any(c.get("label") for c in curves) or hline is not None:
        ax.legend()
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    plt.close(fig)
