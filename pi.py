"""
Task 2: Policy Iteration under the known market law.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import numpy as np

from market import PortfolioMDP, create_default_mdp
from utils import (
    compute_state_values,
    format_policy_summary,
    greedy_policy,
    plot_curves,
    state_index_for_wealth,
)


@dataclass
class PolicyIterationResult:
    v: np.ndarray
    policy: np.ndarray
    policies: list[np.ndarray]
    values: list[np.ndarray]
    v_x0_history: np.ndarray
    rounds: int
    tie_tol: float


def default_initial_policy(mdp: PortfolioMDP) -> np.ndarray:
    """Feasible deterministic initial policy: choose the lowest-budget portfolio everywhere."""
    min_budget_action = int(np.argmin(mdp.menu.budgets))
    return np.full(mdp.n_states, min_budget_action, dtype=int)


def policy_iteration(
    mdp: PortfolioMDP,
    initial_policy: np.ndarray | None = None,
    tie_tol: float = 1e-12,
    max_rounds: int = 1_000,
) -> PolicyIterationResult:
    """Run exact Policy Iteration under the known market law.

    Alternates exact policy evaluation (I - gamma P_pi) v_pi = r_pi and greedy
    improvement (keeping the current portfolio in a tie) until unchanged.
    """
    if initial_policy is None:
        policy = default_initial_policy(mdp)
    else:
        policy = np.asarray(initial_policy, dtype=int).copy()
        if policy.shape != (mdp.n_states,):
            raise ValueError(f"initial_policy must have shape ({mdp.n_states},), got {policy.shape}")
        for s in range(mdp.n_states):
            if policy[s] not in mdp.feasible_actions[s]:
                raise ValueError(f"Infeasible action {policy[s]} at state index {s} (x={mdp.grid.values[s]})")

    policies: list[np.ndarray] = []
    values: list[np.ndarray] = []
    v_x0_history: list[float] = []

    for _ in range(max_rounds):
        v = compute_state_values(mdp, policy)
        policies.append(policy.copy())
        values.append(v.copy())
        v_x0_history.append(float(v[mdp.grid.x0_idx]))

        improved = greedy_policy(mdp, v, current_policy=policy, tie_tol=tie_tol)
        if np.array_equal(improved, policy):
            break
        policy = improved
    else:
        raise RuntimeError(f"Policy iteration did not converge within {max_rounds} rounds")

    return PolicyIterationResult(
        v=values[-1],
        policy=policies[-1],
        policies=policies,
        values=values,
        v_x0_history=np.array(v_x0_history, dtype=float),
        rounds=len(policies) - 1,
        tie_tol=tie_tol,
    )


def format_table1(
    mdp: PortfolioMDP,
    result: PolicyIterationResult,
    wealth_levels: Sequence[float] = (60, 72, 80, 90, 100, 110, 119),
    selected_rounds: Sequence[int] | None = None,
) -> str:
    """Format Table 1: portfolios at selected policy rounds for selected wealth levels."""
    if selected_rounds is None:
        selected_rounds = list(range(len(result.policies)))

    indices = [state_index_for_wealth(mdp, w) for w in wealth_levels]
    header = "Round | " + " | ".join(f"x={w:<3.0f}".ljust(15) for w in wealth_levels)
    sep = "-" * len(header)
    lines = [header, sep]

    for j in selected_rounds:
        pol = result.policies[j]
        row = " | ".join(f"{mdp.menu.names[pol[idx]]:15s}" for idx in indices)
        lines.append(f"{j:5d} | {row}")
    return "\n".join(lines)


def plot_figure2(
    mdp: PortfolioMDP,
    result: PolicyIterationResult,
    save_path: str | Path | None = None,
) -> None:
    """Plot Figure 2: v_{pi_j}(x0) against policy round j."""
    rounds = np.arange(len(result.v_x0_history))
    final_val = float(result.v[mdp.grid.x0_idx])
    best_name = mdp.menu.names[result.policy[mdp.grid.x0_idx]]

    plot_curves(
        curves=[{"x": rounds, "y": result.v_x0_history, "label": r"$v_{\pi_j}(x_0)$", "marker": "o"}],
        xlabel="Policy round $j$",
        ylabel=r"$v_{\pi_j}(x_0)$",
        title=f"Task 2: Policy Iteration Convergence ($x_0 = {mdp.grid.x0:.0f}$, final: {best_name})",
        hline=(final_val, f"$v^*(x_0) = {final_val:.6f}$"),
        save_path=save_path,
    )


if __name__ == "__main__":
    from vi import value_iteration

    mdp = create_default_mdp()
    pi_res = policy_iteration(mdp)
    vi_res = value_iteration(mdp, eta=1e-10)

    x0_idx = mdp.grid.x0_idx
    print(f"Policy iteration converged in {pi_res.rounds} improvement rounds ({len(pi_res.policies)} evaluations)")
    print(f"Benchmark v*(x0={mdp.grid.x0:.0f}) = {pi_res.v[x0_idx]:.10f}, optimal portfolio = {mdp.menu.names[pi_res.policy[x0_idx]]}")

    print("\nValue per round at x0:")
    for j, val in enumerate(pi_res.v_x0_history):
        act = mdp.menu.names[pi_res.policies[j][x0_idx]]
        print(f"  round {j}: v(x0) = {val:.10f}, pi_j(x0) = {act}")

    print("\nTable 1 (portfolios by policy round and wealth level):")
    print(format_table1(mdp, pi_res))

    # Verify agreement with Task 1 (Value Iteration)
    max_val_diff = float(np.max(np.abs(vi_res.v - pi_res.v)))
    vi_bound = (mdp.gamma / (1.0 - mdp.gamma)) * vi_res.eta
    diff_states = np.where(vi_res.policy != pi_res.policy)[0]

    print("\nVerification against Task 1 (Value Iteration):")
    print(f"  max_x |v_VI(x) - v_PI(x)| = {max_val_diff:.3e}  (theoretical VI bound <= {vi_bound:.3e})")
    if len(diff_states) == 0:
        print("  Policies match identically at all 60 states.")
    else:
        print(f"  Policies differ at {len(diff_states)} states: {mdp.grid.values[diff_states]}")

    print("\n" + format_policy_summary(mdp, pi_res.v, pi_res.policy))

    plot_figure2(mdp, pi_res, save_path=Path(__file__).parent / "figures" / "fig2_policy_iteration.png")
