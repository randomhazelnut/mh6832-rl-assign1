"""
Task 1: Value Iteration under the known market law.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from market import PortfolioMDP, create_default_mdp
from utils import (
    bellman_optimality_backup,
    format_policy_summary,
    greedy_policy,
    plot_curves,
)


@dataclass
class ValueIterationResult:
    v: np.ndarray
    policy: np.ndarray
    v_x0_history: np.ndarray
    deltas: np.ndarray
    sweeps: int
    eta: float
    converged: bool


def value_iteration(
    mdp: PortfolioMDP,
    eta: float = 1e-10,
    max_sweeps: int = 10_000,
) -> ValueIterationResult:
    """Run synchronous Value Iteration starting from v_0 = 0.

    In each sweep, updates every x in G via:
        v_{k+1}(x) = max_{a in A(x)} E_Z[U_alpha(y) + gamma * v_k(Phi_G(y))]
    with terminal values fixed at 0. Stops when max_x |v_{k+1}(x) - v_k(x)| <= eta.
    """
    if eta <= 0.0:
        raise ValueError(f"eta must be > 0, got {eta}")

    v = np.zeros(mdp.n_states, dtype=float)
    v_x0_history = [float(v[mdp.grid.x0_idx])]
    deltas: list[float] = []
    converged = False

    for _ in range(1, max_sweeps + 1):
        v_next = bellman_optimality_backup(mdp, v)
        delta = float(np.max(np.abs(v_next - v)))
        v = v_next
        v_x0_history.append(float(v[mdp.grid.x0_idx]))
        deltas.append(delta)

        if delta <= eta:
            converged = True
            break

    policy = greedy_policy(mdp, v)
    return ValueIterationResult(
        v=v,
        policy=policy,
        v_x0_history=np.array(v_x0_history, dtype=float),
        deltas=np.array(deltas, dtype=float),
        sweeps=len(deltas),
        eta=eta,
        converged=converged,
    )


def plot_figure1(
    mdp: PortfolioMDP,
    result: ValueIterationResult,
    save_path: str | Path | None = None,
) -> None:
    """Plot Figure 1: v_k(x0) against sweep number k."""
    k = np.arange(len(result.v_x0_history))
    final_val = float(result.v[mdp.grid.x0_idx])
    best_name = mdp.menu.names[result.policy[mdp.grid.x0_idx]]

    plot_curves(
        curves=[{"x": k, "y": result.v_x0_history, "label": r"$v_k(x_0)$"}],
        xlabel="Sweep number $k$",
        ylabel=r"$v_k(x_0)$",
        title=f"Task 1: Value Iteration Convergence ($x_0 = {mdp.grid.x0:.0f}$, greedy: {best_name})",
        hline=(final_val, f"Final = {final_val:.6f}"),
        save_path=save_path,
    )


if __name__ == "__main__":
    mdp = create_default_mdp()
    res = value_iteration(mdp, eta=1e-10)

    x0_idx = mdp.grid.x0_idx
    x0_val = float(res.v[x0_idx])
    x0_act = mdp.menu.names[res.policy[x0_idx]]

    print(f"Converged: {res.converged} in {res.sweeps} sweeps (eta={res.eta:.1e}, final delta={res.deltas[-1]:.3e})")
    print(f"v*(x0={mdp.grid.x0:.0f}) = {x0_val:.8f}, greedy portfolio = {x0_act}\n")
    print(format_policy_summary(mdp, res.v, res.policy))

    plot_figure1(mdp, res, save_path=Path(__file__).parent / "figures" / "fig1_value_iteration.png")
