"""
Task 3: First-visit Monte Carlo Control (Exploring Starts and On-policy epsilon-greedy).

Controlled via a single `epsilon` parameter:
    - epsilon == 0.0:        Exploring Starts (Sutton & Barto §5.3)
                             Starts each episode from a uniformly sampled feasible (x, a) pair,
                             then follows the current deterministic greedy policy.
    - 0.0 < epsilon < 1.0:   On-policy epsilon-greedy control (Sutton & Barto §5.4)
                             Starts each episode at x0 and follows the current epsilon-greedy policy.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import math
import numpy as np

from market import PortfolioMDP, create_default_mdp
from pi import default_initial_policy, policy_iteration
from utils import (
    compute_state_values,
    epsilon_greedy_matrix,
    format_policy_summary,
    plot_curves,
)


@dataclass
class MCControlResult:
    epsilon: float
    label: str
    seed: int
    n_episodes: int
    q: np.ndarray
    visit_counts: np.ndarray
    greedy_policy: np.ndarray
    checkpoints: np.ndarray
    v_x0_checkpoints: np.ndarray
    gap_checkpoints: np.ndarray
    greedy_x0_checkpoints: list[str]


@dataclass
class FreshEpisodeTestResult:
    label: str
    epsilon: float
    seed: int
    n_episodes: int
    low_exit_fraction: float
    high_exit_fraction: float
    mean_weeks: float
    std_weeks: float
    mean_return: float


def _feasible_pairs(mdp: PortfolioMDP) -> list[tuple[int, int]]:
    """All feasible (state_idx, action_idx) pairs for Exploring Starts."""
    return [
        (s, int(a))
        for s in range(mdp.n_states)
        for a in mdp.feasible_actions[s]
    ]


def _choose_action(
    state_idx: int,
    greedy_actions: np.ndarray,
    feasible_actions: tuple[np.ndarray, ...],
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Sample action from epsilon-greedy policy (or deterministic greedy when epsilon == 0)."""
    if epsilon > 0.0 and rng.random() < epsilon:
        feas = feasible_actions[state_idx]
        return int(feas[int(rng.integers(len(feas)))])
    return int(greedy_actions[state_idx])


def simulate_episode(
    mdp: PortfolioMDP,
    greedy_actions: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
    start_state: int,
    first_action: int | None = None,
    chunk_size: int = 256,
) -> tuple[list[tuple[int, int, float]], str]:
    """Simulate one full episode to exit by sampling weekly stock returns from the market.

    Uses chunked i.i.d. return draws for speed while remaining mathematically identical
    to week-by-week sampling from mdp.market.sample_returns(rng).

    Returns:
        trajectory: list of (state_idx, action_idx, reward) for t = 0, ..., tau - 1.
        exit_type:  "Low" or "High".
    """
    L = mdp.grid.L
    H = mdp.grid.H
    step = mdp.grid.step
    m = mdp.n_states
    grid_vals = mdp.grid.values
    alpha = mdp.alpha
    feasible_actions = mdp.feasible_actions

    p_up = mdp.market.p_up
    r_up = mdp.market.r_up
    r_down = mdp.market.r_down
    d = mdp.market.d
    weights_T = mdp.menu.weights.T  # (d, n_actions)

    trajectory: list[tuple[int, int, float]] = []
    state = start_state
    t_in_chunk = chunk_size
    pnl_chunk = np.empty((0, mdp.n_actions), dtype=float)

    step_num = 0
    while True:
        if t_in_chunk >= chunk_size:
            up = rng.random((chunk_size, d)) < p_up
            z_chunk = np.where(up, r_up, r_down)
            pnl_chunk = z_chunk @ weights_T  # (chunk_size, n_actions)
            t_in_chunk = 0

        if step_num == 0 and first_action is not None:
            action = first_action
        else:
            action = _choose_action(state, greedy_actions, feasible_actions, epsilon, rng)

        y = float(grid_vals[state]) + float(pnl_chunk[t_in_chunk, action])
        t_in_chunk += 1
        step_num += 1

        reward = 1.0 - math.exp(-alpha * y)
        trajectory.append((state, action, reward))

        if y < L:
            return trajectory, "Low"
        if y >= H:
            return trajectory, "High"

        next_state = int((y - L) // step)
        if next_state >= m:
            next_state = m - 1
        state = next_state


def evaluate_frozen_policy(
    mdp: PortfolioMDP,
    greedy_actions: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """Evaluate a frozen policy under the known market law.

    - For Exploring Starts (epsilon == 0.0): evaluates the deterministic greedy policy.
    - For epsilon-greedy (epsilon > 0.0): retains exploration in the evaluation.
    """
    if epsilon == 0.0:
        return compute_state_values(mdp, greedy_actions)
    pi_mat = epsilon_greedy_matrix(mdp, greedy_actions, epsilon)
    return compute_state_values(mdp, pi_mat)


def first_visit_mc_control(
    mdp: PortfolioMDP,
    v_star_x0: float,
    epsilon: float = 0.0,
    n_episodes: int = 20_000,
    checkpoints: Sequence[int] = (500, 1_000, 2_000, 5_000, 10_000, 20_000),
    seed: int = 42,
    initial_policy: np.ndarray | None = None,
) -> MCControlResult:
    """Run First-visit Monte Carlo control.

    Args:
        mdp:            PortfolioMDP instance.
        v_star_x0:      Benchmark optimal value v*(x0) from Task 2 Policy Iteration.
        epsilon:        0.0 for Exploring Starts; in (0, 1) for on-policy epsilon-greedy.
        n_episodes:     Total number of training episodes.
        checkpoints:    Episode counts at which to evaluate the frozen policy under the known law.
        seed:           Random seed for np.random.default_rng.
        initial_policy: Optional initial feasible deterministic policy (defaults to P1_Defensive).
    """
    if not (0.0 <= epsilon < 1.0):
        raise ValueError(f"epsilon must be in [0, 1), got {epsilon}")

    exploring_starts = epsilon == 0.0
    label = "Exploring starts" if exploring_starts else f"On-policy eps={epsilon:g}"
    rng = np.random.default_rng(seed)

    # Start with q_0 = 0 and fixed tie rule (smallest feasible action index via argmax)
    q = np.zeros((mdp.n_states, mdp.n_actions), dtype=float)
    visit_counts = np.zeros((mdp.n_states, mdp.n_actions), dtype=int)
    greedy = default_initial_policy(mdp) if initial_policy is None else np.asarray(initial_policy, dtype=int).copy()

    pairs = _feasible_pairs(mdp) if exploring_starts else []
    checkpoint_set = set(checkpoints)
    valid_checkpoints = sorted(c for c in checkpoint_set if 1 <= c <= n_episodes)

    v_x0_ckpts: list[float] = []
    gap_ckpts: list[float] = []
    g_x0_ckpts: list[str] = []

    gamma = mdp.gamma
    x0_idx = mdp.grid.x0_idx

    for ep in range(1, n_episodes + 1):
        if exploring_starts:
            s0, a0 = pairs[int(rng.integers(len(pairs)))]
            traj, _ = simulate_episode(mdp, greedy, epsilon=0.0, rng=rng, start_state=s0, first_action=a0)
        else:
            traj, _ = simulate_episode(mdp, greedy, epsilon=epsilon, rng=rng, start_state=x0_idx, first_action=None)

        # Record first-visit index for each (s, a) in this episode
        first_visit: dict[tuple[int, int], int] = {}
        visited_states: set[int] = set()
        for t, (s, a, _) in enumerate(traj):
            visited_states.add(s)
            if (s, a) not in first_visit:
                first_visit[(s, a)] = t

        # Backward return accumulation and first-visit sample-mean update
        G = 0.0
        for t in range(len(traj) - 1, -1, -1):
            s, a, r = traj[t]
            G = r + gamma * G
            if first_visit[(s, a)] == t:
                visit_counts[s, a] += 1
                q[s, a] += (G - q[s, a]) / visit_counts[s, a]

        # Policy improvement at visited states only; fixed tie rule = smallest feasible action index
        for s in visited_states:
            feas = mdp.feasible_actions[s]
            best_idx = int(np.argmax(q[s, feas]))
            greedy[s] = int(feas[best_idx])

        if ep in checkpoint_set:
            v_pi = evaluate_frozen_policy(mdp, greedy, epsilon)
            v_x0 = float(v_pi[x0_idx])
            v_x0_ckpts.append(v_x0)
            gap_ckpts.append(float(v_star_x0 - v_x0))
            g_x0_ckpts.append(mdp.menu.names[greedy[x0_idx]])

    return MCControlResult(
        epsilon=epsilon,
        label=label,
        seed=seed,
        n_episodes=n_episodes,
        q=q,
        visit_counts=visit_counts,
        greedy_policy=greedy,
        checkpoints=np.array(valid_checkpoints, dtype=int),
        v_x0_checkpoints=np.array(v_x0_ckpts, dtype=float),
        gap_checkpoints=np.array(gap_ckpts, dtype=float),
        greedy_x0_checkpoints=g_x0_ckpts,
    )


def test_policy_fresh_episodes(
    mdp: PortfolioMDP,
    greedy_actions: np.ndarray,
    epsilon: float,
    label: str,
    n_episodes: int = 5_000,
    seed: int = 1000,
) -> FreshEpisodeTestResult:
    """Test a frozen policy from x0 on fresh simulated episodes (for Table 2)."""
    rng = np.random.default_rng(seed)
    x0_idx = mdp.grid.x0_idx
    gamma = mdp.gamma

    low_exits = 0
    high_exits = 0
    lengths = np.empty(n_episodes, dtype=float)
    returns = np.empty(n_episodes, dtype=float)

    for i in range(n_episodes):
        traj, exit_type = simulate_episode(
            mdp, greedy_actions, epsilon=epsilon, rng=rng, start_state=x0_idx, first_action=None
        )
        if exit_type == "Low":
            low_exits += 1
        else:
            high_exits += 1
        lengths[i] = len(traj)

        G = 0.0
        for _, _, r in reversed(traj):
            G = r + gamma * G
        returns[i] = G

    return FreshEpisodeTestResult(
        label=label,
        epsilon=epsilon,
        seed=seed,
        n_episodes=n_episodes,
        low_exit_fraction=low_exits / n_episodes,
        high_exit_fraction=high_exits / n_episodes,
        mean_weeks=float(np.mean(lengths)),
        std_weeks=float(np.std(lengths)),
        mean_return=float(np.mean(returns)),
    )


def plot_figure3(
    results: Sequence[MCControlResult],
    save_path: str | Path | None = None,
) -> None:
    """Plot Figure 3: v*(x0) - v_{pi_n}(x0) against training episodes n for all three runs."""
    markers = ["o", "s", "^", "d"]
    curves = [
        {
            "x": res.checkpoints,
            "y": res.gap_checkpoints,
            "label": res.label,
            "marker": markers[i % len(markers)],
        }
        for i, res in enumerate(results)
    ]
    plot_curves(
        curves=curves,
        xlabel="Training episodes $n$",
        ylabel=r"$v^*(x_0) - v_{\pi_n}(x_0)$",
        title="Task 3: First-Visit Monte Carlo Control Suboptimality Gap",
        hline=(0.0, "Zero gap"),
        save_path=save_path,
    )


def format_table2(test_results: Sequence[FreshEpisodeTestResult]) -> str:
    """Format Table 2: fresh-episode exit fractions and mean weeks to exit."""
    header = (
        f"{'Policy':22s} | {'Episodes':>8s} | {'Low exit':>10s} | "
        f"{'High exit':>10s} | {'Mean weeks':>10s} | {'Mean return':>11s}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in test_results:
        lines.append(
            f"{r.label:22s} | {r.n_episodes:8d} | {r.low_exit_fraction:9.2%} | "
            f"{r.high_exit_fraction:9.2%} | {r.mean_weeks:10.2f} | {r.mean_return:11.4f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    mdp = create_default_mdp()
    pi_benchmark = policy_iteration(mdp)
    v_star_x0 = float(pi_benchmark.v[mdp.grid.x0_idx])
    print(f"Benchmark v*(x0={mdp.grid.x0:.0f}) = {v_star_x0:.6f}\n")

    # Control all 3 runs via epsilon: 0.0 -> Exploring Starts, >0 -> On-policy epsilon-greedy
    run_configs = [
        (0.0,  101),
        (0.05, 102),
        (0.20, 103),
    ]
    n_train = 20_000
    checkpoints = (500, 1_000, 2_000, 5_000, 10_000, 20_000)

    results: list[MCControlResult] = []
    for eps, seed in run_configs:
        res = first_visit_mc_control(
            mdp=mdp,
            v_star_x0=v_star_x0,
            epsilon=eps,
            n_episodes=n_train,
            checkpoints=checkpoints,
            seed=seed,
        )
        results.append(res)
        print(f"=== {res.label} (seed={seed}, n={n_train}) ===")
        for ckpt, v_val, gap, g_x0 in zip(
            res.checkpoints, res.v_x0_checkpoints, res.gap_checkpoints, res.greedy_x0_checkpoints
        ):
            print(f"  n={ckpt:6d}: v_pi(x0)={v_val:9.6f}, gap={gap:8.6f}, g_n(x0)={g_x0}")
        print(
            f"  Caption info -> first ckpt (n={res.checkpoints[0]}): {res.greedy_x0_checkpoints[0]}, "
            f"last ckpt (n={res.checkpoints[-1]}): {res.greedy_x0_checkpoints[-1]}\n"
        )

    plot_figure3(results, save_path=Path(__file__).parent / "figures" / "fig3_mc_control.png")

    # Table 2: test final Exploring Starts policy and one final epsilon-greedy policy (eps=0.05)
    n_test = 5_000
    es_res = results[0]
    eg_res = results[1]
    test_results = [
        test_policy_fresh_episodes(
            mdp, es_res.greedy_policy, epsilon=0.0, label=es_res.label, n_episodes=n_test, seed=2001
        ),
        test_policy_fresh_episodes(
            mdp, eg_res.greedy_policy, epsilon=eg_res.epsilon, label=eg_res.label, n_episodes=n_test, seed=2002
        ),
    ]

    print("\nTable 2 (fresh episodes from x0):")
    print(format_table2(test_results))

    print("\nFinal Exploring Starts greedy policy summary:")
    v_es = evaluate_frozen_policy(mdp, es_res.greedy_policy, epsilon=0.0)
    print(format_policy_summary(mdp, v_es, es_res.greedy_policy))
