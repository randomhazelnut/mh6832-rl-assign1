"""
Binomial Market env
"""

import numpy as np
from collections import deque
from dataclasses import dataclass, field

@dataclass
class Stock:
    """A single stock in a discrete-time binomial market.

    Weekly return Z_{t+1} = (P_{t+1} - P_t) / P_t takes value:
        r_up   with probability p_up,
        r_down with probability 1 - p_up.
    """

    name: str
    r_up: float
    r_down: float
    p_up: float
    initial_price: float = 100.0
    price: float = field(init=False)

    def __post_init__(self) -> None:
        if self.initial_price <= 0.0:
            raise ValueError(f"{self.name}: initial_price must be > 0, got {self.initial_price}")
        if self.r_up <= 0.0:
            raise ValueError(f"{self.name}: r_up must be > 0, got {self.r_up}")
        if not (-1.0 < self.r_down < 0.0):
            raise ValueError(f"{self.name}: r_down must be in (-1, 0), got {self.r_down}")
        if not (0.0 < self.p_up < 1.0):
            raise ValueError(f"{self.name}: p_up must be in (0, 1), got {self.p_up}")
        self.price = float(self.initial_price)

    @property
    def p_down(self) -> float:
        return 1.0 - self.p_up

    @property
    def expected_return(self) -> float:
        return self.p_up * self.r_up + self.p_down * self.r_down

    @property
    def variance(self) -> float:
        return self.p_up * self.p_down * (self.r_up - self.r_down) ** 2

    @property
    def std(self) -> float:
        return float(np.sqrt(self.variance))

    def sample_return(self, rng: np.random.Generator) -> float:
        """Draw a single weekly return Z_{t+1}."""
        return self.r_up if rng.random() < self.p_up else self.r_down

    def step(self, rng: np.random.Generator) -> float:
        """Advance the stock price by one week and return Z_{t+1}."""
        z = self.sample_return(rng)
        self.price *= 1.0 + z
        return z

    def reset(self) -> None:
        """Reset stock price to initial_price."""
        self.price = float(self.initial_price)

class Market:
    """binomial market of d >= 10 stocks
    returns are independent acrosss stocks and across weeks with fixed params
    """
    def __init__(self, stocks: list[Stock]) -> None:
        if len(stocks) < 10:
            raise ValueError(f"Need at least 10 stocks, got {len(stocks)}")
        if len({s.name for s in stocks}) != len(stocks):
            raise ValueError("Stock names must be unique")
        if len({s.p_up for s in stocks}) != len(stocks):
            raise ValueError("Stock up-probabilities p_up must be pairwise distinct")
        
        self.stocks = tuple(stocks)
        self.d = len(stocks)
        self.r_up = np.array([s.r_up for s in stocks], dtype=float)
        self.r_down = np.array([s.r_down for s in stocks], dtype=float)
        self.p_up = np.array([s.p_up for s in stocks], dtype=float)
        self.p_down = 1.0 - self.p_up

        # precompute all 2^d outcomes for exact expectations (for task 1-2 and 3 eval)
        # for d=10, only 1024 rows
        bits = ((np.arange(1 << self.d)[:, None] >> np.arange(self.d)) & 1).astype(bool)
        self.outcome_returns = np.where(bits, self.r_up, self.r_down)           # (2^d, d)
        self.outcome_probs = np.prod(np.where(bits, self.p_up, self.p_down), axis=1)  # (2^d,)

    @property
    def expected_returns(self) -> np.ndarray:
        return np.array([s.expected_return for s in self.stocks], dtype=float)

    @property
    def variances(self) -> np.ndarray:
        return np.array([s.variance for s in self.stocks], dtype=float)

    def sample_returns(self, rng: np.random.Generator) -> np.ndarray:
        """Draw one weekly return vector Z of shape (d,)."""
        up = rng.random(self.d) < self.p_up
        return np.where(up, self.r_up, self.r_down)


@dataclass(frozen=True)
class WealthGrid:
    """Finite wealth grid G = {g_0, ..., g_{m-1}} subset [L, H) with floor projection.

    State indices:
        -1       -> Low  (y < L, absorbing terminal)
        0 .. m-1 -> grid point g_i in G
        m        -> High (y >= H, absorbing terminal)
    """

    L: float
    H: float
    x0: float
    step: float
    values: np.ndarray = field(init=False)
    x0_idx: int = field(init=False)

    def __post_init__(self) -> None:
        if not (0.0 < self.L < self.x0 < self.H):
            raise ValueError(f"Require 0 < L < x0 < H, got L={self.L}, x0={self.x0}, H={self.H}")
        if self.step <= 0.0:
            raise ValueError(f"step must be > 0, got {self.step}")
        n_steps = round((self.H - self.L) / self.step)
        if not np.isclose(self.L + n_steps * self.step, self.H):
            raise ValueError(f"(H - L) must be an integer multiple of step, got H-L={self.H - self.L}, step={self.step}")

        vals = self.L + np.arange(n_steps, dtype=float) * self.step
        matches = np.where(np.isclose(vals, self.x0))[0]
        if len(matches) != 1:
            raise ValueError(f"x0={self.x0} must lie on the grid")

        object.__setattr__(self, "values", vals)
        object.__setattr__(self, "x0_idx", int(matches[0]))

    @property
    def m(self) -> int:
        return len(self.values)

    @property
    def low_idx(self) -> int:
        return -1

    @property
    def high_idx(self) -> int:
        return self.m

    def project(self, y: np.ndarray | float) -> np.ndarray | int:
        """Project pre-projection wealth y via Phi_G(y) to state index."""
        arr = np.asarray(y, dtype=float)
        idx = np.searchsorted(self.values, arr, side="right") - 1
        idx = np.where(arr < self.L, self.low_idx, idx)
        idx = np.where(arr >= self.H, self.high_idx, idx)
        return int(idx) if np.ndim(y) == 0 else idx


@dataclass(frozen=True)
class Portfolio:
    """A single fixed dollar allocation vector a in [0, inf)^d \\ {0}."""

    name: str
    allocations: np.ndarray

    def __post_init__(self) -> None:
        arr = np.asarray(self.allocations, dtype=float)
        if arr.ndim != 1:
            raise ValueError(f"{self.name}: allocations must be 1D, got shape {arr.shape}")
        if np.any(arr < 0.0):
            raise ValueError(f"{self.name}: allocations must be non-negative")
        if float(np.sum(arr)) <= 0.0:
            raise ValueError(f"{self.name}: total budget b(a) must be > 0")
        object.__setattr__(self, "allocations", arr)

    @property
    def budget(self) -> float:
        return float(np.sum(self.allocations))


class PortfolioMenu:
    """Finite portfolio menu D subset [0, inf)^d \\ {0}."""

    def __init__(self, market: Market, portfolios: list[Portfolio]) -> None:
        if len(portfolios) == 0:
            raise ValueError("Portfolio menu must not be empty")
        if len({p.name for p in portfolios}) != len(portfolios):
            raise ValueError("Portfolio names must be unique")
        for p in portfolios:
            if len(p.allocations) != market.d:
                raise ValueError(f"{p.name}: expected {market.d} stocks, got {len(p.allocations)}")

        self.market = market
        self.portfolios = tuple(portfolios)
        self.n_actions = len(portfolios)
        self.names = tuple(p.name for p in portfolios)
        self.weights = np.vstack([p.allocations for p in portfolios])          # (n_actions, d)
        self.budgets = np.sum(self.weights, axis=1)                            # (n_actions,)
        self.expected_pnl = self.weights @ market.expected_returns             # E[a . Z]
        self.variances = (self.weights ** 2) @ market.variances                # Var(a . Z)
        self.stds = np.sqrt(self.variances)

    def feasible_indices(self, wealth: float) -> np.ndarray:
        """Indices of actions in A(x) = {a in D : b(a) <= x}."""
        return np.where(self.budgets <= wealth + 1e-12)[0]

    def validate_for_grid(self, grid: WealthGrid) -> None:
        """Check assignment constraints on D relative to grid G and x0."""
        if float(np.min(self.budgets)) > grid.L + 1e-12:
            raise ValueError(
                f"Require min_a b(a) <= L ({grid.L}), got min budget {float(np.min(self.budgets))}"
            )
        feas_x0 = self.feasible_indices(grid.x0)
        has_tradeoff = False
        for i in feas_x0:
            for j in feas_x0:
                if self.expected_pnl[i] > self.expected_pnl[j] and self.variances[i] > self.variances[j]:
                    has_tradeoff = True
                    break
            if has_tradeoff:
                break
        if not has_tradeoff:
            raise ValueError(
                "Nontrivial menu requirement failed: need a, b in A(x0) with E[a.Z] > E[b.Z] and Var(a.Z) > Var(b.Z)"
            )


class PortfolioMDP:
    """Finite time-homogeneous MDP for portfolio optimization with random horizon.

    Provides both:
        - Exact transition/reward tables (known law) for Tasks 1-2 and Task 3 evaluation.
        - Stochastic step simulator for Task 3 Monte Carlo control and episode testing.
    """

    def __init__(
        self,
        market: Market,
        grid: WealthGrid,
        menu: PortfolioMenu,
        alpha: float = 0.01,
        gamma: float = 0.95,
    ) -> None:
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        if not (0.0 < gamma < 1.0):
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")
        menu.validate_for_grid(grid)

        self.market = market
        self.grid = grid
        self.menu = menu
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.n_states = grid.m
        self.n_actions = menu.n_actions

        self.feasible_actions: tuple[np.ndarray, ...] = tuple(
            menu.feasible_indices(float(x)) for x in grid.values
        )

        # Precompute exact known-law tables
        self.expected_rewards = np.full((self.n_states, self.n_actions), np.nan, dtype=float)
        self.P = np.zeros((self.n_states, self.n_actions, self.n_states), dtype=float)
        self.P_low = np.zeros((self.n_states, self.n_actions), dtype=float)
        self.P_high = np.zeros((self.n_states, self.n_actions), dtype=float)
        self._build_known_law()
        self._verify_high_reachable()

        self._state_idx: int = grid.x0_idx

    def utility(self, y: np.ndarray | float) -> np.ndarray | float:
        """CARA utility U_alpha(y) = 1 - exp(-alpha * y)."""
        return 1.0 - np.exp(-self.alpha * y)

    def _build_known_law(self) -> None:
        probs = self.market.outcome_probs                                      # (2^d,)
        pnl_by_action = self.market.outcome_returns @ self.menu.weights.T      # (2^d, n_actions)

        for s in range(self.n_states):
            x = self.grid.values[s]
            for a in self.feasible_actions[s]:
                y = x + pnl_by_action[:, a]                                    # (2^d,)
                self.expected_rewards[s, a] = float(np.dot(probs, self.utility(y)))
                next_idx = self.grid.project(y)

                low_mask = next_idx == self.grid.low_idx
                high_mask = next_idx == self.grid.high_idx
                in_mask = ~(low_mask | high_mask)

                self.P_low[s, a] = float(np.sum(probs[low_mask]))
                self.P_high[s, a] = float(np.sum(probs[high_mask]))
                if np.any(in_mask):
                    np.add.at(self.P[s, a], next_idx[in_mask], probs[in_mask])

    def _verify_high_reachable(self) -> None:
        """Verify High is reachable from x0 with positive probability under some admissible policy."""
        visited = {self.grid.x0_idx}
        queue = deque([self.grid.x0_idx])
        while queue:
            s = queue.popleft()
            for a in self.feasible_actions[s]:
                if self.P_high[s, a] > 0.0:
                    return
                for ns in np.where(self.P[s, a] > 0.0)[0]:
                    ns_int = int(ns)
                    if ns_int not in visited:
                        visited.add(ns_int)
                        queue.append(ns_int)
        raise ValueError("High terminal state is not reachable from x0 under any admissible policy")

    def evaluate_policy(self, policy: np.ndarray) -> np.ndarray:
        """Exact policy evaluation under the known law: solve (I - gamma P_pi) v = r_pi.

        Accepts either:
            - 1D integer array of shape (m,) for a deterministic policy pi(s) = a, or
            - 2D float array of shape (m, n_actions) for a stochastic policy pi(a | s).
        """
        pol = np.asarray(policy)
        if pol.ndim == 1:
            rows = np.arange(self.n_states)
            r_pi = self.expected_rewards[rows, pol]
            P_pi = self.P[rows, pol]
        elif pol.ndim == 2:
            r_clean = np.where(np.isnan(self.expected_rewards), 0.0, self.expected_rewards)
            r_pi = np.sum(pol * r_clean, axis=1)
            P_pi = np.einsum("sa,sat->st", pol, self.P)
        else:
            raise ValueError(f"policy must be 1D or 2D, got shape {pol.shape}")

        A = np.eye(self.n_states) - self.gamma * P_pi
        return np.linalg.solve(A, r_pi)

    def reset(self, state_idx: int | None = None) -> int:
        """Reset simulator to x0 (or a specified grid state index for Exploring Starts)."""
        idx = self.grid.x0_idx if state_idx is None else int(state_idx)
        if not (0 <= idx < self.n_states):
            raise ValueError(f"state_idx must be in [0, {self.n_states - 1}], got {idx}")
        self._state_idx = idx
        return idx

    def step_from(
        self, state_idx: int, action_idx: int, rng: np.random.Generator
    ) -> tuple[int, float, bool, str | None]:
        """Simulate one week from (state_idx, action_idx).

        Returns (next_state_idx, reward, done, exit_type), where reward = U_alpha(Y_{t+1})
        uses pre-projection wealth Y_{t+1} (including on the exit step).
        """
        x = self.grid.values[state_idx]
        if self.menu.budgets[action_idx] > x + 1e-12:
            raise ValueError(
                f"Infeasible action {action_idx} (budget {self.menu.budgets[action_idx]}) at wealth {x}"
            )
        z = self.market.sample_returns(rng)
        y = x + float(np.dot(self.menu.weights[action_idx], z))
        reward = float(self.utility(y))
        next_state = self.grid.project(y)

        if next_state == self.grid.low_idx:
            return next_state, reward, True, "Low"
        if next_state == self.grid.high_idx:
            return next_state, reward, True, "High"
        return next_state, reward, False, None

    def step(
        self, action_idx: int, rng: np.random.Generator
    ) -> tuple[int, float, bool, str | None]:
        """Stateful wrapper around step_from using internal _state_idx."""
        next_state, reward, done, exit_type = self.step_from(self._state_idx, action_idx, rng)
        self._state_idx = next_state
        return next_state, reward, done, exit_type


def create_default_market() -> Market:
    stocks = [
        Stock(name="S01", r_up=0.025, r_down=-0.020, p_up=0.60, initial_price=100.0),
        Stock(name="S02", r_up=0.032, r_down=-0.025, p_up=0.56, initial_price=100.0),
        Stock(name="S03", r_up=0.045, r_down=-0.035, p_up=0.55, initial_price=100.0),
        Stock(name="S04", r_up=0.040, r_down=-0.032, p_up=0.53, initial_price=100.0),
        Stock(name="S05", r_up=0.055, r_down=-0.045, p_up=0.54, initial_price=100.0),
        Stock(name="S06", r_up=0.065, r_down=-0.050, p_up=0.52, initial_price=100.0),
        Stock(name="S07", r_up=0.080, r_down=-0.070, p_up=0.57, initial_price=100.0),
        Stock(name="S08", r_up=0.105, r_down=-0.085, p_up=0.51, initial_price=100.0),
        Stock(name="S09", r_up=0.150, r_down=-0.100, p_up=0.46, initial_price=100.0),
        Stock(name="S10", r_up=0.215, r_down=-0.115, p_up=0.40, initial_price=100.0),
    ]
    return Market(stocks)


def create_default_wealth_grid() -> WealthGrid:
    return WealthGrid(L=60.0, H=120.0, x0=90.0, step=1.0)


def create_default_portfolio_menu(market: Market) -> PortfolioMenu:
    """Five 4-stock portfolios sliding from defensive (S01-S04) to aggressive (S07-S10)."""
    specs = [
        ("P1_Defensive",    [0, 1, 2, 3], 15.0),  # b = 60
        ("P2_Conservative", [2, 3, 4, 5], 17.0),  # b = 68
        ("P3_Balanced",     [3, 4, 5, 6], 19.0),  # b = 76
        ("P4_Growth",       [5, 6, 7, 8], 21.0),  # b = 84
        ("P5_Aggressive",   [6, 7, 8, 9], 23.0),  # b = 92
    ]
    portfolios = []
    for name, idxs, amount in specs:
        alloc = np.zeros(market.d, dtype=float)
        alloc[idxs] = amount
        portfolios.append(Portfolio(name=name, allocations=alloc))
    return PortfolioMenu(market, portfolios)


def create_default_mdp(alpha: float = 0.01, gamma: float = 0.95) -> PortfolioMDP:
    market = create_default_market()
    grid = create_default_wealth_grid()
    menu = create_default_portfolio_menu(market)
    return PortfolioMDP(market=market, grid=grid, menu=menu, alpha=alpha, gamma=gamma)


if __name__ == "__main__":
    mdp = create_default_mdp()
    print(f"States: {mdp.n_states} (L={mdp.grid.L}, x0={mdp.grid.x0}, H={mdp.grid.H}, step={mdp.grid.step})")
    print(f"Actions: {mdp.n_actions}")
    for i, p in enumerate(mdp.menu.portfolios):
        print(
            f"  {p.name:16s} budget={p.budget:5.1f}  "
            f"E[a.Z]={mdp.menu.expected_pnl[i]:.4f}  "
            f"Std={mdp.menu.stds[i]:.4f}  Var={mdp.menu.variances[i]:.4f}"
        )