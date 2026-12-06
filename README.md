# mh6832-rl-assign1

Code for MH6832 Assignment 1: portfolio optimization in a binomial market, solved with
value iteration (Task 1), policy iteration (Task 2) and first-visit Monte Carlo control (Task 3).

## Prerequisites

- Python 3.10 or newer (the code uses `X | None` type hints)
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/) (for the figures)

Install the libraries with:

```bash
pip install -r requirements.txt
```

Tested with Python 3.14, NumPy 2.5 and Matplotlib 3.11.

## How to run

Run each script from inside this folder:

```bash
python vi.py      # Task 1: value iteration -> figures/fig1_value_iteration.png
python pi.py      # Task 2: policy iteration, Table 1, check against Task 1 -> figures/fig2_policy_iteration.png
python mc.py      # Task 3: MC control (3 runs), Table 2 -> figures/fig3_mc_control.png
python pilot.py   # Pilot: exact exit probabilities and episode lengths, epsilon-soft floors
```

Each script prints its results to the console. The scripts are independent, so they can be run in any order.
`vi.py`, `pi.py` and `pilot.py` finish in a few seconds; `mc.py` takes about 15 seconds.

All random draws use fixed seeds (training: 101, 102, 103; Table 2 tests: 2001, 2002),
so the reported numbers reproduce exactly.

## Files

| File | Contents |
|---|---|
| `market.py` | Stocks, market, wealth grid, portfolio menu, and the MDP (exact transition tables and simulator) |
| `utils.py` | Shared helpers: Bellman backup, greedy/epsilon-greedy policies, plotting |
| `vi.py` | Task 1: value iteration |
| `pi.py` | Task 2: policy iteration |
| `mc.py` | Task 3: first-visit MC control (exploring starts and epsilon-greedy) and fresh-episode tests |
| `pilot.py` | Pilot calculations quoted in the report |
| `notes.txt` | Full numerical results used in the report |
| `figures/` | Generated figures |
