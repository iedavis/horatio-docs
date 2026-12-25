# title: Watching and stopping a search
# summary: Follow a long integer solve as it runs, and stop it when the answer is good enough.
# type: MILP
# shows: callback events, stopping, the status and gap of a stopped solve

# %% [markdown]
# A callback is called at the search's checkpoints. `event.where` is `"mip_solution"` for a new best solution (with
# its `objective` and the variables' values `x`) and `"progress"` for a report (with `bound`, `gap`, `nodes` and
# `work`). Returning `True` stops the search.

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(16)
n, rows = 100, 10
A = rng.integers(1, 100, (rows, n)).astype(float)
value = A.sum(axis=0) / rows + rng.integers(0, 20, n)

m = hz.Model("watch")
take = m.add_vars(n, vtype="B", name="take")
m.add_constraint(A @ take <= A.sum(axis=1) * 0.3)
m.maximize(value @ take)


last = None


def watch(event):
    global last
    if event.where == "mip_solution":
        print(f"  new solution {event.objective:8.1f}")
        return False
    if event.objective is None:
        return False
    if last is None or event.gap < 0.8 * last:          # report only real progress
        last = event.gap
        print(f"  {event.nodes:7d} nodes   bound {event.bound:8.1f}   gap {event.gap:.2%}")
    return event.gap < 0.01                              # stop within 1%


r = m.solve(callback=watch, mip_gap=0.0, time_limit=60)
print(r.status, f" value {r.objective:.1f}  bound {r.bound:.1f}  gap {r.gap:.2%}")

# %% [markdown]
# A stopped solve still returns the best solution found and a valid bound. From another thread, `m.interrupt()` does
# the same, and Ctrl-C works too.
