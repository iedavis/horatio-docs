# title: Limits and repeatable runs
# summary: Limit a solve by counted work rather than seconds, so it stops at the same place every time.
# type: MILP
# shows: work_limit, work, repeatable, time_limit

# %% [markdown]
# A time limit stops wherever the clock happens to run out, which differs between runs and machines. A **work limit**
# counts the solver's own operations, so the same model stops at the same point with the same answer.

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(17)
n, rows = 100, 10
A = rng.integers(1, 100, (rows, n)).astype(float)
value = A.sum(axis=0) / rows + rng.integers(0, 20, n)

m = hz.Model("limits")
take = m.add_vars(n, vtype="B", name="take")
m.add_constraint(A @ take <= A.sum(axis=1) * 0.3)
m.maximize(value @ take)

for run in range(1, 4):
    r = m.solve(work_limit=0.5, mip_gap=0.0)
    print(f"run {run}: {r.status.name}  value {r.objective:.1f}  nodes {r.nodes}  work {r.work:.3f}  repeatable {r.repeatable}")

# %% [markdown]
# More work, a better or better-proven answer:

# %%
for limit in [0.1, 0.5, 2.0]:
    r = m.solve(work_limit=limit, mip_gap=0.0)
    print(f"work limit {limit:4.1f}: value {r.objective:.1f}  bound {r.bound:.1f}  gap {r.gap:.2%}")

# %% [markdown]
# `time_limit` is still there for when you need an answer by a deadline; a result stopped by it has
# `repeatable` set to `False`.
