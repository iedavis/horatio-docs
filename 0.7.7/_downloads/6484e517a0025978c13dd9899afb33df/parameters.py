# title: Parameters and settings
# summary: Change data through named parameters, and control how a solve behaves.
# type: MILP
# shows: add_param, settings on the model and per solve, stopping at a gap or a node count

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(14)
n, rows = 60, 8
A = rng.integers(1, 100, (rows, n)).astype(float)
value = rng.integers(50, 150, n).astype(float)

m = hz.Model("select")
take = m.add_vars(n, vtype="B", name="take")
budget = m.add_param("budget", value=0.25)                  # part of the total allowed in each resource
m.add_constraint(A @ take <= A.sum(axis=1).min() * budget)
m.maximize(value @ take)

# %% [markdown]
# A parameter is data with a name. Set `.value` and solve again.

# %%
for share in [0.15, 0.25, 0.35]:
    budget.value = share
    r = m.solve()
    print(f"budget {share:.0%}: value {r.objective:6.0f}  items {int(r.value(take).sum()):2d}  nodes {r.nodes}")

# %% [markdown]
# ## Settings
# Settings are about the solver, not the problem. Set them on the model for every solve, or pass them to one `solve`.

# %%
budget.value = 0.25
m.params.mip_gap = 0.05                                     # good enough: within 5%
r = m.solve()
print(f"within 5%  : {r.status.name:10s} value {r.objective:.0f}  bound {r.bound:.1f}  nodes {r.nodes}")

r = m.solve(mip_gap=0.0)                                    # this call only: the proven best
print(f"proven best: {r.status.name:10s} value {r.objective:.0f}  bound {r.bound:.1f}  nodes {r.nodes}")

r = m.solve(node_limit=1, mip_gap=0.0)
print(f"one node   : {r.status.name:10s} value {r.objective:.0f}  bound {r.bound:.1f}  nodes {r.nodes}")
