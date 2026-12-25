# title: Building from matrices
# summary: A transportation problem given as a sparse matrix, the way data often arrives.
# type: LP
# shows: add_rows with a SciPy sparse matrix, matrix expressions

# %% [markdown]
# Ship goods from depots to customers at least cost. Variable `x[i, j]` is the amount sent from depot `i` to
# customer `j`, stored as one long vector.

# %%
import numpy as np
import scipy.sparse as sp

import horatio as hz

rng = np.random.default_rng(1)
depots, customers = 4, 12
demand = rng.integers(20, 60, customers).astype(float)
supply = np.full(depots, demand.sum() * 0.3)
cost = rng.uniform(1.0, 9.0, depots * customers)

# each depot's row picks its block of variables; each customer's row picks one variable from every depot
out_of = sp.kron(sp.eye(depots), np.ones((1, customers)), format="csr")
into = sp.kron(np.ones((1, depots)), sp.eye(customers), format="csr")

# %% [markdown]
# `add_rows(A, x, lo, hi)` adds `lo <= A x <= hi` from a dense or sparse matrix.

# %%
m = hz.Model("transport")
x = m.add_vars(depots * customers, lb=0, name="x")
limits = m.add_rows(out_of, x, hi=supply, name="supply")
m.add_rows(into, x, lo=demand, hi=demand, name="demand")
m.minimize(cost @ x)

r = m.solve()
plan = r.value(x).reshape(depots, customers)
print(r.status, " cost", round(r.objective, 2))
print("shipped by each depot", plan.sum(axis=1).round(1), " limit", supply[0].round(1))
print("price of depot capacity", r.dual(limits).round(3))

# %% [markdown]
# The same rows can be written as expressions, `out_of @ x <= supply` and `into @ x == demand`.
