# title: Local optima in a Model
# summary: Find the point of a field farthest from a well: a nonconvex model, solved from several starts to local optima.
# type: Nonconvex QP (local)
# shows: Model.solve(nonconvex="local"), set_start, Status.LOCALLY_OPTIMAL, the default refusal

# %% [markdown]
# A field is a five-sided region, and we want the point in it farthest from a well. Maximizing a squared distance
# is **not convex**: every corner of the field is a peak, and a solver that only looks nearby can stop at any of
# them. By default `solve` refuses such a model, saying why.

# %%
import numpy as np

import horatio as hz

corners = np.array([[0, 0], [8, 1], [10, 6], [4, 9], [-1, 5]], dtype=float)
well = np.array([4.0, 4.0])
# the field as rows a·p <= b, one for each edge
edges = np.roll(corners, -1, axis=0) - corners
A = np.c_[edges[:, 1], -edges[:, 0]]
b = np.einsum("ij,ij->i", A, corners)

m = hz.Model("farthest")
p = m.add_vars(2, lb=-20, ub=20, name="p")
m.add_constraint(A @ p <= b, name="field")
d = p - well
m.maximize(d[0] * d[0] + d[1] * d[1])

try:
    m.solve()
except hz.ModelError as e:
    print("refused:", e)

# %% [markdown]
# `nonconvex="local"` sends the model to the local NLP engine instead. It finds a **local** optimum: no point near
# the answer is better, but nothing is proved about points further away, so the result has no bound (`bound` is
# NaN) and the status says `LOCALLY_OPTIMAL`. Where it ends depends on where it starts, which `set_start` gives.

# %%
for start in ([7, 1.5], [0, 4], [4, 8], [9, 5]):
    m.set_start(p, start)
    r = m.solve(nonconvex="local")
    print(f"start {start}: {r.status.name}, squared distance {r.objective:.4f} at {r.value(p).round(4).tolist()}"
          f"  bound {r.bound}")

# %% [markdown]
# Each start climbs to the nearest corner. Here the best of them, 40 at (10, 6), is the farthest point, as checking
# the five corners confirms; in general several starts raise the chance of finding the best local optimum, but do
# not prove it.

# %%
print("corners' squared distances", ((corners - well) ** 2).sum(axis=1).tolist())
