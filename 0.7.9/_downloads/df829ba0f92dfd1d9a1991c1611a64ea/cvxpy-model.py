# title: A first cvxpy model
# summary: Use Horatio as the solver behind a cvxpy problem.
# type: QP, MIQP
# shows: the cvxpy interface, constraint duals, integer variables

# %% [markdown]
# [cvxpy](https://www.cvxpy.org) describes a convex problem in Python; pass `solver=Horatio()` to solve it.

# %%
import cvxpy as cp
import numpy as np

from horatio import Horatio

rng = np.random.default_rng(0)
A = rng.normal(size=(30, 8))
b = rng.normal(size=30)

x = cp.Variable(8)
budget = cp.sum(x) == 1
prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x - b)), [budget, x >= 0])
prob.solve(solver=Horatio())

print(prob.status, round(prob.value, 6))
print("x          ", x.value.round(4))
print("budget dual", round(float(budget.dual_value), 6))

# %% [markdown]
# Integer variables need no other change. This allows at most three entries to be used.

# %%
z = cp.Variable(8, boolean=True)
prob = cp.Problem(cp.Minimize(cp.sum_squares(A @ x - b)), [cp.sum(x) == 1, x >= 0, x <= z, cp.sum(z) <= 3])
prob.solve(solver=Horatio())
print(prob.status, round(prob.value, 6))
print("used       ", np.flatnonzero(z.value > 0.5).tolist())
