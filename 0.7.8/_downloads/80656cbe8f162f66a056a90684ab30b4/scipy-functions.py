# title: SciPy's linprog and milp
# summary: Code written for SciPy's optimisers can call Horatio by changing the import.
# type: LP, MILP
# shows: horatio.linprog, horatio.milp

# %% [markdown]
# `horatio.linprog` takes the arguments of `scipy.optimize.linprog` and returns the same kind of result.

# %%
import numpy as np
from scipy.optimize import Bounds, LinearConstraint

import horatio as hz

c = [-3, -5]                       # linprog minimises
A_ub = [[1, 0], [0, 2], [3, 2]]
b_ub = [4, 12, 18]

res = hz.linprog(c, A_ub=A_ub, b_ub=b_ub)        # variables are nonnegative by default, as in SciPy
print(res.message)
print("x", res.x, " value", res.fun)
print("duals", res.ineqlin.marginals)

# %% [markdown]
# `horatio.milp` takes SciPy's `LinearConstraint` and `Bounds` objects.

# %%
res = hz.milp(c=-np.array([5, 4, 3]), integrality=[1, 1, 1], bounds=Bounds(0, 10),
              constraints=LinearConstraint([[2, 3, 1], [4, 1, 2], [3, 4, 2]], ub=[5, 11, 8]))
print(res.success, res.x, -res.fun)
