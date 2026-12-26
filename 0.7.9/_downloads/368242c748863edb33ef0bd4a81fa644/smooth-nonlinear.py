# title: Smooth nonlinear problems through cvxpy
# summary: Solve problems that are not convex to a local optimum, see why the start matters, and compare a convex one.
# type: Smooth nonlinear (NLP)
# shows: cvxpy's nlp=True, starting points, local optima, nlfunc

# %% [markdown]
# cvxpy can pose smooth problems that are not convex. After `horatio.register()`, solve them with `nlp=True`. The
# answer is a **local** optimum: it depends on where the search starts, which is the variable's `value`.

# %%
import cvxpy as cp
import numpy as np

import horatio

horatio.register()

x = cp.Variable()
y = cp.Variable()
camel = 4 * x**2 - 2.1 * x**4 + x**6 / 3 + x * y - 4 * y**2 + 4 * y**4      # "six-hump camel"
prob = cp.Problem(cp.Minimize(camel), [x >= -3, x <= 3, y >= -2, y <= 2])

print(" start           ends at             value")
for x0, y0 in [(-2, -1), (-1, 1), (0.5, -0.5), (2, 1), (1.5, -1)]:
    x.value, y.value = x0, y0
    prob.solve(nlp=True, solver="HORATIO")
    print(f"({x0:4}, {y0:4})  ({float(x.value):7.4f}, {float(y.value):7.4f})  {prob.value:9.4f}")

# %% [markdown]
# Several different answers: only the lowest is the best overall. Trying a number of starts is the usual remedy.
#
# ## With a constraint
# The largest box that fits under a dome `x² + y² + z² ≤ 1` in the positive corner.

# %%
v = cp.Variable(3, nonneg=True)
v.value = np.array([0.2, 0.5, 0.7])
box = cp.Problem(cp.Maximize(v[0] * v[1] * v[2]), [cp.sum_squares(v) <= 1])
box.solve(nlp=True, solver="HORATIO")
print(box.status, " volume", round(box.value, 6), " sides", v.value.round(4))

# %% [markdown]
# ## Convex functions need no start
# When every nonlinear part is convex, `horatio.Model` takes it directly through `nlfunc`, and the answer is the
# best one there is.

# %%
from horatio import nlfunc

m = horatio.Model("convex")
u = m.add_var(lb=-5, ub=5, name="u")
m.minimize(nlfunc.exp(u) - 2 * u)
r = m.solve()
print(r.status, " u =", round(float(r.value(u)), 6), " log 2 =", round(float(np.log(2)), 6))
