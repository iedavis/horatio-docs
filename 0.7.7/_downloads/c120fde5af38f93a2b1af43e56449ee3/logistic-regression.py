# title: Logistic regression
# summary: Fit a classifier by maximum likelihood, then make it choose a few inputs.
# type: Convex (exponential cones), mixed-integer
# shows: exp cones, a penalty, binary switches on a convex nonlinear model

# %% [markdown]
# Each row of `X` is an observation and `y` is +1 or −1. The fit minimises `sum log(1 + exp(z))` with
# `z = −y·(Xw + b)`. It is convex, so the answer is the global one. The bound `log(1 + exp(z)) ≤ t` is the same as
# `exp(−t) + exp(z − t) ≤ 1`: two **exponential cones** for each row.

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(13)
rows, inputs = 200, 8
X = rng.normal(size=(rows, inputs))
true = np.array([2.0, -1.5, 0, 0, 1.0, 0, 0, 0])
y = np.where(rng.uniform(size=rows) < 1 / (1 + np.exp(-(X @ true + 0.5))), 1.0, -1.0)

m = hz.Model("logistic")
w = m.add_vars(inputs, lb=-10, ub=10, name="w")
b = m.add_var(lb=-10, ub=10, name="b")
t = m.add_vars(rows, name="t")                      # the loss of each row
p = m.add_vars(rows, lb=0, name="p")
q = m.add_vars(rows, lb=0, name="q")
z = -(np.diag(y) @ X @ w) - y * b
m.add_constraint(hz.exp(-t) <= p)
m.add_constraint(hz.exp(z - t) <= q)
m.add_constraint(p + q <= 1)
m.minimize(t.sum() + 0.5 * hz.sum_squares(w))

r = m.solve()
print(r.status, " loss", round(float(r.value(t).sum()), 3))
print("weights", r.value(w).round(3))
print("right on", f"{np.mean(np.sign(X @ r.value(w) + r.value(b)) == y):.0%}", "of the rows")

# %% [markdown]
# ## Only three inputs
# A binary per input switches its weight off. This is a mixed-integer convex problem.

# %%
use = m.add_vars(inputs, vtype="B", name="use")
m.add_constraint(w - 10 * use <= 0)
m.add_constraint(w + 10 * use >= 0)
m.add_constraint(use.sum() <= 3)
r = m.solve(time_limit=60)
print(r.status, " loss", round(float(r.value(t).sum()), 3))
print("inputs chosen", np.flatnonzero(r.value(use) > 0.5).tolist(), " (the data were made with 0, 1 and 4)")
