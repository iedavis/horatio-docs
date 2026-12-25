# title: Volume discounts and convex trading costs
# summary: Price purchases with volume discounts and trades with costs that rise with size, as piecewise-linear functions.
# type: MILP, LP
# shows: add_pwl, concave pieces (binaries) against convex pieces (rows only)

# %% [markdown]
# `m.add_pwl(x, y, xs, ys, sense)` ties `y` to the piecewise-linear function through the points (`xs`, `ys`):
# `y = f(x)`, `y >= f(x)` or `y <= f(x)`. How it is solved depends on the shape:
#
# - a cost that rises **faster and faster** (convex), kept from below with `y >= f(x)`, is rows only: the model stays
#   continuous;
# - a cost with **discounts** (concave: each unit cheaper past a threshold) needs binaries to choose the piece, so the
#   model becomes a mixed-integer one.
#
# ## Volume discounts
# 300 units of a material are bought from two suppliers. Each has a price list that falls with the amount ordered.

# %%
import numpy as np

import horatio as hz

m = hz.Model("buying")
qty = m.add_vars(2, lb=0, ub=[400, 400], name="qty")
paid = m.add_vars(2, name="paid")
# supplier A: 10 a unit, 9 past 100, 8 past 250; supplier B: 9.5 a unit, 8.5 past 150
m.add_pwl(qty[0], paid[0], [0, 100, 250, 400], [0, 1000, 2350, 3550], sense=">=")
m.add_pwl(qty[1], paid[1], [0, 150, 400], [0, 1425, 3550], sense=">=")
m.add_constraint(qty.sum() == 300)
m.minimize(paid.sum())

r = m.solve()
print(r.status.name, f" total {r.objective:.2f}")
print("bought", (r.value(qty).round(2) + 0.0).tolist(), " paid", (r.value(paid).round(2) + 0.0).tolist())

# %% [markdown]
# With discounts the cheapest order goes to one supplier: an even split would give up the lower prices. A model
# with only rows would get this wrong, which is why the binaries are there.
#
# ## Trading costs that rise with size
# Five holdings are rebalanced towards higher expected returns. Trading a weight `t` costs more per unit the larger
# the trade (market impact), so the cost is convex in `t`: rows only, and the model is a linear program.

# %%
mu = np.array([0.05, 0.07, 0.06, 0.09, 0.04])
now = np.array([0.30, 0.20, 0.20, 0.10, 0.20])
xs = [-0.30, -0.05, 0.0, 0.05, 0.30]                    # trade size, as a share of the portfolio
ys = [0.0060, 0.0005, 0.0, 0.0005, 0.0060]               # its cost, as a share of the portfolio

p = hz.Model("rebalance")
t = p.add_vars(5, lb=-0.30, ub=0.30, name="trade")
c = p.add_vars(5, name="cost")
for i in range(5):
    p.add_pwl(t[i], c[i], xs, ys, sense=">=")
w = now + t
p.add_constraint(t.sum() == 0)
p.add_constraint(w >= 0)
p.add_constraint(w <= 0.35)
p.maximize(mu @ w - c.sum())

r = p.solve()
print(r.status.name, f" return after costs {r.objective:.4%}")
print("trades ", (r.value(t).round(3) + 0.0).tolist())
print("costs  ", (r.value(c).round(5) + 0.0).tolist())

# %% [markdown]
# Holding 3, with the highest expected return, is bought up to its limit of 0.35. Most of the money comes from
# holding 4, the lowest return, though so large a sale costs more per unit; holding 0 sells only the first 0.05,
# where trading is cheap.
