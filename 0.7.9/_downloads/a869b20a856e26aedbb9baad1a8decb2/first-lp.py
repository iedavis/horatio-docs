# title: A first linear program
# summary: Build a three-variable linear program, solve it, and read the answer and the prices.
# type: LP
# shows: variables, constraints, duals, reduced costs

# %% [markdown]
# A workshop makes three products. Each unit earns a profit and uses hours on two machines:
#
# | | chairs | tables | shelves | hours available |
# |---|---|---|---|---|
# | cutting | 1 | 2 | 1 | 40 |
# | assembly | 2 | 3 | 1 | 60 |
# | profit | 30 | 45 | 20 | |
#
# How much of each should it make?

# %%
import numpy as np

import horatio as hz

m = hz.Model("workshop")
x = m.add_vars(3, lb=0, name="x")          # variables are free unless given bounds
cutting = m.add_constraint(np.array([1, 2, 1]) @ x <= 40, name="cutting")
assembly = m.add_constraint(np.array([2, 3, 1]) @ x <= 60, name="assembly")
m.maximize(np.array([30, 45, 20]) @ x)

# %% [markdown]
# `solve` returns a result. `value` reads variables or any linear expression from it.

# %%
r = m.solve()
print(r.status)
print("profit   ", r.objective)
print("make     ", r.value(x))

# %% [markdown]
# A constraint's dual says what one more unit of its right-hand side would earn: here, the value of an extra hour on
# each machine. A product that is not made has a reduced cost: the profit lost by forcing one unit of it in.

# %%
print("an extra cutting hour is worth ", r.dual(cutting))
print("an extra assembly hour is worth", r.dual(assembly))
print("reduced costs                  ", r.reduced_cost(x))
