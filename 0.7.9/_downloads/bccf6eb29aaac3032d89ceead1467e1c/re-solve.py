# title: Changing a model and solving again
# summary: Change limits, prices and coefficients on a built model, and add a product to it.
# type: LP
# shows: set_constraint_bounds, set_coeffs, set_objective_coeffs, Column, re-using a basis

# %% [markdown]
# A model can be changed in place. That saves building it again, and a linear program can restart from the last
# solve's basis.

# %%
import numpy as np

import horatio as hz

m = hz.Model("plant")
make = m.add_vars(2, lb=0, name="make")
hours = m.add_constraint(np.array([[2.0, 1.0], [1.0, 3.0]]) @ make <= [100, 90], name="hours")
m.maximize(np.array([40.0, 30.0]) @ make)


def show(label, r):
    print(f"{label:28s} profit {r.objective:8.2f}   make {r.value(make).round(2)}")


r = m.solve()
show("as built", r)

# %% [markdown]
# More hours on the second machine, a better price for the second product, and less time needed for the first:

# %%
m.set_constraint_bounds(hours, hi=[100, 120])
show("more hours", m.solve())

m.set_objective_coeffs(make[1], 45.0)
show("better price", m.solve())

m.set_coeffs(hours, make[0], [1.5, 1.0])
r = m.solve()
show("faster first product", r)

# %% [markdown]
# ## Starting from the last basis
# `r.basis` of a linear program can be given to a later solve as its starting point.

# %%
m.set_constraint_bounds(hours, hi=[101, 120])
cold = m.solve()
warm = m.solve(basis=r.basis)
print("same answer:", np.isclose(cold.objective, warm.objective))
print("simplex iterations from scratch", cold.iterations, " from the last basis", warm.iterations)

# %% [markdown]
# ## Adding a product
# A `Column` gives a new variable its coefficients on the constraints already in the model.

# %%
third = m.add_var(lb=0, name="third", obj=32.0, column=hz.Column([(hours, [1.0, 1.0])]))
r = m.solve()
show("with a third product", r)
print("third product", round(r.value(third), 2))
