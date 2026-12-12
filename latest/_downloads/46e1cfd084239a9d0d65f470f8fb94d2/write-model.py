# title: Writing a model to a file
# summary: Save a model as MPS or CBF, to keep it, share it or give it to another tool.
# type: MIQP, conic
# shows: Model.write, reading it back

# %% [markdown]
# `write` takes the format from the extension: MPS for linear rows with a quadratic objective, CBF where there are
# cones. The names given to variables go into an MPS file.

# %%
import numpy as np

import horatio as hz

m = hz.Model("small")
x = m.add_vars(3, lb=0, ub=4, name="x")
z = m.add_var(vtype="B", name="z")
m.add_constraint(x.sum() >= 2, name="total")
m.add_constraint(x[0] - 4 * z <= 0, name="switch")
m.minimize(hz.sum_squares(x) - np.array([1.0, 2.0, 0.5]) @ x + 0.5 * z)

before = m.solve()
m.write("small.mps")
print(open("small.mps").read())

# %% [markdown]
# Reading it back gives the same problem and the same answer.

# %%
after = hz.read("small.mps").solve()
print("before", round(before.objective, 6), "  after", round(after["objective"], 6))

# %% [markdown]
# ## A model with a cone
# Add a second-order cone and write CBF.

# %%
t = m.add_var(lb=0, name="t")
m.add_constraint(hz.norm2(x) <= t)
m.add_constraint(t <= 3)
before = m.solve()
m.write("small.cbf")
after = hz.read("small.cbf").solve()
print("before", round(before.objective, 6), "  after", round(after["objective"], 6))
print("\n".join(open("small.cbf").read().split("\n")[:14]), "\n...")
