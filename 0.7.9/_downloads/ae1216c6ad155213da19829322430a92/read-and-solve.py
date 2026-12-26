# title: Reading and solving problem files
# summary: Solve models stored as CPLEX LP, MPS and AMPL .nl files.
# type: LP, MILP, convex nonlinear
# shows: horatio.read, Model.read, gzipped files

# %% [markdown]
# `horatio.read` takes the format from the file's extension (`.lp`, `.mps`, `.cbf`, `.nl`, each optionally `.gz`).
# Here we first write small files to read.

# %%
import gzip

import horatio as hz

with open("shop.lp", "w") as f:
    f.write("""Maximize
 profit: 3 x + 2 y
Subject To
 wood: x + y <= 4
 time: x + 3 y <= 6
Bounds
 x <= 3
General
 y
End
""")

r = hz.read("shop.lp").solve()
print(r["status"], " objective", r["objective"], " x", r["x"])

# %% [markdown]
# `hz.Model.read` gives a model instead, so you can change it before solving.

# %%
m = hz.Model.read("shop.lp")
x = m.var("x")
m.add_constraint(x <= 2)
r = m.solve()
print(r.status, " objective", r.objective, " x", r.value(x))

# %% [markdown]
# ## MPS, compressed
# The same problem in MPS form.

# %%
mps = """NAME shop
OBJSENSE
    MAX
ROWS
 N  profit
 L  wood
 L  time
COLUMNS
    x  profit  3  wood  1
    x  time    1
    y  profit  2  wood  1
    y  time    3
RHS
    rhs  wood  4  time  6
BOUNDS
 UP bnd  x  3
ENDATA
"""
with gzip.open("shop.mps.gz", "wt") as f:
    f.write(mps)

r = hz.read("shop.mps.gz").solve()
print(r["status"], " objective", r["objective"], " x", r["x"])

# %% [markdown]
# ## AMPL .nl
# Modelling tools such as AMPL write `.nl` files. Horatio reads the convex ones; this one is
# `minimise exp(u) + exp(v)` with `u + v >= 1`.

# %%
with open("small.nl", "w") as f:
    f.write("g3 1 1 0\n 2 1 1 0 0\n 0 1\n 0 0\n 0 2 0\n 0 0 0 1\n 0 0 0 0 0\n 2 2\n 0 0\n 0 0 0 0 0\n"
            "C0\nn0\nO0 0\no0\no44\nv0\no44\nv1\nr\n2 1\nb\n3\n3\nk1\n1\nJ0 2\n0 1\n1 1\nG0 2\n0 0\n1 0\n")

r = hz.read("small.nl").solve()
print(r["status"], " objective", round(r["objective"], 6), " x", r["x"].round(4))
