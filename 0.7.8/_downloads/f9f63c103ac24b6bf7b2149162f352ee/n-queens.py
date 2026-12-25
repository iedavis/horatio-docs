# title: N queens
# summary: Place queens on a chessboard so that none attacks another.
# type: MILP (feasibility)
# shows: constraints over rows, columns and diagonals, excluding an answer to find another

# %% [markdown]
# `q[r, c]` is 1 when there is a queen on row r, column c. Each row and each column has exactly one; each diagonal at
# most one.

# %%
import numpy as np

import horatio as hz

N = 12
m = hz.Model("queens")
q = m.add_vars(N * N, vtype="B", name="q")
m.add_constraint(np.kron(np.eye(N), np.ones((1, N))) @ q == 1, name="rows")
m.add_constraint(np.kron(np.ones((1, N)), np.eye(N)) @ q == 1, name="columns")

r_of, c_of = np.divmod(np.arange(N * N), N)
diagonals = np.array([(r_of - c_of) == d for d in range(-N + 2, N - 1)]
                     + [(r_of + c_of) == d for d in range(1, 2 * N - 2)], dtype=float)
m.add_constraint(diagonals @ q <= 1, name="diagonals")
m.minimize(q.sum())


def board(r):
    for row in r.value(q).reshape(N, N) > 0.5:
        print(" ".join("Q" if queen else "." for queen in row))


first = m.solve()
board(first)

# %% [markdown]
# ## A different answer
# Forbid this exact set of squares, so at least one queen must move, and solve again.

# %%
m.add_constraint((first.value(q) > 0.5).astype(float) @ q <= N - 1)
second = m.solve()
board(second)
