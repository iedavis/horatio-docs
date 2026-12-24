# title: The nearest correlation matrix
# summary: Repair a set of pairwise correlations that could not all be true at once.
# type: Semidefinite
# shows: add_psd, a matrix variable, fixing entries

# %% [markdown]
# Correlations estimated pair by pair, or edited by hand, can be impossible taken together: the matrix has a negative
# eigenvalue. We want the closest matrix that is a real correlation matrix: ones on the diagonal and **positive
# semidefinite**.

# %%
import numpy as np

import horatio as hz

A = np.array([[1.0, 0.9, 0.7, -0.4],
              [0.9, 1.0, 0.9, 0.3],
              [0.7, 0.9, 1.0, 0.8],
              [-0.4, 0.3, 0.8, 1.0]])
print("smallest eigenvalue of the data", np.linalg.eigvalsh(A).min().round(4))

# %%
n = len(A)
m = hz.Model("nearest-correlation")
X = m.add_psd(n, name="X")
for k in range(n):
    m.add_constraint(X[k, k] == 1)
m.minimize(hz.sum_squares(X.flat - A.ravel()))

r = m.solve()
C = r.value(X.flat).reshape(n, n)
print(r.status)
print(C.round(4))
print("smallest eigenvalue now", abs(np.linalg.eigvalsh(C).min()).round(4))
print("distance from the data ", np.linalg.norm(C - A).round(4))

# %% [markdown]
# ## Keep a correlation we trust
# Hold the first pair at 0.9 exactly.

# %%
m.add_constraint(X[0, 1] == 0.9)
r = m.solve()
C = r.value(X.flat).reshape(n, n)
print(r.status, " distance", np.linalg.norm(C - A).round(4), " first pair", C[0, 1].round(4))
