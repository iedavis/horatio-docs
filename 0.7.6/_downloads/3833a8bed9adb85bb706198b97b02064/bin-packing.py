# title: Bin packing
# summary: Fit items into as few bins as possible.
# type: MILP
# shows: assignment binaries, breaking symmetry, a lower bound that confirms the answer

# %% [markdown]
# `put[i, b]` is 1 when item `i` goes into bin `b`, and `used[b]` is 1 when the bin is needed.

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(6)
size = rng.integers(15, 70, 24)
capacity = 100
I, B = len(size), int(np.ceil(size.sum() / capacity)) + 2

# %% [markdown]
# The bins are identical, so every answer has many copies with the bins renamed. To remove most of them, item `i`
# may only use bins `0 … i`: the first item goes in the first bin, the second in one of the first two, and so on.

# %%
m = hz.Model("bins")
allowed = (np.arange(B)[None, :] <= np.arange(I)[:, None]).astype(float)
put = m.add_vars(I * B, ub=allowed.ravel(), vtype="B", name="put")
used = m.add_vars(B, vtype="B", name="used")
once = np.kron(np.eye(I), np.ones((1, B)))              # each item in one bin
load = np.kron(size[None, :], np.eye(B))                # the total size in each bin
m.add_constraint(once @ put == 1, name="once")
m.add_constraint(load @ put - capacity * used <= 0, name="capacity")
m.add_constraint((np.eye(B) - np.eye(B, k=1))[:-1] @ used >= 0, name="in_order")
m.minimize(used.sum())

# %%
r = m.solve(time_limit=60)
plan = r.value(put).reshape(I, B) > 0.5
print(r.status, " bins", int(round(r.objective)), " no fewer than", int(np.ceil(size.sum() / capacity)), "by size alone")
for b in range(B):
    if plan[:, b].any():
        items = size[plan[:, b]].tolist()
        print(f"bin {b + 1}: {sum(items):3d}  {items}")
