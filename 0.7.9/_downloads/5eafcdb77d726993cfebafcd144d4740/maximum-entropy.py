# title: Maximum entropy
# summary: The least presumptuous probabilities that agree with what is known.
# type: Exponential cone
# shows: entr, constraints on probabilities, duals

# %% [markdown]
# A die is loaded: its average roll is 4.5, not 3.5. Which probabilities should we assume? The ones with the greatest
# **entropy**, `−sum(p log p)`, among those with that average.

# %%
import numpy as np

import horatio as hz

face = np.arange(1, 7)

m = hz.Model("entropy")
p = m.add_vars(6, lb=0, ub=1, name="p")
t = m.add_vars(6, name="t")
m.add_constraint(hz.entr(p) >= t)                # t[i] <= -p[i] log p[i]
m.add_constraint(p.sum() == 1, name="total")
mean = m.add_constraint(face @ p == 4.5, name="mean")
m.maximize(t.sum())

r = m.solve()
print(r.status, " entropy", round(r.objective, 6), " (a fair die:", round(float(np.log(6)), 6), ")")
for f, q in zip(face, r.value(p)):
    print(f"  {f}: {q:.4f}  " + "#" * int(round(100 * q)))

# %% [markdown]
# Each probability is a constant ratio times the one before, the shape theory predicts.

# %%
q = r.value(p)
print("ratios", (q[1:] / q[:-1]).round(4))

# %% [markdown]
# ## More knowledge
# Suppose we also know that even numbers come up 60% of the time.

# %%
m.add_constraint((face % 2 == 0).astype(float) @ p == 0.6, name="even")
r = m.solve()
print(r.status, " probabilities", r.value(p).round(4))
