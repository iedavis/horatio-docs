# title: Limits and partial answers
# summary: Stop a search by nodes, work or time, read what the answer is worth, and know which stops repeat exactly.
# type: MILP, SOCP
# shows: node_limit, work_limit, time_limit, Status.NODE_LIMIT, r.bound and r.gap, r.repeatable, r.stopped_short

# %% [markdown]
# A search stopped by a limit returns the best answer it has, its **bound** (no answer can be better than it) and
# the **gap** between them. The status names the limit. Node and work limits count the search's own steps, so the
# same model stops at the same point on every run and machine; a time limit stops wherever the clock runs out.

# %%
import numpy as np

import horatio as hz

rng = np.random.default_rng(3)
n, rows = 60, 8
A = rng.integers(5, 60, (rows, n)).astype(float)
value = A.sum(axis=0) / rows + rng.integers(0, 25, n)

m = hz.Model("limits")
take = m.add_vars(n, vtype="B", name="take")
m.add_constraint(A @ take <= A.sum(axis=1) * 0.25)
m.maximize(value @ take)

for limit in [dict(node_limit=50), dict(node_limit=500), dict(work_limit=0.02), dict(time_limit=60)]:
    r = m.solve(mip_gap=0.0, **limit)
    print(f"{str(limit):22} {r.status.name:12} value {r.objective:7.1f}  bound {r.bound:7.1f}  "
          f"gap {r.gap:6.2%}  repeatable {r.repeatable}")

# %% [markdown]
# The time-limited run finished well within its minute, so its answer is proved optimal; even so, a search that
# *reached* its time limit would say `repeatable` is `False`, as the point where it stopped depends on the machine.
#
# Other statuses with an answer: `GAP_NOT_REACHED` where the search ended with a node it could not close, short only
# by the solver's own tolerance (the answer and bound are returned, and nothing failed), and `SOLUTION_LIMIT` and
# `OBJECTIVE_TARGET` where `solution_limit` or `best_obj_stop` stopped it.
#
# ## A continuous solve that stops short
# An interior-point solve stopped by its iteration limit (`bar_iter_limit`) close to the answer returns that answer
# as `OPTIMAL`, of reduced accuracy (`primal_status`), and `stopped_short` says what stopped it. Stopped far from
# it, the status is the limit's and there is no answer.

# %%
k = 200
B = rng.normal(size=(k, 40))
target = rng.normal(size=k)

c = hz.Model("fit")
w = c.add_vars(40, name="w")
t = c.add_var(name="t")
c.add_constraint(hz.norm2(B @ w - target) <= t)
c.add_constraint(w.sum() == 1)
c.minimize(t)

for its in [50, 4, 2]:
    r = c.solve(bar_iter_limit=its)
    print(f"bar_iter_limit {its:2}: {r.status.name}, objective {r.objective:.6f}, "
          f"{r.primal_status}, stopped short by {r.stopped_short}")
