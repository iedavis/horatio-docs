# title: Choosing a size and interpolating a cost curve
# summary: Pick one warehouse size from a list, and price its throughput along a cost curve, with SOS sets.
# type: MILP
# shows: add_sos type 1 (one of a list), add_sos type 2 (along a curve), what the sets change

# %% [markdown]
# A warehouse comes in four sizes, each with a capacity and a yearly cost. Goods handled sell at a margin of 3 a
# unit, up to 420 units, and the cost of handling them falls per unit as volume grows: a **cost curve** through a
# few measured points.
#
# - **Size (SOS type 1).** `size[k]` is the share of size `k` built, and the shares add up to 1. An SOS set of type 1
#   lets at most one of them be nonzero, so exactly one size is built, whole.
# - **Curve (SOS type 2).** Throughput and its cost are weighted sums of the curve's points, with weights `w` that
#   add up to 1. An SOS set of type 2 lets at most two weights be nonzero, and they must be next to each other, so
#   the point lies on the curve between two measured points.

# %%
import numpy as np

import horatio as hz

capacity = np.array([100.0, 200.0, 350.0, 500.0])
yearly = np.array([200.0, 330.0, 480.0, 600.0])
volume_pts = np.array([0.0, 100.0, 250.0, 500.0])        # the cost curve's points
cost_pts = np.array([0.0, 150.0, 300.0, 450.0])


def plan(with_sets):
    m = hz.Model("warehouse")
    size = m.add_vars(4, lb=0, ub=1, name="size")
    w = m.add_vars(4, lb=0, ub=1, name="w")
    m.add_constraint(size.sum() == 1)
    m.add_constraint(w.sum() == 1)
    volume = volume_pts @ w
    m.add_constraint(volume <= capacity @ size, name="fits")
    m.add_constraint(volume <= 420, name="market")
    if with_sets:
        m.add_sos(1, size, name="one_size")
        m.add_sos(2, w, volume_pts, name="on_curve")         # weights order the points
    m.maximize(3 * volume - yearly @ size - cost_pts @ w)
    r = m.solve()
    v = volume_pts @ r.value(w)
    print(f"{'with' if with_sets else 'without'} the sets: {r.status.name}, profit {r.objective:.1f}")
    print("  size shares", (r.value(size).round(3) + 0.0).tolist(), " volume", round(v, 1))
    print("  curve weights", (r.value(w).round(3) + 0.0).tolist())


plan(with_sets=True)

# %% [markdown]
# The best plan builds the largest size and sells all 420 units the market takes. Their handling cost lies on the
# curve between its points at 250 and 500: 0.32·300 + 0.68·450 = 402.
#
# Without the sets the same rows allow a blend of sizes that cannot be built (a fifth of the smallest and four
# fifths of the largest, whose capacities add up to exactly 420), and a handling cost below the curve, on the
# straight line from 0 to 500. The answer looks better, but it is not a plan.

# %%
plan(with_sets=False)
