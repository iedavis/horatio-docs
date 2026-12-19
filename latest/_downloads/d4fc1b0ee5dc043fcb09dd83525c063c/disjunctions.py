# title: Disjunctions from Pyomo.GDP
# summary: A point in one of three discs: the hull and big-M transformations, both solved exactly.
# type: Convex, mixed-integer
# shows: pyomo.gdp, gdp.hull and gdp.bigm

# %% [markdown]
# Place a point in one of three discs, as close as possible to a target outside all of them. Pyomo's hull
# transformation writes each disc in perspective form (a copy of the point per disc, scaled by its binary); Horatio
# solves the perspective of a convex quadratic exactly, as a cone. Big-M works too.

# %%
import math

import pyomo.environ as pe
from pyomo.gdp import Disjunct, Disjunction

discs = [(0.0, 0.0, 1.0), (4.0, 1.0, 1.5), (-3.0, 5.0, 2.0)]
target = (6.0, 6.0)


def build():
    m = pe.ConcreteModel()
    m.x = pe.Var(bounds=(-10, 10))
    m.y = pe.Var(bounds=(-10, 10))
    m.d = Disjunct(range(len(discs)))
    for i, (a, b, rad) in enumerate(discs):
        m.d[i].inside = pe.Constraint(expr=(m.x - a) ** 2 + (m.y - b) ** 2 <= rad ** 2)
    m.choice = Disjunction(expr=[m.d[i] for i in range(len(discs))])
    m.dist = pe.Objective(expr=(m.x - target[0]) ** 2 + (m.y - target[1]) ** 2)
    return m


# the answer by hand: each disc's nearest point is its radius short of the centre, on the line to the target
by_hand = min((math.hypot(target[0] - a, target[1] - b) - rad) ** 2 for a, b, rad in discs)

for transformation in ("gdp.hull", "gdp.bigm"):
    m = build()
    pe.TransformationFactory(transformation).apply_to(m)
    res = pe.SolverFactory("horatio").solve(m)
    chosen = [i for i in range(len(discs)) if pe.value(m.d[i].binary_indicator_var) > 0.5]
    print(f"{transformation}: {res.solver.termination_condition}, distance² {pe.value(m.dist):.6f} "
          f"(by hand {by_hand:.6f}), disc {chosen}")
