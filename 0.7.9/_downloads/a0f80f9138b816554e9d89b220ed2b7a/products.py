# title: Products of variables
# summary: Fence a yard of at least 150 m² at least cost: a product of two sides, bounded below, solved exactly.
# type: SOCP, power cone
# shows: x * y >= c read as a geometric mean, three factors, the same row from Pyomo with its dual

# %% [markdown]
# A rectangular yard needs at least 150 m². Fencing costs 3 a metre along the front and back (side `x`) and 2 a
# metre along the other two sides (side `y`). The area row `x * y >= 150` is a product of variables: not a concave
# function, but on x, y ≥ 0 the set of points it allows is convex. Horatio reads such a row exactly, as a bound on
# the geometric mean `√(x·y) >= √150`, a cone; no local search is involved and the answer is a proved optimum.

# %%
import horatio as hz

m = hz.Model("yard")
x = m.add_var(lb=0, ub=100, name="x")
y = m.add_var(lb=0, ub=100, name="y")
m.add_constraint(x * y >= 150, name="area")
m.minimize(2 * 3 * x + 2 * 2 * y)

r = m.solve()
print(r.status.name, f" cost {r.objective:.6f}  bound {r.bound:.6f}")
print(f"sides x {r.value(x):.3f}, y {r.value(y):.3f}, area {r.value(x * y):.3f}")

# %% [markdown]
# By hand: the cost is `6x + 4y`, least at `2·√(6·4·150) = 120` with x = 10 and y = 15.
#
# ## Three factors
# A box with a volume of at least 6 m³, where the base costs 4 a metre of width or depth and height costs 3 a metre:
# `x * y * z >= 6` is the geometric mean of three, a power cone. A product of three variables is a nonlinear
# expression; the same rule takes it.

# %%
b = hz.Model("box")
w, d, h = b.add_vars(3, lb=0, ub=10, name="side").tolist()
b.add_constraint(w * d * h >= 6)
b.minimize(4 * w + 4 * d + 3 * h)
r = b.solve()
print(r.status.name, f" cost {r.objective:.6f}", [round(r.value(v), 4) for v in (w, d, h)])
print(f"by hand: 3·(4·4·3·6)^(1/3) = {3 * (4 * 4 * 3 * 6) ** (1 / 3):.6f}")

# %% [markdown]
# The factors may be expressions, `(x + 1) * (y + 2) >= 152` for a yard with a margin, and integer variables are
# taken too. A product bounded **above** (`x * y <= 150`) allows a set that is not convex: `solve` refuses it, and
# `solve(nonconvex="local")` gives a local optimum.
#
# ## From Pyomo, with the row's dual
# Products reach Horatio from modelling tools (Pyomo, AMPL, JuMP) through the `.nl` file in the same way. There the
# row's dual comes back too: the cost of one more m², `√(6·4/150) = 0.4`.

# %%
import pyomo.environ as pe

import horatio.pyomo  # noqa: F401  (registers horatio_nl)

p = pe.ConcreteModel()
p.x = pe.Var(bounds=(0, 100))
p.y = pe.Var(bounds=(0, 100))
p.area = pe.Constraint(expr=p.x * p.y >= 150)
p.cost = pe.Objective(expr=2 * 3 * p.x + 2 * 2 * p.y)
p.dual = pe.Suffix(direction=pe.Suffix.IMPORT)

res = pe.SolverFactory("horatio_nl").solve(p)
print(res.solver.termination_condition, f" cost {pe.value(p.cost):.6f}")
print(f"cost of one more m²: {p.dual[p.area]:.6f}")
