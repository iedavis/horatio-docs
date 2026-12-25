# title: Pyomo in the same process
# summary: Solve Pyomo models inside the script, with no command started, and re-solve one after changing it in place.
# type: LP, MILP
# shows: import horatio.pyomo, SolverFactory("horatio_direct"), "horatio_persistent", results.problem bounds

# %% [markdown]
# `SolverFactory("horatio")` starts the `horatio` command for every solve. A script that solves many small models,
# or one model many times, can instead `import horatio.pyomo`, which registers three solvers that run in the
# script's own process:
#
# - `horatio_nl`: the model written as an `.nl` file and read in this process; it takes everything the command takes;
# - `horatio_direct`: the model built as a `horatio.Model` from Pyomo's expressions, with no file (linear and
#   quadratic objectives, linear and convex quadratic constraints, integers, SOS sets);
# - `horatio_persistent`: as `horatio_direct`, kept between solves and changed in place.

# %%
import pyomo.environ as pe

import horatio.pyomo  # noqa: F401  (registers horatio_nl, horatio_direct and horatio_persistent)

products = ["chairs", "tables", "desks"]
profit = {"chairs": 45.0, "tables": 80.0, "desks": 150.0}
hours = {"chairs": 2.0, "tables": 4.0, "desks": 6.0}
wood = {"chairs": 3.0, "tables": 6.0, "desks": 7.0}

m = pe.ConcreteModel()
m.make = pe.Var(products, within=pe.NonNegativeReals)
m.labour = pe.Constraint(expr=sum(hours[p] * m.make[p] for p in products) <= 400)
m.timber = pe.Constraint(expr=sum(wood[p] * m.make[p] for p in products) <= 600)
m.profit = pe.Objective(expr=sum(profit[p] * m.make[p] for p in products), sense=pe.maximize)
m.dual = pe.Suffix(direction=pe.Suffix.IMPORT)

res = pe.SolverFactory("horatio_direct").solve(m)
print(res.solver.termination_condition, " profit", round(pe.value(m.profit), 4))
print("make", {p: round(pe.value(m.make[p]), 4) for p in products})
print("value of one more hour", round(m.dual[m.labour], 4), " of one more unit of timber", round(m.dual[m.timber], 4))
print("bounds", res.problem.lower_bound, res.problem.upper_bound)

# %% [markdown]
# The answer's objective and the solve's bound are in `res.problem` (for a maximization the bound is the upper one).
#
# ## Changing the model in place
# `horatio_persistent` builds the model once, with `set_instance`. Pyomo's persistent interface then sends each
# change (here a limit on desks, added and taken away again) and each solve starts from the model as it stands.

# %%
opt = pe.SolverFactory("horatio_persistent")
opt.set_instance(m)
opt.solve(m)

for limit in [40, 20, 10]:
    m.desk_limit = pe.Constraint(expr=m.make["desks"] <= limit)
    opt.add_constraint(m.desk_limit)
    opt.solve(m)
    print(f"at most {limit} desks: profit {pe.value(m.profit):.4f}",
          {p: round(pe.value(m.make[p]), 4) for p in products})
    opt.remove_constraint(m.desk_limit)
    m.del_component(m.desk_limit)

# %% [markdown]
# ## Whole numbers
# Made integer, the same model is a mixed-integer one. Settings go through `opt.options`; `warmstart=True` passes
# the variables' current values as a start for the search.

# %%
for p in products:
    m.make[p].domain = pe.NonNegativeIntegers
    m.make[p].value = round(pe.value(m.make[p]))
opt.set_instance(m)
opt.options["mip_gap"] = 0.0
res = opt.solve(m, warmstart=True)
print(res.solver.termination_condition, " profit", pe.value(m.profit), {p: round(pe.value(m.make[p])) for p in products})

# %% [markdown]
# Tools that solve Pyomo models many times, such as mpi-sppy's progressive hedging, take these names as their solver
# name once `import horatio.pyomo` has run.
