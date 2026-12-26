# title: A transportation LP from Pyomo, with duals
# summary: Solve a Pyomo model with SolverFactory("horatio") and read the duals and reduced costs back.
# type: LP
# shows: SolverFactory("horatio"), the dual and rc suffixes

# %% [markdown]
# Installing Horatio installs a `horatio` command that works as an AMPL solver. Pyomo writes the model as an `.nl`
# file, runs the command and reads the answer back, so `SolverFactory("horatio")` needs no plug-in.
#
# Two plants ship cases to three markets at the least cost.

# %%
import pyomo.environ as pe

plants = {"Seattle": 350, "San Diego": 600}
markets = {"New York": 325, "Chicago": 300, "Topeka": 275}
cost = {
    ("Seattle", "New York"): 0.225, ("Seattle", "Chicago"): 0.153, ("Seattle", "Topeka"): 0.162,
    ("San Diego", "New York"): 0.225, ("San Diego", "Chicago"): 0.162, ("San Diego", "Topeka"): 0.126,
}

m = pe.ConcreteModel()
m.x = pe.Var(list(cost), within=pe.NonNegativeReals)
m.supply = pe.Constraint(plants, rule=lambda m, i: sum(m.x[i, j] for j in markets) <= plants[i])
m.demand = pe.Constraint(markets, rule=lambda m, j: sum(m.x[i, j] for i in plants) >= markets[j])
m.cost = pe.Objective(expr=sum(cost[k] * m.x[k] for k in cost))

# %% [markdown]
# Declare Pyomo's `dual` and `rc` suffixes before solving to get the duals of the rows and the reduced costs of the
# variables.

# %%
m.dual = pe.Suffix(direction=pe.Suffix.IMPORT)
m.rc = pe.Suffix(direction=pe.Suffix.IMPORT)

res = pe.SolverFactory("horatio").solve(m)
print("termination", res.solver.termination_condition, " cost", round(pe.value(m.cost), 6))
for k in cost:
    if pe.value(m.x[k]) > 1e-9:
        print(f"  ship {pe.value(m.x[k]):6.1f}  {k[0]:>9} -> {k[1]}")

# %% [markdown]
# A row's dual is the change in cost per unit change of its limit: one more case demanded in Chicago costs 0.153.
# The reduced cost of an unused route is how much cheaper it would have to be before it is used.

# %%
for c in [*(m.supply[i] for i in plants), *(m.demand[j] for j in markets)]:
    print(f"{c.name:18} dual {m.dual[c]: .4f}")
for k in cost:
    if pe.value(m.x[k]) <= 1e-9:
        print(f"{k[0]} -> {k[1]}: reduced cost {m.rc[m.x[k]]:.4f}")
