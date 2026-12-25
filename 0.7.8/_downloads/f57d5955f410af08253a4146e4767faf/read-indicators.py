# title: Reading indicator constraints from a file
# summary: Read a model whose rows hold only when a binary is on, from MPS (INDICATORS) and from LP (->).
# type: MILP
# shows: Model.read, the MPS INDICATORS section, the LP format's implication rows

# %% [markdown]
# A small plan: make at most two of three products, with a row on each product that holds only when its binary is
# on. In MPS the rows are listed as usual, and an `INDICATORS` section says which binary switches each one, and at
# which value.

# %%
import horatio as hz

with open("plan.mps", "w") as f:
    f.write("""NAME plan
OBJSENSE
    MAX
ROWS
 N  profit
 L  pick2
 L  capA
 L  capB
 L  capC
COLUMNS
    MARKER  'MARKER'  'INTORG'
    zA  pick2  1
    zB  pick2  1
    zC  pick2  1
    MARKER  'MARKER'  'INTEND'
    a  profit  5  capA  1
    b  profit  4  capB  1
    c  profit  6  capC  1
RHS
    rhs  pick2  2
BOUNDS
 UP bnd  zA  1
 UP bnd  zB  1
 UP bnd  zC  1
 UP bnd  a  4
 UP bnd  b  4
 UP bnd  c  4
INDICATORS
 IF capA  zA  0
 IF capB  zB  0
 IF capC  zC  0
ENDATA
""")

# %% [markdown]
# `IF capA zA 0` means: where `zA` is 0, the row `capA` (here `a <= 0`) holds. `Model.read` keeps them as
# indicator constraints, so the model can be changed and solved again.

# %%
m = hz.Model.read("plan.mps")
r = m.solve()
print(r.status.name, " objective", r.objective)
for name in ["zA", "zB", "zC", "a", "b", "c"]:
    print(f"  {name} = {r.value(m.var(name)):g}")

# %% [markdown]
# ## The LP format
# There, an implication row says the same thing: `cA: zA = 0 -> a <= 0`.

# %%
with open("plan.lp", "w") as f:
    f.write("""Maximize
 profit: 5 a + 4 b + 6 c
Subject To
 pick2: zA + zB + zC <= 2
 cA: zA = 0 -> a <= 0
 cB: zB = 0 -> b <= 0
 cC: zC = 0 -> c <= 0
Bounds
 a <= 4
 b <= 4
 c <= 4
Binary
 zA zB zC
End
""")

m = hz.Model.read("plan.lp")
r = m.solve()
print(r.status.name, " objective", r.objective)

# %% [markdown]
# `horatio.read` reads both files too, and `Model.write` writes a model's indicators back in either format.

# %%
r = hz.read("plan.mps").solve()
print(r["status"], " objective", r["objective"])
m.write("plan_again.mps")
print(hz.Model.read("plan_again.mps").solve().objective)
