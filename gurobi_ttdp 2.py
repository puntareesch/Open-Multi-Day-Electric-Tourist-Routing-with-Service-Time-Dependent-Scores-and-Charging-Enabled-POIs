import os
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

DATA_FILE = "data.xlsx"
LOG_FILE = "gurobi.log"
REPORT_FILE = "gurobi_solution.txt"
# 6 ชั่วโมง
TIME_LIMIT = 21600

# ความจุแบตเตอรี่
Q = 50.0
# เวลาเดินทางสูงสุดต่อวัน (นาที)
TMAX = 540.0
QL = 0.2 * Q
QU = 0.8 * Q


# อ่านข้อมูล (ใช้เลข node ตาม Excel)
par = pd.read_excel(DATA_FILE, sheet_name="Params")
par["node"] = par["node"].astype(int)
par = par.sort_values("node")
N = par["node"].tolist()
node_type = dict(zip(N, par["node type"]))
b = dict(zip(N, par["b"]))
smax = dict(zip(N, par["dmax"]))
beta1 = dict(zip(N, par["P1"]))
beta2 = dict(zip(N, par["P2"]))
E = dict(zip(N, par["E"]))
L = dict(zip(N, par["L"]))
g = dict(zip(N, par["g"]))


def read_matrix(sheet):
    df = pd.read_excel(DATA_FILE, sheet_name=sheet, index_col=0)
    mat = {}
    for i in df.index:
        for j in df.columns:
            mat[int(i), int(j)] = float(df.loc[i, j])
    return mat


dist = read_matrix("Distance")
ttime = read_matrix("Travel_time")
hc = read_matrix("h")  # พลังงานที่ใช้ต่อกิโลเมตร

DEPOT = [i for i in N if node_type[i] == "Depot"]
POI = [i for i in N if node_type[i] == "POI"]
POIDC = [i for i in N if node_type[i] == "POIDC"]
STATION = [i for i in N if node_type[i] == "Station"]
HOTEL = [i for i in N if node_type[i] == "Hotel"]
V = POI + POIDC  # สถานที่ท่องเที่ยว
VS = POI + POIDC + STATION  # V ∪ S
CS = POIDC + STATION  # โหนดที่ชาร์จได้ (S ∪ C)

# วันแรกออกจาก depot วันต่อไปออกจากโรงแรมของคืนก่อน
K = list(range(1, len(HOTEL) + 1))
o = {k: (DEPOT[0] if k == 1 else HOTEL[k - 2]) for k in K}
h = {k: HOTEL[k - 1] for k in K}

# แยกโหนดตามรูปฟังก์ชันความพึงพอใจ
V_CV = [i for i in V if beta1[i] >= beta2[i]]  # concave
V_NC = [i for i in V if beta1[i] < beta2[i]]  # non-concave
print("days =", len(K), "| concave =", V_CV, "| non-concave =", V_NC)


# A_k: ตัด arc ที่ใช้ไม่ได้แน่นอนออก
# (ไม่มีถนน, แบตไม่พอวิ่ง, ไปไม่ทัน time window)
N_k = {k: VS + [o[k], h[k]] for k in K}


def arc_ok(i, j, k):
    if i == j or j == o[k] or i == h[k]:
        return False
    if i not in N_k[k] or j not in N_k[k]:
        return False
    if ttime[i, j] >= 9999 or dist[i, j] >= 9999:
        return False
    if hc[i, j] * dist[i, j] > Q - QL:
        return False
    e_i = E[i] if i in V else 0
    l_j = L[j] if j in V else TMAX
    if e_i + ttime[i, j] > l_j:
        return False
    return True


ARCS = gp.tuplelist(
    [(i, j, k) for k in K for i in N_k[k] for j in N_k[k] if arc_ok(i, j, k)]
)
NODES = [(i, k) for k in K for i in N_k[k]]
DEP = [(i, k) for k in K for i in [o[k]] + CS]  # โหนดที่มี SoC ตอนออก (v)
SC = [(i, k) for k in K for i in CS]


# ค่า M ของแต่ละ arc ใช้ค่าที่น้อยที่สุดเท่าที่เป็นไปได้
# เวลา: เวลาเริ่มที่ i ช้าสุด + เวลาที่อยู่ที่ i นานสุด + t_ij - เวลาเริ่มที่ j เร็วสุด
# แบต: u_j <= Q และ SoC ตอนออกจาก i >= QL
def latest(i, k):
    if i == o[k]:
        return 0.0
    if i in V:
        return min(L[i], TMAX)
    return TMAX


def max_stay(i):
    if i in V:
        return smax[i]
    if i in STATION:
        return g[i] * (QU - QL)
    return 0.0


M_T = {}
M_E = {}
for i, j, k in ARCS:
    e_j = E[j] if j in V else 0.0
    M_T[i, j, k] = max(0.0, latest(i, k) + max_stay(i) + ttime[i, j] - e_j)
    M_E[i, j, k] = Q - QL + hc[i, j] * dist[i, j]


# ตัวแปรตัดสินใจ
m = gp.Model("TTDP")
m.Params.TimeLimit = TIME_LIMIT
m.Params.MIPGap = 0
m.Params.LogFile = LOG_FILE

x = m.addVars(ARCS, vtype=GRB.BINARY, name="x")
y = m.addVars(VS, K, vtype=GRB.BINARY, name="y")
a = m.addVars(NODES, lb=0, ub=TMAX, name="a")
u = m.addVars(NODES, lb=0, ub=Q, name="u")  # SoC ตอนถึง
v = m.addVars(DEP, lb=0, ub=Q, name="v")  # SoC ตอนออก
s = m.addVars(V, K, lb=0, name="s")  # service time
z = m.addVars(V, K, lb=0, name="z")  # ความพึงพอใจ
lam = m.addVars(V_NC, K, [1, 2, 3], lb=0, ub=1, name="lam")
f1 = m.addVars(V_NC, K, vtype=GRB.BINARY, name="f1")
f2 = m.addVars(V_NC, K, vtype=GRB.BINARY, name="f2")
w = m.addVars(SC, vtype=GRB.BINARY, name="w")  # 1 = ผ่านโดยไม่ชาร์จ

# (1)
m.setObjective(gp.quicksum(z[i, k] for i in V for k in K), GRB.MAXIMIZE)


# (i) เส้นทาง
for k in K:
    m.addConstr(x.sum(o[k], "*", k) == 1, name=f"c2_{k}")  # (2)
for k in K:
    m.addConstr(x.sum("*", h[k], k) == 1, name=f"c3_{k}")  # (3)
for i in VS:
    m.addConstr(y.sum(i, "*") <= 1, name=f"c4_{i}")  # (4)
for k in K:
    for i in VS:
        m.addConstr(x.sum("*", i, k) == y[i, k], name=f"c5_{i}_{k}")  # (5)
        m.addConstr(x.sum(i, "*", k) == y[i, k], name=f"c6_{i}_{k}")  # (6)


# (ii) เวลา
for k in K:
    m.addConstr(a[o[k], k] == 0, name=f"c7_{k}")  # (7)

for i, j, k in ARCS:
    big_m = M_T[i, j, k] * (1 - x[i, j, k])
    if i in STATION:  # (9)
        charge_time = g[i] * (v[i, k] - u[i, k])
        m.addConstr(
            a[j, k] >= a[i, k] + ttime[i, j] + charge_time - big_m,
            name=f"c9_{i}_{j}_{k}",
        )
    elif i in V:  # (8)
        m.addConstr(
            a[j, k] >= a[i, k] + ttime[i, j] + s[i, k] - big_m, name=f"c8_{i}_{j}_{k}"
        )
    else:  # (8) ที่ origin
        m.addConstr(a[j, k] >= a[i, k] + ttime[i, j] - big_m, name=f"c8_{i}_{j}_{k}")

for k in K:
    for i in V:
        m.addConstr(a[i, k] >= E[i], name=f"c10a_{i}_{k}")  # (10)
        m.addConstr(a[i, k] <= L[i], name=f"c10b_{i}_{k}")
for k in K:
    m.addConstr(a[h[k], k] <= TMAX, name=f"c11_{k}")  # (11)


# (iii) แบตเตอรี่และการชาร์จ
# (12)-(13) ออกจาก POI ใช้ u, (14)-(15) ออกจาก origin/สถานี/POIDC ใช้ v
for i, j, k in ARCS:
    if i in POI:
        soc = u[i, k]
    else:
        soc = v[i, k]
    use = hc[i, j] * dist[i, j]
    big_m = M_E[i, j, k] * (1 - x[i, j, k])
    m.addConstr(u[j, k] <= soc - use + big_m, name=f"c12_{i}_{j}_{k}")
    m.addConstr(u[j, k] >= soc - use - big_m, name=f"c13_{i}_{j}_{k}")

for k in K:
    m.addConstr(v[o[k], k] == Q, name=f"c16_{k}")  # (16)
for k in K:
    for i in CS:
        m.addConstr(v[i, k] >= u[i, k], name=f"c17_{i}_{k}")  # (17)
        m.addConstr(v[i, k] >= QL, name=f"c18a_{i}_{k}")  # (18)
        m.addConstr(v[i, k] <= QU + (Q - QU) * w[i, k], name=f"c18b_{i}_{k}")
        m.addConstr(v[i, k] <= u[i, k] + Q * (1 - w[i, k]), name=f"c19_{i}_{k}")  # (19)
        m.addConstr(w[i, k] <= y[i, k], name=f"c21_{i}_{k}")  # (21)
for i, k in NODES:
    m.addConstr(u[i, k] >= QL, name=f"c20_{i}_{k}")  # (20)


# (iv) service time และความพึงพอใจ
# concave: ใช้อสมการ 2 เส้น (22)-(25)
for k in K:
    for i in V_CV:
        z_max = max(beta1[i] * b[i], beta1[i] * b[i] + beta2[i] * (smax[i] - b[i]))
        m.addConstr(s[i, k] <= smax[i] * y[i, k], name=f"c22_{i}_{k}")
        m.addConstr(z[i, k] <= beta1[i] * s[i, k], name=f"c23_{i}_{k}")
        m.addConstr(
            z[i, k] <= beta1[i] * b[i] + beta2[i] * (s[i, k] - b[i]),
            name=f"c24_{i}_{k}",
        )
        m.addConstr(z[i, k] <= z_max * y[i, k], name=f"c25_{i}_{k}")

# non-concave: lambda กับตัวแปรเลือกช่วง (26)-(31), จุด P0 = (0,0) ไม่มี lambda
for k in K:
    for i in V_NC:
        z_b = beta1[i] * b[i]
        z_end = beta1[i] * b[i] + beta2[i] * (smax[i] - b[i])
        m.addConstr(f1[i, k] + f2[i, k] == y[i, k], name=f"c26_{i}_{k}")
        m.addConstr(lam[i, k, 1] <= f1[i, k], name=f"c27_{i}_{k}")
        m.addConstr(lam[i, k, 2] + lam[i, k, 3] == f2[i, k], name=f"c28_{i}_{k}")
        m.addConstr(lam.sum(i, k, "*") <= y[i, k], name=f"c29_{i}_{k}")
        m.addConstr(
            s[i, k]
            == b[i] * lam[i, k, 1] + b[i] * lam[i, k, 2] + smax[i] * lam[i, k, 3],
            name=f"c30_{i}_{k}",
        )
        m.addConstr(
            z[i, k] == z_b * lam[i, k, 1] + z_b * lam[i, k, 2] + z_end * lam[i, k, 3],
            name=f"c31_{i}_{k}",
        )

for k in K:
    for i in POIDC:
        m.addConstr(s[i, k] >= g[i] * (v[i, k] - u[i, k]), name=f"c32_{i}_{k}")  # (32)
    for i in V:
        m.addConstr(s[i, k] <= smax[i], name=f"c33_{i}_{k}")  # (33)


m.update()
print(f"variables = {m.NumVars} (binary {m.NumBinVars}) | constraints = {m.NumConstrs}")
m.optimize()


# แสดงผลและบันทึกเส้นทาง
report = []
report.append(f"Status       : {m.Status} (2 = optimal, 9 = time limit)")
report.append(f"CPU time (s) : {m.Runtime:.2f}")
if m.SolCount > 0:
    report.append(f"Objective    : {m.ObjVal:.4f}")
    report.append(f"Best bound   : {m.ObjBound:.4f}")
    report.append(f"MIP gap (%)  : {m.MIPGap * 100:.2f}")
    for k in K:
        # เดินตาม x = 1 จาก origin ไปถึงโรงแรม
        route = [o[k]]
        cur = o[k]
        while cur != h[k]:
            for i, j, kk in ARCS.select(cur, "*", k):
                if x[i, j, kk].X > 0.5:
                    cur = j
            route.append(cur)
        report.append("")
        report.append(f"Day {k}: " + " -> ".join(str(i) for i in route))
        report.append(
            f"{'Node':>5} {'Type':>8} {'Start':>8} {'Service':>8} {'Satisf.':>8} "
            f"{'SoC_in':>7} {'SoC_out':>7}"
        )
        for i in route:
            serv = s[i, k].X if i in V else 0.0
            sat = z[i, k].X if i in V else 0.0
            soc_out = v[i, k].X if (i, k) in v else u[i, k].X
            report.append(
                f"{i:>5} {node_type[i]:>8} {a[i, k].X:8.2f} {serv:8.2f} {sat:8.4f} "
                f"{u[i, k].X:7.2f} {soc_out:7.2f}"
            )
else:
    report.append("No feasible solution found.")

print("\n".join(report))
with open(REPORT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("saved:", REPORT_FILE, "and", LOG_FILE)
