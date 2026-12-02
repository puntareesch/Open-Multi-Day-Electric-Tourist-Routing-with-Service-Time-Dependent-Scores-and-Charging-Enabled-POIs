import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_FILE = "data.xlsx"
OUT_FILE = "PSO_result.xlsx"
N_RUNS = 1  # จำนวนรอบที่รันซ้ำ ใช้ seed = 1, 2, ..., N_RUNS

# ความจุแบตเตอรี่
Q = 50.0
TMAX = 540.0
# เวลาเดินทางสูงสุดต่อวัน (นาที)
QL = 0.2 * Q
QU = 0.8 * Q

# พารามิเตอร์ PSO (Table 4)
POP_SIZE = 1000
MAX_ITER = 1000
W = 0.72
CP = 1.49
CG = 1.49
SUB_RATIO = 0.2  # สัดส่วน particle ที่ใช้ sub-breakpoint decoder

EPS = 1e-9


# อ่านข้อมูล (index ใน python เริ่มที่ 0 คือ node 1 ใน Excel)
par = pd.read_excel(DATA_FILE, sheet_name="Params").sort_values("node")
n_node = len(par)
node_type = par["node type"].tolist()
b = par["b"].to_numpy(dtype=float)
smax = par["dmax"].to_numpy(dtype=float)
beta1 = par["P1"].to_numpy(dtype=float)
beta2 = par["P2"].to_numpy(dtype=float)
E = par["E"].to_numpy(dtype=float)
L = par["L"].to_numpy(dtype=float)
g = par["g"].to_numpy(dtype=float)


def read_matrix(sheet):
    df = pd.read_excel(DATA_FILE, sheet_name=sheet, index_col=0)
    return df.to_numpy(dtype=float)


dist = read_matrix("Distance")
ttime = read_matrix("Travel_time")
energy = dist * read_matrix("h")
energy[dist >= 9999] = 9999.0
depot = node_type.index("Depot")
hotels = [i for i in range(n_node) if node_type[i] == "Hotel"]
chargers = [i for i in range(n_node) if node_type[i] in ("POIDC", "Station")]
cand = np.array(
    [i for i in range(n_node) if node_type[i] in ("POI", "POIDC", "Station")]
)
n_day = len(hotels)
# วันแรกออกจาก depot วันต่อไปออกจากโรงแรมของคืนก่อน
day_start = [depot] + hotels[:-1]
day_end = hotels
print("candidate nodes =", len(cand), "| days =", n_day)


# need[i] = 0.2Q + e_ih คือแบตขั้นต่ำที่โหนด i ที่ยังกลับโรงแรมได้
# e_ih = กลับโรงแรมตรง ๆ หรือไปจุดชาร์จที่ชาร์จถึง 0.8Q แล้วกลับได้ (เลือกที่ใช้พลังงานน้อยสุด)
def safe_return_need(hotel):
    need = QL + energy[:, hotel]
    need[hotel] = QL
    changed = True
    while changed:
        changed = False
        for c in chargers:
            if need[c] > QU + EPS:
                continue
            for i in range(n_node):
                if QL + energy[i, c] < need[i]:
                    need[i] = QL + energy[i, c]
                    changed = True
    return need


need_table = [safe_return_need(h) for h in day_end]


def satisfaction(i, s):
    if s <= b[i]:
        return beta1[i] * s
    return beta1[i] * b[i] + beta2[i] * (s - b[i])


# เวลาถึงและเวลาเริ่มบริการของแต่ละโหนดในเส้นทาง
def schedule(route, svc, chg):
    m = len(route)
    arr = [0.0] * m
    start = [0.0] * m
    dep = 0.0
    for j in range(1, m):
        c = route[j]
        arr[j] = dep + ttime[route[j - 1], c]
        if j == m - 1:
            break
        if node_type[c] == "Station":
            start[j] = arr[j]
            dep = arr[j] + g[c] * chg[j]
        else:
            start[j] = max(arr[j], E[c])
            dep = start[j] + svc[j]
    return arr, start


# Algorithm 5: smart-fill ขยาย service time ทีละโหนด เลือกที่ได้คะแนนต่อนาทีมากที่สุด
# ไม่เปลี่ยนลำดับเส้นทางและปริมาณการชาร์จ
def smart_fill(route, svc, chg, sub_mode):
    m = len(route)
    while True:
        arr, start = schedule(route, svc, chg)

        # slack[j] = โหนด j มาถึงช้าลงได้กี่นาที โดยไม่ผิด time window และ Tmax
        slack = [0.0] * m
        slack[m - 1] = TMAX - arr[m - 1]
        for j in range(m - 2, 0, -1):
            c = route[j]
            if node_type[c] == "Station":
                slack[j] = slack[j + 1]
            else:
                slack[j] = (start[j] - arr[j]) + min(L[c] - start[j], slack[j + 1])

        best_rate = 0.0
        best_j = -1
        best_add = 0.0
        for j in range(1, m - 1):
            c = route[j]
            room = slack[j + 1]
            if node_type[c] == "Station" or room <= EPS or svc[j] >= smax[c] - EPS:
                continue
            # sub-breakpoint ขยายไปถึง b หรือ smax / breakpoint ขยายช่วงที่สองเมื่อ beta2 > 0
            targets = []
            if sub_mode and svc[j] < b[c] - EPS:
                targets.append(b[c])
            if sub_mode or (svc[j] >= b[c] - EPS and beta2[c] > 0):
                targets.append(smax[c])
            z_now = satisfaction(c, svc[j])
            for target in targets:
                add = min(target - svc[j], room)
                if add <= EPS:
                    continue
                gain = satisfaction(c, svc[j] + add) - z_now
                if gain > EPS and gain / add > best_rate:
                    best_rate = gain / add
                    best_j = j
                    best_add = add
        if best_j < 0:
            break
        svc[best_j] += best_add


# Algorithm 2: ถอดรหัสลำดับโหนดเป็นเส้นทางหลายวัน
# โหนดที่ถูกปฏิเสธยังอยู่ใน order ให้ลองใหม่ในวันถัดไปตามลำดับ random key เดิม
# ถ้าปิดวันกลับโรงแรมไม่ได้ ให้คะแนน = -inf (infeasible)
def decode(order, u_svc, sub_mode):
    used = [False] * len(order)
    total = 0.0
    routes = []
    for k in range(n_day):
        h = day_end[k]
        need = need_table[k]
        cur = day_start[k]
        t_now = 0.0
        soc = Q
        route = [cur]
        svc = [0.0]
        chg = [0.0]

        for p in range(len(order)):
            c = order[p]
            if used[p] or ttime[cur, c] >= 9999:
                continue
            # ตรวจ time window, Tmax และแบตตอนไปถึง
            arr = t_now + ttime[cur, c]
            soc_arr = soc - energy[cur, c]
            if soc_arr < QL - EPS:
                continue
            if node_type[c] == "Station":
                start = arr
            else:
                start = max(arr, E[c])
                if start > L[c] + EPS:
                    continue
            t_rem = TMAX - start - ttime[c, h]
            if t_rem < -EPS:
                continue

            s = 0.0
            ch = 0.0
            if node_type[c] == "Station":
                # Algorithm 4: R = max(0, 0.2Q + e_ih - u), C = min(R, T_chg/g, 0.8Q - u)
                req = QL + energy[c, h] - soc_arr
                if req > 0:
                    ch = max(0.0, min(req, t_rem / g[c], QU - soc_arr))
                dep = start + g[c] * ch
            else:
                # Algorithm 3: s = b หรือ U(0,1)*b ไม่เกินเวลาที่เหลือ
                if sub_mode:
                    s = u_svc[c] * b[c]
                else:
                    s = b[c]
                s = max(0.0, min(s, t_rem))
                if node_type[c] == "POIDC" and soc_arr < QU:
                    # ถ้า u + s/g < 0.2Q + e_ih ให้อยู่นานขึ้นพอชาร์จส่วนที่ขาด (ไม่เกิน smax)
                    # ถ้า need เกิน 0.8Q ชาร์จยังไงก็ไม่พอ ไม่ต้องขยาย
                    if soc_arr + s / g[c] < need[c] and need[c] <= QU + EPS:
                        s = min(
                            max(s, g[c] * (need[c] - soc_arr)), smax[c], max(t_rem, 0.0)
                        )
                    ch = min(s / g[c], QU - soc_arr)
                dep = start + s

            # safe-return: u + C >= 0.2Q + e_ih
            if soc_arr + ch < need[c] - EPS:
                continue

            route.append(c)
            svc.append(s)
            chg.append(ch)
            used[p] = True
            cur = c
            t_now = dep
            soc = soc_arr + ch

        # ท้ายวัน: ต้องกลับโรงแรมได้ตรง ๆ ทั้งแบตและเวลา
        if soc - energy[cur, h] < QL - EPS or t_now + ttime[cur, h] > TMAX + EPS:
            return float("-inf"), None
        route.append(h)
        svc.append(0.0)
        chg.append(0.0)
        smart_fill(route, svc, chg, sub_mode)

        for j in range(1, len(route) - 1):
            c = route[j]
            if node_type[c] != "Station":
                total += satisfaction(c, svc[j])
        routes.append((route, svc, chg))
    return total, routes


def evaluate(pos, sub_flags, rng):
    u_all = rng.random((POP_SIZE, n_node))
    orders = cand[np.argsort(pos, axis=1)]  # random key น้อยแวะก่อน
    fit = np.zeros(POP_SIZE)
    for i in range(POP_SIZE):
        fit[i] = decode(orders[i], u_all[i], sub_flags[i])[0]
    return fit, orders, u_all


# Algorithm 1: PSO แบบ global best, อัปเดตพร้อมกันทุก particle
def run_pso(seed):
    rng = np.random.default_rng(seed)
    n_dim = len(cand)
    pos = rng.random((POP_SIZE, n_dim))
    vel = np.zeros((POP_SIZE, n_dim))
    # particle ใช้ decoder แบบเดิมตลอดการรัน (20% sub-breakpoint, 80% breakpoint)
    sub_flags = rng.random(POP_SIZE) < SUB_RATIO

    fit, orders, u_all = evaluate(pos, sub_flags, rng)
    n_bad = np.sum(np.isinf(fit))
    pbest_pos = pos.copy()
    pbest_fit = fit.copy()
    ib = np.argmax(fit)
    gbest_pos = pos[ib].copy()
    gbest_fit = fit[ib]
    gbest_sol = (orders[ib], u_all[ib], sub_flags[ib])
    history = [gbest_fit]

    for it in range(MAX_ITER):
        r1 = rng.random((POP_SIZE, n_dim))
        r2 = rng.random((POP_SIZE, n_dim))
        vel = W * vel + CP * r1 * (pbest_pos - pos) + CG * r2 * (gbest_pos - pos)
        pos = pos + vel

        fit, orders, u_all = evaluate(pos, sub_flags, rng)
        n_bad += np.sum(np.isinf(fit))
        better = fit > pbest_fit
        pbest_pos[better] = pos[better]
        pbest_fit[better] = fit[better]
        ib = np.argmax(fit)
        if fit[ib] > gbest_fit:
            gbest_pos = pos[ib].copy()
            gbest_fit = fit[ib]
            gbest_sol = (orders[ib], u_all[ib], sub_flags[ib])
        history.append(gbest_fit)

    bad_pct = 100 * n_bad / (POP_SIZE * (MAX_ITER + 1))
    return gbest_fit, history, gbest_sol, bad_pct


# ตารางเส้นทาง ใช้เลข node เดียวกับใน Excel
def route_table(routes):
    rows = []
    for k in range(len(routes)):
        route, svc, chg = routes[k]
        arr, start = schedule(route, svc, chg)
        soc = Q
        for j in range(len(route)):
            c = route[j]
            if j == 0:
                soc_arr = soc
            else:
                soc_arr = soc - energy[route[j - 1], c]
            soc = soc_arr + chg[j]
            z = 0.0
            st = arr[j]
            if 0 < j < len(route) - 1:
                st = start[j]
                if node_type[c] != "Station":
                    z = satisfaction(c, svc[j])
            rows.append(
                [
                    k + 1,
                    c + 1,
                    node_type[c],
                    round(arr[j], 2),
                    round(st, 2),
                    round(svc[j], 2),
                    round(chg[j], 2),
                    round(soc_arr, 2),
                    round(soc, 2),
                    round(z, 4),
                ]
            )
    cols = [
        "Day",
        "Node",
        "Type",
        "Arrival",
        "Start",
        "Service",
        "Charge",
        "SoC_arrival",
        "SoC_departure",
        "Satisfaction",
    ]
    return pd.DataFrame(rows, columns=cols)


# รัน PSO ตามจำนวนรอบ
run_rows = []
best = None
for run in range(1, N_RUNS + 1):
    t0 = time.perf_counter()
    score, history, sol, bad = run_pso(run)
    cpu = time.perf_counter() - t0
    run_rows.append([run, round(score, 4), round(cpu, 2), round(bad, 2)])
    print(
        f"run {run:2d}  objective = {score:.4f}  infeasible = {bad:.1f}%  "
        f"time = {cpu:.1f} s"
    )
    if best is None or score > best[0]:
        best = (score, history, sol, run)

runs = pd.DataFrame(
    run_rows, columns=["Seed", "Objective", "CPU_time_s", "Infeasible_pct"]
)
sd = runs["Objective"].std() if N_RUNS > 1 else 0.0
print(
    f"\nbest = {runs['Objective'].max():.4f}  mean = {runs['Objective'].mean():.4f}  "
    f"SD = {sd:.4f}  avg time = {runs['CPU_time_s'].mean():.1f} s"
)

score, history, (order, u_svc, sub_mode), best_seed = best
score, routes = decode(order, u_svc, sub_mode)
route_df = route_table(routes)
print(
    "best seed =",
    best_seed,
    "| decoder =",
    "sub-breakpoint" if sub_mode else "breakpoint",
)
print(route_df.to_string(index=False))

summary = pd.DataFrame(
    [
        {
            "Best": runs["Objective"].max(),
            "Mean": round(runs["Objective"].mean(), 4),
            "SD": round(sd, 4),
            "Worst": runs["Objective"].min(),
            "Avg_CPU_s": round(runs["CPU_time_s"].mean(), 2),
            "Infeasible_pct": round(runs["Infeasible_pct"].mean(), 2),
            "Best_seed": best_seed,
        }
    ]
)
conv = pd.DataFrame({"Iteration": range(len(history)), "Gbest": history})
with pd.ExcelWriter(OUT_FILE) as writer:
    summary.to_excel(writer, sheet_name="Summary", index=False)
    runs.to_excel(writer, sheet_name="Runs", index=False)
    route_df.to_excel(writer, sheet_name="Best_route", index=False)
    conv.to_excel(writer, sheet_name="Convergence", index=False)
print("saved:", OUT_FILE)

plt.figure(figsize=(8, 4))
plt.plot(range(1, len(history) + 1), history)
plt.xscale("log")
plt.xlabel("Iteration")
plt.ylabel("Best satisfaction")
plt.title(f"Convergence of the best run (seed {best_seed})")
plt.grid(True, which="both", alpha=0.4)
plt.savefig("PSO_convergence.png", dpi=150, bbox_inches="tight")
print("saved: PSO_convergence.png")
