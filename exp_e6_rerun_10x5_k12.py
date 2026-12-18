"""Rerun of the E6 10x5, kappa=1.2 family with instance-level records.

Pass 1: all 40 instances, 120 s per MILP (the original protocol).  Pass 2: any instance without a proven
optimum is re-solved with a 3600 s limit; if it is still not proven, the dual bound is recorded."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from core import make_instance, dca, subgradient
from expcommon import setup_round
from milp_reference import solve_jit_milp
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "results")
J, M, kap, a, b = 10, 5, 1.2, 1.0, 3.0
e2 = json.load(open(os.path.join(OUT, "e2_10x5.json"))); rule, step_c = e2["rule"], e2["step_c"]
rec = []
for i in range(40):
    inst = make_instance(J, M, seed=2000 + i)
    Z0, _, yp, mp, mode = setup_round(inst, rule); Z = kap * Z0; u_ls = np.clip(Z - inst.P, 0.0, None)
    r0 = dca(inst, mode, np.zeros(J), yp, mp, Z, alpha=a, beta=b); rl = dca(inst, mode, u_ls, yp, mp, Z, alpha=a, beta=b)
    sub = min(subgradient(inst, mode, u0, yp, mp, Z, step_c, iters=2000, alpha=a, beta=b)["best"] for u0 in (np.zeros(J), u_ls))
    t0 = time.perf_counter(); r = solve_jit_milp(inst, mode, yp, mp, Z, alpha=a, beta=b, time_limit=120.0, mip_rel_gap=0.0); t1 = time.perf_counter() - t0
    row = {"i": i, "dca": float(min(r0["F"], rl["F"])), "sub": float(sub), "milp": r["fun"] if r["status"] == 0 else None,
           "status_120": int(r["status"]), "time_120": t1, "incumbent_120": r.get("fun"), "bound_120": r.get("mip_dual_bound")}
    if row["milp"] is None:
        print(f"instance {i} not proven in 120 s (status {r['status']}); re-solving with 3600 s", flush=True)
        t0 = time.perf_counter(); r2 = solve_jit_milp(inst, mode, yp, mp, Z, alpha=a, beta=b, time_limit=3600.0, mip_rel_gap=0.0)
        row.update({"status_3600": int(r2["status"]), "time_3600": time.perf_counter() - t0, "incumbent_3600": r2.get("fun"),
                    "bound_3600": r2.get("mip_dual_bound"), "milp": r2["fun"] if r2["status"] == 0 else None})
    rec.append(row); print(i, row["dca"], row["milp"], f"{t1:.1f}s", flush=True)
json.dump({"size": "10x5", "kappa": kap, "alpha": a, "beta": b, "records": rec}, open(os.path.join(OUT, "e6_rerun_10x5_k12.json"), "w"), indent=2)
print("DONE", flush=True)
