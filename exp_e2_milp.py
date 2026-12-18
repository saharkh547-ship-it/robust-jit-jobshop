"""Run certified MILP references for the small fixed-mode JIT test sets."""
import json, os, time
import numpy as np
from core import make_instance, dca
from expcommon import setup_round
from milp_reference import solve_jit_milp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)
for J, M in [(3, 3), (6, 4)]:
    src = os.path.join(OUT, f"e2_{J}x{M}.json")
    base = json.load(open(src))
    rule = base["rule"]
    vals, gaps, times, statuses = [], [], [], []
    for i in range(40):
        inst = make_instance(J, M, seed=2000 + i)
        Z, u_ls, yprev, mprev, mode = setup_round(inst, rule)
        t0 = time.perf_counter()
        r = solve_jit_milp(inst, mode, yprev, mprev, Z, time_limit=5.0, mip_rel_gap=0.0)
        times.append(time.perf_counter() - t0)
        statuses.append(r["status"])
        vals.append(r["fun"])
        r0 = dca(inst, mode, np.zeros(J), yprev, mprev, Z)
        rl = dca(inst, mode, u_ls, yprev, mprev, Z)
        dca_best = min(r0["F"], rl["F"])
        if r["success"] and r["fun"] is not None and r["fun"] > 1e-12:
            gaps.append(100.0 * (dca_best - r["fun"]) / r["fun"])
        else:
            gaps.append(None)
        print(f"{J}x{M} {i+1:02d}/40 status={r['status']} fun={r['fun']} t={times[-1]:.3f}s", flush=True)
    valid = [x for x in gaps if x is not None]
    out = {
        "size": f"{J}x{M}", "rule": rule, "n": 40,
        "status": statuses, "objective": vals, "time_s": times,
        "dca_best_gap_percent_on_certified": gaps,
        "certified_count": int(sum(s == 0 for s in statuses)),
        "mean_time_s": float(np.mean(times)),
        "mean_gap_percent": float(np.mean(valid)) if valid else None,
    }
    json.dump(out, open(os.path.join(OUT, f"milp_{J}x{M}.json"), "w"), indent=2)
    print("SUMMARY", J, M, out["certified_count"], out["mean_time_s"], out["mean_gap_percent"], flush=True)
