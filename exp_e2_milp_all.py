"""Certified MILP references for all five fixed-mode JIT test sets.

Extends the earlier small-instance study (3x3, 6x4) to 10x5, 15x8 and 20x10,
and regenerates the small-size files with per-instance objectives and DCA
values so that zero-optimum instances (percentage gap undefined) are reported
explicitly instead of being dropped.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from core import make_instance, dca
from expcommon import setup_round
from milp_reference import solve_jit_milp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")

SIZES = [(3, 3), (6, 4), (10, 5), (15, 8), (20, 10)]
TIME_LIMIT = {(3, 3): 60.0, (6, 4): 60.0, (10, 5): 120.0,
              (15, 8): 180.0, (20, 10): 240.0}

for J, M in SIZES:
    tag = f"{J}x{M}"
    e2 = json.load(open(os.path.join(OUT, f"e2_{tag}.json")))
    rule = e2["rule"]
    statuses, objs, times, dca_best, dca0, dcals = [], [], [], [], [], []
    exact_flags, gaps = [], []
    for i in range(40):
        inst = make_instance(J, M, seed=2000 + i)
        Z, u_ls, yprev, mprev, mode = setup_round(inst, rule)
        t0 = time.perf_counter()
        r = solve_jit_milp(inst, mode, yprev, mprev, Z,
                           time_limit=TIME_LIMIT[(J, M)], mip_rel_gap=0.0)
        times.append(time.perf_counter() - t0)
        statuses.append(r["status"])
        objs.append(r["fun"])
        r0 = dca(inst, mode, np.zeros(J), yprev, mprev, Z)
        rl = dca(inst, mode, u_ls, yprev, mprev, Z)
        f0, fl = float(r0["F"]), float(rl["F"])
        dca0.append(f0)
        dcals.append(fl)
        best = min(f0, fl)
        dca_best.append(best)
        opt = r["fun"]
        if r["status"] == 0 and opt is not None:
            exact_flags.append(bool(abs(best - opt) <= 1e-6 * max(1.0, opt)))
            gaps.append(100.0 * (best - opt) / opt if opt > 1e-9 else None)
        else:
            exact_flags.append(None)
            gaps.append(None)
        print(f"{tag} {i+1:02d}/40 status={r['status']} opt={opt} dca={best:.4f} "
              f"t={times[-1]:.2f}s", flush=True)
    gaps_valid = [g for g in gaps if g is not None]
    out = {
        "size": tag, "rule": rule, "n": 40,
        "time_limit_s": TIME_LIMIT[(J, M)],
        "status": statuses, "objective": objs, "dca_best": dca_best,
        "dca_zero_start": dca0, "dca_latest_start": dcals,
        "dca_exact_flag": exact_flags,
        "gap_percent_on_certified": gaps,
        "n_zero_optimum": int(sum(1 for o in objs if o is not None and o <= 1e-9)),
        "certified_count": int(sum(1 for s in statuses if s == 0)),
        "mean_time_s": float(np.mean(times)),
        "max_time_s": float(np.max(times)),
        "dca_exact_count": int(sum(1 for f in exact_flags if f)),
        "summary_gap": {
            "n": len(gaps_valid),
            "mean": float(np.mean(gaps_valid)) if gaps_valid else None,
            "median": float(np.median(gaps_valid)) if gaps_valid else None,
            "q90": float(np.quantile(gaps_valid, 0.9)) if gaps_valid else None,
            "worst": float(np.max(gaps_valid)) if gaps_valid else None,
            "over5pct": float(np.mean([g > 5 for g in gaps_valid])) if gaps_valid else None,
        },
    }
    with open(os.path.join(OUT, f"milp_{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"SUMMARY {tag}: certified={out['certified_count']}/40 "
          f"exactDCA={out['dca_exact_count']}/40 meant={out['mean_time_s']:.3f}s "
          f"gap={out['summary_gap']}", flush=True)
