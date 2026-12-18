"""Due-date tightness and earliness/tardiness-weight sensitivity.

Two grids on the E2 instance families (same shops, same fixed FIFO modes):
  * tightness:  Z_kappa = kappa * Z  for kappa in {0.8, 0.9, 1.0, 1.1, 1.2}
    with the base weights (alpha, beta) = (1, 3);
  * weights: (alpha, beta) in {(1,1), (1,3), (1,9), (3,1), (9,1)} at kappa = 1.
Each setting is solved by LP-DCA (two starts), the tuned subgradient baseline
and the exact MILP reference.  The FIFO mode is independent of Z, so all
settings share the same fixed mode per instance.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from core import make_instance, dca, subgradient
from expcommon import setup_round
from milp_reference import solve_jit_milp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")

TIGHTNESS = [0.8, 0.9, 1.0, 1.1, 1.2]
WEIGHTS = [(1.0, 1.0), (1.0, 3.0), (1.0, 9.0), (3.0, 1.0), (9.0, 1.0)]

for J, M in [(6, 4), (10, 5)]:
    tag = f"{J}x{M}"
    e2 = json.load(open(os.path.join(OUT, f"e2_{tag}.json")))
    rule = e2["rule"]
    assert rule == "FIFO", "mode must be independent of due dates for this study"
    step_c = e2["step_c"]
    settings = []
    for kap in TIGHTNESS:
        settings.append({"kind": "tightness", "kappa": kap, "alpha": 1.0, "beta": 3.0})
    for a, b in WEIGHTS:
        if (a, b) == (1.0, 3.0):
            continue
        settings.append({"kind": "weights", "kappa": 1.0, "alpha": a, "beta": b})
    out = {"size": tag, "rule": rule, "step_c": step_c, "settings": []}
    for st in settings:
        kap, a, b = st["kappa"], st["alpha"], st["beta"]
        rows = {"milp": [], "dca": [], "sub": [], "dca_time": [], "milp_time": []}
        for i in range(40):
            inst = make_instance(J, M, seed=2000 + i)
            Z0, u_ls0, yprev, mprev, mode = setup_round(inst, rule)
            Z = kap * Z0
            u_ls = np.clip(Z - inst.P, 0.0, None)
            t0 = time.perf_counter()
            r0 = dca(inst, mode, np.zeros(J), yprev, mprev, Z, alpha=a, beta=b)
            rl = dca(inst, mode, u_ls, yprev, mprev, Z, alpha=a, beta=b)
            rows["dca_time"].append(time.perf_counter() - t0)
            best = min(r0["F"], rl["F"])
            rows["dca"].append(best)
            vb = np.inf
            for u0 in (np.zeros(J), u_ls):
                rs = subgradient(inst, mode, u0, yprev, mprev, Z, step_c,
                                 iters=2000, alpha=a, beta=b)
                vb = min(vb, rs["best"])
            rows["sub"].append(vb)
            t0 = time.perf_counter()
            r = solve_jit_milp(inst, mode, yprev, mprev, Z, alpha=a, beta=b,
                               time_limit=120.0, mip_rel_gap=0.0)
            rows["milp_time"].append(time.perf_counter() - t0)
            rows["milp"].append(r["fun"] if r["status"] == 0 else None)
        milp_v = [v for v in rows["milp"] if v is not None]
        gaps = [100.0 * (d - o) / o for d, o in zip(rows["dca"], rows["milp"])
                if o is not None and o > 1e-9]
        gaps_sub = [100.0 * (s - o) / o for s, o in zip(rows["sub"], rows["milp"])
                    if o is not None and o > 1e-9]
        n_exact = sum(1 for d, o in zip(rows["dca"], rows["milp"])
                      if o is not None and abs(d - o) <= 1e-6 * max(1.0, o))
        summ = {
            "kind": st["kind"], "kappa": kap, "alpha": a, "beta": b,
            "n_instances": len(rows["dca"]),
            "n_certified": len(milp_v),
            "n_exact_count": int(n_exact),
            "milp_mean": float(np.mean(milp_v)),
            "dca_mean": float(np.mean(rows["dca"])),
            "sub_mean": float(np.mean(rows["sub"])),
            "dca_matched_mean": float(np.mean([d for d, o in zip(rows["dca"], rows["milp"]) if o is not None])),
            "sub_matched_mean": float(np.mean([v for v, o in zip(rows["sub"], rows["milp"]) if o is not None])),
            "milp_matched_mean": float(np.mean(milp_v)),
            "dca_values": rows["dca"],
            "sub_values": rows["sub"],
            "milp_values": rows["milp"],
            "dca_gap_mean": float(np.mean(gaps)),
            "dca_gap_median": float(np.median(gaps)),
            "dca_gap_worst": float(np.max(gaps)),
            "dca_exact_pct": 100.0 * n_exact / len(milp_v) if milp_v else None,
            "sub_gap_mean": float(np.mean(gaps_sub)),
            "dca_time_ms": float(np.mean(rows["dca_time"]) * 1000),
            "milp_time_s": float(np.mean(rows["milp_time"])),
        }
        out["settings"].append(summ)
        print(f"[{tag}] {st['kind']} kap={kap} a={a} b={b}: opt={summ['milp_mean']:.1f} "
              f"dca={summ['dca_mean']:.1f} gap={summ['dca_gap_mean']:.2f}% "
              f"exact={summ['dca_exact_pct']:.0f}% worst={summ['dca_gap_worst']:.1f}%",
              flush=True)
    with open(os.path.join(OUT, f"e6_sens_{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("saved", f"e6_sens_{tag}.json", flush=True)
