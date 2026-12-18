"""Standard benchmark instances: FT06 (6x6) and LA01 (10x5).

Protocol (mirrors E2 on benchmark data):
  * fixed mode from a dispatching rule selected on five pilot due-date draws;
  * 40 test due-date draws with the paper's repetitive-shop rule
    T = 1.1 * max machine load, Z_j = P_j + U(0, T);
  * LP-DCA (two starts), tuned subgradient, exact MILP reference, and the
    local-optimality certificate at the DCA solution;
  * a makespan sanity table: GT makespan of each rule's mode at zero releases
    against the known optimal makespans (FT06: 55, LA01: 666).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from core import (make_instance, gt_decode, forward, jit_cost, dca,
                  subgradient, RULES)
from expcommon import ALPHA, BETA
from milp_reference import solve_jit_milp
from cert import certificate
from benchdata import FT06, LA01, bench_instance, draw_due

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")

for spec in (FT06, LA01):
    name = spec["name"]
    J, M = spec["J"], spec["M"]
    pilots = []
    for i in range(5):
        bi = bench_instance(spec)
        bi.due = draw_due(bi, seed=1000 + i)
        pilots.append(bi)
    # rule selection on pilots (latest-start release, single-round E/T)
    best_rule, best_c = None, np.inf
    for rule in RULES:
        c = []
        for bi in pilots:
            Z = bi.due[0]
            u_ls = np.clip(Z - bi.P, 0.0, None)
            mode, _ = gt_decode(bi, rule, u_ls, np.zeros(J), np.zeros(M), Z)
            _, y, _ = forward(bi, mode, u_ls, np.zeros(J), np.zeros(M))
            c.append(jit_cost(y, Z, ALPHA, BETA))
        m = float(np.mean(c))
        if m < best_c:
            best_c, best_rule = m, rule
    # subgradient step tuning on pilots
    best_step, best_v = None, np.inf
    for step in (0.5, 2.0, 8.0, 30.0):
        v = []
        for bi in pilots:
            Z = bi.due[0]
            u_ls = np.clip(Z - bi.P, 0.0, None)
            mode, _ = gt_decode(bi, best_rule, u_ls, np.zeros(J), np.zeros(M), Z)
            vb = np.inf
            for u0 in (np.zeros(J), u_ls):
                rs = subgradient(bi, mode, u0, np.zeros(J), np.zeros(M), Z,
                                 step, iters=2000)
                vb = min(vb, rs["best"])
            v.append(vb)
        mv = float(np.mean(v))
        if mv < best_v:
            best_v, best_step = mv, step
    print(f"[{name}] rule={best_rule} step={best_step} (pilot cost {best_c:.1f})",
          flush=True)

    # makespan sanity table (GT modes at zero releases)
    mk = {}
    for rule in RULES:
        bi = pilots[0]
        mode, _ = gt_decode(bi, rule, np.zeros(J), np.zeros(J), np.zeros(M))
        e, _, _ = forward(bi, mode, np.zeros(J), np.zeros(J), np.zeros(M))
        mk[rule] = float(e.max())
    # best of 100 random-priority GT modes
    rng = np.random.default_rng(42)
    best_mk = np.inf
    for q in range(100):
        prio = rng.random(J * M)
        mode, _ = gt_decode(bi, None, np.zeros(J), np.zeros(J), np.zeros(M),
                            priorities=prio)
        e, _, _ = forward(bi, mode, np.zeros(J), np.zeros(J), np.zeros(M))
        best_mk = min(best_mk, e.max())
    print(f"[{name}] GT makespans: FIFO={mk['FIFO']:.0f} SPT={mk['SPT']:.0f} "
          f"best-of-100-random={best_mk:.0f} optimum={spec['opt_makespan']}",
          flush=True)

    recs = {"dca": [], "sub": [], "milp": [], "milp_time": [], "dca_time": [],
            "cert_status": [], "cert_sel": [], "cert_time": []}
    for i in range(40):
        bi = bench_instance(spec)
        bi.due = draw_due(bi, seed=2000 + i)
        Z = bi.due[0]
        u_ls = np.clip(Z - bi.P, 0.0, None)
        yprev, mprev = np.zeros(J), np.zeros(M)
        mode, _ = gt_decode(bi, best_rule, u_ls, yprev, mprev, Z)
        t0 = time.perf_counter()
        r0 = dca(bi, mode, np.zeros(J), yprev, mprev, Z)
        rl = dca(bi, mode, u_ls, yprev, mprev, Z)
        recs["dca_time"].append(time.perf_counter() - t0)
        best = min(r0["F"], rl["F"])
        u_star = r0["u"] if r0["F"] <= rl["F"] else rl["u"]
        recs["dca"].append(float(best))
        vb = np.inf
        for u0 in (np.zeros(J), u_ls):
            rs = subgradient(bi, mode, u0, yprev, mprev, Z, best_step, iters=2000)
            vb = min(vb, rs["best"])
        recs["sub"].append(float(vb))
        t0 = time.perf_counter()
        r = solve_jit_milp(bi, mode, yprev, mprev, Z, alpha=ALPHA, beta=BETA,
                           time_limit=300.0, mip_rel_gap=0.0)
        recs["milp_time"].append(time.perf_counter() - t0)
        recs["milp"].append(float(r["fun"]) if r["status"] == 0 else None)
        c = certificate(bi, mode, u_star, yprev, mprev, Z)
        recs["cert_status"].append(c["status"])
        recs["cert_sel"].append(c["n_selections"])
        recs["cert_time"].append(c["time_s"])
        print(f"[{name}] {i+1:02d}/40 opt={recs['milp'][-1]} dca={best:.2f} "
              f"sub={vb:.2f} cert={c['status']} t_milp={recs['milp_time'][-1]:.1f}s",
              flush=True)
    milp_v = [v for v in recs["milp"] if v is not None]
    gaps = [100.0 * (d - o) / o for d, o in zip(recs["dca"], recs["milp"])
            if o is not None and o > 1e-9]
    n_exact = sum(1 for d, o in zip(recs["dca"], recs["milp"])
                  if o is not None and abs(d - o) <= 1e-6 * max(1.0, o))
    out = {
        "name": name, "J": J, "M": M, "opt_makespan": spec["opt_makespan"],
        "rule": best_rule, "step_c": best_step,
        "rule_makespans": mk, "best_random_makespan": float(best_mk),
        "n": 40, "records": recs,
        "milp_certified": len(milp_v),
        "milp_mean": float(np.mean(milp_v)),
        "dca_mean": float(np.mean(recs["dca"])),
        "sub_mean": float(np.mean(recs["sub"])),
        "dca_gap_mean": float(np.mean(gaps)),
        "dca_gap_median": float(np.median(gaps)),
        "dca_gap_worst": float(np.max(gaps)),
        "dca_exact_pct": 100.0 * n_exact / 40,
        "milp_mean_time_s": float(np.mean(recs["milp_time"])),
        "dca_mean_time_ms": float(np.mean(recs["dca_time"]) * 1000),
        "cert_local": int(recs["cert_status"].count("local")),
        "cert_not_local": int(recs["cert_status"].count("not_local")),
        "cert_not_enumerated": int(recs["cert_status"].count("not_enumerated")),
    }
    with open(os.path.join(OUT, f"e9_bench_{name}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"SUMMARY [{name}]: opt={out['milp_mean']:.1f} dca={out['dca_mean']:.1f} "
          f"gap={out['dca_gap_mean']:.2f}% exact={out['dca_exact_pct']:.0f}% "
          f"cert_local={out['cert_local']}/40 "
          f"milp_t={out['milp_mean_time_s']:.2f}s", flush=True)
