"""Computational evaluation of the exact local-optimality certificate.

For each E2 test set, the best-of-two-start DCA solution is tested with the
exact inclusion dH(u*) subset of dG(u*) + N_U(u*).  We record the share of
certified local minima, the enumeration sizes, the check time, a two-scale
perturbation validation, and the cross-tabulation with the MILP global gaps.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from core import make_instance, dca
from expcommon import setup_round
from cert import certificate, perturbation_test

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")

SIZES = [(3, 3), (6, 4), (10, 5), (15, 8), (20, 10)]
ONLY = os.environ.get("CERT_SIZE")
if ONLY:
    SIZES = [tuple(int(x) for x in ONLY.split("x"))]

def e2_reference_F(tag):
    """Per-instance E2 DCA objectives, merging the 20x10 shard files."""
    base = json.load(open(os.path.join(OUT, f"e2_{tag}.json")))
    F0 = list(base["F"]["dca0"])
    Fls = list(base["F"]["dcals"])
    if tag == "20x10":
        for part in ("e2_20x10_14.json", "e2_20x10_28.json"):
            d = json.load(open(os.path.join(OUT, part)))
            F0 += list(d["F"]["dca0"])
            Fls += list(d["F"]["dcals"])
    return base, F0, Fls

for J, M in SIZES:
    tag = f"{J}x{M}"
    e2, e2_F0, e2_Fls = e2_reference_F(tag)
    rule = e2["rule"]
    recs = []
    dca_diff = 0.0
    for i in range(40):
        inst = make_instance(J, M, seed=2000 + i)
        Z, u_ls, yprev, mprev, mode = setup_round(inst, rule)
        r0 = dca(inst, mode, np.zeros(J), yprev, mprev, Z)
        rl = dca(inst, mode, u_ls, yprev, mprev, Z)
        # consistency with the stored E2 run
        dca_diff = max(dca_diff, abs(r0["F"] - e2_F0[i]),
                       abs(rl["F"] - e2_Fls[i]))
        if r0["F"] <= rl["F"]:
            u_star, F_star = r0["u"], float(r0["F"])
        else:
            u_star, F_star = rl["u"], float(rl["F"])
        t0 = time.perf_counter()
        c = certificate(inst, mode, u_star, yprev, mprev, Z)
        t_cert = time.perf_counter() - t0
        # two-scale perturbation validation (subset of directions for speed)
        ndir = 200 if J <= 10 else 60
        _, _, imp_near = perturbation_test(inst, mode, u_star, yprev, mprev, Z,
                                           n_dir=ndir, seed=1000 + i, max_step=0.25)
        _, _, imp_far = perturbation_test(inst, mode, u_star, yprev, mprev, Z,
                                          n_dir=ndir, seed=2000 + i)
        recs.append({
            "status": c["status"], "F": F_star,
            "n_raw_selections": c["n_raw_selections"],
            "n_selections": c["n_selections"],
            "nlp_time_s": c["time_s"],
            "time_s": t_cert,
            "root_set_sizes": c["root_set_sizes"],
            "improve_near": bool(imp_near), "improve_far": bool(imp_far),
        })
        print(f"{tag} {i+1:02d}/40 {c['status']:>15s} sel={c['n_selections']} "
              f"raw={c['n_raw_selections']} t={t_cert*1000:.0f}ms "
              f"near={imp_near:d} far={imp_far:d}", flush=True)
    statuses = [r["status"] for r in recs]
    out = {
        "size": tag, "rule": rule, "n": 40,
        "dca_F_max_abs_diff_vs_e2_file": dca_diff,
        "records": recs,
        "n_local": statuses.count("local"),
        "n_not_local": statuses.count("not_local"),
        "n_not_enumerated": statuses.count("not_enumerated"),
        "mean_time_ms": float(np.mean([r["time_s"] for r in recs]) * 1000),
        "max_time_ms": float(np.max([r["time_s"] for r in recs]) * 1000),
        "mean_selections": float(np.mean([r["n_selections"] for r in recs
                                          if r["n_selections"] is not None] or [0])),
        "max_selections": int(np.max([r["n_selections"] for r in recs
                                      if r["n_selections"] is not None] or [0])),
        "local_but_improve_near": int(sum(1 for r in recs
                                          if r["status"] == "local" and r["improve_near"])),
        "local_but_improve_far": int(sum(1 for r in recs
                                         if r["status"] == "local" and r["improve_far"])),
        "notlocal_and_improve_near": int(sum(1 for r in recs
                                             if r["status"] == "not_local" and r["improve_near"])),
    }
    # cross-tabulation with MILP gaps where available
    mfile = os.path.join(OUT, f"milp_{tag}.json")
    if os.path.exists(mfile):
        milp = json.load(open(mfile))
        loc_g, nloc_g = [], []
        for r, opt, dbest in zip(recs, milp["objective"], milp["dca_best"]):
            if opt is None or opt <= 1e-9:
                continue
            gap = 100.0 * (dbest - opt) / opt
            (loc_g if r["status"] == "local" else nloc_g).append(gap)
        out["milp_crosstab"] = {
            "local": {"n": len(loc_g),
                      "mean_gap": float(np.mean(loc_g)) if loc_g else None,
                      "median_gap": float(np.median(loc_g)) if loc_g else None,
                      "worst_gap": float(np.max(loc_g)) if loc_g else None,
                      "exact": int(sum(1 for g in loc_g if g <= 1e-6))},
            "not_local_or_cap": {"n": len(nloc_g),
                                 "mean_gap": float(np.mean(nloc_g)) if nloc_g else None,
                                 "median_gap": float(np.median(nloc_g)) if nloc_g else None,
                                 "worst_gap": float(np.max(nloc_g)) if nloc_g else None,
                                 "exact": int(sum(1 for g in nloc_g if g <= 1e-6))},
        }
    with open(os.path.join(OUT, f"e5_cert_{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"SUMMARY {tag}: local={out['n_local']} not_local={out['n_not_local']} "
          f"cap={out['n_not_enumerated']} meant={out['mean_time_ms']:.1f}ms "
          f"e2diff={dca_diff:.2e}", flush=True)
