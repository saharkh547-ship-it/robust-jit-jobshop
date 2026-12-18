"""Recheck small-step perturbations at the 188 saved E5-certified points.

This script reuses the local/cap classification in results/e5_cert_*.json,
reconstructs the corresponding best-of-two-start DCA point, and tests random
feasible directions with step lengths no larger than 0.1.  It does not rerun
the combinatorial certificate.
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import make_instance, dca
from expcommon import setup_round
from cert import perturbation_test

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SIZES = [(3, 3), (6, 4), (10, 5), (15, 8), (20, 10)]

out = {"description": "Independent random-direction check with maximum step 0.1; saved E5 local statuses reused.",
       "max_step": 0.1, "records": [], "summary": {}}
for J, M in SIZES:
    tag = f"{J}x{M}"
    saved = json.load(open(os.path.join(RES, f"e5_cert_{tag}.json")))
    e2 = json.load(open(os.path.join(RES, f"e2_{tag}.json")))
    rule = e2["rule"]
    n_local = n_improve = 0
    for i, cert_record in enumerate(saved["records"]):
        if cert_record["status"] != "local":
            continue
        inst = make_instance(J, M, seed=2000 + i)
        Z, u_ls, yprev, mprev, mode = setup_round(inst, rule)
        r0 = dca(inst, mode, np.zeros(J), yprev, mprev, Z)
        rl = dca(inst, mode, u_ls, yprev, mprev, Z)
        u_star = r0["u"] if r0["F"] <= rl["F"] else rl["u"]
        ndir = 200 if J <= 10 else 60
        best, best_u, improved = perturbation_test(
            inst, mode, u_star, yprev, mprev, Z,
            n_dir=ndir, seed=1000 + i, max_step=0.1)
        n_local += 1
        n_improve += int(bool(improved))
        out["records"].append({"size": tag, "index": i, "status": "local",
                               "n_directions": ndir, "improved": bool(improved),
                               "best_cost": float(best),
                               "base_cost": float(min(r0["F"], rl["F"]))})
    out["summary"][tag] = {"certified_local": n_local,
                            "improving_perturbations": n_improve,
                            "directions_per_point": 200 if J <= 10 else 60}
    print(tag, out["summary"][tag], flush=True)

path = os.path.join(RES, "e5_cert_smallstep_recheck.json")
with open(path, "w") as f:
    json.dump(out, f, indent=2)
print("saved", path)
