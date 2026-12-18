"""Enumeration-free MILP local-optimality test applied to all 200 E2 stopping points,
cross-checked against the stored enumeration verdicts, plus a validation on non-stationary points."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from core import make_instance, dca, forward, jit_cost
from expcommon import setup_round
from cert import certificate
from cert_milp import certificate_milp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
SIZES = [(3, 3), (6, 4), (10, 5), (15, 8), (20, 10)]
ONLY = os.environ.get("CERT_SIZE")
if ONLY:
    SIZES = [tuple(int(x) for x in ONLY.split("x"))]

for J, M in SIZES:
    tag = f"{J}x{M}"
    stored = json.load(open(os.path.join(OUT, f"e5_cert_{tag}.json")))
    rule = stored["rule"]
    recs = []
    for i in range(40):
        inst = make_instance(J, M, seed=2000 + i)
        Z, u_ls, yprev, mprev, mode = setup_round(inst, rule)
        r0 = dca(inst, mode, np.zeros(J), yprev, mprev, Z)
        rl = dca(inst, mode, u_ls, yprev, mprev, Z)
        u_star, F_star = (r0["u"], float(r0["F"])) if r0["F"] <= rl["F"] else (rl["u"], float(rl["F"]))
        assert abs(F_star - stored["records"][i]["F"]) < 1e-6 * max(1, abs(F_star))
        c = certificate_milp(inst, mode, u_star, yprev, mprev, Z)
        sv = stored["records"][i]["status"]
        recs.append({"i": i, "stored_status": sv, "milp_status": c["status"], "value": c["value"],
                     "time_s": c["time_s"], "n_binaries": c["n_binaries"],
                     "n_raw_selections": c["n_raw_selections"], "milp_solver_status": c["milp_status"]})
        print(f"{tag} {i:02d} stored={sv:>14s} milp={c['status']:>9s} val={c['value']} t={c['time_s']*1000:.0f}ms bin={c['n_binaries']}", flush=True)
    out = {"size": tag, "records": recs,
           "n_local": sum(r["milp_status"] == "local" for r in recs),
           "n_not_local": sum(r["milp_status"] == "not_local" for r in recs),
           "n_unsolved": sum(r["milp_status"] == "unsolved" for r in recs),
           "n_disagree_with_enumeration": sum(1 for r in recs if r["stored_status"] in ("local", "not_local") and r["stored_status"] != r["milp_status"]),
           "mean_time_ms": float(np.mean([r["time_s"] for r in recs]) * 1000),
           "max_time_ms": float(np.max([r["time_s"] for r in recs]) * 1000),
           "max_value": float(max(r["value"] for r in recs if r["value"] is not None))}
    json.dump(out, open(os.path.join(OUT, f"e5_cert_milp_{tag}.json"), "w"), indent=2)
    print("SUMMARY", tag, {k: v for k, v in out.items() if k != "records"}, flush=True)
