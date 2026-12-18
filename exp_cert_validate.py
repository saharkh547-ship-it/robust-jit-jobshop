"""Agreement of the MILP test with the enumeration test on non-stationary (random and latest-start) points."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from core import make_instance
from expcommon import setup_round
from cert import certificate
from cert_milp import certificate_milp
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "results")
rng = np.random.default_rng(7); res = {}
for J, M in [(3, 3), (6, 4), (10, 5)]:
    tag = f"{J}x{M}"; rule = json.load(open(os.path.join(OUT, f"e2_{tag}.json")))["rule"]
    agree = tot = nl = 0; maxdiff = 0
    for i in range(40):
        inst = make_instance(J, M, seed=2000 + i); Z, u_ls, yp, mp, mode = setup_round(inst, rule)
        pts = [u_ls, rng.uniform(0, Z.max(), J), np.clip(u_ls + rng.normal(0, 2.0, J), 0, Z.max())]
        for u in pts:
            a = certificate(inst, mode, u, yp, mp, Z); b = certificate_milp(inst, mode, u, yp, mp, Z)
            if a["status"] == "not_enumerated": continue
            tot += 1; agree += (a["status"] == b["status"]); nl += (a["status"] == "not_local")
    res[tag] = {"points": tot, "agree": agree, "not_local_points": nl}
    print(tag, res[tag], flush=True)
json.dump(res, open(os.path.join(OUT, "e5_cert_milp_validation.json"), "w"), indent=2)
