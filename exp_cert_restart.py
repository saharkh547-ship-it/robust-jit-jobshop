"""Certificate-guided restart for the one stopping point that fails the MILP test (15x8, instance 3)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from core import make_instance, dca, forward, jit_cost
from expcommon import setup_round
from cert_milp import certificate_milp
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "results")
J, M, i = 15, 8, 3
st = json.load(open(os.path.join(OUT, "e5_cert_15x8.json")))
inst = make_instance(J, M, seed=2000 + i)
Z, u_ls, yp, mp, mode = setup_round(inst, st["rule"])
r0 = dca(inst, mode, np.zeros(J), yp, mp, Z); rl = dca(inst, mode, u_ls, yp, mp, Z)
u, F = (r0["u"], float(r0["F"])) if r0["F"] <= rl["F"] else (rl["u"], float(rl["F"]))
F_start = F
uhi = np.full(J, Z.max()); hist = []
for k in range(20):
    c = certificate_milp(inst, mode, u, yp, mp, Z)
    hist.append({"round": k, "F": F, "status": c["status"], "value": c["value"]})
    if c["status"] == "local":
        break
    d = np.array(c["direction"])
    best = None
    for t in (1e-2, 1e-1, 1.0, 5.0):          # short line search along the certified descent direction
        ut = np.clip(u + t * d, 0, uhi); _, y, _ = forward(inst, mode, ut, yp, mp); Ft = jit_cost(y, Z)
        if best is None or Ft < best[0]: best = (Ft, ut)
    r = dca(inst, mode, best[1], yp, mp, Z)
    cand = (r["F"], r["u"]) if r["F"] <= best[0] else best
    u, F = cand[1], float(cand[0])
mi = json.load(open(os.path.join(OUT, "milp_15x8.json")))
opt = mi["objective"][i]
out = {"instance": i, "size": "15x8", "F_start": F_start, "F_final": F, "milp_opt": opt,
       "gap_start_pct": 100 * (F_start - opt) / opt, "gap_final_pct": 100 * (F - opt) / opt,
       "history": hist, "final_status": hist[-1]["status"]}
json.dump(out, open(os.path.join(OUT, "e5_cert_restart_15x8_i3.json"), "w"), indent=2)
print(json.dumps(out, indent=1))
