"""Interval-width sensitivity study.

For widths delta in {0.05, 0.10, 0.20, 0.30} (relative half-widths, box
[(1-delta)p_hat, (1+delta)p_hat]) on the E3 instance families, we compute the
interval-DCA release vector, and evaluate both it and the nominal-DCA release
vector under the same box:
  * the separated surrogate F_sep (the interval policy's criterion),
  * the exact joint worst case W (adversarial MILP),
  * the mean and sampled maximum over 300 operation-wise scenarios drawn from
    U(1-delta, 1+delta) plus the two common-scale corners.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from core import make_instance, forward, jit_cost, robust_cost, dca
from expcommon import setup_round, ALPHA, BETA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adversarial import solve_joint_worstcase

WIDTHS = [0.05, 0.10, 0.20, 0.30]
NSCEN = 300

for J, M in [(6, 4), (10, 5)]:
    tag = f"{J}x{M}"
    e2 = json.load(open(os.path.join(OUT, f"e2_{tag}.json")))
    rule = e2["rule"]
    insts, setups = [], []
    for i in range(40):
        inst = make_instance(J, M, seed=4000 + i)
        insts.append(inst)
        setups.append(setup_round(inst, rule))
    out = {"size": tag, "rule": rule, "widths": [], "policies": {}}
    # nominal-DCA release vectors (width-independent)
    u_nom = []
    for inst, (Z, u_ls, yprev, mprev, mode) in zip(insts, setups):
        r0 = dca(inst, mode, np.zeros(J), yprev, mprev, Z)
        rl = dca(inst, mode, u_ls, yprev, mprev, Z)
        u_nom.append(r0["u"] if r0["F"] <= rl["F"] else rl["u"])
    out["policies"]["nominal_DCA"] = {"records": {str(d): [] for d in WIDTHS}}
    out["policies"]["interval_DCA"] = {"records": {str(d): [] for d in WIDTHS}}
    for d in WIDTHS:
        lo, hi = 1.0 - d, 1.0 + d
        u_rob = []
        for inst, (Z, u_ls, yprev, mprev, mode) in zip(insts, setups):
            r0 = dca(inst, mode, np.zeros(J), yprev, mprev, Z, robust=(lo, hi))
            rl = dca(inst, mode, u_ls, yprev, mprev, Z, robust=(lo, hi))
            u_rob.append(r0["u"] if r0["F"] <= rl["F"] else rl["u"])
        for pol, us in (("interval_DCA", u_rob), ("nominal_DCA", u_nom)):
            rec = {"Fsep": [], "W": [], "mean_random": [], "sampled_worst": [],
                   "W_time_s": [], "status": []}
            for idx, (inst, (Z, u_ls, yprev, mprev, mode)) in enumerate(zip(insts, setups)):
                u = us[idx]
                Fsep, _, _ = robust_cost(inst, mode, u, yprev, mprev, lo, hi, Z,
                                         ALPHA, BETA)
                r = solve_joint_worstcase(inst, mode, u, yprev, mprev, Z, lo, hi,
                                          alpha=ALPHA, beta=BETA, time_limit=180.0)
                rr = np.random.default_rng(30000 + idx)
                scales = rr.uniform(lo, hi, size=(NSCEN, J, M))
                vals = np.empty(NSCEN)
                for q, sc in enumerate(scales):
                    _, y, _ = forward(inst, mode, u, yprev, mprev, pscale=sc)
                    vals[q] = jit_cost(y, Z, ALPHA, BETA)
                corners = [lo, hi]
                cvals = []
                for sc in corners:
                    _, y, _ = forward(inst, mode, u, yprev, mprev, pscale=sc)
                    cvals.append(jit_cost(y, Z, ALPHA, BETA))
                rec["Fsep"].append(float(Fsep))
                rec["W"].append(float(r["W"]) if r["W"] is not None else None)
                rec["mean_random"].append(float(vals.mean()))
                rec["sampled_worst"].append(float(max(vals.max(), *cvals)))
                rec["W_time_s"].append(float(r["time_s"]))
                rec["status"].append(int(r["status"]))
            out["policies"][pol]["records"][str(d)] = rec
            W = np.array([w for w in rec["W"] if w is not None])
            Fs = np.array([f for f, w in zip(rec["Fsep"], rec["W"]) if w is not None])
            mr = np.array(rec["mean_random"])
            sw = np.array(rec["sampled_worst"])
            summ = {
                "Fsep_mean": float(Fs.mean()), "W_mean": float(W.mean()),
                "mean_random_mean": float(mr.mean()),
                "sampled_worst_mean": float(sw.mean()),
                "rel_gap_Fsep_W": float(np.mean((Fs - W) / W)),
            }
            out["policies"][pol].setdefault("summary", {})[str(d)] = summ
            print(f"[{tag}] d={d:.2f} {pol}: Fsep={summ['Fsep_mean']:.1f} "
                  f"W={summ['W_mean']:.1f} mean={summ['mean_random_mean']:.1f} "
                  f"sampmax={summ['sampled_worst_mean']:.1f} "
                  f"(Fsep-W)/W={summ['rel_gap_Fsep_W']*100:.1f}%", flush=True)
    with open(os.path.join(OUT, f"e7_width_{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("saved", f"e7_width_{tag}.json", flush=True)
