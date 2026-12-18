"""Exact joint worst-case evaluation over the complete interval box.

Uses the release vectors stored by the E3 study (seeds 4000+, E2 rule) and
computes, for each policy, the exact adversarial value

    W(u) = max_{p in [0.7 p_hat, 1.3 p_hat]} F(u; p)

with the disjunctive adversarial MILP.  We compare W with the separated
surrogate F_sep(u) (the interval policy's own criterion, an upper bound on W)
and with the sampled scenario maximum used in E3 (a lower bound on W).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from core import make_instance, forward, robust_cost
from expcommon import setup_round, ALPHA, BETA, LO, HI
from adversarial import solve_joint_worstcase

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")

SIZES = [(6, 4), (10, 5), (15, 8)]
if os.environ.get("E7_SIZE"):
    SIZES = [tuple(int(v) for v in os.environ["E7_SIZE"].split("x"))]

for J, M in SIZES:
    tag = f"{J}x{M}"
    e3 = json.load(open(os.path.join(OUT, f"e3_corrected_{tag}.json")))
    rule = e3["rule"]
    res = {"size": tag, "rule": rule, "n": 40, "policies": {}}
    for pol in ("interval_DCA", "nominal_DCA"):
        recs = {"Fsep": [], "W": [], "sampled": [], "time_s": [], "status": [],
                "corner_max": [], "corner_ok": [], "W_raw": [], "mip_gap": []}
        for i in range(40):
            inst = make_instance(J, M, seed=4000 + i)
            Z, u_ls, yprev, mprev, mode = setup_round(inst, rule)
            u = np.asarray(e3["methods"][pol]["u"][i], dtype=float)
            # verify the stored separated objective
            Fsep, _, _ = robust_cost(inst, mode, u, yprev, mprev, LO, HI, Z,
                                     ALPHA, BETA)
            assert abs(Fsep - e3["methods"][pol]["Frob"][i]) < 1e-6, (pol, i)
            r = solve_joint_worstcase(inst, mode, u, yprev, mprev, Z, LO, HI,
                                      alpha=ALPHA, beta=BETA, time_limit=180.0)
            recs["Fsep"].append(float(Fsep))
            recs["W"].append(float(r["W"]) if r["W"] is not None else None)
            recs["sampled"].append(float(e3["methods"][pol]["sampled_worst"][i]))
            recs["time_s"].append(float(r["time_s"]))
            recs["status"].append(int(r["status"]))
            recs["corner_max"].append(float(r["corner_max"]))
            recs["corner_ok"].append(bool(r["corner_ok"]))
            recs["W_raw"].append(float(r["W_raw"]) if r["W_raw"] is not None else None)
            recs["mip_gap"].append(float(r["mip_gap"]))
            if r["status"] != 0:
                raise RuntimeError(f"uncertified worst-case MILP: {tag} {pol} instance {i}, status={r['status']}")
            if not r["corner_ok"]:
                raise RuntimeError(f"corner self-check failed: {tag} {pol} instance {i}, W={r['W']} corner={r['corner_max']}")
            print(f"[{tag}] {pol} {i+1:02d}/40 W={r['W']} Fsep={Fsep:.2f} "
                  f"t={r['time_s']:.1f}s", flush=True)
        W = np.array([w for w in recs["W"] if w is not None], dtype=float)
        Fs = np.array([f for f, w in zip(recs["Fsep"], recs["W"])
                       if w is not None], dtype=float)
        Sm = np.array([s for s, w in zip(recs["sampled"], recs["W"])
                       if w is not None], dtype=float)
        res["policies"][pol] = {
            "records": recs,
            "n_certified": int(W.size),
            "W_mean": float(W.mean()),
            "Fsep_mean": float(Fs.mean()),
            "sampled_mean": float(Sm.mean()),
            "rel_gap_Fsep_vs_W_mean": float(np.mean((Fs - W) / W)),
            "rel_gap_sampled_vs_W_mean": float(np.mean((W - Sm) / W)),
            "Fsep_ge_W_all": bool(np.all(Fs >= W - 1e-6)),
            "sampled_le_W_all": bool(np.all(Sm <= W + 1e-6)),
            "all_optimal_status": bool(all(st == 0 for st in recs["status"])),
            "all_common_scale_corner_checks_passed": bool(all(recs["corner_ok"])),
            "mean_time_s": float(np.mean(recs["time_s"])),
        }
    # paired comparison of true worst cases between the two policies
    Wi = np.array([w for w in res["policies"]["interval_DCA"]["records"]["W"]
                   if w is not None], dtype=float)
    Wn = np.array([w for w in res["policies"]["nominal_DCA"]["records"]["W"]
                   if w is not None], dtype=float)
    n = min(Wi.size, Wn.size)
    rng = np.random.default_rng(4242 + J + M)
    diffs = Wn[:n] - Wi[:n]
    boots = diffs[rng.integers(0, n, size=(10000, n))].mean(axis=1)
    res["paired_W_nominal_minus_interval"] = {
        "mean": float(diffs.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "interval_lower_count": int((diffs > 0).sum()), "n": int(n),
    }
    with open(os.path.join(OUT, f"e7_wc_{tag}.json"), "w") as f:
        json.dump(res, f, indent=2)
    for pol in res["policies"]:
        s = res["policies"][pol]
        print(f"SUMMARY [{tag}] {pol}: W={s['W_mean']:.1f} Fsep={s['Fsep_mean']:.1f} "
              f"samp={s['sampled_mean']:.1f} Fsep-W rel={s['rel_gap_Fsep_vs_W_mean']*100:.1f}% "
              f"(W-samp)/W rel={s['rel_gap_sampled_vs_W_mean']*100:.1f}%", flush=True)
    print(f"SUMMARY [{tag}] paired W(nom)-W(int): "
          f"{res['paired_W_nominal_minus_interval']['mean']:.1f} "
          f"{res['paired_W_nominal_minus_interval']['ci95']}", flush=True)
