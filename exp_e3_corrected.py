"""E3: corrected interval study using independent operation-wise durations.

We compare only the two policies needed to answer the modelling question:
nominal JSP-DCA and interval JSP-DCA. Each is evaluated on exactly the same
componentwise scenarios. The separated robust objective is reported only as the
criterion optimized by the interval policy; comparisons are based on realized costs.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from core import make_instance, forward, jit_cost, robust_cost, dca
from expcommon import ALPHA, BETA, LO, HI, setup_round

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)
J, M = map(int, sys.argv[1:3])
tag = f"{J}x{M}"
NTEST, NSCEN = 40, 300
# Use the dispatching rule selected by the E2 pilot protocol for this size.
# This avoids any dependency on an earlier or preliminary E3 result file.
e2 = json.load(open(os.path.join(OUT, f"e2_{tag}.json")))
rule = e2["rule"]
methods = ["interval_DCA", "nominal_DCA"]
raw = {m: {"u": [], "Frob": [], "Fnom": [], "mean_random": [],
           "q95_random": [], "sampled_worst": [], "time_s": [],
           "random_costs": []} for m in methods}

for idx in range(NTEST):
    inst = make_instance(J, M, seed=4000 + idx)
    Z, u_ls, yprev, mprev, mode = setup_round(inst, rule)
    starts = [np.zeros(J), u_ls]
    solutions = {}

    t0 = time.perf_counter(); cand = []
    for u0 in starts:
        r = dca(inst, mode, u0, yprev, mprev, Z, robust=(LO, HI))
        cand.append(r)
    best = min(cand, key=lambda r: r["F"])
    solutions["interval_DCA"] = best["u"]
    raw["interval_DCA"]["time_s"].append(time.perf_counter()-t0)

    t0 = time.perf_counter(); cand = []
    for u0 in starts:
        r = dca(inst, mode, u0, yprev, mprev, Z)
        cand.append(r)
    best = min(cand, key=lambda r: r["F"])
    solutions["nominal_DCA"] = best["u"]
    raw["nominal_DCA"]["time_s"].append(time.perf_counter()-t0)

    rr = np.random.default_rng(30000 + idx)
    scales = rr.uniform(LO, HI, size=(NSCEN, J, M))
    corners = [np.full((J, M), LO), np.full((J, M), HI)]
    for method in methods:
        u = solutions[method]
        _, y_nom, _ = forward(inst, mode, u, yprev, mprev)
        Fnom = jit_cost(y_nom, Z, ALPHA, BETA)
        Frob, _, _ = robust_cost(inst, mode, u, yprev, mprev, LO, HI, Z, ALPHA, BETA)
        vals = np.empty(NSCEN)
        for q, sc in enumerate(scales):
            _, y, _ = forward(inst, mode, u, yprev, mprev, pscale=sc)
            vals[q] = jit_cost(y, Z, ALPHA, BETA)
        corner_vals = []
        for sc in corners:
            _, y, _ = forward(inst, mode, u, yprev, mprev, pscale=sc)
            corner_vals.append(jit_cost(y, Z, ALPHA, BETA))
        raw[method]["u"].append(np.asarray(u).tolist())
        raw[method]["Fnom"].append(float(Fnom))
        raw[method]["Frob"].append(float(Frob))
        raw[method]["mean_random"].append(float(vals.mean()))
        raw[method]["q95_random"].append(float(np.quantile(vals, .95)))
        raw[method]["sampled_worst"].append(float(max(vals.max(), *corner_vals)))
        raw[method]["random_costs"].append(vals.tolist())
    print(f"[{tag}] instance {idx+1:02d}/{NTEST} complete", flush=True)

out = {"size": tag, "rule": rule, "n_instances": NTEST,
       "n_random_scenarios_per_instance": NSCEN,
       "scenario_sampling": "independent multiplier per operation, uniform on [0.7,1.3]; same scenarios for both methods; two common-scale corners added to sampled maximum",
       "methods": raw, "summary": {}}
rng = np.random.default_rng(741 + J + M)
for method in methods:
    out["summary"][method] = {}
    for key in ["Fnom", "Frob", "mean_random", "q95_random", "sampled_worst"]:
        a = np.asarray(raw[method][key], dtype=float)
        boots = np.mean(a[rng.integers(0, NTEST, size=(10000, NTEST))], axis=1)
        out["summary"][method][key] = {
            "mean": float(a.mean()), "sd_between_instances": float(a.std(ddof=1)),
            "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]
        }
    out["summary"][method]["time_ms_per_instance"] = float(np.mean(raw[method]["time_s"]) * 1000)
json.dump(out, open(os.path.join(OUT, f"e3_corrected_{tag}.json"), "w"), indent=2)
for method in methods:
    s = out["summary"][method]
    print(method, "nom", round(s["Fnom"]["mean"],2),
          "rand", round(s["mean_random"]["mean"],2),
          "q95", round(s["q95_random"]["mean"],2),
          "samplemax", round(s["sampled_worst"]["mean"],2),
          "Frob", round(s["Frob"]["mean"],2),
          "ms", round(s["time_ms_per_instance"],2), flush=True)
