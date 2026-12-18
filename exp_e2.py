"""E2: fixed-mode JIT release optimization: LP-DCA vs tuned first-order methods.
All methods use the same two initial releases, zero and latest-start.
Usage: python3 exp_e2.py J M [instance_start instance_end]"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from core import make_instance, dca, subgradient, adam_smooth
from expcommon import ALPHA, BETA, save, setup_round, pick_rule

J, M = int(sys.argv[1]), int(sys.argv[2])
tag = f"{J}x{M}"
NTEST = 40
ITERS = 2000
ISTART = int(sys.argv[3]) if len(sys.argv) > 3 else 0
IEND = int(sys.argv[4]) if len(sys.argv) > 4 else NTEST
PART = f"_{ISTART}" if ISTART > 0 else ""

# ---------------- pilot tuning (shared inits, training objective only) ----------------
pilots = [make_instance(J, M, seed=1000 + i) for i in range(5)]
rule = pick_rule(pilots)
setups = [setup_round(inst, rule) for inst in pilots]

def eval_sub(c):
    vals = []
    for inst, (Z, u_ls, yprev, mprev, mode) in zip(pilots, setups):
        v = np.inf
        for u0 in (np.zeros(J), u_ls):
            r = subgradient(inst, mode, u0, yprev, mprev, Z, c, iters=ITERS)
            v = min(v, r["best"])
        vals.append(v)
    return float(np.mean(vals))

best_c, best_v = None, np.inf
for c in [0.5, 2.0, 8.0, 30.0]:
    v = eval_sub(c)
    if v < best_v:
        best_v, best_c = v, c
step_c = best_c

def eval_adam(lr, w):
    vals = []
    for inst, (Z, u_ls, yprev, mprev, mode) in zip(pilots, setups):
        v = np.inf
        for u0 in (np.zeros(J), u_ls):
            r = adam_smooth(inst, mode, u0, yprev, mprev, Z, lr, w=w, s=2.0, iters=ITERS)
            v = min(v, r["F"])
        vals.append(v)
    return float(np.mean(vals))

best_cfg, best_v = None, np.inf
for lr in [0.3, 1.0, 3.0]:
    for w in [2.0, 8.0]:
        v = eval_adam(lr, w)
        if v < best_v:
            best_v, best_cfg = v, (lr, w, 2.0)
lr_a, w_a, s_a = best_cfg
print(f"[{tag}] rule={rule} step_c={step_c} adam={best_cfg}", flush=True)

# ---------------- test ----------------
methods = ["dca0", "dcals", "sub", "adam"]
raw = {m: {"F": [], "time": [], "iters": []} for m in methods}
raw["sub_final"] = []
hists = []
for i in range(ISTART, IEND):
    inst = make_instance(J, M, seed=2000 + i)
    Z, u_ls, yprev, mprev, mode = setup_round(inst, rule)
    t0 = time.perf_counter()
    r0 = dca(inst, mode, np.zeros(J), yprev, mprev, Z, alpha=ALPHA, beta=BETA)
    raw["dca0"]["time"].append(time.perf_counter() - t0)
    raw["dca0"]["F"].append(r0["F"]); raw["dca0"]["iters"].append(r0["iters"])
    t0 = time.perf_counter()
    rl = dca(inst, mode, u_ls, yprev, mprev, Z, alpha=ALPHA, beta=BETA)
    raw["dcals"]["time"].append(time.perf_counter() - t0)
    raw["dcals"]["F"].append(rl["F"]); raw["dcals"]["iters"].append(rl["iters"])
    hists.append(rl["hist"])
    t0 = time.perf_counter()
    vb = np.inf; vfin = np.inf
    for u0 in (np.zeros(J), u_ls):
        rs = subgradient(inst, mode, u0, yprev, mprev, Z, step_c, iters=ITERS)
        vb = min(vb, rs["best"]); vfin = min(vfin, rs["F"])
    raw["sub"]["time"].append(time.perf_counter() - t0)
    raw["sub"]["F"].append(vb); raw["sub"]["iters"].append(ITERS)
    raw["sub_final"].append(vfin)
    t0 = time.perf_counter()
    vb = np.inf
    for u0 in (np.zeros(J), u_ls):
        ra = adam_smooth(inst, mode, u0, yprev, mprev, Z, lr_a, w=w_a, s=s_a, iters=ITERS)
        vb = min(vb, ra["F"])
    raw["adam"]["time"].append(time.perf_counter() - t0)
    raw["adam"]["F"].append(vb); raw["adam"]["iters"].append(ITERS)

L = min(len(h) for h in hists)
mean_hist = np.mean([h[:L] for h in hists], axis=0).tolist()

dca_best = np.minimum(np.array(raw["dca0"]["F"]), np.array(raw["dcals"]["F"]))
out = {"rule": rule, "step_c": step_c, "adam_cfg": best_cfg,
       "mean_hist": mean_hist,
       "F": {m: raw[m]["F"] for m in methods}, "sub_final": raw["sub_final"],
       "times": {m: float(np.mean(raw[m]["time"])) for m in methods},
       "iters": {m: float(np.mean(raw[m]["iters"])) for m in methods},
       "summary": {}}
for m in methods:
    F = np.array(raw[m]["F"])
    out["summary"][m] = {"F_mean": float(F.mean()), "F_std": float(F.std()),
                         "time_mean": float(np.mean(raw[m]["time"])),
                         "iters_mean": float(np.mean(raw[m]["iters"]))}
out["summary"]["dcabest"] = {"F_mean": float(dca_best.mean())}
print(tag, {k: round(v["F_mean"], 3) for k, v in out["summary"].items()}, flush=True)
save(f"e2_{tag}{PART}.json", out)
