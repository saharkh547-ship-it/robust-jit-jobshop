"""Mode-matched horizon ablation.
For each E4 test instance, run the MPC-1+ controller (exact durations) to obtain its
per-round machine modes and releases.  Then, holding THOSE modes fixed:
  A  controller releases (myopic one-round look-ahead, re-planned every round)
  B  horizon-wide LP-DCA warm-started at A  (same modes, release vector re-optimized jointly)
  C  horizon-wide LP-DCA cold start (best of zero / latest-start), same modes
Only the release vector differs between arms, so the A-B difference isolates the
release-horizon effect from mode-search budget and re-planning.
Noisy: all arms replayed open-loop (modes+releases fixed) under the E4 noise protocol;
the stored closed-loop MPC-1+ noisy cost is reported for reference.
Usage: python3 exp_e8_modematched.py J M"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from core import make_instance, gt_decode, forward, jit_cost
from expcommon import ALPHA, BETA
from horizon import (dca_multi_fixed_modes, total_cost, episode_openloop, machine_avail)

J, M = int(sys.argv[1]), int(sys.argv[2])
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
N, NTEST, POOL = 8, 40, 100
e4x = json.load(open(os.path.join(OUT, f"e4_{J}x{M}_exact.json")))
LAM = e4x["lam"]

def mpcp_plan(inst, seed=0):
    Jj, Mm = inst.J, inst.M
    yprev = np.zeros(Jj); mprev = np.zeros(Mm); u_prev = np.zeros(Jj)
    modes, Us, total = [], [], 0.0
    for n in range(N):
        Z = inst.due[n]
        u_ls = np.maximum(u_prev, Z - inst.P)
        rng_pool = np.random.default_rng(1000 * seed + 17 * n + inst.seed)
        best_c, best_u, best_mode = np.inf, u_ls, None
        def consider(uc, prio):
            nonlocal best_c, best_u, best_mode
            m, _ = gt_decode(inst, None, uc, yprev, mprev, Z, priorities=prio)
            e, y, _ = forward(inst, m, uc, yprev, mprev)
            cost = jit_cost(y, Z, ALPHA, BETA)
            bm = np.zeros(Mm)
            for j2 in range(Jj):
                for k2 in range(Mm):
                    r_ = inst.route[j2][k2]
                    bm[r_] = max(bm[r_], e[j2 * Mm + k2])
            cost += LAM * inst.T * bm.sum()
            if cost < best_c:
                best_c, best_u, best_mode = cost, uc, m
        for q in range(POOL):
            prio = rng_pool.random(Jj * Mm)
            for c in [0.0, 0.5, 1.0]:
                consider(np.maximum(u_prev, Z - inst.P - c * inst.T), prio)
            consider(np.maximum(u_prev, Z - inst.P), prio)
        u, mode = best_u, best_mode
        e, y, _ = forward(inst, mode, u, yprev, mprev)
        total += jit_cost(y, Z, ALPHA, BETA)
        modes.append(mode); Us.append(u.copy())
        yprev = y.copy()
        mprev = np.array([max(e[j * Mm + k] for j in range(Jj) for k in range(Mm)
                              if inst.route[j][k] == mi) for mi in range(Mm)])
        u_prev = u.copy()
    return modes, np.array(Us), total

res = {k: [] for k in ("A_exact", "B_exact", "C_exact", "A_noisy", "B_noisy", "C_noisy")}
chk = []; t_h = []
for i in range(NTEST):
    inst = make_instance(J, M, seed=6000 + i, n_rounds=N)
    Z = inst.due
    modes, UA, totA = mpcp_plan(inst, seed=i * 101)
    stored = e4x["costs"]["mpcp"][i][0]
    chk.append(abs(totA - stored))
    FA = total_cost(inst, modes, UA, Z)
    t0 = time.perf_counter()
    UB, FB, _, _ = dca_multi_fixed_modes(inst, modes, Z, UA)
    t_h.append(time.perf_counter() - t0)
    cands = []
    for U0 in (np.zeros((N, J)),
               np.maximum.accumulate(np.stack([np.clip(Z[n] - inst.P, 0, None) for n in range(N)]), axis=0)):
        Uc, Fc, _, _ = dca_multi_fixed_modes(inst, modes, Z, U0)
        cands.append((Fc, Uc))
    FC, UC = min(cands, key=lambda t: t[0])
    res["A_exact"].append(FA); res["B_exact"].append(FB); res["C_exact"].append(FC)
    for key, U in (("A", UA), ("B", UB), ("C", UC)):
        res[key + "_noisy"].append([episode_openloop(inst, modes, U, "noisy", i * 101 + r)
                                    for r in range(5)])
    if (i + 1) % 10 == 0:
        print(f"[{J}x{M}] {i+1}/40 A={np.mean(res['A_exact']):.1f} B={np.mean(res['B_exact']):.1f}", flush=True)

def boot(base, alt, seed):
    d = np.asarray(base, float) - np.asarray(alt, float)
    rr = np.random.default_rng(seed)
    picks = rr.integers(0, NTEST, size=(10000, NTEST))
    bs = d[picks].mean(axis=1)
    return {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            "n_better": int((d > 1e-9).sum()), "n_worse": int((d < -1e-9).sum()),
            "baseline_mean": float(np.mean(base)), "alt_mean": float(np.mean(alt))}

out = {"size": f"{J}x{M}", "lam": LAM, "max_abs_replay_vs_stored_E4_mpcp": float(max(chk)),
       "mean_horizon_lp_dca_time_s": float(np.mean(t_h)), "raw": res}
s0 = 20261217 + J * 100 + M
out["exact"] = {"A_minus_B": boot(res["A_exact"], res["B_exact"], s0),
                "A_minus_C": boot(res["A_exact"], res["C_exact"], s0 + 1)}
An = np.mean(res["A_noisy"], axis=1); Bn = np.mean(res["B_noisy"], axis=1); Cn = np.mean(res["C_noisy"], axis=1)
out["noisy_openloop"] = {"A_minus_B": boot(An, Bn, s0 + 2), "A_minus_C": boot(An, Cn, s0 + 3)}
cl = np.mean(np.asarray(e4x_n := json.load(open(os.path.join(OUT, f"e4_{J}x{M}_noisy.json")))["costs"]["mpcp"], float), axis=1)
out["noisy_closedloop_mpcp_mean"] = float(cl.mean())
out["noisy_openloop_A_mean"] = float(An.mean())
json.dump(out, open(os.path.join(OUT, f"e8_modematched_{J}x{M}.json"), "w"), indent=1)
print("DONE", json.dumps({k: out[k] for k in ("max_abs_replay_vs_stored_E4_mpcp", "exact", "noisy_openloop")}, indent=1), flush=True)
