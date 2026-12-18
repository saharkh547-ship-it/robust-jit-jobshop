"""Same-objective, fixed-mode ablation (supersedes the objective confound of exp_e8_modematched).
Modes: the 8 per-round modes selected by MPC-1+ under nominal data (fixed for all arms).
All arms except Rp minimize the SAME criterion: the summed JIT cost (no terminal term).
  R0     myopic: one-round JIT DCA, re-planned every round from the realized state (closed loop)
  Rp     one-round JIT + terminal term lam*T*sum_m b_m (MPC-1+ criterion, continuous DCA), closed loop
  Hopen  horizon-wide LP-DCA (8 rounds jointly) computed once at round 0, executed open-loop
  Hroll  same horizon objective, re-solved over the remaining rounds every round, first row executed
Contrasts: look-ahead length R0 vs Hroll (both closed loop; same objective, modes, state feedback);
           replanning Hopen vs Hroll (same plan at round 0; same objective and horizon);
           horizon in exact data R0 vs Hopen (no noise => replanning is irrelevant).
Usage: python3 exp_e8_sameobjective.py J M"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from core import make_instance, dca
from expcommon import ALPHA, BETA, LO, HI
from horizon import forward_multi, machine_avail, total_cost
from horizon_state import dca_multi_s, total_cost_s
import importlib.util
J, M = int(sys.argv[1]), int(sys.argv[2])
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
N, NTEST = 8, 40
e4x = json.load(open(os.path.join(OUT, f"e4_{J}x{M}_exact.json"))); LAM = e4x["lam"]

# --- reuse the MPC-1+ mode extraction (copied verbatim from exp_e8_modematched.py)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp_e8_modematched.py")).read()
start = src.index("def mpcp_plan"); end = src.index("res = {k: []")
ns = dict(globals()); exec(src[start:end], ns); mpcp_plan = ns["mpcp_plan"]
from core import gt_decode, forward, jit_cost
ns.update(dict(gt_decode=gt_decode, forward=forward, jit_cost=jit_cost, N=N, POOL=100, LAM=LAM,
               ALPHA=ALPHA, BETA=BETA, np=np))

def exec_round(inst, mode, u, yprev, mprev, pr):
    e, y, _ = forward_multi(inst, [mode], u[None, :], yprev0=yprev, mprev0=mprev, pmat=pr)
    return y[0], machine_avail(e[0], inst)

def myopic_u(inst, mode, yprev, mprev, Z, u_prev, terminal):
    best = None
    for u0 in (u_prev, np.maximum(u_prev, Z - inst.P)):
        r = dca(inst, mode, u0, yprev, mprev, Z, ulo=u_prev, uhi=np.full(inst.J, Z.max()), terminal=terminal)
        if r["J"] is not None and (best is None or r["J"] < best[0]):
            best = (r["J"], np.maximum(u_prev, r["u"]))
    return best[1]

def run_episode(inst, modes, arm, setting, seed, plan0=None, Rplan=None):
    Jj, Mm = inst.J, inst.M
    rng = np.random.default_rng(seed * 7919 + inst.seed)
    yprev = np.zeros(Jj); mprev = np.zeros(Mm); u_prev = np.zeros(Jj)
    total = 0.0; plan = plan0
    for n in range(N):
        Z = inst.due[n]
        pr = inst.p * rng.uniform(LO, HI, size=inst.p.shape) if setting == "noisy" else inst.p
        if arm == "R0":
            u = myopic_u(inst, modes[n], yprev, mprev, Z, u_prev, None)
        elif arm == "Rp":
            u = myopic_u(inst, modes[n], yprev, mprev, Z, u_prev, (LAM, inst.T))
        elif arm == "Hopen":
            u = plan0[n]
        elif arm == "Hroll":
            if n == 0:
                plan = plan0                      # rows for rounds 0..N-1
            else:
                rem = N - n; Zr = inst.due[n:]
                tail = plan[1:]                    # previous plan, rows for rounds n..N-1
                ls = np.maximum.accumulate(np.stack([np.maximum(u_prev, Zr[k] - inst.P) for k in range(rem)]), axis=0)
                cands = [dca_multi_s(inst, modes[n:], Zr, U0, yprev, mprev, u_prev) for U0 in (tail, ls)]
                plan = min(cands, key=lambda t: t[1])[0]
            u = plan[0]
        y, mprev_new = exec_round(inst, modes[n], u, yprev, mprev, pr)
        total += jit_cost(y, Z, ALPHA, BETA)
        yprev, mprev, u_prev = y, mprev_new, np.maximum(u_prev, u)
    return total

def horizon_plan0(inst, modes, Rnom):
    Z = inst.due; cands = []
    ls = np.maximum.accumulate(np.stack([np.clip(Z[n] - inst.P, 0, None) for n in range(N)]), axis=0)
    for U0 in (np.zeros((N, inst.J)), ls, Rnom):
        U, F = dca_multi_s(inst, modes, Z, U0, np.zeros(inst.J), np.zeros(inst.M), np.zeros(inst.J))
        cands.append((F, U))
    return min(cands, key=lambda t: t[0])[1]

def nominal_R0_plan(inst, modes):
    yprev = np.zeros(inst.J); mprev = np.zeros(inst.M); u_prev = np.zeros(inst.J); U = []
    for n in range(N):
        u = myopic_u(inst, modes[n], yprev, mprev, inst.due[n], u_prev, None)
        yprev, mprev = exec_round(inst, modes[n], u, yprev, mprev, inst.p); u_prev = u; U.append(u)
    return np.array(U)

ARMS = ("R0", "Rp", "Hopen", "Hroll")
res = {a: {"exact": [], "noisy": []} for a in ARMS}
res["A_exact"] = []
t0 = time.time()
for i in range(NTEST):
    inst = make_instance(J, M, seed=6000 + i, n_rounds=N)
    modes, UA, totA = ns["mpcp_plan"](inst, seed=i * 101)
    res["A_exact"].append(totA)
    plan0 = horizon_plan0(inst, modes, nominal_R0_plan(inst, modes))
    for a in ARMS:
        res[a]["exact"].append(run_episode(inst, modes, a, "exact", 0, plan0=plan0))
        res[a]["noisy"].append([run_episode(inst, modes, a, "noisy", i * 101 + r, plan0=plan0) for r in range(5)])
    if (i + 1) % 5 == 0:
        print(f"[{J}x{M}] {i+1}/40 exact means " + " ".join(f"{a}={np.mean(res[a]['exact']):.1f}" for a in ARMS) +
              f" | {time.time()-t0:.0f}s", flush=True)

def boot(base, alt, seed):
    d = np.asarray(base, float) - np.asarray(alt, float)
    picks = np.random.default_rng(seed).integers(0, NTEST, size=(10000, NTEST)); bs = d[picks].mean(axis=1)
    return {"mean": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            "n_better": int((d > 1e-9).sum()), "n_worse": int((d < -1e-9).sum()),
            "base_mean": float(np.mean(base)), "alt_mean": float(np.mean(alt))}
mean_noisy = {a: np.mean(res[a]["noisy"], axis=1) for a in ARMS}
exact = {a: np.array(res[a]["exact"]) for a in ARMS}
s0 = 20261218 + J * 100 + M
out = {"size": f"{J}x{M}", "lam": LAM, "raw": res,
       "means": {a: {"exact": float(exact[a].mean()), "noisy": float(mean_noisy[a].mean())} for a in ARMS},
       "contrasts": {
         "exact_R0_minus_Hopen (look-ahead length)": boot(exact["R0"], exact["Hopen"], s0),
         "exact_R0_minus_Hroll": boot(exact["R0"], exact["Hroll"], s0 + 1),
         "exact_Rp_minus_Hopen": boot(exact["Rp"], exact["Hopen"], s0 + 2),
         "exact_R0_minus_Rp (terminal term)": boot(exact["R0"], exact["Rp"], s0 + 3),
         "exact_A_minus_Rp (4 candidates vs DCA)": boot(res["A_exact"], exact["Rp"], s0 + 4),
         "noisy_R0_minus_Hroll (look-ahead length, closed loop)": boot(mean_noisy["R0"], mean_noisy["Hroll"], s0 + 5),
         "noisy_Hopen_minus_Hroll (replanning)": boot(mean_noisy["Hopen"], mean_noisy["Hroll"], s0 + 6),
         "noisy_R0_minus_Hopen": boot(mean_noisy["R0"], mean_noisy["Hopen"], s0 + 7),
         "noisy_Rp_minus_Hroll": boot(mean_noisy["Rp"], mean_noisy["Hroll"], s0 + 8)}}
json.dump(out, open(os.path.join(OUT, f"e8_sameobjective_{J}x{M}.json"), "w"), indent=1)
print("DONE", json.dumps({"means": out["means"], "contrasts": {k: [round(v['mean'],1), [round(x,1) for x in v['ci95']], v['n_better'], v['n_worse']] for k, v in out["contrasts"].items()}}, indent=1), flush=True)
