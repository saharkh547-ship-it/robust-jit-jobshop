"""E4: repetitive job-shop episodes (N rounds). Release strategies with fixed GT
sequencing rule + one-round MPC baseline.
Usage: python3 exp_e4.py J M exact|noisy"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from core import (make_instance, gt_decode, forward, jit_cost, dca, RULES)
from expcommon import ALPHA, BETA, LO, HI, save

J, M = int(sys.argv[1]), int(sys.argv[2])
setting = sys.argv[3]                      # "exact" or "noisy"
tag = f"{J}x{M}_{setting}"
NROUNDS = 8
NTEST = 40
ISTART = int(sys.argv[4]) if len(sys.argv) > 4 else 0
IEND = int(sys.argv[5]) if len(sys.argv) > 5 else NTEST
PART = f"_{ISTART}" if ISTART > 0 else ""
NNOISE = 5 if setting == "noisy" else 1

# ---------------- tuning instances: rule + constant offset ----------------
tune_insts = [make_instance(J, M, seed=5000 + i, n_rounds=NROUNDS) for i in range(12)]
test_insts = [make_instance(J, M, seed=6000 + i, n_rounds=NROUNDS) for i in range(NTEST)]

def episode(inst, strategy, rule, offset=0.5, seed=0, pool=None, robust=False,
            timeit=False, lam=0.1):
    """Run one episode. Returns total realized cost, decision ms/round, binding fraction.
    strategy dcap: JSP-DCA with convex terminal term lam*T*sum_m b_m (one-round lookahead).
    strategy mpcp: pool MPC with the same terminal term (MPC-1+ style)."""
    Jj, Mm = inst.J, inst.M
    yprev = np.zeros(Jj); mprev = np.zeros(Mm)
    u_prev = np.zeros(Jj)
    e_prev = np.zeros(Jj * Mm)
    rng = np.random.default_rng(seed * 7919 + inst.seed)
    total = 0.0
    dec_ms = 0.0
    bind = 0; bind_tot = 0
    for n in range(NROUNDS):
        Z = inst.due[n]
        u_ls = np.maximum(u_prev, Z - inst.P)
        # ---- decide releases (+ mode for MPC)
        t0 = time.perf_counter()
        if strategy in ("const", "latest"):
            c = offset if strategy == "const" else 0.0
            u = np.maximum(u_prev, Z - inst.P - c * inst.T)
            mode, _ = gt_decode(inst, rule, u, yprev, mprev, Z)
        elif strategy in ("dca", "rdca", "dcap"):
            # sequencing-timing alternation: GT mode at current releases, DCA on that
            # mode, repeat; execution uses the rule-consistent mode at the final u
            rule_here = rule if isinstance(rule, str) else rule
            u_cur = u_ls.copy()
            term = (lam, inst.T) if strategy == "dcap" else None
            for _a in range(2):
                mode, _ = gt_decode(inst, rule_here, u_cur, yprev, mprev, Z)
                if strategy == "rdca":
                    r = dca(inst, mode, u_cur, yprev, mprev, Z, robust=(LO, HI),
                            ulo=u_prev, uhi=np.full(Jj, Z.max()))
                else:
                    r = dca(inst, mode, u_cur, yprev, mprev, Z,
                            ulo=u_prev, uhi=np.full(Jj, Z.max()), terminal=term)
                u_cur = np.maximum(u_prev, r["u"])
            u = u_cur
            mode = None   # executed mode = rule decoded at the final u (below)
        elif strategy in ("mpc", "mpcp", "mpcd"):
            # pool of random-priority GT modes x release candidates, one-round cost
            # (mpcp adds the convex terminal term lam*T*sum_m b_m to the prediction;
            #  mpcd additionally refines the releases of the top candidates by JSP-DCA)
            rng_pool = np.random.default_rng(1000 * seed + 17 * n + inst.seed)
            best_c = np.inf; best_u, best_mode = u_ls, None
            rels = [0.0, 0.5, 1.0]
            use_term = strategy in ("mpcp", "mpcd")
            top = []            # (cost, uc, mode) for mpcd refinement
            ntop = 5
            for q in range(pool):
                prio = rng_pool.random(Jj * Mm)
                for c in rels:
                    uc = np.maximum(u_prev, Z - inst.P - c * inst.T)
                    m, _ = gt_decode(inst, None, uc, yprev, mprev, Z, priorities=prio)
                    e, y, _ = forward(inst, m, uc, yprev, mprev)
                    cost = jit_cost(y, Z, ALPHA, BETA)
                    if use_term:
                        bm = np.zeros(Mm)
                        for j2 in range(Jj):
                            for k2 in range(Mm):
                                bm[inst.route[j2][k2]] = max(bm[inst.route[j2][k2]], e[j2 * Mm + k2])
                        cost += lam * inst.T * bm.sum()
                    if cost < best_c:
                        best_c, best_u, best_mode = cost, uc, m
                    if strategy == "mpcd":
                        top.append((cost, uc, m))
                # latest-start release as 4th candidate
                uc = np.maximum(u_prev, Z - inst.P)
                m, _ = gt_decode(inst, None, uc, yprev, mprev, Z, priorities=prio)
                e, y, _ = forward(inst, m, uc, yprev, mprev)
                cost = jit_cost(y, Z, ALPHA, BETA)
                if use_term:
                    bm = np.zeros(Mm)
                    for j2 in range(Jj):
                        for k2 in range(Mm):
                            bm[inst.route[j2][k2]] = max(bm[inst.route[j2][k2]], e[j2 * Mm + k2])
                    cost += lam * inst.T * bm.sum()
                if cost < best_c:
                    best_c, best_u, best_mode = cost, uc, m
                if strategy == "mpcd":
                    top.append((cost, uc, m))
            u, mode = best_u, best_mode
            if strategy == "mpcd":
                top.sort(key=lambda t: t[0])
                seen = set(); cand = []
                for cst, uc, m in top:
                    key = tuple(m.machine_pred)
                    if key in seen:
                        continue
                    seen.add(key)
                    cand.append((cst, uc, m))
                    if len(cand) >= ntop:
                        break
                bestJ = np.inf
                for cst, uc, m in cand:
                    r = dca(inst, m, uc, yprev, mprev, Z, ulo=u_prev,
                            uhi=np.full(Jj, Z.max()), terminal=(lam, inst.T))
                    ui = np.maximum(u_prev, r["u"])
                    if r["J"] is not None and r["J"] < bestJ:
                        bestJ, u, mode = r["J"], ui, m
        dec_ms += (time.perf_counter() - t0) * 1000.0
        # ---- fixed-rule mode for non-MPC strategies
        if mode is None:
            mode, _ = gt_decode(inst, rule, u, yprev, mprev, Z)
        # ---- realize round with true durations
        if setting == "noisy":
            pscale = None
            pr = inst.p * rng.uniform(LO, HI, size=inst.p.shape)
        else:
            pr = inst.p
        class PInst:
            pass
        pinst = PInst(); pinst.J = inst.J; pinst.M = inst.M
        pinst.route = inst.route; pinst.p = pr; pinst.P = inst.P; pinst.T = inst.T
        e, y, _ = forward(pinst, mode, u, yprev, mprev)
        total += jit_cost(y, Z, ALPHA, BETA)
        # binding statistic: release later than previous batch completion
        for j in range(Jj):
            bind += 1 if u[j] > 1e-9 + yprev[j] else 0
            bind_tot += 1
        # state update
        yprev = y.copy()
        e_prev = e.copy()
        for m_i in range(Mm):
            ops = [j * Mm + k for j in range(Jj) for k in range(Mm)
                   if inst.route[j][k] == m_i]
            mprev[m_i] = max(e_prev[o] for o in ops)
        u_prev = u.copy()
    return total, dec_ms / NROUNDS, bind / max(bind_tot, 1)

# tuning: rule + offset (strategies const with offsets; use exact realized = nominal)
best_rule, best_off, best_v = None, 0.0, np.inf
for rule in RULES:
    for off in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]:
        vals = [episode(i, "const", rule, off)[0] for i in tune_insts]
        v = np.mean(vals)
        if v < best_v:
            best_v, best_rule, best_off = v, rule, off
print(f"[{tag}] tuned rule={best_rule} offset={best_off}T (tune cost {best_v:.0f})", flush=True)

# tuning of the terminal weight lambda and of the DCA dispatching rule
# (the DCA strategies get their own rule, tuned like the const controller's)
best_rule_dca, best_lam, best_v = None, 0.1, np.inf
for rule in RULES:
    vals = [episode(i, "dcap", rule, lam=0.1)[0] for i in tune_insts]
    v = np.mean(vals)
    if v < best_v:
        best_v, best_rule_dca = v, rule
best_v = np.inf
for lam in [0.02, 0.05, 0.1, 0.2, 0.5]:
    vals = [episode(i, "dcap", best_rule_dca, lam=lam)[0] for i in tune_insts]
    v = np.mean(vals)
    print(f"[{tag}] rule_dca={best_rule_dca} lam={lam}: tune cost {v:.0f}", flush=True)
    if v < best_v:
        best_v, best_lam = v, lam
LAM = best_lam
print(f"[{tag}] tuned rule_dca={best_rule_dca} lambda={LAM}", flush=True)

strategies = [("const", best_rule, best_off), ("latest", best_rule, 0.0),
             ("dca", best_rule_dca, best_off), ("dcap", best_rule_dca, best_off)]
if setting == "noisy":
    strategies.append(("rdca", best_rule_dca, best_off))
strategies.append(("mpc", best_rule_dca, best_off))
strategies.append(("mpcp", best_rule_dca, best_off))
strategies.append(("mpcd", best_rule_dca, best_off))
import os as _os
_only = _os.environ.get("STRATS")
if _only:
    keep = set(_only.split(","))
    strategies = [s for s in strategies if s[0] in keep]
POOL = 100

_fname = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "results", f"e4_{tag}{PART}.json")
out = {"rule": best_rule, "offset": best_off, "rule_dca": best_rule_dca,
       "setting": setting, "lam": LAM,
       "J": J, "M": M, "costs": {}, "times": {}, "bind": {}}
if _os.path.exists(_fname):
    import json as _json
    with open(_fname) as f:
        _prev = _json.load(f)
    for k in ("costs", "times", "bind"):
        out[k].update(_prev.get(k, {}))
    for k in ("rule", "offset", "rule_dca", "lam"):
        out[k] = _prev.get(k, out[k])
for strat, rule_s, off_s in strategies:
    costs = np.zeros((IEND - ISTART, NNOISE))
    times = []; binds = []
    for ii, i in enumerate(range(ISTART, IEND)):
        inst = test_insts[i]
        for r in range(NNOISE):
            seed = i * 101 + r
            c, ms, bf = episode(inst, strat, rule_s, off_s, seed=seed, pool=POOL, lam=LAM)
            costs[ii, r] = c
            times.append(ms); binds.append(bf)
    out["costs"][strat] = costs.tolist()   # overwrite (resume-safe)
    out["times"][strat] = float(np.mean(times))
    out["bind"][strat] = float(np.mean(binds))
    print(f"[{tag}] {strat}: mean {np.mean(costs):.1f} +/- {1.96*np.std(costs)/np.sqrt(costs.size):.1f} "
          f"| dec {out['times'][strat]:.1f} ms/round | bind {out['bind'][strat]*100:.0f}%", flush=True)
    save(f"e4_{tag}{PART}.json", out)   # incremental save per strategy

# Cluster bootstrap: the independent units are job-shop instances. For noisy
# settings, average the nested duration realizations within each instance before
# resampling the 40 instance clusters. Never resample the instance-noise pairs as
# if they were independent observations.
if "const" in out["costs"] and len(out["costs"].get("const", [])) == (IEND - ISTART):
    ref_arr = np.asarray(out["costs"]["const"], dtype=float).reshape(IEND - ISTART, NNOISE)
    ref = ref_arr.mean(axis=1)
    rr = np.random.default_rng(20261215 + J * 100 + M + (1 if setting == "noisy" else 0))
    n_cluster = ref.size
    picks = rr.integers(0, n_cluster, size=(10000, n_cluster))
    out["boot_cluster"] = {"unit": "job-shop instance; noise draws averaged within instance",
                           "replicates": 10000, "paired_difference_vs_const": {}}
    for strat in out["costs"]:
        if strat == "const":
            continue
        x_arr = np.asarray(out["costs"][strat], dtype=float).reshape(n_cluster, NNOISE)
        x = x_arr.mean(axis=1)
        diffs = ref - x
        bs = diffs[picks].mean(axis=1)
        out["boot_cluster"]["paired_difference_vs_const"][strat] = {
            "mean": float(diffs.mean()),
            "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
        }
    save(f"e4_{tag}{PART}.json", out)
else:
    save(f"e4_{tag}{PART}.json", out)
