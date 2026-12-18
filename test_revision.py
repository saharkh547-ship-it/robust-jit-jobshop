"""Validation tests for cert.py, adversarial.py, horizon.py, benchdata.py."""
import sys, os, time, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from core import (make_instance, gt_decode, forward, jit_cost, dca, Instance,
                  ALPHA, BETA)
from expcommon import setup_round
from cert import certificate, active_roots, perturbation_test
from adversarial import (solve_joint_worstcase, vertex_enumeration_worstcase,
                         sampled_worstcase, _forward_elem)
from horizon import (forward_multi, decode_modes_multi, horizon_solve,
                     total_cost, episode_openloop, machine_avail)
from benchdata import FT06, LA01, bench_instance, draw_due

ok = 0; bad = 0
def check(name, cond, extra=""):
    global ok, bad
    if cond: ok += 1; print(f"PASS {name} {extra}")
    else: bad += 1; print(f"FAIL {name} {extra}")

# ---------------------------------------------------------------- two-job example
J, M = 2, 1
route = [[0], [0]]
p = np.array([[2.0], [2.0]])
inst = Instance(J, M, route, p, 12.0, p.sum(axis=1), 0, None)
# mode: job1 then job2 on machine 0
machine_pred = [-1, 0]
topo = [0, 1]
first = [1, 0]
class Mode:
    pass
mode = Mode(); mode.machine_pred = machine_pred; mode.topo = topo
mode.first_on_machine = first
Z = np.array([10.0, 10.0])
yprev = np.zeros(2); mprev = np.zeros(1)

# global-min region with unit weights: u1=6, u2<=8
u_star = np.array([6.0, 8.0])
cert = certificate(inst, mode, u_star, yprev, mprev, Z, alpha=np.ones(2), beta=np.ones(2))
check("cert: local at global-min region (unit weights)", cert["status"] == "local", str(cert))

u_bad = np.array([0.0, 0.0])
cert2 = certificate(inst, mode, u_bad, yprev, mprev, Z, alpha=np.ones(2), beta=np.ones(2))
check("cert: not_local at u=0 (unit weights)", cert2["status"] == "not_local", str(cert2["status"]))

_, _, improved = perturbation_test(inst, mode, u_bad, yprev, mprev, Z,
                                   alpha=np.ones(2), beta=np.ones(2), n_dir=50, seed=1)
check("perturbation finds improvement at u=0", improved)

# a kink point: y2 = Z2 = 10 exactly (u1=6, u2=8): y2 = max(8, 8)+2 = 10 = Z2
R, y = active_roots(inst, mode, u_star, yprev, mprev)
check("active roots at optimum", y[0] == 8.0 and y[1] == 10.0, f"y={y}")

# adversarial on the two-job example, alpha=1,beta=3, box [1.4, 2.6] (30%)
lo, hi = 0.7, 1.3
# brute force: y1 = 1.4..2.6+2; grid over p1,p2
best = -np.inf; bestp = None
for p1 in np.linspace(1.4, 2.6, 121):
    for p2 in np.linspace(1.4, 2.6, 121):
        y1 = p1 + u_star[0]
        y2 = max(u_star[1], y1) + p2
        F = jit_cost(np.array([y1, y2]), Z, 1.0, 3.0)
        if F > best: best, bestp = F, (p1, p2)
r = solve_joint_worstcase(inst, mode, u_star, yprev, mprev, Z, lo, hi,
                          alpha=1.0, beta=3.0, time_limit=30.0)
y_at = _forward_elem(inst, mode, u_star, yprev, mprev, np.array([[bestp[0]], [bestp[1]]]))
F_at = jit_cost(y_at, Z, 1.0, 3.0)
check("adversarial MILP >= grid max", r["status"] == 0 and r["W"] >= best - 1e-6,
      f"W={r['W']}, grid={best:.4f}, p*={r['p'].ravel()}")
check("adversarial objective consistent with returned p*",
      abs(jit_cost(_forward_elem(inst, mode, u_star, yprev, mprev, r['p']), Z, 1., 3.) - r['W']) < 1e-6)

# ---------------------------------------------------------------- 3x3 random: cert vs perturbation
rng = np.random.default_rng(7)
n_local = n_notlocal = n_cap = 0
local_violated_small = notlocal_improved_small = 0
escape_from_local = 0
for i in range(20):
    inst3 = make_instance(3, 3, seed=9100 + i)
    Z3, u_ls, yp, mp, mode3 = setup_round(inst3, "SPT")
    r0 = dca(inst3, mode3, np.zeros(3), yp, mp, Z3)
    rl = dca(inst3, mode3, u_ls, yp, mp, Z3)
    ubest = r0["u"] if r0["F"] <= rl["F"] else rl["u"]
    c = certificate(inst3, mode3, ubest, yp, mp, Z3)
    # locality check: small steps only (must not improve if 'local')
    _, _, imp_small = perturbation_test(inst3, mode3, ubest, yp, mp, Z3,
                                        n_dir=200, seed=i, max_step=0.1)
    # escape check: large steps
    _, _, imp_far = perturbation_test(inst3, mode3, ubest, yp, mp, Z3,
                                      n_dir=200, seed=100 + i)
    if c["status"] == "local":
        n_local += 1
        if imp_small: local_violated_small += 1
        if imp_far: escape_from_local += 1
    elif c["status"] == "not_local":
        n_notlocal += 1
        if imp_small: notlocal_improved_small += 1
    else:
        n_cap += 1
check("cert: no small-step violation at certified-local points",
      local_violated_small == 0,
      f"local={n_local}, not_local={n_notlocal}, cap={n_cap}, "
      f"small-step violations={local_violated_small}")
print(f"     [info] escapes (large-step improvements) from certified-local points: "
      f"{escape_from_local}/{n_local}")

# ---------------------------------------------------------------- adversarial on 3x3: MILP vs vertex vs sampled
worst_ok = 0; vertex_strictly_below = 0
for i in range(10):
    inst3 = make_instance(3, 3, seed=4200 + i)
    Z3, u_ls, yp, mp, mode3 = setup_round(inst3, "SPT")
    rl = dca(inst3, mode3, u_ls, yp, mp, Z3)
    u = rl["u"]
    r = solve_joint_worstcase(inst3, mode3, u, yp, mp, Z3, 0.7, 1.3, time_limit=60.0)
    wv, _ = vertex_enumeration_worstcase(inst3, mode3, u, yp, mp, Z3, 0.7, 1.3)
    ws, _ = sampled_worstcase(inst3, mode3, u, yp, mp, Z3, 0.7, 1.3, n=2000, seed=i)
    consistent = abs(jit_cost(_forward_elem(inst3, mode3, u, yp, mp, r["p"]), Z3) - r["W"]) < 1e-6
    if (r["status"] == 0 and r["W"] >= wv - 1e-6 and r["W"] >= ws - 1e-6
            and consistent):
        worst_ok += 1
    if r["W"] > wv + 1e-6:
        vertex_strictly_below += 1
check("adversarial MILP exact & dominates vertex/sample (3x3, 10 insts)",
      worst_ok == 10, f"ok={worst_ok}")
print(f"     [info] vertex max strictly below true worst case on "
      f"{vertex_strictly_below}/10 instances (non-vertex adversarial points)")

# ---------------------------------------------------------------- horizon consistency
Jh, Mh, N = 6, 4, 8
insth = make_instance(Jh, Mh, seed=6000, n_rounds=N)
Zfull = insth.due
U = np.zeros((N, Jh))
for n in range(N):
    U[n] = np.clip(Zfull[n] - insth.P, 0, None)
U = np.maximum.accumulate(U, axis=0)
modes = decode_modes_multi(insth, "FIFO", U, Zfull)
# sequential single-round simulation must equal forward_multi
yp = np.zeros(Jh); mp = np.zeros(Mh); tot_seq = 0.0
e_all, y_all, _ = forward_multi(insth, modes, U)
for n in range(N):
    e1, y1, _ = forward(insth, modes[n], U[n], yp, mp)
    tot_seq += jit_cost(y1, Zfull[n])
    assert np.allclose(e1, e_all[n], atol=1e-9), "forward_multi mismatch"
    yp = y1; mp = machine_avail(e1, insth)
tot_multi = total_cost(insth, modes, U, Zfull)
check("forward_multi == sequential single-round", abs(tot_seq - tot_multi) < 1e-9,
      f"seq={tot_seq:.4f} multi={tot_multi:.4f}")

# horizon solve: descent + open-loop realization consistency (exact)
res = horizon_solve(insth, Zfull, N, "FIFO")
pred = res["predicted"]
real = episode_openloop(insth, res["modes"], res["U"], "exact", seed=0)
check("horizon predicted == exact open-loop realization", abs(pred - real) < 1e-9,
      f"pred={pred:.4f} real={real:.4f} time={res['time_s']:.2f}s nlp={res['nlp']}")

# horizon result must not be worse than executing the per-round latest-start U open-loop
openloop_ls = episode_openloop(insth, modes, U, "exact", seed=0)
check("horizon DCA <= open-loop latest-start", pred <= openloop_ls + 1e-9,
      f"horizon={pred:.2f} ls={openloop_ls:.2f}")

# ---------------------------------------------------------------- benchmark data checks
for spec in (FT06, LA01):
    bi = bench_instance(spec)
    # each job visits each machine exactly once
    good = all(sorted(r) == list(range(spec["M"])) for r in bi.route)
    # machine loads
    check(f"{spec['name']}: routes are permutations", good)
    print(f"     [info] {spec['name']}: max machine load = {bi.machine_load.max():.0f}, "
          f"opt = {spec['opt_makespan']}, T = {bi.T:.1f}")
    # GT decode at zero releases gives a feasible makespan >= opt
    Zb = draw_due(bi, seed=0)
    bi.due = Zb.reshape(1, -1)
    Z0, u_ls, yp, mp, modeb = setup_round(bi, "FIFO")
    e, y, _ = forward(bi, modeb, np.zeros(spec["J"]), yp, mp)
    mk = e.max()
    check(f"{spec['name']}: GT makespan >= optimum", mk >= spec["opt_makespan"] - 1e-9,
          f"GT(FIFO) makespan={mk:.0f} vs opt={spec['opt_makespan']}")

print(f"\n===== {ok} passed, {bad} failed =====")
sys.exit(1 if bad else 0)
