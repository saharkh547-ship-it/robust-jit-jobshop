"""Unit validation of the DC structure and JSP-DCA on small examples."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from core import (make_instance, gt_decode, forward, jit_cost, dc_parts,
                  jit_cost_rob, robust_cost, dca, multistart_best, quad_cost, build_lp)
from scipy.optimize import linprog

rng = np.random.default_rng(0)
ok = True

# ---- 1. Hand example: 2 jobs, 1 machine, sequence 1->2, p=2 each, Z=10, alpha=beta=1
class FakeInst:
    pass
inst = FakeInst()
inst.J, inst.M = 2, 1
inst.route = [[0], [0]]
inst.p = np.array([[2.0], [2.0]])
inst.P = inst.p.sum(axis=1)
inst.T = 4.0
inst.due = None
mode = type("M", (), {})()
mode.machine_pred = [-1, 0]
mode.topo = [0, 1]
mode.first_on_machine = [1, 0]
u = np.zeros(2); yprev = np.zeros(2); mprev = np.zeros(1)
Z = np.array([10.0, 10.0])
e, y, root = forward(inst, mode, u, yprev, mprev)
assert np.allclose(y, [2.0, 4.0]), y
# at u=0 the max ties between the constant and the release term; any branch is a
# valid subgradient selection, so we only check the values here
F = jit_cost(y, Z, 1.0, 1.0)
assert abs(F - (8 + 6)) < 1e-12, F
# DCA with alpha=beta=1: optimum cost should be 2 (y1 in [8,10] etc.)
r = dca(inst, mode, np.zeros(2), yprev, mprev, Z, alpha=1.0, beta=1.0,
        uhi=np.array([20.0, 20.0]))
print("hand example: F =", r["F"], "u =", r["u"], "iters =", r["iters"])
assert r["F"] <= 2.0 + 1e-6, r["F"]
# reference: multistart
rb = multistart_best(inst, mode, yprev, mprev, Z, seed=1, alpha=1.0, beta=1.0,
                     uhi=np.array([20.0, 20.0]))
print("hand example multistart:", rb["F"])
assert abs(rb["F"] - 2.0) < 1e-6

# ---- 2. DC identity + convexity chords on random instances (nominal, robust, quadratic)
def chord_violation(fn, lo, hi, n=200, seed=0):
    rr = np.random.default_rng(seed)
    worst = -np.inf
    for _ in range(n):
        a = rr.uniform(lo, hi); b = rr.uniform(lo, hi)
        mid = 0.5 * (a + b)
        worst = max(worst, fn(mid) - 0.5 * (fn(a) + fn(b)))
    return worst

sizes = [(3, 3), (5, 4), (8, 5)]
for si, (J, M) in enumerate(sizes):
    inst = make_instance(J, M, seed=100 + si)
    Z = inst.due[0]
    u0 = np.zeros(J); yprev = np.zeros(J); mprev = np.zeros(M)
    mode, _ = gt_decode(inst, "MWKR", u0, yprev, mprev, Z)
    U = Z.max()
    # identity: F = G - H - beta*sum(Z)
    errs, cg, ch = [], [], []
    for t in range(50):
        uu = rng.uniform(0, U, J)
        e, y, root = forward(inst, mode, uu, yprev, mprev)
        F = jit_cost(y, Z)
        G, H = dc_parts(y, Z)
        errs.append(abs(G - H - 3.0 * Z.sum() - F))
    # convexity of G and H as functions of u (via y)
    Gfun = lambda uu: dc_parts(forward(inst, mode, uu, yprev, mprev)[1], Z)[0]
    Hfun = lambda uu: dc_parts(forward(inst, mode, uu, yprev, mprev)[1], Z)[1]
    cg = chord_violation(Gfun, np.zeros(J), np.full(J, U), 100, si)
    ch = chord_violation(Hfun, np.zeros(J), np.full(J, U), 100, si + 50)
    # robust identity: F_rob from two passes vs termwise formula
    rerrs = []
    for t in range(50):
        uu = rng.uniform(0, U, J)
        Fr, ylo, yhi = robust_cost(inst, mode, uu, yprev, mprev, 0.7, 1.3, Z)
        Fr2 = jit_cost_rob(ylo, yhi, Z)
        rerrs.append(abs(Fr - Fr2))
    print(f"size {J}x{M}: identity err {max(errs):.2e} | chord G {cg:+.3f} H {ch:+.3f} | robust {max(rerrs):.2e}")
    assert max(errs) < 1e-9 and cg <= 1e-9 and ch <= 1e-9 and max(rerrs) < 1e-12

# ---- 3. Quadratic decomposition identity on a box (shifted-square device)
# e_j = max(Z,y)-y ; e^2 = 2(P^2+Q^2) - (P+Q)^2 with P = max(Z,y)+s, Q = y  (needs P,Q>=0)
for si, (J, M) in enumerate(sizes):
    inst = make_instance(J, M, seed=200 + si)
    Z = inst.due[0]
    mode, _ = gt_decode(inst, "MWKR", np.zeros(J), np.zeros(J), np.zeros(M), Z)
    U = Z.max()
    qerr = []
    for t in range(50):
        uu = rng.uniform(0, U, J)
        e, y, root = forward(inst, mode, uu, np.zeros(J), np.zeros(M))
        s = max(0.0, -Z.min())
        P = np.maximum(Z, y) + s; Q = y
        e2 = 2 * (P ** 2 + Q ** 2) - (P + Q) ** 2          # = (P-Q)^2 = e^2
        direct = (np.maximum(Z - y, 0)) ** 2
        qerr.append(np.abs(e2 - direct).max())
    print(f"quadratic identity {J}x{M}: {max(qerr):.2e}")
    assert max(qerr) < 1e-8

# ---- 4. LP epigraph correctness: pure tardiness (alpha=0) solved by single LP == multistart
for si, (J, M) in enumerate(sizes[:2]):
    inst = make_instance(J, M, seed=300 + si)
    Z = inst.due[0]
    mode, _ = gt_decode(inst, "SPT", np.zeros(J), np.zeros(J), np.zeros(M), Z)
    U = Z.max()
    h = np.zeros(J)   # H = 0 when alpha = 0
    A, b, c, bounds, _ = build_lp(inst, mode, np.zeros(J), np.zeros(M), 1.0, Z, h, None, None, 0.0, 1.0)
    bounds = list(bounds)
    for j in range(J): bounds[j] = (0.0, U)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    u_lp = res.x[:J]
    _, y_lp, _ = forward(inst, mode, u_lp, np.zeros(J), np.zeros(M))
    F_lp = jit_cost(y_lp, Z, 0.0, 1.0)
    # compare with grid multistart dca with alpha=0 (convex: DCA is one LP)
    rb = multistart_best(inst, mode, np.zeros(J), np.zeros(M), Z, seed=7, alpha=0.0, beta=1.0)
    print(f"pure tardiness LP vs ref {J}x{M}: {F_lp:.6f} vs {rb['F']:.6f}")
    assert abs(F_lp - rb["F"]) < 1e-6 * max(1, abs(F_lp))

print("ALL UNIT CHECKS PASSED")
