"""Exact joint worst-case evaluation over the complete processing-time box.

For a FIXED release vector u, we compute

    W(u) = max { F(u; p) :  p_o in [lo * p_hat_o, hi * p_hat_o]  for every op o }

exactly, where F(u;p) is the weighted JIT cost under durations p.  The maximizer
of a piecewise-linear function need not lie at a box vertex (the earliness and
tardiness parts push towards opposite endpoints), so vertex enumeration is not
exact in general.  We instead solve an exact MILP over the max-plus recursion:

  * per operation, one binary per predecessor branch selects the active branch
    of the max (the unselected branches are relaxed with valid big-M constants
    derived from monotone endpoint forward passes);
  * per job, one binary selects earliness or tardiness;
  * durations p are continuous variables inside the box.

The model maximizes alpha*E + beta*T subject to the exact disjunctive
representation of e_o = p_o + max(branches) and E = (Z-y)^+ / T = (y-Z)^+.
"""
import os
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from core import forward, jit_cost


def _endpoint_bounds(inst, mode, u, yprev, mprev, lo, hi):
    """Componentwise lower/upper bounds on every operation completion (monotonicity)."""
    e_lo, _, _ = forward(inst, mode, u, yprev, mprev, pscale=lo)
    e_hi, _, _ = forward(inst, mode, u, yprev, mprev, pscale=hi)
    return e_lo, e_hi


def solve_joint_worstcase(inst, mode, u, yprev, mprev, Z, lo, hi,
                          alpha=1.0, beta=3.0, time_limit=120.0, mip_rel_gap=0.0):
    """Exact maximization of the JIT cost over the interval box.

    Returns dict with 'W' (worst-case value), 'p' (an adversarial duration
    matrix), 'status', 'time_s', 'nodes'.  A certified value is reported only
    for status 0 (optimal).
    """
    t0 = time.perf_counter()
    J, M = inst.J, inst.M
    u = np.asarray(u, dtype=float)
    Z = np.asarray(Z, dtype=float)
    p_hat = np.asarray(inst.p, dtype=float)
    p_lo, p_hi = p_hat * lo, p_hat * hi
    e_lo, e_hi = _endpoint_bounds(inst, mode, u, yprev, mprev, lo, hi)
    mpred = mode.machine_pred
    eps = 1e-9

    # variables: p (JM), e (JM), E (J), T (J), z (binaries), w (J binaries)
    off_p, off_e, off_E, off_T = 0, J * M, 2 * J * M, 2 * J * M + J
    nvar = 2 * J * M + 2 * J
    branches_per_op = []          # list over ops of [(kind, ref)]
    for op in range(J * M):
        j, k = divmod(op, M)
        br = []
        if k > 0:
            br.append(("e", op - 1))
        pr = mpred[op]
        if pr >= 0:
            br.append(("e", pr))
        else:
            br.append(("c", float(mprev[inst.route[j][k]])))
        if k == 0:
            br.append(("c", float(max(yprev[j], u[j]))))
        branches_per_op.append(br)
    off_z = nvar
    z_index = []
    for br in branches_per_op:
        ids = list(range(nvar, nvar + len(br)))
        z_index.append(ids)
        nvar += len(br)
    off_w = nvar
    nvar += J

    c_obj = np.zeros(nvar)
    c_obj[off_E:off_E + J] = -float(alpha)      # maximize alpha E + beta T
    c_obj[off_T:off_T + J] = -float(beta)
    integrality = np.zeros(nvar, dtype=int)
    lb = np.full(nvar, -np.inf)
    ub = np.full(nvar, np.inf)
    lb[off_p:off_p + J * M] = p_lo.ravel()
    ub[off_p:off_p + J * M] = p_hi.ravel()
    lb[off_e:off_e + J * M] = e_lo - eps
    ub[off_e:off_e + J * M] = e_hi + eps
    # terminal completion bounds per job
    y_lo = e_lo[np.arange(J) * M + (M - 1)]
    y_hi = e_hi[np.arange(J) * M + (M - 1)]
    # valid E/T big-M: must cover both Z - y_lo and y_hi - Z
    M2j = np.maximum(Z - y_lo, y_hi - Z) + eps
    for j in range(J):
        lb[off_E + j], ub[off_E + j] = 0.0, M2j[j]
        lb[off_T + j], ub[off_T + j] = 0.0, M2j[j]
    for ids in z_index:
        integrality[ids] = 1
        lb[ids], ub[ids] = 0.0, 1.0
    integrality[off_w:off_w + J] = 1
    lb[off_w:off_w + J], ub[off_w:off_w + J] = 0.0, 1.0

    rows, cols, vals = [], [], []
    row_lb, row_ub = [], []
    r = 0

    def add(coefs, low=-np.inf, high=np.inf):
        nonlocal r
        for col, value in coefs:
            rows.append(r); cols.append(col); vals.append(float(value))
        row_lb.append(float(low)); row_ub.append(float(high)); r += 1

    for op in range(J * M):
        j, k = divmod(op, M)
        ids = z_index[op]
        add([(q, 1.0) for q in ids], low=1.0, high=1.0)
        for (kind, ref), z in zip(branches_per_op[op], ids):
            # e_op >= p_op + branch
            if kind == "e":
                add([(off_e + op, -1.0), (off_p + op, 1.0), (off_e + ref, 1.0)], high=0.0)
                bmin = float(e_lo[ref])
                big_m = e_hi[op] - float(p_lo.ravel()[op]) - bmin + eps
                # e_op - p_op - e_ref + M z <= M
                add([(off_e + op, 1.0), (off_p + op, -1.0), (off_e + ref, -1.0),
                     (z, big_m)], high=big_m)
            else:
                add([(off_e + op, -1.0), (off_p + op, 1.0)], high=-float(ref))
                big_m = e_hi[op] - float(p_lo.ravel()[op]) - ref + eps
                add([(off_e + op, 1.0), (off_p + op, -1.0), (z, big_m)], high=ref + big_m)
    for j in range(J):
        yj = off_e + j * M + (M - 1)
        M1 = float(M2j[j])
        # w=0 (earliness): E <= Z - y (active); w=1: relaxed by M1
        add([(off_E + j, 1.0), (yj, 1.0), (off_w + j, -M1)], high=float(Z[j]))
        add([(off_E + j, 1.0), (off_w + j, M1)], high=M1)
        # w=1 (tardiness): T <= y - Z (active); w=0: relaxed by M1
        add([(off_T + j, 1.0), (yj, -1.0), (off_w + j, M1)], high=-float(Z[j]) + M1)
        add([(off_T + j, 1.0), (off_w + j, -M1)], high=0.0)

    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()  # noqa: E501
    # Presolve is disabled: on a small share of instances the default
    # presolve wrongly prunes box-corner adversarial solutions of this
    # big-M model (verified against exact corner evaluations).
    res = milp(c_obj, integrality=integrality, bounds=Bounds(lb, ub),
               constraints=LinearConstraint(A, np.asarray(row_lb), np.asarray(row_ub)),
               options={"time_limit": float(time_limit),
                        "mip_rel_gap": float(mip_rel_gap),
                        "presolve": False, "disp": False})
    out_debug = None
    if os.environ.get("ADV_DEBUG"):
        out_debug = {"A": A, "row_lb": np.asarray(row_lb),
                     "row_ub": np.asarray(row_ub), "x": res.x,
                     "lb": lb, "ub": ub, "off_p": off_p, "off_e": off_e,
                     "off_E": off_E, "off_T": off_T, "off_w": off_w,
                     "z_index": z_index, "branches": branches_per_op}
    W, p_star = None, None
    W_eval = None
    if res.x is not None:
        W = -float(res.fun)
        p_star = np.asarray(res.x[off_p:off_p + J * M]).reshape(J, M)
        # exact re-evaluation at the adversarial scenario (removes solver slack)
        y_star = _forward_elem(inst, mode, u, yprev, mprev, p_star)
        W_eval = jit_cost(y_star, Z, alpha, beta)
    # self-check: the two common-scale corners are feasible, so the returned
    # value must dominate them (guards against solver pruning errors)
    corner_max = -np.inf
    for sc in (lo, hi):
        _, y_c, _ = forward(inst, mode, u, yprev, mprev, pscale=sc)
        corner_max = max(corner_max, jit_cost(y_c, Z, alpha, beta))
    corner_ok = (W_eval is not None and W_eval >= corner_max - 1e-6 * max(1.0, corner_max))
    return {"W": W_eval if W_eval is not None else W, "W_raw": W, "p": p_star,
            "status": int(res.status),
            "message": str(res.message),
            "corner_max": float(corner_max), "corner_ok": bool(corner_ok),
            "mip_gap": float(getattr(res, "mip_gap", np.nan) or np.nan),
            "mip_dual_bound": float(getattr(res, "mip_dual_bound", np.nan) or np.nan),
            "nodes": int(getattr(res, "mip_node_count", -1) or -1),
            "time_s": time.perf_counter() - t0, "debug": out_debug}


def vertex_enumeration_worstcase(inst, mode, u, yprev, mprev, Z, lo, hi,
                                 alpha=1.0, beta=3.0):
    """Exact max over the 2^{JM} box vertices (feasible only for tiny shops)."""
    J, M = inst.J, inst.M
    best, best_p = -np.inf, None
    idx = np.arange(J * M)
    for mask in range(1 << (J * M)):
        scale = np.where(((mask >> idx) & 1) == 1, hi, lo).astype(float).reshape(J, M)
        y = _forward_elem(inst, mode, u, yprev, mprev, inst.p * scale)
        F = jit_cost(y, Z, alpha, beta)
        if F > best:
            best, best_p = F, inst.p * scale
    return best, best_p


def _forward_elem(inst, mode, u, yprev, mprev, pmat):
    class PInst:
        pass
    pi = PInst()
    pi.J, pi.M, pi.route, pi.p = inst.J, inst.M, inst.route, pmat
    _, y, _ = forward(pi, mode, u, yprev, mprev)
    return y


def sampled_worstcase(inst, mode, u, yprev, mprev, Z, lo, hi, n=5000, seed=0,
                      alpha=1.0, beta=3.0):
    """Random-scenario lower bound on W(u) (plus corner scenarios)."""
    rng = np.random.default_rng(seed)
    best, best_p = -np.inf, None
    cand = [rng.uniform(lo, hi, size=inst.p.shape) for _ in range(n)]
    cand += [np.full(inst.p.shape, lo), np.full(inst.p.shape, hi)]
    for sc in cand:
        y = _forward_elem(inst, mode, u, yprev, mprev, inst.p * sc)
        F = jit_cost(y, Z, alpha, beta)
        if F > best:
            best, best_p = F, inst.p * sc
    return best, best_p
