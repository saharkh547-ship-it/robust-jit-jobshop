"""Exact MILP reference for the fixed-mode, release-date JIT problem.

The max-plus recursion is first reduced to y_j(u)=max(c_{j0}, max_i(c_{ji}+u_i)).
Binary variables select an active affine branch for each job completion. The model
is an exact mixed-integer linear formulation on a bounded release box.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def completion_affine_terms(inst, mode, yprev, mprev, pscale=1.0):
    """Return c0[j], C[j,i] with y_j(u)=max(c0[j], max_i(C[j,i]+u_i))."""
    J, M = inst.J, inst.M
    p = np.asarray(inst.p, dtype=float) * np.asarray(pscale, dtype=float)
    if p.ndim == 0:
        p = inst.p * float(p)
    path_c = np.full(J * M, -np.inf, dtype=float)
    path_u = np.full((J * M, J), -np.inf, dtype=float)
    mpred = mode.machine_pred

    for op in mode.topo:
        j, k = divmod(op, M)
        machine = inst.route[j][k]
        cval = -np.inf
        uval = np.full(J, -np.inf, dtype=float)
        if k > 0:
            pred = op - 1
            cval = max(cval, path_c[pred])
            uval = np.maximum(uval, path_u[pred])
        pred = mpred[op]
        if pred >= 0:
            cval = max(cval, path_c[pred])
            uval = np.maximum(uval, path_u[pred])
        else:
            cval = max(cval, float(mprev[machine]))
        if k == 0:
            cval = max(cval, float(yprev[j]))
            uval[j] = max(uval[j], 0.0)
        path_c[op] = cval + p[j, k]
        path_u[op] = uval + p[j, k]

    c0 = path_c[np.arange(J) * M + (M - 1)]
    C = path_u[np.arange(J) * M + (M - 1)]
    return c0, C


def solve_jit_milp(inst, mode, yprev, mprev, Z, ulo=None, uhi=None,
                   alpha=1.0, beta=3.0, time_limit=10.0, mip_rel_gap=0.0):
    """Solve fixed-mode JIT release optimization exactly, subject to MILP tolerance.

    Returns a dictionary with the incumbent, objective, dual bound, gap, and
    termination status. A global certificate is reported only when SciPy/HiGHS
    returns status 0 (optimal).
    """
    J = inst.J
    Z = np.asarray(Z, dtype=float)
    if ulo is None:
        ulo = np.zeros(J)
    if uhi is None:
        uhi = np.full(J, float(np.max(Z)))
    ulo = np.asarray(ulo, dtype=float)
    uhi = np.asarray(uhi, dtype=float)
    c0, C = completion_affine_terms(inst, mode, yprev, mprev)

    # Build a finite list of branches for each job: (coefficient, release index).
    branches = []
    y_upper = np.empty(J)
    for j in range(J):
        b = []
        if np.isfinite(c0[j]):
            b.append((float(c0[j]), -1))
        for i in range(J):
            if np.isfinite(C[j, i]):
                b.append((float(C[j, i]), i))
        if not b:
            raise ValueError(f"No finite max-plus path for completion of job {j}")
        branches.append(b)
        vals = [c for c, i in b] + [c + uhi[i] for c, i in b if i >= 0]
        y_upper[j] = max(vals)

    # Variables: u[J], y[J], E[J], T[J], then one binary per affine branch.
    off_u = 0
    off_y = J
    off_E = 2 * J
    off_T = 3 * J
    off_z = 4 * J
    z_index = []
    nvar = off_z
    for b in branches:
        ids = list(range(nvar, nvar + len(b)))
        z_index.append(ids)
        nvar += len(b)

    c_obj = np.zeros(nvar)
    c_obj[off_E:off_E + J] = alpha
    c_obj[off_T:off_T + J] = beta
    integrality = np.zeros(nvar, dtype=int)
    lb = np.full(nvar, -np.inf)
    ub = np.full(nvar, np.inf)
    lb[off_u:off_u + J] = ulo
    ub[off_u:off_u + J] = uhi
    lb[off_y:off_y + J] = 0.0
    ub[off_y:off_y + J] = y_upper
    lb[off_E:off_E + J] = 0.0
    lb[off_T:off_T + J] = 0.0
    for ids in z_index:
        integrality[ids] = 1
        lb[ids] = 0.0
        ub[ids] = 1.0

    rows, cols, vals = [], [], []
    row_lb, row_ub = [], []
    r = 0

    def add(coeffs, low=-np.inf, high=np.inf):
        nonlocal r
        for col, value in coeffs:
            rows.append(r); cols.append(col); vals.append(float(value))
        row_lb.append(float(low)); row_ub.append(float(high)); r += 1

    for j, b in enumerate(branches):
        ids = z_index[j]
        # Exactly one branch is selected.
        add([(q, 1.0) for q in ids], low=1.0, high=1.0)
        # All affine candidates are lower bounds on y_j.
        for coeff, root in b:
            if root >= 0:
                add([(off_u + root, 1.0), (off_y + j, -1.0)], high=-coeff)
            else:
                add([(off_y + j, -1.0)], high=-coeff)
        # The selected branch is also an upper bound. The big-M values are
        # calculated from the release box, so inactive branches are nonbinding.
        for (coeff, root), z in zip(b, ids):
            if root >= 0:
                big_m = max(0.0, y_upper[j] - (coeff + ulo[root])) + 1e-9
                # y_j - u_root + M z <= coeff + M
                add([(off_y + j, 1.0), (off_u + root, -1.0), (z, big_m)],
                    high=coeff + big_m)
            else:
                big_m = max(0.0, y_upper[j] - coeff) + 1e-9
                add([(off_y + j, 1.0), (z, big_m)], high=coeff + big_m)
        # E_j >= Z_j-y_j and T_j >= y_j-Z_j.
        add([(off_E + j, -1.0), (off_y + j, -1.0)], high=-Z[j])
        add([(off_y + j, 1.0), (off_T + j, -1.0)], high=Z[j])

    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    constraints = LinearConstraint(A, np.asarray(row_lb), np.asarray(row_ub))
    res = milp(c_obj, integrality=integrality, bounds=Bounds(lb, ub),
               constraints=constraints,
               options={"time_limit": float(time_limit),
                        "mip_rel_gap": float(mip_rel_gap), "disp": False})
    incumbent = None
    objective = None
    if res.x is not None:
        incumbent = np.asarray(res.x[off_u:off_u + J], dtype=float)
        objective = float(res.fun)
    dual_bound = getattr(res, "mip_node_count", None)
    # SciPy's OptimizeResult exposes mip_gap and mip_dual_bound for MILP.
    mip_gap = getattr(res, "mip_gap", np.nan)
    mip_dual_bound = getattr(res, "mip_dual_bound", np.nan)
    return {
        "success": bool(res.status == 0),
        "status": int(res.status),
        "message": str(res.message),
        "u": incumbent,
        "fun": objective,
        "mip_gap": float(mip_gap) if mip_gap is not None else np.nan,
        "mip_dual_bound": float(mip_dual_bound) if mip_dual_bound is not None else np.nan,
        "nodes": int(getattr(res, "mip_node_count", -1) or -1),
    }
