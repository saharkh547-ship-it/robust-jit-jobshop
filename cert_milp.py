"""Enumeration-free local-optimality test for the fixed-mode JIT release problem.

Theorem (local optimality) states  dH(u*) subset of Q := dG(u*) + N_U(u*).
For closed convex Q the l1-distance has the dual form
    dist_1(h, Q) = max_{|d|_inf <= 1} <d,h> - sigma_Q(d),
so that
    max_{h in dH(u*)} dist_1(h, Q) = max_{d in T, |d|_inf<=1}  sigma_H(d) - sigma_G(d),
where T is the tangent cone of the release box at u*,
    sigma_H(d) = sum_j alpha_j max_{r in R_j} d_r         (d_0 := 0),
    sigma_G(d) = sum_j (alpha_j+beta_j) max_{v in V_j} d_v.
The value is >= 0 (d = 0).  u* is a local minimizer iff the value is 0.  The inner maxima
of sigma_H are modelled with one binary per (job, active root); sigma_G enters with a negative
sign and is an LP epigraph.  The model has sum_j |R_j| <= J(J+1) binaries and never enumerates
selections.  A positive optimum returns a direction d with F'(u*; d) = -value < 0.
"""
import time

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

from cert import active_roots, _vj_sets


def certificate_milp(inst, mode, u, yprev, mprev, Z, alpha=None, beta=None,
                     ulo=None, uhi=None, pscale=1.0, root_tol=1e-6, kink_tol=1e-7,
                     bound_tol=1e-7, tol=1e-6, time_limit=300.0):
    t0 = time.perf_counter()
    J = inst.J
    u = np.asarray(u, dtype=float)
    Z = np.asarray(Z, dtype=float)
    alpha = np.full(J, 1.0) if alpha is None else np.asarray(alpha, float)
    beta = np.full(J, 3.0) if beta is None else np.asarray(beta, float)
    if ulo is None:
        ulo = np.zeros(J)
    if uhi is None:
        uhi = np.full(J, float(np.max(Z)))
    R, y = active_roots(inst, mode, u, yprev, mprev, pscale=pscale, tol=root_tol)
    V = _vj_sets(R, y, Z, kink_tol)
    w = alpha + beta

    # variables: d (J), s (J), g (J), z (one per (j, r in R_j))
    zidx = {}
    nz = 0
    for j in range(J):
        for r in R[j]:
            zidx[(j, r)] = nz
            nz += 1
    off_d, off_s, off_g, off_z = 0, J, 2 * J, 3 * J
    nvar = 3 * J + nz

    # bounds on d from tangent cone
    lb = np.full(nvar, -np.inf)
    ub = np.full(nvar, np.inf)
    for i in range(J):
        at_lo = u[i] <= ulo[i] + bound_tol * max(1.0, abs(ulo[i]))
        at_hi = u[i] >= uhi[i] - bound_tol * max(1.0, abs(uhi[i]))
        lo, hi = -1.0, 1.0
        if at_lo:
            lo = 0.0
        if at_hi:
            hi = 0.0
        lb[off_d + i], ub[off_d + i] = lo, hi
    lb[off_s:off_s + J] = -1.0
    ub[off_s:off_s + J] = 1.0
    lb[off_g:off_g + J] = -1.0
    ub[off_g:off_g + J] = 1.0
    lb[off_z:], ub[off_z:] = 0.0, 1.0
    integrality = np.zeros(nvar)
    integrality[off_z:] = 1

    rows = []   # (coef dict, lo, hi)

    def dval(r):
        """Return (coef dict, const) for d_r with d_0 = 0."""
        return ({} if r == 0 else {off_d + r - 1: 1.0})

    # sum_r z_jr = 1
    for j in range(J):
        rows.append(({off_z + zidx[(j, r)]: 1.0 for r in R[j]}, 1.0, 1.0))
    # s_j <= d_r + 2 (1 - z_jr)   ->  s_j - d_r + 2 z_jr <= 2
    for j in range(J):
        for r in R[j]:
            c = {off_s + j: 1.0, off_z + zidx[(j, r)]: 2.0}
            for k, v in dval(r).items():
                c[k] = c.get(k, 0.0) - v
            rows.append((c, -np.inf, 2.0))
    # g_j >= d_v for v in V_j
    for j in range(J):
        for v in V[j]:
            c = {off_g + j: 1.0}
            for k, val in dval(v).items():
                c[k] = c.get(k, 0.0) - val
            rows.append((c, 0.0, np.inf))

    A = lil_matrix((len(rows), nvar))
    lo_c = np.zeros(len(rows))
    hi_c = np.zeros(len(rows))
    for i, (c, lo, hi) in enumerate(rows):
        for k, v in c.items():
            A[i, k] = v
        lo_c[i], hi_c[i] = lo, hi

    # maximize sum alpha_j s_j - sum w_j g_j  <=> minimize negative
    cost = np.zeros(nvar)
    cost[off_s:off_s + J] = -alpha
    cost[off_g:off_g + J] = w
    cons = LinearConstraint(A.tocsr(), lo_c, hi_c)
    res = None
    for presolve, gap in ((True, 1e-9), (False, 1e-9), (False, 1e-7)):
        res = milp(cost, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub),
                   options={"time_limit": float(time_limit), "mip_rel_gap": gap, "presolve": presolve})
        if res.x is not None:
            break
    elapsed = time.perf_counter() - t0
    if res.x is None:
        return {"status": "unsolved", "value": None, "time_s": elapsed,
                "n_binaries": nz, "n_raw_selections": float(np.prod([len(r) for r in R])),
                "milp_status": int(res.status)}
    value = float(-res.fun)
    proven = (res.status == 0)
    d = res.x[off_d:off_d + J]
    status = "local" if (proven and value <= tol) else ("not_local" if value > tol else "unsolved")
    return {"status": status, "value": value, "time_s": elapsed, "n_binaries": nz,
            "n_raw_selections": float(np.prod([len(r) for r in R])),
            "milp_status": int(res.status), "direction": d.tolist(),
            "root_set_sizes": [len(r) for r in R]}
