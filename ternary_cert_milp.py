"""Compact ternary-direction MILP for local-optimality certification.

The ternary theorem (sec_dca.tex, Theorem 4.5) shows that, for box release
sets, the certificate maximum has an optimizer d in {-1,0,1}^J. Only
coordinates belonging to a nonlinear active-root / due-date-kink term need
integrality; the remaining coordinates occur linearly and remain continuous.

This implementation uses two binary variables p_i,q_i per coordinate in S,
with d_i=p_i-q_i and p_i+q_i<=1. It therefore has at most 2|S| binaries.
Root index 0 denotes the fixed root and d_0=0; root i+1 denotes release i.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

from cert import active_roots, _vj_sets


def _dir_bounds(u, ulo, uhi, tol):
    lo = np.full(len(u), -1.0)
    hi = np.full(len(u), 1.0)
    for i in range(len(u)):
        at_lo = u[i] <= ulo[i] + tol * max(1.0, abs(ulo[i]))
        at_hi = u[i] >= uhi[i] - tol * max(1.0, abs(uhi[i]))
        if at_lo and at_hi:
            lo[i], hi[i] = 0.0, 0.0
        elif at_lo:
            lo[i] = 0.0
        elif at_hi:
            hi[i] = 0.0
    return lo, hi


def ternary_certificate_milp(inst, mode, u, yprev, mprev, Z, alpha=None, beta=None,
                             ulo=None, uhi=None, pscale=1.0, root_tol=1e-6,
                             kink_tol=1e-7, bound_tol=1e-7, tol=1e-6,
                             time_limit=300.0):
    t0 = time.perf_counter()
    J = inst.J
    u = np.asarray(u, dtype=float)
    Z = np.asarray(Z, dtype=float)
    alpha = np.ones(J) if alpha is None else np.asarray(alpha, dtype=float)
    beta = np.full(J, 3.0) if beta is None else np.asarray(beta, dtype=float)
    if np.any(alpha < 0) or np.any(beta < 0):
        raise ValueError("Earliness and tardiness weights must be nonnegative")
    ulo = np.zeros(J) if ulo is None else np.asarray(ulo, dtype=float)
    uhi = np.full(J, float(np.max(Z))) if uhi is None else np.asarray(uhi, dtype=float)

    R, y = active_roots(inst, mode, u, yprev, mprev, pscale=pscale, tol=root_tol)
    V = _vj_sets(R, y, Z, kink_tol)
    nonlinear = [j for j in range(J) if len(R[j]) >= 2 or len(V[j]) >= 2]
    S = sorted({r for j in nonlinear for r in (R[j] + V[j]) if r >= 1})
    NH = [j for j in range(J) if alpha[j] > 0 and len(R[j]) >= 2]

    # Variables: d(J), g(J), w0(|NH|), w1(|NH|), p(|S|), q(|S|).
    off_d = 0
    off_g = J
    off_w0 = 2 * J
    off_w1 = off_w0 + len(NH)
    off_p = off_w1 + len(NH)
    off_q = off_p + len(S)
    nvar = off_q + len(S)
    nhidx = {j: k for k, j in enumerate(NH)}
    sidx = {i: k for k, i in enumerate(S)}

    lb = np.full(nvar, -np.inf)
    ub = np.full(nvar, np.inf)
    d_lo, d_hi = _dir_bounds(u, ulo, uhi, bound_tol)
    lb[off_d:off_d+J] = d_lo
    ub[off_d:off_d+J] = d_hi
    lb[off_g:off_g+J] = -1.0
    ub[off_g:off_g+J] = 1.0
    if NH:
        lb[off_w0:off_w0+len(NH)] = 0.0
        ub[off_w0:off_w0+len(NH)] = 1.0
        lb[off_w1:off_w1+len(NH)] = 0.0
        ub[off_w1:off_w1+len(NH)] = 1.0
    if S:
        lb[off_p:off_p+len(S)] = 0.0
        ub[off_p:off_p+len(S)] = 1.0
        lb[off_q:off_q+len(S)] = 0.0
        ub[off_q:off_q+len(S)] = 1.0

    integ = np.zeros(nvar, dtype=int)
    if S:
        integ[off_p:off_p+len(S)] = 1
        integ[off_q:off_q+len(S)] = 1

    rows = []
    def dval(r):
        return {} if r == 0 else {off_d + r - 1: 1.0}

    # Link d_i=p_i-q_i and prohibit p_i=q_i=1.
    for i in S:
        k = sidx[i]
        rows.append(({off_d+i-1: 1.0, off_p+k: -1.0, off_q+k: 1.0}, 0.0, 0.0))
        rows.append(({off_p+k: 1.0, off_q+k: 1.0}, -np.inf, 1.0))
        if d_hi[i-1] <= 0.0:
            rows.append(({off_p+k: 1.0}, 0.0, 0.0))
        if d_lo[i-1] >= 0.0:
            rows.append(({off_q+k: 1.0}, 0.0, 0.0))

    # For each j in NH: w0=1 iff at least one active root has d>=0;
    # w1=1 iff at least one active root has d=1 (with ternary d on S).
    for j in NH:
        k = nhidx[j]
        qsum = {}
        psum = {}
        for r in R[j]:
            if r >= 1:
                sk = sidx[r]
                qsum[off_q+sk] = 1.0
                psum[off_p+sk] = -1.0
        c0 = {off_w0+k: 1.0}
        for col, val in qsum.items(): c0[col] = val
        rows.append((c0, -np.inf, float(len(R[j]))))
        c1 = {off_w1+k: 1.0}
        for col, val in psum.items(): c1[col] = val
        rows.append((c1, -np.inf, 0.0))

    # g_j >= max_{v in V_j} d_v.
    for j in range(J):
        for v in V[j]:
            c = {off_g+j: 1.0}
            for col, val in dval(v).items(): c[col] = c.get(col, 0.0) - val
            rows.append((c, 0.0, np.inf))

    A = lil_matrix((len(rows), nvar), dtype=float)
    lo_c = np.empty(len(rows)); hi_c = np.empty(len(rows))
    for i, (coef, lo, hi) in enumerate(rows):
        for col, val in coef.items(): A[i, col] = val
        lo_c[i], hi_c[i] = lo, hi

    # Maximize sum alpha_j max_{r in R_j} d_r - sum (alpha+beta)_j max_{v in V_j}d_v.
    # For jobs outside NH the H maximum is linear: alpha>0 implies |R_j|=1;
    # if alpha=0 the selected root is immaterial.
    c = np.zeros(nvar)
    for j in range(J):
        if j in nhidx:
            k = nhidx[j]
            c[off_w0+k] -= alpha[j]
            c[off_w1+k] -= alpha[j]
            # constant -alpha_j in alpha*(w0+w1-1)
            # handled after solution below.
        else:
            r = R[j][0]
            if r >= 1: c[off_d+r-1] -= alpha[j]
        c[off_g+j] = alpha[j] + beta[j]

    res = milp(c, integrality=integ,
               bounds=Bounds(lb, ub),
               constraints=LinearConstraint(A.tocsr(), lo_c, hi_c),
               options={"time_limit": float(time_limit), "mip_rel_gap": 1e-9})
    elapsed = time.perf_counter() - t0
    if res.x is None:
        return {"status": "unsolved", "value": None, "time_s": elapsed,
                "n_binaries": int(2*len(S)), "n_integer_coordinates": len(S),
                "support_size": len(S), "support": S, "solver_status": int(res.status),
                "root_set_sizes": [len(r) for r in R]}
    const = -sum(alpha[j] for j in NH)
    value = float(-res.fun + const)
    proven = res.status == 0
    d = res.x[off_d:off_d+J]
    status = "local" if (proven and value <= tol) else ("not_local" if value > tol else "unsolved")
    return {"status": status, "value": value, "time_s": elapsed,
            "n_binaries": int(2*len(S)), "n_integer_coordinates": len(S),
            "support_size": len(S), "support": S,
            "n_pair_binaries": int(sum(len(r) for r in R)),
            "binary_reduction": float(1 - (2*len(S))/max(1, sum(len(r) for r in R))),
            "solver_status": int(res.status), "direction": d.tolist(),
            "root_set_sizes": [len(r) for r in R],
            "n_nonlinear_jobs": len(nonlinear), "n_NH": len(NH)}


def ternary_bruteforce_value(inst, mode, u, yprev, mprev, Z, alpha=None, beta=None,
                             ulo=None, uhi=None, pscale=1.0, root_tol=1e-6,
                             kink_tol=1e-7, bound_tol=1e-7, max_patterns=1000000):
    """Exact ternary enumeration on S; greedily optimize coordinates outside S.

    The equality with the continuous certificate follows from the ternary theorem
    and the fact that all coordinates outside S occur only linearly for a box set.
    """
    import itertools
    J = inst.J
    u = np.asarray(u, dtype=float); Z = np.asarray(Z, dtype=float)
    alpha = np.ones(J) if alpha is None else np.asarray(alpha, dtype=float)
    beta = np.full(J, 3.0) if beta is None else np.asarray(beta, dtype=float)
    ulo = np.zeros(J) if ulo is None else np.asarray(ulo, dtype=float)
    uhi = np.full(J, float(np.max(Z))) if uhi is None else np.asarray(uhi, dtype=float)
    R, y = active_roots(inst, mode, u, yprev, mprev, pscale=pscale, tol=root_tol)
    V = _vj_sets(R, y, Z, kink_tol)
    nonlinear = [j for j in range(J) if len(R[j]) >= 2 or len(V[j]) >= 2]
    S = sorted({r for j in nonlinear for r in (R[j] + V[j]) if r >= 1})
    if 3**len(S) > max_patterns:
        return {"status":"cap", "support_size":len(S), "support":S}
    dlo, dhi = _dir_bounds(u, ulo, uhi, bound_tol)
    outside = [i for i in range(J) if i+1 not in S]
    coeff = np.zeros(J)
    for j in range(J):
        if len(R[j]) == 1 and len(V[j]) == 1:
            r, v = R[j][0], V[j][0]
            if r >= 1: coeff[r-1] += alpha[j]
            if v >= 1: coeff[v-1] -= alpha[j] + beta[j]
    best = -np.inf; bestd = None
    for vals in itertools.product((-1.0,0.0,1.0), repeat=len(S)):
        d = np.zeros(J)
        allowed = True
        for i,val in zip(S, vals):
            if val < dlo[i-1]-1e-10 or val > dhi[i-1]+1e-10:
                allowed = False; break
            d[i-1] = val
        if not allowed: continue
        for i in outside:
            d[i] = dhi[i] if coeff[i] > 0 else (dlo[i] if coeff[i] < 0 else 0.0)
        dv = np.r_[0.0,d]
        val = sum(alpha[j]*max(dv[r] for r in R[j]) - (alpha[j]+beta[j])*max(dv[v] for v in V[j]) for j in range(J))
        if val > best:
            best, bestd = float(val), d.copy()
    return {"status":"ok", "value":best, "direction":bestd.tolist(),
            "support_size":len(S), "support":S, "patterns_checked":3**len(S)}
