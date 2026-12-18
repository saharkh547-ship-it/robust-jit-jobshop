"""Exact local-optimality certificate for the fixed-mode JIT release problem.

Implements the inclusion test of Theorem `thm:localopt`:

    dH(u*)  subset of  dG(u*) + N_U(u*).

Both sides are polyhedral.  For the JIT decomposition
    H(u) = sum_j alpha_j y_j(u),           dH(u*) = sum_j alpha_j conv{e_r : r in R_j(u*)}
    G(u) = sum_j (alpha_j+beta_j) max{y_j(u), Z_j},
dH(u*) is the convex hull of the finitely many extreme path-root selections
    h = sum_j alpha_j e_{r_j},   r_j in R_j(u*),
where R_j(u*) collects the roots of the affine candidates attaining y_j(u*)
(Lemma `lem:Jplus1`).  Because Q := dG(u*) + N_U(u*) is convex,

    dH(u*) subset of Q   <=>   every selection sum lies in Q,

so the exact certificate reduces to one small LP per distinct selection sum.
"""
import itertools
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from core import forward, jit_cost
from milp_reference import completion_affine_terms


# ---------------------------------------------------------------- active roots

def active_roots(inst, mode, u, yprev, mprev, pscale=1.0, tol=1e-6):
    """Per-job sets R_j of active affine-candidate roots at u.

    Root encoding: 0 = constant root, i+1 = release coordinate i.
    A candidate is active if its value is within `tol` of the completion date.
    """
    c0, C = completion_affine_terms(inst, mode, yprev, mprev, pscale=pscale)
    _, y, _ = forward(inst, mode, u, yprev, mprev, pscale=pscale)
    J = inst.J
    u = np.asarray(u, dtype=float)
    sets = []
    for j in range(J):
        cand = []
        if np.isfinite(c0[j]):
            cand.append((float(c0[j]), 0))
        for i in range(J):
            if np.isfinite(C[j, i]):
                cand.append((float(C[j, i]) + float(u[i]), i + 1))
        if not cand:
            raise ValueError(f"job {j} has no finite affine candidate")
        best = max(v for v, _ in cand)
        tolv = tol * max(1.0, abs(best))
        sets.append(sorted({r for v, r in cand if v >= best - tolv}))
    return sets, np.asarray(y, dtype=float)


def _vj_sets(R, y, Z, kink_tol=1e-7):
    """Vertex sets of the summands C_j(u*) of dG (unit-vector indices, 0 = zero vector)."""
    V = []
    for j in range(len(R)):
        if y[j] > Z[j] + kink_tol * max(1.0, abs(Z[j])):
            V.append([r for r in R[j]])
        elif y[j] < Z[j] - kink_tol * max(1.0, abs(Z[j])):
            V.append([0])
        else:
            V.append([0] + [r for r in R[j]])
    return V


# ---------------------------------------------------------------- selections

def enumerate_selections(R, alpha, cap_total=2_000_000):
    """Distinct selection sums h = sum_j alpha_j e_{r_j}.

    Returns (list of h vectors, raw count, status).  Status 'cap' means the
    raw product exceeded `cap_total` and the certificate is not enumerated.
    """
    jobs = [j for j in range(len(R)) if alpha[j] > 0]
    n_raw = 1
    for j in jobs:
        n_raw *= len(R[j])
    if n_raw > cap_total:
        return None, n_raw, "cap"
    seen = {}
    for combo in itertools.product(*[R[j] for j in jobs]):
        h = np.zeros(len(R))
        for j, r in zip(jobs, combo):
            if r >= 1:
                h[r - 1] += alpha[j]
        key = tuple(np.round(h, 9))
        if key not in seen:
            seen[key] = h
    return list(seen.values()), n_raw, "ok"


# ---------------------------------------------------------------- membership LP

def membership_lp(h, V, alpha, beta, u, ulo, uhi, bound_tol=1e-7):
    """Distance from h to Q = dG(u*) + N_U(u*).

    Minimizes ||h - sum_j (a_j+b_j) w_j - n||_1 subject to
    w_j in conv(V_j) and n in the normal cone of the box at u*.
    Returns the optimal 1-norm residual (0 within tolerance => h in Q).
    """
    J = len(h)
    nlam = sum(len(v) for v in V)
    # variables: [lam (nlam), n (J), s (J), t (J)]
    off_lam, off_n, off_s, off_t = 0, nlam, nlam + J, nlam + 2 * J
    nvar = nlam + 3 * J
    rows, cols, vals = [], [], []
    bub = []
    r = 0

    def add(coefs, ub):
        nonlocal r
        for c, v in coefs:
            if v != 0.0:
                rows.append(r); cols.append(c); vals.append(v)
        bub.append(ub); r += 1

    # equality: sum_j (a_j+b_j) sum_v lam_jv vec(v) + n + s = h  (as two inequalities)
    for i in range(J):
        coefs = []
        pos = 0
        for j in range(J):
            w = float(alpha[j] + beta[j])
            for vidx, v in enumerate(V[j]):
                if v >= 1 and (v - 1) == i:
                    coefs.append((off_lam + pos + vidx, w))
            pos += len(V[j])
        coefs += [(off_n + i, 1.0), (off_s + i, 1.0)]
        add(coefs + [(-1.0 * 0, 0.0)] if False else coefs, float(h[i]))   # <= h_i
        add([(c, -v) for c, v in coefs], -float(h[i]))                    # <= -h_i
    # simplex: sum_v lam_jv = 1
    for j in range(J):
        pos = off_lam + sum(len(V[jj]) for jj in range(j))
        add([(pos + vidx, 1.0) for vidx in range(len(V[j]))], 1.0)
        add([(pos + vidx, -1.0) for vidx in range(len(V[j]))], -1.0)
    # t >= s, t >= -s
    for i in range(J):
        add([(off_t + i, 1.0), (off_s + i, -1.0)], 0.0)
        add([(off_t + i, 1.0), (off_s + i, 1.0)], 0.0)

    c = np.zeros(nvar)
    c[off_t:off_t + J] = 1.0
    bounds = [(0.0, None)] * nlam
    for i in range(J):
        at_lo = u[i] <= ulo[i] + bound_tol * max(1.0, abs(ulo[i]))
        at_hi = u[i] >= uhi[i] - bound_tol * max(1.0, abs(uhi[i]))
        if at_lo and not at_hi:
            bounds.append((None, 0.0))       # n_i <= 0
        elif at_hi and not at_lo:
            bounds.append((0.0, None))       # n_i >= 0
        elif at_lo and at_hi:
            bounds.append((None, None))      # degenerate box
        else:
            bounds.append((0.0, 0.0))        # interior
    bounds += [(None, None)] * J + [(0.0, None)] * J
    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar))
    res = linprog(c, A_ub=A, b_ub=np.array(bub), bounds=bounds, method="highs")
    if not res.success:
        return np.inf
    return float(res.fun)


# ---------------------------------------------------------------- certificate

def certificate(inst, mode, u, yprev, mprev, Z, alpha=None, beta=None,
                ulo=None, uhi=None, pscale=1.0, root_tol=1e-6, kink_tol=1e-7,
                lp_tol=1e-6, cap_total=2_000_000):
    """Exact local-optimality test at u* for the nominal JIT problem.

    Returns a dict with:
      status: 'local' | 'not_local' | 'not_enumerated'
      n_selections, n_raw_selections, time_s, max_residual, first_failing_h
    """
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
    sels, n_raw, status = enumerate_selections(R, alpha, cap_total=cap_total)
    if status == "cap":
        return {"status": "not_enumerated", "n_raw_selections": int(n_raw),
                "n_selections": None, "time_s": time.perf_counter() - t0,
                "max_residual": None, "first_failing_h": None,
                "root_set_sizes": [len(r) for r in R]}
    max_res, worst_h = 0.0, None
    for h in sels:
        res = membership_lp(h, V, alpha, beta, u, ulo, uhi)
        if res > max_res:
            max_res, worst_h = res, h
        if res > lp_tol:
            return {"status": "not_local", "n_raw_selections": int(n_raw),
                    "n_selections": len(sels),
                    "time_s": time.perf_counter() - t0,
                    "max_residual": res, "first_failing_h": worst_h.tolist(),
                    "root_set_sizes": [len(r) for r in R]}
    return {"status": "local", "n_raw_selections": int(n_raw),
            "n_selections": len(sels), "time_s": time.perf_counter() - t0,
            "max_residual": max_res, "first_failing_h": None,
            "root_set_sizes": [len(r) for r in R]}


# ---------------------------------------------------------------- validation

def perturbation_test(inst, mode, u, yprev, mprev, Z, alpha=None, beta=None,
                      ulo=None, uhi=None, n_dir=500, seed=0, max_step=None):
    """Random-direction descent search from u. Returns (best F, best u, found_improvement).

    `max_step` bounds the step length; small values test the local-minimum
    property (matching the certificate), large values probe for escapes.
    """
    J = inst.J
    u = np.asarray(u, dtype=float)
    Z = np.asarray(Z, dtype=float)
    alpha = np.full(J, 1.0) if alpha is None else np.asarray(alpha, float)
    beta = np.full(J, 3.0) if beta is None else np.asarray(beta, float)
    if ulo is None:
        ulo = np.zeros(J)
    if uhi is None:
        uhi = np.full(J, float(np.max(Z)))
    _, y, _ = forward(inst, mode, u, yprev, mprev)
    F0 = jit_cost(y, Z, alpha, beta)
    best, best_u = F0, u.copy()
    rng = np.random.default_rng(seed)
    steps = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
    if max_step is not None:
        steps = tuple(s for s in steps if s <= max_step)
    for _ in range(n_dir):
        v = rng.uniform(-1.0, 1.0, size=J)
        nv = float(np.linalg.norm(v))
        if nv < 1e-12:
            continue
        v /= nv
        for s in steps:
            ut = np.clip(u + s * v, ulo, uhi)
            _, yt, _ = forward(inst, mode, ut, yprev, mprev)
            Ft = jit_cost(yt, Z, alpha, beta)
            if Ft < best - 1e-9 * max(1.0, abs(F0)):
                best, best_u = Ft, ut
    return best, best_u, bool(best < F0 - 1e-9 * max(1.0, abs(F0)))
