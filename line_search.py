"""Exact one-dimensional line search for fixed-mode JIT release objectives."""
import numpy as np
from core import forward, jit_cost
from milp_reference import completion_affine_terms


def exact_line_search(inst, mode, u, d, yprev, mprev, Z, ulo=None, uhi=None,
                      alpha=1.0, beta=3.0, pscale=1.0, atol=1e-10):
    """Minimize F(u+t d) over the feasible box segment 0<=t<=tmax.

    All breakpoints are obtained as pairwise intersections among each job's
    affine completion candidates and its due-date constant. Between consecutive
    breakpoints, every completion and the total earliness-tardiness objective
    are affine, so checking this finite set is exact up to floating-point
    arithmetic.
    """
    u = np.asarray(u, dtype=float)
    d = np.asarray(d, dtype=float)
    Z = np.asarray(Z, dtype=float)
    J = inst.J
    if d.shape != (J,) or u.shape != (J,):
        raise ValueError("u and d must have shape (J,)")
    ulo = np.zeros(J) if ulo is None else np.asarray(ulo, dtype=float)
    uhi = np.full(J, float(np.max(Z))) if uhi is None else np.asarray(uhi, dtype=float)
    if np.any(u < ulo-atol) or np.any(u > uhi+atol):
        raise ValueError("u is outside the release box")
    limits = [np.inf]
    for i in range(J):
        if d[i] > atol:
            limits.append((uhi[i]-u[i])/d[i])
        elif d[i] < -atol:
            limits.append((ulo[i]-u[i])/d[i])
    tmax = max(0.0, min(limits))
    if not np.isfinite(tmax):
        tmax = 0.0

    c0, C = completion_affine_terms(inst, mode, yprev, mprev, pscale=pscale)
    breaks = {0.0, float(tmax)}
    for j in range(J):
        lines = []
        if np.isfinite(c0[j]):
            lines.append((float(c0[j]), 0.0))
        for i in range(J):
            if np.isfinite(C[j, i]):
                lines.append((float(C[j, i]+u[i]), float(d[i])))
        # The due date is another affine branch of the total JIT loss.
        lines.append((float(Z[j]), 0.0))
        for a in range(len(lines)):
            c_a, m_a = lines[a]
            for b in range(a+1, len(lines)):
                c_b, m_b = lines[b]
                den = m_a-m_b
                if abs(den) <= atol:
                    continue
                t = (c_b-c_a)/den
                if atol < t < tmax-atol:
                    breaks.add(float(t))
    ordered = sorted(breaks)
    vals = []
    for t in ordered:
        _, y, _ = forward(inst, mode, u+t*d, yprev, mprev, pscale=pscale)
        F = jit_cost(y, Z, alpha=alpha, beta=beta)
        vals.append(float(F))
    idx = int(np.argmin(vals))
    return {"t": float(ordered[idx]), "tmax": float(tmax),
            "objective": float(vals[idx]), "objective_at_zero": float(vals[0]),
            "n_candidates": len(ordered), "breakpoints": ordered,
            "values": vals, "direction": d.tolist()}
