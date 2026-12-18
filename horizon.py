"""Horizon-wide joint release optimization over N repetitive rounds.

All release dates u_j(n), n = 1..N, are optimized jointly for a fixed per-round
machine mode sequence.  Unfolding the N-round max-plus recursion gives one DAG
whose arcs are the within-round job/machine precedences plus the inter-round
job-continuation and machine-availability arcs.  Every completion remains a
maximum of affine terms, each with at most one release root (now indexed by the
pair (job, round)), so the same DC machinery applies:

    total cost  F(U) = sum_n sum_j [ alpha (Z_j(n) - y_j(n))^+ + beta (y_j(n)-Z_j(n))^+ ]
             = G(U) - H(U) - beta sum Z,   H(U) = alpha sum_{n,j} y_j(n)(U),

and each DCA step is a single LP over the 3*N*(J + JM/3)-variable epigraph
formulation.  Monotonicity u_j(n) >= u_j(n-1) is imposed as in the per-round
controllers.
"""
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from core import gt_decode, forward, jit_cost, ALPHA, BETA


def ops_on_machine_lists(inst):
    M = inst.M
    return [[j * inst.M + k for j in range(inst.J) for k in range(inst.M)
             if inst.route[j][k] == m] for m in range(M)]


def machine_avail(e, inst):
    """Machine availability vector after a round with completions e."""
    b = np.zeros(inst.M)
    for m in range(inst.M):
        b[m] = max(e[o] for o in ops_on_machine_lists(inst)[m])
    return b


def forward_multi(inst, modes, U, yprev0=None, mprev0=None, pmat=None):
    """N-round forward pass with fixed per-round modes.

    Root ids: -1 constant, else n*J + j (flat round-major release index).
    """
    N = len(modes)
    J, M = inst.J, inst.M
    U = np.asarray(U, dtype=float).reshape(N, J)
    if yprev0 is None:
        yprev0 = np.zeros(J)
    if mprev0 is None:
        mprev0 = np.zeros(M)
    onm = ops_on_machine_lists(inst)
    e = np.zeros((N, J * M))
    y = np.zeros((N, J))
    root = np.full((N, J * M), -1, dtype=int)
    p = inst.p if pmat is None else pmat
    yprev = np.asarray(yprev0, dtype=float).copy()
    mprev = np.asarray(mprev0, dtype=float).copy()
    prev_root = None
    for n, mode in enumerate(modes):
        mpred, topo = mode.machine_pred, mode.topo
        for op in topo:
            j, k = divmod(op, M)
            pj = p[j, k]
            best_v, best_r = -np.inf, -1
            if k > 0:
                v, r = e[n, op - 1], root[n, op - 1]
                if v > best_v:
                    best_v, best_r = v, r
            pr = mpred[op]
            if pr >= 0:
                v, r = e[n, pr], root[n, pr]
            else:
                if n == 0:
                    v, r = mprev[inst.route[j][k]], -1
                else:
                    v, r = -np.inf, -1
                    for o2 in onm[inst.route[j][k]]:
                        v2, r2 = e[n - 1, o2], root[n - 1, o2]
                        if v2 > v or (v2 == v and r2 >= 0 and r < 0):
                            v, r = v2, r2
            if v > best_v:
                best_v, best_r = v, r
            if k == 0:
                v = yprev[j]
                r = -1 if n == 0 else prev_root[j * M + M - 1]
                if v > best_v:
                    best_v, best_r = v, r
                v, r = U[n, j], n * J + j
                if v >= best_v:
                    best_v, best_r = v, r
            e[n, op] = pj + best_v
            root[n, op] = best_r
        y[n] = e[n, np.arange(J) * M + M - 1]
        yprev = y[n]
        prev_root = root[n]
    return e, y, root


def decode_modes_multi(inst, rule, U, Z, yprev0=None, mprev0=None):
    """Sequentially decode the dispatching rule at U per round (nominal model)."""
    N, J = U.shape[0], inst.J
    U = np.asarray(U, dtype=float).reshape(N, J)
    if yprev0 is None:
        yprev0 = np.zeros(J)
    if mprev0 is None:
        mprev0 = np.zeros(inst.M)
    modes = []
    yprev = np.asarray(yprev0, dtype=float).copy()
    mprev = np.asarray(mprev0, dtype=float).copy()
    for n in range(N):
        mode, _ = gt_decode(inst, rule, U[n], yprev, mprev, Z[n])
        modes.append(mode)
        e, y, _ = forward(inst, mode, U[n], yprev, mprev)
        yprev = y
        mprev = machine_avail(e, inst)
    return modes


def build_lp_multi(inst, modes, Z, h, alpha=ALPHA, beta=BETA):
    """Epigraph LP for one horizon-wide DCA step.

    Variables: [U (N*J, round-major), e (N*J*M), tau (N*J)].
    Returns (A, b, c, n) for linprog; U bounds are set by the caller.
    """
    N = len(modes)
    J, M = inst.J, inst.M
    Z = np.asarray(Z, dtype=float).reshape(N, J)
    onm = ops_on_machine_lists(inst)
    rows, cols, vals, bub = [], [], [], []
    r = 0

    def add(coefs, ub):
        nonlocal r
        for c, v in coefs:
            if v != 0.0:
                rows.append(r); cols.append(c); vals.append(v)
        bub.append(ub); r += 1

    off_U = 0
    off_e = N * J
    off_tau = off_e + N * J * M
    nvar = off_tau + N * J
    for n, mode in enumerate(modes):
        mpred = mode.machine_pred
        eo = off_e + n * J * M          # offset of this round's e block
        eo_prev = off_e + (n - 1) * J * M
        for j in range(J):
            for k in range(M):
                op = j * M + k
                pj = float(inst.p[j, k])
                if k > 0:
                    add([(eo + op, -1.0), (eo + op - 1, 1.0)], -pj)
                pr = mpred[op]
                if pr >= 0:
                    add([(eo + op, -1.0), (eo + pr, 1.0)], -pj)
                else:
                    m_i = inst.route[j][k]
                    if n == 0:
                        add([(eo + op, -1.0)], -pj)          # mprev0 = 0
                    else:
                        for o2 in onm[m_i]:
                            add([(eo + op, -1.0), (eo_prev + o2, 1.0)], -pj)
                if k == 0:
                    add([(eo + op, -1.0), (off_U + n * J + j, 1.0)], -pj)
                    if n == 0:
                        add([(eo + op, -1.0)], -pj)          # yprev0 = 0
                    else:
                        add([(eo + op, -1.0), (eo_prev + j * M + M - 1, 1.0)], -pj)
            # tau epigraph
            add([(off_tau + n * J + j, -1.0), (eo + j * M + M - 1, 1.0)], 0.0)
            add([(off_tau + n * J + j, -1.0)], -float(Z[n, j]))
        # release monotonicity across rounds
        if n > 0:
            for j in range(J):
                add([(off_U + n * J + j, -1.0), (off_U + (n - 1) * J + j, 1.0)], 0.0)
    c = np.zeros(nvar)
    c[off_tau:] = float(alpha + beta)
    c[:N * J] = -np.asarray(h, dtype=float).ravel()
    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar))
    return A, np.array(bub), c, nvar


def total_cost(inst, modes, U, Z, alpha=ALPHA, beta=BETA):
    N = len(modes)
    _, y, _ = forward_multi(inst, modes, U)
    Z = np.asarray(Z, dtype=float).reshape(N, inst.J)
    return float(sum(jit_cost(y[n], Z[n], alpha, beta) for n in range(N)))


def dca_multi_fixed_modes(inst, modes, Z, U0, alpha=ALPHA, beta=BETA,
                          maxit=60, tol=1e-7):
    """Horizon-wide DCA on a fixed mode sequence. Returns (U, F, iters, nlp)."""
    N, J = len(modes), inst.J
    Z = np.asarray(Z, dtype=float).reshape(N, J)
    uhi = np.repeat(Z.max(axis=1), J)                 # per-round Zmax, flat
    ulo = np.zeros(N * J)
    U = np.clip(np.asarray(U0, dtype=float).reshape(N, J), 0.0, None)
    U = np.maximum.accumulate(U, axis=0)               # monotone
    Uflat = np.clip(U.ravel(), ulo, uhi)
    F = total_cost(inst, modes, Uflat.reshape(N, J), Z, alpha, beta)
    it, nlp = 0, 0
    for it in range(1, maxit + 1):
        _, y, root = forward_multi(inst, modes, Uflat.reshape(N, J))
        h = np.zeros(N * J)
        for n in range(N):
            for j in range(J):
                rr_ = root[n, j * inst.M + inst.M - 1]
                if rr_ >= 0:
                    h[rr_] += alpha
        A, b, c, nvar = build_lp_multi(inst, modes, Z, h, alpha, beta)
        bounds = [(ulo[i], uhi[i]) for i in range(N * J)] + [(None, None)] * (nvar - N * J)
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        nlp += 1
        if not res.success:
            break
        Unew = np.maximum.accumulate(
            np.clip(res.x[:N * J], ulo, uhi).reshape(N, J), axis=0)
        Fnew = total_cost(inst, modes, Unew, Z, alpha, beta)
        if Fnew > F - 1e-9:
            break
        dF, Uflat, F = F - Fnew, Unew.ravel(), Fnew
        if dF <= tol * max(1.0, abs(F)):
            break
    return Uflat.reshape(N, J), F, it, nlp


def horizon_solve(inst, Z, N, rule, alpha=ALPHA, beta=BETA, alternations=2,
                  init="both", seed=0):
    """Full horizon controller: mode-timing alternation + horizon-wide DCA.

    Returns dict with U (N x J), predicted cost, timings, LP count.
    `init='both'` returns the better of the zero and latest-start initializations.
    """
    t0 = time.perf_counter()
    Z = np.asarray(Z, dtype=float).reshape(N, inst.J)
    J = inst.J

    def clip_mono(U):
        U = np.clip(U, 0.0, None)
        for n in range(N):
            U[n] = np.minimum(U[n], Z[n].max())
        return np.maximum.accumulate(U, axis=0)

    inits = {"zero": np.zeros((N, J))}
    ls = np.stack([np.clip(Z[n] - inst.P, 0.0, None) for n in range(N)])
    inits["latest"] = clip_mono(ls)
    best = None
    nlp_tot, it_tot = 0, 0
    for name in (["zero", "latest"] if init == "both" else [init]):
        U = inits[name].copy()
        for _ in range(alternations):
            modes = decode_modes_multi(inst, rule, U, Z)
            U, F, it, nlp = dca_multi_fixed_modes(inst, modes, Z, U, alpha, beta)
            nlp_tot += nlp
            it_tot += it
        modes = decode_modes_multi(inst, rule, U, Z)
        F = total_cost(inst, modes, U, Z, alpha, beta)
        if best is None or F < best["predicted"]:
            best = {"U": U, "modes": modes, "predicted": F, "init": name}
    best["time_s"] = time.perf_counter() - t0
    best["nlp"] = nlp_tot
    best["iters"] = it_tot
    best["rule"] = rule
    return best


def episode_openloop(inst, modes, U, setting, seed, lo=0.7, hi=1.3,
                     alpha=ALPHA, beta=BETA):
    """Realize a full episode with pre-fixed modes and releases.

    Replicates the E4 noise protocol exactly: one (J,M) uniform draw per round
    from the episode rng seeded by seed*7919 + inst.seed.
    """
    N = len(modes)
    J, M = inst.J, inst.M
    rng = np.random.default_rng(seed * 7919 + inst.seed)
    U = np.asarray(U, dtype=float).reshape(N, J)
    yprev = np.zeros(J)
    mprev = np.zeros(M)
    total = 0.0
    for n in range(N):
        Z = inst.due[n]
        if setting == "noisy":
            pr = inst.p * rng.uniform(lo, hi, size=inst.p.shape)
        else:
            pr = inst.p
        e_round, y_round, _ = forward_multi(inst, [modes[n]], U[n:n + 1],
                                            yprev0=yprev, mprev0=mprev, pmat=pr)
        y = y_round[0]
        total += jit_cost(y, Z, alpha, beta)
        mprev = machine_avail(e_round[0], inst)
        yprev = y
    return total
