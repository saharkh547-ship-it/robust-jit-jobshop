"""Core library: max-plus job-shop model, DC structure of just-in-time objectives,
LP-based DCA (JSP-DCA), and baselines (projected subgradient, smoothed Adam).

Model (repetitive job shop, switched max-plus, ASAP execution):
  e_{jk}(n) = p_{jk} + max( e_{j,k-1}(n),  machine predecessor in round n
                             or max_{o on m} e_o(n-1) if first on machine,
                             [k=0]: max( y_j(n-1), u_j(n) )  )
Decision vector of the timing problem: release dates u (per job).
Linear E/T cost:  F(u) = sum_j [ alpha (Z_j - y_j(u))_+ + beta (y_j(u) - Z_j)_+ ]
Exact DC:  G = sum_j (alpha+beta) max(y_j, Z_j),  H = alpha sum_j y_j,  F = G - H - beta*sum Z.
Robust (interval p in [plo*p_hat, phi*p_hat], term-wise worst case):
  F_rob(u) = sum_j [ alpha (Z_j - y_j(u; plo))_+ + beta (y_j(u; phi) - Z_j)_+ ]
  G_rob = sum_j [ alpha max(Z_j, y_j(u; plo)) + beta max(Z_j, y_j(u; phi)) ]
  H_rob = alpha sum_j y_j(u; plo).
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from dataclasses import dataclass, field

# ---------------------------------------------------------------- instances

@dataclass
class Instance:
    J: int
    M: int
    route: list          # route[j][k] = machine of operation (j,k)
    p: np.ndarray        # nominal durations, shape (J, M)
    T: float             # period
    P: np.ndarray        # total work per job
    seed: int = 0
    due: np.ndarray = field(default=None)   # due dates of round 0 (or None)

def make_instance(J, M, seed, n_rounds=1):
    rng = np.random.default_rng(seed)
    route = [list(rng.permutation(M)) for _ in range(J)]
    p = rng.integers(1, 10, size=(J, M)).astype(float)
    load = np.zeros(M)
    for j in range(J):
        for k in range(M):
            load[route[j][k]] += p[j, k]
    T = 1.1 * load.max()
    P = p.sum(axis=1)
    due = np.empty((n_rounds, J))
    for n in range(n_rounds):
        due[n] = n * T + P + rng.uniform(0, T, size=J)
    return Instance(J, M, route, p, T, P, seed, due)

# ---------------------------------------------------------------- modes (GT)

RULES = ["FIFO", "EDD", "LS", "SPT", "MWKR", "MWKRa"]

@dataclass
class Mode:
    machine_pred: list   # machine_pred[op] = op id or -1
    topo: list           # topological order of op ids (op id = j*M + k)
    first_on_machine: list

def gt_decode(inst, rule, u, yprev, mprev, Z=None, rng=None, priorities=None):
    """Giffler-Thompson decode. Returns Mode and completion dates (nominal p).
    Z: due dates of the current round (for EDD / least-slack rules)."""
    J, M, route, p = inst.J, inst.M, inst.route, inst.p
    a = np.maximum(yprev, u)                     # job ready dates
    b = mprev.copy()                             # machine free dates
    next_k = [0] * J
    machine_pred = [-1] * (J * M)
    machine_last = [-1] * M
    topo = []
    e = np.zeros(J * M)
    rem_work = np.zeros(J * M)                   # work after op (inclusive handled by rule)
    for j in range(J):
        tot = p[j].sum()
        for k in range(M):
            rem_work[j * M + k] = tot - p[j, :k + 1].sum()
    for _ in range(J * M):
        best_ect, best_op = np.inf, -1
        est_all = {}
        for j in range(J):
            k = next_k[j]
            if k >= M:
                continue
            m = route[j][k]
            est = max(a[j], b[m])
            ect = est + p[j, k]
            est_all[j] = est
            if ect < best_ect - 1e-12:
                best_ect, best_op = ect, j
        jstar = best_op
        kstar = next_k[jstar]
        mstar = route[jstar][kstar]
        # conflict set: next ops on mstar with est < best_ect
        C = [j for j in est_all
             if route[j][next_k[j]] == mstar and est_all[j] < best_ect - 1e-12]
        if not C:
            C = [jstar]
        if priorities is not None:
            pick = max(C, key=lambda j: priorities[j * M + next_k[j]])
        elif rule == "FIFO":
            pick = min(C, key=lambda j: (est_all[j], j))
        elif rule == "EDD":
            pick = min(C, key=lambda j: ((Z[j] if Z is not None else inst.P[j]), j))
        elif rule == "LS":
            pick = min(C, key=lambda j: ((Z[j] - (est_all[j] + p[j, next_k[j]]
                        + rem_work[j * M + next_k[j]])) if Z is not None else -rem_work[j * M + next_k[j]], j))
        elif rule == "SPT":
            pick = min(C, key=lambda j: (p[j, next_k[j]], j))
        elif rule == "MWKR":
            pick = max(C, key=lambda j: (rem_work[j * M + next_k[j]] + p[j, next_k[j]], -j))
        elif rule == "MWKRa":
            pick = max(C, key=lambda j: (rem_work[j * M + next_k[j]], -j))
        else:
            raise ValueError(rule)
        k = next_k[pick]
        m = route[pick][k]
        op = pick * M + k
        est = max(a[pick], b[m])
        eop = est + p[pick, k]
        e[op] = eop
        machine_pred[op] = machine_last[m]
        machine_last[m] = op
        topo.append(op)
        a[pick] = eop
        b[m] = eop
        next_k[pick] += 1
    first_on_machine = [1 if machine_pred[op] == -1 else 0 for op in range(J * M)]
    return Mode(machine_pred, topo, first_on_machine), e

# ---------------------------------------------------------------- forward pass

def forward(inst, mode, u, yprev, mprev, pscale=1.0, smooth=None):
    """ASAP max-plus forward pass. pscale multiplies nominal durations.
    If smooth=(w,) uses softmax smoothing with window w and returns (e, y, roots, grads);
    otherwise returns e (J*M,), y (J,), root (J*M,) with root[op] = release index or -1."""
    J, M, route, p0 = inst.J, inst.M, inst.route, inst.p
    p = p0 * pscale
    e = np.zeros(J * M)
    root = np.full(J * M, -1, dtype=int)
    if smooth is not None:
        return _forward_smooth(inst, mode, u, yprev, mprev, p, smooth)
    mpred, topo = mode.machine_pred, mode.topo
    for op in topo:
        j, k = divmod(op, M)
        pj = p[j, k]
        # term order: constants first (strict >), then dependent branches (>=),
        # so that ties prefer release/propagated branches in the subgradient
        # selection (any element of the argmax convex hull is admissible).
        best_v = -np.inf; best_r = -1
        if k > 0:
            v = e[op - 1]; r = root[op - 1]
            if v > best_v: best_v, best_r = v, r
        pr = mpred[op]
        if pr >= 0:
            v = e[pr]; r = root[pr]
        else:
            v = mprev[route[j][k]]; r = -1
        if v > best_v: best_v, best_r = v, r
        if k == 0:
            v = yprev[j]
            if v > best_v: best_v, best_r = v, -1
            v = u[j]
            if v >= best_v: best_v, best_r = v, j
        e[op] = pj + best_v
        root[op] = best_r
    y = e[np.arange(J) * M + (M - 1)]
    return e, y, root

def _forward_smooth(inst, mode, u, yprev, mprev, p, w):
    """Smoothed forward pass (softmax with window w) with duals (d e_op / d u)."""
    J, M, route = inst.J, inst.M, inst.route
    mpred, topo = mode.machine_pred, mode.topo
    tau = 1.0 / w
    e = np.zeros(J * M)
    dE = np.zeros((J * M, J))     # d e_op / d u_j  (kept as rows; J is small)
    for op in topo:
        j, k = divmod(op, M)
        pj = p[j, k]
        vals, derivs = [], []     # derivs: (parent_op or -1, u_index or -1)
        if k > 0:
            vals.append(e[op - 1]); derivs.append((op - 1, -1))
        pr = mpred[op]
        if pr >= 0:
            vals.append(e[pr]); derivs.append((pr, -1))
        else:
            vals.append(mprev[route[j][k]]); derivs.append((-1, -1))
        if k == 0:
            vals.append(yprev[j]); derivs.append((-1, -1))
            vals.append(u[j]); derivs.append((-1, j))
        z = np.array(vals)
        m = z.max()
        lse = m + np.log(np.exp(tau * (z - m)).sum()) / tau
        e[op] = pj + lse
        wts = np.exp(tau * (z - lse)); wts /= wts.sum()
        for wt, (pop, uidx) in zip(wts, derivs):
            if wt < 1e-14:
                continue
            if pop >= 0:
                dE[op] += wt * dE[pop]
            if uidx >= 0:
                dE[op, uidx] += wt
    y = e[np.arange(J) * M + (M - 1)]
    dy = dE[np.arange(J) * M + (M - 1)]        # (J, J): dy_i / du_j
    return e, y, dy

# ---------------------------------------------------------------- objectives

ALPHA, BETA = 1.0, 3.0

def jit_cost(y, Z, alpha=ALPHA, beta=BETA):
    return float((alpha * np.maximum(Z - y, 0) + beta * np.maximum(y - Z, 0)).sum())

def dc_parts(y, Z, alpha=ALPHA, beta=BETA):
    G = float(((alpha + beta) * np.maximum(y, Z)).sum())
    H = float(alpha * y.sum())
    return G, H

def robust_cost(inst, mode, u, yprev, mprev, lo, hi, Z, alpha=ALPHA, beta=BETA):
    _, ylo, _ = forward(inst, mode, u, yprev, mprev, pscale=lo)
    _, yhi, _ = forward(inst, mode, u, yprev, mprev, pscale=hi)
    return jit_cost_rob(ylo, yhi, Z, alpha, beta), ylo, yhi

def jit_cost_rob(ylo, yhi, Z, alpha=ALPHA, beta=BETA):
    return float((alpha * np.maximum(Z - ylo, 0) + beta * np.maximum(yhi - Z, 0)).sum())

def quad_cost(y, Z, we=1.0, wt=3.0):
    return float((we * np.maximum(Z - y, 0) ** 2 + wt * np.maximum(y - Z, 0) ** 2).sum())

# ---------------------------------------------------------------- LP-DCA

def build_lp(inst, mode, yprev, mprev, pscale, Z, h, lo, hi, alpha=ALPHA, beta=BETA,
             terminal=None):
    """Build LP data for the DCA subproblem. If lo is None: nominal (single p scale `pscale`).
    Robust: e_lo with scale lo, e_hi with scale hi, h = subgradient of H_rob.
    terminal=(lam, T): convex terminal term lam*T*sum_m sigma_m added to G
    (machine free dates sigma_m >= completion of every op on machine m)."""
    J, M, route, p0 = inst.J, inst.M, inst.route, inst.p
    mpred = mode.machine_pred
    rows, cols, vals, bub = [], [], [], []
    r = 0
    def add(coefs, ub):
        nonlocal r
        for c, v in coefs:
            if v != 0.0:
                rows.append(r); cols.append(c); vals.append(v)
        bub.append(ub); r += 1

    def e_block(off, ps):
        """Variables e_{op} at offset `off`; constraints of the recursion with scale ps."""
        p = p0 * ps
        for j in range(J):
            for k in range(M):
                op = j * M + k
                pj = p[j, k]
                if k > 0:
                    add([(off + op, -1.0), (off + op - 1, 1.0)], -pj)
                pr = mpred[op]
                if pr >= 0:
                    add([(off + op, -1.0), (off + pr, 1.0)], -pj)
                else:
                    add([(off + op, -1.0)], -(mprev[route[j][k]] + pj))
                if k == 0:
                    add([(off + op, -1.0), (j, 1.0)], -pj)          # e >= u + p
                    add([(off + op, -1.0)], -(yprev[j] + pj))        # e >= yprev + p
        return off + J * M

    if lo is None:
        # nominal: x = [u(J), e(JM), tau(J), sig(M)?]
        off_e = J
        nxt = e_block(off_e, pscale)
        off_tau = nxt
        for j in range(J):
            add([(off_tau + j, -1.0), (off_e + j * M + M - 1, 1.0)], 0.0)
            add([(off_tau + j, -1.0)], -Z[j])
        n = off_tau + J
        c = np.zeros(n)
        c[off_tau:off_tau + J] = (alpha + beta)
        c[:J] = -h
        if terminal is not None:
            lam, Tt = terminal
            off_sig = n
            for m_i in range(M):
                for j in range(J):
                    for k in range(M):
                        if inst.route[j][k] == m_i:
                            add([(off_sig + m_i, -1.0), (off_e + j * M + k, 1.0)], 0.0)
            n = off_sig + M
            c = np.append(c, np.full(M, lam * Tt))
        bounds = [(None, None)] * n
        return coo_matrix((vals, (rows, cols)), shape=(r, n)), np.array(bub), c, bounds, off_e
    # robust: x = [u(J), e_lo(JM), e_hi(JM), s(J), t(J)]
    off_lo = J
    off_hi = e_block(off_lo, lo)
    off_s = e_block(off_hi, hi)
    off_t = off_s + J
    for j in range(J):
        add([(off_s + j, -1.0), (off_lo + j * M + M - 1, 1.0)], 0.0)
        add([(off_s + j, -1.0)], -Z[j])
        add([(off_t + j, -1.0), (off_hi + j * M + M - 1, 1.0)], 0.0)
        add([(off_t + j, -1.0)], -Z[j])
    n = off_t + J
    c = np.zeros(n)
    c[off_s:off_s + J] = alpha
    c[off_t:off_t + J] = beta
    c[:J] = -h
    return coo_matrix((vals, (rows, cols)), shape=(r, n)), np.array(bub), c, None, off_lo

def dca(inst, mode, u0, yprev, mprev, Z, robust=None, alpha=ALPHA, beta=BETA,
        ulo=None, uhi=None, maxit=60, tol=1e-7, pscale=1.0, terminal=None):
    """JSP-DCA. robust=None -> nominal; robust=(lo, hi) -> term-wise robust objective.
    terminal=(lam, T) adds the convex terminal term lam*T*sum_m b_m to G (one-round
    look-ahead, in the spirit of non-myopic one-round MPC); DCA then descends the
    augmented objective J = E/T cost + lam*T*sum_m b_m.
    Returns dict with u, F (pure E/T), J (augmented), iters, hist (of J)."""
    J_ = inst.J
    if ulo is None: ulo = np.zeros(J_)
    if uhi is None: uhi = np.full(J_, Z.max())
    ulo = np.maximum(ulo, 0.0); uhi = np.maximum(uhi, ulo + 1e-9)
    u = np.clip(np.asarray(u0, float), ulo, uhi)
    hist = []
    it = 0

    def machine_free(e):
        b = np.zeros(inst.M)
        for j in range(inst.J):
            for k in range(inst.M):
                m_i = inst.route[j][k]
                b[m_i] = max(b[m_i], e[j * inst.M + k])
        return b

    def eval_J(uu):
        e, y, rt = forward(inst, mode, uu, yprev, mprev, pscale=pscale)
        F = jit_cost(y, Z, alpha, beta)
        if terminal is None:
            return F, F, rt
        lam, Tt = terminal
        return F + lam * Tt * machine_free(e).sum(), F, rt

    for it in range(1, maxit + 1):
        Jcur, F, root = eval_J(u)
        hist.append(Jcur)
        h = np.zeros(J_)
        for j in range(J_):
            rj = root[j * inst.M + inst.M - 1]
            if rj >= 0: h[rj] += alpha
        if robust is not None:
            _, ylo, rlo = forward(inst, mode, u, yprev, mprev, pscale=robust[0])
            _, yhi, _ = forward(inst, mode, u, yprev, mprev, pscale=robust[1])
            Jcur = jit_cost_rob(ylo, yhi, Z, alpha, beta)
            if terminal is not None:
                lam, Tt = terminal
                e_lo, _, _ = forward(inst, mode, u, yprev, mprev, pscale=robust[0])
                Jcur += lam * Tt * machine_free(e_lo).sum()
            hist[-1] = Jcur
            h = np.zeros(J_)
            for j in range(J_):
                rj = rlo[j * inst.M + inst.M - 1]
                if rj >= 0: h[rj] += alpha
        A, b, c, bounds, _ = build_lp(inst, mode, yprev, mprev, pscale, Z, h,
                                      None if robust is None else robust[0],
                                      None if robust is None else robust[1], alpha, beta,
                                      terminal=terminal)
        if bounds is None:
            bounds = [(None, None)] * (len(c))
        for j in range(J_):
            bounds[j] = (ulo[j], uhi[j])
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        if not res.success:
            break
        u_new = np.clip(res.x[:J_], ulo, uhi)
        Jnew, F_new, _ = eval_J(u_new)
        if robust is not None:
            Fr, ylo2, yhi2 = robust_cost(inst, mode, u_new, yprev, mprev, robust[0], robust[1], Z, alpha, beta)
            Jnew = Fr
            if terminal is not None:
                lam, Tt = terminal
                e_lo, _, _ = forward(inst, mode, u_new, yprev, mprev, pscale=robust[0])
                Jnew += lam * Tt * machine_free(e_lo).sum()
        if Jnew > Jcur + 1e-9:
            break
        u = u_new
        if abs(Jcur - Jnew) < tol:
            hist.append(Jnew)
            break
    _, F, _ = eval_J(u)
    Jfin = eval_J(u)[0]
    if robust is not None:
        Fr, ylo2, yhi2 = robust_cost(inst, mode, u, yprev, mprev, robust[0], robust[1], Z, alpha, beta)
        F = Fr
        Jfin = Fr
        if terminal is not None:
            lam, Tt = terminal
            e_lo, _, _ = forward(inst, mode, u, yprev, mprev, pscale=robust[0])
            Jfin += lam * Tt * machine_free(e_lo).sum()
    return {"u": u, "F": F, "J": Jfin, "iters": it, "hist": hist, "y": None}

# ---------------------------------------------------------------- baselines

def subgradient(inst, mode, u0, yprev, mprev, Z, step_c, iters=2000,
                robust=None, alpha=ALPHA, beta=BETA, ulo=None, uhi=None, pscale=1.0):
    J = inst.J
    if ulo is None: ulo = np.zeros(J)
    if uhi is None: uhi = np.full(J, Z.max())
    u = np.clip(np.asarray(u0, float), ulo, uhi)
    best = np.inf
    best_u = u.copy()
    for t in range(iters):
        if robust is None:
            _, y, root = forward(inst, mode, u, yprev, mprev, pscale=pscale)
            F = jit_cost(y, Z, alpha, beta)
            g = np.zeros(J)
            for j in range(J):
                rj = root[j * inst.M + inst.M - 1]
                if rj < 0:
                    continue
                g[rj] += beta if y[j] > Z[j] else (-alpha if y[j] < Z[j] else 0.0)
        else:
            _, ylo, rlo = forward(inst, mode, u, yprev, mprev, pscale=robust[0])
            _, yhi, rhi = forward(inst, mode, u, yprev, mprev, pscale=robust[1])
            F = jit_cost_rob(ylo, yhi, Z, alpha, beta)
            g = np.zeros(J)
            for j in range(J):
                if ylo[j] < Z[j]:
                    rj = rlo[j * inst.M + inst.M - 1]
                    if rj >= 0: g[rj] -= alpha
                if yhi[j] > Z[j]:
                    rj = rhi[j * inst.M + inst.M - 1]
                    if rj >= 0: g[rj] += beta
        if F < best:
            best = F
            best_u = u.copy()
        if np.linalg.norm(g) < 1e-12:
            break
        u = np.clip(u - step_c / np.sqrt(t + 1) * g, ulo, uhi)
    if robust is None:
        _, y, _ = forward(inst, mode, u, yprev, mprev, pscale=pscale)
        F = jit_cost(y, Z, alpha, beta)
    else:
        F, _, _ = robust_cost(inst, mode, u, yprev, mprev, robust[0], robust[1], Z, alpha, beta)
    if F < best:
        best = F
        best_u = u.copy()
    return {"u": best_u, "F": float(F), "best": float(best), "best_u": best_u.copy()}

def adam_smooth(inst, mode, u0, yprev, mprev, Z, lr, w=4.0, s=2.0, iters=2000,
                alpha=ALPHA, beta=BETA, ulo=None, uhi=None, pscale=1.0, robust=None):
    """Adam on a smoothed objective (softmax recursion with window w, softplus with s)."""
    J = inst.J
    if ulo is None: ulo = np.zeros(J)
    if uhi is None: uhi = np.full(J, Z.max())
    u = np.clip(np.asarray(u0, float), ulo, uhi)
    m = np.zeros(J); v = np.zeros(J)
    b1, b2, eps = 0.9, 0.999, 1e-8

    def smooth_obj_grad(uu):
        if robust is None:
            _, y, dy = forward(inst, mode, uu, yprev, mprev, pscale=pscale, smooth=w)
            dFdy = alpha * (1.0 / (1.0 + np.exp((y - Z) / s))) * (-1.0) \
                 + beta * (1.0 / (1.0 + np.exp((Z - y) / s))) * (1.0)
            Fv = float((alpha * s * np.logaddexp(0.0, (Z - y) / s)
                        + beta * s * np.logaddexp(0.0, (y - Z) / s)).sum())
            return Fv, dy.T @ dFdy
        lo, hi = robust
        _, ylo, dylo = forward(inst, mode, uu, yprev, mprev, pscale=lo, smooth=w)
        _, yhi, dyhi = forward(inst, mode, uu, yprev, mprev, pscale=hi, smooth=w)
        Fv = float((alpha * s * np.logaddexp(0.0, (Z - ylo) / s)
                    + beta * s * np.logaddexp(0.0, (yhi - Z) / s)).sum())
        g = dylo.T @ (alpha * (1.0 / (1.0 + np.exp((ylo - Z) / s))) * (-1.0)) \
          + dyhi.T @ (beta * (1.0 / (1.0 + np.exp((Z - yhi) / s))) * (1.0))
        return Fv, g

    for t in range(1, iters + 1):
        Fv, g = smooth_obj_grad(u)
        if np.linalg.norm(g) < 1e-12:
            break
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** t); vh = v / (1 - b2 ** t)
        u = np.clip(u - lr * mh / (np.sqrt(vh) + eps), ulo, uhi)
    if robust is None:
        _, y, _ = forward(inst, mode, u, yprev, mprev, pscale=pscale)
        F = jit_cost(y, Z, alpha, beta)
    else:
        F, _, _ = robust_cost(inst, mode, u, yprev, mprev, robust[0], robust[1], Z, alpha, beta)
    return {"u": u, "F": F}

# ---------------------------------------------------------------- helpers

def multistart_best(inst, mode, yprev, mprev, Z, robust=None, nrand=12, seed=0,
                    ulo=None, uhi=None, alpha=ALPHA, beta=BETA, pscale=1.0):
    J = inst.J
    if ulo is None: ulo = np.zeros(J)
    if uhi is None: uhi = np.full(J, Z.max())
    rng = np.random.default_rng(seed)
    starts = [np.zeros(J), np.clip(Z - inst.P, ulo, uhi)]
    starts += [rng.uniform(ulo, uhi) for _ in range(nrand)]
    best = np.inf; bu = None
    for u0 in starts:
        r = dca(inst, mode, u0, yprev, mprev, Z, robust=robust,
                ulo=ulo, uhi=uhi, alpha=alpha, beta=beta, pscale=pscale)
        if r["F"] < best:
            best, bu = r["F"], r["u"]
    return {"u": bu, "F": best}
