"""State-aware variants of the horizon LP / DCA (initial state yprev0, mprev0; first-round release floor)."""
import inspect, numpy as np
from scipy.optimize import linprog
import horizon as H
from horizon import forward_multi, machine_avail
from core import jit_cost, ALPHA, BETA

_src = inspect.getsource(H.build_lp_multi)
_new = _src.replace("def build_lp_multi(inst, modes, Z, h, alpha=ALPHA, beta=BETA):",
                    "def build_lp_multi_s(inst, modes, Z, h, yprev0, mprev0, alpha=ALPHA, beta=BETA):")
_a = "add([(eo + op, -1.0)], -pj)          # mprev0 = 0"
_b = "add([(eo + op, -1.0)], -pj)          # yprev0 = 0"
assert _a in _new and _b in _new
_new = _new.replace(_a, "add([(eo + op, -1.0)], -(pj + float(mprev0[m_i])))")
_new = _new.replace(_b, "add([(eo + op, -1.0)], -(pj + float(yprev0[j])))")
ns = dict(H.__dict__)
exec(_new, ns)
build_lp_multi_s = ns["build_lp_multi_s"]

def total_cost_s(inst, modes, U, Z, yprev0, mprev0, alpha=ALPHA, beta=BETA):
    N = len(modes)
    _, y, _ = forward_multi(inst, modes, U, yprev0=yprev0, mprev0=mprev0)
    Z = np.asarray(Z, float).reshape(N, inst.J)
    return float(sum(jit_cost(y[n], Z[n], alpha, beta) for n in range(N)))

def dca_multi_s(inst, modes, Z, U0, yprev0, mprev0, ufloor, alpha=ALPHA, beta=BETA, maxit=60, tol=1e-7):
    """Horizon DCA on fixed modes from a given state; round-0 releases >= ufloor."""
    N, J = len(modes), inst.J
    Z = np.asarray(Z, float).reshape(N, J)
    uhi = np.repeat(Z.max(axis=1), J)
    ulo = np.zeros(N * J); ulo[:J] = ufloor
    uhi = np.maximum(uhi, ulo + 1e-9)
    U = np.clip(np.asarray(U0, float).reshape(N, J), 0.0, None)
    U = np.maximum.accumulate(U, axis=0)
    Uf = np.clip(U.ravel(), ulo, uhi)
    Uf = np.maximum.accumulate(Uf.reshape(N, J), axis=0).ravel()
    F = total_cost_s(inst, modes, Uf.reshape(N, J), Z, yprev0, mprev0, alpha, beta)
    for it in range(maxit):
        _, y, root = forward_multi(inst, modes, Uf.reshape(N, J), yprev0=yprev0, mprev0=mprev0)
        h = np.zeros(N * J)
        for n in range(N):
            for j in range(J):
                rr_ = root[n, j * inst.M + inst.M - 1]
                if rr_ >= 0:
                    h[rr_] += alpha
        A, b, c, nvar = build_lp_multi_s(inst, modes, Z, h, yprev0, mprev0, alpha, beta)
        bounds = [(ulo[i], uhi[i]) for i in range(N * J)] + [(None, None)] * (nvar - N * J)
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        if not res.success:
            break
        Un = np.maximum.accumulate(np.clip(res.x[:N * J], ulo, uhi).reshape(N, J), axis=0)
        Fn = total_cost_s(inst, modes, Un, Z, yprev0, mprev0, alpha, beta)
        if Fn > F - 1e-9:
            break
        dF, Uf, F = F - Fn, Un.ravel(), Fn
        if dF <= tol * max(1.0, abs(F)):
            break
    return Uf.reshape(N, J), F
