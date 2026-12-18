"""LP lower bound obtained by allowing planned idle time before any operation."""
import numpy as np
from scipy.optimize import linprog


def solve_idle_time_lower_bound(inst, mode, yprev, mprev, Z, alpha=1.0, beta=3.0):
    J,M=inst.J,inst.M
    no=J*M
    off_E=no; off_T=no+J; n=no+2*J
    c=np.zeros(n)
    c[off_E:off_E+J]=alpha
    c[off_T:off_T+J]=beta
    rows=[]; rhs=[]
    def add(coefs,b):
        row=np.zeros(n)
        for i,v in coefs: row[i]+=v
        rows.append(row);rhs.append(b)
    for op in mode.topo:
        j,k=divmod(op,M); p=float(inst.p[j,k]); m=inst.route[j][k]
        # Job-precedence constraint.
        if k>0:
            add([(j*M+k-1,1.0),(op,-1.0)],-p)
        else:
            add([(op,-1.0)],-(max(0.0,float(yprev[j]))+p))
        # Machine-precedence constraint.
        pred=mode.machine_pred[op]
        if pred>=0:
            add([(pred,1.0),(op,-1.0)],-p)
        else:
            add([(op,-1.0)],-(float(mprev[m])+p))
    for j in range(J):
        yidx=j*M+(M-1)
        # E_j >= Z_j - y_j; T_j >= y_j - Z_j.
        add([(yidx,-1.0),(off_E+j,-1.0)],-float(Z[j]))
        add([(yidx,1.0),(off_T+j,-1.0)],float(Z[j]))
    bounds=[(0.0,None)]*no+[(0.0,None)]*(2*J)
    res=linprog(c,A_ub=np.asarray(rows),b_ub=np.asarray(rhs),bounds=bounds,method='highs')
    if not res.success:
        raise RuntimeError(f"Idle-time LP failed: {res.message}")
    return float(res.fun), np.asarray(res.x[:no]).reshape(J,M)
