"""Small-horizon audit of the ternary certificate on network release sets.

Ten N=3, J=3, M=3 fixed-mode instances are tested at (i) a fixed-mode
horizon DCA point and (ii) an independently generated monotone release point.
The pair MILP optimizes over continuous directions; the tie-support MILP uses
binary signs only on nonlinear active-root support; a direct 3^(NJ) enumeration
checks the ternary theorem. Active monotonicity constraints are included in T.
"""
from __future__ import annotations
import itertools, json, os, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

from core import make_instance
from horizon import decode_modes_multi, dca_multi_fixed_modes, forward_multi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
N, J, M, NSAMPLES, SEED = 3, 3, 3, 10, 20261226
ALPHA, BETA = 1.0, 3.0
ROOT_TOL, KINK_TOL, BOUND_TOL, CERT_TOL = 1e-7, 1e-7, 1e-7, 2e-6


def affine_terms(inst, modes, U):
    """Return per-completion dict root->intercept for the unfolded N-round DAG."""
    U = np.asarray(U, float).reshape(N, J)
    M0 = inst.M
    ops_on_m = [[j*M0+k for j in range(inst.J) for k in range(M0)
                 if inst.route[j][k] == m] for m in range(M0)]
    terms = [[None for _ in range(J*M0)] for _ in range(N)]
    for n, mode in enumerate(modes):
        mpred = mode.machine_pred
        for op in mode.topo:
            j, k = divmod(op, M0)
            pj = float(inst.p[j, k])
            cand = {}
            def merge(src, shift=0.0):
                for r, c in src.items():
                    cand[r] = max(cand.get(r, -np.inf), float(c)+shift)
            # Job predecessor in the same round.
            if k > 0:
                merge(terms[n][op-1], pj)
            # Machine predecessor in the same round, or machine availability
            # from the preceding round (maximum over all operations on m).
            pr = mpred[op]
            if pr >= 0:
                merge(terms[n][pr], pj)
            elif n == 0:
                cand[0] = max(cand.get(0, -np.inf), pj)
            else:
                for prev_op in ops_on_m[inst.route[j][k]]:
                    merge(terms[n-1][prev_op], pj)
            # Job continuation and the new release root at the first operation.
            if k == 0:
                if n == 0:
                    cand[0] = max(cand.get(0, -np.inf), pj)
                else:
                    merge(terms[n-1][j*M0+M0-1], pj)
                cand[n*J+j+1] = max(cand.get(n*J+j+1, -np.inf), pj)
            if not cand:
                raise RuntimeError(f"no affine candidates at round={n}, op={op}")
            terms[n][op] = cand
    output = []
    for n in range(N):
        for j in range(J):
            output.append(terms[n][j*M0+M0-1])
    Uflat = U.ravel()
    y = np.array([max(c if r == 0 else c + Uflat[r-1] for r,c in row.items())
                  for row in output])
    return output, y


def active_sets(inst, modes, U, Z):
    rows, y_aff = affine_terms(inst, modes, U)
    _, y_forward, _ = forward_multi(inst, modes, U)
    y_forward = np.asarray(y_forward).ravel()
    if np.max(np.abs(y_aff-y_forward)) > 1e-8:
        raise RuntimeError(f"affine expansion mismatch: {np.max(np.abs(y_aff-y_forward))}")
    R, V = [], []
    Zf = np.asarray(Z, float).ravel()
    for k,row in enumerate(rows):
        best = y_aff[k]
        Rk = sorted(r for r,c in row.items()
                    if (c if r == 0 else c + np.asarray(U).ravel()[r-1])
                    >= best - ROOT_TOL*max(1.0,abs(best)))
        if y_aff[k] > Zf[k] + KINK_TOL*max(1.0,abs(Zf[k])):
            Vk = Rk
        elif y_aff[k] < Zf[k] - KINK_TOL*max(1.0,abs(Zf[k])):
            Vk = [0]
        else:
            Vk = sorted(set(Rk+[0]))
        R.append(Rk); V.append(Vk)
    return R, V, y_aff


def tangent_data(U, uhi):
    U = np.asarray(U,float).reshape(N,J).ravel()
    uhi = np.asarray(uhi,float).ravel()
    lo = np.full(N*J,-1.0); hi=np.full(N*J,1.0)
    for i in range(N*J):
        if U[i] <= BOUND_TOL*max(1.0,abs(0.0)): lo[i]=0.0
        if U[i] >= uhi[i]-BOUND_TOL*max(1.0,abs(uhi[i])): hi[i]=0.0
    active_mono=[]
    Um=U.reshape(N,J)
    for n in range(1,N):
        for j in range(J):
            gap=Um[n,j]-Um[n-1,j]
            if gap <= BOUND_TOL*max(1.0,abs(Um[n,j]),abs(Um[n-1,j])):
                active_mono.append((n*J+j,(n-1)*J+j))
    return lo,hi,active_mono


def add_direction_rows(rows, K, active_mono, d_offset=0):
    for i,j in active_mono:
        rows.append(({d_offset+i:1.0,d_offset+j:-1.0},0.0,np.inf))


def pair_certificate(R,V,lo,hi,active_mono):
    K=len(R); nz=sum(map(len,R)); offd=0; offs=K; offg=2*K; offz=3*K; nv=3*K+nz
    lb=np.full(nv,-np.inf); ub=np.full(nv,np.inf)
    lb[offd:offd+K]=lo; ub[offd:offd+K]=hi
    lb[offs:offs+K]=-1; ub[offs:offs+K]=1
    lb[offg:offg+K]=-1; ub[offg:offg+K]=1
    lb[offz:]=0; ub[offz:]=1
    integ=np.zeros(nv,int); integ[offz:]=1
    ridx={}; q=0
    for k in range(K):
        for r in R[k]: ridx[(k,r)]=q; q+=1
    rows=[]
    for k in range(K):
        rows.append(({offz+ridx[(k,r)]:1.0 for r in R[k]},1.0,1.0))
        for r in R[k]:
            coef={offs+k:1.0,offz+ridx[(k,r)]:2.0}
            if r>0: coef[offd+r-1]=-1.0
            rows.append((coef,-np.inf,2.0))
        for v in V[k]:
            coef={offg+k:1.0}
            if v>0: coef[offd+v-1]=-1.0
            rows.append((coef,0.0,np.inf))
    add_direction_rows(rows,K,active_mono,offd)
    A=lil_matrix((len(rows),nv)); cl=np.empty(len(rows)); cu=np.empty(len(rows))
    for i,(co,li,ui) in enumerate(rows):
        for j,v in co.items(): A[i,j]=v
        cl[i],cu[i]=li,ui
    c=np.zeros(nv); c[offs:offs+K]=-ALPHA; c[offg:offg+K]=ALPHA+BETA
    t=time.perf_counter()
    res=milp(c,integrality=integ,bounds=Bounds(lb,ub),
             constraints=LinearConstraint(A.tocsr(),cl,cu),
             options={"time_limit":120.0,"mip_rel_gap":1e-9})
    elapsed=time.perf_counter()-t
    if res.x is None or res.status != 0: raise RuntimeError(f"pair MILP failed: {res.message}")
    return -float(res.fun),res.x[offd:offd+K],int(nz),elapsed


def compact_certificate(R,V,lo,hi,active_mono):
    K=len(R)
    nonlinear=[k for k in range(K) if len(R[k])>=2 or len(V[k])>=2]
    S=sorted({r-1 for k in nonlinear for r in (R[k]+V[k]) if r>0})
    NH=[k for k in range(K) if ALPHA>0 and len(R[k])>=2]
    sidx={i:q for q,i in enumerate(S)}; hidx={k:q for q,k in enumerate(NH)}
    offd=0; offg=K; offw0=2*K; offw1=offw0+len(NH); offp=offw1+len(NH); offq=offp+len(S)
    nv=offq+len(S)
    lb=np.full(nv,-np.inf); ub=np.full(nv,np.inf)
    lb[offd:offd+K]=lo; ub[offd:offd+K]=hi
    lb[offg:offg+K]=-1; ub[offg:offg+K]=1
    lb[offw0:offw0+len(NH)]=0; ub[offw0:offw0+len(NH)]=1
    lb[offw1:offw1+len(NH)]=0; ub[offw1:offw1+len(NH)]=1
    lb[offp:offp+len(S)]=0; ub[offp:offp+len(S)]=1
    lb[offq:offq+len(S)]=0; ub[offq:offq+len(S)]=1
    integ=np.zeros(nv,int); integ[offp:offp+len(S)]=1; integ[offq:offq+len(S)]=1
    rows=[]
    for i in S:
        q=sidx[i]
        rows.append(({offd+i:1,offp+q:-1,offq+q:1},0,0))
        rows.append(({offp+q:1,offq+q:1},-np.inf,1))
        if hi[i]<=0: rows.append(({offp+q:1},0,0))
        if lo[i]>=0: rows.append(({offq+q:1},0,0))
    for k in NH:
        q=hidx[k]
        # w0=1 if at least one root direction is nonnegative
        co={offw0+q:1}
        for r in R[k]:
            if r>0: co[offq+sidx[r-1]]=1
        rows.append((co,-np.inf,float(len(R[k]))))
        # w1=1 if at least one root direction equals +1
        co={offw1+q:1}
        for r in R[k]:
            if r>0: co[offp+sidx[r-1]]=-1
        rows.append((co,-np.inf,0))
    for k in range(K):
        for v in V[k]:
            co={offg+k:1}
            if v>0: co[offd+v-1]=-1
            rows.append((co,0,np.inf))
    add_direction_rows(rows,K,active_mono,offd)
    A=lil_matrix((len(rows),nv)); cl=np.empty(len(rows)); cu=np.empty(len(rows))
    for i,(co,li,ui) in enumerate(rows):
        for j,v in co.items(): A[i,j]=v
        cl[i],cu[i]=li,ui
    c=np.zeros(nv)
    for k in range(K):
        if k in hidx:
            q=hidx[k]; c[offw0+q]=-ALPHA; c[offw1+q]=-ALPHA
        else:
            r=R[k][0]
            if r>0: c[offd+r-1]-=ALPHA
        c[offg+k]=ALPHA+BETA
    t=time.perf_counter()
    res=milp(c,integrality=integ,bounds=Bounds(lb,ub),
             constraints=LinearConstraint(A.tocsr(),cl,cu),
             options={"time_limit":120.0,"mip_rel_gap":1e-9})
    elapsed=time.perf_counter()-t
    if res.x is None or res.status != 0: raise RuntimeError(f"compact MILP failed: {res.message}")
    value=-float(res.fun)-ALPHA*len(NH)
    return value,res.x[offd:offd+K],2*len(S),len(S),elapsed


def brute_force_ternary(R,V,lo,hi,active_mono):
    K=len(R); dv0=np.zeros(K+1); best=-np.inf; bestd=None; feasible=0
    # Enumerate all ternary directions in the full NJ-dimensional space.
    for vals in itertools.product((-1.0,0.0,1.0),repeat=K):
        d=np.asarray(vals,float)
        if np.any(d<lo-1e-10) or np.any(d>hi+1e-10): continue
        if any(d[i]-d[j] < -1e-10 for i,j in active_mono): continue
        feasible+=1
        dv=np.r_[0.0,d]
        value=sum(ALPHA*max(dv[r] for r in R[k])-(ALPHA+BETA)*max(dv[v] for v in V[k])
                   for k in range(K))
        if value>best: best,bestd=float(value),d.copy()
    return best,bestd,feasible


def main():
    rng=np.random.default_rng(SEED)
    records=[]
    for i in range(NSAMPLES):
        inst=make_instance(J,M,seed=7000+i,n_rounds=N)
        Z=np.asarray(inst.due,float)
        uhi=np.repeat(Z.max(axis=1),J)
        U0=np.stack([np.clip(Z[n]-inst.P,0,None) for n in range(N)])
        U0=np.maximum.accumulate(np.minimum(U0,uhi.reshape(N,J)),axis=0)
        modes=decode_modes_multi(inst,"FIFO",U0,Z)
        Udca,F,it,nlp=dca_multi_fixed_modes(inst,modes,Z,U0)
        # A second feasible point with active inter-round monotonicities for at
        # least one job; selected uniformly subject to the monotone release set.
        Urand=np.zeros((N,J))
        for j in range(J):
            base=float(rng.uniform(0,max(1.0,uhi[j])))
            Urand[0,j]=min(base,uhi[j])
            for n in range(1,N):
                Urand[n,j]=max(Urand[n-1,j],float(rng.uniform(0,uhi[n*J+j])))
        flat_jobs=rng.choice(J,size=2,replace=False)
        for j in flat_jobs:
            Urand[:,j]=min(Urand[0,j],float(np.min(uhi.reshape(N,J)[:,j])))
        for kind,U in (("horizon_DCA",Udca),("monotone_random",Urand)):
            R,V,y=active_sets(inst,modes,U,Z)
            lo,hi,active_mono=tangent_data(U,uhi)
            pair,pd,npair,tp=pair_certificate(R,V,lo,hi,active_mono)
            compact,cd,ncompact,Ssize,tc=compact_certificate(R,V,lo,hi,active_mono)
            enum,ed,nfeas=brute_force_ternary(R,V,lo,hi,active_mono)
            maxdiff=max(abs(pair-compact),abs(pair-enum),abs(compact-enum))
            if maxdiff>CERT_TOL:
                raise RuntimeError(f"mismatch {i} {kind}: pair={pair}, compact={compact}, enum={enum}, diff={maxdiff}")
            status="local" if pair<=CERT_TOL else "not_local"
            records.append({"instance":i,"kind":kind,"status":status,"phi_pair":pair,
                "phi_compact":compact,"phi_enum":enum,"max_abs_difference":maxdiff,
                "pair_binaries":npair,"compact_binaries":ncompact,"tie_support":Ssize,
                "active_monotone_constraints":len(active_mono),"ternary_directions_checked":nfeas,
                "pair_time_ms":1000*tp,"compact_time_ms":1000*tc,
                "dca_objective":float(F) if kind=="horizon_DCA" else None,
                "dca_iterations":int(it) if kind=="horizon_DCA" else None})
            print(f"{i:02d} {kind:14s} {status:9s} phi={pair:.6g} |S|={Ssize} active_mono={len(active_mono)} diff={maxdiff:.1e}",flush=True)
    summary={"N":N,"J":J,"M":M,"n_instances":NSAMPLES,"n_points":len(records),
        "seed":SEED,"all_pair_compact_enum_agree":max(r["max_abs_difference"] for r in records)<=CERT_TOL,
        "n_local":sum(r["status"]=="local" for r in records),
        "n_not_local":sum(r["status"]=="not_local" for r in records),
        "max_abs_difference":max(r["max_abs_difference"] for r in records),
        "max_tie_support":max(r["tie_support"] for r in records),
        "max_active_monotone_constraints":max(r["active_monotone_constraints"] for r in records),
        "records":records}
    with open(os.path.join(OUT,"e10_horizon_ternary_audit_N3.json"),"w") as f: json.dump(summary,f,indent=2)
    print(json.dumps({k:v for k,v in summary.items() if k!="records"},indent=2))

if __name__=="__main__": main()
