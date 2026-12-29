"""Audit the inspection corollary on the 200 DCA stopping points.

For each of the 200 points regenerated from the E2 experiment settings, this
script checks the sufficient conditions in Corollary 4.14 directly from the
active roots, strict early/tardy classification, and release-box bounds.
It also reports whether the LP screen of Proposition 4.15 is applicable
(E = empty).  This is a frequency report for the tested sample, not a general
probability statement.
"""
import json, os
import numpy as np
from core import make_instance, dca
from expcommon import setup_round
from cert import active_roots

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SIZES = [(3,3),(6,4),(10,5),(15,8),(20,10)]
ALPHA, BETA = 1.0, 3.0
CLASS_TOL = 1e-7
ROOT_TOL = 1e-6
BOUND_TOL = 1e-7


def check_inspection(u, y, R, Z, uhi):
    E, L = [], []
    for j in range(len(Z)):
        tol = CLASS_TOL * max(1.0, abs(float(Z[j])))
        if y[j] < Z[j] - tol:
            E.append(j)
        elif y[j] > Z[j] + tol:
            L.append(j)
    early_ok = True
    early_failed = []
    for j in E:
        rel = [r for r in R[j] if r >= 1]
        ok = (set(R[j]).issubset({0}) or all(
            u[r-1] >= uhi[r-1] - BOUND_TOL*max(1.0,abs(uhi[r-1]))
            for r in rel))
        if not ok:
            early_ok = False; early_failed.append(j)
    late_ok = True
    late_failed = []
    for j in L:
        rel = [r for r in R[j] if r >= 1]
        ok = (0 in R[j] or any(
            u[r-1] <= BOUND_TOL*max(1.0,abs(u[r-1])) for r in rel))
        if not ok:
            late_ok = False; late_failed.append(j)
    return {
        "inspection_certifies": bool(early_ok and late_ok),
        "early_jobs": len(E), "tardy_jobs": len(L),
        "E_empty": len(E)==0,
        "failed_early_jobs": early_failed,
        "failed_tardy_jobs": late_failed,
    }


def main():
    records=[]
    for J,M in SIZES:
        tag=f"{J}x{M}"
        with open(os.path.join(RES,f"e2_{tag}.json")) as f: e2=json.load(f)
        for i in range(40):
            inst=make_instance(J,M,seed=2000+i)
            Z,u_ls,yprev,mprev,mode=setup_round(inst,e2["rule"])
            r0=dca(inst,mode,np.zeros(J),yprev,mprev,Z)
            rl=dca(inst,mode,u_ls,yprev,mprev,Z)
            u=np.asarray(r0["u"] if r0["F"]<=rl["F"] else rl["u"],float)
            R,y=active_roots(inst,mode,u,yprev,mprev,tol=ROOT_TOL)
            uhi=np.full(J,float(np.max(Z)))
            ck=check_inspection(u,y,R,Z,uhi)
            records.append({"size":tag,"index":i,"u":u.tolist(),**ck})
    by_size={}
    for J,M in SIZES:
        tag=f"{J}x{M}"
        rr=[r for r in records if r["size"]==tag]
        by_size[tag]={
            "n":len(rr),
            "inspection_certified":sum(r["inspection_certifies"] for r in rr),
            "lp_screen_applicable_E_empty":sum(r["E_empty"] for r in rr),
            "both":sum(r["inspection_certifies"] and r["E_empty"] for r in rr),
            "inspection_only":sum(r["inspection_certifies"] and not r["E_empty"] for r in rr),
            "E_empty_only":sum(not r["inspection_certifies"] and r["E_empty"] for r in rr),
        }
    out={
        "description":"Corollary 4.14 inspection-condition audit on the 200 DCA points.",
        "alpha":ALPHA,"beta":BETA,"n_total":len(records),
        "inspection_certified":sum(r["inspection_certifies"] for r in records),
        "lp_screen_applicable_E_empty":sum(r["E_empty"] for r in records),
        "both":sum(r["inspection_certifies"] and r["E_empty"] for r in records),
        "inspection_only":sum(r["inspection_certifies"] and not r["E_empty"] for r in records),
        "E_empty_only":sum(not r["inspection_certifies"] and r["E_empty"] for r in records),
        "by_size":by_size,"records":records,
        "note":"Empirical frequencies in this fixed audit sample only; no population-level rate is inferred."
    }
    with open(os.path.join(RES,"e11_inspection_corollary_200.json"),"w") as f:
        json.dump(out,f,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k!="records"},indent=2))

if __name__=="__main__": main()
