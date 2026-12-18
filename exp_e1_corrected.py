"""E1: independent numerical checks of nominal/robust DC identities and convexity."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from core import make_instance, forward, jit_cost, dc_parts, jit_cost_rob
from expcommon import ALPHA, BETA, LO, HI, setup_round, pick_rule

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)

def chord_violation(fn, lo, hi, n=100, seed=0):
    rng = np.random.default_rng(seed)
    worst = -np.inf
    for _ in range(n):
        a = rng.uniform(lo, hi); b = rng.uniform(lo, hi)
        worst = max(worst, fn(0.5 * (a+b)) - 0.5*(fn(a)+fn(b)))
    return float(worst)

rng = np.random.default_rng(0)
out = {}
for J, M in [(3,3),(6,4),(10,5),(15,8),(20,10)]:
    pilots = [make_instance(J,M,seed=900+i) for i in range(5)]
    rule = pick_rule(pilots)
    idn = idr = cv = -np.inf
    for q in range(10):
        inst = make_instance(J,M,seed=950+q)
        Z, u_ls, yprev, mprev, mode = setup_round(inst,rule)
        lo = np.zeros(J); hi = np.full(J,Z.max())
        for _ in range(30):
            u = rng.uniform(0,Z.max(),J)
            _, y, _ = forward(inst,mode,u,yprev,mprev)
            F = jit_cost(y,Z,ALPHA,BETA)
            G,H = dc_parts(y,Z,ALPHA,BETA)
            idn = max(idn,abs(F-(G-H-BETA*Z.sum())))
            _, ylo, _ = forward(inst,mode,u,yprev,mprev,pscale=LO)
            _, yhi, _ = forward(inst,mode,u,yprev,mprev,pscale=HI)
            Fr = jit_cost_rob(ylo,yhi,Z,ALPHA,BETA)
            Gr = (ALPHA*np.maximum(Z,ylo)+BETA*np.maximum(yhi,Z)).sum()
            Hr = ALPHA*ylo.sum()
            idr = max(idr,abs(Fr-(Gr-Hr-BETA*Z.sum())))
        def parts(uu, scale=1.0):
            _, yy, _=forward(inst,mode,uu,yprev,mprev,pscale=scale)
            return dc_parts(yy,Z,ALPHA,BETA)
        Gf=lambda uu:parts(uu)[0]
        Hf=lambda uu:parts(uu)[1]
        def Grf(uu):
            _, yl, _=forward(inst,mode,uu,yprev,mprev,pscale=LO)
            _, yh, _=forward(inst,mode,uu,yprev,mprev,pscale=HI)
            return float((ALPHA*np.maximum(Z,yl)+BETA*np.maximum(yh,Z)).sum())
        Hrf=lambda uu:float(ALPHA*forward(inst,mode,uu,yprev,mprev,pscale=LO)[1].sum())
        for f,seed in [(Gf,10*q),(Hf,10*q+1),(Grf,10*q+2),(Hrf,10*q+3)]:
            cv=max(cv,chord_violation(f,lo,hi,n=100,seed=seed))
    out[f"{J}x{M}"]={"rule":rule,"nominal_identity_error":idn,
                       "robust_identity_error":idr,"max_chord_violation":cv,
                       "instances":10,"releases_per_instance":30,"chords_per_component":100}
    print(J,M,out[f"{J}x{M}"],flush=True)
json.dump(out,open(os.path.join(OUT,"e1_corrected.json"),"w"),indent=2)
