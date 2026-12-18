"""Audit all saved E7 exact adversarial values against common-scale endpoints.

The original E7 MILP records contain certified status and W, but do not retain
all adversarial p* matrices. This independent audit reconstructs each instance,
re-evaluates the two feasible common-scale endpoint scenarios, and verifies
that the saved exact worst-case value dominates both.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import make_instance, forward, jit_cost
from expcommon import setup_round, LO, HI, ALPHA, BETA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
out = {'description': 'Saved E7 optimal MILP values checked against p=LO*p_hat and p=HI*p_hat.',
       'n_cases': 0, 'all_status_optimal': True, 'all_corner_checks_passed': True,
       'records': []}
for J, M in [(6,4),(10,5),(15,8)]:
    tag = f'{J}x{M}'
    src = json.load(open(os.path.join(RES, f'e3_corrected_{tag}.json')))
    saved = json.load(open(os.path.join(RES, f'e7_wc_{tag}.json')))
    rule = src['rule']
    for pol in ('interval_DCA','nominal_DCA'):
        rec = saved['policies'][pol]['records']
        for i in range(40):
            inst = make_instance(J,M,seed=4000+i)
            Z,u_ls,yprev,mprev,mode = setup_round(inst,rule)
            u = src['methods'][pol]['u'][i]
            _, ylo, _ = forward(inst,mode,u,yprev,mprev,pscale=LO)
            _, yhi, _ = forward(inst,mode,u,yprev,mprev,pscale=HI)
            flo = float(jit_cost(ylo,Z,ALPHA,BETA))
            fhi = float(jit_cost(yhi,Z,ALPHA,BETA))
            corner = max(flo,fhi)
            W = float(rec['W'][i])
            status = int(rec['status'][i])
            ok = (status == 0 and W >= corner - 1e-6*max(1.0,corner))
            out['records'].append({'size':tag,'policy':pol,'index':i,'status':status,
                                   'W_saved':W,'lower_endpoint_cost':flo,
                                   'upper_endpoint_cost':fhi,'corner_max':corner,
                                   'corner_check_passed':bool(ok)})
            out['n_cases'] += 1
            out['all_status_optimal'] = out['all_status_optimal'] and status == 0
            out['all_corner_checks_passed'] = out['all_corner_checks_passed'] and ok
            if not ok:
                raise RuntimeError(out['records'][-1])
    print(tag, 'passed 80 endpoint checks')
path = os.path.join(RES,'e7_corner_check_saved.json')
with open(path,'w') as f: json.dump(out,f,indent=2)
print('ALL PASSED',out['n_cases'],path)
