"""Compute the free-idle-time LP lower bound on the same E2 test instances."""
import json,os
import numpy as np
from core import make_instance
from expcommon import setup_round, ALPHA, BETA
from idle_time_bound import solve_idle_time_lower_bound
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R=os.path.join(ROOT,'results')
files={'3x3':['e2_3x3.json'],'6x4':['e2_6x4.json'],'10x5':['e2_10x5.json'],'15x8':['e2_15x8.json'],'20x10':['e2_20x10.json','e2_20x10_14.json','e2_20x10_28.json']}
out={}
for size,fs in files.items():
 ds=[json.load(open(os.path.join(R,f))) for f in fs]
 rule=ds[0]['rule']; nlist=[14,14,12] if size=='20x10' else [40]
 def cat(key):
  return np.concatenate([np.asarray(d['F'][key],float) for d in ds])
 best=np.minimum.reduce([cat(k) for k in ['dca0','dcals','sub','adam']])
 lbs=[]
 J,M=map(int,size.split('x'))
 for i in range(40):
  inst=make_instance(J,M,seed=2000+i)
  Z,u_ls,yprev,mprev,mode=setup_round(inst,rule)
  v,_=solve_idle_time_lower_bound(inst,mode,yprev,mprev,Z,ALPHA,BETA)
  lbs.append(v)
 lbs=np.asarray(lbs)
 ratio=lbs/np.maximum(best,1e-12)
 out[size]={'mean_lower_bound':float(lbs.mean()),'mean_best_release_only':float(best.mean()),
            'mean_ratio':float(ratio.mean()),'median_ratio':float(np.median(ratio)),
            'ratio_q10':float(np.quantile(ratio,.1)),'ratio_q90':float(np.quantile(ratio,.9)),
            'instance_lower_bounds':lbs.tolist(),'instance_best_release_cost':best.tolist(),
            'instance_ratios':ratio.tolist()}
 print(size,'meanLP',lbs.mean(),'mean best',best.mean(),'mean ratio',ratio.mean(),'median',np.median(ratio),'q10-90',np.quantile(ratio,[.1,.9]))
json.dump(out,open(os.path.join(R,'idle_time_bound.json'),'w'),indent=2)
