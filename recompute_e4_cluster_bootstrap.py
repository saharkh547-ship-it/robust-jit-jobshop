"""Cluster bootstrap for repetitive-shop E4.

The independent sampling units are the 40 generated job-shop instances. For noisy
settings, the five duration realizations are first averaged within each instance;
bootstrap resampling then draws instance clusters, preserving the nesting.
"""
import json, os
import numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R=os.path.join(ROOT,'results')
SPECS=[('6x4','exact'),('6x4','noisy'),('10x5','exact'),('10x5','noisy')]
B=10000
out={}
for size,noise in SPECS:
    tag=f'e4_{size}_{noise}.json'
    d=json.load(open(os.path.join(R,tag)))
    # 40 clusters x 1 or 5 nested realizations.
    inst_cost={k:np.asarray(v,dtype=float).mean(axis=1) for k,v in d['costs'].items()}
    rng=np.random.default_rng(20261215+sum(map(ord,size+noise)))
    picks=rng.integers(0,40,size=(B,40))
    methods={}
    ref=inst_cost['const']
    for m,x in inst_cost.items():
        bmeans=x[picks].mean(axis=1)
        ci=np.quantile(bmeans,[.025,.975])
        diff=ref-x
        if m=='const':
            dmean=0.0; dci=[None,None]
        else:
            bd=diff[picks].mean(axis=1)
            dmean=float(diff.mean()); dci=[float(np.quantile(bd,.025)),float(np.quantile(bd,.975))]
        methods[m]={
            'mean':float(x.mean()),
            'ci95':[float(ci[0]),float(ci[1])],
            'ci_halfwidth':float((ci[1]-ci[0])/2),
            'paired_diff_vs_const':dmean,
            'paired_diff_ci95':dci,
            'decision_ms_per_round':float(d['times'][m]),
            'binding_fraction':float(d['bind'][m]),
            'n_instances':40,'noise_replicates_per_instance':int(np.asarray(d['costs'][m]).shape[1])
        }
    out[f'{size}_{noise}']={
        'setting':f'{size}, {noise}', 'n_instances':40,
        'noise_replicates_per_instance':int(np.asarray(next(iter(d['costs'].values()))).shape[1]),
        'bootstrap_unit':'job-shop instance; within-instance noise realizations averaged before resampling',
        'bootstrap_replicates':B,'methods':methods
    }
    print(size,noise)
    for m,v in methods.items():
        print(m,round(v['mean'],1),v['ci95'],round(v['paired_diff_vs_const'],1),v['paired_diff_ci95'])
json.dump(out,open(os.path.join(R,'e4_cluster_bootstrap.json'),'w'),indent=2)
