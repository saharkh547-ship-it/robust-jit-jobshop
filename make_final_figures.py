"""Regenerate the compact E2--E4 figures from raw numerical result files."""
import os, json, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R=os.path.join(ROOT,'results'); F=os.path.join(ROOT,'figs')
os.makedirs(F,exist_ok=True)
plt.rcParams.update({
 'font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,
 'legend.fontsize':7.6,'xtick.labelsize':8,'ytick.labelsize':8,
 'figure.dpi':160,'savefig.bbox':'tight','axes.spines.top':False,
 'axes.spines.right':False,'axes.grid':True,'grid.alpha':.22,
 'grid.linewidth':.45,'lines.linewidth':1.5,
})

def load(n):
 with open(os.path.join(R,n)) as f:return json.load(f)

# E2: final objective comparison.  Comparable first-order iteration histories
# were not retained, so this figure deliberately compares final means rather
# than implying convergence curves that are not in the data.
sizes=['3x3','6x4','10x5','15x8','20x10']
means={m:[] for m in ('LP-DCA','Subgradient','Smoothed Adam')}
for size in sizes:
 parts=[load(f'e2_{size}.json')]
 if size=='20x10':
  parts += [load('e2_20x10_14.json'),load('e2_20x10_28.json')]
 dca=[]; sub=[]; adam=[]
 for d in parts:
  f=d['F']
  dca.extend(np.minimum(np.asarray(f['dca0'],float),np.asarray(f['dcals'],float)))
  sub.extend(np.asarray(f['sub'],float))
  adam.extend(np.asarray(f['adam'],float))
 dca_mean=float(np.mean(dca))
 means['LP-DCA'].append(0.0)
 means['Subgradient'].append(100.0*(float(np.mean(sub))-dca_mean)/dca_mean)
 means['Smoothed Adam'].append(100.0*(float(np.mean(adam))-dca_mean)/dca_mean)
with open(os.path.join(R,'e2_relative_means.json'),'w') as f:
 json.dump({'sizes':sizes,'relative_percent':means,
            'definition':'100*(method final mean - LP-DCA final mean)/LP-DCA final mean; 40 instances per size; best of two initializations'},f,indent=2)

x=np.arange(len(sizes))
fig,ax=plt.subplots(figsize=(7.35,3.35))
ax.axhline(0,color='black',lw=1.2,zorder=1)
x_lp=x
x_sub=x-0.12
x_adam=x+0.12
ax.plot(x_lp,means['LP-DCA'],color='black',lw=1.8,ls='-',marker='D',ms=5,
        label='LP-DCA',zorder=4)
ax.plot(x_sub,means['Subgradient'],color='#2166ac',lw=1.7,ls='--',marker='o',ms=5,
        label='Subgradient',zorder=5)
ax.plot(x_adam,means['Smoothed Adam'],color='#d95f02',lw=1.7,ls=':',marker='^',ms=5.5,
        label='Smoothed Adam',zorder=5)
ax.set_xticks(x); ax.set_xticklabels(sizes)
ax.set_xlabel('Instance size')
ax.set_ylabel('Final mean objective relative to LP-DCA (%)')
ax.set_title('E2: final objective comparison over 40 instances')
ax.set_ylim(-1.35,7.65)
ax.grid(axis='y',alpha=.24)
ax.legend(frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(1.0,1.0))
# Zoom the last three sizes, where the differences are fractions of one percent.
ins=ax.inset_axes([.49,.43,.47,.39])
ins.axhline(0,color='black',lw=1.0,zorder=1)
for label,color,ls,marker,ms in [
 ('LP-DCA','black','-','D',4.2),
 ('Subgradient','#2166ac','--','o',4.2),
 ('Smoothed Adam','#d95f02',':','^',4.5)]:
 xpos = x_lp[2:] if label=='LP-DCA' else (x_sub[2:] if label=='Subgradient' else x_adam[2:])
 ins.plot(xpos,means[label][2:],color=color,lw=1.2,ls=ls,marker=marker,ms=ms,zorder=4)
ins.set_xlim(1.72,4.28); ins.set_ylim(-.28,.88)
ins.set_xticks(x[2:]); ins.set_xticklabels(['10x5','15x8','20x10'],fontsize=6.6)
ins.tick_params(axis='y',labelsize=6.6)
ins.set_title('Zoom: larger sizes',fontsize=7)
ins.grid(axis='y',alpha=.2)
fig.tight_layout(pad=.8)
fig.savefig(os.path.join(F,'fig_finalmeans.pdf'))
plt.close(fig)

# E3: operation-wise independent uncertainty scenarios; plot realized mean and sampled maximum.
rs=['6x4','10x5','15x8']
fig,axs=plt.subplots(1,2,figsize=(7.2,2.75))
x=np.arange(len(rs)); w=.34
methods=[('interval_DCA','Interval DCA'),('nominal_DCA','Nominal DCA')]
for mi,(m,label) in enumerate(methods):
 means=[]; lo=[]; hi=[]; worst=[]; wlo=[]; whi=[]
 for s in rs:
  sm=load(f'e3_corrected_{s}.json')['summary'][m]
  v=sm['mean_random']; means.append(v['mean']); lo.append(v['mean']-v['ci95'][0]); hi.append(v['ci95'][1]-v['mean'])
  v=sm['sampled_worst']; worst.append(v['mean']); wlo.append(v['mean']-v['ci95'][0]); whi.append(v['ci95'][1]-v['mean'])
 pos=x+(mi-.5)*w
 axs[0].bar(pos,means,w,label=label,yerr=np.array([lo,hi]),capsize=2)
 axs[1].bar(pos,worst,w,label=label,yerr=np.array([wlo,whi]),capsize=2)
for ax,ttl,yl in [(axs[0],'Random-scenario mean cost','Mean realized JIT cost'),(axs[1],'Sampled scenario maximum','Maximum over 300 scenarios and two corners')]:
 ax.set_xticks(x);ax.set_xticklabels([s.replace('x',r'$\times$') for s in rs]);ax.set_title(ttl);ax.set_ylabel(yl)
axs[0].legend(frameon=False,loc='upper left')
fig.tight_layout(w_pad=1.1)
fig.savefig(os.path.join(F,'fig_interval.pdf'))
plt.close(fig)

# Main repetitive-shop figure: omit the exploratory endpoint-separated policy.
# Report six per-round controllers and the complete horizon controller.
d=load('e4_cluster_bootstrap.json')
keys=['6x4_exact','6x4_noisy','10x5_exact','10x5_noisy']
titles=['$6\\times4$, exact','$6\\times4$, $\\pm30\\%$ noise',
        '$10\\times5$, exact','$10\\times5$, $\\pm30\\%$ noise']
methods=['const','dca','dcap','mpc','mpcp','mpcd','horizon']
labels={'const':'Constant offset','dca':'DCA','dcap':'DCA + terminal',
        'mpc':'MPC-1','mpcp':'MPC-1+','mpcd':'MPC-1+DC','horizon':'Horizon ($N=8$)'}
colors=['C0','C1','C2','C3','C4','C5','C6']
fig,axs=plt.subplots(2,2,figsize=(9.2,5.6),sharex=False)
for ax,key,title in zip(axs.flat,keys,titles):
    md=d[key]['methods']
    hz=load(f'e8_horizon_{key.split("_")[0]}_{key.split("_")[1]}.json')
    # Cluster bootstrap treats an instance, not an individual noisy draw, as the unit.
    hz_arr=np.asarray(hz['costs'],dtype=float)
    hz_per_instance=hz_arr.mean(axis=1)
    rng=np.random.default_rng(20261217)
    picks=rng.integers(0,hz_per_instance.size,size=(10000,hz_per_instance.size))
    boots=hz_per_instance[picks].mean(axis=1)
    horizon_ci=[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))]
    means=[]; lows=[]; highs=[]
    for method in methods:
        if method=='horizon':
            m=float(hz_per_instance.mean()); lo,hi=horizon_ci
        else:
            if method not in md:
                raise KeyError(f'{method} absent from bootstrap result {key}')
            m=float(md[method]['mean']); lo,hi=md[method]['ci95']
        means.append(m); lows.append(max(0.0,m-lo)); highs.append(max(0.0,hi-m))
    y=np.arange(len(methods))
    ax.barh(y,means,xerr=np.array([lows,highs]),capsize=2.2,
            color=colors,edgecolor='white',linewidth=.35,alpha=.92)
    ax.set_yticks(y); ax.set_yticklabels([labels[m] for m in methods])
    ax.invert_yaxis(); ax.set_title(title); ax.set_xlabel('Mean episode cost (8 rounds)')
    ax.grid(axis='x',alpha=.22); ax.grid(axis='y',visible=False)
    ax.margins(y=.08)
fig.tight_layout(h_pad=1.2,w_pad=1.6)
fig.savefig(os.path.join(F,'fig_repetitive.pdf'))
plt.close(fig)

print('generated',*[p for p in os.listdir(F) if p.endswith('.pdf')])
