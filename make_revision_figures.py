"""Revision figures: sensitivity (E6), exact worst case (E7), interval width
(E7b), horizon-wide control (E8).  Style matches make_final_figures.py."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results'); F = os.path.join(ROOT, 'figs')
os.makedirs(F, exist_ok=True)
plt.rcParams.update({
 'font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,
 'legend.fontsize':7.6,'xtick.labelsize':8,'ytick.labelsize':8,
 'figure.dpi':160,'savefig.bbox':'tight','axes.spines.top':False,
 'axes.spines.right':False,'axes.grid':True,'grid.alpha':.22,
 'grid.linewidth':.45,'lines.linewidth':1.5,
})

def load(n):
    with open(os.path.join(R, n)) as f:
        return json.load(f)

# ---------------------------------------------------------------- E6 sensitivity
fig, axs = plt.subplots(1, 2, figsize=(7.25, 2.8))
colors = {'6x4': '#1f77b4', '10x5': '#d62728'}
weight_markers={(9,1):'o',(3,1):'s',(1,1):'^',(1,9):'D'}
for size in ('6x4', '10x5'):
    d = load(f'e6_sens_{size}.json')
    t = [s for s in d['settings'] if s['kind'] == 'tightness']
    t.sort(key=lambda s: s['kappa'])
    axs[0].plot([s['kappa'] for s in t], [s['dca_gap_mean'] for s in t],
                marker='o', ms=3.5, color=colors[size],
                label=f'{size.replace("x", chr(215))} DCA')
    axs[0].plot([s['kappa'] for s in t], [s['sub_gap_mean'] for s in t],
                marker='s', ms=3.0, ls='--', lw=1.1, color=colors[size], alpha=.75,
                label=f'{size.replace("x", chr(215))} subgradient')
    w = [s for s in d['settings'] if s['kind'] == 'weights']
    w.sort(key=lambda s: s['beta']/s['alpha'])
    ratios=[s['beta']/s['alpha'] for s in w]
    dca=[s['dca_gap_mean'] for s in w]
    sub=[s['sub_gap_mean'] for s in w]
    axs[1].plot(ratios,dca,color=colors[size],lw=1.4,ls='-',alpha=.95,
                label=f'{size.replace("x", chr(215))} DCA')
    axs[1].plot(ratios,sub,color=colors[size],lw=1.25,ls='--',alpha=.8,
                label=f'{size.replace("x", chr(215))} subgradient')
    for setting, yd, ys in zip(w,dca,sub):
        pair=(int(setting['alpha']),int(setting['beta']))
        marker=weight_markers[pair]
        ratio=setting['beta']/setting['alpha']
        axs[1].scatter([ratio],[yd],marker=marker,s=23,color=colors[size],zorder=4)
        axs[1].scatter([ratio],[ys],marker=marker,s=23,facecolors='white',
                       edgecolors=colors[size],linewidths=.9,zorder=4)
axs[0].set_xlabel(r'due-date tightness factor $\kappa$')
axs[0].set_ylabel('Mean per-instance gap (%)')
axs[0].set_title('Due-date tightness sweep')
axs[1].set_xlabel('weight ratio β/α; tick labels show (α, β)')
axs[1].set_title('Earliness/tardiness weight sweep')
axs[1].set_ylabel('Mean per-instance gap (%)')
axs[1].set_xscale('log')
xticks=[1/9,1/3,1,9]
axs[1].set_xticks(xticks)
axs[1].set_xticklabels(['1/9\n(9,1)','1/3\n(3,1)','1\n(1,1)','9\n(1,9)'])
axs[0].axvline(1.0,color='gray',lw=.7,ls=':')
axs[0].legend(frameon=False,fontsize=6.7,ncol=2)
axs[1].legend(frameon=False,fontsize=6.7,ncol=2,loc='upper left')
fig.tight_layout(w_pad=1.2)
fig.savefig(os.path.join(F,'fig_sensitivity.pdf'))
plt.close(fig)

# ---------------------------------------------------------------- E7 worst case
rs = ['6x4', '10x5', '15x8']
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.75))
x = np.arange(len(rs)); wbar = .27
series = [('interval_DCA', 'Interval DCA', '#1f77b4'),
          ('nominal_DCA', 'Nominal DCA', '#ff7f0e')]
for si, (pol, label, col) in enumerate(series):
    Fsep = [load(f'e7_wc_{s}.json')['policies'][pol]['Fsep_mean'] for s in rs]
    Wm = [load(f'e7_wc_{s}.json')['policies'][pol]['W_mean'] for s in rs]
    Sm = [load(f'e7_wc_{s}.json')['policies'][pol]['sampled_mean'] for s in rs]
    pos = x + (si - .5) * wbar
    axs[0].bar(pos - wbar / 3, Fsep, wbar * .9, label=label + r', $F_{\rm sep}$',
               color=col, alpha=.45)
    axs[0].bar(pos, Wm, wbar * .9, label=label + r', exact $W$', color=col)
    axs[1].bar(pos, Sm, wbar * .9, label=label + ', sampled max', color=col)
    axs[1].bar(pos, [w - sm for w, sm in zip(Wm, Sm)], wbar * .9, bottom=Sm,
               label=label + ': $W$ $-$ sampled', color=col, alpha=.45,
               hatch='//', edgecolor='white', linewidth=.3)
for ax, ttl in [(axs[0], 'Separated surrogate vs exact joint worst case'),
                (axs[1], 'Sampled maximum vs exact worst case')]:
    ax.set_xticks(x); ax.set_xticklabels([s.replace('x', r'$\times$') for s in rs])
    ax.set_title(ttl); ax.set_ylabel('mean JIT cost')
axs[0].legend(frameon=False, fontsize=6.6)
axs[1].legend(frameon=False, fontsize=6.6)
fig.tight_layout(w_pad=1.1)
fig.savefig(os.path.join(F, 'fig_worstcase.pdf'))
plt.close(fig)

# ---------------------------------------------------------------- E7b width sweep
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
for size in ('6x4', '10x5'):
    d = load(f'e7_width_{size}.json')
    ds = sorted(float(dd) for dd in d['policies']['interval_DCA']['summary'])
    for pol, ls, mkr in (('interval_DCA', '-', 'o'), ('nominal_DCA', '--', 's')):
        summ = d['policies'][pol]['summary']
        axs[0].plot(ds, [summ[str(dd)]['mean_random_mean'] for dd in ds],
                    ls, marker=mkr, ms=3.4,
                    color=colors[size],
                    label=f'{size.replace("x", chr(215))} '
                          f'{"interval" if pol.startswith("interval") else "nominal"}')
        axs[1].plot(ds, [summ[str(dd)]['W_mean'] for dd in ds], ls, marker=mkr,
                    ms=3.4, color=colors[size],
                    label=f'{size.replace("x", chr(215))} '
                          f'{"interval" if pol.startswith("interval") else "nominal"}: $W$')
        axs[1].plot(ds, [summ[str(dd)]['Fsep_mean'] for dd in ds], ls, marker=mkr,
                    ms=3.4, color=colors[size], alpha=.4,
                    label=f'{size.replace("x", chr(215))} '
                          f'{"interval" if pol.startswith("interval") else "nominal"}: $F_{{\\rm sep}}$')
axs[0].set_xlabel(r'interval half-width $\delta$')
axs[0].set_ylabel('mean realized cost (300 scenarios)')
axs[0].set_title('Realized cost vs interval width')
axs[1].set_xlabel(r'interval half-width $\delta$')
axs[1].set_ylabel('mean worst-case cost')
axs[1].set_title('Exact worst case and separated surrogate')
axs[0].legend(frameon=False, fontsize=6.2, ncol=2)
axs[1].legend(frameon=False, fontsize=5.6, ncol=2, loc='upper left')
fig.tight_layout(w_pad=1.2)
fig.savefig(os.path.join(F, 'fig_width.pdf'))
plt.close(fig)

# ---------------------------------------------------------------- E8 horizon
fig, axs = plt.subplots(2, 2, figsize=(9.6, 5.3))
keys = ['6x4_exact', '6x4_noisy', '10x5_exact', '10x5_noisy']
titles = ['$6\\times4$, exact', '$6\\times4$, $\\pm30\\%$',
          '$10\\times5$, exact', '$10\\times5$, $\\pm30\\%$']
labels = {'const': 'Constant', 'dca': 'DCA', 'dcap': 'DCA + terminal',
          'mpc': 'MPC-1', 'mpcp': 'MPC-1 + terminal', 'horizon': 'Horizon $N{=}8$'}
order = ['const', 'dca', 'dcap', 'mpc', 'mpcp', 'horizon']
for ax, key, title in zip(axs.flat, keys, titles):
    e4 = load(f'e4_{key}.json')
    hz = load(f'e8_horizon_{key}.json')
    names = [m for m in order if m in e4['costs'] or m == 'horizon']
    means, errs = [], []
    for m in names:
        if m == 'horizon':
            arr = np.asarray(hz['costs'], dtype=float)
        else:
            arr = np.asarray(e4['costs'][m], dtype=float)
        per_inst = arr.mean(axis=1)
        # cluster bootstrap CI
        rng = np.random.default_rng(7)
        picks = rng.integers(0, per_inst.size, size=(5000, per_inst.size))
        boots = per_inst[picks].mean(axis=1)
        means.append(per_inst.mean())
        errs.append([per_inst.mean() - np.quantile(boots, .025),
                     np.quantile(boots, .975) - per_inst.mean()])
    pos = np.arange(len(names))
    ax.bar(pos, means, yerr=np.array(errs).T, capsize=2)
    ax.set_xticks(pos)
    ax.set_xticklabels([labels[m] for m in names], rotation=33, ha='right')
    ax.set_title(title); ax.set_ylabel('Episode cost (8 rounds)')
    ax.grid(axis='x', visible=False)
fig.tight_layout(h_pad=1.4, w_pad=1.1)
fig.savefig(os.path.join(F, 'fig_horizon.pdf'))
plt.close(fig)

print('generated:', *[p for p in os.listdir(F) if p.endswith('.pdf')])
