"""Draw the figures of README_MI300A.md from the CSV files in this folder.
    python3 docs/make_figures.py        (matplotlib >= 3.5; writes docs/*.png and docs/*.svg)
solver_time.csv  time of one call to pdgssvx3d, per matrix and version
reuse.csv        repeated solves with the same sparsity pattern (Fact = ...)
g3_steps.csv     older measurement: G3_circuit from upstream to this branch, step by step"""
import csv, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, FuncFormatter
D = os.path.dirname(os.path.abspath(__file__))
UP, PREV, OURS = '#A6A6A6', '#F2B48C', '#D55E00'          # grey, light orange, orange (Okabe-Ito); hatches separate them in greyscale
STY = {'upstream, fastest setup': dict(color=UP, hatch=''), 'previous commit': dict(color=PREV, hatch='..'), 'this branch': dict(color=OURS, hatch='//')}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 11,
    'axes.linewidth': .8, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': False,
    'hatch.linewidth': .6, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'svg.fonttype': 'none', 'svg.hashsalt': 'mi300a'})
def rows(name): return list(csv.DictReader(open(os.path.join(D, name))))
def save(fig, name):
    fig.savefig(os.path.join(D, name + '.svg'), bbox_inches='tight', metadata={'Date': None})
    fig.savefig(os.path.join(D, name + '.png'), dpi=150, bbox_inches='tight', metadata={'Software': None})
    plt.close(fig); print('docs/' + name)
def bar(ax, x, r, w, horizontal=False, **k):
    v, lo, hi = float(r['median_s']), float(r['min_s']), float(r['max_s']); s = STY[r['version']]
    kw = dict(color=s['color'], hatch=s['hatch'], edgecolor='black', linewidth=.6, error_kw=dict(elinewidth=.8, capsize=2, ecolor='black'), **k)
    return (ax.barh(x, v, w, xerr=[[v - lo], [hi - v]], **kw) if horizontal else ax.bar(x, v, w, yerr=[[v - lo], [hi - v]], **kw))
def secs(v, _): return f'{v:g}'
T = rows('solver_time.csv')
by = {(r['matrix'], r['version']): r for r in T}
mats = sorted({r['matrix'] for r in T if (r['matrix'], 'upstream, fastest setup') in by},
              key=lambda m: -float(by[m, 'upstream, fastest setup']['median_s']) / float(by[m, 'this branch']['median_s']))
# 1. speedup over the fastest upstream setup (the figure at the top of the README)
fig, ax = plt.subplots(figsize=(6.4, .28 * len(mats) + .9))
sp = [float(by[m, 'upstream, fastest setup']['median_s']) / float(by[m, 'this branch']['median_s']) for m in mats]
y = range(len(mats))[::-1]
ax.barh(list(y), sp, .7, color=OURS, edgecolor='black', linewidth=.6, hatch='//')
for yi, v in zip(y, sp): ax.text(v + .15, yi, f'{v:.1f}x', va='center', fontsize=10)
ax.axvline(1, color='black', lw=.8, ls=':'); ax.set_yticks(list(y)); ax.set_yticklabels(mats); ax.tick_params(axis='y', length=0)
ax.set_xlim(0, max(sp) * 1.15); ax.set_xlabel('speed-up of one solver call over the fastest upstream setup')
save(fig, 'speedup')
# 2. time of one solver call, log scale
fig, ax = plt.subplots(figsize=(9, 3.6)); w = .38
for i, m in enumerate(mats):
    bar(ax, i - w / 2, by[m, 'upstream, fastest setup'], w); bar(ax, i + w / 2, by[m, 'this branch'], w)
ax.set_yscale('log'); ax.yaxis.set_major_formatter(FuncFormatter(secs)); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xticks(range(len(mats))); ax.set_xticklabels(mats, rotation=35, ha='right'); ax.tick_params(axis='x', length=0)
ax.set_ylabel('time of one call to pdgssvx3d (s)'); ax.set_xlim(-.6, len(mats) - .4)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=STY[k]['color'], hatch=STY[k]['hatch'], edgecolor='black', lw=.6, label=k)
                   for k in ('upstream, fastest setup', 'this branch')], loc='upper right', ncol=2)
save(fig, 'solver_time')
# 3. repeated solves with the same pattern
R = rows('reuse.csv'); MOD = ['DOFACT', 'SamePattern', 'SamePattern_SameRowPerm', 'FACTORED']; VER = ['upstream, fastest setup', 'previous commit', 'this branch']
ms = sorted({r['matrix'] for r in R}, reverse=True)
fig, axs = plt.subplots(1, len(ms), figsize=(5.2 * len(ms), 3.4), sharey=True); w = .27
for ax, m in zip(axs if len(ms) > 1 else [axs], ms):
    for i, k in enumerate(MOD):
        for j, v in enumerate(VER):
            r = [x for x in R if x['matrix'] == m and x['Fact'] == k and x['version'] == v]
            if r: bar(ax, i + (j - 1) * w, r[0], w)
    ax.set_yscale('log'); ax.yaxis.set_major_formatter(FuncFormatter(secs)); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(4)); ax.set_xticklabels(['DOFACT\n(from scratch)', 'Same\nPattern', 'SamePattern_\nSameRowPerm', 'FACTORED\n(new b only)'], fontsize=10); ax.tick_params(axis='x', length=0)
    ax.text(.98, .96, m, transform=ax.transAxes, ha='right', va='top', fontsize=11)
axs[0].set_ylabel('time of one call to pdgssvx3d (s)')
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=STY[k]['color'], hatch=STY[k]['hatch'], edgecolor='black', lw=.6, label=k) for k in VER],
           loc='lower center', ncol=3, bbox_to_anchor=(.5, .97))
save(fig, 'reuse')
# 4. older measurement: G3_circuit step by step
G = rows('g3_steps.csv'); fig, ax = plt.subplots(figsize=(6.4, 2.2)); y = range(len(G))[::-1]
cols = [UP, '#E69F00', '#F2B48C', OURS]; hat = ['', '\\\\', '..', '//']
for yi, r, c, h in zip(y, G, cols, hat):
    v, lo, hi = float(r['median_s']), float(r['min_s']), float(r['max_s'])
    ax.barh(yi, v, .7, xerr=[[v - lo], [hi - v]], color=c, hatch=h, edgecolor='black', lw=.6, error_kw=dict(elinewidth=.8, capsize=2))
    ax.text(hi + .8, yi, f'{v:.1f} s', va='center', fontsize=10)
ax.set_yticks(list(y)); ax.set_yticklabels([r['step'] for r in G]); ax.tick_params(axis='y', length=0)
ax.set_xlim(0, float(G[0]['max_s']) * 1.18); ax.set_xlabel('G3_circuit: time of one call to pdgssvx3d (s)')
save(fig, 'g3_steps')
