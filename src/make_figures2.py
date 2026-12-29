"""Data figures 3, 4 and 5 of the paper, from saved result files (no training, no new computation).  args: base folder
fig3_networks: random graph networks (network_table.txt, second_order.txt)
fig4_ltc:      random liquid time-constant networks (ltc_exact_A.txt, ltc_exact_table.txt: the tables of ltc_checks_A.txt and ltc_table.txt with full precision; ltc_checks_BC.txt)
fig5_training: computed width against attained width for every trained network (final_r2.pkl; liquid networks: trained, 120 days, as in Table 3)"""
import sys, os, re, pickle
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
b = sys.argv[1]; out = b + r'/figures'; os.makedirs(out, exist_ok=True)
BL, OR, AQ, INK, GR = '#1f5fbf', '#d9541e', '#0a8f76', '#191919', '#9a9a9a'
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7, 'legend.frameon': False, 'legend.fontsize': 8, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .5, 'axes.axisbelow': True})
save = lambda f, n: (f.savefig(out + rf'/{n}.png', dpi=500), f.savefig(out + rf'/{n}.pdf'), plt.close(f))
rd = lambda n: open(b + rf'/results/{n}.txt', encoding='utf-8-sig').read(); fl = float
plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 9, 'axes.titlesize': 8.5,
    'axes.titlepad': 5, 'axes.labelpad': 2, 'axes.linewidth': .6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.major.pad': 2, 'ytick.major.pad': 2,
    'xtick.major.width': .6, 'ytick.major.width': .6,
    'legend.borderpad': .1, 'legend.borderaxespad': .4,
    'legend.handlelength': 1.45, 'legend.handletextpad': .45,
    'legend.labelspacing': .18, 'grid.color': '#eeeeee',
    'grid.linewidth': .35, 'pdf.fonttype': 42
})
K = dict(ms=3.25, lw=1.05, mew=.55)


def panels():
    f, ax = plt.subplots(1, 3, figsize=(6.5, 2.5))
    for a, left in zip(ax, (31, 191, 354)):
        a.set_position([left/468, 28/180, 110/468, 134/180])
        a.xaxis.set_label_coords(.5, -17/134)
    return f, ax


def rows(name, key):
    """{(coupling, r0, gap): {method: (missed, width), 'spread': x}} from ltc_exact_A.txt / ltc_exact_table.txt"""
    R = {}
    for l in rd(name).splitlines():
        m = re.match(key + r'=(\S+) r0=(\S+) e=\S+ gap=(\S+): (.*)', l.strip())
        if not m: continue
        d = {}
        for part in m[4].split(' | '):
            p = part.split(); d[p[0]] = (fl(p[1]), fl(p[2])) if len(p) == 3 else fl(p[1])
        R[fl(m[1]), fl(m[2]), fl(m[3])] = d
    return R


if __name__ == '__main__':
    # ---------------- Figure 3: random graph networks, q0 = 0.95
    g = [.1, 1, 3, 7, 15]; N, S = rd('network_table'), rd('second_order')
    L = [l for l in N.splitlines() if l.startswith('  q=0.95 gap')]; pick = lambda m: [(fl(re.search(m + r' ([\d.]+)%', l)[1]), fl(re.search(m + r' [\d.]+% / (\S+)', l)[1])) for l in L]; assert len(L) == 5
    E = {k: [fl(z) for z in re.findall(r'(\d\.\d+e[+-]\d+)', next(l for l in S.splitlines() if l.startswith('  q=0.95 ' + k)))] for k in ('first', 'second')}
    import json; T4 = sorted((r for r in json.load(open(b + r'/refinement/T4.json', encoding='utf-8')) if r['q'] == .95), key=lambda r: r['n'])
    assert [r['n'] for r in T4] == [2 ** i for i in range(9)] and all(abs(T4[i][k] / E[k][i] - 1) < 6e-3 for k in E for i in range(7)); E = {k: [r[k] for r in T4] for k in E}   # extends the old file to 1/256
    f, ax = panels()
    a = ax[0]
    second_style = dict(K, ms=4, mfc='white', mec=AQ)
    for k, c, m, nm in (('first', BL, '-o', 'First order'), ('second', AQ, '--s', 'Second order'), ('fine', GR, '-.D', 'Embedding, resolved')): a.plot(g, [z[1] for z in pick(k)], m, c=c, label=nm, zorder=2.1 if k == 'first' else 2, **(second_style if k == 'second' else K))
    a.set(xscale='log', ylim=(0, 1.), xlabel='Gap length', ylabel='Median box width', title='(a) Width, one step per gap'); a.legend(loc='upper left', borderaxespad=.45)
    a = ax[1]
    for k, c, m, nm in (('RK4', OR, ':^', 'Embedding, RK4'), ('expEuler', GR, '-.D', 'Embedding, exp. Euler'), ('first', BL, '-o', 'Proposed, both')): a.plot(g, [z[0] for z in pick(k)], m, c=c, label=nm, clip_on=False, zorder=3, **K)
    a.set(xscale='log', ylim=(0, 100), xlabel='Gap length', ylabel='States outside the box (%)', title='(b) Solutions missed'); a.set_yticks([0, 25, 50, 75, 100]); 
    for t, xy, off, ha, va in (('Embedding, RK4', (3, pick('RK4')[2][0]), (-6, 0), 'right', 'center'), ('Embedding,\nexp. Euler', (15, pick('expEuler')[4][0]), (-20, 15), 'center', 'bottom'), ('Proposed,\nboth', (.3, 0), (0, 9), 'center', 'bottom')):
        a.annotate(t, xy, xytext=off, textcoords='offset points', ha=ha, va=va, fontsize=8, color='#222222', linespacing=1.0)
    for a in ax[:2]: a.set_xticks(g, [str(z) for z in g]); a.minorticks_off()
    a = ax[2]; n = 2 ** np.arange(9)
    for k, c, m, o in (('first', BL, '-o', 1), ('second', AQ, '--s', 2)): a.plot(n, E[k], m, c=c, label=f'{k.capitalize()} order', **(second_style if k == 'second' else K)); a.annotate(f'slope $-{o}$', (n[4], E[k][4]), xytext=(-3, 7), textcoords='offset points', fontsize=8, color="#555555")
    a.set(xscale='log', yscale='log', xlabel='Steps per unit gap', ylabel='Largest box width', title='(c) Exactly known data'); a.set_xticks(n, [str(z) if z in (1, 4, 16, 64, 256) else '' for z in n]); a.minorticks_off(); a.legend(loc='lower left', borderaxespad=.45)
    for a in ax: a.title.set_fontsize(8.5)
    save(f, 'fig3_networks')

    # ---------------- Figure 4: random liquid time-constant networks
    Dm, Sy = rows('ltc_exact_A', 'scale'), rows('ltc_exact_table', 'wmax'); g = [.1, 1., 3., 7.]
    f, ax = panels()
    a = ax[0]
    for k, c, m, nm in (('sep1', OR, ':^', 'Separable bound'), ('flow1', BL, '-o', 'Algorithm 1, one step'), ('flow4', AQ, '--s', 'Algorithm 1, four steps'), ('emb', GR, '-.D', 'Inequalities (19), resolved')): a.plot(g, [Dm[1., .05, q][k][1] for q in g], m, c=c, mfc='none' if c == AQ else c, label=nm, **(dict(K, ms=4) if c == AQ else K))
    a.plot(g, [Dm[1., .05, q]['spread'] for q in g], '-', c=INK, lw=.9, label='Spread of solutions')
    a.set(xscale='log', yscale='log', ylim=(3e-3, 4), xlabel='Gap length', ylabel='Median box width', title='(a) Width, differential form'); handles, labels = a.get_legend_handles_labels()
    order = [3, 2, 1, 4, 0]
    a.legend([handles[i] for i in order], [labels[i] for i in order], loc='upper left', labelspacing=.09)
    a = ax[1]
    for R, key, c, m, nm in ((Dm, 1., BL, '-o', 'Differential, $\\sigma_W=1$'), (Dm, 3., BL, '--s', 'Differential, $\\sigma_W=3$'), (Sy, 1., OR, '-^', 'Synaptic, $w_{\\mathrm{max}}=1$'), (Sy, 3., OR, '--D', 'Synaptic, $w_{\\mathrm{max}}=3$')):
        if all((key, .05, q) in R for q in g): a.plot(g, [100 * R[key, .05, q]['frozen'][0] for q in g], m, c=c, label=nm, clip_on=False, zorder=3, **K)
    a.set(xscale='log', ylim=(0, 60), xlabel='Gap length', ylabel='States outside the box (%)', title='(b) One step with frozen ranges'); a.legend(loc='upper left', borderaxespad=.45, labelspacing=.2)
    for a in ax[:2]: a.set_xticks(g, ['0.1', '1', '3', '7']); a.minorticks_off()
    a = ax[2]; T = rd('ltc_checks_BC'); n = [1, 2, 4, 8, 16, 32, 64]
    for nm, lab, c, m in (('differential form scale 1', 'Differential, $\\sigma_W=1$', BL, '-o'), ('synaptic form', 'Synaptic, $w_{\\mathrm{max}}=1$', OR, '-^')):
        d = [fl(re.search(rf'{nm} r0=0.05 e=0.05 n=\s*{q}: distance (\S+)', T)[1]) for q in n]; a.plot(n, d, m, c=c, label=lab, **K); print(nm, 'distance', d, 'ratios', np.round(np.array(d[:-1]) / np.array(d[1:]), 2))
    a.plot([4, 32], [1.6e-2, 2e-3], '-', c=GR, lw=.6); a.text(15, 7e-3, 'slope $-1$', fontsize=8, color="#555555")
    a.set(xscale='log', yscale='log', xlabel='Steps per gap, $n$', ylabel='Distance to the box of (19)', title='(c) Small steps'); a.set_xticks(n, [str(z) for z in n]); a.minorticks_off(); a.legend(loc='lower left', borderaxespad=.45)
    for a in ax: a.title.set_fontsize(8.5)
    save(f, 'fig4_ltc')

    # ---------------- Figure 5: computed width against attained width, one mark per trained network, return error 0.1
    import torch  # needed to unpickle
    o = pickle.load(open(b + r'/results/final_r2.pkl', 'rb')); tot = o['tot']; f, a = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True); PT = []
    for m, mk, c, fill, nm in (('plain2', 'o', BL, False, 'Graph model, ordinary training'), ('cert', 'o', BL, True, 'Graph model, interval training')):
        v = np.array(tot[m, 'return error 0.1']); a.plot(v[:, 1], v[:, 4], mk, mfc=c if fill else 'white', mec=c, ms=4.5, mew=1.0, ls='none', label=nm); PT += [v[:, [1, 4]]]
    import glob, json
    q = [json.load(open(z, encoding='utf-8')) for z in glob.glob(b + r'/trained/part*_0.json') + glob.glob(b + r'/trained/supplement/part*_0.json')]; assert len(q) == 18 and all(r['error'] == .1 for r in q), len(q)
    if q:
        for m, fill, nm in (('plain', False, 'Liquid network, ordinary training'), ('cert', True, 'Liquid network, interval training')):
            v = np.array([(r['attained'], r['ours16']) for r in q if r['key'][1] == m])
            if len(v): a.plot(v[:, 0], v[:, 1], 's', mfc=OR if fill else 'white', mec=OR, ms=4.5, mew=1.0, ls='none', label=nm); PT += [v]; print(m, 'liquid networks plotted', len(v))
    PT = np.concatenate(PT); x0, y0 = min(3e-3, .6 * PT[:, 0].min()), min(3e-3, .6 * PT[:, 1].min()); print('figure 5: attained', PT[:, 0].min(), PT[:, 0].max(), 'computed', PT[:, 1].min(), PT[:, 1].max()); assert PT[:, 0].max() < .2 and PT[:, 1].max() < 1.5
    x = np.array([x0 / 2, 1.0]); a.grid(False)
    # Apply print styling after the original data-loading and plotting block.
    f.set_layout_engine('none')
    f.set_size_inches(3.54, 2.86)
    plt.setp(a.lines, markersize=3, markeredgewidth=.65)
    a.set_position([.125, .34/2.86, .775, 1 - (.34 + .06)/2.86])
    a.set(xscale='log', yscale='log', xlim=(x0, .2), ylim=(y0, 3.), xlabel='Attained width', ylabel='Computed interval width')
    a.minorticks_off()
    a.legend(loc='upper left', handlelength=1, handletextpad=.3)
    dx, dy = np.diff(a.transData.transform([[.01, .01], [.1, .1]]), axis=0)[0]
    angle = np.degrees(np.arctan2(dy, dx))
    for r in (1, 3, 10):
        a.plot(x, r * x, '-', c=GR, lw=.6, zorder=1)
        a.annotate(f'ratio {r}', (.114, r * .114), xytext=(0, 4),
                   textcoords='offset points', fontsize=8, color='#555555',
                   ha='center', va='bottom', rotation=angle, rotation_mode='anchor')
    save(f, 'fig5_training')
    print('figures written')
