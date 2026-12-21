"""Figure 2 of the manuscript: one step of the enclosure, computed (not sketched).  args: base folder
(a) a single unit with three gates: the two comparison solutions of Lemma 1 and 45 admissible solutions (each gate oscillates or is held at one end of its range);
(b) one unit of a random liquid time-constant network (differential form), step h = 7: bounds for the a-priori ranges, after one and after six iterations, with sampled solutions;
(c) the same step, first twelve units at t = h: returned box, one frozen-gate step of the differential inequalities, and the range of the sampled solutions."""
import sys, os
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(sys.argv[1], 'src'))
from gated import DiffLTC, flow, enclose, rk4
b = sys.argv[1]; out = b + r'/figures'; os.makedirs(out, exist_ok=True)
BL, OR, GR, INK = '#1f5fbf', '#d9541e', '#9a9a9a', '#191919'
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7, 'legend.frameon': False, 'legend.fontsize': 8, 'xtick.direction': 'out', 'ytick.direction': 'out'})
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
f, ax = plt.subplots(1, 3, figsize=(6.5, 2.5))
for a, left in zip(ax, (30, 192, 354)):
    a.set_position([left/468, 28/180, 109/468, 134/180])
    a.xaxis.set_label_coords(.5, -17/134)
    a.yaxis.labelpad = 1

# (a) one unit, three gates
E = np.array([[-1.0, 0.3, 1.0]]); fl = np.array([[0.10, 0.20, 0.05]]); fh = np.array([[0.60, 0.50, 0.90]]); l0, u0, h = -0.20, 0.10, 4.0; T = np.linspace(0, h, 401); g = np.random.default_rng(3); a = ax[0]
zu = np.array([flow([u0], t, E, fh, fl)[0] for t in T]); zl = np.array([flow([l0], t, E, fl, fh)[0] for t in T]); dt = T[1] - T[0]
for k in range(45):                                                      # admissible solutions: every gate moves smoothly inside its range, or stays at one end
    y = [g.uniform(l0, u0)]; om, ph, md_ = g.uniform(.5, 4, 3), g.uniform(0, 6.28, 3), g.integers(0, 3, 3)
    for i in range(len(T) - 1):
        s = np.where(md_ == 0, .5 + .5 * np.sin(om * T[i] + ph), md_ - 1.0); ff = fl[0] + (fh[0] - fl[0]) * s; c = ff.sum(); e = (ff * E[0]).sum() / c; y.append(e + (y[-1] - e) * np.exp(-c * dt))
    y = np.array(y); assert (y <= zu + 1e-9).all() and (y >= zl - 1e-9).all(); a.plot(T, y, c=GR, lw=.32, alpha=.48)
a.plot(T, zu, c=BL, lw=1.15); a.plot(T, zl, c=BL, lw=1.15)
for e_, nm in zip(E[0], ('$E_1$', '$E_2$', '$E_3$')): a.axhline(e_, c=INK, lw=.6, ls=(0, (4, 3))); a.text(h * 1.02, e_, nm, va='center', ha='left', fontsize=8)
ts = T[np.argmax(zu >= 0.3)]; a.plot([ts], [0.3], 'o', mfc='white', mec=BL, ms=3.8, mew=.9, zorder=5); a.annotate('switch at $E_2$', (ts, 0.3), xytext=(.06, .76), fontsize=8, ha='left', zorder=4, arrowprops=dict(arrowstyle='-', lw=.6, color=INK, shrinkA=1, shrinkB=3))
a.text(2.93, zu[-1] + .065, 'largest solution', color=BL, fontsize=8, ha='center'); a.text(2.75, zl[-1] - .20, 'smallest solution', color=BL, fontsize=8, ha='center')
a.set(xlim=(0, h), ylim=(-1.12, 1.12), xlabel='$t$', ylabel='$y$', title='(a) Comparison solutions'); a.set_xticks([0, 1, 2, 3, 4]); a.set_yticks([-1, -.5, 0, .5, 1])

# (b), (c) random liquid time-constant network (differential form), one long step after two earlier gaps
h = 7.0; r0 = e = 0.05; S = 400; n = 16; best = None
for seed in range(60):
    g = np.random.default_rng(seed); net = DiffLTC(n, 4, g, 1.0); c = np.zeros(n); X = c + g.uniform(-r0, r0, (S, n)); X[: S // 2] = c + r0 * np.sign(X[: S // 2] - c); l, u = c - r0, c + r0
    for warm in range(2): i0 = g.normal(size=4); I = i0 + e * np.sign(g.uniform(-1, 1, (S, 4))); X = rk4(net, X, I, h, 700); l, u = enclose(net, l, u, i0 - e, i0 + e, h)
    i0 = g.normal(size=4); I = i0 + e * g.uniform(-1, 1, (S, 4)); I[: S // 2] = i0 + e * np.sign(I[: S // 2] - i0); il, ih = i0 - e, i0 + e
    ls, us = enclose(net, l, u, il, ih, h); lf, uf = enclose(net, l, u, il, ih, h, frozen=True); Xe = rk4(net, X, I, h, 700); assert ((Xe >= ls - 1e-9) & (Xe <= us + 1e-9)).all()
    R = []; flo, fhi = net.apriori(il, ih)
    for it in range(7): R.append((flow(l, h, net.E, flo, fhi), flow(u, h, net.E, fhi, flo))); flo, fhi = net.gates(np.minimum(l, R[-1][0]), np.maximum(u, R[-1][1]), il, ih)
    w = [R[i][1] - R[i][0] for i in (0, 1, 6)] + [np.ptp(Xe, 0)]; sep_ = np.minimum(np.minimum(w[0] / w[1], w[1] / w[2]), w[2] / w[3]) * (w[0] / w[3] < 14) * (np.arange(n) < 12); k = int(np.argmax(sep_))
    miss = ((Xe < lf - 1e-9) | (Xe > uf + 1e-9)).mean(0); score = sep_[k] + .2 * (miss[:12] > .05).sum()
    if best is None or score > best[0]: best = (score, seed, net, l, u, il, ih, X, I, Xe, ls, us, lf, uf, miss, k, [float(q[k]) for q in w])
score, seed, net, l, u, il, ih, X, I, Xe, ls, us, lf, uf, miss, k, wk = best; print('network seed', seed, '| unit shown in (b):', k + 1, '| widths at t = h for this unit: a-priori, one iteration, six iterations, solutions', np.round(wk, 4))
Tt = np.linspace(0, h, 141); traj = [X]
for i in range(len(Tt) - 1): traj.append(rk4(net, traj[-1], I, Tt[1] - Tt[0], 10))
traj = np.array(traj); rng = {}; flo, fhi = net.apriori(il, ih)
for it in range(7): rng[it] = (np.array([flow(l, t, net.E, flo, fhi) for t in Tt]), np.array([flow(u, t, net.E, fhi, flo) for t in Tt])); flo, fhi = net.gates(np.minimum(l, rng[it][0][-1]), np.maximum(u, rng[it][1][-1]), il, ih)
a = ax[1]
for it, col in ((0, '#e9f0fb'), (1, '#cfdff6'), (6, '#a9c6ef')): a.fill_between(Tt, rng[it][0][:, k], rng[it][1][:, k], color=col, lw=0)
for j in range(0, S, 8): a.plot(Tt, traj[:, j, k], c='#444444', lw=.32)
for it, ls_, lw in ((0, (0, (4, 2)), 1.0), (1, (0, (1.2, 1.4)), .95), (6, '-', 1.15)): a.plot(Tt, rng[it][0][:, k], c=BL, lw=lw, ls=ls_); a.plot(Tt, rng[it][1][:, k], c=BL, lw=lw, ls=ls_, label={0: 'a-priori ranges', 1: 'one iteration', 6: 'six iterations'}[it])
a.plot([], [], c='#444444', lw=.7, label='solutions'); a.set(xlim=(0, h), xlabel='$t$', ylabel=f'$y_{{{k + 1}}}$', title='(b) Bounds during the iteration'); a.set_xticks([0, h], ['0', '$h$']); a.set_ylim(-.0006, .074); a.set_yticks([0, .02, .04, .06])
a.legend(loc='upper left')
assert (traj[:, :, k] >= rng[6][0][:, k][:, None] - 1e-9).all() and (traj[:, :, k] <= rng[6][1][:, k][:, None] + 1e-9).all()
a = ax[2]; x = np.arange(1, 13); mid = (Xe.min(0) + Xe.max(0)) / 2
for i in range(12):
    a.add_patch(plt.Rectangle((x[i] - .32, ls[i] - mid[i]), .64, us[i] - ls[i], fc='#cfdff6', ec=BL, lw=.65)); a.add_patch(plt.Rectangle((x[i] - .13, Xe[:, i].min() - mid[i]), .26, np.ptp(Xe[:, i]), fc='#444444', ec='none'))
    for q in (lf[i], uf[i]): a.plot([x[i] - .32, x[i] + .32], [q - mid[i]] * 2, c=OR, lw=1.0, solid_capstyle='butt')
a.add_patch(plt.Rectangle((0, 0), 0, 0, fc='#cfdff6', ec=BL, lw=.65, label='Algorithm 1')); a.add_patch(plt.Rectangle((0, 0), 0, 0, fc='#444444', ec='none', label='solutions')); a.plot([], [], c=OR, lw=1.0, label='frozen ranges')
m = max(np.abs(us - mid)[:12].max(), np.abs(ls - mid)[:12].max()) * 1.08; a.set(xlabel='Unit', ylabel='$y_i(h)$, centred', title='(c) Boxes at the end of the step', xlim=(.4, 12.6), ylim=(-m, m * 1.05)); a.set_xticks(x, [str(q) if q % 2 else '' for q in x]); a.legend(loc='upper left')
a.set_yticks([-.04, -.02, 0, .02, .04])
f.savefig(out + r'/fig2_step.png', dpi=500); f.savefig(out + r'/fig2_step.pdf')
print('(c): units among the first twelve whose frozen-gate box misses a sampled solution:', [int(i + 1) for i in range(12) if miss[i] > 0], '| share of states missed, all 16 units:', round(float(miss.mean()), 3))
