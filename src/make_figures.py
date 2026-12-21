"""Data figures of the manuscript, from saved results and frozen networks (no training).  args: base folder"""
import sys, os, re, pickle, datetime as dt
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
b = sys.argv[1]; out = b + r'/figures'; os.makedirs(out, exist_ok=True)
C = dict(blue='#257de0', orange='#f47230', aqua='#00b894', ink='#191919', grey='#666666')
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7, 'legend.frameon': False, 'legend.fontsize': 8, 'axes.grid': True, 'grid.color': '#e3e3e3', 'grid.linewidth': .5, 'axes.axisbelow': True})
save = lambda f, n: (f.savefig(out + rf'/{n}.png', dpi=400, bbox_inches='tight'), f.savefig(out + rf'/{n}.pdf', bbox_inches='tight'), plt.close(f))
# --- Figure 6: warning intervals of one frozen network on two test markets, first half of 2020 (illustration only)
import torch, nets as NN
NN.N = ['EUR', 'AUD', 'KRW', 'INR']; NN.K = 4; NN.FOLDS = [(2010, 2012, 2016), (2014, 2016, 2019), (2017, 2019, 2022), (2020, 2022, 2026)]
import enclosure as En, enclosure2 as Q
from design_check import raw
path = b + r'/data/panel_new.npz'; D = raw(path, 2026, 0); e_ = np.searchsorted(np.load(path)['EUR_d'], np.load(path)['SPX_d'][np.load(path)['SPX_y'] <= 2026], side='right') < 60; assert (D[0][:, 0, 0][e_] == D[0][0, 0, 0]).sum() > 2000; NEU = [np.searchsorted(np.load(path)[q + '_d'], np.load(path)['SPX_d'][np.load(path)['SPX_y'] <= 2026], side='right') < 60 for q in NN.N]
for j_, q_ in enumerate(NEU): D[0][q_, j_, :3] = (0, 0, 1.96)                      # same neutral fill as final_test_r2.py
G, (tr, va, ev) = En.setup(*D, NN.FOLDS[2]); o = pickle.load(open(b + r'/results/final_r2.pkl', 'rb')); Xt = D[0][tr.cpu().numpy()]; ft = Q.Feat(Xt.mean((0, 1)), Xt.std((0, 1)) + 1e-6)
cal = np.load(path)['SPX_d']; days = np.array([dt.date.fromordinal(int(z)) for z in cal[ev.cpu().numpy()]]); s = np.array([dt.date(2020, 1, 2) <= z <= dt.date(2020, 6, 30) for z in days]); ii = ev[torch.tensor(s, device=ev.device)]; w = torch.arange(-En.T + 1, 1, device=ev.device); X, gp = G[0][ii[:, None] + w].double(), G[3][ii[:, None] + w].double()
net = Q.Net(G[0].shape[-1]).to(NN.dev); net.load_state_dict(o['net', 2, 'cert', 0]); net.double().eval(); r = ft.r(X)
with torch.no_grad(): mid = torch.sigmoid(net(X, gp, 1)).cpu().numpy(); B = {e: [torch.sigmoid(torch.cat(z)).cpu().numpy() for z in zip(*[net.box(*ft.box(x, q - e, q + e), h, 1, it=4) for x, q, h in zip(X.split(32), r.split(32), gp.split(32))])] for e in (.1, .2)}
Y, M = D[1][ii.cpu().numpy()], D[2][ii.cpu().numpy()] > 0; t = days[s]
f, ax = plt.subplots(2, 1, figsize=(7.2, 3.7), sharex=True, constrained_layout=True)
for a, j, nm in zip(ax, (1, 2), ('Australian dollar', 'Korean won')):
    a.fill_between(t, B[.2][0][:, j], B[.2][1][:, j], color='#b6d5f8', lw=0, label='Interval, return error 0.2'); a.fill_between(t, B[.1][0][:, j], B[.1][1][:, j], color='#519ced', lw=0, label='Interval, return error 0.1'); a.plot(t, mid[:, j], c=C['ink'], lw=.9, label='Point warning'); e = (Y[:, j] > 0) & M[:, j]; a.plot(t[e], np.full(e.sum(), -.035), '|', c=C['orange'], ms=6, mew=1.2, label='Extreme loss within 5 days'); a.set(ylim=(-.07, None), ylabel='Warning probability'); a.set_title(nm, fontsize=9, loc='left')
import matplotlib.ticker as mt
for a in ax: a.yaxis.set_major_locator(mt.MultipleLocator(.2)); a.yaxis.set_major_formatter(mt.FormatStrFormatter('%.1f'))   # same ticks in both panels
ax[0].legend(ncol=4, loc='lower center', bbox_to_anchor=(.5, 1.12), columnspacing=1.2, handlelength=1.5); ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')); save(f, 'fig6_intervals')
print('inside:', all(((mid >= B[e][0] - 1e-9) & (mid <= B[e][1] + 1e-9)).all() for e in B), 'median width', {e: np.round(np.median(B[e][1] - B[e][0], 0), 3) for e in B}, 'days', len(t), 'days by window', [len(o['P', k][0]) for k in range(4)], 'valid labels', [int(o['P', k][2].sum()) for k in range(4)], 'events', [int(np.nansum(o['P', k][1][o['P', k][2]])) for k in range(4)])
# facts for the text: logit widths by month, decay rates, coupling, position of the point value for all windows
lo = lambda p: np.log(p / (1 - p)); mo = np.array([z.month for z in t])
for e in B: print('error', e, 'by month Jan..Jun: median probability width', {nm: [round(float(np.median((B[e][1] - B[e][0])[mo == k, j])), 3) for k in range(1, 7)] for j, nm in ((1, 'AUD'), (2, 'KRW'))}, 'median logit width', {nm: [round(float(np.median((lo(B[e][1]) - lo(B[e][0]))[mo == k, j])), 3) for k in range(1, 7)] for j, nm in ((1, 'AUD'), (2, 'KRW'))}, 'largest probability width', {nm: round(float((B[e][1] - B[e][0])[:, j].max()), 3) for j, nm in ((1, 'AUD'), (2, 'KRW'))})
import torch.nn.functional as F
R = {v: [] for v in ('plain', 'plain2', 'cert')}
for fi in range(4):
    G, (tr, va, ev) = En.setup(*D, NN.FOLDS[fi]); x = G[0][ev]
    for v in R:
        for s in range(3):
            q = Q.Net(x.shape[-1]).to(NN.dev); q.load_state_dict(o['net', fi, v, s]); la = En.LAM0 + F.softplus(q.lam(x)); R[v].append([float(la.median()), float(la.flatten().float()[::7].quantile(.95)), float(q.W().abs().sum(1).max()), float(q.W().abs().sum(1).median())])
for v in R: print(v, 'median rate / 95% rate / largest column sum / median column sum, median over 12 nets', np.round(np.median(np.array(R[v]), 0), 4))
