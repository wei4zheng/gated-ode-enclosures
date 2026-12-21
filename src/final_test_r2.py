"""Second run of the final test.  Reason: in the first run (final_test.py, final_new.txt) the euro inputs before the first euro record (1999-01-05) were
filled with the first euro record, i.e. with later data; those days are in the training period of all four windows.
Only change to the data, fixed before this run was started: until a market has 60 records its inputs are neutral (return 0, |return| 0, tail quantile 1.96 sd), and
the logistic-regression features likewise (0; the common-shock column is recomputed).  Labels were already masked there.
Models, settings, seeds, windows, scenarios and the four criteria are those of the first run.
Additions that are not part of the criteria: 'plain2' = ordinary training with the batch size, learning rate and epoch limit of the interval training; intervals of both ordinary versions; widths for 1/4/16 steps.
args: base folder, [epochs override for a dry run]   (SPLIT=test in the environment)"""
import sys, os, time, pickle
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nets as NN
NN.N = ['EUR', 'AUD', 'KRW', 'INR']; NN.K = 4
import enclosure as E, enclosure2 as Q
from design_check import raw, ap
from sklearn.linear_model import LogisticRegression
K, dev, sg, md = NN.K, NN.dev, torch.sigmoid, Q.md
assert E.K == Q.K == K and (E.LAM0, E.RHO, E.T) == (.03, .5, 60) and NN.FOLDS[0][2] == 2016
base = sys.argv[1]; ov = int(sys.argv[2]) if len(sys.argv) > 2 else 0; S = 1 if ov else 3; path = base + r'/data/panel_new.npz'; last = NN.FOLDS[-1][2]; dst = base + r'/results/final_r2' + ('_dry' if ov else '') + '.pkl'
D, H = [list(q) for q in (raw(path, last, 0), NN.data(path, last))]; z = np.load(path); cal = z['SPX_d'][z['SPX_y'] <= last]
for j, m in enumerate(NN.N):
    b = np.searchsorted(z[m + '_d'], cal, side='right') < 60; assert not D[2][b, j].any(); D[0][b, j, :3] = (0, 0, 1.96); H[0][b, j, :6] = 0; print(m, 'neutral days', int(b.sum()), flush=True)
H[0][:, :, 9] = H[0][:, :, 0].clip(max=0).mean(1, keepdims=True)
n = lambda q: q.cpu().numpy(); out = {'yr': D[4], 'markets': NN.N}; tot = {}; CFG = {'GRU': (128, 1e-3, 40, 0.), 'LSTM': (128, 1e-3, 40, 0.), 'plain': (128, 1e-3, 40, 0.), 'plain2': (256, 2e-3, 60, 0.), 'cert': (256, 2e-3, 60, .3)}
for fi, fold in enumerate(NN.FOLDS[:1] if ov else NN.FOLDS):
    G, (tr, va, ev) = E.setup(*D, fold); Xt = D[0][n(tr)]; ft = Q.Feat(Xt.mean((0, 1)), Xt.std((0, 1)) + 1e-6); Y, M = n(G[1][ev]), n(G[2][ev]) > 0; w = torch.arange(-E.T + 1, 1, device=dev); X, gp = G[0][ev[:, None] + w], G[3][ev[:, None] + w]; pm = [torch.randperm(len(ev), generator=torch.Generator().manual_seed(s)).to(dev) for s in range(S)]; res = {}
    GH, _ = E.setup(*H, fold); f = lambda q: np.concatenate([n(GH[0][q]), np.tile(np.eye(K)[None], (len(q), 1, 1))], -1); m_ = n(G[2][tr]) > 0; res['Logit'] = LogisticRegression(C=.1, max_iter=2000).fit(f(tr)[m_], n(G[1][tr])[m_]).predict_proba(f(ev).reshape(-1, GH[0].shape[-1] + K))[:, 1].reshape(Y.shape)
    for m, (bs, lr, ep, kap) in CFG.items():
        P, Z = [], []; t0 = time.time(); rnn = m in ('GRU', 'LSTM')
        for s in range(S):
            torch.manual_seed(s); net = NN.Seq(G[0].shape[-1], m.lower()).to(dev) if rnn else Q.Net(G[0].shape[-1]).to(dev); Q.BS, Q.LR = bs, lr; Q.fit(net, G, ft, tr, va, s, kap, epochs=ov or ep); a = () if rnn else (4,); sh = X.clone(); sh[:, :-1] = X[pm[s]][:, :-1]
            with torch.no_grad(): P.append(np.concatenate([n(sg(net(x, g, *a))) for x, g in zip(X.split(512), gp.split(512))])); Z.append(np.concatenate([n(sg(net(x, g, *a))) for x, g in zip(sh.split(512), gp.split(512))]))
            out['net', fi, m, s] = {k: v.cpu() for k, v in net.state_dict().items()}
            if not rnn:
                torch.cuda.empty_cache(); net.double(); i = torch.linspace(0, len(ev) - 1, 24, device=dev).long(); x, g = X[i].double(), gp[i].double(); r = ft.r(x); rg = torch.Generator(device=dev).manual_seed(5); ms = torch.rand(r.shape, generator=rg, device=dev) < .05; ms[:, -1] = False; la = torch.zeros_like(ms); la[torch.arange(len(x)), -1, torch.arange(len(x)) % K] = True
                SC = [(f'return error {e}', r - e, r + e) for e in (.05, .1, .2)] + [(q, torch.where(c, -2.5, r), torch.where(c, 2.5, r)) for q, c in (('5% past returns missing', ms), ('one market missing today', la))]
                for nm, l, u in SC if m == 'cert' else [SC[1], SC[4]]:
                    al, ah = Q.attack(net, ft, x, l, u, g); Xl, Xh = ft.box(x, l, u); aw = sg(ah) - sg(al); sel = la[:, -1] if nm.startswith('one') else torch.ones_like(aw, dtype=bool)
                    with torch.no_grad():
                        v = -1e9; wd, mx = [], []
                        for k in (1, 4, 16): a1, c1 = net.box(Xl, Xh, g, k, it=4); v = max(v, float((a1 - al).max()), float((ah - c1).max())); wd.append(md((sg(c1) - sg(a1))[sel]))
                        for k in (1, 4, 16): a2, c2 = net.box(Xl, Xh, g, k, 'mixed'); mx.append(float(((al < a2 - 1e-9) | (ah > c2 + 1e-9))[sel].double().mean()))
                    row = (v, md(aw[sel]), *wd, md(((sg(c1) - sg(a1)) / aw.clamp(min=1e-12))[sel]), *mx); tot.setdefault((m, nm), []).append(row); print(f'  fold {fi} {m} seed {s} {nm:25s} violation {v:.1e} attained {row[1]:.4f} width 1/4/16 ' + '/'.join(f'{q:.4f}' for q in wd) + f' ratio {row[5]:.2f} embedding-Euler escapes ' + '/'.join(f'{q:.0%}' for q in mx), flush=True)
            torch.cuda.empty_cache()
        res[m] = np.mean(P, 0); res[m + ' shuffled'] = np.mean(Z, 0); print(f'fold {fi} {m} {time.time() - t0:.0f}s', flush=True)
    out['P', fi] = (n(ev), Y, M, res); ll = lambda P: float(-(np.where(Y > 0, np.log(P.clip(1e-6)), np.log((1 - P).clip(1e-6))))[M].mean()); out['score', fi] = {k: (ap(v, Y, M), ll(v)) for k, v in res.items()}; print(f'fold {fi} {fold} AUPRC / log loss', {k: (round(a, 4), round(b, 4)) for k, (a, b) in out['score', fi].items()}, flush=True); out['tot'] = tot; pickle.dump(out, open(dst, 'wb'))
print('\nMEAN over windows: AUPRC / log loss'); W = [k[1] for k in out if k[0] == 'score']
for k in out['score', 0]: print(f'  {k:16s} ' + ' / '.join(f'{np.mean([out["score", f][k][i] for f in W]):.5f}' for i in (0, 1)))
print('INTERVALS, median over models: worst violation | attained | width 1/4/16 steps | ratio (16 steps) [min, max] | mean escape share of embedding Euler 1/4/16')
for (m, k), v in tot.items(): v = np.array(v); q = np.median(v, 0); print(f'  {m:7s}{k:25s} {v[:, 0].max():.1e} | {q[1]:.4f} | ' + '/'.join(f'{c:.4f}' for c in q[2:5]) + f' | {q[5]:.2f} [{v[:, 5].min():.2f}, {v[:, 5].max():.2f}] | ' + '/'.join(f'{c:.0%}' for c in v[:, 6:].mean(0)))
