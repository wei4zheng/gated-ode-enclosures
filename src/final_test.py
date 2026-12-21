"""One-off final test with everything frozen.  args: base folder, panel name, markets(comma), out tag, seeds, SPLIT via env (dev|test), [epochs override for dry runs]"""
import sys, os, time, pickle
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nets as NN
NN.N = sys.argv[3].split(','); NN.K = len(NN.N)                       # must precede the imports below
import enclosure as E, enclosure2 as Q
from design_check import raw, ap
from sklearn.linear_model import LogisticRegression
K, dev, sg, md = NN.K, NN.dev, torch.sigmoid, Q.md
assert E.K == Q.K == K and (E.LAM0, E.RHO, E.T) == (.03, .5, 60)

base, panel, tag, S = sys.argv[1], sys.argv[2], sys.argv[4], int(sys.argv[5]); ov = int(sys.argv[6]) if len(sys.argv) > 6 else 0; path = base + rf'/data/{panel}.npz'; last = NN.FOLDS[-1][2]
D = raw(path, last, 0); H = NN.data(path, last); out = {'yr': D[4], 'markets': NN.N}; tot = {}
print('markets', NN.N, 'folds', NN.FOLDS, 'days', len(D[4]), 'event rate', dict(zip(NN.N, np.round(np.nanmean(D[1], 0), 3))), flush=True)


def build(m, d):
    if m in ('GRU', 'LSTM'): return NN.Seq(d, m.lower()).to(dev)
    return Q.Net(d).to(dev)


for fi, fold in enumerate(NN.FOLDS):
    G, (tr, va, ev) = E.setup(*D, fold); n = lambda q: q.cpu().numpy(); Xt = D[0][n(tr)]; ft = Q.Feat(Xt.mean((0, 1)), Xt.std((0, 1)) + 1e-6); Y, M = n(G[1][ev]), n(G[2][ev]) > 0; w = torch.arange(-E.T + 1, 1, device=dev); X, gp = G[0][ev[:, None] + w], G[3][ev[:, None] + w]; pm = [torch.randperm(len(ev), generator=torch.Generator().manual_seed(s)).to(dev) for s in range(S)]; res = {}
    # logistic regression on the hand-made features incl. VIX, pooled over markets
    GH, _ = E.setup(*H, fold); f = lambda q: np.concatenate([n(GH[0][q]), np.tile(np.eye(K)[None], (len(q), 1, 1))], -1); m_ = n(G[2][tr]) > 0; res['Logit'] = LogisticRegression(C=.1, max_iter=2000).fit(f(tr)[m_], n(G[1][tr])[m_]).predict_proba(f(ev).reshape(-1, GH[0].shape[-1] + K))[:, 1].reshape(Y.shape)
    for m in ('GRU', 'LSTM', 'plain', 'cert'):
        P, Z = [], []; t0 = time.time()
        for s in range(S):
            torch.manual_seed(s); net = build(m, G[0].shape[-1]); Q.BS, Q.LR, ep = (256, 2e-3, 60) if m == 'cert' else (128, 1e-3, 40); Q.fit(net, G, ft, tr, va, s, .3 if m == 'cert' else 0., epochs=ov or ep); a = () if m in ('GRU', 'LSTM') else (4,); sh = X.clone(); sh[:, :-1] = X[pm[s]][:, :-1]
            with torch.no_grad(): P.append(np.concatenate([n(sg(net(x, g, *a))) for x, g in zip(X.split(512), gp.split(512))])); Z.append(np.concatenate([n(sg(net(x, g, *a))) for x, g in zip(sh.split(512), gp.split(512))]))
            out['net', fi, m, s] = {k: v.cpu() for k, v in net.state_dict().items()}
            if m == 'cert':
                torch.cuda.empty_cache(); net.double(); i = torch.linspace(0, len(ev) - 1, 24, device=dev).long(); x, g = X[i].double(), gp[i].double(); r = ft.r(x); rg = torch.Generator(device=dev).manual_seed(5); ms = torch.rand(r.shape, generator=rg, device=dev) < .05; ms[:, -1] = False; la = torch.zeros_like(ms); la[torch.arange(len(x)), -1, torch.arange(len(x)) % K] = True
                for nm, l, u in [(f'return error {e}', r - e, r + e) for e in (.05, .1, .2)] + [(q, torch.where(z, -2.5, r), torch.where(z, 2.5, r)) for q, z in (('5% past returns missing', ms), ('one market missing today', la))]:
                    al, ah = Q.attack(net, ft, x, l, u, g); Xl, Xh = ft.box(x, l, u); aw = sg(ah) - sg(al); sel = la[:, -1] if nm.startswith('one') else torch.ones_like(aw, dtype=bool)
                    with torch.no_grad():
                        v = -1e9
                        for k in (1, 4, 16): a1, c1 = net.box(Xl, Xh, g, k, it=4); v = max(v, float((a1 - al).max()), float((ah - c1).max()))
                        z = sg(c1) - sg(a1); mx = []
                        for k in (1, 4, 16): a2, c2 = net.box(Xl, Xh, g, k, 'mixed'); mx.append(float(((al < a2 - 1e-9) | (ah > c2 + 1e-9))[sel].double().mean()))
                    tot.setdefault(nm, []).append((v, md(z[sel]), md((z / aw.clamp(min=1e-12))[sel]), *mx)); print(f'  fold {fi} seed {s} {nm:25s} violation {v:.1e} width {md(z[sel]):.4f} ratio {md((z / aw.clamp(min=1e-12))[sel]):.2f} embedding-Euler escapes n=1/4/16 ' + '/'.join(f'{q:.0%}' for q in mx), flush=True)
            torch.cuda.empty_cache()
        res[m] = np.mean(P, 0); res[m + ' shuffled'] = np.mean(Z, 0); print(f'fold {fi} {m} {time.time() - t0:.0f}s', flush=True)
    out['P', fi] = (n(ev), Y, M, res); ll = lambda P: float(-(np.where(Y > 0, np.log(P.clip(1e-6)), np.log((1 - P).clip(1e-6))))[M].mean()); print(f'fold {fi} {fold} AUPRC / log loss', {k: (round(ap(v, Y, M), 4), round(ll(v), 4)) for k, v in res.items()}, flush=True); out['score', fi] = {k: (ap(v, Y, M), ll(v)) for k, v in res.items()}; pickle.dump(out, open(base + rf'/results/final_{tag}.pkl', 'wb'))
print('\nMEAN over windows: AUPRC / log loss')
for k in out['score', 0]: print(f'  {k:16s} ' + ' / '.join(f'{np.mean([out["score", f][k][i] for f in range(len(NN.FOLDS))]):.4f}' for i in (0, 1)))
print('INTERVALS: worst violation, median width, median ratio, mean escape share of embedding Euler n=1/4/16')
for k, v in tot.items(): v = np.array(v); print(f'  {k:25s} {v[:, 0].max():.1e} {np.median(v[:, 1]):.4f} {np.median(v[:, 2]):.2f} ' + '/'.join(f'{q:.0%}' for q in v[:, 3:].mean(0)))
