"""Does the dynamics do real work once hand-made history features are removed?  Development period only, standard training.
raw inputs per market-day: return / trailing 500-day sd, its absolute value, trailing 2.5% quantile / sd, calendar gap (+ log VIX in set 'vix').   args: base folder"""
import sys, os, time, pickle
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enclosure as E, nets as NN
from sklearn.metrics import average_precision_score as AP


def raw(path, last, vix):
    _, Y, M, gap, yr = NN.data(path, last); z = np.load(path); cal = z['SPX_d'][z['SPX_y'] <= last]; X = np.zeros((len(cal), NN.K, 4 + vix), np.float32)
    for j, m in enumerate(NN.N):
        r, d = z[m + '_r'], z[m + '_d']; ok = d <= cal[-1]; r, d = r[ok], d[ok]; sd = np.full(len(r), np.nan); q = sd.copy()
        for t in range(len(r)): w = r[max(0, t - 499):t + 1]; sd[t] = w.std() if t >= 60 else r[:61].std(); q[t] = np.quantile(w, .025) if t >= 60 else np.quantile(r[:61], .025)
        i = np.maximum(np.searchsorted(d, cal, side='right') - 1, 0); X[:, j, 0] = np.clip(r / sd, -8, 8)[i]; X[:, j, 1] = np.abs(X[:, j, 0]); X[:, j, 2] = np.clip(-q / sd, 0, 8)[i]
    X[:, :, 3] = (np.r_[1, np.diff(cal)])[:, None]
    if vix: X[:, :, 4] = np.log(z['SPX_vix'][:len(cal)])[:, None]
    return X, Y, M, gap, yr


def ap(P, Y, M): return float(np.mean([AP(Y[M[:, j], j], P[M[:, j], j]) for j in range(NN.K)]))


if __name__ == '__main__':
    b = sys.argv[1]; R = {}
    for vx in (0, 1):
        D = raw(b + r'/data/panel.npz', 2012, vx)
        for nm, lam0, Tn in (('IGN', .3, 60), ('IGN', .03, 60), ('GRU', 0, 60)):
            for fi in (0, 2, 3):
                G, (tr, va, ev) = E.setup(*D, NN.FOLDS[fi]); Y, M = G[1][ev].cpu().numpy(), G[2][ev].cpu().numpy() > 0; P = {k: [] for k in ('full', 'shuffled', 'lastday')}; t0 = time.time()
                for s in range(3):
                    for k, TT in (('full', Tn), ('lastday', 1)):
                        E.T = TT; torch.manual_seed(s); d = G[0].shape[-1]
                        if nm == 'IGN':
                            E.LAM0 = lam0; net = E.IGN(d).to(E.dev)
                            if lam0 < .1: torch.nn.init.constant_(net.lam.bias, -3.5)
                        else: net = NN.Seq(d, 'gru').to(E.dev)
                        E.fit(net, G, tr, va, s, 0.); w = torch.arange(-TT + 1, 1, device=E.dev); X, g = G[0][ev[:, None] + w], G[3][ev[:, None] + w]
                        with torch.no_grad():
                            f = lambda Z: torch.cat([torch.sigmoid(net(a, c)) for a, c in zip(Z.split(512), g.split(512))]).cpu().numpy(); P[k].append(f(X))
                            if k == 'full': Z = X.clone(); pm = torch.randperm(len(ev), generator=torch.Generator().manual_seed(s)).to(E.dev); Z[:, :-1] = X[pm][:, :-1]; P['shuffled'].append(f(Z))
                R[vx, nm, lam0, fi] = [ap(np.mean(P[k], 0), Y, M) for k in P]; print('VIX' if vx else 'noVIX', nm, lam0, 'fold', fi, np.round(R[vx, nm, lam0, fi], 4), f'{time.time() - t0:.0f}s', flush=True)
            print('  MEAN', 'VIX' if vx else 'noVIX', nm, lam0, 'full / shuffled history / last day only', np.round(np.mean([R[vx, nm, lam0, f] for f in (0, 2, 3)], 0), 4), flush=True)
    pickle.dump(R, open(b + r'/results/design_check.pkl', 'wb'))
