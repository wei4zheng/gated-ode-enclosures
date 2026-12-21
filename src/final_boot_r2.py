"""After-the-fact reading of final_r2.pkl (second run) (no training, no tuning): paired moving-block bootstrap of score differences.  args: base folder"""
import sys, os, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import average_precision_score as AP

o = pickle.load(open(sys.argv[1] + r'/results/final_r2.pkl', 'rb')); F = range(4); K = len(o['markets']); B, L = 1000, 60


def ap(P, Y, M): return float(np.mean([AP(Y[M[:, j], j], P[M[:, j], j]) for j in range(K) if Y[M[:, j], j].sum() > 0]))
def ll(P, Y, M): return float(-(np.where(Y > 0, np.log(P.clip(1e-6)), np.log((1 - P).clip(1e-6))))[M].mean())


for other in ('Logit', 'GRU', 'LSTM', 'plain', 'plain2', 'cert shuffled'):
    rg = np.random.default_rng(0); pt, bs = [], []
    for f in F:
        _, Y, M, R = o['P', f]; pt.append([s(R['cert'], Y, M) - s(R[other], Y, M) for s in (ap, ll)])
        n = len(Y); q = []
        for _ in range(B):
            i = (rg.integers(0, n - L + 1, n // L + 1)[:, None] + np.arange(L)).ravel()[:n]
            q.append([s(R['cert'][i], Y[i], M[i]) - s(R[other][i], Y[i], M[i]) for s in (ap, ll)])
        bs.append(q)
    pt, bs = np.array(pt), np.array(bs).mean(0)
    for k, nm in enumerate(('AUPRC', 'log loss')):
        lo, hi = np.percentile(bs[:, k], [2.5, 97.5]); print(f'cert - {other:14s} {nm:8s} windows', np.round(pt[:, k], 4), f'mean {pt[:, k].mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]', flush=True)
for f in F:
    _, Y, M, R = o['P', f]; print('window', f, 'days', len(Y), 'event rate', round(float(Y[M].mean()), 4), 'mean forecast', {k: round(float(R[k][M].mean()), 4) for k in ('Logit', 'GRU', 'cert')})
