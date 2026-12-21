"""Part T of network_table.py once more, same seeds and same code, with exact counts (2026-12-20).
The first run printed shares with a resolution of 0.01%; here the number of state entries of admissible solutions outside each box is counted.
The Picard trial of the first run is left out; it does not use the random generator, so all other numbers are unchanged.
args: output folder, number of worker processes"""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from multiprocessing import Pool


def task(a):
    from network_example import make, draw, flow, step
    from second_order import step2
    from stronger_baselines import emb_exp, emb_rk4
    from network_table import emb_fine
    q, h = a; M = {'first': lambda l, u, h, P: step(l, u, h, P, 'ours'), 'second': step2, 'expEuler': emb_exp, 'RK4': emb_rk4, 'fine': emb_fine}
    out, tot, wid = {m: 0 for m in M}, 0, {m: [] for m in M}
    for s in range(8):
        rng = np.random.default_rng(s); P = make(rng, 20, 8, q); y0 = rng.normal(size=(20, 8)); J = np.tanh(rng.normal(size=(30, 20, 8))); X = {m: (y0 - .1, y0 + .1) for m in M}; Y = [(y0 + .1 * rng.choice([-1, 1], y0.shape), *draw(rng, P)) for _ in range(20)]
        with np.errstate(all='ignore'):
            for t in range(30):
                Y = [(flow(y + J[t], h, la, A, P, max(16, int(32 * h))), la, A) for y, la, A in Y]; tot += 20 * y0.size
                for m in M: l, u = X[m]; l, u = M[m](l + J[t], u + J[t], h, P); X[m] = (l, u); out[m] += int(sum((~((y >= l - 1e-8) & (y <= u + 1e-8))).sum() for y, _, _ in Y))
        for m in M: wid[m].append(float(np.median(X[m][1] - X[m][0])))
    return a, out, tot, {m: float(np.median(wid[m])) for m in M}


if __name__ == '__main__':
    out, nw = sys.argv[1], int(sys.argv[2]); T = [(q, h) for q in (.5, .95, 3.) for h in (.1, 1, 3, 7, 15)]; R = {}
    with Pool(nw) as p:
        for a, o, tot, w in p.imap_unordered(task, sorted(T, key=lambda a: a[1])): R[a] = (o, tot, w); print('done', a, flush=True)
    L = ['same computation as part T of network_table.py, exact counts; per method: state entries of admissible solutions outside the box / all entries / median width at the end']
    for a in T: o, tot, w = R[a]; L.append(f'  q={a[0]} gap {a[1]}: ' + ' | '.join(f'{m} {o[m]} / {tot} / {w[m]:.6g}' for m in o))
    open(os.path.join(out, 'network_exact.txt'), 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L), flush=True)
