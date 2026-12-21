"""Tables of ltc_checks.py (part A) and ltc_table.py once more, same seeds and same code, printed with full precision (2026-12-20).
The first runs printed four decimals, which hides shares below 5e-5 and makes ratios of small widths inexact.
Shares are printed with eight decimals (one state outside the box of one network is a share of 1.04e-5), widths with six.
args: output folder, number of worker processes"""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from multiprocessing import Pool


def task(a):
    form, key, r0, h, seed = a
    if form == 'scale':
        import ltc_checks as C
        from gated import DiffLTC
        r = C.run(lambda n, d, g: DiffLTC(n, d, g, key), h, r0, r0, seed, lambda g, n: np.zeros(n), lambda g, d: g.normal(size=d))
    else:
        import ltc_table as T
        r = T.run(h, r0, r0, seed, key)
    return a, ({m: (float(v[0]), float(v[1])) for m, v in r[0].items()}, float(r[1]))


if __name__ == '__main__':
    out, nw = sys.argv[1], int(sys.argv[2]); G = (0.1, 1.0, 3.0, 7.0)
    T = [(form, key, r0, h, s) for form in ('scale', 'wmax') for key in (1.0, 3.0) for r0 in (0.05, 0.01) for h in G for s in range(6)]
    T.sort(key=lambda a: (a[0] == 'wmax', a[3]))                      # short jobs first
    R = {}
    with Pool(nw) as p:
        for k, (a, r) in enumerate(p.imap_unordered(task, T)): R[a] = r; print('done', k + 1, 'of', len(T), a, flush=True)
    for form, name in (('scale', 'ltc_exact_A.txt'), ('wmax', 'ltc_exact_table.txt')):
        L = ['same computation as ' + ('ltc_checks.py part A (differential form)' if form == 'scale' else 'ltc_table.py (synaptic form)') + ', full precision; per method: largest share of states outside the box over the six networks / median box width over the networks']
        for key in (1.0, 3.0):
            for r0 in (0.05, 0.01):
                for h in G:
                    Q = [R[form, key, r0, h, s] for s in range(6)]
                    L.append(f'{form}={key} r0={r0} e={r0} gap={h}: ' + ' | '.join(f'{m} {max(q[0][m][0] for q in Q):.8f} {np.median([q[0][m][1] for q in Q]):.6f}' for m in Q[0][0]) + f' | spread {np.median([q[1] for q in Q]):.6f}')
        open(os.path.join(out, name), 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L), flush=True)
