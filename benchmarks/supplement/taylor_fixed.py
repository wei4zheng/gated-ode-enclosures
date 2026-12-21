"""Interval Taylor method of r1.py with a fixed number of sub-steps per gap (its adaptive version was limited by the inclusion test only and its boxes grew)."""
import sys, os, json
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); os.chdir(os.path.dirname(H)); sys.path.insert(0, os.path.join(H, '..', '..', 'src'))
import r1, numpy as np
from concurrent.futures import ProcessPoolExecutor
CASES = [('G', .5, 1), ('G', .5, 7), ('G', .95, 1), ('G', .95, 7), ('D', 1, 1), ('D', 1, 7), ('D', 3, 1), ('D', 3, 7), ('S', 1, 1), ('S', 1, 7)]; M = (1, 4, 16, 64, 256)
def run(a):
    k, p, h, s = a; b, x0, data, _ = r1.setup(k, p, s); out = {}
    with np.errstate(all='ignore'):
        for m in M:
            for name in ('A3', 'T'):
                if name == 'A3' and m > 16: continue
                x = x0
                for j, i in data:
                    x = (x[0] + j, x[1] + j)
                    for _ in range(m):
                        x = r1.A(b, x, i, h / m, 3) if name == 'A3' else r1.taylor(b, x, i, h / m)[0]
                        if x is None or not np.isfinite(x).all(): x = None; break
                    if x is None: break
                out[f'{name}_{m}'] = None if x is None else float(np.median(x[1] - x[0]))
    return out
if __name__ == '__main__':
    R = {}
    with ProcessPoolExecutor(5) as pool:
        J = {c: [pool.submit(run, (*c, s)) for s in range(6)] for c in CASES}
        for c in CASES:
            v = [f.result() for f in J[c]]; R['|'.join(map(str, c))] = {q: (None if any(r[q] is None for r in v) else float(np.median([r[q] for r in v]))) for q in v[0]}
            print(c, {q: (w if w is None else float(f'{w:.4g}')) for q, w in R['|'.join(map(str, c))].items()}, flush=True)
    json.dump(R, open(os.path.join(H, 'taylor_fixed.json'), 'w'), indent=1)
