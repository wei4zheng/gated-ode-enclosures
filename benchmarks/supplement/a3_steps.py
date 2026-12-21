"""Algorithm 1 with three passes, one and four steps per gap, on all 31 settings of r1.py (for Table 4 and the settings in which the 1% test halves its step)."""
import sys, os, json
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); os.chdir(os.path.dirname(H)); sys.path.insert(0, os.path.join(H, '..', '..', 'src'))
import r1, numpy as np
from concurrent.futures import ProcessPoolExecutor
def run(a):
    k, p, h, s = a; b, x0, data, init = r1.setup(k, p, s); out = {}; Y = np.load(f'sample_extrema/sample_{k}_{p}_{h}_{s}.npy')
    for m in (1, 4):
        x = x0; miss = 0
        for (j, i), (L, U) in zip(data, Y):
            x = (x[0] + j, x[1] + j)
            for _ in range(m): x = r1.A(b, x, i, h / m, 3)
            miss += int(((L < x[0] - 1e-9) | (U > x[1] + 1e-9)).sum())
        out[f'A3_{m}'] = float(np.median(x[1] - x[0])); out[f'miss_{m}'] = miss
    return out
if __name__ == '__main__':
    R = {}
    with ProcessPoolExecutor(5) as pool:
        J = {c: [pool.submit(run, (*c, s)) for s in range(6)] for c in r1.cases}
        for c in r1.cases: v = [f.result() for f in J[c]]; R['|'.join(map(str, c))] = {q: (float(np.median([r[q] for r in v])) if q[0] == 'A' else max(r[q] for r in v)) for q in v[0]}; print(c, R['|'.join(map(str, c))], flush=True)
    json.dump(R, open(os.path.join(H, 'a3_steps.json'), 'w'), indent=1)
