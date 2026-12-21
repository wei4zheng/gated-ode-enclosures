"""Random synaptic liquid time-constant networks (2026-12-20): validity and width of the test-free enclosure with switching comparison solutions.
Compared with: the separable bound (rate and drive as independent intervals), the embedding system resolved with many small steps
(gates on the current box; the limit of the proposed method for small steps), and one exponential step of the embedding per gap (not valid)."""
import sys
import numpy as np
from gated import SynLTC, enclose, rk4


def run(h, r0, e, seed, wmax, n=16, d=4, steps=30, S=200):
    g = np.random.default_rng(seed); net = SynLTC(n, d, g, wmax=wmax); c = g.uniform(-0.2, 0.6, n)
    X = c + g.uniform(-r0, r0, (S, n)); X[: S // 2] = c + r0 * np.sign(X[: S // 2] - c)
    M = ('flow1', 'flow4', 'sep1', 'emb', 'frozen'); box = {m: (c - r0, c + r0) for m in M}; out = {m: 0 for m in M}; tot = 0
    for t in range(steps):
        i0 = g.uniform(0, 1, d); I = i0 + e * g.uniform(-1, 1, (S, d)); I[: S // 2] = i0 + e * np.sign(I[: S // 2] - i0); il, ih = i0 - e, i0 + e
        X = rk4(net, X, I, h, int(np.ceil(h / 0.01)))
        for m in M:
            l, u = box[m]
            if m == 'flow1': l, u = enclose(net, l, u, il, ih, h)
            elif m == 'flow4':
                for _ in range(4): l, u = enclose(net, l, u, il, ih, h / 4)
            elif m == 'sep1': l, u = enclose(net, l, u, il, ih, h, mode='sep')
            elif m == 'frozen': l, u = enclose(net, l, u, il, ih, h, frozen=True)
            else:
                q = int(np.ceil(h / 0.01))
                for _ in range(q): l, u = enclose(net, l, u, il, ih, h / q, frozen=True)
            box[m] = (l, u); out[m] += int(((X < l - 1e-9) | (X > u + 1e-9)).sum())
        tot += X.size
    sp = X.max(0) - X.min(0)
    return {m: (out[m] / tot, np.median(box[m][1] - box[m][0])) for m in M}, np.median(sp)


if __name__ == '__main__':
    print('synaptic LTC networks (ncps parameter ranges), 16 units, 4 inputs, 30 gaps, 200 admissible solutions, 6 seeds; state radius r0, input error e')
    print('per method: largest share of states outside the box over the seeds / median box width; spread = sampled spread of the solutions (lower bound of the true width)')
    for wmax in (1.0, 3.0):
        for r0, e in ((0.05, 0.05), (0.01, 0.01)):
            for h in (0.1, 1.0, 3.0, 7.0):
                R = [run(h, r0, e, s, wmax) for s in range(6)]
                print(f'wmax={wmax} r0={r0} e={e} gap={h}: ' + ' | '.join(f'{m} {max(r[0][m][0] for r in R):.4f} {np.median([r[0][m][1] for r in R]):.4f}' for m in R[0][0]) + f' | spread {np.median([r[1] for r in R]):.4f}')
                sys.stdout.flush()
