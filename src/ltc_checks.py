"""Liquid time-constant networks, differential form (2026-12-20).  Three parts.
A. Table as in ltc_table.py (validity and width) for the differential form.
B. Small steps: distance between the box of the proposed method with n steps per gap and the box of the system of differential inequalities
   (gates on the current box, resolved with 4096 exponential steps per gap); the proposed box must contain it and the distance should halve with n.
C. One-step width recursion of the width theorem on random steps:  w' <= (1 - (1-q0)(1-e)) w + (1-e)(q0 h D + eta/lam0),  with the constants
   computed for the network (weak coupling so that q0 < 1), and the largest observed value of (left side - right side)."""
import sys
import numpy as np
from gated import DiffLTC, SynLTC, enclose, rk4, flow


def run(make, h, r0, e, seed, centre, inp, n=16, d=4, steps=30, S=200):
    g = np.random.default_rng(seed); net = make(n, d, g); c = centre(g, n)
    X = c + g.uniform(-r0, r0, (S, n)); X[: S // 2] = c + r0 * np.sign(X[: S // 2] - c)
    M = ('flow1', 'flow4', 'sep1', 'emb', 'frozen'); box = {m: (c - r0, c + r0) for m in M}; out = {m: 0 for m in M}; tot = 0
    for t in range(steps):
        i0 = inp(g, d); I = i0 + e * g.uniform(-1, 1, (S, d)); I[: S // 2] = i0 + e * np.sign(I[: S // 2] - i0); il, ih = i0 - e, i0 + e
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
    return {m: (out[m] / tot, np.median(box[m][1] - box[m][0])) for m in M}, np.median(X.max(0) - X.min(0))


if __name__ == '__main__':
    part = sys.argv[1] if len(sys.argv) > 1 else 'ABC'
    if 'A' in part:
        print('A. differential form, 16 units, 1/tau = 0.2, 4 inputs, 30 gaps, 200 admissible solutions, 6 seeds; state radius r0, input error e')
        print('per method: largest share of states outside the box over the seeds / median box width; spread = sampled spread of the solutions')
        for scale in (1.0, 3.0):
            for r0, e in ((0.05, 0.05), (0.01, 0.01)):
                for h in (0.1, 1.0, 3.0, 7.0):
                    R = [run(lambda n, d, g: DiffLTC(n, d, g, scale), h, r0, e, s, lambda g, n: np.zeros(n), lambda g, d: g.normal(size=d)) for s in range(6)]
                    print(f'scale={scale} r0={r0} e={e} gap={h}: ' + ' | '.join(f'{m} {max(r[0][m][0] for r in R):.4f} {np.median([r[0][m][1] for r in R]):.4f}' for m in R[0][0]) + f' | spread {np.median([r[1] for r in R]):.4f}'); sys.stdout.flush()
    if 'B' in part:
        print('B. distance to the box of the differential inequalities after 5 gaps of length 1 (largest end difference; negative excess = proposed box contains it)')
        for name, make, il0 in (('differential form scale 1', lambda g: DiffLTC(16, 4, g, 1.0), None), ('synaptic form', lambda g: SynLTC(16, 4, g), None)):
            for r0, e in ((0.05, 0.05), (0.0, 0.0)):
                res = {}
                for n in (4096, 1, 2, 4, 8, 16, 32, 64):
                    dist, exc = [], []
                    for s in range(4):
                        g = np.random.default_rng(s); net = make(g); c = np.zeros(16) if isinstance(net, DiffLTC) else g.uniform(-0.2, 0.6, 16); l, u = c - r0, c + r0
                        for t in range(5):
                            i0 = g.normal(size=4) if isinstance(net, DiffLTC) else g.uniform(0, 1, 4)
                            for _ in range(n): l, u = enclose(net, l, u, i0 - e, i0 + e, 1.0 / n, frozen=(n == 4096))
                        if n == 4096: res[s] = (l, u)
                        else: L, U = res[s]; dist.append(max((L - l).max(), (u - U).max())); exc.append(max((l - L).max(), (U - u).max()))
                    if n != 4096: print(f'  {name} r0={r0} e={e} n={n:3d}: distance {np.max(dist):.3e}  not contained by {np.max(exc):.1e}'); sys.stdout.flush()
    if 'C' in part:
        print('C. one-step recursion of the width theorem, differential form with 1/tau = 1 and coupling scale 0.5, 500 random steps per network')
        worst = -np.inf; qs = []
        for s in range(40):
            lam0 = 1.0; g = np.random.default_rng(100 + s); net = DiffLTC(16, 4, g, 0.5, lam0); e = g.choice([0.0, 0.02, 0.1])
            # constants on the invariant region [min(0, A), max(0, A)] enlarged by the initial radius
            rad = 0.3; DE = np.abs(net.A) + rad                                     # |A_i - xi_i| for xi in the region (levels 0 and A; only the gate at A varies)
            G = (DE * np.abs(net.W).sum(0) / 4).max(); eta = (DE * e * 2 * np.abs(net.V).sum(0) / 4).max(); q0 = G / lam0; qs.append(q0)
            D = max(((lam0 + 1) * (np.abs(net.A) + rad) + np.abs(net.A)).max(), DE.max())    # |Phi| <= (lam0 + 1)|z| + |A|;  a-priori gate width 1 times |A - xi|
            if q0 >= 1: continue
            for _ in range(500):
                h = float(np.exp(g.uniform(np.log(0.02), np.log(8)))); c = g.uniform(np.minimum(0, net.A), np.maximum(0, net.A)); w = g.uniform(0, rad) * g.uniform(0, 1, 16); l, u = c - w / 2, c + w / 2
                i0 = g.normal(size=4); ls, us = enclose(net, l, u, i0 - e, i0 + e, h); ex = np.exp(-lam0 * h); w0 = (u - l).max()
                worst = max(worst, (us - ls).max() - ((1 - (1 - q0) * (1 - ex)) * w0 + (1 - ex) * (q0 * h * D + eta / lam0)))
        print(f'  q0 between {min(qs):.2f} and {max(qs):.2f}; networks with q0 < 1: {sum(q < 1 for q in qs)} of {len(qs)}; largest excess over the recursion {worst:.2e} (negative = holds)')
