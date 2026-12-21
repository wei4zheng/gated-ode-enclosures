"""Numerical example on strongly coupled random networks (no training, CPU): y = H-B,  dy/dt = -lam*y + tanh(A (y+B) W),  jumps between gaps.
Uncertain: initial state, decay rates, row-stochastic weights A.  Compares the proposed box with Euler on the mixed-monotone embedding and with plain interval Euler."""
import time
import numpy as np


def row_max(Al, Ah, V):
    i = np.argsort(-V, 0); out = Al @ V; rem = 1 - Al.sum(1)
    for k in range(V.shape[1]): c = (Ah - Al)[:, i[:, k]]; add = np.clip(rem[:, None] - (np.cumsum(c, 1) - c), 0, c); out[:, k] += (add * V[i[:, k], k]).sum(1)
    return out


def drive(l, u, P):
    W, Al, Ah = P['W'], P['Al'], P['Ah']; c, r = (l + u) / 2 + P['B'], (u - l) / 2; m, s = c @ W, r @ np.abs(W); return np.tanh(-row_max(Al, Ah, -(m - s))), np.tanh(row_max(Al, Ah, m + s))


def step(l, u, h, P, mode, it=6):
    a, b = P['ll'], P['lh']
    if mode == 'ours':
        ea, eb = np.exp(-a * h), np.exp(-b * h); ka, kb = (1 - ea) / a, (1 - eb) / b; dl, du = np.where(l >= 0, l * eb, l * ea), np.where(u >= 0, u * ea, u * eb); p, q = -np.ones_like(l), np.ones_like(u)
        for _ in range(it): p, q = drive(np.minimum(l, dl + np.where(p >= 0, p * kb, p * ka)), np.maximum(u, du + np.where(q >= 0, q * ka, q * kb)), P)
        return dl + np.where(p >= 0, p * kb, p * ka), du + np.where(q >= 0, q * ka, q * kb)
    p, q = drive(l, u, P)
    if mode == 'mixed': return l + h * (-np.where(l >= 0, b, a) * l + p), u + h * (-np.where(u >= 0, a, b) * u + q)
    return l + h * (-np.where(u >= 0, b, a) * u + p), u + h * (-np.where(l >= 0, a, b) * l + q)


def flow(y, h, lam, A, P, n):
    f = lambda z: -lam * z + np.tanh(A @ (z + P['B']) @ P['W']); d = h / n
    for _ in range(n): a = f(y); b = f(y + d / 2 * a); c = f(y + d / 2 * b); y = y + d / 6 * (a + 2 * b + 2 * c + f(y + d * c))
    return y


def make(rng, K, m, q, l0=.2, ru=.1, rl=.1):
    W = rng.normal(size=(m, m)); W *= q * l0 / np.abs(W).sum(0); S = np.exp(2 * rng.random((K, K))); A = S / S.sum(1, keepdims=True); lam = l0 + rng.exponential(.3, (K, m))
    return dict(W=W, B=rng.normal(size=m) * .3, A=A, Al=A * (1 - ru), Ah=A * (1 + ru), lam=lam, ll=np.maximum(lam * (1 - rl), l0), lh=lam * (1 + rl))


def draw(rng, P):
    """an admissible (decay, weights) pair, mostly at extreme points"""
    lam = np.where(rng.random(P['lam'].shape) < .5, P['ll'], P['lh']); s = np.where(rng.random(P['A'].shape) < .5, -1., 1.) * .1; D = P['A'] * s; D -= P['A'] * D.sum(1, keepdims=True); D *= min(1., (.1 * P['A'] / np.maximum(np.abs(D), 1e-300)).min()); return lam, P['A'] + D


if __name__ == '__main__':
    M = ('ours', 'mixed', 'euler')
    print('A. one step per gap, 30 gaps with jumps, 8 networks x 20 admissible solutions: share of state entries outside the box / median box width at the end')
    for q in (.5, .95):
        for h in (.1, 1, 3, 7, 15):
            esc, wid = {m: [] for m in M}, {m: [] for m in M}
            for s in range(8):
                rng = np.random.default_rng(s); P = make(rng, 20, 8, q); y0 = rng.normal(size=(20, 8)); J = np.tanh(rng.normal(size=(30, 20, 8))); X = {m: (y0 - .1, y0 + .1) for m in M}; Y = [(y0 + .1 * rng.choice([-1, 1], y0.shape), *draw(rng, P)) for _ in range(20)]; e = {m: [] for m in M}
                with np.errstate(all='ignore'):
                    for t in range(30):
                        Y = [(flow(y + J[t], h, l, A, P, max(8, int(16 * h))), l, A) for y, l, A in Y]
                        for m in M: l, u = X[m]; l, u = step(l + J[t], u + J[t], h, P, m); X[m] = (l, u); e[m].append(np.mean([~((y >= l - 1e-10) & (y <= u + 1e-10)) for y, _, _ in Y]))
                for m in M: esc[m].append(np.mean(e[m])); wid[m].append(np.median(X[m][1] - X[m][0]))
            print(f'  q={q} gap {h:4}: ' + ' | '.join(f'{m} {np.mean(esc[m]):6.1%} / {np.median(wid[m]):.3g}' for m in M), flush=True)
    print('B. exactly known data, gap 1, 200 gaps: final box width by number of substeps n (first order = halves each time)')
    for q in (.5, .95):
        for m in ('ours', 'euler'):
            r = []
            for n in (1, 2, 4, 8, 16, 32):
                rng = np.random.default_rng(1); P = make(rng, 20, 8, q, ru=0, rl=0); l = u = rng.normal(size=(20, 8)); l, u = l.copy(), u.copy()
                with np.errstate(all='ignore'):
                    for t in range(200):
                        J = np.tanh(rng.normal(size=l.shape)); l, u = l + J, u + J
                        for _ in range(n): l, u = step(l, u, 1 / n, P, m)
                r.append(float((u - l).max()))
            print(f'  q={q} {m:6s}', ' '.join(f'{z:.2e}' for z in r))
    print('C. width over time (uncertain data, gap 1, one step): after 10, 100, 1000, 5000 gaps')
    for q in (.5, .95):
        rng = np.random.default_rng(2); P = make(rng, 20, 8, q); l, u = -np.ones((20, 8)), np.ones((20, 8)); r = []
        for t in range(1, 5001):
            J = np.tanh(rng.normal(size=l.shape)); l, u = step(l + J, u + J, 1., P, 'ours')
            if t in (10, 100, 1000, 5000): r.append(float((u - l).max()))
        print(f'  q={q} ours', ' '.join(f'{z:.4f}' for z in r))
    print('D. cost of one step: proposed box / one RK4 step of a single solution (ms)')
    for K in (20, 100, 400):
        rng = np.random.default_rng(3); P = make(rng, K, 8, .5); y = rng.normal(size=(K, 8)); t = time.perf_counter(); [step(y - .1, y + .1, 1., P, 'ours', 3) for _ in range(5)]; a = time.perf_counter(); [flow(y, 1., P['lam'], P['A'], P, 1) for _ in range(5)]; b = time.perf_counter(); print(f'  K={K}: {(a - t) * 200:.2f} / {(b - a) * 200:.3f}')
