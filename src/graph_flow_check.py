"""Graph model of the manuscript (2026-12-20): box of the switching comparison solution against the separable bound used so far.
Same random networks as network_example.py part A (uncertain initial state, rates and graph weights, 30 gaps with jumps)."""
import numpy as np
from network_example import make, draw, drive, step, flow as truth
from gated import flow as gflow


def step_flow(l, u, h, P, it=6):
    a, b = P['ll'].ravel(), P['lh'].ravel(); sh = l.shape; E = np.zeros((l.size, 2)); z = np.zeros(l.size)
    up = lambda z0, d: gflow(z0.ravel(), h, E, np.stack([a, b - a], 1), np.stack([a, z], 1), d.ravel()).reshape(sh)      # rate lh below zero, ll above
    lo = lambda z0, d: gflow(z0.ravel(), h, E, np.stack([a, z], 1), np.stack([a, b - a], 1), d.ravel()).reshape(sh)      # rate ll below zero, lh above
    p, q = -np.ones_like(l), np.ones_like(u)
    for _ in range(it): p, q = drive(np.minimum(l, lo(l, p)), np.maximum(u, up(u, q)), P)
    return lo(l, p), up(u, q)


if __name__ == '__main__':
    print('graph model, one step per gap, 8 networks x 20 admissible solutions: share outside / median final width (separable | switching), and width ratio')
    for q in (.5, .95, 3.):
        for h in (.1, 1, 3, 7, 15):
            e, w = {'sep': [], 'flow': []}, {'sep': [], 'flow': []}
            for s in range(8):
                rng = np.random.default_rng(s); P = make(rng, 20, 8, q); y0 = rng.normal(size=(20, 8)); J = np.tanh(rng.normal(size=(30, 20, 8))); X = {m: (y0 - .1, y0 + .1) for m in e}
                Y = [(y0 + .1 * rng.choice([-1, 1], y0.shape), *draw(rng, P)) for _ in range(20)]; o = {m: [] for m in e}
                for t in range(30):
                    Y = [(truth(y + J[t], h, lm, A, P, max(8, int(16 * h))), lm, A) for y, lm, A in Y]
                    for m in e:
                        l, u = X[m]; l, u = (step(l + J[t], u + J[t], h, P, 'ours') if m == 'sep' else step_flow(l + J[t], u + J[t], h, P)); X[m] = (l, u)
                        o[m].append(np.mean([~((y >= l - 1e-10) & (y <= u + 1e-10)) for y, _, _ in Y]))
                for m in e: e[m].append(np.mean(o[m])); w[m].append(np.median(X[m][1] - X[m][0]))
            print(f'  q0={q} gap {h:4}: sep {np.mean(e["sep"]):.2%} / {np.median(w["sep"]):.4f} | flow {np.mean(e["flow"]):.2%} / {np.median(w["flow"]):.4f} | ratio {np.median(w["flow"]) / np.median(w["sep"]):.3f}', flush=True)
