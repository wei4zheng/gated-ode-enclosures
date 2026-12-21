"""Table 1, Fig. 2 and the check of the width theorems (CPU, random networks, nothing trained).
T: one step per gap, 8 networks x 20 admissible solutions, 30 gaps.  B: theorem 2 and 3 bounds against observed widths.  S: single random steps against recursions (12) and (15) of the manuscript and proposition 1."""
import numpy as np
from network_example import make, draw, flow, drive, step, row_max
from second_order import step2
from stronger_baselines import emb_exp, emb_rk4, exp_picard


def emb_fine(l, u, h, P):
    n = max(16, int(32 * h))
    for _ in range(n): l, u = emb_rk4(l, u, h / n, P)
    return l, u


def ends(l, u, h, P, st):
    """largest modulus of rate x box end, and of box end"""
    return max((P['lh'] * np.abs(l)).max(), (P['lh'] * np.abs(u)).max()), max(np.abs(l).max(), np.abs(u).max())


def check():
    rng = np.random.default_rng(7); w11 = w14 = wp = hull = -9.; N = 20000
    for i in range(N):
        K, m, q, h = rng.integers(2, 8), rng.integers(1, 6), rng.uniform(.05, .99), 10 ** rng.uniform(-2, 1); P = make(rng, K, m, q, ru=rng.choice([0, .1]), rl=rng.choice([0, .1, .3])); y = rng.normal(size=(K, m)) * rng.choice([.1, 1, 4]); r = rng.random((K, m)) * rng.choice([0, .01, .5]); l, u = y - r, y + r; w = (u - l).max(); l0 = .2
        a, b = step(l, u, h, P, 'ours', int(rng.integers(1, 7))); R = max(np.abs(l).max(), np.abs(u).max(), 1 / l0); D = max(2, 1 + ends(l, u, h, P, 0)[0]); hl = (P['lh'] - P['ll']).max(); hA = (P['Ah'] - P['Al']).sum(1).max(); V = q * l0 * (R + np.abs(P['B']).max()); e = np.exp(-P['ll'] * h)
        w11 = max(w11, ((b - a) - ((1 - (1 - q) * (1 - e)) * w + (1 - e) * (q * h * D + hA * V / l0) + (3 * R * h + h * h) * hl)).max())
        lam, A = draw(rng, P); A = A if hA > 0 else P['A']; assert (A >= P['Al'] - 1e-12).all() and (A <= P['Ah'] + 1e-12).all() and (lam >= P['ll']).all() and (lam <= P['lh']).all(); y = l + (u - l) * rng.random(l.shape); g = lambda z: np.tanh(A @ (z + P['B']) @ P['W']); e, k = np.exp(-lam * h), (1 - np.exp(-lam * h)) / lam; z = y * e + k * g(y); z = y * e + k * (g(y) + g(z)) / 2; wp = max(wp, (a - z).max(), (z - b).max())
        if hl == 0 and hA == 0: a, b = step2(l, u, h, P); om, L = q * l0, P['lam'].max(); C = om * (L + om + om * D); w14 = max(w14, (b - a).max() - ((1 - (1 - q) * (1 - np.exp(-l0 * h))) * w + h * h / 2 * C * (w + 2 * h * D)))
    print(f'S. {N} random steps, largest excess over: recursion (12) {w11:.2e}, recursion (15) {w14:.2e}; largest excess of the point scheme outside the box {wp:.2e}')


if __name__ == '__main__':
    M = {'first': lambda l, u, h, P: step(l, u, h, P, 'ours'), 'second': step2, 'expEuler': emb_exp, 'RK4': emb_rk4, 'fine': emb_fine}
    print('T. share of state entries outside / median width at the end; exponential Picard: mean, max number of trial ranges, failures', flush=True)
    for q in (.5, .95, 3.):
        for h in (.1, 1, 3, 7, 15):
            esc, wid, tr = {m: [] for m in M}, {m: [] for m in M}, []
            for s in range(8):
                rng = np.random.default_rng(s); P = make(rng, 20, 8, q); y0 = rng.normal(size=(20, 8)); J = np.tanh(rng.normal(size=(30, 20, 8))); X = {m: (y0 - .1, y0 + .1) for m in M}; Y = [(y0 + .1 * rng.choice([-1, 1], y0.shape), *draw(rng, P)) for _ in range(20)]
                with np.errstate(all='ignore'):
                    for t in range(30):
                        Y = [(flow(y + J[t], h, la, A, P, max(16, int(32 * h))), la, A) for y, la, A in Y]; tr.append(exp_picard(X['first'][0] + J[t], X['first'][1] + J[t], h, P))
                        for m in M: l, u = X[m]; l, u = M[m](l + J[t], u + J[t], h, P); X[m] = (l, u); esc[m].append(np.mean([~((y >= l - 1e-8) & (y <= u + 1e-8)) for y, _, _ in Y]))
                for m in M: wid[m].append(np.median(X[m][1] - X[m][0]))
            tr = np.array(tr); print(f'  q={q} gap {h}: ' + ' | '.join(f'{m} {np.mean(esc[m]):.2%} / {np.median(wid[m]):.3g}' for m in M) + f' | {tr[tr > 0].mean():.1f}, {tr.max()}; {(tr == 0).mean():.0%}', flush=True)
    print('B. exact data, gap 1, 200 gaps: observed D; n: largest width first order (bound of theorem 2) | second order (bound of theorem 3, step condition met?)')
    for q in (.5, .95):
        for n in (1, 2, 4, 8, 16, 32, 64):
            r = []
            for S in (M['first'], step2):
                rng = np.random.default_rng(1); P = make(rng, 20, 8, q, ru=0, rl=0); l = rng.normal(size=(20, 8)); u = l.copy(); D = wm = 0
                for t in range(200):
                    J = np.tanh(rng.normal(size=l.shape)); l, u = l + J, u + J; D = max(D, 1 + ends(l, u, 1, P, 0)[0])
                    for _ in range(n): l, u = S(l, u, 1 / n, P); wm = max(wm, (u - l).max())
                r.append((wm, max(D, 2)))
            h, L, om = 1 / n, P['lam'].max(), q * .2; C = om * (L + om + om * r[1][1]); print(f'  q={q} n={n:2d}: D {r[0][1]:.2f} Lambda {L:.2f} | {r[0][0]:.3e} ({q * r[0][1] * h / (1 - q):.3g}) | {r[1][0]:.3e} ({4 * C * r[1][1] * h * h / ((1 - q) * .2):.3g}, {h <= min(5, (1 - q) * .2 / (2 * C))})', flush=True)
    check()
