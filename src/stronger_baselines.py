"""Stronger comparisons on random networks (CPU): the mixed-monotone embedding integrated by exponential Euler and by RK4 with one step per gap,
a Picard test in variation-of-constants form, and networks whose coupling exceeds the decay floor (q0 > 1, no contraction).  Nothing here is trained."""
import numpy as np
from network_example import make, draw, flow, drive, step
from second_order import step2, args


def emb_rhs(l, u, P): p, q = drive(l, u, P); a, b = P['ll'], P['lh']; return -np.where(l >= 0, b, a) * l + p, -np.where(u >= 0, a, b) * u + q


def emb_exp(l, u, h, P):
    p, q = drive(l, u, P); a, b = P['ll'], P['lh']; k = lambda r: (1 - np.exp(-r * h)) / r
    return l * np.exp(-np.where(l >= 0, b, a) * h) + p * k(np.where(p >= 0, b, a)), u * np.exp(-np.where(u >= 0, a, b) * h) + q * k(np.where(q >= 0, a, b))


def emb_rk4(l, u, h, P):
    f = lambda z: np.stack(emb_rhs(z[0], z[1], P)); z = np.stack([l, u]); a = f(z); b = f(z + h / 2 * a); c = f(z + h / 2 * b); d = f(z + h * c); return tuple(z + h / 6 * (a + 2 * b + 2 * c + d))


def exp_picard(l, u, h, P, tries=30):
    """guess-and-verify with the exponential formula; the guess starts from the current box, not from the bounded drive"""
    a, b = P['ll'], P['lh']; ea, eb = np.exp(-a * h), np.exp(-b * h); ka, kb = (1 - ea) / a, (1 - eb) / b; x, y = l, u
    for n in range(1, tries + 1):
        p, q = drive(x, y, P); nl = np.minimum(l, np.where(l >= 0, l * eb, l * ea) + np.where(p >= 0, p * kb, p * ka)); nu = np.maximum(u, np.where(u >= 0, u * ea, u * eb) + np.where(q >= 0, q * ka, q * kb))
        if (nl >= x).all() and (nu <= y).all(): return n
        w = nu - nl; x, y = np.minimum(x, nl - .1 * w), np.maximum(y, nu + .1 * w)
    return 0


if __name__ == '__main__':
    M = {'first': lambda l, u, h, P: step(l, u, h, P, 'ours'), 'second': step2, 'emb exp-Euler': emb_exp, 'emb RK4': emb_rk4}
    print('one step per gap, 30 gaps, 4 networks x 12 admissible solutions: share of state entries outside / median width | trial ranges used by the exponential Picard test (mean, max; failures)')
    for q in (.5, .95, 3., 10.):
        for h in (.1, 1, 3, 7, 15):
            esc, wid, tr = {m: [] for m in M}, {m: [] for m in M}, []
            for s in range(4):
                rng = np.random.default_rng(s); P = make(rng, 20, 8, q); y0 = rng.normal(size=(20, 8)); J = np.tanh(rng.normal(size=(30, 20, 8))); X = {m: (y0 - .1, y0 + .1) for m in M}; Y = [(y0 + .1 * rng.choice([-1, 1], y0.shape), *draw(rng, P)) for _ in range(12)]
                with np.errstate(all='ignore'):
                    for t in range(30):
                        Y = [(flow(y + J[t], h, la, A, P, max(16, int(32 * h))), la, A) for y, la, A in Y]; tr.append(exp_picard(X['first'][0] + J[t], X['first'][1] + J[t], h, P))
                        for m in M: l, u = X[m]; l, u = M[m](l + J[t], u + J[t], h, P); X[m] = (l, u); esc[m].append(np.mean([~((y >= l - 1e-8) & (y <= u + 1e-8)) for y, _, _ in Y]))
                for m in M: wid[m].append(np.median(X[m][1] - X[m][0]))
            tr = np.array(tr); print(f'  q0={q:4} gap {h:4}: ' + ' | '.join(f'{m} {np.mean(esc[m]):.1%} / {np.median(wid[m]):.3g}' for m in M) + f' | {tr[tr > 0].mean() if (tr > 0).any() else 0:.1f}, {tr.max()}; {(tr == 0).mean():.0%}', flush=True)
    print('largest omega / median rate in these networks:', {q: round(q * .2 / float(np.median(make(np.random.default_rng(0), 20, 8, q)['lam'])), 2) for q in (.5, .95, 3., 10.)})
