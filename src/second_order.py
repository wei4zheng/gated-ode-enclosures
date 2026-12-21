"""Second-order test-free enclosure, and the step sizes accepted by the usual guess-and-verify (Picard) test.  Random networks of network_example.py, CPU."""
import time
import numpy as np
from network_example import row_max, drive, step, flow, make, draw


def args(l, u, P):
    """lower / upper bound of the argument of tanh for y in [l,u]"""
    W, B = P['W'], P['B']; c, r = (l + u) / 2 + B, (u - l) / 2; m, s = c @ W, r @ np.abs(W); return -row_max(P['Al'], P['Ah'], -(m - s)), row_max(P['Al'], P['Ah'], m + s)


def affine_int(lam, a, b, h, c, d):
    """int_a^b exp(-lam (h-s)) (c + d s) ds"""
    F = lambda s: np.exp(-lam * (h - s)) * ((c + d * s) / lam - d / lam ** 2); return F(b) - F(a)


def upper_int(la, lb, h, c, d):
    """upper bound of int_0^h exp(-lam(h-s)) (c+ds) ds over lam in [la,lb]: positive part with la, negative part with lb"""
    e = c + d * h; r = np.where(c * e < 0, -c / np.where(d == 0, 1, d), h); first = np.where(np.where(c != 0, c, e) > 0, la, lb); second = np.where(first == la, lb, la)
    return affine_int(first, 0., r, h, c, d) + np.where(r < h, affine_int(second, r, h, h, c, d), 0.)


def slope(u0, q, a, b, h):
    """U(t) <= u0 + t s on [0,h] for U(t) = u0 e^{-lam t} + q k(lam,t) taken at the worst rates (lemma 1)"""
    x, y = np.where(u0 >= 0, a, b), np.where(q >= 0, a, b); d0 = -x * u0 + q; end = u0 * np.exp(-x * h) + q * (1 - np.exp(-y * h)) / y; return np.where(d0 >= 0, d0, (end - u0) / h)


def affine_tanh(f0, f1, h):
    """tanh(f0 + t f1) <= tanh f0 + t s on [0,h]"""
    g = lambda z: 1 / np.cosh(z) ** 2; e = f0 + h * f1; hi = np.where(f0 * e <= 0, 1., np.maximum(g(f0), g(e))); lo = np.minimum(g(f0), g(e)); return np.tanh(f0), f1 * np.where(f1 >= 0, hi, lo)


def step2(l, u, h, P, it=6):
    a, b = P['ll'], P['lh']; ea, eb = np.exp(-a * h), np.exp(-b * h); ka, kb = (1 - ea) / a, (1 - eb) / b; dl, du = np.where(l >= 0, l * eb, l * ea), np.where(u >= 0, u * ea, u * eb); p, q = -np.ones_like(l), np.ones_like(u)
    for _ in range(it): p, q = drive(np.minimum(l, dl + np.where(p >= 0, p * kb, p * ka)), np.maximum(u, du + np.where(q >= 0, q * ka, q * kb)), P)
    l1, u1 = dl + np.where(p >= 0, p * kb, p * ka), du + np.where(q >= 0, q * ka, q * kb)                 # first-order result
    su, sl = slope(u, q, a, b, h), -slope(-l, -p, a, b, h); f0l, f0u = args(l, u, P); W = P['W']; c, r = (sl + su) / 2, (su - sl) / 2; m, s = c @ W, r @ np.abs(W)   # r may be negative: |W| part stays linear in (l,u)
    f1u, f1l = row_max(P['Al'], P['Ah'], m + s), -row_max(P['Al'], P['Ah'], -(m - s)); q0, q1 = affine_tanh(f0u, f1u, h); t0, t1 = affine_tanh(-f0l, -f1l, h)
    return np.maximum(l1, dl - upper_int(a, b, h, t0, t1)), np.minimum(u1, du + upper_int(a, b, h, q0, q1))


def picard_ok(l, u, h, P, tries=30):
    """guess-and-verify: find a box X with y0 + [0,h] f(X) inside X"""
    a, b = P['ll'], P['lh']
    def rhs(x, y): p, q = drive(x, y, P); return np.minimum(-a * y, -b * y) + p, np.maximum(-a * x, -b * x) + q
    x, y = l, u
    for _ in range(tries):
        fl, fu = rhs(x, y); nl, nu = l + h * np.minimum(fl, 0), u + h * np.maximum(fu, 0)
        if (nl >= x).all() and (nu <= y).all(): return True
        w = nu - nl; x, y = np.minimum(x, nl - .1 * w), np.maximum(y, nu + .1 * w)
        if not np.isfinite(y).all() or (y - x).max() > 1e8: return False
    return False


if __name__ == '__main__':
    print('E. exactly known data, gap 1, 200 gaps: final box width by substeps n, observed order in brackets')
    for q in (.5, .95):
        for nm, S in (('first order', lambda l, u, h, P: step(l, u, h, P, 'ours')), ('second order', step2)):
            r = []
            for n in (1, 2, 4, 8, 16, 32, 64):
                rng = np.random.default_rng(1); P = make(rng, 20, 8, q, ru=0, rl=0); l = rng.normal(size=(20, 8)); u = l.copy()
                for t in range(200):
                    J = np.tanh(rng.normal(size=l.shape)); l, u = l + J, u + J
                    for _ in range(n): l, u = S(l, u, 1 / n, P)
                r.append(float((u - l).max()))
            print(f'  q={q} {nm:12s}', ' '.join(f'{z:.2e}' + (f' ({np.log2(r[i - 1] / z):.2f})' if i else '') for i, z in enumerate(r)), flush=True)
    print('F. uncertain data, 30 gaps, 8 networks x 20 admissible solutions: escapes outside the box / worst signed distance / median width, first order | second order')
    for q in (.5, .95):
        for h in (.1, 1, 3, 7, 15):
            R = {k: [] for k in (1, 2)}
            for s in range(8):
                rng = np.random.default_rng(s); P = make(rng, 20, 8, q); y0 = rng.normal(size=(20, 8)); J = np.tanh(rng.normal(size=(30, 20, 8))); X = {k: (y0 - .1, y0 + .1) for k in R}; Y = [(y0 + .1 * rng.choice([-1, 1], y0.shape), *draw(rng, P)) for _ in range(20)]; bad = {k: [0, -9e9] for k in R}
                for t in range(30):
                    Y = [(flow(y + J[t], h, la, A, P, max(16, int(32 * h))), la, A) for y, la, A in Y]
                    for k in R:
                        l, u = X[k]; l, u = (step(l + J[t], u + J[t], h, P, 'ours') if k == 1 else step2(l + J[t], u + J[t], h, P)); X[k] = (l, u); d = max(max((l - y).max(), (y - u).max()) for y, _, _ in Y); bad[k][0] += sum(int(((y < l - 1e-10) | (y > u + 1e-10)).sum()) for y, _, _ in Y); bad[k][1] = max(bad[k][1], d)
                for k in R: R[k].append((*bad[k], np.median(X[k][1] - X[k][0])))
            print(f'  q={q} gap {h:4}: ' + ' | '.join(f'{int(sum(z[0] for z in R[k]))} / {max(z[1] for z in R[k]):.1e} / {np.median([z[2] for z in R[k]]):.4f}' for k in R), flush=True)
    # G (guess-and-verify test) is in picard_compare.py
    print('H. cost of one step, first / second order (ms)')
    for K in (20, 100, 400):
        rng = np.random.default_rng(3); P = make(rng, K, 8, .5); y = rng.normal(size=(K, 8)); t = time.perf_counter(); [step(y - .1, y + .1, 1., P, 'ours', 3) for _ in range(5)]; a = time.perf_counter(); [step2(y - .1, y + .1, 1., P, 3) for _ in range(5)]; b = time.perf_counter(); print(f'  K={K}: {(a - t) * 200:.2f} / {(b - a) * 200:.2f}')
