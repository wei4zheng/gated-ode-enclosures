"""Enclosures for gated leaky systems (conductance form), 2026-12-20.

    x_i' = sum_s f_is(t, x) (E_is - x_i) + g_i(t, x),    f_is >= 0,  sum_s f_is >= lam0 > 0,  gates and drive bounded.

Instances: the liquid time-constant network in its differential form (one gate per unit), the synaptic form used in practice
(one gate per synapse, a constant leak gate), continuous-time recurrent networks (constant gate, additive drive) and the graph model of the manuscript.

flow():  exact solution of the scalar comparison equation  z' = b + sum_s [fa_s (E_s - z)^+ - fb_s (z - E_s)^+].
         With fa = upper gate bounds and fb = lower gate bounds it is the largest solution of all admissible gate functions (upper bound);
         with fa = lower and fb = upper bounds, and the lower drive bound, it is the smallest.  The right-hand side is continuous,
         piecewise linear and decreasing, so z is monotone in t and consists of at most S + 1 exponential pieces."""
import numpy as np
sig = lambda s: 1 / (1 + np.exp(-s))


def flow(z0, t, E, fa, fb, b=0.0):
    z = np.array(z0, float); rem = np.broadcast_to(np.asarray(t, float), z.shape).copy(); b = np.broadcast_to(np.asarray(b, float), z.shape)
    for _ in range(E.shape[1] + 1):
        if not (rem > 0).any(): break
        zc = z[:, None]; ab = E > zc
        up = (b + (np.where(ab, fa, fb) * (E - zc)).sum(1)) > 0                 # sign of the right-hand side; ties contribute nothing
        ab = ab | ((E == zc) & ~up[:, None])                                     # moving down: z will be below a tied level
        f = np.where(ab, fa, fb); c = f.sum(1); e = (b + (f * E).sum(1)) / c
        nxt = np.where(up, np.where(E > zc, E, np.inf).min(1), np.where(E < zc, E, -np.inf).max(1))
        hit = np.where(up, e > nxt, e < nxt) & np.isfinite(nxt)
        with np.errstate(divide='ignore', invalid='ignore'):
            tau = np.where(hit, np.log((z - e) / np.where(hit, nxt - e, 1.0)) / c, np.inf)
        st = np.minimum(rem, tau); z = np.where(hit & (tau <= rem), nxt, e + (z - e) * np.exp(-c * st)); rem = rem - st
    return z


def separable(a, t, cl, ch, dl, dh):
    """Separable bound (Corollary 1 of the manuscript) for y' = -c(t) y + d(t), c in [cl, ch], d in [dl, dh]: returns (lower, upper) for y(0) in a = (l, u)."""
    k = lambda lam: -np.expm1(-lam * t) / lam
    def U(a0, b):
        la = np.where(a0 >= 0, cl, ch); lb = np.where(b >= 0, cl, ch); return a0 * np.exp(-la * t) + b * k(lb)
    return -U(-a[0], -dl), U(a[1], dh)


class SynLTC:
    """Synaptic liquid time-constant cell:  cm v_i' = gl_i (vl_i - v_i) + sum_j w_ji s(g_ji (v_j - m_ji)) (e_ji - v_i) + sensory synapses.
    Parameter ranges as in the ncps library; density = share of recurrent synapses that exist."""
    def __init__(self, n, d, rng, density=0.5, wmax=1.0):
        u = rng.uniform; self.n, self.d = n, d; self.cm = u(0.4, 0.6, n); self.gl = u(0.1, 1.0, n); self.vl = u(-0.2, 0.2, n)
        self.w = u(0.001, wmax, (n, n)) * (u(size=(n, n)) < density); self.g = u(3, 8, (n, n)); self.m = u(0.3, 0.8, (n, n)); self.e = rng.choice([-1.0, 1.0], (n, n))
        self.sw = u(0.001, wmax, (d, n)); self.sg = u(3, 8, (d, n)); self.sm = u(0.3, 0.8, (d, n)); self.se = rng.choice([-1.0, 1.0], (d, n))
        self.E = np.concatenate([self.e.T, self.se.T, self.vl[:, None]], 1)                      # levels, shape (n, n + d + 1)

    def gates(self, vl, vh, il, ih):
        """Gate ranges for states in [vl, vh] and inputs in [il, ih]; each gate is monotone in one variable, so the ranges are exact."""
        r = lambda v: (self.w * sig(self.g * (v[:, None] - self.m))).T / self.cm[:, None]
        s = lambda i: (self.sw * sig(self.sg * (i[:, None] - self.sm))).T / self.cm[:, None]
        leak = (self.gl / self.cm)[:, None]
        return np.concatenate([r(vl), s(il), leak], 1), np.concatenate([r(vh), s(ih), leak], 1)

    def apriori(self, il, ih):
        lo, hi = self.gates(np.full(self.n, -np.inf), np.full(self.n, np.inf), il, ih); return lo, hi

    def rhs(self, V, I):
        """Vector field for a batch of states V (S, n) and inputs I (S, d)."""
        a = sig(self.g[None] * (V[:, :, None] - self.m[None])) * self.w[None]; b = sig(self.sg[None] * (I[:, :, None] - self.sm[None])) * self.sw[None]
        return (self.gl * (self.vl - V) + (a * (self.e[None] - V[:, None, :])).sum(1) + (b * (self.se[None] - V[:, None, :])).sum(1)) / self.cm


class DiffLTC:
    """Liquid time-constant network in its differential form (Hasani et al. 2021, Eq. 1):  v' = -(1/tau + f) v + f A,  f = s(v W + i V + c).
    Two gates per unit: the constant 1/tau at level 0 and f at level A."""
    def __init__(self, n, d, rng, scale=1.0, lam0=0.2):
        self.n, self.d = n, d; self.W = rng.normal(size=(n, n)) * scale / np.sqrt(n); self.V = rng.normal(size=(d, n)) / np.sqrt(d); self.c = rng.normal(size=n); self.A = rng.uniform(-1, 1, n)
        self.lam = np.full(n, lam0); self.E = np.stack([np.zeros(n), self.A], 1)

    def gates(self, vl, vh, il, ih):
        P, Q = (np.maximum(self.W, 0), np.minimum(self.W, 0)), (np.maximum(self.V, 0), np.minimum(self.V, 0))
        lo = vl @ P[0] + vh @ P[1] + il @ Q[0] + ih @ Q[1] + self.c; hi = vh @ P[0] + vl @ P[1] + ih @ Q[0] + il @ Q[1] + self.c
        return np.stack([self.lam, sig(lo)], 1), np.stack([self.lam, sig(hi)], 1)

    def apriori(self, il, ih): return np.stack([self.lam, np.zeros(self.n)], 1), np.stack([self.lam, np.ones(self.n)], 1)

    def rhs(self, V, I): f = sig(V @ self.W + I @ self.V + self.c); return -(self.lam + f) * V + f * self.A


def enclose(net, l, u, il, ih, h, N=6, mode='flow', frozen=False):
    """One step of the test-free enclosure.  mode 'flow': switching comparison solutions; 'sep': separable bound.
    frozen=True evaluates the gates on the starting box only (one exponential step of the embedding; not a valid enclosure)."""
    fl, fh = net.gates(l, u, il, ih) if frozen else net.apriori(il, ih); E = net.E
    for it in range(1 if frozen else N + 1):
        if mode == 'flow': us, ls = flow(u, h, E, fh, fl), flow(l, h, E, fl, fh)
        else: ls, us = separable((l, u), h, fl.sum(1), fh.sum(1), np.minimum(fl * E, fh * E).sum(1), np.maximum(fl * E, fh * E).sum(1))
        if frozen or it == N: return ls, us
        fl, fh = net.gates(np.minimum(l, ls), np.maximum(u, us), il, ih)


def rk4(net, X, I, h, n):
    d = h / n
    for _ in range(n):
        k1 = net.rhs(X, I); k2 = net.rhs(X + d / 2 * k1, I); k3 = net.rhs(X + d / 2 * k2, I); k4 = net.rhs(X + d * k3, I); X = X + d / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return X
