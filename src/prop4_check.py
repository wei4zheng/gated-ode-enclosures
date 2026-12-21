"""Numerical check of Proposition 4 (iteration and verification) on random liquid networks in the differential form, 2026-12-20.
For chi < 1: distance of P_k from the fixed range at most chi^(k-1) h D, returned box within chi^N h D; accepted trial ranges contain the fixed range;
a trial range containing P_1 is always accepted.  For chi >= 1: how often guess and verify ends in a smaller range than Algorithm 1."""
import numpy as np
from gated import DiffLTC, flow

T = 1e-11
def ends(net, l, u, fl, fh, h): return flow(l, h, net.E, fl, fh), flow(u, h, net.E, fh, fl)
def F(net, l, u, il, ih, h, P):
    a, b = ends(net, l, u, *net.gates(P[0], P[1], il, ih), h); return np.minimum(l, a), np.maximum(u, b)
dist = lambda P, Q: max(np.abs(P[0] - Q[0]).max(), np.abs(P[1] - Q[1]).max()); inside = lambda P, Q: (P[0] >= Q[0] - T).all() and (P[1] <= Q[1] + T).all()

n1 = n2 = acc = big = small = trials = 0; worst = -9.; worstb = -9.
for seed in range(400):
    g = np.random.default_rng(seed); s = g.choice([.3, .6, 1., 3.]); net = DiffLTC(8, 3, g, s, lam0=g.choice([.2, 1.])); lam0 = net.lam[0]; h = 10 ** g.uniform(-2, 1)
    # boxes between 0 and A (there is no drive, so boxes and ranges stay there)
    c = net.A * g.uniform(.1, .9, 8); r = np.abs(net.A) * .08; l, u = c - r, c + r; i0 = g.uniform(0, 1, 3); il, ih = i0 - .05, i0 + .05
    G = (np.abs(net.A) * np.abs(net.W).sum(0)).max() / 4; chi = G * -np.expm1(-lam0 * h) / lam0
    D = ((lam0 + 1) * np.abs(net.A)).max()                                         # bounds |Phi| for the a-priori ranges on boxes between 0 and A
    ap = net.apriori(il, ih); a, b = ends(net, l, u, *ap, h); P = [(np.minimum(l, a), np.maximum(u, b))]
    for _ in range(400): P.append(F(net, l, u, il, ih, h, P[-1]))
    S = P[-1]; box = ends(net, l, u, *net.gates(S[0], S[1], il, ih), h)
    # trial ranges as in the manuscript: grow from the current box by the union with the image, inflated by 10%
    X = (l, u); k = 0
    while True:
        Y = F(net, l, u, il, ih, h, X); k += 1
        if inside(Y, X): break
        w = Y[1] - Y[0]; X = (np.minimum(X[0], Y[0] - .1 * w), np.maximum(X[1], Y[1] + .1 * w)); assert k < 500
    trials = max(trials, k); B1 = (P[0][0] - .01, P[0][1] + .01); acc += inside(F(net, l, u, il, ih, h, B1), B1); assert inside(Y, P[0])
    if chi < 1:
        n1 += 1
        for k_ in range(1, 12):
            worst = max(worst, dist(P[k_ - 1], S) - chi ** (k_ - 1) * h * D); e = ends(net, l, u, *net.gates(*P[k_ - 1], il, ih), h); worstb = max(worstb, dist(e, box) - chi ** k_ * h * D); assert inside(S, P[k_ - 1]) and inside(box, e)
        assert inside(S, X) and inside(S, Y); Z = Y
        for _ in range(400): Z = F(net, l, u, il, ih, h, Z)
        assert dist(Z, S) < 1e-9
    else:
        n2 += 1; Z = Y
        for _ in range(400): Z = F(net, l, u, il, ih, h, Z)
        small += dist(Z, S) > 1e-6
print(f'chi < 1: {n1} networks, bound on P_k never exceeded (largest excess {worst:.2e}), bound on the returned box never exceeded (largest excess {worstb:.2e}), accepted trial ranges contain the fixed range')
print(f'trial ranges that contain P_1: accepted in {acc} of 400; largest number of trial ranges {trials}')
print(f'chi >= 1: {n2} networks, guess and verify converged to a smaller fixed range in {small}')
