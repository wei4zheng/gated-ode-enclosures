"""Liquid time-constant network (Hasani et al. 2021, differential form) on the DEVELOPMENT panel only (2026-12-20).
    H' = -(1/tau + f) H + f A,   f = sigmoid(H W + x V + c),   1/tau >= 0.03 per day;
one cell per market with shared weights, the input of the last observation acts during the gap, same inputs, read-out, loss and protocol as enclosure2.py.
The decay rate depends on the state, so the enclosure uses the switching comparison solution (closed form, one switch at the level A).
Ordinary training and interval training are compared with the same settings.  The four test currencies are not touched.
args: base folder, tag, variants (plain,cert), folds (comma), seeds, [maxepochs]   env: KAPPA BS LR as in enclosure2.py"""
import sys, os, time, math, pickle
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enclosure2 as E2
from enclosure import lin
from nets import K, dev
LAM0 = .03; sg = torch.sigmoid; md = lambda z: float(z.median())


def env(x0, t, fa, fb, A, lam):
    """z(t) for z' = -lam z + f (A - z), z(0) = x0, with f = fa where z < A and f = fb where z >= A."""
    below = (x0 < A) | ((x0 == A) & (A > 0)); f1, f2 = torch.where(below, fa, fb), torch.where(below, fb, fa); c1, c2 = lam + f1, lam + f2; e1, e2 = f1 * A / c1, f2 * A / c2
    cross = (x0 - A) * (e1 - A) < 0; one = torch.ones_like(e1); ratio = torch.where(cross, (x0 - e1) / torch.where(cross, A - e1, one), one).abs().clamp(min=1.)
    t1 = torch.where(cross, torch.log(ratio) / c1, torch.full_like(e1, 1e9))
    return torch.where(cross & (t1 < t), e2 + (A - e2) * torch.exp(-c2 * (t - t1).clamp(min=0)), e1 + (x0 - e1) * torch.exp(-c1 * torch.minimum(t, t1)))


class LTC(nn.Module):
    def __init__(s, d, h=32):
        super().__init__(); s.V = nn.Linear(d, h); nn.init.constant_(s.V.bias, -2.); s.Wr = nn.Parameter(torch.randn(h, h) / math.sqrt(h)); s.A = nn.Parameter(torch.empty(h).uniform_(-1, 1)); s.tr = nn.Parameter(torch.full((h,), -3.5))
        s.sk = nn.Linear(d, h); s.e = nn.Embedding(K, 8); s.l1 = nn.Linear(h + 8, 32); s.l2 = nn.Linear(32, 1); s.dp = nn.Dropout(.2)

    def rate(s): return LAM0 + F.softplus(s.tr)
    def gaps(s, gap, t): return (gap[:, t + 1] if t + 1 < gap.shape[1] else torch.ones_like(gap[:, 0]))[:, None, None]

    def forward(s, X, gap, n=1):
        """point value: exponential step with frozen gates (Rush-Larsen), then the same step with the mean of the gates at both ends"""
        H = X.new_zeros(X.shape[0], K, s.A.shape[0]); lam, A = s.rate(), s.A
        for t in range(X.shape[1]):
            i = s.V(X[:, t]); h = s.gaps(gap, t) / n
            for _ in range(n):
                f = sg(H @ s.Wr.T + i); c = lam + f; e = f * A / c; f = (f + sg((e + (H - e) * torch.exp(-c * h)) @ s.Wr.T + i)) / 2; c = lam + f; e = f * A / c; H = e + (H - e) * torch.exp(-c * h)
        return s.l2(torch.relu(s.l1(s.dp(torch.cat([H + s.sk(X[:, -1]), s.e.weight.expand(len(X), K, 8)], -1))))).squeeze(-1)

    def box(s, Xl, Xh, gap, n=1, mode='ours', it=2):
        """ours: switching comparison solution | sep: rate and drive as independent intervals | frozen: gates on the starting box only (not a valid enclosure)"""
        Hl = Hh = Xl.new_zeros(Xl.shape[0], K, s.A.shape[0]); lam, A = s.rate(), s.A

        def end(fl, fh, h):
            if mode != 'sep': return env(Hl, h, fl, fh, A, lam), env(Hh, h, fh, fl, A, lam)
            cl, ch = lam + fl, lam + fh; gl, gu = torch.minimum(A * fl, A * fh), torch.maximum(A * fl, A * fh); k = lambda c: -torch.expm1(-c * h) / c
            U = lambda a, b: a * torch.exp(-torch.where(a >= 0, cl, ch) * h) + b * k(torch.where(b >= 0, cl, ch)); return -U(-Hl, -gl), U(Hh, gu)
        for t in range(Xl.shape[1]):
            il, ih = lin(Xl[:, t], Xh[:, t], s.V.weight, s.V.bias); h = s.gaps(gap, t) / n
            for _ in range(n):
                if mode == 'frozen': pl, ph = lin(Hl, Hh, s.Wr); Hl, Hh = end(sg(pl + il), sg(ph + ih), h); continue
                fl, fh = torch.zeros_like(Hl), torch.ones_like(Hh)
                for _ in range(it): a, b = end(fl, fh, h); pl, ph = lin(torch.minimum(Hl, a), torch.maximum(Hh, b), s.Wr); fl, fh = sg(pl + il), sg(ph + ih)
                Hl, Hh = end(fl, fh, h)
        a, b = lin(Xl[:, -1], Xh[:, -1], s.sk.weight, s.sk.bias); Em = s.e.weight.expand(len(Xl), K, 8); l, u = lin(torch.cat([Hl + a, Em], -1), torch.cat([Hh + b, Em], -1), s.l1.weight, s.l1.bias); l, u = lin(torch.relu(l), torch.relu(u), s.l2.weight, s.l2.bias); return l.squeeze(-1), u.squeeze(-1)


if __name__ == '__main__':
    base, tag, vs, fs, S = sys.argv[1], sys.argv[2], sys.argv[3].split(','), [int(q) for q in sys.argv[4].split(',')], int(sys.argv[5]); me = int(sys.argv[6]) if len(sys.argv) > 6 else 40
    D = E2.raw(base + r'/data/panel.npz', 2012, 0); out = {}; print(f'LTC, development panel, kappa {E2.KAPPA} batch {E2.BS} lr {E2.LR} max epochs {me}', flush=True)
    for fi in fs:
        G, (tr, va, ev) = E2.E.setup(*D, E2.NN.FOLDS[fi]); Xt = D[0][tr.cpu().numpy()]; ft = E2.Feat(Xt.mean((0, 1)), Xt.std((0, 1)) + 1e-6); Y, M = G[1][ev].cpu().numpy(), G[2][ev].cpu().numpy() > 0
        for v in vs:
            P = []
            for seed in range(S):
                t0 = time.time(); torch.manual_seed(seed); net = LTC(G[0].shape[-1]).to(dev); get, b = E2.fit(net, G, ft, tr, va, seed, E2.KAPPA if v == 'cert' else 0., epochs=me)
                with torch.no_grad(): P.append(torch.cat([sg(net(*get(q), 4)) for q in ev.split(512)]).cpu().numpy())
                out[fi, v, seed] = ({k: x.cpu() for k, x in net.state_dict().items()}, P[-1]); print(f'\nfold {fi} {v} seed {seed} epoch {b[2]} {time.time() - t0:.0f}s AUPRC {E2.ap(P[-1], Y, M):.4f}', flush=True); torch.cuda.empty_cache()
                net.double(); X, gp = get(ev[torch.linspace(0, len(ev) - 1, 24, device=dev).long()]); X, gp = X.double(), gp.double(); r = ft.r(X); last = torch.zeros_like(r, dtype=torch.bool); last[torch.arange(len(X)), -1, torch.arange(len(X)) % K] = True
                for nm, l, u in [(f'return error {e}', r - e, r + e) for e in (.05, .1, .2)] + [('one market missing today', torch.where(last, -2.5, r), torch.where(last, 2.5, r))]:
                    al, ah = E2.attack(net, ft, X, l, u, gp); Xl, Xh = ft.box(X, l, u); aw = sg(ah) - sg(al)
                    with torch.no_grad():
                        s = f'  {nm:25s} attained {md(aw):.4f} |'; viol = -1e9; rec = {'attained': aw.cpu().numpy()}
                        for n in (1, 4, 16): a, c = net.box(Xl, Xh, gp, n, it=4); w = sg(c) - sg(a); s += f' ours{n} {md(w):.4f}'; viol = max(viol, float((a - al).max()), float((ah - c).max())); rec[f'ours{n}'] = w.cpu().numpy()
                        s += f' ratio {md(w / aw.clamp(min=1e-9)):.2f} violation {viol:.1e} |'; rec['ratio'] = (w / aw.clamp(min=1e-9)).cpu().numpy(); rec['viol'] = viol
                        for n in (1, 16): a, c = net.box(Xl, Xh, gp, n, 'sep', it=4); rec[f'sep{n}'] = (sg(c) - sg(a)).cpu().numpy(); s += f' sep{n} {md(sg(c) - sg(a)):.4f}'
                        s += ' |'
                        for n in (1, 4, 16): a, c = net.box(Xl, Xh, gp, n, 'frozen'); rec[f'esc{n}'] = float(((al < a - 1e-9) | (ah > c + 1e-9)).double().mean()); s += f' frozen{n} {md(sg(c) - sg(a)):.4f} (escapes {rec[f"esc{n}"]:.0%})'
                        if nm.startswith('one'): t = last[:, -1]; s += f' | own market {md(w[t]):.4f} (attained {md(aw[t]):.4f})'; rec['own'] = (w[t].cpu().numpy(), aw[t].cpu().numpy())
                        out['int', fi, v, seed, nm] = rec; print(s, flush=True)
            print(f'fold {fi} {v} ensemble AUPRC {E2.ap(np.mean(P, 0), Y, M):.4f}', flush=True); out['Y', fi] = (Y, M); pickle.dump(out, open(base + rf'/results/ltc_warn_{tag}.pkl', 'wb'))
