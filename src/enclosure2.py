"""Second design: raw daily inputs (no VIX), 60-day window, decay floor 0.03 per day.  Development period only.
Uncertainty is placed on the daily return itself (unit: trailing 500-day sd); |return| gets its exact range from it.
args: base folder, tag, variants (plain|cert|nograph, comma), folds (comma), seeds, [maxepochs]"""
import sys, os, time, pickle
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enclosure as E, nets as NN
from nets import K, dev, loss_fn
from design_check import raw, ap
E.LAM0, E.RHO, E.T = .03, .5, 60; KAPPA, BS, LR = float(os.environ.get('KAPPA', '.7')), int(os.environ.get('BS', '128')), float(os.environ.get('LR', '1e-3')); sg = torch.sigmoid; md = lambda z: float(z.median())


class Net(E.IGN):
    def __init__(s, d, graph=True): super().__init__(d); nn.init.constant_(s.lam.bias, -3.5); s.ug = graph
    def graph(s, x): return super().graph(x) if s.ug else torch.eye(K, device=x.device, dtype=x.dtype).expand(len(x), K, K)
    def graph_box(s, a, b): return super().graph_box(a, b) if s.ug else (s.graph(a),) * 2


class Feat:
    """standardised inputs as a function of the return r; mu, sd from the training period"""
    def __init__(s, mu, sd): s.m, s.s = [torch.tensor(q, device=dev) for q in (mu, sd)]
    def r(s, X): return X[..., 0] * s.s[0].to(X) + s.m[0].to(X)
    def put(s, X, a, b): return torch.cat([((a - s.m[0].to(X)) / s.s[0].to(X)).clamp(-6, 6)[..., None], ((b - s.m[1].to(X)) / s.s[1].to(X)).clamp(-6, 6)[..., None], X[..., 2:]], -1)
    def point(s, X, r): return s.put(X, r, r.abs())
    def box(s, X, l, u): return s.put(X, l, torch.where((l <= 0) & (u >= 0), torch.zeros_like(l), torch.minimum(l.abs(), u.abs()))), s.put(X, u, torch.maximum(l.abs(), u.abs()))


def fit(net, G, ft, tr, va, seed, kappa, eps=.1, epochs=40, pat=6):
    X, Y, M, gap = G; w = torch.arange(-E.T + 1, 1, device=dev); get = lambda i: (X[i[:, None] + w], gap[i[:, None] + w]); g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-2); best = (9e9, None, 0); st = 0; ramp = 5 * (len(tr) // BS + 1)

    def loss(q, e):
        x, gp = get(q); L = loss_fn(net(x, gp), Y[q], M[q], False)
        if kappa: r = ft.r(x); l, u = net.box(*ft.box(x, r - e, r + e), gp); L = (1 - kappa) * L + kappa * loss_fn(torch.where(Y[q] > 0, l, u), Y[q], M[q], False)
        return L
    for ep in range(epochs):
        net.train()
        for q in tr[torch.randperm(len(tr), generator=g).to(dev)].split(BS): st += 1; opt.zero_grad(); loss(q, eps * min(1., st / ramp)).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        net.eval()
        with torch.no_grad(): v = float(np.mean([loss(q, eps).item() for q in va.split(512)]))
        if ep < 5 and kappa: continue
        if v < best[0] - 1e-5: best = (v, {k: x.clone() for k, x in net.state_dict().items()}, ep)
        elif ep - best[2] >= pat: break
    if best[1] is not None: net.load_state_dict(best[1])
    net.eval(); return get, best


def attack(net, ft, X, rl, rh, gap, steps=30, n_s=2, fine=24):
    """widest logit range found by gradient search over admissible returns, scored with a fine solver"""
    n = len(X); R = lambda Z: Z.repeat_interleave(2 * K, 0); B, L, U, gp = R(X), R(rl), R(rh), R(gap); j = torch.arange(K, device=dev).repeat_interleave(2).repeat(n); s = torch.tensor([1., -1.], device=dev, dtype=X.dtype).repeat(K * n); ix = torch.arange(len(B), device=dev); r = L + (U - L) * torch.rand_like(L); best = torch.full_like(s, -1e9); br = r.clone()
    for i in range(steps + 1):
        r = r.detach().requires_grad_(True); o = net(ft.point(B, r), gp, n_s)[ix, j] * s; w = o.detach() > best; br[w] = r.detach()[w]; best = torch.maximum(best, o.detach())
        if i < steps: r = torch.minimum(torch.maximum(r + (U - L) * (.25 if i < steps // 2 else .06) * torch.autograd.grad(o.sum(), r)[0].sign(), L), U)
    with torch.no_grad(): b = (torch.cat([net(ft.point(a, c), d, fine) for a, c, d in zip(B.split(128), br.split(128), gp.split(128))])[ix, j] * s).view(n, K, 2)
    return -b[..., 1], b[..., 0]


if __name__ == '__main__':
    base, tag, vs, fs, S = sys.argv[1], sys.argv[2], sys.argv[3].split(','), [int(q) for q in sys.argv[4].split(',')], int(sys.argv[5]); me = int(sys.argv[6]) if len(sys.argv) > 6 else 40; D = raw(base + r'/data/panel.npz', 2012, 0); out = {}
    for fi in fs:
        G, (tr, va, ev) = E.setup(*D, NN.FOLDS[fi]); Xt = D[0][tr.cpu().numpy()]; ft = Feat(Xt.mean((0, 1)), Xt.std((0, 1)) + 1e-6); Y, M = G[1][ev].cpu().numpy(), G[2][ev].cpu().numpy() > 0
        for v in vs:
            P = []
            for seed in range(S):
                t0 = time.time(); torch.manual_seed(seed); net = Net(G[0].shape[-1], v != 'nograph').to(dev); get, b = fit(net, G, ft, tr, va, seed, KAPPA if v == 'cert' else 0., epochs=me)
                with torch.no_grad(): P.append(torch.cat([sg(net(*get(q), 4)) for q in ev.split(512)]).cpu().numpy())
                out[fi, v, seed] = ({k: x.cpu() for k, x in net.state_dict().items()}, P[-1]); print(f'\nfold {fi} {v} seed {seed} epoch {b[2]} {time.time() - t0:.0f}s AUPRC {ap(P[-1], Y, M):.4f}', flush=True)
                torch.cuda.empty_cache()
                if v != 'cert': continue
                net.double(); X, gp = get(ev[torch.linspace(0, len(ev) - 1, 24, device=dev).long()]); X, gp = X.double(), gp.double(); r = ft.r(X); g = torch.Generator(device=dev).manual_seed(5); ms = torch.rand(r.shape, generator=g, device=dev) < .05; ms[:, -1] = False; last = torch.zeros_like(ms); last[torch.arange(len(X)), -1, torch.arange(len(X)) % K] = True
                for nm, l, u in [(f'return error {e}', r - e, r + e) for e in (.05, .1, .2)] + [(q, torch.where(z, -2.5, r), torch.where(z, 2.5, r)) for q, z in (('5% past returns missing', ms), ('one market missing today', last))]:
                    al, ah = attack(net, ft, X, l, u, gp); Xl, Xh = ft.box(X, l, u); aw = sg(ah) - sg(al)
                    with torch.no_grad():
                        s = f'  {nm:25s} attained {md(aw):.4f} |'; viol = -1e9
                        for n in (1, 4, 16): a, c = net.box(Xl, Xh, gp, n, it=4); w = sg(c) - sg(a); s += f' ours{n} {md(w):.4f}'; viol = max(viol, float((a - al).max()), float((ah - c).max()))
                        s += f' ratio {md(w / aw.clamp(min=1e-9)):.2f} violation {viol:.1e} |'
                        for n in (1, 4, 16): a, c = net.box(Xl, Xh, gp, n, 'mixed'); s += f' mixed{n} {md(sg(c) - sg(a)):.4f} (escapes {float(((al < a - 1e-9) | (ah > c + 1e-9)).double().mean()):.0%})'
                        if nm.startswith('one'): t = last[:, -1]; s += f' | own market {md(w[t]):.4f} (attained {md(aw[t]):.4f}), others {md(w[~t]):.4f} (attained {md(aw[~t]):.4f})'
                        print(s, flush=True)
            print(f'fold {fi} {v} ensemble AUPRC {ap(np.mean(P, 0), Y, M):.4f}', flush=True); out['Y', fi] = (Y, M); pickle.dump(out, open(base + rf'/results/enc2_{tag}.pkl', 'wb'))
