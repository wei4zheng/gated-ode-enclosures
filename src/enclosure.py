"""Guaranteed warning intervals for a dissipative graph neural ODE with uncertain inputs.  Development period only.
dH/dt = -lam(x)(H-B) + tanh(A(x) H W),  lam >= LAM0,  column sums |W| <= RHO*LAM0,  daily injection H += tanh(J x).
Floating-point rounding is not enclosed (no outward rounding).   args: panel outfile.pkl seeds folds(comma) variants(comma) [maxepochs]"""
import sys, os, time, math, pickle
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nets as NN
from nets import K, T, dev, loss_fn
from solver_test import setup
from sklearn.metrics import average_precision_score as AP
LAM0, RHO = .3, .5


def lin(l, u, W, b=0.): c, r = (l + u) / 2, (u - l) / 2; m, s = c @ W.T + b, r @ W.abs().T; return m - s, m + s


def row_max(Al, Ah, V):
    """max of sum_j A_ij V_jk over Al<=A<=Ah with unit row sums: fill the largest V first (exact)"""
    v, i = V.sort(1, descending=True); n, k, h = V.shape; ix = i[:, None].expand(n, k, k, h); cap = (Ah - Al)[..., None].expand(n, k, k, h).gather(2, ix)
    rem = (1 - Al.sum(-1)).clamp(min=0)[..., None, None]; add = torch.minimum(cap, (rem - (cap.cumsum(2) - cap)).clamp(min=0)); return Al @ V + (add * v[:, None]).sum(2)


class IGN(nn.Module):
    def __init__(s, d, h=32, g=4):
        super().__init__(); s.J = nn.Linear(d, h); s.lam = nn.Linear(d, h); nn.init.constant_(s.lam.bias, -2.); s.gf = nn.Linear(d, g); s.sig = nn.Parameter(torch.tensor(1.)); s.Wr = nn.Parameter(torch.randn(h, h) / math.sqrt(h))
        s.B = nn.Parameter(torch.zeros(h)); s.sk = nn.Linear(d, h); s.e = nn.Embedding(K, 8); s.l1 = nn.Linear(h + 8, 32); s.l2 = nn.Linear(32, 1); s.dp = nn.Dropout(.2)

    def W(s): return (s.Wr * (RHO * LAM0 / s.Wr.abs().sum(0, keepdim=True).clamp(min=RHO * LAM0))).T      # used as V = H @ W(stored transposed for lin)
    def gaps(s, gap, t): return (gap[:, t + 1] if t + 1 < gap.shape[1] else torch.ones_like(gap[:, 0]))[:, None, None]
    def graph(s, x): f = s.gf(x); D = ((f[:, :, None] - f[:, None]) ** 2).sum(-1); S = torch.exp(-D / (2 * torch.exp(2 * s.sig))); return torch.softmax(S @ S.transpose(1, 2) / math.sqrt(f.shape[-1]), -1)

    def forward(s, X, gap, n=1):
        """point prediction; one step = exponential Euler predictor + averaged corrector (Perego & Veneziani 2009)"""
        H = X.new_zeros(X.shape[0], K, s.B.shape[0]); W = s.W()
        for t in range(X.shape[1]):
            x = X[:, t]; H = H + torch.tanh(s.J(x)); A = s.graph(x); l = LAM0 + F.softplus(s.lam(x)); h = s.gaps(gap, t) / n; e = torch.exp(-l * h); k = (1 - e) / l
            for _ in range(n): u = torch.tanh(A @ H @ W.T); a = s.B + (H - s.B) * e + k * u; H = s.B + (H - s.B) * e + k * (u + torch.tanh(A @ a @ W.T)) / 2
        return s.l2(torch.relu(s.l1(s.dp(torch.cat([H + s.sk(X[:, -1]), s.e.weight.expand(len(X), K, 8)], -1))))).squeeze(-1)

    def graph_box(s, xl, xh):
        l, u = lin(xl, xh, s.gf.weight, s.gf.bias); a, b = l[:, :, None] - u[:, None], u[:, :, None] - l[:, None]; off = 1 - torch.eye(K, device=xl.device, dtype=xl.dtype); lo, hi = (torch.maximum(a, -b).clamp(min=0) ** 2).sum(-1) * off, torch.maximum(a ** 2, b ** 2).sum(-1) * off
        q = 2 * torch.exp(2 * s.sig); Sl, Sh = torch.exp(-hi / q), torch.exp(-lo / q); m = math.sqrt(l.shape[-1]); El, Eh = torch.exp(Sl @ Sl.transpose(1, 2) / m), torch.exp(Sh @ Sh.transpose(1, 2) / m); return El / (El + Eh.sum(-1, keepdim=True) - Eh), Eh / (Eh + El.sum(-1, keepdim=True) - El)

    def drive(s, Hl, Hh, G, W): l, u = lin(Hl, Hh, W); return torch.tanh(-row_max(*G, -l)), torch.tanh(row_max(*G, u))

    def box(s, Xl, Xh, gap, n=1, mode='ours', it=2, widths=None):
        """mode: ours (encloses the exact ODE flow, any step) | euler (interval propagation through H+h f(H)) | mixed (Euler on the mixed-monotone embedding)"""
        Hl = Hh = Xl.new_zeros(Xl.shape[0], K, s.B.shape[0]); W = s.W(); B = s.B
        for t in range(Xl.shape[1]):
            xl, xh = Xl[:, t], Xh[:, t]; a, b = lin(xl, xh, s.J.weight, s.J.bias); Hl, Hh = Hl + torch.tanh(a), Hh + torch.tanh(b); G = s.graph_box(xl, xh)
            a, b = lin(xl, xh, s.lam.weight, s.lam.bias); ll, lh = LAM0 + F.softplus(a), LAM0 + F.softplus(b); h = s.gaps(gap, t) / n; el, eh = torch.exp(-ll * h), torch.exp(-lh * h); kl, kh = (1 - el) / ll, (1 - eh) / lh
            for _ in range(n):
                yl, yh = Hl - B, Hh - B
                if mode == 'ours':
                    dl, dh = B + torch.where(yl >= 0, yl * eh, yl * el), B + torch.where(yh >= 0, yh * el, yh * eh); ul, uh = -torch.ones_like(Hl), torch.ones_like(Hh)
                    end = lambda: (dl + torch.where(ul >= 0, ul * kh, ul * kl), dh + torch.where(uh >= 0, uh * kl, uh * kh))      # both bounds are monotone in time within a step, so start and end cover the whole step
                    for _ in range(it): a, b = end(); ul, uh = s.drive(torch.minimum(Hl, a), torch.maximum(Hh, b), G, W)
                    Hl, Hh = end()
                else:
                    ul, uh = s.drive(Hl, Hh, G, W)
                    if mode == 'euler': dl, dh = torch.where(yh >= 0, -lh * yh, -ll * yh), torch.where(yl >= 0, -ll * yl, -lh * yl)
                    else: dl, dh = torch.where(yl >= 0, -lh * yl, -ll * yl), torch.where(yh >= 0, -ll * yh, -lh * yh)
                    Hl, Hh = Hl + h * (dl + ul), Hh + h * (dh + uh)
            if widths is not None: widths.append(float((Hh - Hl).mean()))
        a, b = lin(Xl[:, -1], Xh[:, -1], s.sk.weight, s.sk.bias); E = s.e.weight.expand(len(Xl), K, 8); l, u = lin(torch.cat([Hl + a, E], -1), torch.cat([Hh + b, E], -1), s.l1.weight, s.l1.bias); l, u = lin(torch.relu(l), torch.relu(u), s.l2.weight, s.l2.bias); return l.squeeze(-1), u.squeeze(-1)


def fit(net, G, tr, va, seed, kappa, eps=.1, epochs=40, pat=6):
    X, Y, M, gap = G; w = torch.arange(-T + 1, 1, device=dev); get = lambda i: (X[i[:, None] + w], gap[i[:, None] + w]); g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); best = (9e9, None, 0); st = 0; ramp = 5 * (len(tr) // 128 + 1)

    def loss(q, e):
        x, gp = get(q); L = loss_fn(net(x, gp), Y[q], M[q], False)
        if kappa: l, u = net.box(x - e, x + e, gp); L = (1 - kappa) * L + kappa * loss_fn(torch.where(Y[q] > 0, l, u), Y[q], M[q], False)
        return L
    for ep in range(epochs):
        net.train()
        for q in tr[torch.randperm(len(tr), generator=g).to(dev)].split(128): st += 1; opt.zero_grad(); loss(q, eps * min(1., st / ramp)).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        net.eval()
        with torch.no_grad(): v = float(np.mean([loss(q, eps).item() for q in va.split(512)]))
        if ep < 5 and kappa: continue                                              # no selection before the ramp is over
        if v < best[0] - 1e-5: best = (v, {k: x.clone() for k, x in net.state_dict().items()}, ep)
        elif ep - best[2] >= pat: break
    if best[1] is not None: net.load_state_dict(best[1])
    net.eval(); return get, best


def attack(net, Xl, Xh, gap, steps=40, n_s=4, fine=32):
    """gradient search for the widest reachable logit range, every sample x market x direction; gives a lower bound on the true range"""
    n = len(Xl); r = lambda Z: Z.repeat_interleave(2 * K, 0); L, U, gp = r(Xl), r(Xh), r(gap); j = torch.arange(K, device=dev).repeat_interleave(2).repeat(n); sg = torch.tensor([1., -1.], device=dev, dtype=Xl.dtype).repeat(K * n); x = L + (U - L) * torch.rand_like(L); best = torch.full_like(sg, -1e9); bx = x.clone()
    for i in range(steps + 1):
        x = x.detach().requires_grad_(True); o = net(x, gp, n_s)[torch.arange(len(x), device=dev), j] * sg; w = o.detach() > best; bx[w] = x.detach()[w]; best = torch.maximum(best, o.detach())
        if i < steps: x = torch.minimum(torch.maximum(x + (U - L) * (.25 if i < steps // 2 else .06) * torch.autograd.grad(o.sum(), x)[0].sign(), L), U)
    with torch.no_grad(): best = torch.cat([net(a, c, fine) for a, c in zip(bx.split(256), gp.split(256))])[torch.arange(len(bx), device=dev), j] * sg      # the ODE solution itself, not the coarse solver
    b = best.view(n, K, 2); return -b[..., 1], b[..., 0]


if __name__ == '__main__':
    path, out, S, fs, vs = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(q) for q in sys.argv[4].split(',')], sys.argv[5].split(','); me = int(sys.argv[6]) if len(sys.argv) > 6 else 40; D = NN.data(path, 2012); KP = {'plain': 0., 'cert': .3, 'cert7': .7}; save, AU = {}, {}; sg = torch.sigmoid; md = lambda z: float(z.median())
    for fi in fs:
        G, (tr, va, ev) = setup(*D, NN.FOLDS[fi]); Y, M = G[1][ev].cpu().numpy(), G[2][ev].cpu().numpy() > 0
        for v in vs:
            P = []
            for seed in range(S):
                t0 = time.time(); torch.manual_seed(seed); net = IGN(G[0].shape[-1]).to(dev); get, b = fit(net, G, tr, va, seed, KP[v], epochs=me); t1 = time.time() - t0
                with torch.no_grad(): P.append(torch.cat([sg(net(*get(q), 4)) for q in ev.split(512)]).cpu().numpy())
                save[fi, v, seed] = {k: x.cpu() for k, x in net.state_dict().items()}; net.double(); pk = ev[torch.linspace(0, len(ev) - 1, 48, device=dev).long()]; X, gp = get(pk); X, gp = X.double(), gp.double(); rg = torch.Generator(device=dev).manual_seed(5)
                ms = (torch.rand(X.shape[:3], generator=rg, device=dev) < .2).double(); ms[:, -1] = 0; R = torch.zeros_like(X); R[..., :6] = 2 * ms[..., None]
                print(f'\nfold {fi} {v} seed {seed} epoch {b[2]} {t1:.0f}s', flush=True)
                for nm, r in (('error 0.05', .05), ('error 0.1', .1), ('error 0.2', .2), ('20% market-days missing', R)):
                    Xl, Xh = X - r, X + r; al, ah = attack(net, Xl, Xh, gp)
                    with torch.no_grad():
                        s = f'  {nm:24s} attained prob. width {md(sg(ah) - sg(al)):.4f} |'
                        for n in (1, 4, 16): l, u = net.box(Xl, Xh, gp, n, it=4); s += f' ours n={n} {md(sg(u) - sg(l)):.4f}'
                        viol = max(float((l - al).max()), float((ah - u).max()))
                        for _ in range(20): z = net(Xl + (Xh - Xl) * torch.rand_like(X), gp, 16); viol = max(viol, float((l - z).max()), float((z - u).max()))
                        s += f' ratio(n=16) {md((sg(u) - sg(l)) / (sg(ah) - sg(al)).clamp(min=1e-9)):.2f} worst violation {viol:.1e} |'
                        lm, hm = net.box(Xl, Xh, gp, 1, 'mixed'); s += f' mixed n=1 escapes in {float(((al < lm - 1e-9) | (ah > hm + 1e-9)).double().mean()):.1%} of cases |'
                        for m in ('euler', 'mixed'): s += f' {m}' + ''.join(f' {md(sg(u) - sg(l)):.4f}' for l, u in (net.box(Xl, Xh, gp, n, m) for n in (1, 4, 16)))
                        s += ' | state width at day 30:' + ''.join(f' {m} {q[-1]:.3g}' for m in ('ours', 'euler', 'mixed') for q in [[]] if net.box(Xl, Xh, gp, 16, m, widths=q)); print(s, flush=True)
            AU[fi, v] = float(np.mean([AP(Y[M[:, j], j], np.mean(P, 0)[M[:, j], j]) for j in range(K)])); print(f'fold {fi} {v} AUPRC {AU[fi, v]:.4f}', flush=True)
    print('\nmean AUPRC (GRU on folds 0,2,3 with 3 seeds: 0.3301)', {v: round(float(np.mean([AU[f, v] for f in fs])), 4) for v in vs}); pickle.dump((save, AU), open(out, 'wb'))
