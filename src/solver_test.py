"""Are trained models stiff enough for the bound-preserving scheme to matter?  Development period only.
args: panel outfile.pkl seeds folds(comma)"""
import sys, os, time, pickle
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nets as NN
from nets import K, T, HOR, dev, Head, graph, loss_fn
L0 = .05


class GDN2(nn.Module):
    """between closes: dH/dt = -lam(H,x)(H-B) + tanh(A_t H W), integrated over the real calendar gap with a chosen solver"""
    def __init__(s, d, h=32, solver='new', sub=1):
        super().__init__(); s.f = nn.Linear(d, h); s.J = nn.Linear(d + h, h); s.lam = nn.Linear(2 * h, h); nn.init.constant_(s.lam.bias, -1.)
        s.W = nn.Linear(h, h, bias=False); s.B = nn.Parameter(torch.zeros(h)); s.sig = nn.Parameter(torch.tensor(1.)); s.hd = Head(h); s.sk = nn.Linear(d, h); s.solver, s.sub = solver, sub

    def coef(s, H, f, A): return L0 + F.softplus(s.lam(torch.cat([torch.tanh(H), torch.tanh(f)], -1))), torch.tanh(A @ s.W(H))
    def E(s, H, l, g, h): e = torch.exp(-l * h); return s.B + (H - s.B) * e + g * (1 - e) / l
    def rhs(s, H, f, A): l, g = s.coef(H, f, A); return -l * (H - s.B) + g

    def flow(s, H, f, A, gap, solver, n):
        h = gap / n
        for _ in range(n):
            if solver == 'ee': H = s.E(H, *s.coef(H, f, A), h)
            elif solver == 'new': l, g = s.coef(H, f, A); a = s.E(H, l, g, h); la, ga = s.coef(a, f, A); H = s.E(H, (l + la) / 2, (g + ga) / 2, h)
            elif solver == 'euler': H = H + h * s.rhs(H, f, A)
            elif solver == 'heun': a = s.rhs(H, f, A); H = H + h / 2 * (a + s.rhs(H + h * a, f, A))
            else: a = s.rhs(H, f, A); b = s.rhs(H + h / 2 * a, f, A); c = s.rhs(H + h / 2 * b, f, A); H = H + h / 6 * (a + 2 * b + 2 * c + s.rhs(H + h * c, f, A))
        return H

    def inject(s, H, x): return H + torch.tanh(s.J(torch.cat([x, H], -1)))

    def forward(s, X, gap, solver=None, sub=None, trace=None, scale=1.):
        H = X.new_zeros(X.shape[0], K, s.B.shape[0]); solver = solver or s.solver; sub = sub or s.sub
        for t in range(X.shape[1]):
            f = s.f(X[:, t]); A = graph(f, s.sig); H = s.inject(H, X[:, t]); g = (gap[:, t + 1] * scale if t + 1 < X.shape[1] else torch.ones_like(gap[:, 0]))[:, None, None]
            if trace is not None and t == X.shape[1] - 2: trace.update(H=H, f=f, A=A, lam=s.coef(H, f, A)[0], g=g)
            H = s.flow(H, f, A, g, solver, sub)
        return s.hd(H + s.sk(X[:, -1]))


def fit(net, G, tr, va, seed, lr=1e-3, epochs=40, pat=6):
    X, Y, M, gap = G; w = torch.arange(-T + 1, 1, device=dev); get = lambda i: (X[i[:, None] + w], gap[i[:, None] + w]); g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2); best = (9e9, None, 0)
    for ep in range(epochs):
        net.train()
        for q in tr[torch.randperm(len(tr), generator=g).to(dev)].split(128): opt.zero_grad(); loss_fn(net(*get(q)), Y[q], M[q], False).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        net.eval()
        with torch.no_grad(): v = loss_fn(torch.cat([net(*get(q)) for q in va.split(1024)]), Y[va], M[va], False).item()
        if v < best[0] - 1e-5: best = (v, {k: x.clone() for k, x in net.state_dict().items()}, ep)
        elif ep - best[2] >= pat: break
    net.load_state_dict(best[1]); net.eval(); return get, best


def setup(Xn, Yn, Mn, gp, yr, fold):
    a, b, c = fold; ix = np.arange(len(yr)); p = HOR + 2; tr = ix[(yr <= a) & (ix >= 520)][:-p]; va = ix[(yr > a) & (yr <= b)][:-p]; ev = ix[(yr > b) & (yr <= c)]; mu, sd = Xn[tr].mean((0, 1)), Xn[tr].std((0, 1)) + 1e-6
    G = (torch.tensor((Xn - mu) / sd, device=dev).clamp(-6, 6), torch.tensor(np.nan_to_num(Yn), device=dev), torch.tensor(Mn, device=dev).float(), torch.tensor(gp, device=dev)); return G, [torch.tensor(q, device=dev) for q in (tr, va, ev)]


if __name__ == '__main__':
    path, out, S, fs = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(q) for q in sys.argv[4].split(',')]; D = NN.data(path, 2012); gp = D[3]; res = {}
    print('calendar gaps (days: share)', {int(k): round(float((gp == k).mean()), 4) for k in np.unique(gp)}, flush=True); cost = {'ee': 1, 'euler': 1, 'new': 2, 'heun': 2, 'rk4': 4}
    for fi in fs:
        G, (tr, va, ev) = setup(*D, NN.FOLDS[fi])
        for seed in range(S):
            t0 = time.time(); torch.manual_seed(seed); net = GDN2(G[0].shape[-1]).to(dev); get, b = fit(net, G, tr, va, seed); X, g = get(ev[:1500:3]); net.double(); X, g = X.double(), g.double(); res[fi, seed] = {k: v.cpu() for k, v in net.state_dict().items()}
            with torch.no_grad():
                tc = {}; net(X, g, trace=tc); l = tc['lam'].flatten(); q = [round(float(torch.quantile(l[:1000000], z)), 2) for z in (.5, .9, .99, 1.)]
                print(f'\nfold {fi} seed {seed} epoch {b[2]} val {b[0]:.4f} {time.time() - t0:.0f}s | decay rate per day: median, 90%, 99%, max = {q}', flush=True)
                for d in (1, 3, 5, 10, 20):
                    gg = torch.full_like(tc['g'], float(d)); a = (tc['H'], tc['f'], tc['A'], gg); R = net.flow(*a, 'rk4', 60 * d); s = f'  gap {d:2d}d max err:'
                    for m in cost:
                        r = []
                        for nfe in (4, 8, 16): e = float((net.flow(*a, m, nfe // cost[m]) - R).abs().max()); r.append(f'{e:.1e}')
                        s += f' {m}[{" ".join(r)}]'
                    print(s)
                P = torch.sigmoid(net(X, g, 'rk4', 60)); s = '  full 30-day window, real gaps, max/mean change in warning probability:'
                for m in cost:
                    for nfe in (4,) if m != 'new' else (2, 4): e = (torch.sigmoid(net(X, g, m, nfe // cost[m])) - P).abs(); s += f' {m}@{nfe} {float(e.max()):.4f}/{float(e.mean()):.5f}'
                print(s, flush=True)
    pickle.dump(res, open(out, 'wb'))
