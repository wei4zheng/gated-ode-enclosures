"""Early-warning experiment. args: panel outfile.pkl lastyear models(comma|ALL) seeds"""
import sys, time, pickle, math, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
N = ['SPX', 'WTI', 'GBP', 'JPY', 'CHF', 'CAD', 'UST2', 'UST10']; K = len(N); T = 30; HOR = 5
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
FOLDS = [(2010, 2012, 2016), (2014, 2016, 2019), (2017, 2019, 2022), (2020, 2022, 2026)] if os.environ.get('SPLIT') == 'test' else [(1997, 1999, 2003), (2001, 2003, 2007), (2005, 2007, 2010), (2008, 2010, 2012)]       # train<=, val<=, eval<=


def ew(x, lam):
    o = np.empty(len(x)); o[0] = x[:250].mean()
    for t in range(1, len(x)): o[t] = lam * o[t - 1] + (1 - lam) * x[t]
    return o


def data(path, last):
    z = np.load(path); cal = z['SPX_d']; cal = cal[z['SPX_y'] <= last]; yr = z['SPX_y'][z['SPX_y'] <= last]; n = len(cal)
    vix = np.log(z['SPX_vix'][:n]); X = np.zeros((n, K, 10), np.float32); Y = np.full((n, K), np.nan, np.float32); M = np.zeros((n, K), bool)
    for j, m in enumerate(N):
        r, d = z[m + '_r'], z[m + '_d']; ok = d <= cal[-1]; r, d = r[ok], d[ok]; s2 = [ew(r * r, l) for l in (.8, .94, .985)]
        thr = np.full(len(r), np.nan)
        for t in range(500, len(r)): thr[t] = np.quantile(r[t - 499:t + 1], .025)            # uses returns up to and including t
        s = np.sqrt(s2[1]); sl = np.r_[s[0], s[:-1]]; dn = ew(np.where(r < 0, r * r, 0), .94) / s2[1]; c = np.cumsum(r)
        dd = np.array([c[t] - c[max(0, t - 60):t + 1].max() for t in range(len(r))]) / (s * 7)
        f = np.column_stack([np.clip(r / sl, -8, 8), np.log(s2[0] / s2[1]), np.log(s2[1] / s2[2]), dn, np.clip(dd, -6, 0), np.clip(-np.nan_to_num(thr, nan=-2 * s.mean()) / s, 0, 8)])
        i = np.searchsorted(d, cal, side='right') - 1; good = (i >= 500) & (cal - d[np.maximum(i, 0)] <= 5); i = np.maximum(i, 0)
        X[:, j, :6] = f[i]; first = 1 if m == 'SPX' else 2
        for a in np.where(good)[0]:
            b = i[a] + first
            if b + HOR <= len(r): Y[a, j] = float((r[b:b + HOR] < thr[i[a]]).any()); M[a, j] = True
    X[:, :, 6] = (vix - 3)[:, None]; X[:, :, 7] = (vix - np.r_[vix[:5], vix[:-5]])[:, None]; X[:, :, 8] = (np.r_[1, np.diff(cal)] - 1.4)[:, None] / 2
    X[:, :, 9] = X[:, :, 0].clip(max=0).mean(1, keepdims=True)                             # common loss-side shock
    gap = np.r_[1, np.diff(cal)].astype(np.float32)
    return X, Y, M, gap, yr


class Head(nn.Module):
    def __init__(s, h): super().__init__(); s.e = nn.Embedding(K, 8); s.f = nn.Sequential(nn.Dropout(.2), nn.Linear(h + 8, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, H): return s.f(torch.cat([H, s.e.weight.expand(H.shape[0], K, 8)], -1)).squeeze(-1)


def graph(f, logsig):
    """Eq. (1)-(2) of the paper: Gaussian kernel, then row softmax of S S^T / sqrt(d)"""
    S = torch.exp(-torch.cdist(f, f) ** 2 / (2 * torch.exp(2 * logsig))); return torch.softmax(S @ S.transpose(1, 2) / math.sqrt(f.shape[-1]), -1)


class ECNODE(nn.Module):
    """as printed: window features per node -> x3 expansion -> dH/dt = ReLU(A H W) on [0,1] -> projection -> MLP.  kind: relu | diss | lin"""
    def __init__(s, d, h=128, kind='relu', steps=8):
        super().__init__(); s.kind, s.steps = kind, steps; s.inp = nn.Linear(d * T, h); s.ex = nn.Linear(h, 3 * h); s.W = nn.Linear(3 * h, 3 * h, bias=False)
        nn.init.normal_(s.W.weight, std=1 / math.sqrt(3 * h) * .5); s.cp = nn.Linear(3 * h, h); s.sig = nn.Parameter(torch.tensor(1.0)); s.hd = Head(h)
        s.lam = nn.Linear(3 * h, 3 * h); s.B = nn.Parameter(torch.zeros(3 * h))
    def forward(s, X, gap):
        f = s.inp(X.transpose(1, 2).flatten(2)); A = graph(f, s.sig); H = s.ex(f); dt = 1 / s.steps
        for _ in range(s.steps):
            if s.kind == 'diss':
                g = F.softplus(s.lam(H)) + .05; e = torch.exp(-g * dt); H = s.B + (H - s.B) * e + torch.tanh(A @ s.W(H)) * (1 - e) / g
            else:
                fn = (lambda Z: torch.relu(A @ s.W(Z))) if s.kind == 'relu' else (lambda Z: torch.tanh(A @ s.W(Z))) if s.kind == 'tanh' else (lambda Z: A @ Z - Z + s.W(Z))
                a = fn(H); b = fn(H + dt / 2 * a); c = fn(H + dt / 2 * b); e = fn(H + dt * c); H = H + dt / 6 * (a + 2 * b + 2 * c + e)
        return s.hd(s.cp(H))


class GDN(nn.Module):
    """graph dissipative network: dH/dt = -lam(H,x)(H-B) + tanh(A H W) between closes, gated injection of the daily news"""
    def __init__(s, d, h=32, use_graph=True, const=False):
        super().__init__(); s.ug, s.const = use_graph, const; s.f = nn.Linear(d, h); s.J = nn.Linear(d + h, h); s.lam = nn.Linear(2 * h, h); s.l0 = nn.Parameter(torch.zeros(h) - 1)
        s.W = nn.Linear(h, h, bias=False); s.B = nn.Parameter(torch.zeros(h)); s.sig = nn.Parameter(torch.tensor(1.0)); s.hd = Head(h); s.sk = nn.Linear(d, h); nn.init.constant_(s.lam.bias, -1.)
    def forward(s, X, gap):
        H = X.new_zeros(X.shape[0], K, s.B.shape[0])
        for t in range(X.shape[1]):
            f = s.f(X[:, t]); H = H + torch.tanh(s.J(torch.cat([X[:, t], H], -1)))                          # bounded injection
            A = graph(f, s.sig) if s.ug else torch.eye(K, device=X.device).expand(X.shape[0], K, K)
            g = .05 + F.softplus(s.l0.expand_as(H) if s.const else s.lam(torch.cat([torch.tanh(H), torch.tanh(f)], -1)))
            e = torch.exp(-g * (gap[:, t + 1] if t + 1 < X.shape[1] else torch.ones_like(gap[:, 0]))[:, None, None])  # exact decay over the calendar gap
            H = s.B + (H - s.B) * e + torch.tanh(A @ s.W(H)) * (1 - e) / g
        return s.hd(H + s.sk(X[:, -1]))


class Seq(nn.Module):
    """shared over markets; input = own features + mean features of the other markets"""
    def __init__(s, d, kind, h=32):
        super().__init__(); s.kind = kind; d2 = 2 * d
        if kind in ('gru', 'lstm'): s.r = (nn.GRU if kind == 'gru' else nn.LSTM)(d2, h, batch_first=True)
        elif kind == 'tcn': s.c = nn.ModuleList([nn.Conv1d(d2 if i == 0 else h, h, 3, dilation=2 ** i) for i in range(4)])
        else: s.i = nn.Linear(d2, h); s.p = nn.Parameter(torch.randn(T, h) * .02); s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 64, .1, batch_first=True), 2)
        s.hd = Head(h); s.sk = nn.Linear(d, h)
    def forward(s, X, gap):
        o = (X.sum(2, keepdim=True) - X) / (K - 1); Z = torch.cat([X, o], -1).transpose(1, 2).flatten(0, 1)
        if s.kind in ('gru', 'lstm'): h = s.r(Z)[0][:, -1]
        elif s.kind == 'tcn':
            h = Z.transpose(1, 2)
            for i, c in enumerate(s.c): h = torch.relu(c(F.pad(h, (2 ** (i + 1), 0))))
            h = h[:, :, -1]
        else: h = s.t(s.i(Z) + s.p)[:, -1]
        return s.hd(h.view(X.shape[0], K, -1) + s.sk(X[:, -1]))


MK = {'ECNODE': lambda d: ECNODE(d), 'ECNODE-B': lambda d: ECNODE(d), 'Swap': lambda d: ECNODE(d, kind='diss'), 'Tanh': lambda d: ECNODE(d, kind='tanh'), 'STGODE': lambda d: ECNODE(d, kind='lin'),
      'GDN': lambda d: GDN(d), 'GDN-nograph': lambda d: GDN(d, use_graph=False), 'GDN-const': lambda d: GDN(d, const=True),
      'GRU': lambda d: Seq(d, 'gru'), 'LSTM': lambda d: Seq(d, 'lstm'), 'TCN': lambda d: Seq(d, 'tcn'), 'Transformer': lambda d: Seq(d, 'tr')}


def loss_fn(o, y, m, focal):
    l = F.binary_cross_entropy_with_logits(o, y, reduction='none')
    if focal: l = l * (1 - torch.exp(-l)) ** 2
    return (l * m).sum() / m.sum()


def train(name, G, tr, va, ev, seed, d):
    torch.manual_seed(seed); net = MK[name](d).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); X, Y, M, gap = G; focal = name == 'ECNODE'
    w = torch.arange(-T + 1, 1, device=dev); get = lambda i: (X[i[:, None] + w], gap[i[:, None] + w]); best = (9e9, None, 0); g = torch.Generator().manual_seed(seed)

    def pred(i):
        net.eval()
        with torch.no_grad(): return torch.cat([net(*get(q)) for q in i.split(1024)])
    for ep in range(40):
        net.train()
        for q in tr[torch.randperm(len(tr), generator=g).to(dev)].split(128):
            opt.zero_grad(); loss_fn(net(*get(q)), Y[q], M[q], focal).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        v = loss_fn(pred(va), Y[va], M[va], focal).item()
        if v < best[0] - 1e-5: best = (v, {k: x.clone() for k, x in net.state_dict().items()}, ep)
        elif ep - best[2] >= 6: break
    net.load_state_dict(best[1]); return pred(va).cpu().numpy(), pred(ev).cpu().numpy(), best[2]


if __name__ == '__main__':
    path, out, last, ms, S = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]); ms = list(MK) if ms == 'ALL' else ms.split(',')
    Xn, Yn, Mn, gp, yr = data(path, last); first = 520; print('days', len(yr), 'event rate by market', dict(zip(N, np.round(np.nanmean(Yn, 0), 3))), flush=True); res = {'Y': Yn, 'M': Mn, 'yr': yr, 'P': {}}
    for fi, (a, b, c) in enumerate(FOLDS):
        ix = np.arange(len(yr)); purge = HOR + 2
        tr = ix[(yr <= a) & (ix >= first)][:-purge]; va = ix[(yr > a) & (yr <= b)][:-purge]; ev = ix[(yr > b) & (yr <= c)]
        mu, sd = Xn[tr].mean((0, 1)), Xn[tr].std((0, 1)) + 1e-6; X = torch.tensor((Xn - mu) / sd, device=dev).clamp(-6, 6)
        G = (X, torch.tensor(np.nan_to_num(Yn), device=dev), torch.tensor(Mn, device=dev).float(), torch.tensor(gp, device=dev)); tt = [torch.tensor(q, device=dev) for q in (tr, va, ev)]
        for m in ms:
            t0 = time.time(); R = [train(m, G, *tt, s, X.shape[-1]) for s in range(S)]; res['P'][m, fi] = (va, ev, np.stack([r[0] for r in R]), np.stack([r[1] for r in R]))
            print(fi, m, f'{time.time() - t0:.0f}s', 'epochs', [r[2] for r in R], flush=True)
    res['X'] = Xn; pickle.dump(res, open(out, 'wb'))
