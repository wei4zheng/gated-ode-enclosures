"""Jobs of ltc_warn.py one by one on the CPU, in parallel (2026-12-20).
The first run (ltc_warn.py, GPU) finished the window 2000-2003 and the ordinary training of the window 2008-2010; then the GPU was
taken by another program and the run became about six times slower.  The remaining jobs are run here: the same code path as the main
part of ltc_warn.py for one (window, training, seed), same seeds and settings, CPU instead of GPU.
  run:    ltc_warn_job.py <base> run <fold:variant:seed,...> <workers> [maxepochs]     env KAPPA BS LR as in enclosure2.py, CUDA_VISIBLE_DEVICES=-1
  merge:  ltc_warn_job.py <base> merge      adds the parts to ltc_warn_dev.pkl (the GPU part is kept as ltc_warn_dev_gpu_part.pkl)"""
import os, sys, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def job(a):
    base, fi, v, seed, me = a
    import numpy as np, torch
    torch.set_num_threads(2)
    import enclosure2 as E2
    from nets import K, dev
    from ltc_warn import LTC, sg, md
    assert dev == 'cpu', dev
    D = E2.raw(base + r'/data/panel.npz', 2012, 0); out, log = {}, []
    G, (tr, va, ev) = E2.E.setup(*D, E2.NN.FOLDS[fi]); Xt = D[0][tr.cpu().numpy()]; ft = E2.Feat(Xt.mean((0, 1)), Xt.std((0, 1)) + 1e-6); Y, M = G[1][ev].cpu().numpy(), G[2][ev].cpu().numpy() > 0
    t0 = time.time(); torch.manual_seed(seed); net = LTC(G[0].shape[-1]).to(dev); get, b = E2.fit(net, G, ft, tr, va, seed, E2.KAPPA if v == 'cert' else 0., epochs=me)
    with torch.no_grad(): P = torch.cat([sg(net(*get(q), 4)) for q in ev.split(512)]).cpu().numpy()
    out[fi, v, seed] = ({k: x.cpu() for k, x in net.state_dict().items()}, P); log.append(f'fold {fi} {v} seed {seed} epoch {b[2]} {time.time() - t0:.0f}s AUPRC {E2.ap(P, Y, M):.4f}'); print(log[-1], flush=True)
    net.double(); X, gp = get(ev[torch.linspace(0, len(ev) - 1, 24, device=dev).long()]); X, gp = X.double(), gp.double(); r = ft.r(X); last = torch.zeros_like(r, dtype=torch.bool); last[torch.arange(len(X)), -1, torch.arange(len(X)) % K] = True
    for nm, l, u in [(f'return error {e}', r - e, r + e) for e in (.05, .1, .2)] + [('one market missing today', torch.where(last, -2.5, r), torch.where(last, 2.5, r))]:
        al, ah = E2.attack(net, ft, X, l, u, gp); Xl, Xh = ft.box(X, l, u); aw = sg(ah) - sg(al)
        with torch.no_grad():
            s = f'  {nm:25s} attained {md(aw):.4f} |'; viol = -1e9; rec = {'attained': aw.cpu().numpy()}
            for n in (1, 4, 16): a_, c = net.box(Xl, Xh, gp, n, it=4); w = sg(c) - sg(a_); s += f' ours{n} {md(w):.4f}'; viol = max(viol, float((a_ - al).max()), float((ah - c).max())); rec[f'ours{n}'] = w.cpu().numpy()
            s += f' ratio {md(w / aw.clamp(min=1e-9)):.2f} violation {viol:.1e} |'; rec['ratio'] = (w / aw.clamp(min=1e-9)).cpu().numpy(); rec['viol'] = viol
            for n in (1, 16): a_, c = net.box(Xl, Xh, gp, n, 'sep', it=4); rec[f'sep{n}'] = (sg(c) - sg(a_)).cpu().numpy(); s += f' sep{n} {md(sg(c) - sg(a_)):.4f}'
            s += ' |'
            for n in (1, 4, 16): a_, c = net.box(Xl, Xh, gp, n, 'frozen'); rec[f'esc{n}'] = float(((al < a_ - 1e-9) | (ah > c + 1e-9)).double().mean()); s += f' frozen{n} {md(sg(c) - sg(a_)):.4f} (escapes {rec[f"esc{n}"]:.0%})'
            if nm.startswith('one'): t = last[:, -1]; s += f' | own market {md(w[t]):.4f} (attained {md(aw[t]):.4f})'; rec['own'] = (w[t].cpu().numpy(), aw[t].cpu().numpy())
            out['int', fi, v, seed, nm] = rec; log.append(s)
    pd = base + r'/results/ltc_warn_parts'; os.makedirs(pd, exist_ok=True)
    pickle.dump({'out': out, 'log': log, 'Y': (Y, M), 'settings': (E2.KAPPA, E2.BS, E2.LR, me)}, open(pd + rf'/{fi}_{v}_{seed}.pkl', 'wb')); print(f'saved fold {fi} {v} seed {seed} after {time.time() - t0:.0f}s', flush=True)
    return fi, v, seed


if __name__ == '__main__':
    base, what = sys.argv[1], sys.argv[2]
    if what == 'run':
        from multiprocessing import Pool
        J = [(base, int(f), v, int(s), int(sys.argv[5]) if len(sys.argv) > 5 else 40) for f, v, s in (x.split(':') for x in sys.argv[3].split(','))]
        with Pool(int(sys.argv[4])) as p:
            for r in p.imap_unordered(job, J): print('done', r, flush=True)
    else:
        import numpy as np
        import enclosure2 as E2
        R = base + r'/results'; gp_ = R + r'/ltc_warn_dev_gpu_part.pkl'
        if not os.path.exists(gp_): os.replace(R + r'/ltc_warn_dev.pkl', gp_)
        out = pickle.load(open(gp_, 'rb')); assert not any(k[:2] in ((2, 'cert'), (3, 'plain'), (3, 'cert')) for k in out if isinstance(k[0], int)), 'GPU part already holds these jobs'
        L = ['Jobs run on the CPU by ltc_warn_job.py (window 2008-2010 with interval loss; window 2011-2012, both trainings).  The other jobs are in ltc_warn_dev.txt (GPU run).']
        for fi, v in ((2, 'cert'), (3, 'plain'), (3, 'cert')):
            P = []
            for seed in range(3):
                q = pickle.load(open(R + rf'/ltc_warn_parts/{fi}_{v}_{seed}.pkl', 'rb')); assert q['settings'] == (.3, 256, 2e-3, 60), q['settings']; out.update(q['out']); out['Y', fi] = q['Y']; L += q['log']; P.append(q['out'][fi, v, seed][1])
            L.append(f'fold {fi} {v} ensemble AUPRC {E2.ap(np.mean(P, 0), *out["Y", fi]):.4f}')
        for fi in (0, 2, 3):
            for v in ('plain', 'cert'):
                for seed in range(3): assert (fi, v, seed) in out and sum(k[0] == 'int' and k[1:4] == (fi, v, seed) for k in out) == 4, (fi, v, seed)
        pickle.dump(out, open(R + r'/ltc_warn_dev.pkl', 'wb')); open(R + r'/ltc_warn_dev_cpu.txt', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))
