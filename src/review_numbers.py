import os, json, glob
from statistics import median as med
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); E1, E2 = os.path.join(BASE, 'benchmarks'), os.path.join(BASE, 'trained')
js = lambda *p: json.load(open(os.path.join(*p), encoding='utf-8-sig')); lines = lambda p: [json.loads(x) for x in open(p, encoding='utf-8-sig') if x.strip()]


def make(L, APW, rg, rgi, fw):
    out = {}
    # ---------------- trained liquid networks, 120 days
    P = {}
    for f in glob.glob(os.path.join(E2, 'part*_*.json')) + glob.glob(os.path.join(E2, 'supplement', 'part*_*.json')): r = js(f); k = (tuple(r['key']), r['error']); assert k not in P, k; P[k] = r
    keys = sorted({k[0] for k in P}); assert len(keys) == 18 and all(sum(k[1] == v for k in keys) == 9 for v in ('plain', 'cert')); ERR = (.1, .05, .2, 0)
    assert all((k, e) in P for k in keys for e in ERR), [(k, e) for k in keys for e in ERR if (k, e) not in P]
    assert sum(v for r in P.values() for k, v in r.items() if k.startswith('out')) == 0 and all(r['points'] == (960 if r['error'] else 120) for r in P.values())
    g = lambda v, e, q: [P[k, e][q] for k in keys if k[1] == v]; m = lambda v, e, q: med(g(v, e, q)); d96 = max(r['delta96'] for r in P.values()); assert d96 < 5e-6
    same = {v: sum(g(v, .1, 'stable')) / 9 for v in ('plain', 'cert')}
    out['T3'] = ['| Training | Average precision | Attained width | Interval width (1 / 4 / 16 steps) | Ratio | Same decision | Violations |'] + [
        f"| {nm} | {L[v]['ap']:.3f} | {m(v, .1, 'attained'):.4f} | " + ' / '.join(f"{m(v, .1, f'ours{n}'):.4f}" for n in (1, 4, 16)) + f" | {m(v, .1, 'ratio16'):.2f} | {100 * same[v]:.0f}% | 0 |" for v, nm in (('plain', 'Ordinary'), ('cert', 'Interval loss'))]
    X = [js(f) for f in glob.glob(os.path.join(E2, 'extra*.json'))]; q0 = [x['q0'] for x in X]; assert len(X) == 18 and all(abs(x['q0'] - x['tight']) < 1e-9 for x in X)
    mean, fail, tr = [x['mean'] for x in X], sum(x['fail'] for x in X), sum(x['trials'] for x in X); rr = lambda v: (min(g(v, .1, 'ratio16')), max(g(v, .1, 'ratio16')))
    gain = {e: max(m(v, e, 'attained') / m(v, e, 'old') - 1 for v in ('plain', 'cert')) for e in ERR}; assert max(gain[e] for e in (.1, .05, .2)) < .015, gain
    pg = lambda x: f'{100 * x:.0f}%' if x >= .02 else f'{100 * x:.1f}%'; gm = [m(v, 0, 'attained') / m(v, 0, 'old') - 1 for v in ('cert', 'plain')]
    # ---------------- size of the network and number of passes
    R5 = js(E2, 'r5.json')['summary']; T = {(*s['setting'], s['steps'], s['N']): s for s in R5 if not (s['setting'][0] == 16 and s['setting'][1] == 'scaled')}; st = sorted({k[:4] for k in T}, key=str); assert len(st) == 32 and all(s['seeds'] == 4 for s in T.values())
    assert all((s['max_share'] or 0) == 0 for s in T.values()); ver = sum(T[s + (4, 6)]['verified'] == 4 for s in st)
    w = lambda s, k, n: T[s + (k, n)]['width']; ex = lambda n, k: max(w(s, k, n) / w(s, k, 10) - 1 for s in st); r46 = lambda s: T[s + (4, 6)]['ratio']
    d1 = [[r46((n, 'diff', 1, h)) for h in (1, 7)] for n in (16, 64, 256)]; full = [s for s in st if w(s, 4, 6) / w(s, 4, 0) > .9]; big = [s for s in st if s[0] == 256 and not (s[1] == 'diff' and s[2] == 1)]
    assert all(w(s, 4, 6) / w(s, 4, 0) > .85 for s in big) and max(r46(s) for s in big) < 1.01, [(s, w(s, 4, 6) / w(s, 4, 0), r46(s)) for s in big]; lo = min(w(s, 4, 6) / w(s, 4, 0) for s in big)
    # ---------------- guess and verify
    J = js(E1, 'r1.json'); A3 = js(E1, 'supplement', 'a3_steps.json'); S = list(A3); assert len(S) == 31 and max(v['outside'] for v in J.values()) == 0 and all(v['miss_1'] == v['miss_4'] == 0 for v in A3.values())
    q = lambda s, k: J[f'{s}|{k}']; assert all(abs(A3[s]['A3_1'] - q(s, 'A3')['width']) < 1e-12 for s in S) and all(q(s, v)['fail'] == 0 for s in S for v in ('V10_0', 'V1_0')) and sum(q(s, 'V10_0')['halves_total'] for s in S) == 0
    hv = sum(q(s, 'V1_0')['halves_total'] for s in S); r10 = [q(s, 'V10_0')['width'] / A3[s]['A3_1'] for s in S]; e10 = [q(s, 'V10_0')['evals_mean'] for s in S]; x10 = max(q(s, 'V10_0')['evals_max'] for s in S); x1 = max(q(s, 'V1_0')['evals_max'] for s in S)
    mt = {n: [q(s, f'V10_{n}')['width'] / q(s, f'A{n}')['width'] for s in S if q(s, f'V10_{n}')['matched'] == 6] for n in (2, 3, 4)}; assert all(min(v) >= 1 for v in mt.values())
    r1 = {s: q(s, 'V1_0')['width'] / q(s, 'A6')['width'] for s in S}; nar = [s for s in S if r1[s] < 1]; oth = [s for s in S if r1[s] >= 1]; assert len(nar) == 5 and all(A3[s]['A3_4'] < q(s, 'V1_0')['width'] for s in nar) and min(q(s, 'V1_0')['evals_mean'] for s in nar) > 12
    en, eo = [q(s, 'V1_0')['evals_mean'] for s in nar], [q(s, 'V1_0')['evals_mean'] for s in oth]; b10, b1 = max(q(s, 'V10_0')['batch_ratio'] for s in S), max(q(s, 'V1_0')['batch_ratio'] for s in S)
    num = lambda x: f'{x:.1f}' if x < 10 else f'{x:.0f}'; cell = lambda v: f"{fw(v['width'])} ({num(v['evals_mean'])}; {v['evals_max']})"
    nm = {'G|0.5': 'Graph, $q_0=0.5$', 'G|0.95': 'Graph, $q_0=0.95$', 'D|1': 'Differential form, $s=1$', 'D|3': 'Differential form, $s=3$', 'S|1': 'Synaptic form, $w_{\\max}=1$'}
    out['TABLE4'] = '\n'.join(['| Network | Gap | Algorithm 1, one step | Algorithm 1, four steps | Verified, 10% | Verified, 1% |'] + [f"| {nm[n]} | {h} | {fw(A3[f'{n}|{h}']['A3_1'])} | {fw(A3[f'{n}|{h}']['A3_4'])} | {cell(q(f'{n}|{h}', 'V10_0'))} | {cell(q(f'{n}|{h}', 'V1_0'))} |" for n in ('G|0.5', 'G|0.95', 'D|1', 'D|3', 'S|1') for h in (1, 7)])
    tay = js(E1, 'supplement', 'taylor_fixed.json'); assert all(v['T_1'] is None for v in tay.values()); none256 = [s for s, v in tay.items() if v['T_256'] is None]; assert len(tay) == 10 and len(none256) == 4
    ok = [s for s in tay if s not in none256]; assert all(tay[s]['T_256'] > tay[s]['A3_16'] for s in ok); t95 = tay['G|0.95|1']
    # rounding
    R3 = lines(os.path.join(E1, 'r3.txt')); mp_, ow = [r for r in R3 if r[0] == 'mp'], [v for r in R3 if r[0] == 'outward' for v in r[2]]; assert len(mp_) == 12 and len(ow) == 930 and sum(v[2] for v in ow) == 0 and max(v[3] for v in ow) <= 0
    e3 = max(z[0] for r in mp_ for z in r[2]); w3 = max(v[1] for v in ow); c3 = sum(v[5] for v in ow) / sum(v[4] for v in ow); sci = lambda x: f"{x:.1e}".split('e'); sc = lambda x: f"{float(sci(x)[0]):.1f}\\cdot10^{{{int(sci(x)[1])}}}"
    # timing, medians in ms
    C = {(r[1], r[2]): {k: v[1] for k, v in r[3].items()} for r in lines(os.path.join(E1, 'r2.txt')) if r[0] == 'summary'}; assert len(C) == 15
    ms = lambda x: f'{x:.0f}' if x >= 10 else f'{x:.1f}' if x >= 1 else f'{x:.2f}'; rt = lambda k, n: C[k, n]['A3'] / C[k, n]['RK4']; va, eq, se = [c['V'] / c['A3'] for c in C.values()], [c['eq19'] / c['A3'] for c in C.values()], [c['second'] / c['A6'] for k, c in C.items() if k[0] == 'G']
    return out
