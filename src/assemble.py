import os, sys, re, pickle
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R_ = os.path.join(H, '..', 'results'); sys.path.insert(0, os.path.join(H, '..', 'src')); PARTIAL = 'partial' in sys.argv
o = pickle.load(open(os.path.join(R_, 'final_r2.pkl'), 'rb')); tot = o['tot']; rd = lambda n: open(os.path.join(R_, n + '.txt'), encoding='utf-8-sig').read(); fl = float
# Table 6 uses the logistic regression recomputed after the test (checks/logit_fix.py); the archived values must match its 'original' entries.
import json; LF_ = json.load(open(os.path.join(H, '..', 'checks', 'logit_fix.json'), encoding='utf-8'))
for f_ in range(4): assert np.allclose(o['score', f_]['Logit'], LF_['original']['logit'][f_], atol=1e-9, rtol=0); o['score', f_]['Logit'] = tuple(LF_['fixed']['logit'][f_])

# ---------------- Tables 4 and 6: final test, second run (variables T4 and T5)
def row2(m, k, label):
    v = np.array(tot[m, k]); q = np.median(v, 0); assert len(v) == 12 and v[:, 0].max() < 0; r = f'{q[5]:.2f}' if q[5] < 3 else f'{q[5]:.1f}'
    return f'| {label} | 0 | {q[1]:.3f} | ' + ' / '.join(f'{c:.3f}' for c in q[2:5]) + f' | {r} | ' + ' / '.join(f'{100 * c:.0f}%' for c in v[:, 6:].mean(0)) + ' |'


SC = [('return error 0.05', 'Return error 0.05'), ('return error 0.1', 'Return error 0.1'), ('return error 0.2', 'Return error 0.2'), ('5% past returns missing', '5% of past returns missing'), ('one market missing today', 'Own return missing today')]
T4 = ['| Uncertainty | Violations | Attained width | Interval width (1 / 4 / 16 steps) | Ratio | Missed by embedding (1 / 4 / 16 steps) |', '| *Interval training* | | | | | |'] + [row2('cert', k, n) for k, n in SC]
for m, n in (('plain2', '*Ordinary training, matched settings*'), ('plain', '*Ordinary training, default settings*')): T4 += [f'| {n} | | | | | |'] + [row2(m, k, lab) for k, lab in (SC[1], SC[4])]
NM = [('Logit', 'Logistic regression with VIX'), ('GRU', 'GRU'), ('LSTM', 'LSTM'), ('plain', 'Proposed, ordinary training (default settings)'), ('plain2', 'Proposed, ordinary training (matched settings)'), ('cert', 'Proposed, interval training'), ('cert shuffled', 'Proposed, interval training, history permuted')]
T5 = ['| Model | 2013–2016 | 2017–2019 | 2020–2022 | 2023–2026 | Mean | Log loss |']
for k, n in NM: a = [o['score', f][k] for f in range(4)]; T5.append(f'| {n} | ' + ' | '.join(f'{x[0]:.3f}' for x in a) + f' | {np.mean([x[0] for x in a]):.3f} | {np.mean([x[1] for x in a]):.3f} |')

# ---------------- Table 2: random liquid time-constant networks
def rows(name, key):
    R = {}
    for l in rd(name).splitlines():
        m = re.match(key + r'=(\S+) r0=(\S+) e=\S+ gap=(\S+): (.*)', l.strip())
        if not m: continue
        d = {}
        for part in m[4].split(' | '): p = part.split(); d[p[0]] = (fl(p[1]), fl(p[2])) if len(p) == 3 else fl(p[1])
        R[fl(m[1]), fl(m[2]), fl(m[3])] = d
    return R


Dm4, Sy4 = rows('ltc_checks_A', 'scale'), rows('ltc_table', 'wmax'); Dm, Sy = rows('ltc_exact_A', 'scale'), rows('ltc_exact_table', 'wmax'); GAPS = (.1, 1., 3., 7.)
assert len(Dm) == len(Sy) == len(Dm4) == len(Sy4) == 16, (len(Dm), len(Sy), len(Dm4), len(Sy4))
for R4, R6 in ((Dm4, Dm), (Sy4, Sy)):                                                                    # the full-precision run reproduces the first run
    for k_ in R4:
        for m_ in R4[k_]:
            a_, b_ = ((R4[k_][m_],), (R6[k_][m_],)) if m_ == 'spread' else (R4[k_][m_], R6[k_][m_]); assert all(abs(x_ - y_) < 5.1e-5 for x_, y_ in zip(a_, b_)), (k_, m_, a_, b_)
from decimal import Decimal, ROUND_HALF_UP
fw = lambda x: f'{x:.2f}' if x >= .995 else f'{x:.3f}' if x >= .0995 else f'{x:.4f}'
def pc(x):
    if x == 0: return '0'
    p = Decimal(repr(round(100 * x, 6)))
    return '<0.1%' if p < Decimal('0.05') else f"{p.quantize(Decimal('0.1') if p < Decimal('0.95') else Decimal('1'), rounding=ROUND_HALF_UP)}%"


T2 = ['| Gap | Algorithm 1, one step | Algorithm 1, four steps | Separable bound (7) | Inequalities, resolved | Frozen ranges, one step: missed | Spread |']
for R, key, nm in ((Dm, 1., '*Differential form,* $s=1$'), (Dm, 3., '*Differential form,* $s=3$'), (Sy, 1., '*Synaptic form,* $w_{\\max}=1$'), (Sy, 3., '*Synaptic form,* $w_{\\max}=3$')):
    T2.append(f'| {nm} | | | | | | |')
    for g in (.1, 1., 7.): r = R[key, .05, g]; assert max(r[k][0] for k in ('flow1', 'flow4', 'sep1', 'emb')) == 0; T2.append(f'| {g:g} | ' + ' | '.join(fw(r[k][1]) for k in ('flow1', 'flow4', 'sep1', 'emb')) + f' | {pc(r["frozen"][0])} | {fw(r["spread"])} |')
for R in (Dm, Sy):
    for r in R.values(): assert max(r[k][0] for k in ('flow1', 'flow4', 'sep1')) == 0                    # no solution left a box of Algorithm 1, for either bound
embmiss = max(r['emb'][0] for R in (Dm, Sy) for r in R.values()); nemb = sum(r['emb'][0] > 0 for R in (Dm, Sy) for r in R.values()); NUMW = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}


def st(R, r0, num, den, keys=(1., 3.)):
    v = [(R[k, r0, g][num][1] if num != 'spread' else R[k, r0, g][num]) / (R[k, r0, g][den][1] if den != 'spread' else R[k, r0, g][den]) for k in keys for g in GAPS]; return min(v), max(v)


mx = lambda R, r0: max(R[k, r0, g]['frozen'][0] for k in (1., 3.) for g in GAPS)
rg = lambda t, d=1: f'{t[0]:.{d}f} to {t[1]:.{d}f}'; rgi = lambda t: f'{t[0]:.0f} to {t[1]:.0f}'
a1, a4, asep = st(Dm, .05, 'flow1', 'emb'), st(Dm, .05, 'flow4', 'emb'), st(Dm, .05, 'sep1', 'flow1'); s1, s4, ssep, sbox = st(Sy, .05, 'flow1', 'emb'), st(Sy, .05, 'flow4', 'emb'), st(Sy, .05, 'sep1', 'flow1'), st(Sy, .05, 'emb', 'spread'); dbox = st(Dm, .05, 'emb', 'spread')
b1, b4, t1, t4 = st(Dm, .01, 'flow1', 'emb'), st(Dm, .01, 'flow4', 'emb'), st(Sy, .01, 'flow1', 'emb'), st(Sy, .01, 'flow4', 'emb')
ne = re.findall(r'q=(\S+) gap (\S+): (.*)', rd('network_exact')); assert len(ne) == 15, len(ne)
for q_, g_, rest in ne:
    c_ = {p_.split()[0]: int(p_.split()[1]) for p_ in rest.split(' | ')}; assert c_['first'] == c_['second'] == c_['fine'] == 0, (q_, g_, c_)

# small steps (Proposition 3) and the recursion of Theorem 2
B = rd('ltc_checks_BC'); nn = (1, 2, 4, 8, 16, 32, 64)
dist = {nm: [fl(re.search(rf'{nm} r0=0.05 e=0.05 n=\s*{q}: distance (\S+)', B)[1]) for q in nn] for nm in ('differential form scale 1', 'synaptic form')}
assert all(fl(x) < 0 for x in re.findall(r'not contained by (\S+)', B)) and len(re.findall(r'not contained by', B)) == 28
dd, ds = dist['differential form scale 1'], dist['synaptic form']; rat = [dd[i] / dd[i + 1] for i in range(6)]
C = rd('ltc_checks_C'); m = re.search(r'q0 between (\S+) and (\S+); networks with q0 < 1: (\d+) of (\d+); largest excess over the recursion (\S+)', C); assert m and m[3] == m[4] == '40' and fl(m[5]) < 0
from gated import DiffLTC
q0 = {s: [float(((np.abs(n_.A) + .05) * np.abs(n_.W).sum(0) / 4).max() / .2) for n_ in (DiffLTC(16, 4, np.random.default_rng(seed), s) for seed in range(6))] for s in (1., 3.)}

# ---------------- Table 5: trained liquid time-constant networks (development markets)
import enclosure2 as E2
q = pickle.load(open(os.path.join(R_, 'ltc_warn_dev.pkl'), 'rb')); md = lambda z: float(np.median(z)); FO = (0, 2, 3); nm1 = 'return error 0.1'; L = {}
for v in ('plain', 'cert'):
    rec = [q['int', f, v, s, nm1] for f in FO for s in range(3) if ('int', f, v, s, nm1) in q]; assert PARTIAL or len(rec) == 9, (v, len(rec)); assert max(r['viol'] for r in rec) < 0
    ap = [E2.ap(np.mean([q[f, v, s][1] for s in range(3)], 0), *q['Y', f]) for f in FO if (f, v, 2) in q]
    own = [q['int', f, v, s, 'one market missing today']['own'] for f in FO for s in range(3) if ('int', f, v, s, 'one market missing today') in q]
    esc = max(max(q[k][e] for e in ('esc1', 'esc4', 'esc16')) for k in q if k[0] == 'int' and k[2] == v and k[4].startswith('return'))
    L[v] = dict(n=len(rec), ap=float(np.mean(ap)), aps=ap, att=md([md(r['attained']) for r in rec]), w=[md([md(r[f'ours{n}']) for r in rec]) for n in (1, 4, 16)], ratio=md([md(r['ratio']) for r in rec]), rr=(min(md(r['ratio']) for r in rec), max(md(r['ratio']) for r in rec)), sep=md([md(r['sep16']) for r in rec]),
                own=(md([md(a) for a, b in own]), md([md(b) for a, b in own])), esc=esc, viol=max(max(q[k]['viol'] for k in q if k[0] == 'int' and k[2] == v), -9))
    assert L[v]['viol'] < 0
P, Cc = L['plain'], L['cert']
sdv = lambda v: max(max(a) - min(a) for a in ([E2.ap(q[f, v, s][1], *q['Y', f]) for s in range(3)] for f in FO if (f, v, 2) in q))   # largest difference between the seeds of a window
nlow = sum(c < p_ for p_, c in zip(P['aps'], Cc['aps'])); assert PARTIAL or (nlow == 2 and len(P['aps']) == 3 and sdv('cert') > 2 * sdv('plain')), (P['aps'], Cc['aps'], sdv('plain'), sdv('cert'))
APW = ""
from review_numbers import make
N_ = make(L, APW, rg, rgi, fw)

# Table 1 was transcribed from the rounded graph summary.
T1 = ['| q0 | Gap | First | Second | Resolved | Exp. Euler | Euler missed | RK4 missed |']
for q, gap, values in re.findall(r'q=(\S+) gap (\S+): (.*)', rd('network_table')):
    if float(q)==3 and float(gap) not in (1,7):
        continue
    row = {key:(float(rate),float(width)) for key,rate,width in
           re.findall(r'(\w+) ([\d.]+)% / ([\d.]+)', values)}
    widths = [format(Decimal(str(row[k][1])), '.2f' if float(q)==3 else '.3f')
              for k in ('first','second','fine','expEuler')]
    rates = [format(row[k][0], '.1g' if row[k][0] < 1 and float(q)!=3 else '.2g')+'%' if row[k][0] else '0' for k in ('expEuler','RK4')]
    T1.append('| '+' | '.join([f"{float(q):g}",gap]+widths+rates)+' |')
assert len(T1)==13
for i, rows_ in enumerate((T1,T2,N_['TABLE4'].splitlines(),T4,N_['T3'],T5),1):
    print(f'\nTable {i}', *rows_, sep='\n')
