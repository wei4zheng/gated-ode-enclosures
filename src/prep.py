"""Build the long panel. args: rawdir outfile.npz"""
import sys, os, csv, zipfile, datetime as dt
import numpy as np, xlrd
import xml.etree.ElementTree as etree

raw, out = sys.argv[1], sys.argv[2]
D = dt.date


def eia(fn):
    b = xlrd.open_workbook(os.path.join(raw, fn)); s = b.sheet_by_name('Data 1'); r = {}
    for i in range(s.nrows):
        a, v = s.cell(i, 0), s.cell(i, 1)
        if a.ctype in (2, 3) and v.ctype == 2 and a.value > 10000:
            r[dt.datetime(*xlrd.xldate_as_tuple(a.value, b.datemode)).date()] = v.value
    return r


def frb(fn, want):
    z = zipfile.ZipFile(os.path.join(raw, fn))
    name = [n for n in z.namelist() if n.lower().endswith('_data.xml')][0]
    res = {}
    for _, e in etree.iterparse(z.open(name), events=('end',)):
        if e.tag.rsplit('}', 1)[-1] == 'Series':
            sid = e.get('SERIES_NAME')
            if sid in want:
                d = {}
                for o in e.iter():
                    if o.tag.rsplit('}', 1)[-1] == 'Obs':
                        v = float(o.get('OBS_VALUE'))
                        if o.get('OBS_STATUS') == 'A' and v != -9999:
                            d[D.fromisoformat(o.get('TIME_PERIOD'))] = v
                res[want[sid]] = d
            e.clear()
    return res


def cboe(fn, col):
    return {dt.datetime.strptime(r['DATE'], '%m/%d/%Y').date(): float(r[col])
            for r in csv.DictReader(open(os.path.join(raw, fn), encoding='utf-8-sig'))}


def logret(s, sign=1):
    k = sorted(s); return {b: sign * 100 * np.log(s[b] / s[a]) for a, b in zip(k, k[1:])}


def bondret(y, n):
    """par bond with maturity n years: carry minus modified duration times yield change (+ convexity ignored)"""
    k = sorted(y); r = {}
    for a, b in zip(k, k[1:]):
        c = max(y[a], 0.01) / 100
        dur = (1 - (1 + c / 2) ** (-2 * n)) / c
        r[b] = y[a] * (b - a).days / 365 - dur * (y[b] - y[a])
    return r


fx = frb('FRB_H10.zip', {'RXI$US_N.B.UK': 'GBP', 'RXI_N.B.JA': 'JPY', 'RXI_N.B.CA': 'CAD', 'RXI_N.B.SZ': 'CHF'})
ust = frb('FRB_H15.zip', {'RIFLGFCY02_N.B': 'U2', 'RIFLGFCY10_N.B': 'U10'})
ser = {'SPX': (logret(cboe('CBOE_SPX.csv', 'SPX')), 16.0),
       'WTI': (logret(eia('EIA_RCLC2d.xls')), 14.5),
       'GBP': (logret(fx['GBP']), 12.0), 'JPY': (logret(fx['JPY'], -1), 12.0),
       'CHF': (logret(fx['CHF'], -1), 12.0), 'CAD': (logret(fx['CAD'], -1), 12.0),
       'UST2': (bondret(ust['U2'], 2), 15.5), 'UST10': (bondret(ust['U10'], 10), 15.5)}
vix = cboe('CBOE_VIX.csv', 'CLOSE')
a0 = D(1990, 1, 2)

# parameter-free standardised shocks (RiskMetrics, lagged volatility) for use as cross-market inputs
shock = {}
for n, (r, _) in ser.items():
    k = sorted(d for d in r if d >= D(1988, 1, 1)); v = np.mean([r[d] ** 2 for d in k[:120]]); z = {}
    for d in k:
        z[d] = r[d] / np.sqrt(max(v, 1e-6)); v = 0.94 * v + 0.06 * r[d] ** 2
    shock[n] = z


def asof(keys_ord, vals, d, strict):
    i = np.searchsorted(keys_ord, d.toordinal(), side='left' if strict else 'right') - 1
    return (vals[i], keys_ord[i]) if i >= 0 else (np.nan, -1)


names = list(ser); res = {'names': np.array(names)}
sk = {n: (np.array([d.toordinal() for d in sorted(shock[n])]), np.array([shock[n][d] for d in sorted(shock[n])])) for n in names}
vk = (np.array([d.toordinal() for d in sorted(vix)]), np.array([vix[d] for d in sorted(vix)]))
for n in names:
    r, clk = ser[n]; k = [d for d in sorted(r) if d >= a0]
    X = np.zeros((len(k), len(names))); V = np.zeros(len(k))
    for i, d in enumerate(k):
        for j, m in enumerate(names):
            z, o = asof(*sk[m], d, strict=ser[m][1] > clk)
            X[i, j] = z if (d.toordinal() - o) <= 5 else 0.0        # stale source -> no shock
        V[i] = asof(*vk, d, strict=n != 'SPX')[0]
    V = np.where(np.isnan(V), vk[1][0], V)
    o = np.array([d.toordinal() for d in k])
    gap = np.append(np.diff(o), 1)                                    # calendar days to the next observation
    res.update({f'{n}_r': np.array([r[d] for d in k]), f'{n}_d': o, f'{n}_gap': gap, f'{n}_x': X, f'{n}_vix': V,
                f'{n}_y': np.array([d.year for d in k])})
    x = res[f'{n}_r']
    print(f'{n}: {k[0]}..{k[-1]} n={len(k)} sd={x.std():.3f} min={x.min():.2f} on {k[int(x.argmin())]} max={x.max():.2f} maxgap={gap.max()} nan={np.isnan(X).sum()}')
np.savez(out, **res)
