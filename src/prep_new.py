"""Panel of the four untouched currencies, same conventions as prep.py. Prints availability and validity only, no performance-related statistics.
args: rawdir old_panel.npz out.npz"""
import sys, os
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prep.py'), encoding='utf-8').read().split("\nfx = frb(")[0]
rawdir, old, dst = sys.argv[1:4]; sys.argv = [sys.argv[0], rawdir, dst]; exec(src)                     # reuse the reader and return definitions unchanged
fx = frb('FRB_H10.zip', {'RXI$US_N.B.EU': 'EUR', 'RXI$US_N.B.AL': 'AUD', 'RXI_N.B.KO': 'KRW', 'RXI_N.B.IN': 'INR'}); z = np.load(old); res = {k: z[k] for k in ('SPX_d', 'SPX_y', 'SPX_vix')}
for n, s in (('EUR', 1), ('AUD', 1), ('KRW', -1), ('INR', -1)):
    r = logret(fx[n], s); k = [d for d in sorted(r) if d >= D(1990, 1, 1)]; x = np.array([r[d] for d in k]); res.update({f'{n}_r': x, f'{n}_d': np.array([d.toordinal() for d in k]), f'{n}_y': np.array([d.year for d in k])})
    sd = min(x[max(0, t - 499):t + 1].std() for t in range(60, len(x))); print(n, k[0], k[-1], len(k), 'finite', bool(np.isfinite(x).all()), 'smallest trailing sd is positive:', bool(sd > 0))
np.savez(dst, **res)
