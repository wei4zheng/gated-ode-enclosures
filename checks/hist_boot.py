"""Paired bootstrap for the exchanged-history test of Section 6.4 (Table 6). For each seed the first 59 of the 60 input
vectors of a forecast day were replaced by those of another day of the window (final_test_r2.py), keeping the last vector and
the time grid. Reads the archived daily probabilities only; same block bootstrap as logit_fix.py. Writes hist_boot.json and
hist_boot.txt next to this script. Usage: python checks/hist_boot.py"""
import json
import os
import pickle
import sys
from pathlib import Path

W = Path(__file__).resolve().parent
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
from logit_fix import bootstrap, ll, test_names
from design_check import ap
import numpy as np

with (W.parent / "results" / "final_r2.pkl").open("rb") as f:
    out = pickle.load(f)
assert out["markets"] == test_names
rows, labels, counts, keys = [], [], [], []
for fi in range(4):
    idx, y, mask, R = out["P", fi]
    print(fi, list(R), flush=True)
    keys.append(list(R))
    years = out["yr"][idx]
    labels.append(f"{years.min()}-{years.max()}")
    assert mask.dtype == bool and mask.shape == y.shape == (len(idx), 4)
    counts.append([int(mask.sum()), int((y[mask] == 1).sum())])
    rows.append((y, mask, R["cert"], R["cert shuffled"]))

scores = np.array([[[ap(p,y,m), ll(p,y,m)] for p in (c,s)] for y,m,c,s in rows])
scores = np.concatenate([scores, scores.mean(axis=0, keepdims=True)])
expected = [[.223,.111,.289,.180,.201,.349], [.149,.082,.193,.124,.137,.365]]
actual = np.column_stack((scores[:,:,0].T, scores[-1,:,1])).round(3)
if not np.array_equal(actual, expected):
    sys.exit(f"Table 6 not reproduced (rows: four windows, mean AP, mean log loss): {actual.tolist()} vs {expected}")
print("Table 6 OK", actual, flush=True)
diff = scores[:,0] - scores[:,1]
ci = bootstrap(rows)
total = np.sum(counts, axis=0).tolist()
data = dict(R_keys=keys, table6_passed=True, markets=test_names, windows=labels+["mean"],
            metrics=["AP","log_loss"], cert=scores[:,0], cert_shuffled=scores[:,1],
            cert_minus_shuffled=diff, ci95=ci, count_fields=["valid_market_days","positives"],
            window_counts=counts, total_counts=total)
(W/"hist_boot.json").write_text(json.dumps(data, default=lambda x:x.tolist(), indent=2, allow_nan=False), encoding="utf8")
lines = ["window metric cert cert_shuffled cert_minus_shuffled lower95 upper95"]
for i, label in enumerate(data["windows"]):
    for j, metric in enumerate(data["metrics"]):
        vals = [*scores[i,:,j], diff[i,j], *ci[i,j]]
        lines.append(f"{label} {metric} " + " ".join(f"{v:.9f}" for v in vals))
lines.append("window valid_market_days positives")
lines.extend(f"{label} {n} {k}" for label,(n,k) in zip(labels+["total"],counts+[total]))
(W/"hist_boot.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
