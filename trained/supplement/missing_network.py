"""The one trained network that the 2% rule for the search had left out (its interval widths match the stored ones): same run() as the other 17 (2026-12-20)."""
import sys, os, json
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); os.chdir(H)
import r4
bad = [json.loads(x) for x in open(os.path.join(H, '..', 'check.jsonl'), encoding='utf-8') if x.strip().endswith('}')]
bad = [c for c in bad if not c['ok']]; assert len(bad) == 1; c = bad[0]; idx = [list(k) for k in r4.keys].index(c['key']); print(idx, c, flush=True)
assert max(c[k][4] for k in ('ours1', 'ours4', 'ours16')) < 1e-9
for sc, e in enumerate([.1, .05, .2, 0]):
    r = r4.run(idx, e); r['key'] = list(r['key']); json.dump(r, open(f'part{idx}_{sc}.json', 'w')); print(json.dumps(r), flush=True)
