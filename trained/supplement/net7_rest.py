"""Network 7 (window 2, ordinary training, seed 1) at return error 0.2 and with a missing own return, in parallel to missing_network.py, which is then stopped (same run(), same seed, same result)."""
import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); os.chdir(H)
from concurrent.futures import ProcessPoolExecutor
def one(a):
    import r4
    i, sc, e = a; r = r4.run(i, e); r['key'] = list(r['key']); assert r['key'] == [2, 'plain', 1]; json.dump(r, open(f'part{i}_{sc}.json', 'w')); return a, r['attained'], r['ours16']
if __name__ == '__main__':
    with ProcessPoolExecutor(2) as p:
        for x in p.map(one, ((7, 2, .2), (7, 3, 0))): print(x, flush=True)
