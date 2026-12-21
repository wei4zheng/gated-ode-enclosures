"""The three runs at return error 0.2 that the second batch did not reach within its time limit: same run() (2026-12-20)."""
import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); os.chdir(H)
from concurrent.futures import ProcessPoolExecutor
def one(i):
    import r4
    t = time.time(); r = r4.run(i, .2); r['key'] = list(r['key']); json.dump(r, open(f'part{i}_2.json', 'w')); return i, r['key'], r['attained'], r['ours16'], round(time.time() - t)
if __name__ == '__main__':
    with ProcessPoolExecutor(3) as p:
        for x in p.map(one, (12, 14, 17)): print(x, flush=True)
