from r2 import *
from collections import Counter
rows=[json.loads(x) for x in open('r2.txt')]
if rows[-1][0]!='end' and '--deadline' in sys.argv:
    after=load()
    with open('r2.txt','a') as f:
        v={m:[r[5] for r in rows if r[:4]==['round','G',400,m]] for m in tests('G',400)[0]}
        print(json.dumps(['summary','G',400,{m:list(np.median(z,0)) for m,z in v.items()},time.ctime()]),file=f)
        print(json.dumps(['end',after,time.ctime()]),file=f)
    rows=[json.loads(x) for x in open('r2.txt')]
print(rows[-1])
for row in rows:
    if row[0]!='summary':continue
    tag,k,n,d,*_=row
    for name,vals in d.items():
        a=np.array([r[5] for r in rows if r[:4]==['round',k,n,name]])
        assert np.all(np.median(a,0)==vals) and (np.diff(a,axis=1)>=0).all()
        if len(a)<3 or (np.ptp(a[:3,1])>.2*min(a[:3,1]) and len(a)<6):print('incomplete',k,n,name,len(a))
    if n==400:print({m:round(v[1],5) for m,v in d.items()},d['A3'][1]/d['RK4'][1])
raw=[json.loads(x) for x in open('r1.txt')]
table=json.load(open('r1.json'))
assert len(table)==744 and len(raw)==62
for c,r in raw[:31]:
    _,B,t=next(z for z in raw[31:] if z[0]==c)
    assert aggregate(c,r,{int(k):v for k,v in B.items()})==t
    assert all(table[k]==v for k,v in t.items())
print('fail T',sum(x['T'][0] is None for c,r in raw[:31] for x in r))
print('other fail',max(v['fail'] for k,v in table.items() if not k.endswith('T')))
print('max trials',max((v['evals_max'],k) for k,v in table.items() if k.endswith('V1_0')))
print('max outside',max(v['outside'] for v in table.values()))
print('T ratio',min(table[k]['width']/table[k[:-1]+'A6']['width'] for k in table if k.endswith('T') and table[k]['width']))
for n in N:
    z=[v['width']/table[k.split('V')[0]+'A'+str(n)]['width'] for k,v in table.items() if k.endswith('V10_'+str(n)) and v['matched']==6]
    if z:print(n,len(z),min(z),np.median(z),max(z))
r=[json.loads(x) for x in open('r3.txt')]
assert len(r)==198
a=np.array([v for _,_,v in r[:12]]); b=np.array([v for _,_,v in r[12:]])
print(a.max((0,1)),b.max((0,1)),b[:,:,5].sum()/b[:,:,4].sum())

