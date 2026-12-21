import json,os
from pathlib import Path
from statistics import median
from r5 import jobs,files,methods,np
def read(f):return json.loads(Path(f).read_text())
def save(name,data):
    for suffix,body in [('json',json.dumps(data,indent=2,allow_nan=False)),('txt',''.join(k+' '+json.dumps(r,allow_nan=False)+'\n' for k,v in data.items() for r in v))]:
        tmp=Path(name+'.tmp')
        tmp.write_text(body)
        tmp.replace(name+'.'+suffix)
    assert read(name+'.json')==data
    assert len(Path(name+'.txt').read_text().splitlines())==sum(map(len,data.values()))
def stats(vals):return [median(vals),min(vals),max(vals)]
checks=[json.loads(x) for x in Path('check.jsonl').read_text().splitlines() if x.endswith('}')]
rows=[read(x) for x in sorted(Path().rglob('part*_*.json'))]
extra=[read(x) for x in Path().glob('extra*.json')]
groups=[]
for e in [.1,.05,.2,0]:
    for v in ['plain','cert']:
        R=[r for r in rows if r['error']==e and r['key'][1]==v]
        if not R:continue
        d=dict(error=e,variant=v,count=len(R))
        for k in R[0]:
            if k in ('key','error'):continue
            vals=[r[k] for r in R]
            d[k]=(sum(vals) if k.startswith('out') or k=='points' else stats(vals))
        if e==.1:d['pooled']=sum(r['stable'] for r in R)/len(R)
        groups.append(d)
        print(v,e,len(R),*[round(d[k][0],6) for k in ('attained','ours1','ours4','ours16','ratio16','gain')],d.get('pooled'))
save('r4',dict(check_columns=['computed','stored','signed_difference','absolute_relative_difference','max_point_absolute_difference'],checks=checks,rows=rows,extra=extra,summary_median_min_max=groups))
print('checks',len(checks),sum(r['ok'] for r in checks),'extra',len(extra))
raw=[]
for j,job in enumerate(jobs):
    b,s=files(j)
    if not b.exists():continue
    H=np.load(b)
    widths=np.median(H[-1,:,1]-H[-1,:,0],axis=1)
    a=read(s) if s.exists() else None
    for p,(k,N) in enumerate(methods):
        raw.append(dict(job=list(job),steps=k,N=N,width=float(widths[p]),ref19=float(widths[-1]),ratio=float(widths[p]/widths[-1]),
            violations=a['out'][p] if a else None,total=a['total'] if a else None,share=a['out'][p]/a['total'] if a else None))
summary=[]
for j in range(0,len(jobs),4):
    for k,N in methods:
        R=[r for r in raw if r['job'][:-1]==list(jobs[j][:-1]) and r['steps']==k and r['N']==N]
        if not R:continue
        shares=[r['share'] for r in R if r['share'] is not None]
        summary.append(dict(setting=list(jobs[j][:-1]),steps=k,N=N,seeds=len(R),verified=len(shares),max_share=max(shares,default=None),
                            **{x:median(r[x] for r in R) for x in ('width','ref19','ratio')}))
save('r5',dict(job_columns=['units','form','scale','gap','seed'],rows=raw,summary=summary))
print('R5',len(raw)//14,sum(r['share'] is not None for r in raw)//14)
