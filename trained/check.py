from r4 import *
for key in keys[len(Path('check.jsonl').read_text().splitlines()) if Path('check.jsonl').exists() else 0:]:
    net,ft,X,gp,_,_=setup(key,24)
    r=ft.r(X)
    l,u=r-.1,r+.1
    ref=P[('int',*key,'return error 0.1')]
    a,b=E2.attack(net,ft,X,l,u,gp)
    row={'key':key}
    for n in [0,1,4,16]:
        name='ours'+str(n) if n else 'attained'
        if n:a,b=net.box(*ft.box(X,l,u),gp,n,it=4)
        w=sg(b)-sg(a)
        old=torch.as_tensor(ref[name])
        row[name]=[md(w),md(old),md(w)-md(old),abs(md(w)-md(old))/md(old),float((w-old).abs().max())]
    row['ok']=row['attained'][3]<=.02 and all(row['ours'+str(n)][4]<=1e-9 for n in (1,4,16))
    print(json.dumps(row),flush=True)
    with open('check.jsonl','a') as f:print(json.dumps(row),file=f)
