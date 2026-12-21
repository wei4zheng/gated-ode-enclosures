from r4 import *
def extra(idx):
    net,ft,X,gp,get,va=setup(keys[idx],120)
    A,W,lam=net.A,net.Wr,net.rate()
    r=ft.r(X)
    a,b=torch.minimum(A,A*0),torch.maximum(A,A*0)
    pl,ph=lin(a,b,W)
    slope=A*0
    for e in [.2,0]:
        l,u=r-e,r+e
        if not e:
            i=torch.arange(len(X))
            l[i,-1,i%K]=-2.5
            u[i,-1,i%K]=2.5
        lo,hi=lin(*ft.box(X,l,u),net.V.weight,net.V.bias)
        dist=torch.maximum(lo+pl,-hi-ph).clamp(min=0).amin((0,1,2))
        slope=torch.maximum(slope,sg(dist)*sg(-dist))
    c=A.abs()*W.abs().sum(1)
    row=dict(key=keys[idx],min_rate=float(lam.min()),q0=float(c.max()/4/lam.min()),
        tight=float((c*slope).max()/lam.min()),q_floor03=float(c.max()/4/.03),slopes=slope.tolist())
    xl,xh=ft.box(X,r-.1,r+.1)
    L=U=torch.zeros(len(X),K,len(A),dtype=X.dtype)
    trials=[]
    for t in range(X.shape[1]):
        il,ih=lin(xl[:,t],xh[:,t],net.V.weight,net.V.bias)
        h=net.gaps(gp,t)/4
        for _ in range(4):
            a,b=L,U
            count=torch.zeros_like(L[...,0],dtype=torch.long)
            for k in range(1,31):
                p,q=lin(a,b,W)
                fl,fh=sg(p+il),sg(q+ih)
                l,u=env(L,h,fl,fh,A,lam),env(U,h,fh,fl,A,lam)
                ok=((l>=a)&(u<=b)).all(-1)
                count[(count==0)&ok]=k
                if ok.all():break
                x,y=torch.minimum(l,a),torch.maximum(u,b)
                d=(y-x)*.05
                a,b=torch.where(ok[...,None],a,x-d),torch.where(ok[...,None],b,y+d)
            trials.append(count)
            if not ok.all():
                # valid fallback for failed cells
                l0,u0=env(L,h,L*0,L*0+1,A,lam),env(U,h,L*0+1,L*0,A,lam)
                l,u=torch.where(ok[...,None],l,l0),torch.where(ok[...,None],u,u0)
            L,U=l,u
    C=torch.stack(trials)
    a,b=lin(xl[:,-1],xh[:,-1],net.sk.weight,net.sk.bias)
    E=net.e.weight.expand(len(X),K,8)
    l,u=lin(torch.cat([L+a,E],-1),torch.cat([U+b,E],-1),net.l1.weight,net.l1.bias)
    l,u=lin(l.relu(),u.relu(),net.l2.weight,net.l2.bias)
    v,w=net.box(xl,xh,gp,4,it=4)
    ok=(C>0).all(0)
    ratio=(sg(u)-sg(l)).squeeze(-1)/(sg(w)-sg(v)).clamp(min=1e-15)
    row.update(trials=C.numel(),fail=int((C==0).sum()),mean=float(torch.where(C==0,30,C).double().mean()),
        maximum=int(torch.where(C==0,30,C).max()),ratio=md(ratio[ok]) if ok.any() else None)
    return row
if __name__=='__main__':
    for i,line in enumerate(Path('check.jsonl').read_text().splitlines()):
        f=Path(f'extra{i}.json')
        if not f.exists():
            data=extra(i)
            f.write_text(json.dumps(data))
            print(time.ctime(),i,data['q0'],data['ratio'],flush=True)
