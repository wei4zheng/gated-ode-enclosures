import os,sys,time,json,pickle
from pathlib import Path
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
assert 'SPLIT' not in os.environ
sys.modules['rich']=None
base=str(Path(__file__).resolve().parent.parent)
sys.path.insert(0,base+r'/src')
from ltc_warn import LTC,E2,K,md,sg,torch,env,lin
import numpy as np
assert E2.NN.dev=='cpu' and E2.NN.N==['SPX','WTI','GBP','JPY','CHF','CAD','UST2','UST10']
P=pickle.load(open(base+r'/results/ltc_warn_dev.pkl','rb'))
keys=[k for k in P if len(k)==3]
assert len(keys)==18
D=E2.raw(base+r'/data/panel.npz',2012,0)
def setup(key,days):
    fi,v,seed=key
    G,(tr,va,ev)=E2.E.setup(*D,E2.NN.FOLDS[fi])
    xt=D[0][tr.numpy()]
    ft=E2.Feat(xt.mean((0,1)),xt.std((0,1))+1e-6)
    torch.manual_seed(seed)
    net=LTC(G[0].shape[-1])
    net.load_state_dict(P[key][0])
    net.eval().double().requires_grad_(False)
    def get(i):
        j=i[:,None]+torch.arange(1-E2.E.T,1)
        return G[0][j].double(),G[3][j].double()
    X,gp=get(ev[torch.linspace(0,len(ev)-1,days).long()])
    return net,ft,X,gp,get,va
# Cells are independent. Retain only the target market for each search.
def run(idx,e):
    key=keys[idx]
    net,ft,X,gp,get,va=setup(key,120)
    r=ft.r(X)
    mask=torch.ones_like(r[:,0],dtype=torch.bool)
    if e:
        l,u=r-e,r+e
    else:
        mask=torch.arange(K)[None,:]==torch.arange(len(X))[:,None]%K
        l,u=r.clone(),r.clone()
        l[:,-1][mask]=-2.5
        u[:,-1][mask]=2.5
    row=dict(key=key,error=e,points=int(mask.sum()))
    xl,xh=ft.box(X,l,u)
    i,j=mask.nonzero(as_tuple=True)
    B,L,U,g=X[i,:,j],l[i,:,j],u[i,:,j],gp[i]
    A,lam,W=net.A,net.rate(),net.Wr
    cache={}
    def point(z,n):
        k=len(z)//len(B)
        T=ft.point(B.expand(k,-1,-1,-1),z.view(k,len(B),-1)).flatten(0,1)
        I=net.V(T).transpose(0,1).contiguous()
        H=torch.zeros_like(I[0])
        start=0
        if not e and n in cache:
            start=len(I)-1
            H=cache[n]
        for t in range(start,len(I)):
            if not e and t==len(I)-1:cache[n]=H.detach()
            x=I[t]
            h=net.gaps(g,t).reshape(-1,1).repeat(k,1)/n
            for _ in range(n):
                f=sg(H@W.T+x)
                c=lam+f
                a=f*A/c
                y=a+(H-a)*torch.exp(-c*h)
                f=(f+sg(y@W.T+x))/2
                c=lam+f
                a=f*A/c
                H=a+(H-a)*torch.exp(-c*h)
        return net.l2(torch.relu(net.l1(torch.cat([H+net.sk(T[:,-1]),net.e(j).repeat(k,1)],1)))).flatten()
    torch.manual_seed(20261220+idx)
    L,U=L.repeat(2,1),U.repeat(2,1)
    sign=torch.ones_like(L[:,0])
    sign[len(i):]=-1
    def search(z,N):
        best=torch.full_like(sign,-1e9)
        for t in range(N+1):
            z=z.detach().requires_grad_(True)
            out=point(z,2)*sign
            br=torch.where((out.detach()>best)[:,None],z.detach(),br if t else z.detach())
            best=torch.maximum(out.detach(),best)
            if t<N:
                dz=torch.autograd.grad(out.sum(),z)[0]
                z=(z+(U-L)*(.25 if t<N//2 else .06)*dz.sign()).clamp(L,U)
        return br,best
    z=L+(U-L)*torch.rand_like(L)
    old=search(z,30)[0]
    starts=[z,L+(U-L)*torch.rand_like(L),torch.where(torch.rand_like(L)<.5,L,U)]
    best=None
    for start in starts:
        cand,score=search(start,60)
        if best is None: chosen,best=cand,score
        else:
            chosen=torch.where((score>best)[:,None],cand,chosen)
            best=torch.maximum(best,score)
    def width(x):return sg(x).view(2,-1).amax(0)-sg(x).view(2,-1).amin(0)
    orig=width(point(old,48))
    y=point(chosen,48)
    w=width(y)
    fine=point(chosen,96)
    row.update(old=md(orig),attained=md(w),gain=md(w)-md(orig),delta96=float((sg(fine)-sg(y)).abs().max()),logit96=float((fine-y).abs().max()))
    pred=point(chosen,4)
    for n in (1,4,16):
        if e:
            a,b=net.box(xl,xh,gp,n,it=4)
        else:
            a,b=ownbox(net,xl[i,:,j],xh[i,:,j],gp,n,j)
        if e:a,b=a[mask],b[mask]
        bw=sg(b)-sg(a)
        row['ours'+str(n)]=md(bw)
        row['ratio'+str(n)]=md(bw/w.clamp(min=1e-9))
        for name,val in [('48',y),('4',pred),('nominal',net(X,gp,4)[mask])] if n<=4 else [('48',y)]:
            q=val.reshape(-1,len(a))
            bad=((q<a-1e-9)|(q>b+1e-9))
            if not e and name=='nominal': continue
            row['out'+name+'in'+str(n)]=int(bad.any(0).sum())
        if n==4 and e==.1:
            th=torch.quantile(sg(net(*get(va),4)),.9)
            row.update(threshold=float(th),stable=float(((sg(b)<th)|(sg(a)>th)).double().mean()))
    return row

def work(worker,total):
    for sc,e in enumerate([.1,.05,.2,0]):
        for idx,key in enumerate(keys):
            if (idx+18*sc)%total!=worker:continue
            file=Path(f'part{idx}_{sc}.json')
            if file.exists() or (Path("supplement")/file).exists():continue
            while True:
                checks=[json.loads(x) for x in Path('check.jsonl').read_text().splitlines() if x.endswith('}')]
                if len(checks)>idx: break
                time.sleep(4)
            assert checks[idx]['key']==list(key)
            if not checks[idx]['ok']:continue
            print(time.ctime(),idx,e,flush=True)
            row=run(idx,e)
            file.write_text(json.dumps(row,allow_nan=False))
            print(time.ctime(),row,flush=True)

def ownbox(net,xl,xh,gp,n,j):
    A,W,lam=net.A,net.Wr,net.rate()
    l=u=xl.new_zeros(len(j),len(A))
    il,ih=lin(xl,xh,net.V.weight,net.V.bias)
    # States in [min(0,A),max(0,A)] never switch across A.
    for t in range(xl.shape[1]):
        h=net.gaps(gp,t).view(-1,1)/n
        for _ in range(n):
            fl,fh=torch.zeros_like(l),torch.ones_like(u)
            for k in range(5):
                f=torch.where(A>=0,fl,fh)
                g=torch.where(A>=0,fh,fl)
                a=f*A/(lam+f)
                b=g*A/(lam+g)
                lo=a+(l-a)*torch.exp(-(lam+f)*h)
                hi=b+(u-b)*torch.exp(-(lam+g)*h)
                if k<4:
                    p,q=lin(torch.minimum(l,lo),torch.maximum(u,hi),W)
                    fl,fh=sg(p+il[:,t]),sg(q+ih[:,t])
            l,u=lo,hi
    a,b=lin(xl[:,-1],xh[:,-1],net.sk.weight,net.sk.bias)
    E=net.e(j)
    l,u=lin(torch.cat([l+a,E],-1),torch.cat([u+b,E],-1),net.l1.weight,net.l1.bias)
    l,u=lin(l.relu(),u.relu(),net.l2.weight,net.l2.bias)
    return l.flatten(),u.flatten()
if __name__=='__main__':
    if len(sys.argv)==1:
        import runpy
        runpy.run_path('check.py')
        work(0,1)
        runpy.run_path('extra.py',run_name='__main__')
        runpy.run_path('collect.py')
    elif sys.argv[1]=='missing':
        for idx,line in enumerate(Path('check.jsonl').read_text().splitlines()):
            if not json.loads(line)['ok']:continue
            f=Path(f'part{idx}_3.json')
            if not f.exists() and not (Path("supplement")/f).exists():
                row=run(idx,0)
                if not f.exists() and not (Path("supplement")/f).exists(): f.write_text(json.dumps(row,allow_nan=False))
                print(time.ctime(),idx,row['attained'],flush=True)
    else:work(*map(int,sys.argv[1:3]))
