import os,sys,time,json,itertools
from pathlib import Path
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
assert 'SPLIT' not in os.environ
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import gated as gd
Ns=[0,1,2,3,4,6,10]
methods=list(itertools.product([1,4],Ns))
jobs=list(itertools.product([16,64,256],['diff','syn','scaled'],[1,3],[1,7],range(4)))
def setup(job):
    n,m,s,h,seed=job
    S=100 if n==256 else 200
    g=np.random.default_rng(seed)
    if m=='diff':
        net=gd.DiffLTC(n,4,g,s)
        c=np.zeros(n)
    else:
        net=gd.SynLTC(n,4,g,wmax=s)
        if m=='scaled':
            net.w*=16/n
            net.sw*=16/n
        c=g.uniform(-.2,.6,n)
    X=c+g.uniform(-.05,.05,(S,n))
    X[:S//2]=c+.05*np.sign(X[:S//2]-c)
    seq=[]
    for t in range(30):
        i=g.normal(size=4) if m=='diff' else g.uniform(0,1,4)
        I=i+.05*g.uniform(-1,1,(S,4))
        I[:S//2]=i+.05*np.sign(I[:S//2]-i)
        seq.append((i,I))
    return net,c,X,seq

# Inside [-1,1] the two synaptic reversal levels never switch.
# Aggregate conductance and drive separately for each extremum.
def mapping(net,i):
    il,ih=i-.05,i+.05
    if isinstance(net,gd.SynLTC):
        w=net.w/net.cm
        pos=net.e>0
        b=net.gl/net.cm
        sl,sh=[net.sw/net.cm*gd.sig(net.sg*(x[:,None]-net.sm)) for x in (il,ih)]
        sl,sh=np.where(net.se>0,sl,sh),np.where(net.se>0,sh,sl)
        cl,ch=b+sl.sum(0),b+sh.sum(0)
        dl,dh=b*net.vl+(net.se*sl).sum(0),b*net.vl+(net.se*sh).sum(0)
        def gate(l,u):
            if l is None: a,z=np.zeros_like(w),w
            else:
                a,z=[w*gd.sig(net.g*(v[:,None]-net.m)) for v in (l,u)]
            p,q=np.where(pos,a,z),np.where(pos,z,a)
            return cl+p.sum(0),ch+q.sum(0),dl+(p*net.e).sum(0),dh+(q*net.e).sum(0)
        def step(l,u,h,F):
            c,d,x,y=F
            a,b=x/c,y/d
            return a+(l-a)*np.exp(-h*c),b+(u-b)*np.exp(-h*d)
    else:
        P,Q=np.maximum(net.W,0),np.minimum(net.W,0)
        a=i@net.V+net.c
        r=.05*np.abs(net.V).sum(0)
        def gate(l,u):
            if l is None:return np.zeros_like(a),np.ones_like(a)
            return gd.sig(l@P+u@Q+a-r),gd.sig(u@P+l@Q+a+r)
        def end(z,h,f,g):
            A=net.A
            below=(z<A)|((z==A)&(A>0))
            p=np.where(below,f,g)
            c=net.lam+p
            e=p*A/c
            y=e+(z-e)*np.exp(-c*h)
            hit=(z-A)*(y-A)<0
            if hit.any():
                t=np.log((z[hit]-e[hit])/(A[hit]-e[hit]))/c[hit]
                q=np.where(below,g,f)[hit]
                d=net.lam[hit]+q
                b=q*A[hit]/d
                y[hit]=b+(A[hit]-b)*np.exp(-d*(h-t))
            return y
        def step(l,u,h,F):return end(l,h,*F),end(u,h,*F[::-1])
    prior=gate(None,None)
    def move(l,u,h,N):
        F=prior if N>=0 else gate(l,u)
        for _ in range(N):
            a,b=step(l,u,h,F)
            F=gate(np.minimum(a,l),np.maximum(b,u))
        return step(l,u,h,F)
    return move
def boxes(job):
    net,c,X,seq=setup(job)
    h=job[3]
    B=[(c-.05,c+.05)]*15
    hist=[]
    for t,(i,I) in enumerate(seq):
        move=mapping(net,i)
        for j,(k,N) in enumerate(methods+[(100*h,-1)]):
            l,u=B[j]
            for _ in range(k):l,u=move(l,u,h/k,N)
            B[j]=l,u
            if t==0:
                l0,u0=c-.05,c+.05
                for _ in range(k if N>=0 else 1):
                    l0,u0=gd.enclose(net,l0,u0,i-.05,i+.05,h/k,N=N,frozen=N<0)
                if N>=0:assert np.allclose([l,u],[l0,u0],rtol=0,atol=1e-10)
                else:assert np.allclose(move(c-.05,c+.05,.01,-1),[l0,u0],rtol=0,atol=1e-10)
        hist.append(np.array(B))
    H=np.array(hist)
    assert np.isfinite(H).all() and (H[:,:,1]>=H[:,:,0]-1e-12).all()
    return H
def samples(job,H):
    net,c,X,seq=setup(job)
    h=job[3]
    bad=np.zeros(len(H[0]),dtype=np.int64)
    for t,(i,I) in enumerate(seq):
        X=gd.rk4(net,X,I,h,h*100)
        assert np.isfinite(X).all()
        bad+=((X[None]<H[t,:,0,None]-1e-9)|(X[None]>H[t,:,1,None]+1e-9)).sum((1,2))
    return dict(total=X.size*30,out=bad.tolist())
def files(j):
    if jobs[j][:2]==(16,'scaled'):j-=16
    return Path(f'b{j}.npy'),Path(f's{j}.json')
def work(mode,worker,total):
    for j,job in enumerate(jobs):
        if job[:2]==(16,'scaled') or j%total!=worker:continue
        b,s=files(j)
        if not b.exists():
            H=boxes(job)
            np.save(b,H)
            print(time.ctime(),'box',j,flush=True)
        if mode!='box' and not s.exists():
            s.write_text(json.dumps(samples(job,np.load(b))))
            print(time.ctime(),'sample',j,flush=True)

# Dynamic queue for sampled trajectories after boxes. Skip completed seeds.
def queue(until):
    def cost(j):
        n,m,s,h,seed=jobs[j]
        return (h*({16:1,64:3,256:12}[n] if m=='diff' else {16:6,64:90,256:720}[n]),j)
    for j in sorted(range(len(jobs)),key=cost):
        b,s=files(j)
        if s.exists() or not b.exists():continue
        lock=s.with_suffix('.lock')
        try:lock.touch(exist_ok=False)
        except FileExistsError:continue
        try:
            if s.exists():continue
            print(time.ctime(),'start',j,flush=True)
            job=jobs[j]
            net,c,X,seq=setup(job)
            H=np.load(b)
            bad=np.zeros(15,dtype=np.int64)
            progress=s.with_suffix('.npz')
            start=0
            if progress.exists():
                with np.load(progress) as z:
                    start=int(z['t'])
                    X,bad=z['X'],z['bad']
            for t in range(start,30):
                i,I=seq[t]
                h=job[3]
                for sub in range(h*10):
                    if time.time()>=until:
                        np.savez(progress,t=t,X=X,bad=bad)
                        return
                    Y=gd.rk4(net,X if sub==0 else Y,I,.1,10)
                X=Y
                assert np.isfinite(X).all()
                bad+=((X[None]<H[t,:,0,None]-1e-9)|(X[None]>H[t,:,1,None]+1e-9)).sum((1,2))
                if time.time()>=until:
                    np.savez(progress,t=t+1,X=X,bad=bad)
                    return
            tmp=s.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(total=X.size*30,out=bad.tolist())))
            tmp.replace(s)
            print(time.ctime(),'done',j,flush=True)
        finally:lock.unlink()
if __name__=='__main__':
    if len(sys.argv)==1:
        import runpy
        work('box',0,1)
        queue(float('inf'))
        runpy.run_path('collect.py')
    else:work(sys.argv[1],*map(int,sys.argv[2:]))
