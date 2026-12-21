import os,sys,json,time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
sys.dont_write_bytecode=True
sys.path.insert(0,r'../src')
import numpy as np
import gated as g, network_example as graph
from concurrent.futures import ProcessPoolExecutor
N=(1,2,3,4,6)
rates=(10,1,50)
cases=[(k,p,h) for k,ps in [('G',(.5,.95,3)),('D',(1,3)),('S',(1,3))] for p in ps for h in ((.1,1,3,7,15) if k=='G' else (.1,1,3,7))]
def setup(k,p,s,n=None,S=200):
    r=np.random.default_rng(s)
    if k=='G':
        net=graph.make(r,n or 20,8,p)
        c=r.normal(size=net['lam'].shape)
        J=np.tanh(r.normal(size=(30,*c.shape)))
        return net,(c-.1,c+.1),[(j,()) for j in J],(r,c)
    n=n or 16
    net=g.DiffLTC(n,4,r,p) if k=='D' else g.SynLTC(n,4,r,wmax=p)
    c=np.zeros(n) if k=='D' else r.uniform(-.2,.6,n)
    def draw(c):
        x=c+r.uniform(-.05,.05,(S,len(c)))
        x[:S//2]=c+.05*np.sign(x[:S//2]-c)
        return x
    x=draw(c); data=[]; inputs=[]
    for t in range(30):
        i=r.normal(size=4) if k=='D' else r.uniform(size=4)
        data.append((0,(i-.05,i+.05))); inputs.append(draw(i))
    return net,(c-.05,c+.05),data,(x,inputs)
def samples(net,data,init,h):
    if isinstance(net,dict):
        r,c=init
        x,l,a=map(np.array,zip(*[(c+.1*r.choice([-1,1],c.shape),*graph.draw(r,net)) for _ in range(200)]))
        for j,_ in data:
            x=graph.flow(x+j,h,l,a,net,max(8,int(16*h)))
            yield x
    else:
        x,inputs=init
        for i in inputs:
            x=g.rk4(net,x,i,h,round(100*h))
            yield x
def A(b,x,i,h,n):
    return graph.step(*x,h,b,'ours',n) if isinstance(b,dict) else g.enclose(b,*x,*i,h,n)
def gates(b,x,i):
    return graph.drive(*x,b) if isinstance(b,dict) else b.gates(*x,*i)
def mapping(b,x,i,h):
    l,u=x
    if isinstance(b,dict):
        a,c=b['ll'],b['lh']; ea,ec=np.exp(-a*h),np.exp(-c*h)
        ka,kc=(1-ea)/a,(1-ec)/c
        dl=np.where(l>=0,l*ec,l*ea); du=np.where(u>=0,u*ea,u*ec)
        def fun(y):
            p,q=graph.drive(*y,b)
            return dl+np.where(p>=0,p*kc,p*ka),du+np.where(q>=0,q*ka,q*kc)
    else:
        def fun(y):
            p,q=b.gates(*y,*i)
            return g.flow(l,h,b.E,p,q),g.flow(u,h,b.E,q,p)
    return fun
def hull(x,y):
    return np.minimum(x[0],y[0]),np.maximum(x[1],y[1])
def expand(x,r):
    w=r*(x[1]-x[0])
    return x[0]-w,x[1]+w
def inside(y,x):
    return (y[0]>=x[0]).all() and (y[1]<=x[1]).all()
def verify(b,x,i,h,r=10,n=0):
    f=mapping(b,x,i,h); trial=x; ok=0
    for t in range(1,31):
        z=f(trial); y=hull(x,z)
        if ok or inside(y,trial):
            ok=ok or t
            if t>=n:return z,t,ok
            trial=y
        else:trial=expand(hull(y,trial),r/100)
    return None,30,30
def field(b,x,f):
    l,u=x; p,q=f
    if isinstance(b,dict):
        a,c=b['ll'],b['lh']
        return p-np.where(u>0,c,a)*u,q-np.where(l>0,a,c)*l
    d=b.E-u[:,None]; e=b.E-l[:,None]
    return (d*np.where(d>=0,p,q)).sum(1),(e*np.where(e>=0,q,p)).sum(1)
def taylor(b,x,i,h):
    y=expand(x,.1)
    for t in range(1,31):
        f=gates(b,y,i); L,U=field(b,y,f)
        z=x[0]+h*np.minimum(L,0),x[1]+h*np.maximum(U,0)
        if inside(z,y):break
        y=expand(hull(z,y),.1)
        if not np.isfinite(y).all():return None,t,t
    else:return None,t,t
    m=(x[0]+x[1])/2; r=(x[1]-x[0])/2
    a,c=field(b,(m,m),gates(b,(m,m),i))
    p,q=f
    # J = -diag(rate)+R, use |R| and retain signed diagonal cancellation
    if isinstance(b,dict):
        lo,hi=b['ll'],b['lh']
        R=lambda v:b['Ah']@v@abs(b['W'])
    else:
        lo,hi=p.sum(1),q.sum(1)
        d=np.maximum(abs(b.E-y[0][:,None]),abs(b.E-y[1][:,None]))
        if isinstance(b,g.DiffLTC):
            M=abs(b.W)*(.25*d[:,1])
        else:
            sig=np.clip(.5,g.sig(b.g*(y[0][:,None]-b.m)),g.sig(b.g*(y[1][:,None]-b.m)))
            M=b.w*b.g*sig*(1-sig)/b.cm*d[:,:b.n].T
        R=lambda v:v@M
    rad=np.maximum(abs(1-h*lo),abs(1-h*hi))*r+h*R(r)
    rem=R(np.maximum(abs(L),abs(U)))
    return (m+h*a-rad-h*h/2*(rem+np.maximum(lo*U,hi*U)),m+h*c+rad+h*h/2*(rem-np.minimum(lo*L,hi*L))),t+1,t
def adaptive(b,x,i,h,r=None,n=0):
    left=d=h; ev=sub=half=tries=0
    while left>0 and sub<2000:
        z,t,v=taylor(b,x,i,d) if r is None else verify(b,x,i,d,r,n)
        ev+=t; tries+=v
        if z is None:
            half+=1; d/=2
            if d<h*2**-50:break
        elif not np.isfinite(z).all():break
        else:
            x=z; sub+=1; left-=d; d=min(left,2*d)
    return (None if left else x),[ev,sub,half,tries]
def run(arg):
    k,p,h,s=arg; b,x,data,init=setup(k,p,s)
    methods={f'A{n}':(None,n) for n in N}
    methods.update({f'V{r}_{n}':(r,n) for r in rates for n in (0,*N)})
    methods['T']=(None,0)
    states=dict.fromkeys(methods,x); logs={m:[] for m in methods}; outside=dict.fromkeys(methods,0)
    extrema=[]
    with np.errstate(all='ignore'):
        for (j,i),Y in zip(data,samples(b,data,init,h)):
            assert np.isfinite(Y).all()
            extrema.append([Y.min(0),Y.max(0)])
            cache={}
            for m,(r,n) in methods.items():
                if states[m] is None:continue
                a,c=states[m]; X=a+j,c+j
                key=(r,a.tobytes(),c.tobytes())
                if m.startswith('A'):z,stat=A(b,X,i,h,n),[n,1,0,0]
                elif key in cache and cache[key][1][0]>=n:z,stat=cache[key]
                else:
                    z,stat=adaptive(b,X,i,h,r,n)
                    cache[key]=z,stat
                states[m]=z; logs[m].append(stat)
                if z is not None:
                    assert (z[1]>=z[0]).all() and np.isfinite(z).all()
                    outside[m]+=int(((Y<z[0]-1e-9)|(Y>z[1]+1e-9)).sum())
    os.makedirs('sample_extrema',exist_ok=True)
    np.save(f'sample_extrema/sample_{k}_{p}_{h}_{s}.npy',extrema,allow_pickle=False)
    return {m:[None if z is None else float(np.median(z[1]-z[0])),logs[m],outside[m]] for m,z in states.items()}
def batch(case):
    k,p,h=case; out={r:[] for r in rates}
    for s in range(100,164):
        b,x,data,_=setup(k,p,s); j,i=data[0]
        for r in rates:out[r].append(adaptive(b,(x[0]+j,x[1]+j),i,h,r)[1][3])
    return out
def aggregate(case,rows,B):
    result={}
    med=lambda x:float(np.median(x))
    for m in rows[0]:
        w,l,o=zip(*(row[m] for row in rows)); good=[v for v in w if v!=None]
        d=dict(width=med(good) if good else None,fail=1-len(good)/6,fail_max=int(len(good)<6),outside=max(o))
        for j,name in enumerate(('evals','substeps','halves','tries')):
            a=[np.array(v)[:,j] for v in l]
            d[name+'_mean']=med([v.mean() for v in a])
            d[name+'_max']=int(max(v.max() for v in a))
            d[name+'_max_median']=med([v.max() for v in a])
        d['halves_total']=sum(sum(t[2] for t in v) for v in l)
        if m.startswith('V'):
            r,n=map(int,m[1:].split('_')); v=B[r]
            d.update(batch_ratio=float(max(v)/np.mean(v)),batch_max=max(v),batch_mean=float(np.mean(v)))
            if n:
                d['matched']=sum(len(a)==30 and all(t[0]==n for t in a) and z!=None for a,z in zip(l,w))
                d['over']=sum(t[0]>n for a in l for t in a)
        result['|'.join(map(str,(*case,m)))]=d
    return result
if __name__=='__main__':
    table={}
    with ProcessPoolExecutor(5) as pool,open('r1.txt','w') as f:
        jobs={c:[pool.submit(run,(*c,s)) for s in range(6)] for c in reversed(cases)}
        batches={c:pool.submit(batch,c) for c in cases}
        for c in reversed(cases):
            rows=[v.result() for v in jobs[c]]
            print(c,time.ctime(),flush=True)
            print(json.dumps([c,rows]),file=f,flush=True)
        for c in cases:
            B=batches[c].result(); t=aggregate(c,[v.result() for v in jobs[c]],B)
            print(json.dumps([c,B,t]),file=f);table.update(t)
    json.dump(table,open('r1.json','w'),indent=2,allow_nan=False)
