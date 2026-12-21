from r1 import *
from mpmath import mp
mp.dps=50
def precise(b,x,i,h):
    M=mp.mpf
    sig=lambda z:1/(1+mp.exp(-z))
    def gate(v,w,a,c):
        if isinstance(b,g.DiffLTC):
            return [(M(b.lam[j]),sig(M(b.c[j])+sum(M(z)*(l if z>=0 else u) for z,l,u in zip(b.W[:,j],v,w))+sum(M(z)*M(l if z>=0 else u) for z,l,u in zip(b.V[:,j],a,c)))) for j in range(b.n)]
        return [[M(wt)*sig(M(gain)*(M(val)-M(mid)))/M(b.cm[j]) for W,G,T,V in [(b.w,b.g,b.m,v),(b.sw,b.sg,b.sm,a)] for wt,gain,mid,val in zip(W[:,j],G[:,j],T[:,j],V)]+[M(b.gl[j])/M(b.cm[j])] for j in range(b.n)]
    E=[list(map(M,row)) for row in b.E]
    def flow(z,E,p,q):
        t=M(h)
        while t>0:
            f=[a if e>z else c for a,c,e in zip(p,q,E)]
            up=sum(a*(e-z) for a,e in zip(f,E))>0
            if not up:f=[a if e>=z else c for a,c,e in zip(p,q,E)]
            C=sum(f); eq=sum(a*e for a,e in zip(f,E))/C
            levels=[e for e in E if min(z,eq)<e<max(z,eq)]
            if levels:
                nxt=(min if up else max)(levels)
                tau=mp.log((z-eq)/(nxt-eq))/C
                if tau<=t:
                    t-=tau;z=nxt;continue
            return eq+(z-eq)*mp.exp(-C*t)
        return z
    l,u=x; inf=[mp.inf]*b.n
    if isinstance(b,g.DiffLTC):
        p=[(M(v),M(0)) for v in b.lam];q=[(M(v),M(1)) for v in b.lam]
    else:p,q=gate([-mp.inf]*b.n,inf,*i),gate(inf,inf,*i[::-1])
    for n in range(7):
        a=list(map(flow,l,E,p,q));c=list(map(flow,u,E,q,p))
        if n==6:return a,c
        v=list(map(min,l,a));w=list(map(max,u,c))
        p,q=gate(v,w,*i),gate(w,v,*i[::-1])
def reference(case):
    k,p,h,s=case;b,x,data,_=setup(k,p,s)
    z=[list(map(mp.mpf,v)) for v in x];out=[]
    for j,i in data:
        z=precise(b,z,i,h); x=A(b,x,i,h,6)
        err=[(mp.mpf(x[d][j])-z[d][j])*(1-2*d) for d in range(2) for j in range(b.n)]
        out.append([float(max(map(abs,err))),float(max(abs(e)/(z[1][j%b.n]-z[0][j%b.n]) for j,e in enumerate(err))),float(max(0,max(err)))])
    return ['mp',case,out]
# Basic operations rounded to nearest. 4 ulps assumed for exp, expm1, log, tanh.
def U(x):return np.nextafter(x,np.inf)
def D(x):return np.nextafter(x,-np.inf)
def high(x):return U(U(U(U(x))))
def low(x):return -high(-x)
def total(x,axis=-1):
    # gamma_n summation error using upward allowance on absolute sum
    return U(x.sum(axis)+4*x.shape[axis]*np.finfo(float).eps*abs(x).sum(axis))
def dot(v,w):
    return total(U(v[:,None]*w),0)
def bounds(b,x,i):
    l,u=x
    if isinstance(b,dict):
        def top(l,u):
            w=b['W']
            V=total(U(np.where(w>=0,u[:,:,None],l[:,:,None])*w),1)
            # LP dual at an approximate weighted median, valid for any threshold
            idx=np.argsort(V,axis=0)
            A=b['Al'][:,idx]
            H=b['Ah'][:,idx]
            rank=(np.cumsum(H-A,1)<(H.sum(1,keepdims=True)-1)).sum(1).clip(0,len(l)-1)
            t=V[idx[rank,np.arange(8)],np.arange(8)]
            delta=U(V[None]-t[:,None])
            y=U(t+total(U(delta*np.where(delta>0,b['Ah'][:,:,None],b['Al'][:,:,None])),1))
            return high(np.tanh(y))
        assert max(abs(l).max(),abs(u).max())<100 and abs(b['W']).sum(0).max()<1
        return -top(D(-u-b['B']),U(-l-b['B'])),top(D(l+b['B']),U(u+b['B']))
    def sigmoid(z,up):
        if up:return U(1/D(1+low(np.exp(-z))))
        return D(1/U(1+high(np.exp(-z))))
    if isinstance(b,g.DiffLTC):
        def pre(l,u,a,c,sign):
            z=sign*b.c
            for v,w,M in [(l,u,sign*b.W),(a,c,sign*b.V)]:
                z=U(z+dot(w,np.maximum(M,0)));z=U(z+dot(v,np.minimum(M,0)))
            return np.stack([b.lam,sigmoid(sign*z,sign==1)],1)
        return pre(l,u,*i,-1),pre(l,u,*i,1)
    def syn(v,a,R):
        def f(w,g,m,y):
            z=R(g*R(y[:,None]-m))
            return R(R(w*sigmoid(z,R==U))/b.cm).T.clip(0)
        return np.concatenate([f(b.w,b.g,b.m,v),f(b.sw,b.sg,b.sm,a),R(b.gl/b.cm)[:,None]],1)
    return syn(l,i[0],D),syn(u,i[1],U)
# Upper comparison, reflect levels and state for lower. For each segment
# use e_upper, c_upper on ascent, c_lower on descent. Early upward hits,
# late downward hits. At a direction ambiguity the larger endpoint wins.
def upper(z,E,p,q,h):
    t=np.full(z.shape,h,float); direction=None
    for _ in range(5):
        v=z[:,None]
        def coeff(mask):
            f=np.where(mask,p,q)
            cl=-total(-f);ch=total(f);num=total(U(f*E))
            return U(num/np.where(num>=0,cl,ch)),cl,ch
        e,cl,ch=coeff(E>v); up=e>z
        if direction is None:direction=up
        if ((E==v)&~up[:,None]).any():
            e,cl,ch=coeff((E>v)|((E==v)&~up[:,None]))
        # If descending would become ambiguous, the upper equilibrium is safe
        stop=((~direction)&(e>=z))|(direction&~up)
        c=np.where(up,ch,cl)
        nxt=np.where(up,np.where(E>v,E,np.inf).min(1),np.where(E<v,E,-np.inf).max(1))
        hit=np.where(up,e>nxt,e<nxt)&(t>0)&~stop
        with np.errstate(all='ignore'):
            rise=D(low(np.log(D(D(e-z)/U(e-nxt))))/ch)
            fall=U(high(np.log(U(U(z-e)/D(nxt-e))))/cl)
        tau=np.maximum(0,np.where(up,rise,fall))
        cross=hit&(tau<=t)
        decay=np.where(up,low(np.exp(D(-c*t))),high(np.exp(U(-c*t))))
        end=U(e+U(U(z-e)*decay))
        z=np.where(t<=0,z,np.where(stop,np.maximum(z,e),np.where(cross,nxt,end)))
        if not cross.any():return z
        t=np.where(cross,np.where(up,U(t-tau),D(t-tau)),0)
    raise ArithmeticError
def outward(b,x,i,h,n):
    l,u=x
    if isinstance(b,dict):
        a,c=b['ll'],b['lh']
        def bound(z,d):
            r=np.where(z>=0,a,c);s=np.where(d>=0,a,c)
            decay=np.where(z>=0,high(np.exp(U(-r*h))),low(np.exp(D(-r*h))))
            kernel=np.where(d>=0,U(-low(np.expm1(D(-s*h)))/s),D(-high(np.expm1(U(-s*h)))/s))
            return U(U(z*decay)+U(d*kernel))
        p,q=-np.ones_like(l),np.ones_like(u)
        end=lambda p,q:(-bound(-l,-p),bound(u,q))
    else:
        if isinstance(b,g.DiffLTC):p,q=b.apriori(*i)
        else:p,q=bounds(b,(np.full_like(l,-np.inf),np.full_like(u,np.inf)),i)
        end=lambda p,q:(-upper(-l,-b.E,q,p,h),upper(u,b.E,q,p,h))
    for j in range(n):p,q=bounds(b,hull(x,end(p,q)),i)
    return end(p,q)
def compare(arg):
    k,p,h,s=arg;b,x,data,_=setup(k,p,s)
    Y=np.load(f'sample_extrema/sample_{k}_{p}_{h}_{s}.npy',allow_pickle=False)
    result=[]
    for n in N:
        a=z=x;worst=out=shrink=t0=t1=0
        for (j,i),(L,H) in zip(data,Y):
            t=time.perf_counter();a=A(b,(a[0]+j,a[1]+j),i,h,n);t0+=time.perf_counter()-t
            t=time.perf_counter();z=outward(b,(D(z[0]+j),U(z[1]+j)) if k=='G' else z,i,h,n);t1+=time.perf_counter()-t
            assert np.isfinite(z).all() and (z[1]>z[0]).all()
            worst=max(worst,float(((z[1]-z[0])/(a[1]-a[0])-1).max()))
            shrink=max(shrink,float((z[0]-a[0]).max()),float((a[1]-z[1]).max()))
            out+=int(((L<z[0]-1e-9)|(H>z[1]+1e-9)).sum())
        result.append([n,worst,out,shrink,t0,t1,t1/t0])
    return ['outward',arg,result]
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool,open('r3.txt','w') as f:
        for func,args in [(reference,[(k,1,h,s) for k in 'DS' for h in (1,7) for s in range(3)]),(compare,[(*c,s) for c in cases for s in range(6)])]:
            for row in pool.map(func,args):print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(func.__name__,time.ctime(),flush=True)
