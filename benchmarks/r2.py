from r1 import *
import ctypes,random,platform,winreg
from second_order import step2
from stronger_baselines import emb_exp
clock=time.perf_counter
def cpu():
    a,b,c=[ctypes.c_ulonglong() for _ in range(3)]
    assert ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref,(a,b,c)))
    return a.value,b.value+c.value
def load():
    i,t=cpu();time.sleep(1);j,u=cpu()
    return 100*(1-(j-i)/(u-t))
def tests(k,n):
    b,x,data,_=setup(k,.95 if k=='G' else 1,3,n)
    j,i=data[0];x=(x[0]+j,x[1]+j)
    def V():
        z,t,_=verify(b,x,i,1)
        assert z is not None
        return z
    def emb():
        z=x
        if k=='G':
            for _ in range(100):z=emb_exp(*z,.01,b)
        else:
            for _ in range(100):z=g.enclose(b,*z,*i,.01,frozen=True)
        return z
    m=(x[0]+x[1])/2
    fs={'A3':lambda:A(b,x,i,1,3),'A6':lambda:A(b,x,i,1,6),'V':V,'eq19':emb,'ranges':lambda:gates(b,x,i)}
    if k=='G':
        fs['RK4']=lambda:graph.flow(m,1,b['lam'],b['A'],b,1)
        fs['second']=lambda:step2(*x,1,b)
        W=b['W']; L,H=b['Al'],b['Ah']
        def linear():return ((x[0]+x[1])/2+b['B'])@W+(x[1]-x[0])/2@abs(W)
        v=linear();idx=np.argsort(-v,0);rem=1-L.sum(1)
        def allocate():
            out=L@v
            for d in range(8):
                c=(H-L)[:,idx[:,d]]
                add=np.clip(rem[:,None]-(np.cumsum(c,1)-c),0,c)
                out[:,d]+=(add*v[idx[:,d],d]).sum(1)
            return out
        fs.update(linear=linear,sort=lambda:np.argsort(-v,0),allocate=allocate,multiply=lambda:b['A']@(m+b['B'])@W)
    else:
        y=m[None,:];I=((i[0]+i[1])/2)[None,:]
        fs['RK4']=lambda:g.rk4(b,y,I,1,1)
        p,q=gates(b,x,i)
        fs['flowpair']=lambda:(g.flow(x[0],1,b.E,p,q),g.flow(x[1],1,b.E,q,p))
        fs['rhs']=lambda:b.rhs(y,I)
    return fs,verify(b,x,i,1)[1]
def measure(f,count):
    for _ in range(20):f()
    times=[]
    for _ in range(count):
        t=clock();f();times.append(1000*(clock()-t))
    return list(np.percentile(times,[25,50,75]))
def resume400():
    # Time-limited continuation after the first full embedding measurement.
    fs,_=tests('G',400)
    rows=[json.loads(line) for line in open('r2.txt')]
    values={m:[r[5] for r in rows if r[:4]==['round','G',400,m]] for m in fs}
    assert values['eq19']
    rng=random.Random(20261221)
    with open('r2.txt','a') as out:
        def log(*a):print(json.dumps(a),file=out,flush=True)
        log('resume','G',400,'60 minute limit; eq19 first round only',time.ctime())
        active=[m for m in fs if m!='eq19']
        for r in range(6):
            rng.shuffle(active)
            for m in active:
                if len(values[m])>r:continue
                v=measure(fs[m],100)
                log('round','G',400,m,r+1,v)
                values[m].append(v)
            if r==2:
                active=[m for m in active if np.ptp(np.array(values[m])[:3,1])>.2*min(v[1] for v in values[m][:3])]
        log('summary','G',400,{m:list(np.median(v,0)) for m,v in values.items()},time.ctime())
        log('end',load(),time.ctime())
if __name__=='__main__':
    if '--resume400' in sys.argv:
        resume400()
        sys.exit()
    rng=random.Random(20261220)
    with open('r2.txt','w') as out:
        def log(*a):print(json.dumps(a),file=out,flush=True)
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            log('machine',winreg.QueryValueEx(key,'ProcessorNameString')[0],platform.python_version(),np.__version__,load(),time.ctime())
        for n,k in [(n,k) for k in 'DSG' for n in ((20,50,100,200,400) if k=='G' else (16,32,64,128,256))]:
            fs,trials=tests(k,n);count=100 if n>=100 else 300
            active=list(fs);values={m:[] for m in fs}
            log('start',k,n,trials,count,time.ctime())
            for r in range(6):
                rng.shuffle(active)
                for name in active:
                    a=measure(fs[name],count)
                    log('round',k,n,name,r+1,a)
                    values[name].append(a)
                if r==2:
                    active=[m for m in active if np.ptp(np.array(values[m])[:,1])>.2*min(v[1] for v in values[m])]
            log('summary',k,n,{m:list(np.median(v,0)) for m,v in values.items()},time.ctime())
            print(k,n,time.ctime(),flush=True)
        log('end',load(),time.ctime())
