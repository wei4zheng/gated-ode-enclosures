import sys,json,numpy as np
sys.path.insert(0,'../src')
from network_example import make
rows=[]
for q in [.5,.95]:
 nets=[]
 for seed in range(4):
  rng=np.random.default_rng(seed)
  P=make(rng,20,8,q,ru=0,rl=.1)
  nets.append(dict(**P,x=rng.normal(size=(20,8)),J=np.tanh(rng.normal(size=(30,20,8)))))
 A,B,W,a,b,x,J=[np.stack([p[k] for p in nets]) for k in ['A','B','W','ll','lh','x','J']]
 Wp,Wm=W.clip(min=0),W.clip(max=0)
 def drive(l,u):
  y,z=l+B[:,None],u+B[:,None]
  return np.stack([np.tanh(A@(y@Wp+z@Wm)),np.tanh(A@(z@Wp+y@Wm))])
 def rhs(X):
  return drive(*X)-np.where(X>=0,[b,a],[a,b])*X
 X0=np.stack([x-.05,x+.05])
 def ref(N):
  X=X0.copy()
  d=H/N
  for jump in J.swapaxes(0,1):
   X+=jump
   for i in range(N):
    f=rhs(X);g=rhs(X+d/2*f);k=rhs(X+d/2*g)
    X+=d/6*(f+2*g+2*k+rhs(X+d*k))
    if (i+1)%(N//4)==0: yield X.copy()
 def alg(n):
  X=X0.copy()
  s=H/n
  e=np.exp(-s*np.array([b,a]));w=(1-e)/[b,a]
  for jump in J.swapaxes(0,1):
   X+=jump
   for i in range(n):
    v=X*np.where(X>=0,e,e[::-1])
    Y=v+[-w[1],w[1]]
    for _ in range(6):
     F=drive(np.minimum(X[0],Y[0]),np.maximum(X[1],Y[1]))
     Y=v+F*np.where(F>=0,w,w[::-1])
    X=Y
    yield X.copy()
 for H in [.1,.5,1,3]:
  N=max(128,int(256*H))
  coarse,fine=[np.array(list(ref(t))) for t in [N,2*N]]
  for n in [1,4]:
   Z=np.array(list(alg(n)))
   ix=slice(4//n-1,None,4//n)
   gap=(Z-fine[ix])*np.array([-1,1])[None,:,None,None,None]
   for i in range(4):
    D=1+b[i].max()*(max(5,abs(x[i]).max()+.05)+1/(-np.expm1(-.2*H)))
    eta=(b[i]-a[i]).max()
    bound=(2*D*q+eta/.4)*H/n/(1-q)
    delta=abs(gap[:,:,i]).max()
    rows.append(dict(q=q,H=H,n=n,seed=i,D=D,eta=eta,bound=bound,delta=delta,ratio=delta/bound,margin=gap[:,:,i].min(),reference_steps=N,change=abs(coarse[ix,:,i]-fine[ix,:,i]).max()))
  print(q,H,flush=True)
json.dump(rows,open('T3.json','w'),indent=2)

