import json,sys,numpy as np
from mpmath import mp
mp.dps=50
M=mp.mpf
T=[]
for c in [1,-.5,2]:
 for h in [1,.25,.05]:
  s=M(str(h));e=mp.exp(-s);k=1-e
  l=u=(M(c),M(0));err=width=M(0)
  for j in range(1,201):
   p=(-1,-1);b=(1,1)
   def end(x,d): return tuple(e*v+k*w for v,w in zip(x,d))
   for _ in range(3):
    p=(0,mp.tanh(2*min(l[0],end(l,p)[0])))
    b=(0,mp.tanh(2*max(u[0],end(u,b)[0])))
   l,u=end(l,p),end(u,b)
   assert l[0]==u[0] and 0<=u[1]-l[1]<=2*abs(c)*s
   err=max(err,abs(u[0]-c*mp.exp(-j*s)));width=max(width,u[1]-l[1])
  T.append(dict(c=c,h=h,width=float(width),bound=2*abs(c)*h,error=float(err)))
def scalar(n,H,W,it):
 e=mp.exp(-M(H)/n);k=1-e
 g=lambda x:mp.tanh(M(W)*x)
 l=u=y=M('.5')
 for _ in range(n):
  p,b=-1,1
  for i in range(it):
   p,b=g(min(l,e*l+k*p)),g(max(u,e*u+k*b))
  v=e*y+k*g(y);y=e*y+k*(g(y)+g(v))/2
  l,u=e*l+k*p,e*u+k*b
 return dict(lower=l,upper=u,predict=v,point=y)
A=[scalar(n,7,'.015',4) for n in [1,4,16]]
B=scalar(1,1,'.1',2)
slope=B['upper']-M('.5')
sigma=slope*M('.1')/mp.cosh(M('.05'))**2
B.update(slope=slope,sigma=sigma,U2=B['predict']+sigma*mp.exp(-1),exact_bound=mp.exp('-.9')/2)
assert A[1]['point']>A[2]['upper'] and B['exact_bound']<B['U2']<B['point']<B['upper']
R=[json.loads(z) for z in open('../benchmarks/r3.txt',encoding='utf-8-sig') if z.startswith('[')]
F=np.array([z for k,c,t in R if k=='mp' for z in t])
O=np.array([z for k,c,t in R if k=='outward' for z in t])
S=dict(max_abs=F[:,0].max(),inward=F[:,2].max(),relative=F[:,1].max(),growth=O[:,1].max(),escapes=O[:,2].sum(),cost=O[:,5].sum()/O[:,4].sum(),count=len(O))
sys.path.insert(0,'../src')
import network_example as ne
checks=[]
for q in [.5,.95,3]:
 for seed in range(8):
  rng=np.random.default_rng(seed);P=ne.make(rng,20,8,q)
  rates=np.stack([ne.draw(rng,P)[0] for _ in range(20)])
  checks.append(dict(q=q,seed=seed,q_actual=abs(P['W']).sum(0).max()/.2,minimum=P['ll'].min(),clipped=int((P['lam']*.9<.2).sum()),outside=int(((rates<P['ll'])|(rates>P['lh'])).sum())))
print(A,B,S,sum(x['clipped'] for x in checks))
json.dump(dict(T1=T,A=A,B=B,T5=S,T7=checks),open('examples.json','w'),indent=2,default=str)
