import sys,json,numpy as np
sys.path.insert(0,'../src')
import network_example as ne,second_order as so
def exact(A,H,V): return A@V
ne.row_max=so.row_max=exact
rows=[]
for q in (.95,.5):
 for j in range(9):
  n=2**j
  rng=np.random.default_rng(1)
  P=ne.make(rng,20,8,q,ru=0,rl=0)
  assert np.array_equal(P['Al'],P['Ah'])
  x=rng.normal(size=(20,8))
  L=P['lam']
  D=1+np.max(L*abs(x))
  l,u,a,b=[x.copy() for _ in range(4)]
  peak=0
  for J in np.tanh(rng.normal(size=(200,20,8))):
   l,u,a,b=[z+J for z in (l,u,a,b)]
   D=max(D,1+(L*np.maximum(abs(l),abs(u))).max())
   for _ in range(n):
    l,u=ne.step(l,u,1/n,P,'ours')
    a,b=so.step2(a,b,1/n,P)
    peak=max(peak,(u-l).max())
  r=dict(q=q,n=n,Lambda=L.max(),D=D,peak=peak,first=(u-l).max(),second=(b-a).max())
  for k in ('first','second'): r[k+'_order']=np.log2(rows[-1][k]/r[k]) if j else None
  rows.append(r)
  print(r,flush=True)
  json.dump(rows,open('T4.json','w'),indent=2)
