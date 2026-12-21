import numpy as np,json,re,sys
sys.path.insert(0,'../src')
import network_example as ne,second_order as so
t=json.load(open('T4.json'))
old=open('../results/second_order.txt',encoding='utf-8-sig').readlines()
for i in range(1,5):
 q=.5 if i<=2 else .95
 vals=[f"{z['first' if i%2 else 'second']:.2e}" for z in t if z['q']==q and z['n']<=64]
 assert vals==re.findall(r'\d\.\d+e[+-]\d+',old[i])
for q in [.5,.95]:
 rng=np.random.default_rng(1)
 P=ne.make(rng,20,8,q,ru=0,rl=0)
 l=u=rng.normal(size=(20,8))
 D=2
 for j in range(200):
  J=np.tanh(rng.normal(size=l.shape));l,u=l+J,u+J
  D=max(D,1+np.max(P['lh']*np.maximum(abs(l),abs(u))))
  l,u=so.step2(l,u,1,P)
 for z in t:
  if z['q']==q:
   assert z['D']==D
   if z['n']==1: assert abs(z['second']-(u-l).max())<1e-12
   w=q*.2
   z['C']=w*(z['Lambda']+w+w*D)
   z['limit']=min(5,(1-q)*.2/(2*z['C']))
   z['meets']=bool(1/z['n']<=z['limit'])
 print(q,D,next(r['limit'] for r in t if r['q']==q))
json.dump(t,open('T4.json','w'),indent=2)
R=json.load(open('T3.json'))
print(min(t['margin'] for t in R),max(t['change'] for t in R),max(t['ratio'] for t in R))
assert len(R)==64 and all(r['margin']>0 and r['ratio']<1 and r['reference_steps']>=128 for r in R)

