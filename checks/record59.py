"""Post-test check of the 60th record of each market (third review round, Section 6.4): its scale and tail quantile used the first
61 returns. Quantifies the change of the three inputs and of the standardisation; no network is retrained.
Writes record59.json and record59.txt next to this script. Usage: python checks/record59.py"""
import sys
sys.dont_write_bytecode=True
from logit_fix import NN, panel, root, setup, np, json
from datetime import date

def day(d):
    return date.fromordinal(int(d)).isoformat()

def features(r,n):
    sd=r[:n].std()
    q=np.quantile(r[:n],.025)
    v=np.clip(r[59]/sd,-8,8)
    return np.array([v,abs(v),np.clip(-q/sd,0,8)],float)

def stats(x):
    return x.mean((0,1))[:3],x.std((0,1))[:3]+1e-6

def analyze(test):
    D,_,z,cal=panel(test)
    x=D[0]
    corrected=x.copy()
    records={}
    for j,m in enumerate(NN.N):
        r,d=z[m+'_r'],z[m+'_d']
        a,b=features(r,60),features(r,61)
        ix=np.flatnonzero(np.searchsorted(d,cal,side='right')==60)
        for i in ix: np.testing.assert_array_equal(x[i,j,:3],b.astype('f'))
        corrected[ix,j,:3]=a
        records[m]=dict(date=day(d[59]),days=[day(cal[i]) for i in ix],indices=ix,
                        r60=a,r61=b,delta=a-b)
    folds=[]
    for fold in NN.FOLDS:
        G,(tr,_,_)=setup(*D,fold)
        tr=tr.numpy()
        ends=tr[D[2][tr].any(1)]
        windows=ends[:,None]+np.arange(-59,1)
        mu,sd=stats(x[tr])
        new_mu,new_sd=stats(corrected[tr])
        def relative(a,b):
            return (a.astype(float)-b)/b
        def shift(a,b):
            u,s=stats(a.astype(float))
            v,t=stats(b.astype(float))
            return dict(mean_relative=relative(v,u),sd_relative=relative(t,s))
        info={}
        for j,(m,row) in enumerate(records.items()):
            ix=row['indices']
            one=x[tr].copy()
            hit=np.isin(tr,ix)
            one[hit,j,:3]=corrected[tr[hit],j,:3]
            changed=((corrected[ix,j,:3]-new_mu)/new_sd).clip(-6,6)
            info[m]=dict(in_train=bool(hit.any()),samples=int(np.isin(windows,ix).any(1).sum()),
                         delta_sd=row['delta']/sd,clamped_delta=changed-G[0].numpy()[ix,j,:3],
                         isolated_float64=shift(x[tr],one))
        folds.append(dict(fold=fold,train=[day(cal[tr[0]]),day(cal[tr[-1]])],samples=len(ends),
                          markets=info,mean=mu,sd=sd,new_mean=new_mu,new_sd=new_sd,
                          mean_relative=relative(new_mu,mu),sd_relative=relative(new_sd,sd),
                          float64=shift(x[tr],corrected[tr])))
    return dict(records=records,windows=folds)

if __name__=='__main__':
    data=dict(features=['r/sd','abs(r/sd)','clip(-q/sd,0,8)'],direction='60 minus 61',
              test=analyze(True),development=analyze(False))
    (root/'record59.json').write_text(json.dumps(data,default=lambda a:a.tolist(),indent=2,allow_nan=False),encoding='utf8')
    def fmt(a): return ' '.join(f'{v:+.9g}' for v in a)
    lines=['Order: r/sd, abs(r/sd), clip(-q/sd,0,8). Delta = r[:60] minus r[:61]. Relative = delta / original.']
    for group in ['test','development']:
        lines.append(group)
        for m,r in data[group]['records'].items():
            lines.append(f"{m} {r['date']} aligned={r['days']} 60={fmt(r['r60'])} 61={fmt(r['r61'])} delta={fmt(r['delta'])}")
        for w in data[group]['windows']:
            lines.append(f"fold={w['fold']} train={w['train']} labelled days={w['samples']}")
            for k in ['mean_relative','sd_relative']:
                lines.append(f"{k} setup={fmt(w[k])} float64={fmt(w['float64'][k])}")
            for m,v in w['markets'].items():
                lines.append(f"{m} train={v['in_train']} samples={v['samples']} delta_sd={fmt(v['delta_sd'])}")
    (root/'record59.txt').write_text('\n'.join(lines),encoding='utf8')
