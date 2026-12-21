"""Robustness check of the corrected logistic regression (Section 6.4): until the euro has 250 records, its volatility
estimate is initialised with later returns, and the common-shock feature passes this to the other markets. The euro's
contribution to that feature is set to zero on these days and only the logistic regression is refitted. Reproduces the
corrected version of logit_fix.json first. Writes logit_common_shock.json and .txt next to this script.
Usage: python checks/logit_common_shock.py (set PANEL_DIR if the panels are elsewhere)."""
import sys, os, pickle, json
from pathlib import Path
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']='-1'
root=Path(__file__).resolve().parent
repo=root.parent
from logit_fix import NN, np, panel, setup, ap, ll, bootstrap, LogisticRegression

def compute():
    ref=json.loads((root/'logit_fix.json').read_text(encoding='utf8'))['fixed']
    D,H,z,cal=panel(logit=True)
    with (repo/'results'/'final_r2.pkl').open('rb') as f:
        out=pickle.load(f)
    assert out['markets']==NN.N
    A=H[0]
    for j,m in enumerate(NN.N):
        count=np.searchsorted(z[m+'_d'],cal,side='right')
        A[(count>=60)&(count<=500),j,5]=1.96
    labels=[f'{b+1}-{c}' for a,b,c in NN.FOLDS]+['mean']
    data=dict(windows=labels,metrics=['AP','log_loss'])
    counts=[]
    for version in ['fixed','new']:
        if version=='new':
            early=np.searchsorted(z['EUR_d'],cal,side='right')<250
            j=NN.N.index('EUR')
            assert not D[2][early,j].any()
            parts=A[:,:,0].clip(max=0)
            parts[early,j]=0
            shock=parts.mean(1,keepdims=True)
            diff=abs(A[:,:,9]-shock)
            assert not diff[~early].any()
            data['max_abs_raw_change']=float(diff.max())
            A[:,:,9]=shock
        rows=[]
        for fi,fold in enumerate(NN.FOLDS):
            G,(tr,_,ev)=setup(*D,fold)
            tr,ev=tr.numpy(),ev.numpy()
            Y,M=G[1][ev].numpy(),G[2][ev].numpy()>0
            idx,y,b,R=out['P',fi]
            for a,c in zip((ev,Y,M),(idx,y,b)): np.testing.assert_array_equal(a,c)
            mask=G[2][tr].numpy()>0
            if version=='new': counts.append(int(np.count_nonzero(diff[tr][mask])))
            train=A[tr][mask]
            X=((A-train.mean(0))/(train.std(0)+1e-6)).clip(-6,6)
            def features(i):
                return np.concatenate([X[i],np.tile(np.eye(4)[None],(len(i),1,1))],-1)
            model=LogisticRegression(C=.1,max_iter=2000).fit(features(tr)[mask],G[1][tr].numpy()[mask])
            P=model.predict_proba(features(ev).reshape(-1,X.shape[-1]+4))[:,1].reshape(Y.shape)
            rows.append((Y,M,R['cert'],P))
        vals=np.array([[[ap(p,Y,M),ll(p,Y,M)] for p in (P,C)] for Y,M,C,P in rows])
        vals=np.concatenate([vals,vals.mean(0,keepdims=True)])
        if version=='fixed':
            err=abs(vals[:4,0]-np.array(ref['logit'])[:4])
            data['fixed_abs_errors']=err
            print('fixed errors',err,flush=True)
            if not (err<1e-9).all():
                sys.exit(f'Corrected logistic regression not reproduced (abs errors {err.tolist()}); stopped.')
        ci=np.array(ref['ci95']) if version=='fixed' else bootstrap(rows)
        data[version]=dict(logit=vals[:,0],cert_minus_logit=vals[:,1]-vals[:,0],ci95=ci)
    data['changed_train_market_days']=counts
    data['change']={k:data['new'][k]-data['fixed'][k] for k in ['logit','cert_minus_logit']}
    (root/'logit_common_shock.json').write_text(json.dumps(data,default=lambda a:a.tolist(),indent=2,allow_nan=False),encoding='utf8')
    lines=['Pairs: AP, log loss. Change = new - fixed. CI95 for cert - Logit (fixed CI from logit_fix.json).',
           f"fixed max errors {err.max(0)}, changed labelled train market-days {counts}, max raw change {data['max_abs_raw_change']}"]
    for v in ['fixed','new','change']:
        for i,label in enumerate(labels):
            lines.append(v+' '+label+' '+' '.join(k+' '+' '.join(f'{x:+.12f}' for x in a[i].flatten()) for k,a in data[v].items()))
    (root/'logit_common_shock.txt').write_text('\n'.join(lines),encoding='utf8')

if __name__=='__main__': compute()
