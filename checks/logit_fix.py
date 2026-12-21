"""Post-test check of the logistic-regression baseline (third review round, Section 6.4).
Reproduces the archived logistic regression of the second run exactly, then recomputes it with a fixed neutral tail feature (1.96)
and standardisation from labelled training market-days only. Windows, settings and all networks are unchanged.
Writes logit_fix.json and logit_fix.txt next to this script. Usage: python checks/logit_fix.py (set PANEL_DIR if the panels are elsewhere)."""
import os, sys, json, pickle
from pathlib import Path
os.environ['SPLIT']='test'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent  # outputs are written next to this script
repo=root.parent
sys.path.insert(0,str(repo/'src'))
DATA=Path(os.environ.get('PANEL_DIR',repo/'data'))  # folder with panel.npz and panel_new.npz (see README)
import numpy as np
import nets as NN
dev_names=NN.N.copy()
test_names=['EUR','AUD','KRW','INR']
NN.N,NN.K=test_names,4
sys.modules['rich.progress']=None  # optional sklearn console display
from design_check import raw, ap, AP
from solver_test import setup
from sklearn.linear_model import LogisticRegression

def panel(test=True, logit=False):
    NN.N=test_names if test else dev_names
    NN.K=len(NN.N)
    path=DATA/('panel_new.npz' if test else 'panel.npz')
    last=NN.FOLDS[-1][-1]
    D=list(raw(path,last,0))
    H=list(NN.data(path,last)) if logit else None
    z=np.load(path)
    cal=z['SPX_d'][z['SPX_y']<=last]
    if test:
        for j,m in enumerate(NN.N):
            b=np.searchsorted(z[m+'_d'],cal,side='right')<60
            assert not D[2][b,j].any()
            D[0][b,j,:3]=(0,0,1.96)
            if logit: H[0][b,j,:6]=0
        if logit: H[0][:,:,9]=H[0][:,:,0].clip(max=0).mean(1,keepdims=True)
    return D,H,z,cal

def ll(P,Y,M):
    return float(-np.where(Y>0,np.log(P.clip(1e-6)),np.log((1-P).clip(1e-6)))[M].mean())

def bootstrap(rows):
    rng=np.random.default_rng(0)
    draws=[]
    for Y,M,C,P in rows:
        n=len(Y)
        def score(p,y,m):
            return np.array([np.mean([AP(y[b,j],p[b,j]) for j,b in enumerate(m.T) if y[b,j].sum()>0]),ll(p,y,m)])
        q=[]
        for _ in range(1000):
            i=(rng.integers(0,n-59,n//60+1)[:,None]+np.arange(60)).ravel()[:n]
            q.append(score(C[i],Y[i],M[i])-score(P[i],Y[i],M[i]))
        draws.append(q)
    draws=np.array(draws)
    return np.percentile(np.concatenate([draws,draws.mean(0,keepdims=True)]),[2.5,97.5],axis=1).transpose(1,2,0)

def compute():
    D,H,z,cal=panel(logit=True)
    with (repo/'results'/'final_r2.pkl').open('rb') as f:
        out=pickle.load(f)
    assert out['markets']==NN.N
    errors=[]
    scores={}
    for version in ['original','fixed']:
        rows=[]
        if version=='fixed':
            for j,m in enumerate(NN.N):
                count=np.searchsorted(z[m+'_d'],cal,side='right')
                H[0][(count>=60)&(count<=500),j,5]=1.96
        for fi,fold in enumerate(NN.FOLDS):
            G,(tr,_,ev)=setup(*D,fold)
            tr,ev=tr.numpy(),ev.numpy()
            Y,M=G[1][ev].numpy(),G[2][ev].numpy()>0
            idx,y,b,R=out['P',fi]
            for a,c in zip((ev,Y,M),(idx,y,b)): np.testing.assert_array_equal(a,c)
            mask=G[2][tr].numpy()>0
            if version=='original':
                X=setup(*H,fold)[0][0].numpy()
            else:
                train=H[0][tr][mask]
                X=((H[0]-train.mean(0))/(train.std(0)+1e-6)).clip(-6,6)
            def features(i):
                return np.concatenate([X[i],np.tile(np.eye(4)[None],(len(i),1,1))],-1)
            model=LogisticRegression(C=.1,max_iter=2000).fit(features(tr)[mask],G[1][tr].numpy()[mask])
            P=model.predict_proba(features(ev).reshape(-1,X.shape[-1]+4))[:,1].reshape(Y.shape)
            if version=='original': errors.append(float(abs(P-R['Logit']).max()))
            rows.append((Y,M,R['cert'],P))
        if version=='original':
            print('max errors',errors)
            if not np.all(np.array(errors)<1e-6):
                sys.exit(f'Original logistic regression not reproduced (max abs differences {errors}); stopped.')
        vals=np.array([[[ap(p,Y,M),ll(p,Y,M)] for p in (P,C)] for Y,M,C,P in rows])
        vals=np.concatenate([vals,vals.mean(0,keepdims=True)])
        delta=vals[:,1]-vals[:,0]
        ci=bootstrap(rows)
        print(version,vals[-1],delta[-1],ci[-1])
        if version=='original':
            np.testing.assert_array_equal(np.c_[delta[-1],ci[-1]].round(4),
                                          [[-.0121,-.0243,.0091],[.0085,.0021,.0152]])
        scores[version]=dict(logit=vals[:,0],cert_minus_logit=delta,ci95=ci)
    scores['change']={k:scores['fixed'][k]-scores['original'][k] for k in ['logit','cert_minus_logit']}
    labels=[f'{b+1}-{c}' for a,b,c in NN.FOLDS]+['mean']
    data=dict(windows=labels,metrics=['AP','log_loss'],max_abs_errors=errors,**scores)
    (root/'logit_fix.json').write_text(json.dumps(data,default=lambda a:a.tolist(),indent=2,allow_nan=False),encoding='utf8')
    lines=[f'Max abs prediction errors {errors}','Pairs: AP, log loss. Change = fixed - original. CI95 for cert - Logit.']
    for v,stats in scores.items():
        for i,label in enumerate(labels):
            lines.append(v+' '+label+' '+' '.join(k+' '+' '.join(f'{x:+.9f}' for x in a[i].flatten()) for k,a in stats.items()))
    (root/'logit_fix.txt').write_text('\n'.join(lines),encoding='utf8')

if __name__=='__main__': compute()
