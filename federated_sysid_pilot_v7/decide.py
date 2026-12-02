import hashlib,json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from threadpoolctl import threadpool_limits
from native import OUT
from config import TRAIN,CAL
SCORES=['Complement','MMD','XinSelect','IF_prior','v4','Binary','Regression','Rank']
def main():
    c=pd.read_csv(OUT/'cases.csv')
    f=np.load(OUT/'features.npy'); baseline=np.load(OUT/'baseline_scores.npy')
    label=pd.read_csv(OUT/'dev_gain.csv').set_index('case')
    train=c[c.split=='fit']; ids=train.case.to_numpy()
    assert set(train.target)==set(TRAIN) and set(c[c.split=='cal'].target)==set(CAL)
    assert set(label.index)==set(c.query("split!='test'").case)
    scores=np.zeros((len(c),3,len(SCORES))); scores[:,:,:5]=baseline[:,:,:5]
    pairs=np.concatenate([g.case.to_numpy()[np.asarray(np.triu_indices(len(g),1)).T] for _,g in train.groupby(['target','rep','dose'])])
    models={}
    for a,axis in enumerate('pqr'):
        y=label.loc[ids,axis].to_numpy()
        sc=StandardScaler().fit(f[ids,a]); z=sc.transform(f[:,a])
        binary=LogisticRegression(C=1,max_iter=500).fit(z[ids],y>0)
        reg=Ridge(alpha=1).fit(z[ids],y)
        direction=label.loc[pairs[:,0],axis].to_numpy()-label.loc[pairs[:,1],axis].to_numpy()
        d=z[pairs[:,0]]-z[pairs[:,1]]
        ok=direction!=0
        rank=LogisticRegression(C=1,fit_intercept=False,max_iter=500).fit(np.r_[d[ok],-d[ok]],np.r_[direction[ok],-direction[ok]]>0)
        scores[:,a,5]=binary.predict_proba(z)[:,1];scores[:,a,6]=reg.predict(z);scores[:,a,7]=rank.decision_function(z)
        models[axis]=dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),binary=[binary.coef_.tolist(),binary.intercept_.tolist()],
            reg=[reg.coef_.tolist(),float(reg.intercept_)],rank=rank.coef_.tolist())
    np.save(OUT/'scores.npy',scores)
    (OUT/'estimators.json').write_text(json.dumps(models,indent=2))
    decisions=[]; calibration=[]
    for pool in ['all','rich','no_yaw']:
        cc=c if pool=='all' else c[c.relation==pool]
        gcal=list(cc[cc.split=='cal'].groupby(['target','rep','dose']))
        for a,axis in enumerate('pqr'):
            residual=[]
            for _,g in gcal:
                pred=scores[g.case,a,6]
                top=g.case.to_numpy()[pred==max(pred)]
                residual.append(pred.max()-label.loc[top,axis].mean())
            order=min(len(residual),int(np.ceil(.9*(len(residual)+1))))
            discount=max(0.,np.sort(residual)[order-1])
            calibration.append((pool,axis,len(residual),discount))
            for (target,rep,dose),g in cc[cc.split=='test'].groupby(['target','rep','dose']):
                ii=g.case.to_numpy()
                top={s:ii[scores[ii,a,j]==scores[ii,a,j].max()] for j,s in enumerate(SCORES)}
                top['Random']=ii; top['Personal']=ii; top['XinWLS']=top['XinSelect']
                top['Reg_positive']=top['Regression']; top['Reg_lower']=top['Regression']
                for method,chosen in top.items():
                    k={'Personal':2,'XinWLS':3}.get(method,1)
                    reject=method in ['Reg_positive','Reg_lower'] and scores[chosen[0],a,6]<=(discount if method=='Reg_lower' else 0)
                    decisions.append((pool,target,rep,dose,axis,method,k,bool(reject),','.join(map(str,chosen))))
    pd.DataFrame(decisions,columns=['pool','target','rep','dose','axis','method','weight_id','reject','chosen']).to_csv(OUT/'decisions.csv',index=False)
    pd.DataFrame(calibration,columns=['pool','axis','n','discount_rad_s']).to_csv(OUT/'calibration.csv',index=False)
    files=['scores.npy','weights.npy','estimators.json','cases.csv','calibration.csv','decisions.csv','dev_gain.csv','baseline_scores.npy','features.npy']
    (OUT/'decision_lock.json').write_text(json.dumps({k:hashlib.sha256((OUT/k).read_bytes()).hexdigest() for k in files},indent=2))
if __name__=='__main__':
    with threadpool_limits(1):main()
