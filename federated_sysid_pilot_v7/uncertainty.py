"""Selection-aware one-sided margin using out-of-device errors; no held-out flight labels in fitting."""
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from native import OUT
from config import TRAIN
from threadpoolctl import threadpool_limits

def main():
    c=pd.read_csv(OUT/'cases.csv')
    f=np.load(OUT/'features.npy')
    mu=np.load(OUT/'scores.npy')[:,:,6]
    label=pd.read_csv(OUT/'dev_gain.csv').set_index('case')
    train=c[c.split=='fit']; tr=train.case.to_numpy()
    sq=np.empty_like(mu); model={}
    for a,axis in enumerate('pqr'):
        err=pd.Series(index=tr,dtype=float)
        for d in TRAIN:
            fit=train[(train.target!=d)&(train.donor!=d)].case
            val=train[train.target==d].case
            sc=StandardScaler().fit(f[fit,a])
            r=Ridge(alpha=1).fit(sc.transform(f[fit,a]),label.loc[fit,axis])
            err.loc[val]=np.abs(label.loc[val,axis].to_numpy()-r.predict(sc.transform(f[val,a])))
        sc=StandardScaler().fit(f[tr,a]); z=sc.transform(f[:,a])
        r=Ridge(alpha=1).fit(z[tr],np.log(err.loc[tr].to_numpy()+1e-8))
        sq[:,a]=np.exp(r.predict(z))
        model[axis]=dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=r.coef_.tolist(),intercept=r.intercept_)
    cuts=[]; actions=[]
    for pool in ['all','rich','no_yaw']:
        cc=c if pool=='all' else c[c.relation==pool]
        for a,axis in enumerate('pqr'):
            def groups(split):
                for key,g in cc[cc.split==split].groupby(['target','rep','dose']):
                    v=mu[g.case,a]; ids=g.case.to_numpy()[v==v.max()]
                    yield key,v.max(),sq[ids,a].mean(),ids
            vals=list(groups('cal'))
            qq=np.sort([(m-label.loc[i,axis].mean())/s for _,m,s,i in vals])
            q=max(0.,qq[min(len(qq),int(np.ceil(.9*(len(qq)+1))))-1])
            n=sum(m>q*s for _,m,s,_ in vals)
            pred=np.sort([m for _,m,s,_ in vals])
            threshold=(pred[-n]+pred[-n-1])/2 if 0<n<len(vals) else (np.inf if n==0 else -np.inf)
            cuts.append((pool,axis,q,n,threshold))
            for (t,rep,dose),m,s,_ in groups('test'):
                for name,action in [('Reg_scaled',m>q*s),('Reg_matched',m>threshold)]:
                    actions.append((t,pool,axis,rep,dose,name,not action,m,s,q*s))
    pd.DataFrame(cuts,columns=['pool','axis','ratio_q','cal_accept','matched_threshold']).to_csv(OUT/'uncertainty_cuts.csv',index=False)
    (OUT/'scale_model.json').write_text(json.dumps(model,indent=2))
    decisions=pd.DataFrame(actions,columns=['target','pool','axis','rep','dose','gate','reject_new','predicted_U','error_scale','margin'])
    decisions.to_csv(OUT/'uncertainty_actions.csv',index=False)
    ref=pd.read_csv(OUT/'group_results.csv').query("method=='Regression'")
    z=decisions.merge(ref,on=['target','pool','axis','rep','dose'],validate='many_to_one')
    mask=z.reject_new
    z['correct_reject']=mask&z.all_bad; z['false_reject']=mask&~z.all_bad
    z.loc[mask,'regret']+=z.loc[mask,'U'];z.loc[mask,['U','negative']]=0
    z.loc[mask,'mse']=z.loc[mask,'local_rmse']**2
    z['correct']=mask==z.all_bad
    z.groupby(['controller','axis','pool','gate']).agg(mean_gain=('U','mean'),negative=('negative','mean'),
        regret=('regret','mean'),accuracy=('correct','mean'),correct_reject=('correct_reject','sum'),false_reject=('false_reject','sum'),
        rmse=('mse',lambda a:np.sqrt(a.mean()))).to_csv(OUT/'uncertainty.csv')
if __name__=='__main__':
    with threadpool_limits(1):main()
