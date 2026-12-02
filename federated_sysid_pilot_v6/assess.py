import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
from arx import design
from native import OUT
from config import HOLD,BASE,DEVELOP,TASKS

SCORES=['target_only','donor_only','complement','risk']
METHODS=['Local','Full','Personal','Complement','Risk','Dual']
def main():
    for name in ['lock','value_lock']:
        for path,h in json.loads((OUT/(name+'.json')).read_text()).items():
            assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==h
    labels=pd.read_csv(OUT/'development_labels.csv')
    c=pd.read_csv(OUT/'cases.csv')
    assert set(c.loc[labels.case,'target'])==set(DEVELOP)
    c=c[c.target.isin(HOLD)].reset_index(drop=True)
    c['controller']=np.where(c.target.str.endswith('_alt'),'alt','base')
    c['body']=c.target.str.split('_').str[0]
    assert c.donor.isin(BASE).all() and c.body.ne(c.donor).all()
    s=pd.read_csv(OUT/'value_scores.csv').set_index('case').loc[c.case].reset_index(drop=True)
    c[SCORES]=s[SCORES]
    switch=np.column_stack([s.complement>=.5,s.risk>.5,s.dual_accept])
    assert np.array_equal(switch[:,2],switch[:,0]&switch[:,1])
    f=pd.read_csv(OUT/'flights.csv')
    assert f.groupby('seed').split.nunique().max()==1
    w=np.load(OUT/'coefficients.npy',mmap_mode='r')
    raw=np.load(OUT/'test.npy',mmap_mode='r')
    flight=np.empty((len(c),60,3,3))
    maxerr=0.
    refs={}
    for t,g in c.groupby('target'):
        ids=f.query("split=='test' and device==@t").row
        refs[t]=ids.to_numpy()
        x,y=design(raw[ids]); z=np.concatenate([x,y],axis=-1)
        gram=(z.transpose(0,2,1)@z/x.shape[1]).reshape(60,-1)
        for ii in np.array_split(g.index,6):
            weights=w[c.loc[ii,'case']]
            a=np.concatenate([weights,np.broadcast_to(-np.eye(3),(len(ii),3,3,3))],axis=2)
            quad=np.einsum('bmia,bmja->ijbma',a,a).reshape(39**2,-1)
            flight[ii]=(gram@quad).reshape(60,len(ii),3,3).transpose(1,0,2,3)
            direct=((x@weights[0,1]-y)**2).mean(axis=1)
            maxerr=max(maxerr,float(abs(direct-flight[ii[0],:,1,:]).max()))
    assert maxerr<1e-12 and flight.min()>=0
    np.save(OUT/'per_flight_base_mse.npy',flight)
    np.savez(OUT/'test_index.npz',cases=c.case,**refs)
    mean=flight.mean(1)
    rms=np.sqrt(mean[:,:,2])
    gain=100*(1-rms[:,1]/rms[:,0])
    assert not (gain==0).any()
    c['shared_gain_pct']=gain
    c['local_rmse']=rms[:,0];c['full_rmse']=rms[:,1];c['personal_rmse']=rms[:,2]
    c['dual_accept']=switch[:,2]
    c.to_csv(OUT/'heldout_cases.csv',index=False)
    policy=np.concatenate([mean,np.repeat(mean[:,1:2],3,axis=1)],axis=1)
    policy[:,3:,2]=np.where(switch,mean[:,1:2,2],mean[:,:1,2])
    performance=[]; ranking=[]; selected=[]; worst=[]
    for ctrl,g0 in c.groupby('controller'):
        for target,g1 in [('all',g0),*g0.groupby('body')]:
            for rel,g in [('all',g1),*g1.groupby('relation')]:
                ii=g.index.to_numpy()
                truth=gain[ii]>0
                for col in SCORES:
                    score=g[col]
                    ranking.append([ctrl,target,rel,col,len(ii),truth.mean(),roc_auc_score(truth,score),
                        average_precision_score(truth,score),spearmanr(score,gain[ii]).statistic])
                    keys=['target','rep','dose']
                    best=g.groupby(keys)[col].transform('max')
                    top=g.loc[score==best].groupby(keys).shared_gain_pct.agg(['mean',lambda z:(z>0).mean()])
                    group_gain=g.groupby(keys).shared_gain_pct
                    selected.append([ctrl,target,rel,col,len(top),top.iloc[:,0].mean(),top.iloc[:,1].mean(),
                        group_gain.mean().mean(),(group_gain.max()-top.iloc[:,0]).mean()])
                for j,m in enumerate(METHODS):
                    e=policy[ii,j]
                    r=np.sqrt(e.mean(0))
                    loss=100*(np.sqrt(e[:,2])/rms[ii,0]-1)
                    harm=np.maximum(loss,0)
                    order=np.argsort(-harm)
                    counts=[np.nan]*2
                    if m in ['Full','Complement','Risk','Dual']:
                        ok=np.ones(len(ii),bool) if j==1 else switch[ii,j-3]
                        counts=[int((ok&truth).sum()),int((~ok&~truth).sum())]
                    performance.append([ctrl,target,rel,m,len(ii),int(truth.sum()),int((~truth).sum()),*counts,np.sqrt(e.mean()),*r,
                        int((loss>0).sum()),harm.max(),harm[order[:int(np.ceil(.05*len(ii)))]].mean()])
                    if target=='all' and rel=='all':
                        for k in order[:5]:
                            a=c.loc[ii[k]]
                            worst.append([ctrl,m,a['case'],a['body'],a['donor'],a['dose'],a['relation'],a['rep'],loss[k],rms[ii[k],0],np.sqrt(e[k,2])])
    pd.DataFrame(performance,columns=['controller','target','relation','method','n','useful','harmful','useful_kept','harm_blocked','rmse_all','p','q','r','negative','worst_pct','tail5_pct']).to_csv(OUT/'performance.csv',index=False)
    pd.DataFrame(ranking,columns=['controller','target','relation','score','n','benefit_prevalence','auc','ap','spearman']).to_csv(OUT/'prediction.csv',index=False)
    pd.DataFrame(selected,columns=['controller','target','relation','score','sets','selected_gain','selected_beneficial','random_gain','oracle_regret_pp']).to_csv(OUT/'donor_ranking.csv',index=False)
    pd.DataFrame(worst,columns=['controller','method','case','target','donor','dose','relation','rep','loss_pct','local_r','method_r']).to_csv(OUT/'worst_cases.csv',index=False)
    # Paired full-flight bootstrap; reuse each draw across controllers and strategies.
    rng=np.random.default_rng(6131)
    wb=rng.multinomial(8,np.full(8,1/8),size=2000)/8
    wf=np.hstack([rng.multinomial(10,np.full(10,.1),size=2000) for k in TASKS])/60
    weight=(wb[:,:,None]*wf[:,None,:]).reshape(2000,480)
    ci=[]
    for ctrl,g in c.groupby('controller'):
        byrep=[]
        for _,sub in g.groupby('rep'):
            ii=sub.index
            e=flight[ii,:,:,2]
            stages=np.where(switch[ii,None,:],e[:,:,1:2],e[:,:,0:1])
            byrep.append(np.concatenate([e,stages],axis=2).mean(0))
        boot=np.sqrt(weight@np.array(byrep).reshape(480,6))
        for k in [1,2,3,4]:
            dif=100*(1-boot[:,5]/boot[:,k])
            ci.append([ctrl,'Dual',METHODS[k],*np.quantile(dif,[.025,.975])])
    pd.DataFrame(ci,columns=['controller','method','ref','gain_lo','gain_hi']).to_csv(OUT/'paired.csv',index=False)
    (OUT/'verification.json').write_text(json.dumps(dict(heldout=len(c),test_flights=len(raw),development=len(labels),
        heldout_hardware=BASE,paired_controllers=['base','alt'],direct_mse_max_error=maxerr,locked=True),indent=2))
if __name__=='__main__':
    with threadpool_limits(2): main()
