import hashlib,json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix,brier_score_loss
from threadpoolctl import threadpool_limits
from native import OUT
from arx import design
from fit import RULES
from config import HOLD,DEVELOP,REPS,TASKS,CONFIG

METHODS=['Local','Federated','Personalized','Yaw personalized',*RULES]
def riskrow(true,prob,t):
    reject=prob>=t
    tn,fp,fn,tp=confusion_matrix(true,reject,labels=[False,True]).ravel()
    return [tn,fp,fn,tp,tp/(tp+fn) if tp+fn else np.nan,fp/(fp+tn) if fp+tn else np.nan,
            fn/(fn+tn) if fn+tn else np.nan,roc_auc_score(true,prob) if 0<true.mean()<1 else np.nan,
            average_precision_score(true,prob) if true.any() else np.nan,brier_score_loss(true,prob)]

def main():
    for name,h in json.loads((OUT/'lock.json').read_text()).items():
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==h
    c=pd.read_csv(OUT/'cases.csv')
    f=pd.read_csv(OUT/'flights.csv')
    coef=np.load(OUT/'coefficients.npy',mmap_mode='r')
    probs=pd.read_csv(OUT/'probabilities.csv')
    lab=pd.read_csv(OUT/'development_labels.csv')
    assert set(c.loc[lab.case,'target'])==set(DEVELOP) and set(c.loc[lab.case,'donor'])==set(DEVELOP)
    assert set(f.query("split=='test'").device)==set(HOLD) and f.groupby('seed').split.nunique().max()==1
    assert not any(np.array_equal(CONFIG[t],CONFIG[d]) for t in HOLD for d in DEVELOP)
    c=c[c.target.isin(HOLD)].copy().reset_index(drop=True)
    assert c.donor.isin(HOLD).all()
    raw=np.load(OUT/'test.npy',mmap_mode='r')
    case_ids=c.case.to_numpy()
    mse=np.empty((len(c),len(METHODS),60,3))
    tests={}
    for t,g in c.groupby('target'):
        ids=f.query("split=='test' and device==@t").row.to_numpy()
        tests[t]=ids
        x,y=design(raw[ids])
        xx=x.reshape(-1,36)
        for pos,row in g.iterrows():
            w=coef[row['case']]
            pred=(xx@w.transpose(1,0,2).reshape(36,9)).reshape(60,291,3,3)
            e=((pred-y[:,:,None,:])**2).mean(1).transpose(1,0,2)
            mse[pos,:3]=e
            mse[pos,3:]=e[1]
            mse[pos,3,:,2]=e[2,:,2]
            mse[pos,4:,:,2]=np.where(probs.iloc[row['case']].to_numpy()[:,None]>=.5,e[0,:,2],e[1,:,2])
    np.save(OUT/'per_flight_mse.npy',mse)
    np.savez(OUT/'test_index.npz',cases=case_ids,**tests)
    mean=mse.mean(2)
    true=mean[:,1,2]>mean[:,0,2]
    c['yaw_harm']=true
    for i,m in enumerate(METHODS):
        c['rmse_yaw_'+m]=np.sqrt(mean[:,i,2])
    c.to_csv(OUT/'test_cases.csv',index=False)
    perf,risks,sweep,cells,cm=[],[],[],[],[]
    for name,group in [('pooled',c),*list(c.groupby('target'))]:
        for rel,g in group.groupby('relation'):
            ii=g.index.to_numpy()
            e=mean[ii].mean(0)
            rms=np.sqrt(np.column_stack([e.mean(1),e]))
            for j,m in enumerate(METHODS):
                perf.append([name,rel,m,len(ii),*rms[j],*(100*(1-rms[j]/rms[0])),
                    int((mean[ii,j,2]>mean[ii,0,2]).sum()),int((mean[ii,j].mean(1)>mean[ii,0].mean(1)).sum())])
            for rule in RULES:
                pp=probs.loc[g.case,rule].to_numpy()
                for t in [.1,.25,.5,.75,.9]:
                    accepted=pp<t
                    chosen=np.where(accepted,mean[ii,1,2],mean[ii,0,2])
                    metrics=riskrow(true[ii],pp,t)
                    sweep.append([name,rel,rule,t,*metrics,chosen.mean()**.5])
                    if t==.5:
                        risks.append([name,rel,rule,*metrics,chosen.mean()**.5])
    riskcols=['tn','fp','fn','tp','harm_intercept','benefit_reject','harm_among_accepted','auc','ap','brier','yaw_rmse']
    pd.DataFrame(perf,columns=['target','relation','method','n','rmse_all','rmse_p','rmse_q','rmse_r',
        'gain_all','gain_p','gain_q','gain_r','negative_yaw','negative_all']).to_csv(OUT/'device_performance.csv',index=False)
    pd.DataFrame(risks,columns=['target','relation','rule',*riskcols]).to_csv(OUT/'device_risk.csv',index=False)
    pd.DataFrame(sweep,columns=['target','relation','rule','threshold',*riskcols]).to_csv(OUT/'thresholds.csv',index=False)
    for key,g in c.groupby(['target','donor','relation','dose']):
        vals=np.sqrt(mean[g.index].mean(0)[:,2])
        for m,value in zip(METHODS,vals):
            cells.append([*key,m,value,100*(1-value/vals[0])])
    cells=pd.DataFrame(cells,columns=['target','donor','relation','dose','method','yaw_rmse','gain'])
    cells.to_csv(OUT/'cells.csv',index=False)
    # Same target, dose, donor flight references and noise. Vary just one donor parameter.
    for t in HOLD:
        for d in HOLD:
            diff=np.flatnonzero(CONFIG[t]!=CONFIG[d])
            if len(diff)!=1: continue
            a=cells.query("method=='Federated' and relation=='rich' and target==@t and donor==@t").set_index('dose')
            b=cells.query("method=='Federated' and relation=='rich' and target==@t and donor==@d").set_index('dose')
            cm.extend((t,d,{3:'Izz',4:'tau',6:'Cm'}[diff[0]],v,b.loc[v,'gain'],a.loc[v,'gain'],b.loc[v,'gain']-a.loc[v,'gain']) for v in a.index)
    pd.DataFrame(cm,columns=['target','donor','factor','dose','shared_gain','matched_gain','diff_pp']).to_csv(OUT/'single_factor.csv',index=False)
    # Draw the same training batches and task-stratified complete flight groups across targets/methods.
    rng=np.random.default_rng(42717)
    weights=rng.multinomial(8,[1/8]*8,size=2000)/8
    missions=np.hstack([rng.multinomial(10,[.1]*10,size=2000) for _ in TASKS])/60
    draw=(weights[:,:,None]*missions[:,None,:]).reshape(2000,480)
    ci=[]
    for name,g in [('pooled',c),*list(c.groupby('target'))]:
        for rel,grp in g.groupby('relation'):
            byrep=np.stack([mse[z.index].mean(0) for _,z in grp.groupby('rep')])
            arr=np.stack([byrep.mean(-1),byrep[:,:,:,2]],axis=-1).transpose(0,2,1,3).reshape(480,-1)
            boot=np.sqrt(draw@arr).reshape(-1,len(METHODS),2)
            point=np.sqrt(arr.mean(0)).reshape(len(METHODS),2)
            for m,b in [('v4','variance'),('v4','Federated'),('v4','Personalized'),('v4_physics','v4_calibrated'),('v4_physics','v4')]:
                i,j=METHODS.index(m),METHODS.index(b)
                for ax,k in [('all',0),('yaw',1)]:
                    gain=100*(1-point[i,k]/point[j,k])
                    lo,hi=np.quantile(100*(1-boot[:,i,k]/boot[:,j,k]),[.025,.975])
                    ci.append([name,rel,m,b,ax,gain,lo,hi])
    pd.DataFrame(ci,columns=['target','relation','method','baseline','axis','gain','lo','hi']).to_csv(OUT/'paired.csv',index=False)
    print('Scored',len(c),'held-out cases')
if __name__=='__main__':
    with threadpool_limits(2): main()

