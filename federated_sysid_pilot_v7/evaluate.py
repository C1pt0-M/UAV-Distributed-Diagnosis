import json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from native import OUT
from arx import design
from config import BASE,CAL,TRAIN,TASKS
from decide import SCORES

def main():
    for name,h in json.loads((OUT/'decision_lock.json').read_text()).items():
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==h
    c=pd.read_csv(OUT/'cases.csv').query("split=='test'").copy()
    f=pd.read_csv(OUT/'flights.csv'); assert f.groupby('seed').split.nunique().eq(1).all()
    assert set(c.donor)==set(BASE) and all(a.split('_')[0]!=b for a,b in zip(c.target,c.donor))
    assert not set(BASE)&set(TRAIN+CAL)
    raw=np.load(OUT/'test.npy',mmap_mode='r')
    w=np.load(OUT/'weights.npy',mmap_mode='r')
    scores=np.load(OUT/'scores.npy')
    flight=np.empty((len(c),60,4,3))
    first=int(c.case.min()); assert np.array_equal(c.case,np.arange(first,first+len(c)))
    check=0.; test_index={}
    for t,g in c.groupby('target'):
        ids=f.query("split=='test' and device==@t").row.to_numpy()
        test_index[t]=ids
        x,y=design(raw[ids]); z=np.concatenate([x,y],axis=-1)
        gram=(z.transpose(0,2,1)@z/x.shape[1]).reshape(60,-1)
        for ii in np.array_split(g.case.to_numpy(),6):
            b=np.concatenate([w[ii],np.broadcast_to(-np.eye(3),(len(ii),4,3,3))],axis=2)
            quad=np.einsum('bmia,bmja->ijbma',b,b).reshape(39**2,-1)
            flight[ii-first]=(gram@quad).reshape(60,len(ii),4,3).transpose(1,0,2,3)
            direct=np.stack([((x@model-y)**2).mean(1) for model in w[ii[0]]],axis=1)
            check=max(check,float(abs(direct-flight[ii[0]-first]).max()))
    assert check<1e-12 and np.min(flight)>=0
    np.save(OUT/'test_flight_mse.npy',flight);np.savez(OUT/'test_index.npz',cases=c.case,**test_index)
    mse=flight.mean(1);rm=np.sqrt(mse)
    for a,axis in enumerate('pqr'):
        c['U_'+axis]=rm[:,0,a]-rm[:,1,a]
        c['pred_U_'+axis]=scores[c.case,a,6]
    c.to_csv(OUT/'test_candidates.csv',index=False)
    groups={}
    for pool in ['all','rich','no_yaw']:
        for key,g in (c if pool=='all' else c[c.relation==pool]).groupby(['target','rep','dose']):
            groups[(pool,*key)]=g.case.to_numpy()-first
    decisions=pd.read_csv(OUT/'decisions.csv',dtype={'chosen':str})
    rows=[]; intervals={}; fit_metrics=[]
    for ctrl,g in c.groupby(np.where(c.target.str.endswith('_alt'),'alt','base')):
        for a,axis in enumerate('pqr'):
            u=g['U_'+axis]
            for j,s in enumerate(SCORES):
                sc=scores[g.case,a,j]
                fit_metrics.append((ctrl,axis,s,roc_auc_score(u>0,sc),spearmanr(u,sc).statistic,
                    np.mean(abs(sc-u)) if s=='Regression' else np.nan))
    for d in decisions.itertuples():
        group=groups[d.pool,d.target,d.rep,d.dose]
        i=np.fromstring(d.chosen,sep=',',dtype=int)-first
        a='pqr'.index(d.axis); k=d.weight_id
        local=rm[group[0],0,a]; util=local-rm[group,k,a]
        best=util.max(); chosen=local-rm[i,k,a]
        gains=np.zeros(len(i)) if d.reject else chosen
        actual=0 if d.reject else k
        ctrl='alt' if d.target.endswith('_alt') else 'base'
        row=(ctrl,d.target,d.pool,d.rep,d.dose,d.axis,d.method,d.reject,best<=0,
            float(np.mean(np.isclose(chosen,best,rtol=0,atol=1e-13))),float(np.mean(chosen>0)),
            float(np.mean(gains>0)),float(np.mean(gains<0)),float(gains.mean()),max(0,best)-gains.mean(),
            (mse[i,actual,a]).mean(),local,int(d.reject==(best<=0)))
        rows.append(row)
        if d.axis=='r' and d.pool=='all' and d.method in ['v4','Rank','Regression','MMD','XinSelect','XinWLS','IF_prior','Reg_lower','Reg_positive','Binary']:
            intervals.setdefault((ctrl,d.method),[]).append((d.target,d.rep,d.dose,i,actual))
    out=pd.DataFrame(rows,columns=['controller','target','pool','rep','dose','axis','method','reject','all_bad','top_exact','raw_top_useful',
        'benefit','negative','U','regret','mse','local_rmse','decision_correct'])
    out.to_csv(OUT/'group_results.csv',index=False)
    def aggregate(keys,name):
        summary=out.groupby(keys).agg(groups=('U','size'),top_exact=('top_exact','mean'),top_useful=('raw_top_useful','mean'),
            mean_gain=('U','mean'),oracle_regret=('regret','mean'),negative_rate=('negative','mean'),rmse=('mse',lambda x:np.sqrt(x.mean())),
            reject_rate=('reject','mean'),decision_accuracy=('decision_correct','mean'),all_bad=('all_bad','sum'))
        gg=out.assign(correct_reject=out.reject&out.all_bad,false_reject=out.reject&~out.all_bad).groupby(keys)
        summary['correct_reject']=gg.correct_reject.sum();summary['false_reject']=gg.false_reject.sum()
        summary.to_csv(OUT/name)
    aggregate(['controller','pool','axis','method'],'comparison.csv')
    aggregate(['target','dose','pool','axis','method'],'device_dose.csv')
    pd.DataFrame(fit_metrics,columns=['controller','axis','method','auc','spearman','mae_rad_s']).to_csv(OUT/'candidate_metrics.csv',index=False)
    # Fixed configurations, common draws of complete training batches and within-task test missions.
    rng=np.random.default_rng(70471); b=500
    mission=np.hstack([rng.multinomial(10,np.full(10,.1),size=b) for _ in TASKS])/60
    reps=rng.multinomial(8,np.full(8,.125),size=b)/8
    cis=[]
    for ctrl in ['alt','base']:
        means={}
        for (k,m),records in intervals.items():
            if k!=ctrl:continue
            strata=np.zeros((b,8))
            for target,rep,dose,i,action in records:
                strata[:,rep]+=np.sqrt(mission@flight[i,:,action,2].T).mean(1)/(len(BASE)*7)
            means[m]=(strata*reps).sum(1)
        for m,v in means.items():
            lo,hi=np.quantile(v-means['v4'],[.025,.975])
            cis.append((ctrl,m,'v4',lo,hi))
    pd.DataFrame(cis,columns=['controller','competitor','reference','v4_gain_advantage_lo','v4_gain_advantage_hi']).to_csv(OUT/'paired.csv',index=False)
    (OUT/'verification.json').write_text(json.dumps(dict(cases=len(c),test_flights=len(raw),direct_prediction_max_mse_error=check,
        primary_sets_per_controller=224,locked_artifacts=True),indent=2))
if __name__=='__main__':
    with threadpool_limits(2):main()
