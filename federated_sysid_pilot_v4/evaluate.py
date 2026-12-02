import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,confusion_matrix
from threadpoolctl import threadpool_limits
from simulate import OUT,TARGETS,TASKS,DOSES,REPS
from arx import design
from train import METHODS,expanded

def main():
    for name,h in json.loads((OUT/'decision_lock.json').read_text()).items():
        if hashlib.sha256((OUT/name).read_bytes()).hexdigest()!=h:
            raise ValueError('Decision lock mismatch: '+name)
    c=pd.read_csv(OUT/'cases.csv')
    flights=pd.read_csv(OUT/'flights.csv')
    raw=np.load(OUT/'test_telemetry.npy',mmap_mode='r')
    base=np.load(OUT/'base_coefficients.npy',mmap_mode='r')
    masks=np.load(OUT/'actions.npy')
    probs=np.load(OUT/'probabilities.npy')
    fv=np.load(OUT/'features.npy',mmap_mode='r')
    mse=np.lib.format.open_memmap(OUT/'per_flight_mse.npy','w+',dtype='f8',shape=(len(c),len(METHODS),60,3))
    index={}
    for a in TARGETS:
        ids=flights[(flights.split=='test')&(flights.target==a)].row.to_numpy()
        index[a]=ids
        x,y=design(raw[ids])
        z=np.concatenate([x,y],axis=-1)
        g=(z.transpose(0,2,1)@z/z.shape[1]).reshape(len(z),-1)
        for idx in c[c.target==a].case:
            w=expanded(base[idx],masks[idx])
            v=np.concatenate([w,np.broadcast_to(-np.eye(3),(len(w),3,3))],axis=1)
            q=np.einsum('mha,mka->hkma',v,v).reshape(39*39,-1)
            direct=(g@q).reshape(len(g),len(w),3).transpose(1,0,2)
            routed=np.where(masks[idx,:,None,:],direct[1],direct[0])
            assert np.max(abs(routed-direct[4:])) < 1e-12
            mse[idx,:4]=direct[:4]
            mse[idx,4:]=routed
    mse.flush()
    np.savez(OUT/'test_index.npz',**index)
    case_scores=mse.mean(2)
    def metrics(score):
        return np.sqrt(np.concatenate([score.mean(-1,keepdims=True),score],axis=-1))
    err=metrics(case_scores)
    gains=100*(1-err/err[:,:1])
    names=['all','p','q','r']
    rows=[]
    for case in c.case:
        for i,method in enumerate(METHODS):
            rows.append((case,method,*err[case,i],*gains[case,i]))
    pd.DataFrame(rows,columns=['case','method',*['rmse_'+v for v in names],*['gain_'+v for v in names]]).merge(c,on='case').to_csv(OUT/'case_metrics.csv',index=False)
    cells,task_rows=[],[]
    for key,sub in c.groupby(['target','relation','dose','k']):
        e=metrics(case_scores[sub.case].mean(0))
        for i,method in enumerate(METHODS):
            cells.append((*key,method,*e[i],*(100*(1-e[i]/e[0])),*np.sum(gains[sub.case,i]<0,axis=0)))
        per_task=mse[sub.case].mean(0).reshape(len(METHODS),6,10,3).mean(2)
        for m,me in enumerate(METHODS):
            for j,task in enumerate(TASKS):
                task_rows.append((*key,me,task,*metrics(per_task[m,j])))
    keys=['target','relation','dose','k','method']
    pd.DataFrame(cells,columns=keys+['rmse_'+v for v in names]+['gain_'+v for v in names]+['negative_reps_'+v for v in names]).to_csv(OUT/'cells.csv',index=False)
    pd.DataFrame(task_rows,columns=keys+['task']+['rmse_'+v for v in names]).to_csv(OUT/'tasks.csv',index=False)
    rng=np.random.default_rng(20261205)
    boots=3000
    rw=rng.multinomial(8,[1/8]*8,size=boots)/8
    fw=np.hstack([rng.multinomial(10,[.1]*10,size=boots) for _ in TASKS])/60
    boot=(rw[:,:,None]*fw[:,None,:]).reshape(boots,-1)
    utility,comparisons,risk,reliability=[],[],[],[]
    for (a,rel),part in c.groupby(['target','relation']):
        for name,sub in [('all',part),('lower',part[part.cm_ratio<1]),('matched',part[part.cm_ratio==1]),('higher',part[part.cm_ratio>1])]:
            if sub.empty:
                continue
            ids=sub.case.to_numpy()
            per_rep=np.stack([mse[g.case].mean(0) for _,g in sub.groupby('rep')])
            arr=np.concatenate([per_rep.mean(-1,keepdims=True),per_rep],axis=-1)
            mean=np.sqrt(arr.mean((0,2)))
            draws=np.sqrt((boot@arr.transpose(0,2,1,3).reshape(480,-1)).reshape(-1,len(METHODS),4))
            relative=100*(1-mean/mean[0])
            ci=np.quantile(100*(1-draws/draws[:,:1]),[.025,.975],axis=0)
            for i,method in enumerate(METHODS):
                for j,axis in enumerate(names):
                    utility.append((a,rel,name,method,axis,mean[i,j],relative[i,j],*ci[:,i,j],
                        int((gains[ids,i,j]<0).sum()),len(ids),float(gains[ids,i,j].min())))
            if name=='all':
                for i,ref in [(8,1),(8,3),(8,4),(8,5),(8,6),(8,7),(8,9),(7,4),(7,9)]:
                    for j,ax in enumerate(names):
                        diff=100*(1-mean[i,j]/mean[ref,j])
                        bounds=np.quantile(100*(1-draws[:,i,j]/draws[:,ref,j]),[.025,.975])
                        comparisons.append((a,rel,METHODS[i],METHODS[ref],ax,diff,*bounds))
            for ax,j,score_name,sc,decision in [
                ('all',0,'risk global',probs[ids,3],probs[ids,3]>=.5),
                *[(axis,j+1,'risk axes',probs[ids,j],probs[ids,j]>=.5) for j,axis in enumerate(['p','q','r'])],
                ('r',3,'excitation only',probs[ids,4],probs[ids,4]>=.5),
                ('r',3,'LOFO',fv[ids,2,2],fv[ids,2,2]>=0)]:
                true=gains[ids,1,j]<0
                tn,fp,fn,tp=confusion_matrix(true,decision,labels=[False,True]).ravel()
                auc=roc_auc_score(true,sc) if len(np.unique(true))==2 else np.nan
                ap=average_precision_score(true,sc) if true.any() else np.nan
                risk.append((a,rel,name,ax,score_name,len(ids),true.mean(),auc,ap,
                    brier_score_loss(true,sc) if score_name!='LOFO' else np.nan,tn,fp,fn,tp,
                    fn/(fn+tn) if fn+tn else np.nan))
                if name=='all' and score_name=='risk axes' and ax=='r':
                    for low in [0,.2,.4,.6,.8]:
                        sel=(sc>=low)&((sc<(low+.2)) if low<.8 else (sc<=1))
                        if sel.any():
                            reliability.append((a,rel,low,int(sel.sum()),sc[sel].mean(),true[sel].mean()))
    pd.DataFrame(utility,columns=['target','relation','direction','method','axis','rmse','gain','lo','hi','negative_cases','cases','worst_gain']).to_csv(OUT/'utility.csv',index=False)
    pd.DataFrame(comparisons,columns=['target','relation','method','reference','axis','gain','lo','hi']).to_csv(OUT/'contrasts.csv',index=False)
    pd.DataFrame(risk,columns=['target','relation','direction','axis','predictor','cases','prevalence','auc','ap','brier','tn','fp','fn','tp','accepted_harm_rate']).to_csv(OUT/'risk_metrics.csv',index=False)
    pd.DataFrame(reliability,columns=['target','relation','bin_low','n','mean_probability','observed_harm']).to_csv(OUT/'reliability.csv',index=False)
    # Pair cluster resampling for primary discrimination; recompute labels for the sampled test missions.
    primary=c.query("target=='C' and relation=='rich'").sort_values(['rep','dose','k'])
    ids=primary.case.to_numpy()
    difference=mse[ids,1,:,2]-mse[ids,0,:,2]
    labels=(fw[:1000]@difference.T)>0
    stats=[]
    for b in range(len(labels)):
        sw=np.repeat(rw[b]*8,len(ids)//8)
        scores=[roc_auc_score(labels[b],s,sample_weight=sw) for s in [probs[ids,2],probs[ids,4],fv[ids,2,2]]]
        stats.append([*scores,scores[0]-scores[1],scores[0]-scores[2]])
    pd.DataFrame(np.quantile(stats,[.025,.975],axis=0),columns=['risk','excitation','LOFO','risk_minus_excitation','risk_minus_LOFO'],index=['lo','hi']).to_csv(OUT/'auc_interval.csv')
    print('Scored locked decisions.',mse.shape,flush=True)

if __name__=='__main__':
    with threadpool_limits(2):
        main()


