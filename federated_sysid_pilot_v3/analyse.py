from itertools import product
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from simulate import OUT, DOSES, REPS, LEVELS, AXES, TARGETS
from fit import METHODS

def main():
    cases=pd.read_csv(OUT/'cases.csv')
    flights=pd.read_csv(OUT/'flights.csv').set_index('flight')
    held=np.load(OUT/'heldout_index.npz')
    mse=np.load(OUT/'per_flight_mse.npy',mmap_mode='r')
    rng=np.random.default_rng(20261204)
    # Shared draws for both target airframes, every donor and both data treatments.
    rw=rng.multinomial(8,[1/8]*8,size=4000)/8
    fw=np.hstack([rng.multinomial(10,[.1]*10,size=4000) for _ in range(6)])/60
    boot=(rw[:,:,None]*fw[:,None,:]).reshape(4000,-1)
    cells,seeds,tasks=[],[],[]
    scores={}
    for key,g in cases.groupby(['target','factor','level','dose','relation'],sort=False):
        a=key[0]
        df=flights.loc[held[a]]
        data=mse[g.sort_values('rep').case.to_numpy()]
        for split in ['validation','test']:
            sub=data[:,:,df.split.to_numpy()==split,:]
            avg=sub.mean(axis=(0,2))
            rmse=np.sqrt(np.column_stack([avg.mean(1),avg]))
            gains=100*(1-rmse/rmse[0])
            for met,row,gain in zip(METHODS,rmse,gains):
                cells.append((*key,split,met,*row,*gain))
        # sub now contains the 60 test flights in task-major order.
        assert np.array_equal(df[df.split=='test'].group.to_numpy(),np.concatenate([2510000+100*j+np.arange(10) for j in range(6)]))
        for task in df[df.split=='test'].task.unique():
            avg=sub[:,:,df[df.split=='test'].task.to_numpy()==task,:].mean(axis=(0,2))
            for method,row in zip(METHODS,avg):
                tasks.append((*key,task,method,np.sqrt(row.mean()),*np.sqrt(row)))
        by_seed=sub.mean(2)
        for rep in REPS:
            v=by_seed[rep]
            r=np.sqrt(np.column_stack([v.mean(1),v]))
            for met,row,gr in zip(METHODS,r,100*(1-r/r[0])):
                seeds.append((*key,rep,met,*row,*gr))
        values=np.stack([sub.mean(-1),sub[:,:,:,2]],axis=-1)
        d=boot@values.transpose(0,2,1,3).reshape(480,10)
        draws=np.sqrt(d.reshape(-1,5,2))
        scores[key]=np.concatenate([np.sqrt(values.mean((0,2)))[None],draws])
    keys=['target','factor','level','dose','relation']
    metrics=['rmse','rmse_p','rmse_q','rmse_r']
    gm=['gain','gain_p','gain_q','gain_r']
    cells=pd.DataFrame(cells,columns=keys+['split','method']+metrics+gm)
    cells.to_csv(OUT/'cells.csv',index=False)
    pd.DataFrame(tasks,columns=keys+['task','method']+metrics).to_csv(OUT/'task_errors.csv',index=False)
    seeds=pd.DataFrame(seeds,columns=keys+['rep','method']+metrics+gm)
    seeds.to_csv(OUT/'seed_metrics.csv',index=False)
    seeds[(seeds.gain<0)|(seeds.gain_r<0)].to_csv(OUT/'negative_cases.csv',index=False)
    intervals,contrasts=[],[]
    counts=seeds.assign(all_loss=seeds.gain<0,yaw_loss=seeds.gain_r<0).groupby(keys+['method'])[['all_loss','yaw_loss']].sum()
    for key,raw in scores.items():
        gain=100*(1-raw/raw[:,0:1])
        ci=np.quantile(gain[1:],[.025,.975],axis=0)
        for i,method in enumerate(METHODS):
            n=counts.loc[(*key,method)]
            for j,axis in enumerate(['all','yaw']):
                intervals.append((*key,method,axis,gain[0,i,j],*ci[:,i,j],int(n.iloc[j])))
        a,f,l,dose,relation=key
        if relation!='yaw_rich':
            continue
        ref=scores[a,'matched','zero',dose,relation]
        other=scores[a,f,l,dose,'no_yaw']
        comparisons={'donor mismatch penalty (gain pp)':gain[:,2]-100*(1-ref[:,2]/ref[:,0]),
            'rich vs no-yaw (%)':100*(1-raw[:,2]/other[:,2]),
            'personalized vs weighted (%)':100*(1-raw[:,3]/raw[:,4])}
        if a=='B':
            original=scores['A',f,l,dose,relation]
            comparisons['B minus A federated gain (pp)']=gain[:,2]-100*(1-original[:,2]/original[:,0])
        for label,values in comparisons.items():
            ci=np.quantile(values[1:],[.025,.975],axis=0)
            for j,axis in enumerate(['all','yaw']):
                contrasts.append((*key,label,axis,values[0,j],*ci[:,j]))
    intervals=pd.DataFrame(intervals,columns=keys+['method','axis','gain','lo','hi','negative_reps'])
    intervals.to_csv(OUT/'intervals.csv',index=False)
    pd.DataFrame(contrasts,columns=keys+['contrast','axis','value','lo','hi']).to_csv(OUT/'paired_contrasts.csv',index=False)
    boundaries=[]
    for key,g in intervals.query("relation=='yaw_rich' and dose>=5 and dose<=25").groupby(['target','factor','level','method','axis']):
        g=g.sort_values('dose')
        for name,mask in [('mean',g.gain<0),('upper95',g.hi<0)]:
            hits=g[mask]
            at=hits.dose.iloc[0] if len(hits) else np.nan
            prev=g[g.dose<at].dose.max() if len(hits) else np.nan
            boundaries.append((*key,name,prev,at,','.join(map(str,hits.dose))))
    pd.DataFrame(boundaries,columns=['target','factor','level','method','axis','criterion','previous_grid','first_negative_grid','all_negative_grid_points']).to_csv(OUT/'boundaries.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(2):
        main()

