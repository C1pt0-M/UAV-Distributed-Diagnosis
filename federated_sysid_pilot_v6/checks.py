import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
from native import OUT
from config import BASE,TASKS

def main():
    score=pd.read_csv(OUT/'value_scores.csv').set_index('case')
    dev=score.loc[pd.read_csv(OUT/'development_labels.csv').case]
    cut=float(np.sort(dev.risk)[-int(dev.dual_accept.sum())])
    assert dev.risk.ge(cut).sum()==dev.dual_accept.sum()
    c=pd.read_csv(OUT/'heldout_cases.csv')
    flight=np.load(OUT/'per_flight_base_mse.npy',mmap_mode='r')
    index=np.load(OUT/'test_index.npz')
    assert np.array_equal(index['cases'],c.case)
    f=pd.read_csv(OUT/'flights.csv')
    m=pd.read_csv(OUT/'members.csv').merge(f.query("split=='train'"),left_on='train_row',right_on='row',validate='many_to_one')
    assert m.groupby(['case','role_x']).size().eq(4).all() and m.groupby('case').seed.nunique().eq(8).all()
    for t in BASE:
        for split in ['train','test']:
            a=f.query("device==@t and split==@split")
            alt=t+'_alt'; b=f.query("device==@alt and split==@split")
            assert np.array_equal(a[['role','task','dose','seed']],b[['role','task','dose','seed']])
    test=np.load(OUT/'test.npy',mmap_mode='r')
    delta={t:float(np.sqrt(np.mean((test[index[t],:,2]-test[index[t+'_alt'],:,2])**2))) for t in BASE}
    assert min(delta.values())>0
    rng=np.random.default_rng(62528)
    reps=rng.integers(8,size=(500,8))
    missions=np.hstack([rng.multinomial(10,np.full(10,.1),size=500) for k in TASKS])/60
    metrics=[]; intervals=[]
    for ctrl,g in c.groupby('controller'):
        select=g.risk>=cut
        useful=g.shared_gain_pct>0
        e=np.where(select,g.full_rmse,g.local_rmse)
        loss=np.maximum(100*(e/g.local_rmse-1),0)
        metrics.append((ctrl,cut,dev.dual_accept.mean(),select.mean(),int((useful&select).sum()),int((~useful&~select).sum()),
            np.sqrt(np.mean(e**2)),loss.max(),np.sort(loss)[-int(np.ceil(.05*len(loss))):].mean()))
        gain_sign=missions@(flight[g.index,:,0,2]-flight[g.index,:,1,2]).T>0
        batch=g.rep.to_numpy()
        for col in ['target_only','donor_only','complement','risk']:
            auc=[]
            for seeds,truth in zip(reps,gain_sign):
                wt=np.bincount(seeds,minlength=8)[batch]
                auc.append(roc_auc_score(truth,g[col],sample_weight=wt))
            intervals.append((ctrl,col,*np.quantile(auc,[.025,.975])))
    pd.DataFrame(metrics,columns=['controller','benefit_score_cut','dev_accept_rate','test_accept_rate','useful_kept','harm_blocked','yaw_rmse','worst_pct','tail5_pct']).to_csv(OUT/'matched_risk.csv',index=False)
    pd.DataFrame(intervals,columns=['controller','score','auc_lo','auc_hi']).to_csv(OUT/'auc_intervals.csv',index=False)
    (OUT/'controller_check.json').write_text(json.dumps(dict(paired_yaw_trace_difference_rms=delta,
        dev_matched_accept_count=int(dev.dual_accept.sum()),distinct_training_seeds_per_case=8),indent=2))
if __name__=='__main__':
    with threadpool_limits(2): main()
