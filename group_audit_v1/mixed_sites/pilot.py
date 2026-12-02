"""Grouped verification-budget pilot. Deterministic CPU simulation using source development data only."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
DATA = Path('D:/UAV-Data')
ART = Path('D:/UAV-Fault-Diagnosis/artifacts')
PENALTY = 0.10
BUDGETS = (48, 96)
SEEDS = range(30)
ledger = pd.read_csv(DATA/'causal_input_v1/ledgers/train_included_windows.csv',
                     usecols=['association_group','case_uid','original_cache_index','qualified_y'],
                     dtype={'association_group':str})
with np.load(ART/'feature_groupcv_v1_20261105/gbt_heldout.npz') as a:
    q = a['prob']
    folds = a['fold']
    assert np.array_equal(a['original_indices'], ledger.original_cache_index)
with np.load(DATA/'real_v2_b1_learning_curve_runtime/window_features/source_train.npz') as a:
    y = a['labels']
    assert np.array_equal(y,ledger.qualified_y)
    # Source cache uses 5 blocks of 26 features. The second is window standard deviation.
    source_x=a['features']
assert len(q)==len(y)==162069 and np.isfinite(source_x).all()

from sklearn.ensemble import HistGradientBoostingClassifier
teacher_mask=folds==0
teacher=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=31,learning_rate=.06,random_state=42,early_stopping=False)
with threadpool_limits(limits=2):
    teacher.fit(source_x[teacher_mask],y[teacher_mask])
    sq=teacher.predict_proba(source_x[~teacher_mask])[:,1]
slogs=np.log1p(source_x[~teacher_mask,26:52].astype(float))
sl=ledger.loc[~teacher_mask].copy()
sl['association_group']='S|'+sl.association_group
sy=y[~teacher_mask]
del source_x
split_path=ART.parent/'configs/data/real_v2_split.csv'
assert hashlib.sha256(split_path.read_bytes()).hexdigest()=='9232ee35e7a59f4fac4534fc8e98fc454380b51e6e5d8439aaa0f769cd1090ee'
split=pd.read_csv(split_path,dtype={'association_group':str})
eligible=split[(split.partition=='dev') & (~split.label_quarantine)].set_index('case_uid')
ledger=pd.read_csv(ART/'real_v2_b0_diagnostics/oof_predictions.csv',
                   usecols=['case_uid','original_cache_index','qualified_y','p_S','dev_fold'])
assert len(eligible)==315 and len(ledger)==18480 and ledger.original_cache_index.is_unique
assert set(ledger.case_uid)<=set(eligible.index)
ledger=ledger.sort_values(['case_uid','original_cache_index']).reset_index(drop=True)
q=ledger.p_S.to_numpy()
y=ledger.qualified_y.to_numpy()
folds=eligible.loc[ledger.case_uid,'dev_fold'].to_numpy().astype(int)
assert np.array_equal(folds, ledger.dev_fold)
ledger['association_group']=eligible.loc[ledger.case_uid,'association_group'].to_numpy()
blocks=[]
all_probs=[]
for uid,part in ledger.groupby('case_uid',sort=False):
    path=DATA/'real_v2_b1_learning_curve_runtime/window_features/real'/(uid.replace('/','__')+'.npz')
    with np.load(path) as a:
        order=np.argsort(a['original_cache_index'])
        assert np.array_equal(a['original_cache_index'][order],part.original_cache_index)
        assert np.array_equal(a['labels'][order],part.qualified_y)
        raw_x=a['features'][order]
        with threadpool_limits(limits=2):
            all_probs.append(teacher.predict_proba(raw_x)[:,1])
        blocks.append(np.log1p(raw_x[:,26:52].astype(float)))
logs=np.concatenate(blocks)
assert np.isfinite(logs).all()

ledger['association_group']='R|'+ledger.association_group
ledger=pd.concat([sl,ledger],ignore_index=True)
y=np.r_[sy,y]
q=np.r_[sq,np.concatenate(all_probs)]
logs=np.vstack([slogs,logs])
groups,gid=np.unique(ledger.association_group,return_inverse=True)
sizes=np.bincount(gid)
rows=np.split(np.argsort(gid,kind='stable'),np.cumsum(sizes)[:-1])
mission={'acce':'change','dece':'change','circling':'turn','hover':'turn','waypoint':'route','velocity':'route'}
tasks=ledger.case_uid.str.split('/').str[1].map(mission).to_numpy()
site=np.array([groups[i][:1]+'-'+tasks[r[0]] for i,r in enumerate(rows)])
assert all(len(set(tasks[r]))==1 for r in rows)
fold=np.zeros(len(groups),int)
for t in sorted(set(site)):
    ids=sorted(np.flatnonzero(site==t),key=lambda i:hashlib.sha256(('mixed-audit-v1|'+groups[i]).encode()).hexdigest())
    fold[ids]=np.arange(len(ids))%5
entropy = 4*q*(1-q)
uncert = np.array([entropy[r].mean() for r in rows])


def allocate(weight, size, count):
    # Each stratum reports one sample mean. Greedy marginal gain solves the integer allocation.
    n = np.ones(len(size),dtype=int)
    for _ in range(count-len(size)):
        gain = weight / (n*(n+1))
        n[np.argmax(np.where(n<size,gain,-np.inf))] += 1
    assert n.sum()==count and np.all(n<=size)
    return n


def trace_cov(x):
    return x.var(axis=0,ddof=1).sum()


def rank_id(g):
    return hashlib.sha256(('audit2026|'+groups[g]).encode()).hexdigest()


def run():
    result, details, baselines = [], [], []
    for f in range(5):
        tr,te=np.flatnonzero(fold!=f),np.flatnonzero(fold==f)
        assert not set(tr)&set(te)
        wr=np.concatenate([np.full(sizes[g],1/sizes[g]) for g in tr])
        train=np.concatenate([rows[g] for g in tr])
        test=np.concatenate([rows[g] for g in te])
        wt=np.concatenate([np.full(sizes[g],1/sizes[g]) for g in te])
        mean=np.average(logs[train],weights=wr,axis=0)
        sd=np.sqrt(np.average((logs[train]-mean)**2,weights=wr,axis=0))
        x=np.column_stack([np.ones(len(y)),2*q-1,np.clip((logs-mean)/np.where(sd>1e-10,sd,1),-5,5)])
        gram=np.zeros((x.shape[1],x.shape[1]))
        for t in sorted(set(site)):
            mask=site[gid[train]]==t
            gram+=x[train[mask]].T@(x[train[mask]]*wr[mask,None])
        assert np.allclose(gram,x[train].T@(x[train]*wr[:,None]),rtol=1e-9,atol=1e-8)
        a=gram/len(tr)+PENALTY*np.eye(x.shape[1])
        chol=np.linalg.cholesky(a)
        xw=solve_triangular(chol,x.T,lower=True).T
        window=xw*(y-q)[:,None]
        vec=np.array([window[r].mean(axis=0) for r in rows])
        raw=np.array([(x[r]*(y[r]-q[r])[:,None]).mean(axis=0) for r in rows])
        # Candidate iid-window proxy discards covariance between windows of the same group.
        within=np.array([np.mean((window[r]**2).sum(axis=1))/len(r) for r in rows])
        cells=[]
        for t in sorted(set(site)):
            ids=sorted(tr[site[tr]==t],key=lambda g:(uncert[g],g))
            cells.extend(np.array_split(np.array(ids),2))
        assert min(map(len,cells))>=5
        truth=vec[tr].mean(axis=0)
        def brier(b,domain=None):
            pred=np.clip(q[test]+xw[test]@b,0,1)
            mask=np.ones(len(test),bool) if domain is None else np.array([groups[i][0]==domain for i in te]).repeat(sizes[te])
            return np.average((pred[mask]-y[test][mask])**2,weights=wt[mask])
        baselines.append(dict(fold=f,train_groups=len(tr),test_groups=len(te),old_brier=brier(0*truth),full_brier=brier(truth)))
        for seed in SEEDS:
            rng=np.random.default_rng(5000*f+seed)
            perms=[rng.permutation(cell) for cell in cells]
            pilot=[p[:2] for p in perms]
            rest=[p[2:] for p in perms]
            size=np.array(list(map(len,rest)))
            observed=np.sum([vec[p].sum(axis=0) for p in pilot],axis=0)
            exact=np.array([trace_cov(vec[r]) for r in rest])
            for budget in BUDGETS:
                pair_var=np.array([trace_cov(vec[p]) for p in pilot])
                prior=np.average(pair_var,weights=size)
                uncertainty=np.array([uncert[r].mean() for r in rest])
                brier_cell=np.array([np.mean([np.mean((q[rows[g]]-y[rows[g]])**2) for g in p]) for p in pilot])
                site_scale=np.repeat([np.average(pair_var[k:k+2],weights=size[k:k+2]) for k in range(0,len(size),2)],2)
                un_scale=uncertainty.copy()
                for k in range(0,len(size),2):
                    un_scale[k:k+2]/=np.average(uncertainty[k:k+2],weights=size[k:k+2])
                site_error=np.repeat([np.average(brier_cell[k:k+2],weights=size[k:k+2]) for k in range(0,len(size),2)],2)
                for name,vol in [('proportional',np.ones(len(size))),('uncertainty',uncertainty),
                                  ('observed_site_error',site_error),('site_variance',site_scale),
                                  ('site_variance_plus_uncertainty',site_scale*un_scale),
                                  ('stratum_neyman',pair_var),
                                  ('within_site_shrinkage',(pair_var+site_scale)/2),
                                  ('global_shrinkage',(pair_var+prior)/2),('oracle_strata',exact)]:
                    n=allocate(size**2*vol,size,budget-2*len(rest))
                    estimate=(observed+sum(len(r)*vec[r[:k]].mean(axis=0) for r,k in zip(rest,n)))/len(tr)
                    # Exact conditional expectation of excess regularized training risk.
                    excess=np.sum(size**2*(1/n-1/size)*exact)/len(tr)**2
                    result.append(dict(fold=f,seed=seed,budget=budget,method=name,expected_excess=excess,
                                       sampled_excess=np.sum((estimate-truth)**2),held_brier=brier(estimate),source_brier=brier(estimate,'S'),real_brier=brier(estimate,'R')))
                    details.append(dict(fold=f,seed=seed,budget=budget,method=name,real_quota=int(sum(n[:6])+12),allocation=','.join(map(str,n))))
    d=pd.DataFrame(result)
    d.to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(details).to_csv(OUT/'allocation.csv',index=False)
    pd.DataFrame(baselines).to_csv(OUT/'references.csv',index=False)
    print(pd.DataFrame(baselines).to_string(index=False))
    avg=d.groupby(['budget','method'])[['expected_excess','sampled_excess','held_brier','source_brier','real_brier']].mean()
    avg.to_csv(OUT/'summary.csv')
    print(avg.to_string())
    print('site variance vs proportional expected excess reduction by fold')
    tab=d.groupby(['budget','fold','method']).expected_excess.mean().unstack()
    print((1-tab.site_variance/tab.proportional).to_string())
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()

