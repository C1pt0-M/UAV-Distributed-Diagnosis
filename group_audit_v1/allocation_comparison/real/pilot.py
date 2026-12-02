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
for uid,part in ledger.groupby('case_uid',sort=False):
    path=DATA/'real_v2_b1_learning_curve_runtime/window_features/real'/(uid.replace('/','__')+'.npz')
    with np.load(path) as a:
        order=np.argsort(a['original_cache_index'])
        assert np.array_equal(a['original_cache_index'][order],part.original_cache_index)
        assert np.array_equal(a['labels'][order],part.qualified_y)
        blocks.append(np.log1p(a['features'][order,26:52].astype(float)))
logs=np.concatenate(blocks)
assert np.isfinite(logs).all()
groups, gid = np.unique(ledger.association_group, return_inverse=True)
starts = np.argsort(gid,kind='stable')
sizes = np.bincount(gid)
rows = np.split(starts,np.cumsum(sizes)[:-1])
tasks = ledger.case_uid.str.split('/').str[1].to_numpy()
site = np.array([tasks[r[0]] for r in rows])
fold = np.array([folds[r[0]] for r in rows])
assert all(np.all(folds[r]==fold[i]) and np.all(tasks[r]==site[i]) for i,r in enumerate(rows))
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
        a=x[train].T@(x[train]*wr[:,None])/len(tr)+PENALTY*np.eye(x.shape[1])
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
        def brier(b):
            pred=np.clip(q[test]+xw[test]@b,0,1)
            return np.average((pred-y[test])**2,weights=wt)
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
                counts_left=budget-2*len(rest)
                proportional=allocate(size**2,size,counts_left)
                uncertain=allocate(size**2*np.array([uncert[r].mean() for r in rest]),size,counts_left)
                pair_variance=np.array([trace_cov(vec[p]) for p in pilot])
                gain=np.sum(size**2*(1/proportional-1/uncertain)*pair_variance)
                half=(proportional+uncertain)/2
                blend=half.astype(int)
                frac_order=np.argsort(-(half-blend),kind='stable')
                blend[frac_order[:counts_left-blend.sum()]]+=1
                for name,n in [('proportional',proportional),('uncertainty',uncertain),
                               ('half_mix',blend),('pilot_switch',uncertain if gain>0 else proportional)]:
                    estimate=(observed+sum(len(r)*vec[r[:k]].mean(axis=0) for r,k in zip(rest,n)))/len(tr)
                    # Exact conditional expectation of excess regularized training risk.
                    excess=np.sum(size**2*(1/n-1/size)*exact)/len(tr)**2
                    result.append(dict(fold=f,seed=seed,budget=budget,method=name,expected_excess=excess,
                                       sampled_excess=np.sum((estimate-truth)**2),held_brier=brier(estimate)))
                    details.append(dict(fold=f,seed=seed,budget=budget,method=name,choose_uncertainty=bool(gain>0),allocation=','.join(map(str,n))))
    d=pd.DataFrame(result)
    d.to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(details).to_csv(OUT/'allocation.csv',index=False)
    pd.DataFrame(baselines).to_csv(OUT/'references.csv',index=False)
    print(pd.DataFrame(baselines).to_string(index=False))
    avg=d.groupby(['budget','method'])[['expected_excess','sampled_excess','held_brier']].mean()
    avg.to_csv(OUT/'summary.csv')
    print(avg.to_string())
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()

