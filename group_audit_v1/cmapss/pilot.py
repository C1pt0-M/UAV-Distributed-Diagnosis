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
from io import BytesIO
from zipfile import ZipFile
from sklearn.ensemble import HistGradientBoostingClassifier
archive=OUT/'NASA-CMAPSS.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='c9c5dec12a945a82e8bb4446589d7fb3cc057b5e5d81fa1a12e25ee9912ad3b2'
target=[]
with ZipFile(archive) as outer, ZipFile(BytesIO(outer.read(next(k for k in outer.namelist() if k.endswith('/CMAPSSData.zip'))))) as z:
    for k,units in [(1,100),(2,260),(3,100),(4,249)]:
        d=pd.read_csv(z.open(f'train_FD00{k}.txt'),sep=r'\s+',header=None)
        assert d[0].nunique()==units and d.shape[1]==26
        rul=(d.groupby(0)[1].transform('max')-d[1]).to_numpy()
        feat=d.iloc[:,2:].to_numpy()
        if k==1:
            teacher=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.08,random_state=42,early_stopping=False)
            with threadpool_limits(limits=2):
                teacher.fit(feat,(rul<=30).astype(int))
            continue
        with threadpool_limits(limits=2):
            old=teacher.predict_proba(feat)[:,1]
        target.append((np.array([f'FD00{k}/{i}' for i in d[0]]),feat,(rul<=30).astype(int),old))
uids,logs,y,q=(np.concatenate(parts) for parts in zip(*target))
groups,gid=np.unique(uids,return_inverse=True)
sizes=np.bincount(gid)
rows=np.split(np.argsort(gid,kind='stable'),np.cumsum(sizes)[:-1])
site=np.array([s.split('/')[0] for s in groups])
fold=np.zeros(len(groups),int)
for k in sorted(set(site)):
    ids=sorted(np.flatnonzero(site==k),key=lambda i:hashlib.sha256(('engine-audit-v1|'+groups[i]).encode()).hexdigest())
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
            mask=(site[gid[train]]==t)
            gram+=x[train[mask]].T@(x[train[mask]]*wr[mask,None])
        assert np.allclose(gram, x[train].T@(x[train]*wr[:,None]),rtol=1e-9,atol=1e-8)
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
                remaining=budget-2*len(rest)
                prop=allocate(size**2,size,remaining)
                uncertain=allocate(size**2*np.array([uncert[r].mean() for r in rest]),size,remaining)
                variances=np.array([trace_cov(vec[p]) for p in pilot])
                gain=np.sum(size**2*(1/prop-1/uncertain)*variances)
                average=(prop+uncertain)/2
                blend=average.astype(int)
                order=np.argsort(-(average-blend),kind='stable')
                blend[order[:remaining-blend.sum()]]+=1
                # Simple competitor: trust the teacher if its pilot Brier score beats a constant.
                yp=np.average([np.mean([y[rows[g]].mean() for g in p]) for p in pilot],weights=list(map(len,cells)))
                bp=np.average([np.mean([np.mean((q[rows[g]]-y[rows[g]])**2) for g in p]) for p in pilot],weights=list(map(len,cells)))
                for name,n in [('proportional',prop),('uncertainty',uncertain),('half_mix',blend),
                               ('brier_gate',uncertain if bp<yp*(1-yp) else prop),
                               ('pilot_switch',uncertain if gain>0 else prop),
                               ('oracle_strata',allocate(size**2*exact,size,remaining))]:
                    estimate=(observed+sum(len(r)*vec[r[:k]].mean(axis=0) for r,k in zip(rest,n)))/len(tr)
                    # Exact conditional expectation of excess regularized training risk.
                    excess=np.sum(size**2*(1/n-1/size)*exact)/len(tr)**2
                    result.append(dict(fold=f,seed=seed,budget=budget,method=name,expected_excess=excess,
                                       sampled_excess=np.sum((estimate-truth)**2),held_brier=brier(estimate)))
                    details.append(dict(fold=f,seed=seed,budget=budget,method=name,choose_uncertainty=bool(gain>0),simple_gate_uncertain=bool(bp<yp*(1-yp)),allocation=','.join(map(str,n))))
    d=pd.DataFrame(result)
    d.to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(details).to_csv(OUT/'allocation.csv',index=False)
    pd.DataFrame(baselines).to_csv(OUT/'references.csv',index=False)
    print(pd.DataFrame(baselines).to_string(index=False))
    avg=d.groupby(['budget','method'])[['expected_excess','sampled_excess','held_brier']].mean()
    avg.to_csv(OUT/'summary.csv')
    print(avg.to_string())
    print('pilot switch vs proportional expected excess reduction by fold')
    tab=d.groupby(['budget','fold','method']).expected_excess.mean().unstack()
    print((1-tab.pilot_switch/tab.proportional).to_string())
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()

