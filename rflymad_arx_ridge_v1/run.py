"""Fit the three frozen 100 ms forecasting baselines. Run with python -B run.py."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
BASE = Path("D:/UAV-Data/causal_input_v1")
AUDIT = Path("D:/UAV-Distributed-Diagnosis/rflymad_dynamics_audit_v1")
GRID = (1e-4, 1e-3, .01, .1, 1.)
AXES = ["rmse_x","rmse_y","rmse_z"]
META = pd.read_csv(AUDIT/"model_split.csv",dtype={"association_group":str})
COUNT = pd.read_csv(AUDIT/"flights.csv").set_index("uid").arx_samples


def flight(uid):
    stem=uid.replace("/","__")
    with np.load(BASE/"cases"/(stem+".npz")) as z:
        t=z["timestamp_us"]
        raw=z["canonical_rows"]
        ok=z["controls__valid"] & z["gyro__valid"] & z["row_label_valid"] & (z["reference_state"]==0)
        assert np.all(np.diff(t)==20000) and z["row_input_valid"].any()
        assert not json.loads((BASE/"case_records"/(stem+".json")).read_text(encoding="utf8")).get("clock_review",False)
        end=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(ok,10).all(axis=1))+4
        end=end[z["gyro__observation_us"][end+5]>t[end]]
    assert len(end)==COUNT[uid]
    lag=end[:,None]-np.arange(5)
    x=np.column_stack((raw[:,8:11][lag].reshape(len(end),15),raw[:,:4][lag].reshape(len(end),20)))
    y=raw[end+5,8:11]-raw[end,8:11]
    return x.astype(float),y.astype(float)


def fit_grid(flights,domain):
    # Centering and covariance use unit total mass per flight.
    x=np.vstack([a for a,b in flights]); y=np.vstack([b for a,b in flights])
    w=np.concatenate([np.full(len(a),1/(len(a)*len(flights))) for a,b in flights])
    mean=w@x; intercept=w@y
    sd=np.sqrt(w@((x-mean)**2)); varying=np.ptp(x,axis=0)>0
    candidates={}
    diagnostics=[]
    for name,width in (("AR",15),("ARX",35)):
        keep=np.flatnonzero(varying[:width])
        design=(x[:,keep]-mean[keep])/sd[keep]
        gram=design.T@(w[:,None]*design)
        rhs=design.T@(w[:,None]*(y-intercept))
        for penalty in GRID:
            regularized=gram+penalty*np.eye(len(keep))
            standardized=np.linalg.solve(regularized,rhs)
            assert np.allclose(regularized@standardized,rhs,atol=1e-11)
            coef=np.zeros((width,3))
            coef[keep]=standardized/sd[keep,None]
            bias=intercept-mean[:width]@coef
            candidates[name,penalty]=(coef,bias)
            diagnostics.append((domain,name,penalty,np.linalg.cond(gram),np.linalg.cond(regularized)))
    return candidates,diagnostics


def predict_error(x,y,params):
    coef,bias=params
    return x[:,:len(coef)]@coef+bias-y


def main():
    assert META.groupby("role").association_group.nunique().to_dict()==dict(fit=96,tune=30,evaluate=42)
    assert META.case_uid.is_unique and META.groupby("association_group").role.nunique().eq(1).all()
    assert set(META.case_uid)==set(COUNT.index) and COUNT.sum()==801091
    rows=[]; sweep=[]; diagnostics=[]; models={}
    for domain,part in META.groupby("domain"):
        candidates,stats=fit_grid([flight(uid) for uid in part.loc[part.role=="fit","case_uid"]],domain)
        diagnostics.extend(stats)
        tune=[flight(uid) for uid in part.loc[part.role=="tune","case_uid"]]
        for name in ("AR","ARX"):
            options=[]
            for penalty in GRID:
                params=candidates[name,penalty]
                rmse=np.mean([np.sqrt(np.mean(predict_error(x,y,params)**2)) for x,y in tune])
                options.append((rmse,-penalty))
                sweep.append((domain,name,penalty,rmse))
            chosen=-min(options)[1]
            models[domain,name]=candidates[name,chosen]
            coef,bias=models[domain,name]
            np.savez(OUT/f"{domain}_{name}.npz",coef=coef,bias=bias,penalty=chosen)
    pd.DataFrame(sweep,columns=["domain","model","penalty","tune_rmse"]).to_csv(OUT/"tuning.csv",index=False)
    pd.DataFrame(diagnostics,columns=["domain","model","penalty","gram_condition","regularized_condition"]).to_csv(OUT/"conditioning.csv",index=False)
    for row in META[META.role=="evaluate"].itertuples():
        x,y=flight(row.case_uid)
        for name in ("Persistence","AR","ARX"):
            error=-y if name=="Persistence" else predict_error(x,y,models[row.domain,name])
            axis=np.sqrt(np.mean(error**2,axis=0))
            rows.append((row.case_uid,row.association_group,row.task,row.domain,name,len(y),np.sqrt(np.mean(axis**2)),*axis))
    d=pd.DataFrame(rows,columns=["uid","group","task","domain","model","windows","rmse",*AXES])
    d.to_csv(OUT/"heldout_flights.csv",index=False)
    scores=["rmse",*AXES]
    sums=[]
    for keys in (["model"],["domain","model"],["task","model"],["domain","task","model"]):
        sums.append(d.groupby(keys)[scores].mean().reset_index().assign(scope="+".join(keys[:-1]) or "all"))
    pd.concat(sums,ignore_index=True).to_csv(OUT/"metrics.csv",index=False)
    w=d.pivot(index=["task","domain","group"],columns="model",values="rmse").reset_index()
    results=[]
    for scope,part in [("all",w),*w.groupby("domain"),*w.groupby("task")]:
        diff=part.assign(diff=part.ARX-part.AR)
        groups=diff.groupby(["task","group"]).agg(total=("diff","sum"),n=("diff","size"))
        rng=np.random.default_rng(9042)
        samples=np.zeros((5000,2))
        for _,task in groups.groupby(level="task"):
            values=task.to_numpy()
            samples+=values[rng.integers(len(values),size=(5000,len(values)))].sum(axis=1)
        lower,upper=np.quantile(samples[:,0]/samples[:,1],[.025,.975])
        results.append((scope,len(part),len(groups),diff["diff"].mean(),lower,upper,int((diff["diff"]<0).sum())))
    delta=pd.DataFrame(results,columns=["scope","flights","groups","ARX_minus_AR","ci_low","ci_high","improved_flights"])
    delta.to_csv(OUT/"paired.csv",index=False)
    print(pd.concat(sums[:2]).to_string(index=False))
    print(delta.to_string(index=False))
    print("split sha256",hashlib.sha256((AUDIT/"model_split.csv").read_bytes()).hexdigest())


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()

