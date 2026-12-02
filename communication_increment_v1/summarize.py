"""Summarize paired flight results and resample complete association groups."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
d=pd.read_csv(OUT/"cases.csv",dtype={"group":str})
meta=pd.read_csv(OUT/"split.csv",dtype={"association_group":str})
schedule=pd.read_csv(OUT/"schedule.csv")
assert not d.duplicated(["uid","arm","operating"]).any()
assert set(d.uid)==set(meta.loc[meta.role=="evaluation","case_uid"])
assert d.groupby(["uid","operating"]).arm.nunique().eq(6).all()
assert d.groupby("uid").timely.count().isin([0,12]).all()
summary=d.groupby(["operating","arm"]).agg(
    timely=("timely","sum"),evaluable=("timely","count"),false_events=("false_events","sum"),
    normal_s=("normal_s","sum"),mean_detected_delay_s=("delay","mean")).reset_index()
summary["far"]=summary.false_events*3600/summary.normal_s
summary["rate"]=summary.timely/summary.evaluable
summary.to_csv(OUT/"summary.csv",index=False)

changes, ci, details=[],[],[]
for operating,p in d.groupby("operating"):
    w=p.pivot(index=["uid","group","domain","task","cls"],columns="arm",values="timely").dropna()
    n=p[p.cls=="no_fault"].pivot(index=["uid","group","domain","task","cls"],columns="arm",values="false_events")
    for label,a,b in [("D-C","D","C"),("E-D","E","D"),("E-F","E","F")]:
        diff=w[a]-w[b]
        changed=w.loc[diff!=0,[a,b]].copy()
        changed.columns=["candidate","baseline"]
        details.append(changed.assign(comparison=label,operating=operating))
        for cls,x in diff.groupby(level="cls"):
            changes.append((operating,label,cls,len(x),int((x>0).sum()),int((x<0).sum())))
        for axis in ("domain","task"):
            for key,x in diff.groupby(level=axis):
                changes.append((operating,label,key,len(x),int((x>0).sum()),int((x<0).sum())))
        delta=n[a]-n[b]
        seconds=p[(p.cls=="no_fault")&(p.arm==a)].set_index("uid").normal_s
        secs=seconds.loc[n.index.get_level_values("uid")].to_numpy()
        groups=[item.to_numpy() for _,item in (diff.to_frame("diff").assign(total=1)
                .groupby(level=["cls","group"]).sum().groupby(level="cls"))]
        normal=(delta.to_frame("diff").assign(total=secs).groupby(level="group").sum().to_numpy())
        rng=np.random.default_rng(9047)
        resampled=[]
        for v in [*groups,normal]:
            ids=rng.integers(len(v),size=(5000,len(v)))
            resampled.append(v[ids].sum(axis=1))
        faults=np.sum(resampled[:-1],axis=0)
        normals=resampled[-1]
        for metric,values in (("timely_pp",100*faults[:,0]/faults[:,1]),
                              ("far_per_h",3600*normals[:,0]/normals[:,1])):
            lo,hi=np.quantile(values,[.025,.975])
            point=100*diff.mean() if metric=="timely_pp" else 3600*delta.sum()/np.sum(secs)
            ci.append((operating,label,metric,point,lo,hi))
        jointly=w[(w[a]==1)&(w[b]==1)].index.get_level_values("uid")
        delays=p[p.uid.isin(jointly)].pivot(index="uid",columns="arm",values="delay")
        ci.append((operating,label,"paired_mean_delay_s_common_timely",float((delays[a]-delays[b]).mean()),np.nan,np.nan))
pd.DataFrame(changes,columns="operating comparison subgroup evaluable gains losses".split()).to_csv(OUT/"paired_subgroups.csv",index=False)
pd.DataFrame(ci,columns="operating comparison metric difference ci_low ci_high".split()).to_csv(OUT/"paired_intervals.csv",index=False)
pd.concat(details).to_csv(OUT/"changed_events.csv")
print("roles\n",meta.groupby("role").agg(flights=("case_uid","size"),groups=("association_group","nunique")))
print("packets\n",schedule.groupby("split").sent.sum())
print("coverage\n",d[(d.operating=="calibrated")&(d.arm=="D")][["shared_frames","scored"]].sum())
print("summary\n",summary.to_string(index=False))
print("pairs\n",pd.DataFrame(ci).to_string(index=False))

