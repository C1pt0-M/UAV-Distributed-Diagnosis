"""Audit packet ordering and replay the anchor-only control from the saved local updates."""
import json
import numpy as np
import pandas as pd
from pilot import OUT, load_flight, measure

info=json.loads((OUT/"reference.json").read_text(encoding="utf8"))
split=pd.read_csv(OUT/"split.csv",dtype={"association_group":str})
sched=pd.read_csv(OUT/"schedule.csv")
trace=pd.read_csv(OUT/"updates.csv")
d=pd.read_csv(OUT/"cases.csv",dtype={"group":str})
assert sched.uid.is_unique and set(sched.uid)==set(split.case_uid)
assert split.groupby("association_group").role.nunique().max()==1
order=sched.set_index("uid")
used=trace[(trace.selected>=0) & (trace.scored>0)].copy()
for col in ["donor","swapped"]:
    ids=order.loc[used[col]]
    targets=order.loc[used.uid]
    assert (ids.tick.to_numpy()<targets.tick.to_numpy()).all()
    for key in ["domain","pair"]:
        assert np.array_equal(ids[key].to_numpy(), targets[key].to_numpy())
    assert (ids.role=="donor").all()
logs=d[d.arm=="local"].set_index("uid")
more=[]
for uid,block in trace.groupby("uid",sort=False):
    t,z,y,known=load_flight(uid,False)
    assert block.start.iat[0]==0 and block.end.iat[-1]==len(t)
    assert np.array_equal(block.start.to_numpy()[1:],block.end.to_numpy()[:-1])
    guarded=z-np.repeat(np.minimum(info["cap"],block.local),block.end-block.start)
    row=logs.loc[uid].copy()
    false,sec,hit,delay=measure(t,guarded,known,y,row.cls=="no_fault")
    row[["arm","false_events","normal_s","timely","delay_s"]]=("local_protected",false,sec,hit,delay)
    row["uid"]=uid
    more.append(row)
d=pd.concat([d,pd.DataFrame(more)],ignore_index=True)
d[d.arm=="local_protected"].to_csv(OUT/"local_protected_cases.csv",index=False)
groups=d.groupby("arm")
summary=groups.agg(false_events=("false_events","sum"),normal_s=("normal_s","sum"),
                   timely=("timely","sum"),evaluable=("timely","count"))
summary["far"]=summary.false_events*3600/summary.normal_s
assert summary.normal_s.nunique()==summary.evaluable.nunique()==1
summary.to_csv(OUT/"comparison.csv")
faults=d[d.cls!="no_fault"].groupby(["cls","arm"]).timely.agg(["sum","count","size"])
faults.to_csv(OUT/"fault_comparison.csv")
w=d.pivot(index=["uid","cls","group"],columns="arm",values="timely").dropna()
changes=w[w.nunique(axis=1)>1]
changes.to_csv(OUT/"changed_events.csv")
normal=d[d.cls=="no_fault"].pivot(index="uid",columns="arm",values="false_events")
normal[normal.nunique(axis=1)>1].to_csv(OUT/"changed_normal_flights.csv")
cond_match=lambda col: used[col].str.split("/").str[1].eq(used.uid.str.split("/").str[1])
def paired(a,b):
    return {"gain":int((w[a]>w[b]).sum()),"loss":int((w[a]<w[b]).sum()),
            "fewer_false_flights":int((normal[a]<normal[b]).sum()),
            "more_false_flights":int((normal[a]>normal[b]).sum())}
pairs={f"{a}_vs_{b}":paired(a,b) for a,b in [
    ("shared","local"),("shared","shuffled"),("protected","shared"),("protected","local_protected"),
    ("protected","protected_shuffled"),("protected","frozen"),("local","frozen")]}
audit=dict(receiver_logs=len(logs),receiver_groups=int(logs.group.nunique()),
           donor_logs=int((split.role=="donor").sum()),
           donor_groups=int(split.loc[split.role=="donor","association_group"].nunique()),
           normal_logs=len(normal),fault_logs=int((logs.cls!="no_fault").sum()),
           unevaluable=int(((logs.cls!="no_fault")&logs.timely.isna()).sum()),
           packets=int(sched.sent.sum()),payload_bytes=int(sched.sent.sum())*12,
           scored_frames=int(trace.scored.sum()),paired_frames=int(used.scored.sum()),
           distinct_update_frames=int(used.loc[~np.isclose(used.shared,used.shuffled),"scored"].sum()),
           matched_task_fraction=float(np.average(cond_match("donor"),weights=used.scored)),
           swapped_task_fraction=float(np.average(cond_match("swapped"),weights=used.scored)),
           capped_fraction=float(np.average(trace.shared>info["cap"],weights=trace.scored)),
           paired=pairs)
(OUT/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
print(summary.to_string()); print(faults["sum"].unstack().to_string()); print(json.dumps(audit))

