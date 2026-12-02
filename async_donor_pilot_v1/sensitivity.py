from pilot import OUT, load_flight, measure
import pandas as pd
import json
cap=json.loads((OUT/'reference.json').read_text(encoding='utf8'))['cap']

d=pd.read_csv(OUT/"cases.csv",dtype={"group":str})
frozen=d[d.arm=="frozen"].set_index("uid")
trace=pd.read_csv(OUT/"updates.csv")
rows=[]
for uid,block in trace.groupby("uid",sort=False):
    t,z,y,known=load_flight(uid,False)
    offsets=.5*(block.shared+block.shuffled)
    for arm, scores in (("mean_donor",z-offsets.to_numpy().repeat(block.end-block.start)),
                        ("protected_mean_donor",z-offsets.clip(upper=cap).to_numpy().repeat(block.end-block.start)),("fixed_plus_half_logit",z+.5)):
        row=frozen.loc[uid].copy()
        fp,sec,hit,delay=measure(t,scores,known,y,row.cls=="no_fault")
        row[["arm","false_events","normal_s","timely","delay_s"]]=(arm,fp,sec,hit,delay)
        row["uid"]=uid
        rows.append(row)
extra=pd.DataFrame(rows)
extra.to_csv(OUT/"sensitivity_cases.csv",index=False)
print(extra.groupby("arm")[["false_events","timely","normal_s"]].sum().to_string())
print(extra.groupby(["cls","arm"]).timely.sum().unstack().to_string())


