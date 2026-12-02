"""Audit normal source-training flights and original ULog spot checks. Run with python -B audit.py."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from pyulog import ULog

OUT=Path(__file__).resolve().parent
BASE=Path("D:/UAV-Data/causal_input_v1")
ROOT=Path("D:/UAV-Fault-Diagnosis")
sys.path.insert(0,str(ROOT/"packages/uav_fault"))
from uav_fault.causal_pipeline import GROUPS

policy=json.loads((BASE/"input_contract.json").read_text(encoding="utf8"))
cols=policy["columns"]
m=pd.read_csv(BASE/"ledgers/train_all_windows.csv",usecols=["case_uid","association_group"],dtype=str).drop_duplicates()
m=m[m.case_uid.str.contains("/no_fault/")].copy()
m["domain"]=m.case_uid.str.split("/").str[0]
m["task"]=m.case_uid.str.split("/").str[1]
m=m[m.case_uid.map(lambda u:(BASE/"cases"/(u.replace("/","__")+".npz")).is_file())]
raw_ids=set(m.sort_values("case_uid").groupby(["domain","task"]).case_uid.first())
cases, stats, timing, native=[],[],[],[]
for row in m.itertuples():
    uid=row.case_uid
    key=uid.replace("/","__")
    with np.load(BASE/"cases"/(key+".npz")) as z:
        t=z["timestamp_us"]; x=z["canonical_rows"]; old=z["row_input_valid"]
        assert np.all(np.diff(t)==20000) and x.shape==(len(t),26)
        ok=z["controls__valid"] & z["gyro__valid"] & z["row_label_valid"] & (z["reference_state"]==0)
        record=json.loads((BASE/"case_records"/(key+".json")).read_text(encoding="utf8"))
        ok &= not bool(record.get("clock_review", False))
        # A whole-flight quarantine can be recorded outside the topic masks.
        if not old.any():
            ok[:]=False
        idx=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(ok,10).all(axis=1))+4
        idx=idx[z["gyro__observation_us"][idx+5]>t[idx]]
        for g in ("controls","outputs","gyro"):
            mask=z[g+"__valid"]
            obs=z[g+"__observation_us"]; avail=z[g+"__available_us"]
            assert np.all(obs[mask]<=avail[mask]) and np.all(avail[mask]<=t[mask])
            repeat=(obs[1:]==obs[:-1]) & mask[1:] & mask[:-1]
            timing.append((uid,row.domain,g,int(mask.sum()),int(repeat.sum()),int((mask[1:]&mask[:-1]).sum()),*(np.percentile((t[mask]-obs[mask])/1000,[50,95]) if mask.any() else (np.nan,np.nan))))
        clean=x[old]
        a=clean[:,11:14]
        norm=np.linalg.norm(a,axis=1)
        finite=np.isfinite(clean[:,25])
        eig=np.linalg.eigvalsh(np.cov(clean[:,:3].T)) if len(clean)>1 else [np.nan]*3
        cases.append((uid,row.association_group,row.domain,row.task,len(t),int(old.sum()),len(idx),*eig,
                      int(finite.sum()),float(np.max(np.abs(clean[finite,25]-norm[finite]))) if finite.any() else np.nan))
        for j,c in enumerate(cols):
            if len(clean):
                stats.append((uid,row.domain,c,*np.percentile(clean[:,j],[0,5,50,95,100])))
        if uid in raw_ids:
            path,=list((Path("D:/RflyMAD")/uid/"Log").glob("*.ulg"))
            log=ULog(str(path),[v[0] for v in GROUPS.values()])
            raw={d.name:d.data for d in log.data_list if d.multi_id==0}
            for g,(topic,clock,fields) in GROUPS.items():
                mask=z[g+"__valid"]; ix=z[g+"__source_index_original"][mask]; d=raw[topic]
                expected=np.column_stack([d[f][ix] for _,f in fields])
                assert np.array_equal(expected,x[mask][:,[cols.index(c) for c,_ in fields]])
                assert np.array_equal(d["timestamp"][ix],z[g+"__available_us"][mask])
            n=raw["actuator_outputs"]["noutputs"][z["outputs__source_index_original"][z["outputs__valid"]]]
            native.append((uid,str(path),log.msg_info_dict.get("ver_sw"),log.initial_parameters.get("SYS_AUTOSTART"),n.min(),n.max()))
pd.DataFrame(cases,columns="uid group domain task rows all_valid arx_samples eig_low eig_mid eig_high acc_norm_finite acc_norm_maxdiff".split()).to_csv(OUT/"flights.csv",index=False)
pd.DataFrame(stats,columns="uid domain channel min p05 median p95 max".split()).to_csv(OUT/"channel_stats.csv",index=False)
pd.DataFrame(timing,columns="uid domain topic valid repeated adjacent age_median_ms age_p95_ms".split()).to_csv(OUT/"timing.csv",index=False)
pd.DataFrame(native,columns="uid path firmware airframe noutputs_min noutputs_max".split()).to_csv(OUT/"native_checks.csv",index=False)


# Split before any model fitting; SIL/HIL records share the same group string.
import hashlib
manifest=m.copy()
for task,part in manifest.groupby("task"):
    groups=sorted(part.association_group.unique(),key=lambda g: hashlib.sha256(("rfly-arx-v1|"+g).encode()).digest())
    n=len(groups)
    for i,g in enumerate(groups):
        role="fit" if i<3*n//5 else ("tune" if i<3*n//5+n//5 else "evaluate")
        manifest.loc[manifest.association_group==g,"role"]=role
assert manifest.groupby("association_group").role.nunique().eq(1).all()
manifest.to_csv(OUT/"model_split.csv",index=False)
print(manifest.groupby("role").agg(flights=("case_uid","size"),groups=("association_group","nunique")))
