"""Replay asynchronous donor messages on source validation flights. Run python -B pilot.py."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

OUT = Path(__file__).resolve().parent
ROOT = Path("D:/UAV-Fault-Diagnosis")
DATA = Path("D:/UAV-Data")
sys.path.insert(0, str(ROOT / "packages/uav_fault"))
from uav_fault.online.event_replay import aggregate_scores
from uav_fault.online.detection_policy import OnlineDetectionPolicy

ARMS = ("frozen", "local", "shared", "shuffled", "protected", "protected_shuffled")
POLICY = OnlineDetectionPolicy(onset_th=0.95)
PAIRS = (("hover", "waypoint"), ("acce", "velocity"), ("circling", "dece"))
BLOCK = 100
LIMIT = 1.5


def order(uid):
    return hashlib.sha256(("uav-async-v1|" + uid).encode()).hexdigest()


def load_flight(uid, motion=True):
    name = uid.replace("/", "__") + ".npz"
    with np.load(DATA / "ens_event_threshold_v1_scores" / name) as d:
        t, p, y, known = (d[k] for k in ("timestamp_us", "gbt", "reference_state", "row_label_valid"))
    z = logit(np.clip(p.astype(float), 1e-6, 1-1e-6))
    if not motion:
        return t, z, y, known
    with np.load(DATA / "causal_input_v1/cases" / name) as d:
        assert np.array_equal(t, d["timestamp_us"])
        x = d["canonical_rows"]
    signature = np.log1p(np.column_stack([np.linalg.norm(x[:, 8:11], axis=1),
                                           np.linalg.norm(x[:, 19:22], axis=1)]))
    assert np.isfinite(signature[np.isfinite(z)]).all()
    return t, z, y, known, signature


def observation(z, motion):
    trusted = np.flatnonzero(z < 0)
    if len(trusted) < 5:
        return None
    return np.r_[np.median(motion[trusted], axis=0),
                 np.clip(np.median(z[trusted]) - reference, -LIMIT, LIMIT)]


def measure(t, z, known, y, is_normal):
    replay = aggregate_scores(t / 1e6, expit(z), policy=POLICY)
    scored = np.isfinite(z)
    if is_normal:
        normal = known & (y == 0)
        false = 0
        for e in replay["finalized_events"]:
            lo, hi = np.searchsorted(t, np.rint(np.array([e["start_t"], e["end_t"]])*1e6))
            false += int(normal[lo:hi+1].all())
        return false, (normal & scored).sum() * .02, np.nan, np.nan
    starts = np.flatnonzero(known & (y == 1))
    if not len(starts):
        return 0, 0., np.nan, np.nan
    onset = t[starts[0]]
    if not np.any(scored & (t >= onset)):
        return 0, 0., np.nan, np.nan
    latencies = [(round(e["confirmed_t"]*1e6)-onset)/1e6 for e in replay["confirmations"]
                 if round(e["candidate_start_t"]*1e6) >= onset]
    delay = min(latencies, default=np.nan)
    return 0, 0., int(delay <= 2.), delay


if __name__ == "__main__":
    events = pd.read_csv(ROOT/"artifacts/gbt_event_operating_point_v1/events_per_case.csv",
                         dtype={"association_group":str})
    base = events[(events.arm=="GBT") & (events.onset_th==0.95)].copy()
    meta = base[base.split=="val"].drop(columns="association_group").merge(
        pd.read_csv(DATA/"causal_input_v1/ledgers/val_all_windows.csv",
                    usecols=["case_uid","association_group"], dtype=str).drop_duplicates(),
        on="case_uid", validate="one_to_one")
    train = base[base.split=="train"]
    assert len(meta)==555 and not set(train.association_group.astype(int)) & set(meta.association_group.astype(int))
    source_ids, normal_centres, normal_signatures, fault_margins = [], [], [], {}
    for (task, cls), part in train.groupby(["flight","cls"]):
        groups = sorted(part.association_group.unique(), key=order)[:8]
        for row in part[part.association_group.isin(groups)].itertuples():
            source_ids.append(row.case_uid)
            if cls=="no_fault":
                t,z,y,known,motion = load_flight(row.case_uid)
                keep = known & (y==0) & (z<0)
                if keep.any():
                    normal_centres.append(np.median(z[keep]))
                    normal_signatures.append(np.median(motion[keep], axis=0))
                continue
            t,z,y,known = load_flight(row.case_uid, False)
            idx = np.flatnonzero(known & (y==1))
            if not len(idx):
                continue
            first = t[idx[0]]
            region = z[(t>=first) & (t<=first+2000000)]
            if len(region)<3:
                continue
            streak = np.lib.stride_tricks.sliding_window_view(region, 3).min(axis=1)
            good = streak[np.isfinite(streak)] - logit(.95)
            if len(good) and good.max()>=0:
                fault_margins.setdefault(cls, []).append(float(good.max()))
    reference = np.median(normal_centres)
    scale = np.maximum(np.subtract(*np.percentile(normal_signatures, [75,25], axis=0)), .05)
    # Retain >=95% of initially suprathreshold three-frame streaks per source fault class (flight level).
    caps = {k:sorted(v)[int(.05*len(v))] for k,v in fault_margins.items()}
    assert len(caps)==6
    cap = min(LIMIT, min(caps.values()))
    info = dict(source_flights=len(source_ids), reference=float(reference), scale=scale.tolist(),
                caps=caps, anchor_counts={k:len(v) for k,v in fault_margins.items()}, cap=cap,
                packet_payload_bytes=12, source_ids=source_ids)
    (OUT/"reference.json").write_text(json.dumps(info, indent=2), encoding="utf8")

    roles = {}
    for _, part in meta.groupby(["flight","cls"]):
        for i,g in enumerate(sorted(part.association_group.unique(), key=order)):
            roles[g] = "donor" if i%3==0 else "receiver"
    meta["role"] = meta.association_group.map(roles)
    meta[["case_uid","association_group","domain","flight","cls","role"]].to_csv(OUT/"split.csv",index=False)
    records, schedule, trace = [], [], []
    for pair_id, pair in enumerate(PAIRS):
        for domain in ("SIL","HIL"):
            sub = meta[(meta.domain==domain) & meta.flight.isin(pair)]
            src = [sorted(sub[(sub.role=="donor") & (sub.flight==task)].case_uid,key=order) for task in pair]
            rec = [sorted(sub[(sub.role=="receiver") & (sub.flight==task)].case_uid,key=order) for task in pair]
            # A->B->A at receiver. Both senders advance ahead of each phase, in opposite task order.
            half = (len(rec[0])+1)//2
            rh = [rec[0][:half],rec[1],rec[0][half:]]
            # Split each task's logs across both senders without repeating any flight.
            da,db = [[],[],[]],[[],[],[]]
            for j,s in enumerate(src):
                slots = [(da,ph) for ph in range(3) if ph%2==j] + [(db,ph) for ph in range(3) if ph%2!=j]
                for i,uid in enumerate(s):
                    stream,ph=slots[i%len(slots)]
                    stream[ph].append(uid)
            local = 0.
            packets = [None,None]
            tick = 0
            for ph,flights in enumerate(rh):
                for n,uid in enumerate(flights):
                    for sender,queue in enumerate((da[ph],db[ph])):
                        lo=n*len(queue)//len(flights)
                        hi=(n+1)*len(queue)//len(flights)
                        for did in queue[lo:hi]:
                            tick+=1
                            _,dz,_,_,dm = load_flight(did)
                            # Completed donor flight only. No donor labels enter its packet.
                            obs = observation(dz,dm)
                            if obs is not None:
                                packets[sender]=(obs.astype(np.float32),did,tick)
                            schedule.append((pair_id,domain,ph,tick,"donor",sender,did,obs is not None))
                    tick+=1
                    schedule.append((pair_id,domain,ph,tick,"receiver",-1,uid,False))
                    t,z,y,known,motion = load_flight(uid)
                    scores = {a:z.copy() for a in ARMS}
                    previous_motion = None
                    for lo in range(0,len(z),BLOCK):
                        hi=min(lo+BLOCK,len(z))
                        offsets = dict(frozen=0.,local=local,shared=local,shuffled=local)
                        selected=-1
                        if previous_motion is not None and all(p is not None for p in packets):
                            assert max(p[2] for p in packets)<tick
                            selected=int(np.argmin([np.linalg.norm((p[0][:2]-previous_motion)/scale) for p in packets]))
                            offsets["shared"]=.5*(local+float(packets[selected][0][2]))
                            offsets["shuffled"]=.5*(local+float(packets[1-selected][0][2]))
                        offsets["protected"]=min(cap,offsets["shared"])
                        offsets["protected_shuffled"]=min(cap,offsets["shuffled"])
                        for a in ARMS:
                            scores[a][lo:hi]-=offsets[a]
                        trace.append((uid,lo,hi,selected,
                                      packets[selected][1] if selected>=0 else "",
                                      packets[1-selected][1] if selected>=0 else "",
                                      local,offsets["shared"],offsets["shuffled"],offsets["protected"],
                                      int(np.isfinite(z[lo:hi]).sum())))
                        obs=observation(z[lo:hi],motion[lo:hi])
                        if obs is not None:
                            previous_motion=obs[:2]
                            local=.75*local+.25*obs[2]
                    row=sub.loc[sub.case_uid==uid].iloc[0]
                    for a in ARMS:
                        false,sec,hit,delay=measure(t,scores[a],known,y,row.cls=="no_fault")
                        records.append((pair_id,domain,ph,uid,row.association_group,row.cls,a,false,sec,hit,delay))
                        if a=="frozen" and row.cls=="no_fault":
                            assert false==row.false_events and np.isclose(sec,row.normal_exposure_s)
                        if a=="frozen" and np.isfinite(hit):
                            assert hit==int(row.confirm_latency_s<=2.0+1e-9)
            print("finished",pair_id,domain,flush=True)

    d=pd.DataFrame(records,columns="pair domain phase uid group cls arm false_events normal_s timely delay_s".split())
    d.to_csv(OUT/"cases.csv",index=False)
    pd.DataFrame(schedule,columns="pair domain phase tick role sender uid sent".split()).to_csv(OUT/"schedule.csv",index=False)
    pd.DataFrame(trace,columns="uid start end selected donor swapped local shared shuffled protected scored".split()).to_csv(OUT/"updates.csv",index=False)
    s=d.groupby("arm").agg(false_events=("false_events","sum"),normal_s=("normal_s","sum"),
                           detected=("timely","sum"),evaluable=("timely","count"))
    s["false_per_h"]=s.false_events*3600/s.normal_s
    s.to_csv(OUT/"summary.csv")
    d[d.cls!="no_fault"].groupby(["arm","cls"]).timely.agg(["sum","count","size"]).to_csv(OUT/"faults.csv")
    print(s.to_string(),flush=True)

