"""Replay fixed GBT scores on new receiver groups with independent threshold calibration."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from previous_pilot import load_flight, aggregate_scores, OnlineDetectionPolicy, expit

OUT = Path(__file__).resolve().parent
PREVIOUS = Path("D:/UAV-Distributed-Diagnosis/async_donor_pilot_v1")
REFERENCE = json.loads((PREVIOUS/"reference.json").read_text(encoding="utf8"))
ARMS = tuple("ABCDEF")
PAIRS = (("waypoint", "velocity"), ("hover", "dece"), ("circling", "acce"))
GRID = (.70,.75,.80,.85,.875,.90,.925,.94,.95,.96,.97,.98,.985,.99,.995,.999,1.)
FAR_BUDGET = 3.31
BLOCK = 100


def order(value):
    return hashlib.sha256(f"communication-increment-v1|{value}".encode()).hexdigest()


def observation(z, motion):
    keep = z < 0
    if keep.sum() < 5:
        return None
    return np.r_[np.median(motion[keep],axis=0),
                 np.clip(np.median(z[keep])-REFERENCE["reference"],-1.5,1.5)]


def replay_log(t, probabilities, y, known, normal, threshold):
    policy = OnlineDetectionPolicy(onset_th=threshold)
    replay = aggregate_scores(t/1e6, probabilities, policy=policy)
    scored = np.isfinite(probabilities)
    if normal:
        normal_rows = known & (y==0)
        false_count = 0
        for event in replay["finalized_events"]:
            endpoints = [event["start_t"],event["end_t"]]
            lo, hi = np.searchsorted(t,np.rint(np.array(endpoints)*1e6))
            false_count += int(normal_rows[lo:hi+1].all())
        return false_count, (normal_rows & scored).sum()*.02, np.nan, np.nan
    onset = t[known & (y==1)]
    if not len(onset) or not np.any(scored & (t>=onset[0])):
        return 0,0.,np.nan,np.nan
    latency = min(((round(event["confirmed_t"]*1e6)-onset[0])/1e6
                   for event in replay["confirmations"]
                   if round(event["candidate_start_t"]*1e6)>=onset[0]),default=np.nan)
    return 0,0.,int(latency<=2.),latency


def stream(meta, split, schedule):
    # Each pair/domain has two distinct donor clients and one receiver.
    receiver_role = "calibration" if split=="calibration" else "evaluation"
    for pair_id,pair in enumerate(PAIRS):
        for domain in ("SIL","HIL"):
            part = meta[(meta.domain==domain) & meta.flight.isin(pair)]
            recipients = part[part.role==receiver_role]
            donors = part[part.role==f"donor_{split}"]
            roles = [sorted(recipients.loc[recipients.flight==task,"case_uid"],key=order) for task in pair]
            midpoint = (len(roles[0])+1)//2
            phases = [roles[0][:midpoint],roles[1],roles[0][midpoint:]]
            outgoing = [[[] for _ in phases] for _ in range(2)]
            for j,task in enumerate(pair):
                available = sorted(donors.loc[donors.flight==task,"case_uid"],key=order)
                slots = [(sender,phase) for phase in range(3) for sender in (1,0) if (phase+sender)%2==j]
                for i,uid in enumerate(available):
                    sender,phase = slots[i%len(slots)]
                    outgoing[sender][phase].append(uid)
            assert all(phases)
            records = part.set_index("case_uid")
            local = 0.
            packets = [None,None]
            tick = 0
            for phase,uids in enumerate(phases):
                # The first sender to publish alternates by receiver flight.
                for i,uid in enumerate(uids):
                    for sender in (i%2,1-i%2):
                        queue = outgoing[sender][phase]
                        lo,hi = i*len(queue)//len(uids),(i+1)*len(queue)//len(uids)
                        for donor in queue[lo:hi]:
                            tick += 1
                            _, dz, _, _, dm = load_flight(donor)
                            obs = observation(dz,dm)
                            if obs is not None:
                                packets[sender] = (obs.astype(np.float32),tick)
                            schedule.append((split,pair_id,domain,phase,tick,donor,sender,obs is not None))
                    tick += 1
                    schedule.append((split,pair_id,domain,phase,tick,uid,-1,False))
                    t,z,y,known,motion = load_flight(uid)
                    adjusted = np.tile(z,(len(ARMS),1))
                    previous_motion = None
                    used = 0
                    for lo in range(0,len(z),BLOCK):
                        hi = min(lo+BLOCK,len(z))
                        offsets = np.array([0.,local,local*.5,local*.5,local*.5,local*.5])
                        if previous_motion is not None and all(packet is not None for packet in packets):
                            assert all(packet[1]<tick for packet in packets)
                            first,second = (packet[0] for packet in packets)
                            distance = np.linalg.norm((np.array([first[:2],second[:2]])-previous_motion)/REFERENCE["scale"],axis=1)
                            chosen,other = (first,second) if distance[0]<=distance[1] else (second,first)
                            offsets[3:] += .5*np.array([(first[2]+second[2])/2,chosen[2],other[2]])
                            used += int(np.isfinite(z[lo:hi]).sum())
                        adjusted[:,lo:hi] -= np.minimum(REFERENCE["cap"],offsets)[:,None]
                        obs = observation(z[lo:hi],motion[lo:hi])
                        if obs is not None:
                            previous_motion = obs[:2]
                            local = .75*local+.25*obs[2]
                    yield records.loc[uid],uid,t,expit(adjusted),y,known,used,int(np.isfinite(z).sum())


def main():
    meta = pd.read_csv(PREVIOUS/"split.csv",dtype={"association_group":str})
    prior = meta.role.copy()
    meta["role"] = "evaluation"
    for (task, cls), p in meta[prior=="receiver"].groupby(["flight","cls"]):
        groups = sorted(p.association_group.unique(),key=order)
        for i,g in enumerate(groups):
            if cls=="no_fault" and i>=1:
                role = "calibration"
            else:
                split = "calibration" if (i+sum(map(ord,task)))%2==0 else "evaluation"
                role = f"donor_{split}"
            meta.loc[meta.association_group==g,"role"] = role
    assert meta.case_uid.is_unique and meta.groupby("association_group").role.nunique().eq(1).all()
    assert prior[meta.role=="evaluation"].eq("donor").all()
    assert set(meta.case_uid).isdisjoint(REFERENCE["source_ids"])
    meta.assign(prior_role=prior).to_csv(OUT/"split.csv",index=False)
    schedule, calib = [], []
    for row,uid,t,ps,y,known,used,scored in stream(meta,"calibration",schedule):
        assert row.cls=="no_fault"
        for arm,probabilities in zip(ARMS,ps):
            for onset in GRID:
                fp,sec,_,_ = replay_log(t,probabilities,y,known,True,onset)
                calib.append((uid,arm,onset,fp,sec))
    sweep = pd.DataFrame(calib,columns="uid arm onset false_events normal_s".split())
    sweep = sweep.groupby(["arm","onset"],as_index=False)[["false_events","normal_s"]].sum()
    sweep["far"] = sweep.false_events*3600/sweep.normal_s
    sweep.to_csv(OUT/"calibration.csv",index=False)
    chosen = sweep[sweep.far<=FAR_BUDGET].sort_values("onset").drop_duplicates("arm").set_index("arm")
    assert set(chosen.index)==set(ARMS)
    chosen.to_csv(OUT/"thresholds.csv")
    print("thresholds fixed",chosen.to_string(),flush=True)
    results = []
    for row,uid,t,ps,y,known,used,scored in stream(meta,"evaluation",schedule):
        for arm,p in zip(ARMS,ps):
            for op,onset in (("calibrated",chosen.at[arm,"onset"]),("common",.95)):
                fp,sec,hit,delay = replay_log(t,p,y,known,row.cls=="no_fault",onset)
                results.append((uid,row.association_group,row.domain,row.flight,row.cls,op,arm,fp,sec,hit,delay,used,scored))
        if len(results)%480==0:
            print("receiver flights",len(results)//12,flush=True)
    d = pd.DataFrame(results,columns="uid group domain task cls operating arm false_events normal_s timely delay shared_frames scored".split())
    d.to_csv(OUT/"cases.csv",index=False)
    s = pd.DataFrame(schedule,columns="split pair domain phase tick uid sender sent".split())
    assert s.uid.is_unique and set(s.uid)==set(meta.case_uid)
    s.to_csv(OUT/"schedule.csv",index=False)


if __name__ == "__main__":
    main()

