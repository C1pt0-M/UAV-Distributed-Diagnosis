"""Source-train feasibility pilot. Run with python -B pilot.py from this isolated directory."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
ROOT = Path('D:/UAV-Fault-Diagnosis')
DATA = Path('D:/UAV-Data/causal_input_v1')
sys.path.insert(0, str(ROOT / 'packages/uav_fault'))
from uav_fault.online.detection_policy import OnlineDetectionPolicy
from uav_fault.online.event_replay import aggregate_scores

TARGET = 'accelerometer'
CONTROL = 'gyroscope'
TASKS = ['acce', 'waypoint']
DONORS = ['hover', 'circling']
GRID = np.arange(45, 100, 5) / 100
CAP = 27.19164090991732
ARMS = ['local', 'other_counts', 'same_counts', 'pooled_same']
POLICIES = {float(t): OnlineDetectionPolicy(onset_th=float(t)) for t in GRID}


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def stats(x):
    return np.concatenate([x.mean(2), x.std(2), x.min(2), x.max(2), np.abs(np.diff(x, axis=2)).mean(2)], axis=1)


def path_for(area, uid):
    return DATA / area / (uid.replace('/', '__') + '.npz')


def training_windows(uid):
    with np.load(path_for('windows', uid)) as z:
        return stats(z['x'].astype(np.float32)), z['y'].astype(int)


def stream(uid):
    with np.load(path_for('cases', uid)) as z:
        rows = z['canonical_rows'].astype(float)
        valid = z['row_input_valid'].astype(bool)
        grid = z['timestamp_us'].astype(np.int64)
        labels = z['reference_state']
        known = z['row_label_valid'].astype(bool)
    rows[:, 25] = np.linalg.norm(rows[:, 11:14], axis=1)
    v = np.lib.stride_tricks.sliding_window_view(rows, 150, axis=0)
    bad = np.r_[0, np.cumsum(~valid)]
    starts = np.flatnonzero(bad[150:] == bad[:-150])
    chunks = []
    for step in range(0, len(starts), 256):
        x = v[starts[step:step + 256]].copy()
        x[:, 14] -= x[:, 14, :1]
        chunks.append(stats(x.astype(np.float32)))
    ends = starts + 149
    onset = np.flatnonzero(known & (labels == 1))
    return (grid, ends, np.concatenate(chunks) if chunks else np.empty((0, 130), np.float32),
            known & (labels == 0), int(grid[onset[0]]) if len(onset) else None)


def record(grid, ends, normal, onset, scores, threshold):
    events = aggregate_scores(grid / 1e6, scores, policy=POLICIES[threshold])
    if onset is None:
        false = 0
        for e in events['finalized_events']:
            lo, hi = np.searchsorted(grid, [round(e['start_t']*1e6), round(e['end_t']*1e6)])
            false += int(normal[lo:hi + 1].all())
        return false, float(normal[ends].sum() * 0.02), None
    if not (grid[ends] >= onset).any():
        return 0, 0.0, None
    timely = any(round(c['candidate_start_t']*1e6) >= onset and
                 round(c['confirmed_t']*1e6) <= onset+2000000 for c in events['confirmations'])
    return 0, 0.0, int(timely)


def forest(x, y):
    return ExtraTreesClassifier(n_estimators=40, max_depth=8, min_samples_leaf=10,
                               max_features=0.6, random_state=42, n_jobs=1).fit(x, y)


def leaf_tables(model, x, y, donor_batches):
    tables = []
    for tree in model.estimators_:
        size = tree.tree_.node_count
        leaf = tree.apply(x)
        positive = np.bincount(leaf, weights=y, minlength=size)
        total = np.bincount(leaf, minlength=size)
        for donor in donor_batches:
            count = np.bincount(tree.apply(donor), minlength=size)
            positive += count
            total += count
        tables.append(np.divide(positive, total, out=np.zeros(size), where=total > 0))
    return tables


def score_tables(leaves, tables):
    return np.mean([tab[leaf] for tab, leaf in zip(tables, leaves)], axis=0)


source = ROOT / 'artifacts/gbt_event_operating_point_v1/events_per_case.csv'
meta = pd.read_csv(source, dtype={'association_group':str}, usecols=[
    'split','arm','onset_th','case_uid','association_group','flight','cls','domain'])
meta = meta[(meta.split=='train') & (meta.arm=='GBT') & (meta.onset_th==0.95)].copy()
assert len(meta)==2580 and meta.case_uid.is_unique and meta.association_group.nunique()==1296
folds = {}
for (task, cls), part in meta.groupby(['flight','cls']):
    groups = sorted(part.association_group.unique(), key=lambda g: key('split-v1|'+g))
    folds.update({g: i%3 for i,g in enumerate(groups)})
meta['fold'] = meta.association_group.map(folds)
manifest, results, calibration, folds_info = [], [], [], []
with threadpool_limits(limits=2):
    donors = {}
    for cls in [TARGET, CONTROL]:
        batches = []
        for donor_task in DONORS:
            sub = meta[(meta.flight==donor_task) & (meta.cls==cls)]
            blocks = []
            for group in sorted(sub.association_group.unique(), key=lambda g:key('donor-v1|'+g)):
                pair = sub[sub.association_group==group].sort_values('domain')
                if list(pair.domain)!=['HIL','SIL']:
                    continue
                xy = [training_windows(uid) for uid in pair.case_uid]
                if any(np.sum(y==1)<16 for x,y in xy):
                    continue
                for uid,(x,y) in zip(pair.case_uid,xy):
                    pos = np.flatnonzero(y==1)
                    blocks.append(x[pos[np.linspace(0,len(pos)-1,16,dtype=int)]])
                    manifest.append(dict(task=donor_task,fold=-1,role='donor_'+cls,group=group,uid=uid))
                if len(blocks)==8:
                    break
            assert len(blocks)==8
            batches.append(np.concatenate(blocks))
        donors[cls]=batches

    for task in TASKS:
        site=meta[meta.flight==task].copy()
        streams={}
        needed=site[site.cls.isin(['no_fault',TARGET,CONTROL])]
        for uid in needed.case_uid:
            streams[uid]=stream(uid)
        print(task,'replay inputs ready',len(streams),flush=True)
        for f in range(3):
            tr=site[site.fold==f]
            cal=site[(site.fold==(f+1)%3)&(site.cls=='no_fault')]
            ev=site[(site.fold==(f+2)%3)&site.cls.isin(['no_fault',TARGET,CONTROL])]
            rare=min(tr.loc[tr.cls==TARGET,'association_group'].unique(),key=lambda g:key('rare-v1|'+g))
            tr=tr[(tr.cls!=TARGET)|(tr.association_group==rare)]
            assert set(tr.association_group).isdisjoint(cal.association_group) and set(ev.association_group).isdisjoint(set(tr.association_group)|set(cal.association_group))
            for role,p in [('train',tr),('calibrate',cal),('evaluate',ev)]:
                for row in p.itertuples():
                    manifest.append(dict(task=task,fold=f,role=role,group=row.association_group,uid=row.case_uid))
            xy=[training_windows(uid) for uid in tr.case_uid if path_for('windows',uid).exists()]
            x=np.concatenate([v[0] for v in xy]); y=np.concatenate([v[1] for v in xy])
            base=forest(x,y)
            same=np.concatenate(donors[TARGET])
            pooled=forest(np.vstack([x,same]),np.r_[y,np.ones(len(same),int)])
            tables={name:leaf_tables(base,x,y,batches) for name,batches in [
                ('local',[]),('other_counts',donors[CONTROL]),('same_counts',donors[TARGET])]}
            # An independently pooled leaf histogram checks the site-sum calculation.
            for j,tree in enumerate(base.estimators_):
                leaf=tree.apply(np.vstack([x,same]))
                count=np.bincount(leaf,minlength=tree.tree_.node_count)
                hits=np.bincount(leaf,weights=np.r_[y,np.ones(len(same))],minlength=len(count))
                assert np.array_equal(tables['same_counts'][j][count>0], hits[count>0]/count[count>0])
            probs={}
            for uid in list(cal.case_uid)+list(ev.case_uid):
                grid,ends,feat,normal,onset=streams[uid]
                if uid.split('/')[2]!='no_fault':
                    assert onset is not None
                probs[uid]={a:np.full(len(grid),np.nan) for a in ARMS}
                if len(ends):
                    leaves=[tree.apply(feat) for tree in base.estimators_]
                    for a,t in tables.items():
                        probs[uid][a][ends]=score_tables(leaves,t)
                    probs[uid]['pooled_same'][ends]=pooled.predict_proba(feat)[:,1]
            chosen={}
            for a in ARMS:
                options=[]
                for th in GRID:
                    events=0
                    sec=0
                    for uid in cal.case_uid:
                        grid,ends,_,normal,onset=streams[uid]
                        n,e,_=record(grid,ends,normal,None,probs[uid][a],th)
                        events+=n;sec+=e
                    rate=3600*events/sec
                    calibration.append(dict(task=task,fold=f,arm=a,threshold=th,false_events=events,exposure_s=sec,rate=rate))
                    options.append((max(0,rate-CAP),th))
                excess,chosen[a]=min(options)
                folds_info.append(dict(task=task,fold=f,arm=a,rare_group=rare,local_windows=len(y),donor_positive_windows=0 if a=='local' else len(same),threshold=chosen[a],cal_feasible=excess==0))
            for row in ev.itertuples():
                grid,ends,_,normal,onset=streams[row.case_uid]
                for a in ARMS:
                    for operating,th in [('calibrated',chosen[a]),('local_threshold',chosen['local'])]:
                        n,e,hit=record(grid,ends,normal,onset,probs[row.case_uid][a],th)
                        results.append(dict(task=task,fold=f,group=row.association_group,uid=row.case_uid,cls=row.cls,
                                            arm=a,operating=operating,threshold=th,false_events=n,normal_s=e,timely=hit))
            print(task,'fold',f,'thresholds',chosen,flush=True)
pd.DataFrame(manifest).to_csv(OUT/'manifest.csv',index=False)
pd.DataFrame(folds_info).to_csv(OUT/'fits.csv',index=False)
pd.DataFrame(calibration).to_csv(OUT/'calibration.csv',index=False)
d=pd.DataFrame(results)
d.to_csv(OUT/'cases.csv',index=False)
summ=[]
for (task,a,op),p in d.groupby(['task','arm','operating']):
    norm=p[p.cls=='no_fault']; acc=p[p.cls==TARGET].timely.dropna(); gyro=p[p.cls==CONTROL].timely.dropna()
    summ.append(dict(task=task,arm=a,operating=op,false_events=int(norm.false_events.sum()),normal_h=norm.normal_s.sum()/3600,
                     false_per_h=norm.false_events.sum()*3600/norm.normal_s.sum(),acc_hit=int(acc.sum()),acc_n=len(acc),gyro_hit=int(gyro.sum()),gyro_n=len(gyro)))
summary=pd.DataFrame(summ)
summary.to_csv(OUT/'summary.csv',index=False)
print(summary.to_string(index=False),flush=True)

