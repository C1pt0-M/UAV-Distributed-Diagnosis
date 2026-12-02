"""Reproduce the cheap teacher-skill gate on UAV from paid pilot groups and existing paired results."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
location={'source':root/'pilot.py','real':root/'real_dev/pilot.py'}
outputs=[]
for domain,path in location.items():
    spec=importlib.util.spec_from_file_location('audit_data',path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    scores=pd.read_csv(root/'allocation_comparison'/domain/'scores.csv')
    for f in sorted(scores.fold.unique()):
        if domain=='real':
            tr=np.flatnonzero(m.fold!=f)
        else:
            tr=[]
            for t in sorted(set(m.site)):
                ids=sorted(np.flatnonzero((m.site==t)&(m.fold==f)),key=m.rank_id)
                tr.extend(g for j,g in enumerate(ids) if j%4)
            tr=np.array(tr)
        cells=[]
        for t in sorted(set(m.site)):
            ids=sorted(tr[m.site[tr]==t],key=lambda g:(m.uncert[g],g))
            cells.extend(np.array_split(np.array(ids),2))
        for seed in m.SEEDS:
            rng=np.random.default_rng(5000*f+seed)
            pilot=[rng.permutation(c)[:2] for c in cells]
            yp=np.average([np.mean([m.y[m.rows[g]].mean() for g in p]) for p in pilot],weights=list(map(len,cells)))
            bp=np.average([np.mean([np.mean((m.q[m.rows[g]]-m.y[m.rows[g]])**2) for g in p]) for p in pilot],weights=list(map(len,cells)))
            name='uncertainty' if bp<yp*(1-yp) else 'proportional'
            vals=scores[(scores.fold==f)&(scores.seed==seed)&(scores.method==name)].copy()
            vals['domain']=domain
            vals['chosen']=name
            vals['method']='brier_gate'
            outputs.append(vals)
gates=pd.concat(outputs)
gates.to_csv(root/'simple_gate.csv',index=False)
all_data=[]
for domain in ['source','real','cmapss']:
    if domain=='cmapss':
        frame=pd.read_csv(root/'cmapss/scores.csv')
    else:
        frame=pd.read_csv(root/'allocation_comparison'/domain/'scores.csv')
        frame=pd.concat([frame,gates[gates.domain==domain]],ignore_index=True)
    frame['domain']=domain
    assert not frame.duplicated(['domain','fold','budget','seed','method']).any()
    all_data.append(frame)
d=pd.concat(all_data,ignore_index=True)
summary=d.groupby(['domain','budget','method'])[['expected_excess','held_brier']].mean()
summary.to_csv(root/'comparison_all.csv')
print(summary.to_string())
print('simple gate choice',gates.groupby(['domain','chosen']).size().to_dict())
for name in ['source','real','cmapss']:
    sub=d[(d.domain==name)&(d.method.isin(['proportional','uncertainty','pilot_switch']))].groupby(['budget','fold','method']).held_brier.mean().unstack()
    print(name,'switch wins versus proportional', (sub.pilot_switch<sub.proportional).groupby('budget').sum().to_dict(),
          'versus uncertainty',(sub.pilot_switch<sub.uncertainty).groupby('budget').sum().to_dict())

