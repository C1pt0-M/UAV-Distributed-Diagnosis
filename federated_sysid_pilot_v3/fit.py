from time import perf_counter
from itertools import product
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from native import OUT
from simulate import DOSES, REPS, ROUTES, TARGETS
from stats import coverage, packet, unpack

METHODS=['Local ARX','Centralized ARX','Federated SS','Personalized ARX','Weighted ARX']
P=np.diag([0., *[1.]*35])
RIDGE,OFFSET,AUX=.0001,.03,.25

def design(raw):
    t=np.arange(54,raw.shape[1]-5)
    lag=t[:,None]-np.arange(5)
    gyro=raw[:,lag,:3].reshape(len(raw),len(t),15)
    ctrl=(raw[:,lag,3:7]-[0,0,0,.55])/[.05,.05,.05,.2]
    x=np.concatenate([np.ones((*gyro.shape[:2],1)),gyro,ctrl.reshape(len(raw),len(t),20)],axis=2)
    return x,raw[:,t+5,:3]-raw[:,t,:3]

def main():
    f=pd.read_csv(OUT/'flights.csv')
    raw=np.load(OUT/'telemetry.npy',mmap_mode='r')
    blocks,ex,held,held_ids={},{},{},{}
    for key,g in f[f.split=='train'].groupby(['device','role','rep','dose']):
        ids=g.flight.to_numpy()
        x,y=design(raw[ids])
        x,y=x.reshape(-1,36),y.reshape(-1,3)
        start=perf_counter()
        msg=packet(x,y)
        duration=1000*(perf_counter()-start)
        blocks[key]=(x,y,msg,ids,duration)
        cv=coverage(raw[ids,54:-5,3:7].reshape(-1,4))
        ev=np.linalg.eigvalsh(np.cov(x[:,1:].T))
        resolved=ev[ev>35*np.finfo(float).eps*ev[-1]]
        frac=resolved/resolved.sum()
        ex[key]=dict(**cv,features35_spectrum=json.dumps(ev.tolist()),features35_rank=len(resolved),
            features35_condition=ev[-1]/ev[0] if len(resolved)==35 else np.inf,features35_effective_rank=np.exp(-np.sum(frac*np.log(frac))))
    pd.DataFrame.from_dict(ex,orient='index').rename_axis(['device','role','rep','dose']).to_csv(OUT/'excitation.csv')
    for a in TARGETS:
        ids=f[(f.device==a)&(f.split!='train')].flight.to_numpy()
        x,y=design(raw[ids])
        data=np.concatenate([x,y],axis=-1)
        held[a]=(data.transpose(0,2,1)@data/data.shape[1]).reshape(len(ids),-1)
        held_ids[a]=ids
    np.savez(OUT/'heldout_index.npz',**held_ids)
    cases,members,weights,errors=[],[],[],[]
    for (a,factor,level,donor),rep,dose,relation in product(ROUTES,REPS,DOSES,['yaw_rich','no_yaw']):
        xt,yt,mt,it,tm=blocks[a,'local',rep,dose]
        xd,yd,md,idd,dm=blocks[donor,relation,rep,100 if relation=='yaw_rich' else 0]
        start=perf_counter()
        x,y=np.concatenate([xt,xd]),np.concatenate([yt,yd])
        central=np.linalg.solve(x.T@x/len(y)+RIDGE*P,x.T@y/len(y))
        central_ms=1000*(perf_counter()-start)
        start=perf_counter()
        nt,gt,bt=unpack(mt)
        nd,gd,bd=unpack(md)
        fed=np.linalg.solve((gt+gd)/(nt+nd)+RIDGE*P,(bt+bd)/(nt+nd))
        server=1000*(perf_counter()-start)
        start=perf_counter()
        local=np.linalg.solve(gt/nt+RIDGE*P,bt/nt)
        local_ms=1000*(perf_counter()-start)
        start=perf_counter()
        personal=np.linalg.solve(gt/nt+(RIDGE+OFFSET)*P,bt/nt+OFFSET*P@fed)
        personal_ms=1000*(perf_counter()-start)
        start=perf_counter()
        weighted=np.linalg.solve((gt+AUX*gd)/(nt+AUX*nd)+RIDGE*P,(bt+AUX*bd)/(nt+AUX*nd))
        weighted_ms=1000*(perf_counter()-start)
        w=np.stack([local,central,fed,personal,weighted])
        diff=np.max(np.abs(central-fed))
        if diff>1e-8:
            raise ArithmeticError('Central/federated mismatch')
        # Per-flight squared forecast residuals using held-out [X,Y] second moments.
        v=np.concatenate([w,np.broadcast_to(-np.eye(3),(len(w),3,3))],axis=1)
        q=np.einsum('mha,mka->h k m a',v,v).reshape(39*39,-1)
        mse=(held[a]@q).reshape(len(held[a]),5,3).transpose(1,0,2)
        if mse.min()<0:
            raise ArithmeticError('Negative MSE')
        case=len(cases)
        weights.append(w)
        errors.append(mse)
        members.extend((case,role,fid) for role,ids in [('local',it),('donor',idd)] for fid in ids)
        cases.append(dict(case=case,target=a,donor=donor,factor=factor,level=level,dose=dose,rep=rep,relation=relation,
            max_coef_diff=diff,local_stats_ms=tm,donor_stats_ms=dm,central_ms=central_ms,server_ms=server,
            local_solve_ms=local_ms,personal_offset_ms=personal_ms,weighted_solve_ms=weighted_ms,upload=len(mt)+len(md),download=fed.nbytes))
    np.save(OUT/'coefficients.npy',weights)
    np.save(OUT/'per_flight_mse.npy',errors)
    pd.DataFrame(cases).to_csv(OUT/'cases.csv',index=False)
    pd.DataFrame(members,columns=['case','role','flight']).to_csv(OUT/'training_roles.csv',index=False)
    print(len(cases),'settings',np.shape(errors))

if __name__=='__main__':
    with threadpool_limits(1):
        main()

