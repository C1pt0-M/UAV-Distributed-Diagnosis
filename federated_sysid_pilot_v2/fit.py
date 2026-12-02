from itertools import product
from time import perf_counter
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from native import OUT
from simulate import DOSES, LEVELS, REPS, N
from stats import packet, unpack, coverage

METHODS = ['Local ARX','Centralized ARX','Federated SS','Personalized ARX','Weighted ARX']
PEN = np.diag([0., *[1.]*35])
RIDGE, OFFSET, AUX = .0001,.03,.25

def design(raw):
    t = np.arange(54,raw.shape[1]-5)
    lags = t[:,None]-np.arange(5)
    gyro = raw[:,lags,:3].reshape(len(raw),len(t),15)
    control = (raw[:,lags,3:7]-[0,0,0,.55])/[.05,.05,.05,.2]
    x = np.concatenate([np.ones((*gyro.shape[:2],1)),gyro,control.reshape(len(raw),len(t),20)],axis=2)
    return x,raw[:,t+5,:3]-raw[:,t,:3],raw[:,t,:3],t

def main():
    f = pd.read_csv(OUT/'flights.csv')
    raw = np.load(OUT/'telemetry.npy',mmap_mode='r')
    x,y,current,t = design(raw)
    flights = f[f.split!='train'].flight.to_numpy()
    np.savez(OUT/'prediction_index.npz',flights=flights,origin=t)
    (OUT/'predictions').mkdir(exist_ok=True)
    blocks, ex = {}, []
    for key, group in f[f.split=='train'].groupby(['rep','device','role','dose']):
        ids = group.flight.to_numpy()
        xb, yb = x[ids].reshape(-1,36), y[ids].reshape(-1,3)
        start = perf_counter()
        message = packet(xb,yb)
        elapsed = 1000*(perf_counter()-start)
        blocks[key] = (ids,xb,yb,message,elapsed)
        cv = coverage(raw[ids][:,t,3:7].reshape(-1,4))
        ev = np.linalg.eigvalsh(np.cov(xb[:,1:].T))
        threshold = 35*np.finfo(float).eps*ev[-1]
        resolved = ev[ev>threshold]
        pr = resolved/resolved.sum()
        ex.append(dict(rep=key[0],device=key[1],role=key[2],dose=key[3],**cv,
            features35_spectrum=json.dumps(ev.tolist()),features35_rank=len(resolved),features35_condition=(ev[-1]/ev[0] if len(resolved)==35 else np.inf),
            features35_effective_rank=np.exp(-np.sum(pr*np.log(pr)))))
    pd.DataFrame(ex).to_csv(OUT/'excitation.csv',index=False)
    cases, metrics, coefficients, memberships = [],[],{},[]
    for rep,dose,level,relation in product(REPS,DOSES,LEVELS,['yaw_rich','no_yaw']):
        idt,xt,yt,mt,tm = blocks[rep,'target','local',dose]
        idd,xd,yd,md,dm = blocks[rep,level,relation,100 if relation=='yaw_rich' else 0]
        key = f'r{rep}_y{dose}_{level}_{relation}'
        memberships.extend((key,'target',i) for i in idt)
        memberships.extend((key,'donor',i) for i in idd)
        start = perf_counter()
        wc = np.concatenate([xt,xd])
        yc = np.concatenate([yt,yd])
        central = np.linalg.solve(wc.T@wc/len(yc)+RIDGE*PEN,wc.T@yc/len(yc))
        central_ms = 1000*(perf_counter()-start)
        start = perf_counter()
        nt,gt,bt = unpack(mt)
        nd,gd,bd = unpack(md)
        fed = np.linalg.solve((gt+gd)/(nt+nd)+RIDGE*PEN,(bt+bd)/(nt+nd))
        fed_ms = 1000*(perf_counter()-start)
        start = perf_counter()
        local = np.linalg.solve(gt/nt+RIDGE*PEN,bt/nt)
        local_ms = 1000*(perf_counter()-start)
        start = perf_counter()
        personal = np.linalg.solve(gt/nt+(RIDGE+OFFSET)*PEN,bt/nt+OFFSET*PEN@fed)
        personal_ms = 1000*(perf_counter()-start)
        start = perf_counter()
        weighted = np.linalg.solve((gt+AUX*gd)/(nt+AUX*nd)+RIDGE*PEN,(bt+AUX*bd)/(nt+AUX*nd))
        weighted_ms = 1000*(perf_counter()-start)
        weights = np.stack([local,central,fed,personal,weighted])
        pred = x[flights][None]@weights[:,None] + current[flights][None]
        truth = raw[flights][:,t+5,:3]
        parity = np.max(abs(pred[1]-pred[2]))
        if parity>1e-8:
            raise ArithmeticError(key)
        mse = np.mean((pred-truth)**2,axis=2)
        for method,values in zip(METHODS,mse):
            metrics.extend((key,method,flight,*axes) for flight,axes in zip(flights,values))
        # Four unique prediction arrays. Centralized and federated are checked in float64.
        np.save(OUT/'predictions'/f'{key}.npy',pred[[0,2,3,4]].astype('f4'))
        coefficients[key] = weights
        cases.append(dict(case=key,rep=rep,dose=dose,level=level,relation=relation,nt=nt,nd=nd,
            upload_per_device=len(mt),upload_total=len(mt)+len(md),target_down=fed.nbytes,
            raw_window_bytes=(xt[:,1:].nbytes+yt.nbytes)*2,raw_trace_bytes=2*N*raw.shape[1]*7*8,
            target_stats_ms=tm,donor_stats_ms=dm,server_fed_ms=fed_ms,central_ms=central_ms,
            local_solve_ms=local_ms,personal_offset_ms=personal_ms,weighted_solve_ms=weighted_ms,
            max_prediction_diff=parity,max_coefficient_diff=abs(central-fed).max()))
    np.savez_compressed(OUT/'coefficients.npz',**coefficients)
    pd.DataFrame(cases).to_csv(OUT/'cases.csv',index=False)
    pd.DataFrame(metrics,columns=['case','method','flight','mse_p','mse_q','mse_r']).to_csv(OUT/'per_flight.csv',index=False)
    pd.DataFrame(memberships,columns=['case','role','flight']).to_csv(OUT/'training_roles.csv',index=False)
    print(len(cases),'settings;',len(metrics),'flight-model scores')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()


