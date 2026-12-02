from pathlib import Path
from time import perf_counter
import json
import struct

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from simulate import OUT, CLIENTS, CONFIG, TASKS

METHODS = ['Persistence','Local AR','Local ARX','Centralized ARX','Federated SS','Personalized ARX','Local Full-data Oracle']
RIG = 1e-4
OFFSET = .03
TRI = np.triu_indices(36)
PEN = np.diag([0., *[1.]*35])
AR = list(range(16))

def packet(x,y):
    data = np.r_[(x.T@x)[TRI], (x.T@y).ravel()].astype('<f8')
    return struct.pack('<Q',len(y)) + data.tobytes()

def unpack(blob):
    values = np.frombuffer(blob,dtype='<f8',offset=8)
    g = np.zeros((36,36))
    g[TRI] = values[:len(TRI[0])]
    g[TRI[::-1]] = g[TRI]
    return struct.unpack_from('<Q',blob)[0], g, values[len(TRI[0]):].reshape(36,3)

def coverage(u):
    cov = np.cov(u.T)
    eig = np.linalg.eigvalsh(cov)
    fraction = eig / eig.sum()
    return dict(cov=json.dumps(cov.tolist()), spectrum=json.dumps(eig.tolist()),lambda_min=eig[0],
        condition=eig[-1]/eig[0],effective_rank=np.exp(-np.sum(fraction*np.log(fraction))),yaw_variance=cov[2,2])

def main():
    manifest = pd.read_csv(OUT/'flights.csv')
    assert manifest.groupby('group').split.nunique().max()==1
    raw = np.load(OUT/'telemetry.npy',mmap_mode='r')
    t = np.arange(54,raw.shape[1]-5)
    lag = t[:,None]-np.arange(5)
    rate = raw[:,t,:3]
    y = raw[:,t+5,:3]-rate
    gyro = raw[:,lag,:3].reshape(*rate.shape[:2],15)
    u = raw[:,lag,3:7].copy()
    u[:,:,:,3] -= .55
    u /= [.05,.05,.05,.2]
    x = np.concatenate([np.ones((*rate.shape[:2],1)),gyro,u.reshape(*rate.shape[:2],20)],axis=2)
    keys = manifest.groupby(['client','split','task']).id.apply(list).to_dict()
    cases, rows, excitation, coefficients, selection = [], [], [], {}, []
    (OUT/'predictions').mkdir(exist_ok=True)
    for c in CLIENTS:
        def distance(d):
            dif = np.log(np.asarray(CONFIG[d])/CONFIG[c])
            return np.linalg.norm([dif[0],np.linalg.norm(dif[1:4])/np.sqrt(3),*dif[4:]])
        neighbors = sorted((d for d in CLIENTS if d!=c),key=distance)
        held = manifest[(manifest.client==c)&(manifest.split!='train')].id.to_numpy()
        obs = y[held] + rate[held]
        for rep in range(2):
            def ids(client,task,n):
                return keys[client,'train',task][rep*8:rep*8+n]
            all_local = [f for task in TASKS for f in ids(c,task,8)]
            xo = x[all_local].reshape(-1,36)
            yo = y[all_local].reshape(-1,3)
            oracle = np.linalg.solve(xo.T@xo/len(yo)+RIG*PEN,xo.T@yo/len(yo))
            designs = [('no_yaw',2,b,r) for b in [0,2,4] for r in ['same','complement','unrelated']]
            designs += [('no_yaw',n,2,'complement') for n in [1,4,8]]
            designs += [('full',8,2,'complement'),('hover',2,2,'complement'),('fleet_no_yaw',2,2,'complement')]
            for target_task,n,b,relation in designs:
                donors = neighbors if target_task=='fleet_no_yaw' else [neighbors[b]]
                donor = ','.join(donors)
                donor_task = {'same':'no_yaw','complement':'yaw','unrelated':'roll'}[relation]
                local = ids(c,'no_yaw' if target_task=='fleet_no_yaw' else target_task,n) if target_task!='full' else [
                    ids(c,TASKS[i%6],8)[i//6] for i in range(n)]
                external_groups = [ids(d,donor_task,8) for d in donors]
                external = [f for group in external_groups for f in group]
                key = f'c{len(cases):03d}'
                for role,flights in [('local',local),('donor',external),('oracle',all_local)]:
                    selection.extend((key,role,f) for f in flights)
                xt, yt = x[local].reshape(-1,36), y[local].reshape(-1,3)
                xd, yd = x[external].reshape(-1,36), y[external].reshape(-1,3)
                clock = perf_counter()
                target_msg = packet(xt,yt)
                local_ms = 1000*(perf_counter()-clock)
                clock = perf_counter()
                donor_messages = [packet(x[group].reshape(-1,36),y[group].reshape(-1,3)) for group in external_groups]
                donor_ms = 1000*(perf_counter()-clock)
                clock = perf_counter()
                nt,gt,ht = unpack(target_msg)
                parts = [unpack(blob) for blob in donor_messages]
                nd,gd,hd = map(sum,zip(*parts))
                fed = np.linalg.solve((gt+gd)/(nt+nd)+RIG*PEN,(ht+hd)/(nt+nd))
                server_ms = 1000*(perf_counter()-clock)
                clock = perf_counter()
                xc = np.concatenate([xt,xd])
                yc = np.concatenate([yt,yd])
                pooled = np.linalg.solve(xc.T@xc/len(yc)+RIG*PEN,xc.T@yc/len(yc))
                central_ms = 1000*(perf_counter()-clock)
                gt,ht = gt/nt,ht/nt
                local_w = np.linalg.solve(gt+RIG*PEN,ht)
                ar = np.zeros_like(local_w)
                ar[AR] = np.linalg.solve((gt+RIG*PEN)[np.ix_(AR,AR)],ht[AR])
                clock = perf_counter()
                personal = np.linalg.solve(gt+(RIG+OFFSET)*PEN,ht+OFFSET*PEN@fed)
                personal_ms = 1000*(perf_counter()-clock)
                wt = np.stack([np.zeros_like(ar),ar,local_w,pooled,fed,personal,oracle])
                pred = (x[held][None] @ wt[:,None]) + rate[held][None]
                parity = abs(pred[3]-pred[4]).max()
                if parity>1e-8:
                    raise ArithmeticError(f'Central/federated mismatch: {parity}')
                coefficients[key] = wt
                np.savez_compressed(OUT/'predictions'/f'{key}.npz',flight_id=held,origin=t,
                    future_rate=obs.astype('f4'),prediction=pred.astype('f4'))
                for role,flights in [('local',local),('donor',external)]:
                    excitation.append(dict(case=key,role=role,**coverage(raw[flights][:,t,3:7].reshape(-1,4))))
                # A priori donor score: yaw coverage relative to target, discounted by incompatibility on target training.
                donor_w = np.linalg.solve(gd/nd+RIG*PEN,hd/nd)
                incompat = np.mean((xt@donor_w-yt)**2)/np.mean((xt@local_w-yt)**2)
                proxy = np.log1p(excitation[-1]['yaw_variance']/excitation[-2]['yaw_variance']) / incompat
                cases.append(dict(case=key,target=c,donor=donor,rep=rep,n=n,target_task=target_task,
                    level='fleet' if len(donors)>1 else {0:'low',2:'medium',4:'high'}[b],distance=np.mean([distance(d) for d in donors]),relation=relation,
                    score=proxy,incompatibility=incompat,upload_per_client=len(target_msg),total_up=len(target_msg)+sum(map(len,donor_messages)),
                    target_down=fed.nbytes,local_stats_ms=local_ms,donor_stats_ms=donor_ms,server_ms=server_ms,
                    personalization_ms=personal_ms,central_ms=central_ms,central_raw_bytes=xc[:,1:].nbytes+yc.nbytes,
                    max_pred_diff=parity,max_coef_diff=abs(fed-pooled).max()))
                mse = ((pred-obs[None])**2).mean(axis=2)
                for method, errors in zip(METHODS,mse):
                    rows.extend((key,method,f,*error,np.sqrt(error.mean())) for f,error in zip(held,errors))
    np.savez_compressed(OUT/'coefficients.npz',**coefficients)
    pd.DataFrame(cases).to_csv(OUT/'cases.csv',index=False)
    pd.DataFrame(excitation).to_csv(OUT/'excitation.csv',index=False)
    pd.DataFrame(selection,columns=['case','role','flight']).to_csv(OUT/'training_roles.csv',index=False)
    pd.DataFrame(rows,columns=['case','method','flight','mse_p','mse_q','mse_r','rmse']).to_csv(OUT/'per_flight.csv',index=False)
    print(f'{len(cases)} paired settings, {len(rows)} evaluations.')

if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()

