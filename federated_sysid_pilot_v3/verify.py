import ctypes
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from simulate import OUT, CONFIG, TARGETS, DOSES, AXES, ROUTES, REPS, N

def main():
    f=pd.read_csv(OUT/'flights.csv').set_index('flight')
    routes=pd.read_csv(OUT/'routes.csv')
    cases=pd.read_csv(OUT/'cases.csv')
    w=np.load(OUT/'coefficients.npy',mmap_mode='r')
    mse=np.load(OUT/'per_flight_mse.npy',mmap_mode='r')
    traces=np.load(OUT/'telemetry.npy',mmap_mode='r')
    refs=np.load(OUT/'references.npy',mmap_mode='r')
    held=np.load(OUT/'heldout_index.npz')
    members=pd.read_csv(OUT/'training_roles.csv').merge(cases,on='case').join(f,on='flight',rsuffix='_flight')
    assert len(cases)==len(ROUTES)*len(REPS)*len(DOSES)*2==len(w)==len(mse)
    assert members.groupby(['case','role']).flight.nunique().eq(N).all()
    assert members.groupby('case').group.nunique().eq(2*N).all()
    assert members.split.eq('train').all() and members.rep.eq(members.rep_flight).all()
    local=members.role.eq('local')
    assert members[local].device.eq(members[local].target).all() and members[local].dose.eq(members[local].dose_flight).all()
    assert members[~local].device.eq(members[~local].donor).all() and members[~local].relation.eq(members[~local].role_flight).all()
    assert f.groupby('group').split.nunique().eq(1).all() and f.groupby('noise_seed').split.nunique().eq(1).all()
    assert len(set(f[f.role=='local'].group)&set(f[f.role.isin(['yaw_rich','no_yaw'])].group))==0
    for _,g in f.groupby('group'):
        block=refs[g.index]
        assert np.array_equal(block[:,:,[0,1,3]],np.broadcast_to(block[0,:,[0,1,3]].T,block[:,:,[0,1,3]].shape))
        full=refs[g[g.dose==100].index[0],:,2]
        assert np.allclose(block[:,:,2],full*g.dose.to_numpy()[:,None]/100,atol=1e-12)
    probe=pd.read_csv(OUT/'probe.csv')
    for a,factor,level,d in ROUTES:
        delta=np.flatnonzero(CONFIG[d]!=CONFIG[a])
        assert sorted(delta)==sorted(AXES.get(factor,[]))
        j=CONFIG[d][1:4]
        assert 2*max(j)<sum(j)
    for _,g in probe[probe.factor!='matched'].groupby(['target','factor']):
        assert np.all(np.diff(g.set_index('level').loc[['low','medium','high'],'yaw_rms_diff'])>0)
    dll=ctypes.CDLL(str(OUT/'plant.dll'))
    arr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    dll.flight.argtypes=[arr,arr,ctypes.c_int,ctypes.c_int,ctypes.c_int,arr]
    dll.flight.restype=None
    for device,g in f.groupby('device'):
        idx=g.index[0]
        replay=np.empty_like(traces[idx])
        dll.flight(CONFIG[device],refs[idx],len(replay),0,int(f.loc[idx,'noise_seed']),replay)
        assert np.array_equal(replay,traces[idx])
    max_err=max_pred=0.
    for a in TARGETS:
        ids=held[a]
        assert np.array_equal(ids,f[(f.device==a)&(f.split!='train')].index.to_numpy())
        raw=traces[ids]
        t=np.arange(54,345)
        assert np.allclose(raw[:,t+5,7]-raw[:,t,7],.1)
        lags=[raw[:,t-k,:3] for k in range(5)]
        cmd=[(raw[:,t-k,3:7]-[0,0,0,.55])/[.05,.05,.05,.2] for k in range(5)]
        x=np.concatenate([np.ones((len(ids),len(t),1)),*lags,*cmd],axis=-1).reshape(-1,36)
        true_delta=raw[:,t+5,:3]-raw[:,t,:3]
        for idx in cases[cases.target==a].case:
            delta=(x@w[idx].transpose(1,0,2).reshape(36,15)).reshape(len(ids),len(t),5,3)
            error=((delta-true_delta[:,:,None,:])**2).mean(axis=1).transpose(1,0,2)
            max_err=max(max_err,abs(error-mse[idx]).max())
            max_pred=max(max_pred,abs(delta[:,:,1]-delta[:,:,2]).max())
    assert max_err<1e-12 and max_pred<1e-8
    summary=dict(settings=len(cases),forecast_scores=len(cases)*5*78,replayed_devices=len(CONFIG),
        max_absolute_mse_error=max_err,central_fed_max_prediction_difference=max_pred,split=f.split.value_counts().to_dict())
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=='__main__':
    with threadpool_limits(2):
        main()

