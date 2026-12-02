import json
import ctypes
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from simulate import OUT, CONFIG, DOSES, LEVELS, REPS, TASKS, N
from fit import METHODS

def main():
    f=pd.read_csv(OUT/'flights.csv').set_index('flight')
    c=pd.read_csv(OUT/'cases.csv').set_index('case')
    membership=pd.read_csv(OUT/'training_roles.csv')
    scores=pd.read_csv(OUT/'per_flight.csv').set_index(['case','method','flight']).sort_index()
    weights=np.load(OUT/'coefficients.npz')
    raw=np.load(OUT/'telemetry.npy',mmap_mode='r')
    refs=np.load(OUT/'references.npy',mmap_mode='r')
    assert f.groupby('group').split.nunique().max()==f.groupby('noise_seed').split.nunique().max()==1
    assert len(c)==len(REPS)*len(DOSES)*len(LEVELS)*2 and set(c.index)==set(weights.files)
    for _,g in f[f.split=='train'].groupby('group'):
        assert len(g)==6 and g.noise_seed.nunique()==1
        matching=refs[g.index][:,:,[0,1,3]]
        assert np.array_equal(matching,np.broadcast_to(matching[0],matching.shape))
        full=refs[g[g.dose==100].index[0],:,2]
        assert np.allclose(refs[g.index][:,:,2],full*g.dose.to_numpy()[:,None]/100,rtol=1e-12,atol=1e-12)
    lib=ctypes.CDLL(str(OUT/'plant.dll'))
    arr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    lib.flight.argtypes=[arr,arr,ctypes.c_int,ctypes.c_int,ctypes.c_int,arr]
    lib.flight.restype=None
    for device,g in f.groupby('device'):
        i=g.index[0]
        replay=np.empty_like(raw[i])
        lib.flight(CONFIG[device],refs[i],len(replay),0,int(g.iloc[0].noise_seed),replay)
        assert np.array_equal(replay,raw[i])
    index=np.load(OUT/'prediction_index.npz')
    h,t=index['flights'],index['origin']
    assert np.array_equal(h,f[f.split!='train'].index) and len(t)==291
    traces=raw[h]
    assert np.allclose(traces[:,t+5,7]-traces[:,t,7],.1)
    gy=np.concatenate([traces[:,t-k,:3] for k in range(5)],axis=2)
    ctrl=np.concatenate([(traces[:,t-k,3:7]-[0,0,0,.55])/[.05,.05,.05,.2] for k in range(5)],axis=2)
    design=np.concatenate([np.ones((*gy.shape[:2],1)),gy,ctrl],axis=2)
    max_diff=0.
    for case,g in membership.groupby('case'):
        s=c.loc[case]
        for role,device,dose in [('target','target',s.dose),('donor',s.level,100 if s.relation=='yaw_rich' else 0)]:
            rows=f.loc[g[g.role==role].flight]
            assert len(rows)==N and rows.group.nunique()==N and (rows.rep==s.rep).all()
            assert (rows.split=='train').all() and (rows.device==device).all() and (rows.dose==dose).all()
        assert f.loc[g.flight,'group'].nunique()==2*N
        pred=design[None]@weights[case][:,None]+traces[:,t,:3][None]
        saved=np.load(OUT/'predictions'/f'{case}.npy')
        max_diff=max(max_diff,float(np.abs(saved-pred[[0,2,3,4]]).max()))
        mse=np.mean((pred-traces[:,t+5,:3])**2,axis=2)
        for i,method in enumerate(METHODS):
            recorded=scores.loc[(case,method)].reindex(h)
            assert np.allclose(recorded[['mse_p','mse_q','mse_r']],mse[i],atol=1e-13,rtol=1e-10)
        assert np.max(np.abs(pred[1]-pred[2]))<1e-8
    assert max_diff<1e-7
    summary=dict(settings=len(c),flight_model_scores=len(scores),matched_train_groups=f[f.split=='train'].group.nunique(),
        independent_test_flights=len(f[f.split=='test']),replayed_devices=len(CONFIG),max_archive_error=max_diff,
        max_central_fed_prediction_error=c.max_prediction_diff.max(),max_central_fed_coefficient_error=c.max_coefficient_diff.max())
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=='__main__':
    with threadpool_limits(1):
        main()

