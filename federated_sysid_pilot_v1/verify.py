import numpy as np
import pandas as pd
from simulate import OUT
from fit import METHODS

def main():
    flights = pd.read_csv(OUT/'flights.csv').set_index('id')
    roles = pd.read_csv(OUT/'training_roles.csv')
    cases = pd.read_csv(OUT/'cases.csv').set_index('case')
    scores = pd.read_csv(OUT/'per_flight.csv').set_index(['case','method','flight']).sort_index()
    model = np.load(OUT/'coefficients.npz')
    raw = np.load(OUT/'telemetry.npy',mmap_mode='r')
    assert set(cases.index)==set(model.files)
    assert flights.groupby('trajectory_seed').split.nunique().max()==1
    assert flights.groupby('sensor_seed').split.nunique().max()==1
    assert flights.groupby('group').split.nunique().max()==1
    max_diff = 0
    for case, route in roles.groupby('case'):
        settings = cases.loc[case]
        ids = route.set_index('role').flight
        assert set(flights.loc[ids,'split'])=={'train'}
        assert len(ids.loc[['local']])==settings.n
        assert set(flights.loc[ids.loc[['local']],'client'])=={settings.target}
        assert set(flights.loc[ids.loc[['donor']],'client'])==set(settings.donor.split(','))
        assert settings.target not in settings.donor.split(',')
        assert settings.total_up==6200*(1+len(settings.donor.split(',')))
        with np.load(OUT/'predictions'/f'{case}.npz') as pred:
            f = pred['flight_id']
            expected = flights[(flights.client==settings.target)&(flights.split!='train')].index
            assert np.array_equal(f,expected)
            assert set(flights.loc[f,'group']).isdisjoint(flights.loc[ids,'group'])
            t = pred['origin']
            assert np.allclose(raw[f][:,t+5,7]-raw[f][:,t,7],.1)
            gy = np.stack([raw[f][:,t-k,:3] for k in range(5)],axis=2)
            ctrl = np.stack([raw[f][:,t-k,3:7] for k in range(5)],axis=2)
            ctrl = (ctrl-[0,0,0,.55])/[.05,.05,.05,.2]
            design=np.concatenate([np.ones((*gy.shape[:2],1)),gy.reshape(*gy.shape[:2],15),ctrl.reshape(*gy.shape[:2],20)],axis=2)
            actual=raw[f][:,t+5,:3]
            assert np.allclose(actual,pred['future_rate'],atol=1e-7)
            for i,method in enumerate(METHODS):
                reconstruction=design@model[case][i]+raw[f][:,t,:3]
                max_diff=max(max_diff,abs(reconstruction-pred['prediction'][i]).max())
                independent=((actual-reconstruction)**2).mean(axis=(1,2))**.5
                assert np.allclose(independent, scores.loc[(case,method),'rmse'].reindex(f),rtol=1e-9)
    assert max_diff<2e-7
    print(f'Verified {len(cases)} settings, {len(scores)} flight-model records. Maximum float32 prediction archive discrepancy {max_diff:.3g} rad/s.')

if __name__=='__main__':
    main()

