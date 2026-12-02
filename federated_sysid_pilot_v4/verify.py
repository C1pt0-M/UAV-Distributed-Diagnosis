import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from native import OUT
from train import METHODS

def main():
    for name,digest in json.loads((OUT/'decision_lock.json').read_text()).items():
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==digest
    f=pd.read_csv(OUT/'flights.csv')
    cases=pd.read_csv(OUT/'cases.csv')
    labels=pd.read_csv(OUT/'dev_labels.csv')
    assert set(cases.loc[labels.case,'target'])=={'A','B'} and f.groupby('group').split.nunique().max()==1
    assert f.groupby('group').target.nunique().max()==1 and f[f.split=='devref'].target.ne('C').all()
    members=pd.read_csv(OUT/'members.csv').merge(cases,on='case').merge(f[f.split=='train'],left_on='train_row',right_on='row',suffixes=('','_flight'))
    assert members.groupby(['case','role']).size().eq(4).all() and members.groupby('case').group.nunique().eq(8).all()
    assert members.target.eq(members.target_flight).all() and members.rep.eq(members.rep_flight).all()
    fv=np.load(OUT/'features.npy')
    risk=json.loads((OUT/'risk_models.json').read_text())
    reconstructed=[]
    for i,name in enumerate(risk['probability_columns']):
        xx=fv[:,i] if i<3 else (fv.reshape(len(fv),-1) if i==3 else fv[:,2,:2])
        m=risk['models'][name]
        reconstructed.append(expit(((xx-m['mean'])/m['scale'])@m['coef']+m['intercept']))
    pr=np.column_stack(reconstructed)
    assert np.allclose(pr,np.load(OUT/'probabilities.npy'),atol=1e-12)
    masks=np.load(OUT/'actions.npy')
    assert np.array_equal(masks[:,4],pr[:,:3]<.5)
    raw=np.load(OUT/'test_telemetry.npy',mmap_mode='r')
    coeff=np.load(OUT/'base_coefficients.npy',mmap_mode='r')
    mse=np.load(OUT/'per_flight_mse.npy',mmap_mode='r')
    idx=np.load(OUT/'test_index.npz')
    err=0.
    for a in 'ABC':
        z=raw[idx[a]]
        t=np.arange(54,345)
        assert np.allclose(z[:,t+5,7]-z[:,t,7],.1)
        yy=z[:,t+5,:3]-z[:,t,:3]
        xx=np.concatenate([np.ones((*yy.shape[:2],1)),*[z[:,t-k,:3] for k in range(5)],
            *[(z[:,t-k,3:7]-[0,0,0,.55])/[.05,.05,.05,.2] for k in range(5)]],axis=2)
        for case in cases[cases.target==a].case:
            pred=(xx.reshape(-1,36)@coeff[case].transpose(1,0,2).reshape(36,12)).reshape(60,291,4,3)
            actual=((pred-yy[:,:,None,:])**2).mean(1).transpose(1,0,2)
            chosen=np.where(masks[case,:,None,:],actual[1],actual[0])
            err=max(err,float(np.abs(mse[case]-np.concatenate([actual,chosen])).max()))
    assert err<1e-12
    (OUT/'verification.json').write_text(json.dumps(dict(cases=len(cases),methods=len(METHODS),flight_scores=int(np.prod(mse.shape[:3])),
        max_abs_mse_error=err,development_cases=len(labels),central_fed_max_coefficient_diff=cases.central_max_coef_diff.max()),indent=2))
    print('Verified',err)
if __name__=='__main__':
    with threadpool_limits(2):
        main()

