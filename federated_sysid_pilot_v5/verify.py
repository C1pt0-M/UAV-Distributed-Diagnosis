import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from native import ROOT,OUT
from arx import design,P,RIDGE
from config import DEVELOP,HOLD
from evaluate import METHODS

def main():
    c=pd.read_csv(OUT/'cases.csv')
    f=pd.read_csv(OUT/'flights.csv')
    m=pd.read_csv(OUT/'members.csv').merge(f.query("split=='train'"),left_on='train_row',right_on='row',validate='many_to_one')
    assert len(m)==len(c)*8 and m.groupby(['case','role_x']).size().eq(4).all()
    assert m.groupby('case').seed.nunique().eq(8).all()
    assert f.groupby('seed').split.nunique().max()==1
    lab=pd.read_csv(OUT/'development_labels.csv')
    assert set(c.loc[lab.case,'target'])==set(DEVELOP) and set(c.loc[lab.case,'donor'])==set(DEVELOP)
    assert set(f.query("split=='test'").device)==set(HOLD)
    devs=pd.read_csv(OUT/'devices.csv')
    assert len(devs.drop_duplicates(['Cm','Izz','tau']))==10
    lock=json.loads((OUT/'lock.json').read_text())
    assert all(hashlib.sha256((OUT/k).read_bytes()).hexdigest()==h for k,h in lock.items())
    old=json.loads((ROOT/'v4_models.json').read_text())['models']['r']
    x=np.load(OUT/'features.npy')
    prob=pd.read_csv(OUT/'probabilities.csv')
    pred=expit(((x[:,:7]-old['mean'])/old['scale'])@old['coef']+old['intercept'])
    err=float(np.max(abs(pred-prob.v4)))
    assert err<1e-12
    w=np.load(OUT/'coefficients.npy',mmap_mode='r')
    e=np.load(OUT/'per_flight_mse.npy',mmap_mode='r')
    ids=np.load(OUT/'test_index.npz')
    raw=np.load(OUT/'test.npy',mmap_mode='r')
    train=np.load(OUT/'train.npy',mmap_mode='r')
    err_mse=err_coef=0.
    for d in HOLD:
        pos=np.flatnonzero(c.target.to_numpy()[ids['cases']]==d)
        case=ids['cases'][pos]
        xx,yy=design(raw[ids[d]])
        z=np.concatenate([xx,yy],axis=-1)
        gram=(z.transpose(0,2,1)@z/xx.shape[1]).reshape(60,-1)
        for chunk in np.array_split(np.arange(len(case)),8):
            ks=case[chunk]
            b=np.concatenate([w[ks],np.broadcast_to(-np.eye(3),(len(ks),3,3,3))],axis=2)
            outer=np.einsum('cmia,cmja->ijcma',b,b).reshape(39*39,-1)
            base=(gram@outer).reshape(60,len(ks),3,3).transpose(1,2,0,3)
            expected=np.broadcast_to(base[:,1:2],(len(ks),len(METHODS),60,3)).copy()
            expected[:,:3]=base
            expected[:,3,:,2]=base[:,2,:,2]
            expected[:,4:,:,2]=np.where(prob.iloc[ks].to_numpy()[:,:,None]>=.5,base[:,0:1,:,2],base[:,1:2,:,2])
            err_mse=max(err_mse,float(np.abs(e[pos[chunk]]-expected).max()))
        for k in case[::60]:
            group=m[m.case==k]
            a,b=design(train[group.train_row.to_numpy()])
            a,b=a.reshape(-1,36),b.reshape(-1,3)
            direct=np.linalg.solve(a.T@a/len(a)+RIDGE*P,a.T@b/len(a))
            err_coef=max(err_coef,float(abs(w[k,1]-direct).max()))
    assert err_mse<1e-12 and err_coef<1e-8
    r=dict(locked_artifacts=len(lock),split_counts=f.split.value_counts().to_dict(),development_cases=len(lab),
        heldout_cases=len(ids['cases']),fixed_v4_max_probability_error=err,full_flight_max_mse_error=err_mse,
        sampled_pooled_arx_max_parameter_error=err_coef,device_roles=HOLD,methods=METHODS)
    (OUT/'verification.json').write_text(json.dumps(r,indent=2))
    print(json.dumps(r))
if __name__=='__main__':
    with threadpool_limits(2): main()
