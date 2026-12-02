import numpy as np
import pandas as pd
from native import OUT

def main():
    d=pd.read_csv(OUT/'decisions.csv',dtype={'chosen':str}).query("method=='v4'")
    ix=np.load(OUT/'test_index.npz')['cases']; ix0=ix.min()
    loss=np.sqrt(np.load(OUT/'test_flight_mse.npy',mmap_mode='r').mean(1))
    c=pd.read_csv(OUT/'test_candidates.csv')
    groups={(pool,*k):g.case.to_numpy()-ix0 for pool in ['all','rich','no_yaw']
        for k,g in (c if pool=='all' else c[c.relation==pool]).groupby(['target','rep','dose'])}
    rows=[]
    for z in d.itertuples():
        i=np.fromstring(z.chosen,sep=',',dtype=int)-ix0
        group=groups[z.pool,z.target,z.rep,z.dose]; a='pqr'.index(z.axis)
        best=max(0.,(loss[group,0,a]-loss[group,2,a]).max())
        u=loss[i,0,a]-loss[i,2,a]
        rows.append(('alt' if z.target.endswith('_alt') else 'base',z.pool,z.axis,u.mean(),(u<0).mean(),
            np.square(loss[i,2,a]).mean(),best-u.mean()))
    pd.DataFrame(rows,columns=['controller','pool','axis','U','negative','mse','regret']).groupby(['controller','pool','axis']).agg(
        mean_gain=('U','mean'),negative=('negative','mean'),rmse=('mse',lambda x:np.sqrt(x.mean())),regret=('regret','mean')).to_csv(OUT/'v4_top_personal.csv')
if __name__=='__main__':main()
