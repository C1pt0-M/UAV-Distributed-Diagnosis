"""Exploratory rejection baselines with existing training scores and natural thresholds."""
import numpy as np
import pandas as pd
from native import OUT
def main():
    d=pd.read_csv(OUT/'decisions.csv',dtype={'chosen':str})
    d=d[d.method.isin(['v4','XinWLS'])].copy()
    sc=np.load(OUT/'scores.npy')
    d['reject']=[sc[int(x.chosen.split(',')[0]),'pqr'.index(x.axis),4 if x.method=='v4' else 2]<=(.5 if x.method=='v4' else 1e-15) for x in d.itertuples()]
    d.to_csv(OUT/'supplement_decisions.csv',index=False)
    r=pd.read_csv(OUT/'group_results.csv')
    keys=['controller','target','pool','rep','dose','axis','method']
    d['controller']=np.where(d.target.str.endswith('_alt'),'alt','base')
    z=r.merge(d[keys+['reject']],on=keys,suffixes=('','_new'),validate='one_to_one')
    mask=z.reject_new
    z['correct_reject']=mask&z.all_bad; z['false_reject']=mask&~z.all_bad
    z.loc[mask,'regret']+=z.loc[mask,'U']; z.loc[mask,['U','negative']]=0
    z.loc[mask,'mse']=z.loc[mask,'local_rmse']**2
    z['decision_correct']=mask==z.all_bad
    z.groupby(['controller','pool','axis','method']).agg(mean_gain=('U','mean'),regret=('regret','mean'),negative=('negative','mean'),
        reject=('reject_new','mean'),accuracy=('decision_correct','mean'),correct_reject=('correct_reject','sum'),false_reject=('false_reject','sum'),
        rmse=('mse',lambda a:np.sqrt(a.mean()))).to_csv(OUT/'supplement.csv')
if __name__=='__main__':main()
