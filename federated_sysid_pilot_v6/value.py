import hashlib,json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from native import OUT
from arx import design,RIDGE
from config import DEVELOP,HOLD
from threadpoolctl import threadpool_limits

def main():
    f=pd.read_csv(OUT/'flights.csv')
    raw=np.load(OUT/'train.npy',mmap_mode='r')
    grams={}
    for key,g in f.query("split=='train'").groupby(['device','role','rep','dose']):
        x,_=design(raw[g.row])
        z=x.reshape(-1,36)[:,[3,6,9,12,15,18,22,26,30,34]]
        grams[key]=np.cov(z.T,bias=True)
    c=pd.read_csv(OUT/'cases.csv')
    dev=pd.read_csv(OUT/'development_labels.csv')
    assert set(c.loc[dev.case,'target'])==set(DEVELOP) and set(c.loc[dev.case,'donor'])==set(DEVELOP)
    assert not set(HOLD)&set(DEVELOP)
    raw_features=np.load(OUT/'features.npy')
    features=pd.DataFrame(raw_features[:,:2],columns=['target_only','donor_only'])
    lift=[]
    for a in c.itertuples():
        g=grams[a.target,'local',a.rep,a.dose]+RIDGE*np.eye(10)
        gd=grams[a.donor,a.relation,a.rep,100 if a.relation=='rich' else 0]
        lift.append(np.linalg.slogdet(g+gd)[1]-np.linalg.slogdet(g)[1])
    features['complement']=lift
    scores=pd.DataFrame(index=c.index)
    models={}
    for col in features:
        x=features[[col]].to_numpy()
        scaler=StandardScaler().fit(x[dev.case])
        z=scaler.transform(x)
        lr=LogisticRegression(C=1).fit(z[dev.case],1-dev.harm)
        scores[col]=lr.predict_proba(z)[:,1]
        models[col]=[scaler.mean_[0],scaler.scale_[0],lr.coef_[0,0],lr.intercept_[0]]
    scores['risk']=1-pd.read_csv(OUT/'probabilities.csv').v4
    scores['dual_accept']=(scores.complement>=.5)&(scores.risk>.5)
    scores.to_csv(OUT/'value_scores.csv',index_label='case')
    features.to_csv(OUT/'value_features.csv',index_label='case')
    (OUT/'value_models.json').write_text(json.dumps(models,indent=2))
    files=['value_scores.csv','value_features.csv','value_models.json','lock.json']
    (OUT/'value_lock.json').write_text(json.dumps({s:hashlib.sha256((OUT/s).read_bytes()).hexdigest() for s in files},indent=2))
if __name__=='__main__':
    with threadpool_limits(1): main()
