"""Supplementary comparison. Select each threshold on development flights alone."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from native import OUT
from evaluate import riskrow

def main():
    cases=pd.read_csv(OUT/'cases.csv').set_index('case')
    prob=pd.read_csv(OUT/'probabilities.csv')
    dev=pd.read_csv(OUT/'development_labels.csv').set_index('case').join(cases)
    cuts=[]
    for rel,g in dev.groupby('relation'):
        for rule in ['variance','spectrum','physics','v4','v4_physics']:
            fp,tp,t=roc_curve(g.harm,prob.loc[g.index,rule],drop_intermediate=False)
            # Break ties by choosing the largest threshold (fewest rejections).
            i=np.argmax(tp-fp)
            cuts.append((rel,rule,float(t[i]),float((1+tp[i]-fp[i])/2)))
    cuts=pd.DataFrame(cuts,columns=['relation','rule','threshold','dev_balanced_accuracy'])
    cuts.to_csv(OUT/'development_thresholds.csv',index=False)
    test=pd.read_csv(OUT/'test_cases.csv').set_index('case')
    rows=[]
    for a in cuts.itertuples():
        g=test[test.relation==a.relation]
        for target,z in [('pooled',g),*g.groupby('target')]:
            p=prob.loc[z.index,a.rule]
            tn,fp,fn,tp,*_=riskrow(z.yaw_harm,p,a.threshold)
            e=np.where(p>=a.threshold,z.rmse_yaw_Local,z.rmse_yaw_Federated)
            rows.append((target,a.relation,a.rule,a.threshold,tp/(tp+fn),fp/(fp+tn),
                         .5*(tp/(tp+fn)+tn/(tn+fp)),np.sqrt(np.mean(e**2)),int(fn),int(tn)))
    pd.DataFrame(rows,columns=['target','relation','rule','threshold','harm_intercept','benefit_reject',
        'balanced_accuracy','yaw_rmse','harm_accepted','benefit_accepted']).to_csv(OUT/'development_cutoff_test.csv',index=False)
if __name__=='__main__': main()
