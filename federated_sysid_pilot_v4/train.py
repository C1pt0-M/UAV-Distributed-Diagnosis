import hashlib
import json
from itertools import product
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from simulate import OUT, TARGETS, DOSES, REPS, CM, MATCH
from arx import design,P,RIDGE,OFFSET,AUX
from stats import packet,unpack,coverage

BASE=['Local','Federated','Personalized','Weighted']
METHODS=BASE+['Fixed RP','CV axes','Risk global','Risk yaw','Risk axes','Excitation yaw']
AXES=['p','q','r']
FEATURES=['local_logvar','donor_logvar','log_cv_ratio','log_disagreement_local',
          'log_disagreement_donor','log_cross_residual','log_local_vs_persistence']
FILES=['cases.csv','features.npy','base_coefficients.npy','actions.npy','probabilities.npy','risk_models.json',
       'dev_labels.csv','members.csv','excitation.csv']

def solve(g,h,n):
    return np.linalg.solve(g/n+RIDGE*P,h/n)

def expanded(base,actions):
    return np.concatenate([base,np.stack([np.where(mask[None,:],base[1],base[0]) for mask in actions])])

def main():
    f=pd.read_csv(OUT/'flights.csv')
    raw=np.load(OUT/'train_telemetry.npy',mmap_mode='r')
    blocks,ex={},[]
    for key,g in f[f.split=='train'].groupby(['target','device','role','dose','rep']):
        ids=g.row.to_numpy()
        x,y=design(raw[ids])
        xf,yf=x.reshape(-1,36),y.reshape(-1,3)
        start=perf_counter()
        msg=packet(xf,yf)
        n,G,H=unpack(msg)
        dur=(perf_counter()-start)*1000
        est=solve(G,H,n)
        cv=coverage(raw[ids,54:-5,3:7].reshape(-1,4))
        ex.append((*key,*cv.values()))
        blocks[key]=(ids,x,y,n,G,H,est,dur,len(msg))
    pd.DataFrame(ex,columns=['target','device','role','dose','rep',*cv.keys()]).to_csv(OUT/'excitation.csv',index=False)
    ref=np.load(OUT/'devref_telemetry.npy',mmap_mode='r')
    audit={}
    for t in ['A','B']:
        ids=f[(f.split=='devref')&(f.target==t)].row.to_numpy()
        xr,yr=design(ref[ids])
        z=np.concatenate([xr,yr],axis=-1).reshape(-1,39)
        audit[t]=z.T@z/len(z)
    cases,features,weights,labels,members=[],[],[],[],[]
    eps=1e-15
    for t,rep,dose,k,relation in product(TARGETS,REPS,DOSES,range(len(CM)),['rich','no_yaw']):
        a=blocks[t,f'{t}{MATCH[t]:02}','local',dose,rep]
        d=blocks[t,f'{t}{k:02}',relation,100 if relation=='rich' else 0,rep]
        it,x,y,nt,gt,ht,wl,tm,_=a
        di,xd,yd,nd,gd,hd,wd,dm,nb=d
        clock=perf_counter()
        wf=solve(gt+gd,ht+hd,nt+nd)
        wp=np.linalg.solve(gt/nt+(RIDGE+OFFSET)*P,ht/nt+OFFSET*P@wf)
        ww=solve(gt+AUX*gd,ht+AUX*hd,nt+AUX*nd)
        solve_ms=(perf_counter()-clock)*1000
        xc=np.concatenate([x,xd]).reshape(-1,36)
        yc=np.concatenate([y,yd]).reshape(-1,3)
        wc=solve(xc.T@xc,xc.T@yc,len(yc))
        parity=np.max(abs(wc-wf))
        if parity>1e-8:
            raise ValueError('Centralized parity')
        clock=perf_counter()
        # Hold out one entire local flight. Donor statistics stay fixed in each fold.
        gl=x.transpose(0,2,1)@x
        hl=x.transpose(0,2,1)@y
        n=nt-len(x[0])
        cl=solve(gt-gl,ht-hl,n)
        cf=solve(gt-gl+gd,ht-hl+hd,n+nd)
        el=np.mean((x@cl-y)**2,axis=(0,1))+eps
        ef=np.mean((x@cf-y)**2,axis=(0,1))+eps
        delta=wl-wd
        def quad(g,n):
            return np.einsum('ia,ij,ja->a',delta,g/n,delta).clip(0)
        # Columns 16:19 are standardized current roll/pitch/yaw commands.
        def var(g,n):
            return (np.diag(g)[16:19]/n-(g[0,16:19]/n)**2).clip(0)+eps
        fv=np.column_stack([np.log(var(gt,nt)),np.log(var(gd,nd)),np.log(ef/el),
            np.log1p(quad(gt,nt)/el),np.log1p(quad(gd,nd)/el),
            np.log((np.mean((x@wd-y)**2,axis=(0,1))+eps)/el),
            np.log(el/(np.mean(y*y,axis=(0,1))+eps))])
        feature_ms=(perf_counter()-clock)*1000
        base=np.stack([wl,wf,wp,ww])
        idx=len(cases)
        if t in audit:
            v=np.concatenate([base[:2],np.broadcast_to(-np.eye(3),(2,3,3))],axis=1)
            e=np.einsum('mja,jk,mka->ma',v,audit[t],v)
            labels.append([idx,*[int(h) for h in e[1]>e[0]],int(e[1].mean()>e[0].mean())])
        cases.append((idx,t,rep,dose,k,CM[k]/TARGETS[t][6],relation,parity,nb*2,wf.nbytes,tm,dm,solve_ms,feature_ms))
        members.extend((idx,role,int(fid)) for role,fs in [('target',it),('donor',di)] for fid in fs)
        weights.append(base)
        features.append(fv)
    cases=pd.DataFrame(cases,columns=['case','target','rep','dose','k','cm_ratio','relation','central_max_coef_diff','upload','model_bytes','local_stats_ms','donor_stats_ms','solve_ms','features_ms'])
    cases.to_csv(OUT/'cases.csv',index=False)
    pd.DataFrame(members,columns=['case','role','train_row']).to_csv(OUT/'members.csv',index=False)
    labels=pd.DataFrame(labels,columns=['case',*AXES,'all'])
    labels.to_csv(OUT/'dev_labels.csv',index=False)
    features=np.array(features)
    np.save(OUT/'features.npy',features)
    np.save(OUT/'base_coefficients.npy',weights)
    dev=labels.case.to_numpy()
    assert set(cases.loc[dev,'target'])=={'A','B'}
    models={}
    def prob(name,xx,truth):
        scale=StandardScaler().fit(xx[dev])
        xx=scale.transform(xx)
        lr=LogisticRegression(C=1,max_iter=1000).fit(xx[dev],truth)
        models[name]=dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),
            coef=lr.coef_[0].tolist(),intercept=lr.intercept_[0])
        return lr.predict_proba(xx)[:,1]
    axis_probs=np.column_stack([prob(ax,features[:,i,:],labels[ax]) for i,ax in enumerate(AXES)])
    global_prob=prob('all',features.reshape(len(features),-1),labels['all'])
    exc_prob=prob('excitation_yaw',features[:,2,:2],labels.r)
    probabilities=np.column_stack([axis_probs,global_prob,exc_prob])
    actions=np.ones((len(cases),6,3),dtype=bool)
    actions[:,0,2]=False
    actions[:,1]=features[:,:,2]<0
    actions[:,2]=(global_prob<.5)[:,None]
    actions[:,3,2]=axis_probs[:,2]<.5
    actions[:,4]=axis_probs<.5
    actions[:,5,2]=exc_prob<.5
    np.save(OUT/'probabilities.npy',probabilities)
    np.save(OUT/'actions.npy',actions)
    (OUT/'risk_models.json').write_text(json.dumps(dict(features=FEATURES,probability_columns=AXES+['all','excitation_yaw'],
        action_methods=METHODS[4:],models=models,threshold=.5),indent=2))
    locked={p:hashlib.sha256((OUT/p).read_bytes()).hexdigest() for p in FILES}
    (OUT/'decision_lock.json').write_text(json.dumps(locked,indent=2))
    print('Locked',len(cases),'cases;',len(dev),'development labels. No test telemetry read.',flush=True)

if __name__=='__main__':
    with threadpool_limits(1):
        main()

