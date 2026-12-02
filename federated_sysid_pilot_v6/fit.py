import hashlib,json
from itertools import product
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from config import CONFIG,DEVELOP,HOLD,DOSES,REPS
from native import OUT,ROOT
from arx import design,P,RIDGE,OFFSET
from stats import packet,unpack

RULES=['variance','spectrum','physics','v4','v4_calibrated','v4_physics']
def solve(g,h,n):
    return np.linalg.solve(g/n+RIDGE*P,h/n)

def main():
    manifest=pd.read_csv(OUT/'flights.csv')
    train=np.load(OUT/'train.npy',mmap_mode='r')
    ref=np.load(OUT/'reference.npy',mmap_mode='r')
    blocks,reference={},{}
    for key,g in manifest[manifest.split=='train'].groupby(['device','role','rep','dose']):
        ids=g.row.to_numpy()
        x,y=design(train[ids])
        xa,ya=x.reshape(-1,36),y.reshape(-1,3)
        n,G,H=unpack(packet(xa,ya))
        yz=xa[:,[3,6,9,12,15,18,22,26,30,34]]
        eig=np.linalg.eigvalsh(np.cov(yz.T,bias=True)).clip(0)
        blocks[key]=(ids,x,y,n,G,H,solve(G,H,n),eig)
    for d,g in manifest[manifest.split=='reference'].groupby('device'):
        x,y=design(ref[g.row])
        z=np.concatenate([x,y],axis=-1).reshape(-1,39)
        reference[d]=z.T@z/len(z)
    assert set(reference)==set(DEVELOP)
    rows,features,coefs,members,labels=[],[],[],[],[]
    eps=1e-15
    for cohort in [DEVELOP,HOLD]:
        for t,d,rep,dose,r in product(cohort,cohort,REPS,DOSES,['rich','no_yaw']):
            if t.split('_')[0]==d.split('_')[0] or d.endswith('_alt'):
                continue
            it,x,y,nt,gt,ht,wl,eig=blocks[t,'local',rep,dose]
            di,xd,yd,nd,gd,hd,wd,_=blocks[d,r,rep,100 if r=='rich' else 0]
            wf=solve(gt+gd,ht+hd,nt+nd)
            wp=np.linalg.solve(gt/nt+(RIDGE+OFFSET)*P,ht/nt+OFFSET*P@wf)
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
            def var(g,n):
                return (np.diag(g)[16:19]/n-(g[0,16:19]/n)**2).clip(0)+eps
            fv=np.column_stack([np.log(var(gt,nt)),np.log(var(gd,nd)),np.log(ef/el),
                np.log1p(quad(gt,nt)/el),np.log1p(quad(gd,nd)/el),
                np.log((np.mean((x@wd-y)**2,axis=(0,1))+eps)/el),np.log(el/(np.mean(y*y,axis=(0,1))+eps))])[2]
            phys=np.log(CONFIG[d][[6,3,4]]/CONFIG[t][[6,3,4]])
            idx=len(rows)
            if t in reference:
                v=np.concatenate([np.stack([wl,wf]),np.broadcast_to(-np.eye(3),(2,3,3))],axis=1)[:,:,2]
                mse=np.einsum('mi,ij,mj->m',v,reference[t],v)
                labels.append((idx,int(mse[1]>mse[0])))
            features.append(np.r_[fv,np.log(eig.clip(1e-12)),phys,abs(phys)])
            rows.append((idx,t,d,rep,dose,r,*np.exp(phys)))
            members.extend((idx,role,int(fid)) for role,ids in [('local',it),('donor',di)] for fid in ids)
            coefs.append([wl,wf,wp])
    cases=pd.DataFrame(rows,columns=['case','target','donor','rep','dose','relation','cm_ratio','izz_ratio','tau_ratio'])
    cases.to_csv(OUT/'cases.csv',index=False)
    pd.DataFrame(members,columns=['case','role','train_row']).to_csv(OUT/'members.csv',index=False)
    x=np.array(features)
    np.save(OUT/'features.npy',x)
    np.save(OUT/'coefficients.npy',coefs)
    lab=pd.DataFrame(labels,columns=['case','harm'])
    lab.to_csv(OUT/'development_labels.csv',index=False)
    path=ROOT/'v4_models.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='f2894bc57b5080739d52bce1128dd1cb958ef9092841f7192a29c43e4bc51203'
    old=json.loads(path.read_text())['models']['r']
    logit=((x[:,:7]-old['mean'])/old['scale'])@old['coef']+old['intercept']
    inputs={'variance':x[:,0:1],'spectrum':x[:,7:17],'physics':x[:,17:],
        'v4_calibrated':logit[:,None],'v4_physics':np.column_stack([logit,x[:,17:]])}
    models={}
    prob={}
    for name,xx in inputs.items():
        sc=StandardScaler().fit(xx[lab.case])
        xx=sc.transform(xx)
        lr=LogisticRegression(C=1,max_iter=1000).fit(xx[lab.case],lab.harm)
        models[name]=dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=lr.coef_[0].tolist(),intercept=lr.intercept_[0])
        prob[name]=lr.predict_proba(xx)[:,1]
    prob['v4']=expit(logit)
    pd.DataFrame(prob)[RULES].to_csv(OUT/'probabilities.csv',index=False)
    (OUT/'rules.json').write_text(json.dumps(models,indent=2))
    artifacts=['rules.json','probabilities.csv','coefficients.npy','features.npy','cases.csv','members.csv','development_labels.csv']
    (OUT/'lock.json').write_text(json.dumps({p:hashlib.sha256((OUT/p).read_bytes()).hexdigest() for p in artifacts},indent=2))
    print('locked',len(rows),len(lab))
if __name__=='__main__':
    with threadpool_limits(1): main()


