import hashlib,json
from itertools import product
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist,pdist
from scipy.special import expit
from threadpoolctl import threadpool_limits
from config import TRAIN,CAL,BASE,HOLD,REPS,DOSES
from native import ROOT,OUT
from arx import design,P,RIDGE,OFFSET

GRID=np.array([.05,.25,.5,1.,2.])
def mse(g,w):
    b=np.concatenate([w,np.broadcast_to(-np.eye(3),(*w.shape[:-2],3,3))],axis=-2)
    return np.einsum('...ia,...ij,...ja->...a',b,g,b).clip(0)
def solve(g):
    return np.linalg.solve(g[...,:36,:36]+RIDGE*P,g[...,:36,36:])
def main():
    f=pd.read_csv(OUT/'flights.csv')
    tr=np.load(OUT/'train.npy',mmap_mode='r')
    ref=np.load(OUT/'reference.npy',mmap_mode='r')
    blocks={}; samples={}; reference={}
    for key,g in f.query("split=='train'").groupby(['device','role','rep','dose']):
        x,y=design(tr[g.row]); z=np.concatenate([x,y],axis=-1)
        gram=z.transpose(0,2,1)@z/x.shape[1]
        blocks[key]=gram
        samples[key]=x[:,np.linspace(0,x.shape[1]-1,12,dtype=int),1:].reshape(-1,35)
    for t,g in f.query("split=='reference'").groupby('device'):
        x,y=design(ref[g.row]); z=np.concatenate([x,y],axis=2).reshape(-1,39)
        reference[t]=z.T@z/len(z)
    dev=np.concatenate([v for k,v in samples.items() if k[0] in TRAIN])
    mu,sd=dev.mean(0),dev.std(0)
    bandwidth2=np.median(pdist(((dev-mu)/sd)[::max(1,len(dev)//700)],'sqeuclidean'))
    (OUT/'kernel.json').write_text(json.dumps(dict(mean=mu.tolist(),scale=sd.tolist(),median_sq_distance=bandwidth2)))
    kernel=lambda a,b: np.exp(-cdist(a,b,'sqeuclidean')/(2*bandwidth2)).mean()
    emb={k:(a,kernel(a,a)) for k,v in samples.items() for a in [(v-mu)/sd]}
    path=ROOT/'v4_models.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='f2894bc57b5080739d52bce1128dd1cb958ef9092841f7192a29c43e4bc51203'
    old=json.loads(path.read_text())['models']
    rows=[]; features=[]; weights=[]; scores=[]; truths=[]
    check=0.
    for split,targets,donors in [('fit',TRAIN,TRAIN),('cal',CAL,CAL),('test',HOLD,BASE)]:
        for t,rep,dose in product(targets,REPS,DOSES):
            kt=t,'local',rep,dose
            gf=blocks[kt]; gt=gf.mean(0); loo=(4*gt-gf)/3
            wl=solve(gt); wc=solve(loo)
            el=mse(gf,wc).mean(0)+1e-15
            ut=gt[:36,:36]-np.outer(gt[0,:36],gt[0,:36])
            for d,r in product(donors,['rich','no_yaw']):
                if d==t.split('_')[0]: continue
                kd=d,r,rep,100 if r=='rich' else 0
                gd=blocks[kd].mean(0); wd=solve(gd); wf=solve((gt+gd)/2)
                wp=np.linalg.solve(gt[:36,:36]+(RIDGE+OFFSET)*P,gt[:36,36:]+OFFSET*P@wf)
                ud=gd[:36,:36]-np.outer(gd[0,:36],gd[0,:36])
                delta=wl-wd
                q4=GRID[:,None,None,None]
                folds=solve((3*loo+4*q4*gd)/(3+4*q4))
                cv=mse(gf,folds).mean(1)
                best=cv.argmin(0)
                wgrid=solve((gt+GRID[:,None,None]*gd)/(1+GRID[:,None,None]))
                wx=np.column_stack([wgrid[b,:,a] for a,b in enumerate(best)])
                influence=np.linalg.solve(loo[:,:36,:36]+RIDGE*P,P@(wd-wc))
                grad=gf[:,:36,:36]@wc-gf[:,:36,36:]
                if not rows:
                    eta=1e-8
                    plus=np.linalg.solve(loo[:,:36,:36]+(RIDGE+eta)*P,loo[:,:36,36:]+eta*P@wd)
                    diff=(mse(gf,plus)-mse(gf,wc))/eta
                    analytic=2*(grad*influence).sum(1)
                    check=float(abs(diff-analytic).max()/max(abs(analytic).max(),1e-12))
                    assert check<.002
                inf=-2*(grad*influence).sum(1).mean(0)
                comp=[]
                for a in range(3):
                    ids=[1+a+3*l for l in range(5)]+[16+a+4*l for l in range(5)]
                    ix=np.ix_(ids,ids); g=ut[ix]+RIDGE*np.eye(10)
                    comp.append(np.linalg.slogdet(g+ud[ix])[1]-np.linalg.slogdet(g)[1])
                zt,kt0=emb[kt]; zd,kd0=emb[kd]
                mm=-(kt0+kd0-2*kernel(zt,zd))
                quad=lambda g:np.einsum('ia,ij,ja->a',delta,g[:36,:36],delta).clip(0)
                fv=np.column_stack([np.log(ut.diagonal()[16:19].clip(0)+1e-15),np.log(ud.diagonal()[16:19].clip(0)+1e-15),
                    np.log((cv[3]+1e-15)/el),np.log1p(quad(gt)/el),np.log1p(quad(gd)/el),
                    np.log((mse(gt,wd)+1e-15)/el),np.log(el/(gt.diagonal()[36:]+1e-15))])
                frozen=[expit(-(((fv[a]-old[axis]['mean'])/old[axis]['scale'])@old[axis]['coef']+old[axis]['intercept'])) for a,axis in enumerate('pqr')]
                case=len(rows)
                rows.append((case,split,t,d,rep,dose,r))
                scores.append(np.column_stack([comp,[mm]*3,el-cv.min(0),inf,frozen,GRID[best]]))
                weights.append([wl,wf,wp,wx]); features.append(fv)
                if split!='test': truths.append((case,*(np.sqrt(mse(reference[t],wl))-np.sqrt(mse(reference[t],wf)))))
    pd.DataFrame(rows,columns=['case','split','target','donor','rep','dose','relation']).to_csv(OUT/'cases.csv',index=False)
    pd.DataFrame(truths,columns=['case','p','q','r']).to_csv(OUT/'dev_gain.csv',index=False)
    for name,obj in [('weights',weights),('features',features),('baseline_scores',scores)]: np.save(OUT/(name+'.npy'),obj)
    print('candidate cases',len(rows),'IF finite difference relative error',check,flush=True)
if __name__=='__main__':
    with threadpool_limits(1):main()
