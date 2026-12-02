from itertools import product
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from simulate import OUT,DOSES,LEVELS,REPS,TASKS
from fit import METHODS

def main():
    c = pd.read_csv(OUT/'cases.csv')
    f = pd.read_csv(OUT/'flights.csv')
    d = pd.read_csv(OUT/'per_flight.csv').merge(c[['case','rep','dose','level','relation']],on='case').merge(
        f[['flight','group','task','split']],on='flight')
    axes = ['mse','mse_p','mse_q','mse_r']
    d['mse'] = d[axes[1:]].mean(axis=1)
    keys = ['dose','level','relation','method']
    for split in ['validation','test']:
        sub = d[d.split==split]
        for name,extra in [('cells',[]),('tasks',['task']),('seeds',['rep'])]:
            tbl = (sub.groupby(keys+extra)[axes].mean()**.5).rename(columns=lambda x:x.replace('mse','rmse')).reset_index()
            base = tbl[tbl.method==METHODS[0]].drop(columns='method')
            tbl = tbl.merge(base,on=keys[:3]+extra,suffixes=('','_local'))
            for axis in ['','_p','_q','_r']:
                tbl['gain_pct'+axis] = 100*(1-tbl['rmse'+axis]/tbl['rmse'+axis+'_local'])
            tbl.to_csv(OUT/f'{split}_{name}.csv',index=False)
    seeds = pd.read_csv(OUT/'test_seeds.csv')
    seeds[(seeds.gain_pct<0)&(seeds.method!=METHODS[0])].to_csv(OUT/'negative_cases.csv',index=False)
    test = d[d.split=='test']
    order = f[f.split=='test'].sort_values(['task','group']).flight.to_numpy()
    rng = np.random.default_rng(20261203)
    boots=4000
    nr=len(REPS)
    rw = rng.multinomial(nr,np.full(nr,1/nr),size=boots)/nr
    fw = np.concatenate([rng.multinomial(10,[.1]*10,size=boots) for _ in TASKS],axis=1)/len(order)
    distributions,raw_scores,results={},{},[]
    for key,sub in test.groupby(keys):
        mat=sub.set_index(['rep','flight']).reindex(pd.MultiIndex.from_product([REPS,order]))
        values=mat[axes].to_numpy().reshape(nr,len(order),4)
        raw_scores[key]=values
        distributions[key]=np.stack([np.sqrt(np.sum((rw@values[:,:,i])*fw,axis=1)) for i in range(4)],axis=1)
    def compare(k,ref):
        a,b=raw_scores[k],raw_scores[ref]
        gain=100*(1-np.sqrt(a.mean((0,1))/b.mean((0,1))))
        draws=100*(1-distributions[k]/distributions[ref])
        return gain,draws
    for key,values in raw_scores.items():
        ref=(*key[:3],METHODS[0])
        gains,draws=compare(key,ref)
        for i,axis in enumerate(['all','p','q','r']):
            low,high=np.quantile(draws[:,i],[.025,.975])
            seed_losses=(values[:,:,i].mean(1)>raw_scores[ref][:,:,i].mean(1)).sum()
            results.append((*key,axis,gains[i],low,high,seed_losses,nr,
                (values[:,:,i]>raw_scores[ref][:,:,i]).mean()))
    pd.DataFrame(results,columns=keys+['axis','gain_pct','lower95','upper95','negative_seeds','n_seeds','negative_seed_flight_fraction']).to_csv(OUT/'intervals.csv',index=False)
    contrasts=[]
    for dose,level in product(DOSES,LEVELS):
        fed=(dose,level,'yaw_rich',METHODS[2])
        for label,k,ref in [('rich vs no-yaw',fed,(dose,level,'no_yaw',METHODS[2])),
                ('personalized vs federated',(dose,level,'yaw_rich',METHODS[3]),fed),
                ('weighted vs federated',(dose,level,'yaw_rich',METHODS[4]),fed),
                ('personalized vs weighted',(dose,level,'yaw_rich',METHODS[3]),(dose,level,'yaw_rich',METHODS[4]))]:
            gain,draws=compare(k,ref)
            contrasts.append((dose,level,label,gain[0],*np.quantile(draws[:,0],[.025,.975])))
    pd.DataFrame(contrasts,columns=['dose','level','contrast','gain_pct','lower95','upper95']).to_csv(OUT/'contrasts.csv',index=False)
    interaction=[]
    for axis,i in [('all',0),('yaw',3)]:
        diff={}
        for dose in DOSES:
            by_level=[]
            for level in ['low','high']:
                gain,draws=compare((dose,level,'yaw_rich',METHODS[2]),(dose,level,'yaw_rich',METHODS[0]))
                by_level.append(np.r_[gain[i],draws[:,i]])
            diff[dose]=by_level[1]-by_level[0]
            delta=diff[dose]
            interaction.append((axis,str(dose),delta[0],*np.quantile(delta[1:],[.025,.975])))
        delta=diff[100]-diff[0]
        interaction.append((axis,'100 minus 0',delta[0],*np.quantile(delta[1:],[.025,.975])))
    pd.DataFrame(interaction,columns=['axis','dose','high_minus_low_gain_pp','lower95','upper95']).to_csv(OUT/'interaction.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(1):
        main()

