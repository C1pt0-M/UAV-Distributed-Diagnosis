from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from simulate import OUT, TASKS, CLIENTS
from fit import METHODS

def main():
    flights = pd.read_csv(OUT/'flights.csv')
    cases = pd.read_csv(OUT/'cases.csv')
    rows = pd.read_csv(OUT/'per_flight.csv').merge(flights,left_on='flight',right_on='id').merge(cases,on='case')
    rows['mse'] = rows[['mse_p','mse_q','mse_r']].mean(axis=1)
    for split in ['validation','test']:
        d = rows[rows.split==split]
        primary = d[(d.target_task=='no_yaw')&(d.n==2)&(d.relation=='complement')]
        tables = {'models':primary.groupby('method'), 'task_models':primary.groupby(['task','method']),
            'mismatch':primary.groupby(['level','method']), 'relations':d[(d.target_task=='no_yaw')&(d.n==2)].groupby(['relation','method']),
            'sizes':d[(d.target_task=='no_yaw')&(d.level=='medium')&(d.relation=='complement')].groupby(['n','method']),
            'case_models':d.groupby(['case','method'])}
        for name, groups in tables.items():
            (groups[['mse','mse_p','mse_q','mse_r']].mean()**.5).rename(columns=lambda x:x.replace('mse','rmse')).to_csv(OUT/f'{split}_{name}.csv')
    test = rows[rows.split=='test']
    core = test[(test.target_task=='no_yaw')&(test.n==2)]
    cp = core[core.relation=='complement']
    # Shared mission groups pair both arms across all clients and training draws.
    order = flights[flights.split=='test'][['task','group']].drop_duplicates().sort_values(['task','group'])
    groups = order.group.to_list()
    rng = np.random.default_rng(20261202)
    draws = np.hstack([rng.integers(4,size=(4000,4))+4*k for k in range(6)])
    contrasts = []
    def contrast(label,a,b):
        a = a.groupby('group').mse.mean().reindex(groups).to_numpy()
        b = b.groupby('group').mse.mean().reindex(groups).to_numpy()
        gains = 100*(1-np.sqrt(a[draws].mean(axis=1)/b[draws].mean(axis=1)))
        contrasts.append((label,100*(1-np.sqrt(a.mean()/b.mean())),*np.quantile(gains,[.025,.975])))
    for r in ['same','complement','unrelated']:
        sel = core[core.relation==r]
        for method in ['Federated SS','Personalized ARX']:
            contrast(r+' '+method+' vs local',sel[sel.method==method],sel[sel.method=='Local ARX'])
    for method in ['Federated SS','Personalized ARX']:
        for r in ['same','unrelated']:
            contrast(method+' complement vs '+r,cp[cp.method==method],core[(core.method==method)&(core.relation==r)])
    contrast('personal vs fed complement',cp[cp.method=='Personalized ARX'],cp[cp.method=='Federated SS'])
    for level in ['low','medium','high']:
        z = cp[cp.level==level]
        for method in ['Federated SS','Personalized ARX']:
            contrast(level+' '+method+' vs local',z[z.method==method],z[z.method=='Local ARX'])
    pd.DataFrame(contrasts,columns=['contrast','gain_pct','ci025','ci975']).to_csv(OUT/'paired_contrasts.csv',index=False)
    wide = pd.read_csv(OUT/'test_case_models.csv').pivot(index='case',columns='method',values='rmse').reset_index().merge(cases,on='case')
    for method in ['Federated SS','Personalized ARX']:
        wide['gain_'+method] = 100*(1-wide[method]/wide['Local ARX'])
    wide.to_csv(OUT/'transfer_cases.csv',index=False)
    prim = wide[(wide.target_task=='no_yaw')&(wide.n==2)]
    p = prim[prim.relation=='complement']
    p.groupby('target')[['gain_Federated SS','gain_Personalized ARX']].agg(['mean','min','max']).to_csv(OUT/'client_transfer.csv')
    scores = []
    for key,g in prim.groupby(['target','rep','level']):
        first = g.loc[g.score.idxmax()]
        scores.append((*key,first.relation,first['gain_Federated SS'],g['gain_Federated SS'].max(),
            spearmanr(g.score,g['gain_Federated SS']).statistic))
    pd.DataFrame(scores,columns=['target','rep','level','chosen','chosen_gain','best_gain','rho']).to_csv(OUT/'proxy_choices.csv',index=False)
    device_choices = []
    for key,g in prim.groupby(['target','rep','relation']):
        chosen = g.loc[g.score.idxmax()]
        device_choices.append((*key,chosen.donor,chosen['gain_Federated SS'],g['gain_Federated SS'].max(),spearmanr(g.score,g['gain_Federated SS']).statistic))
    pd.DataFrame(device_choices,columns=['target','rep','relation','chosen_device','chosen_gain','best_gain','rho']).to_csv(OUT/'device_proxy.csv',index=False)
    figures = OUT/'figures'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig, axes = plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for axis,method in zip(axes,['Federated SS','Personalized ARX']):
        for j,r in enumerate(['same','complement','unrelated']):
            g = prim[prim.relation==r].groupby('target')['gain_'+method].mean().reindex(CLIENTS)
            for k,client in enumerate(CLIENTS):
                axis.scatter(j+(-.12+.048*k),g[client],color=plt.cm.tab10(k),label=client if j==0 else None,s=25)
        axis.axhline(0,color='0.45',lw=.8)
        axis.set(xticks=range(3),xticklabels=['Same','Yaw','Roll only'],title=method,ylabel='RMSE gain over local (%)')
    axes[1].legend(fontsize=7,ncol=3,loc='upper center',bbox_to_anchor=(.45,-.12))
    for suffix in ['png','svg']:
        fig.savefig(figures/f'transfer.{suffix}',dpi=160)
    plt.close(fig)
    case = p[(p.target=='base')&(p.rep==0)&(p.level=='medium')].iloc[0]['case']
    dat = np.load(OUT/'predictions'/f'{case}.npz')
    flight = flights.query("client=='base' and split=='test' and task=='yaw'")['id'].iloc[0]
    fi = np.where(dat['flight_id']==flight)[0][0]
    times = np.load(OUT/'telemetry.npy',mmap_mode='r')[flight,dat['origin']+5,7]
    fig,ax = plt.subplots(figsize=(8,3.2),layout='constrained')
    ax.plot(times,dat['future_rate'][fi,:,2],color='black',label='Measured gyro',lw=1.4)
    for color,method in zip(['#de8f05','#0072b2','#009e73'],['Local ARX','Federated SS','Personalized ARX']):
        ax.plot(times,dat['prediction'][METHODS.index(method),fi,:,2],color=color,lw=1,alpha=.88,label=method)
    ax.set(xlabel='Forecast target time (s)',ylabel='Yaw rate (rad/s)',title='Baseline airframe, yaw mission, 100 ms horizon')
    ax.legend(ncol=2,fontsize=8)
    for suffix in ['png','svg']:
        fig.savefig(figures/f'prediction.{suffix}',dpi=160)
    plt.close(fig)

if __name__=='__main__':
    main()

