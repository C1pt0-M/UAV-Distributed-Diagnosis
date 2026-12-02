import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from native import OUT

def main():
    dest=OUT/'figures'
    dest.mkdir(exist_ok=True)
    risk=pd.read_csv(OUT/'device_risk.csv').query("target!='pooled' and relation=='rich'")
    perf=pd.read_csv(OUT/'device_performance.csv').query("target!='pooled' and relation=='rich'")
    fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    colors={'variance':'#808080','spectrum':'#d48926','physics':'#935c9e','v4':'#135b82','v4_physics':'#0a8971','Federated':'#d48926','Personalized':'#935c9e'}
    for ax,frame,key,strategies,metric,label in [(axs[0],risk,'rule',['variance','spectrum','physics','v4','v4_physics'],'auc','AUROC for harmful yaw sharing'),
            (axs[1],perf,'method',['Federated','Personalized','v4','v4_physics'],'rmse_r','Yaw RMSE (rad/s)')]:
        for i,m in enumerate(strategies):
            d=frame[frame[key]==m].sort_values('target')
            ax.scatter(np.arange(5)+(i-(len(strategies)-1)/2)*.1,d[metric],label=m,color=colors[m],s=32)
        ax.set_xticks(range(5),list('DEFGH'))
        ax.set_xlabel('Held-out target')
        ax.set_ylabel(label)
        ax.grid(axis='y',alpha=.2)
        ax.legend(fontsize=8,frameon=False,loc='lower center',bbox_to_anchor=(.5,-.45),ncol=2)
    fig.savefig(dest/'by_device.png',dpi=175,bbox_inches='tight',pad_inches=.14)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    data=pd.read_csv(OUT/'thresholds.csv').query("target=='pooled' and rule=='v4'")
    for rel,color in [('rich','#135b82'),('no_yaw','#c5722b')]:
        d=data[data.relation==rel]
        axs[0].plot(d.threshold,100*d.harm_intercept,'o-',color=color,label=f'{rel} | harmful blocked')
        axs[0].plot(d.threshold,100*d.benefit_reject,'s--',color=color,label=f'{rel} | useful rejected')
    axs[0].set(xlabel='Risk threshold',ylabel='Percent of true class',ylim=(-3,103))
    data=pd.read_csv(OUT/'single_factor.csv')
    for factor,g in data.groupby('factor'):
        v=g.groupby('dose').diff_pp.mean()
        axs[1].plot(range(len(v)),v,'o-',label=factor)
    axs[1].set_xticks(range(len(v)),v.index)
    axs[1].axhline(0,color='gray',lw=.8)
    axs[1].set(xlabel='Target yaw reference amplitude (%)',ylabel='Change in yaw RMSE gain (percentage points)')
    for ax in axs:
        ax.legend(frameon=False,fontsize=8)
        ax.grid(axis='y',alpha=.2)
    fig.savefig(dest/'risk_and_mismatch.png',dpi=175,bbox_inches='tight',pad_inches=.14)
    plt.close(fig)
if __name__=='__main__': main()

