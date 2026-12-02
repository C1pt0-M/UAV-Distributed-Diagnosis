import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from native import OUT

def main():
    q=pd.read_csv(OUT/'prediction.csv').query("target=='all' and relation=='all'").merge(pd.read_csv(OUT/'auc_intervals.csv'))
    p=pd.read_csv(OUT/'performance.csv').query("target=='all' and relation=='all'")
    fig,axes=plt.subplots(1,3,figsize=(13.6,4.3),layout='constrained')
    for ctrl,color,offset in [('base','#244e78',-.08),('alt','#bc5528',.08)]:
        d=q[q.controller==ctrl].set_index('score').loc[['target_only','donor_only','complement','risk']]
        x=np.arange(len(d))+offset
        axes[0].vlines(x,d.auc_lo,d.auc_hi,color=color)
        axes[0].scatter(x,d.auc,color=color,label='Original' if ctrl=='base' else 'Modified')
        e=p[p.controller==ctrl].set_index('method').loc[['Full','Personal','Complement','Risk','Dual']]
        for ax,col in zip(axes[1:],['r','worst_pct']):
            ax.scatter(np.arange(5)+offset,e[col],color=color)
    axes[0].set_xticks(range(4),['Target','Donor','Matrix','v4'])
    axes[0].set(ylabel='Benefit AUROC',ylim=(.4,1.01),title='Predicting donor value')
    axes[0].legend(frameon=False,loc='lower right',fontsize=9)
    for ax in axes[1:]:
        ax.set_xticks(range(5),['Full','Personal','Matrix','v4','Both'],rotation=22)
    axes[1].set(ylabel='Yaw RMSE (rad/s)',title='Average yaw error')
    axes[2].set(ylabel='Largest yaw RMSE increase (%)',title='Worst transfer case')
    for ax in axes: ax.grid(axis='y',alpha=.22)
    fig.savefig(OUT/'overview.png',dpi=170,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__': main()
