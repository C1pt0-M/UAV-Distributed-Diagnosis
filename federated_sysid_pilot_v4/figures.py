import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from native import OUT

def main():
    folder=OUT/'figures'
    folder.mkdir(exist_ok=True)
    cells=pd.read_csv(OUT/'cells.csv').query("target=='C' and relation=='rich'")
    probe=pd.read_csv(OUT/'probe.csv').query("target=='C'").sort_values('k')
    fig,axes=plt.subplots(2,1,figsize=(10,7),layout='constrained')
    for ax,method in zip(axes,['Federated','Risk axes']):
        data=cells[cells.method==method].pivot(index='dose',columns='k',values='gain_r')
        mesh=ax.imshow(data,aspect='auto',cmap='RdBu',vmin=-85,vmax=85)
        for (i,j),v in np.ndenumerate(data.to_numpy()):
            ax.text(j,i,f'{v:.0f}',size=8,ha='center',va='center',color='white' if abs(v)>48 else 'black')
        ax.set(yticks=range(len(data)),yticklabels=data.index,xticks=range(13),xticklabels=probe.cm_ratio.round(2),ylabel='Target excitation (%)',title=method)
    axes[1].set_xlabel('Donor / target Cm')
    fig.colorbar(mesh,ax=axes,label='Yaw RMSE gain over local (%)')
    for ext in ['png','svg']: fig.savefig(folder/f'cm_yaw.{ext}',dpi=160)
    plt.close(fig)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    r=pd.read_csv(OUT/'reliability.csv').query("target=='C' and relation=='rich'")
    ax.plot([0,1],[0,1],ls=':',color='gray')
    ax.scatter(r.mean_probability,r.observed_harm,s=20+250*r.n/r.n.sum())
    ax.set(xlabel='Mean predicted yaw risk',ylabel='Observed harmful fraction',xlim=(0,1),ylim=(0,1),title='Calibration on held-out C')
    u=pd.read_csv(OUT/'utility.csv').query("target=='C' and relation=='rich' and direction=='all' and axis=='r'")
    bx.barh(u.method,u.negative_cases,color='#397589')
    bx.set(xlabel='Harmful yaw cases out of 936',title='Negative transfer after decisions')
    for ext in ['png','svg']: fig.savefig(folder/f'risk.{ext}',dpi=160)
    plt.close(fig)
if __name__=='__main__': main()

