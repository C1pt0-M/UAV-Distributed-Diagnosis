import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from simulate import OUT, TARGETS, LEVELS, DOSES

def main():
    folder=OUT/'figures'
    folder.mkdir(exist_ok=True)
    df=pd.read_csv(OUT/'intervals.csv').query("relation=='yaw_rich' and dose>=5 and dose<=25")
    grid=[v for v in DOSES if 5<=v<=25]
    plt.rcParams.update({'svg.fonttype':'none','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    artists=[('#0072b2','o'),('#d55e00','s'),('#009e73','^')]
    def save(fig,name):
        for ext in ['png','svg']:
            fig.savefig(folder/f'{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,5.5),layout='constrained')
    factors=['matched','Izz','Cm','tau','joint']
    limit=max(abs(df.query("method=='Federated SS' and level in ['high','zero']").gain))
    for j,axis in enumerate(['all','yaw']):
        for i,a in enumerate(TARGETS):
            ax=axes[i,j]
            g=df.query("target==@a and axis==@axis and method=='Federated SS' and level in ['high','zero']")
            table=g.pivot(index='factor',columns='dose',values='gain').loc[factors,grid]
            im=ax.imshow(table,cmap='RdBu',norm=colors.Normalize(-limit,limit),aspect='auto')
            for (r,c),v in np.ndenumerate(table.values):
                ax.text(c,r,f'{v:.1f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>.65*limit else 'black')
            ax.set(xticks=range(len(grid)),xticklabels=[f'{v:g}' for v in grid],yticks=range(5),yticklabels=factors,
                xlabel='Target yaw amplitude (%)',title=f'Target {a} | '+('3-axis RMSE' if axis=='all' else 'Yaw RMSE'))
    fig.colorbar(im,ax=axes.ravel(),label='Gain over local (%)',shrink=.8)
    save(fig,'single_parameter')
    for name,series in [('joint_boundary',list(LEVELS)),('personalization',['Federated SS','Personalized ARX','Weighted ARX'])]:
        fig,axes=plt.subplots(2,2,figsize=(9,5.8),sharex=True,sharey='col',layout='constrained')
        for i,a in enumerate(TARGETS):
            for j,axis in enumerate(['all','yaw']):
                ax=axes[i,j]
                g=df.query("factor=='joint' and target==@a and axis==@axis")
                for label,(color,marker) in zip(series,artists):
                    z=g.query("method=='Federated SS' and level==@label") if name=='joint_boundary' else g.query("level=='high' and method==@label")
                    z=z.sort_values('dose')
                    ax.plot(z.dose,z.gain,c=color,marker=marker,ms=3)
                    ax.fill_between(z.dose,z.lo,z.hi,color=color,alpha=.12)
                ax.axhline(0,color='.3',lw=.8,ls=':')
                ax.set(xticks=[5,10,15,20,25],title=f'Target {a} | '+('3-axis RMSE' if axis=='all' else 'Yaw RMSE'))
                if i==1: ax.set_xlabel('Target yaw amplitude (%)')
                if j==0: ax.set_ylabel('Gain over local (%)')
        handles=[Line2D([0],[0],color=color,marker=mark,label=s) for s,(color,mark) in zip(series,artists)]
        fig.legend(handles=handles,loc='outside upper center',ncol=3)
        save(fig,name)

if __name__=='__main__':
    main()

