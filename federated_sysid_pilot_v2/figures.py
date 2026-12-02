import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import numpy as np
import pandas as pd
from simulate import OUT, DOSES, LEVELS

def main():
    folder = OUT/'figures'
    folder.mkdir(exist_ok=True)
    cells = pd.read_csv(OUT/'test_cells.csv')
    intervals = pd.read_csv(OUT/'intervals.csv')
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none','axes.spines.right':False,'axes.spines.top':False})
    styles={'Local ARX':('black','o','-'),'Federated SS':('#0072b2','s','--'),
        'Personalized ARX':('#009e73','^','-.'),'Weighted ARX':('#d55e00','x',':')}
    def save(fig,name):
        for ext in ['png','svg']:
            fig.savefig(folder/f'{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,grid=plt.subplots(2,3,figsize=(11,6),sharey=True,layout='constrained')
    for i,relation in enumerate(['yaw_rich','no_yaw']):
        for ax,level in zip(grid[i],LEVELS):
            for method,(color,mark,ls) in styles.items():
                g=cells.query("level==@level and relation==@relation and method==@method").sort_values('dose')
                ax.plot(g.dose,g.rmse,color=color,marker=mark,ls=ls,ms=4,label='Centralized / Federated' if method=='Federated SS' else method)
            ax.set(xticks=DOSES,title=level.title()+' mismatch')
            if i==1: ax.set_xlabel('Target yaw amplitude (%)')
        grid[i,0].set_ylabel(('Yaw-rich donor' if i==0 else 'No-yaw donor')+'\n100 ms RMSE (rad/s)')
    grid[0,1].legend(fontsize=8)
    save(fig,'performance')
    fig,grid=plt.subplots(1,2,figsize=(9,3.8),sharey=True,layout='constrained')
    for ax,relation in zip(grid,['yaw_rich','no_yaw']):
        for level,col,marker in zip(LEVELS,['#0072b2','#e69f00','#aa3377'],['o','s','^']):
            g=intervals.query("axis=='all' and method=='Federated SS' and relation==@relation and level==@level").sort_values('dose')
            ax.plot(g.dose,g.gain_pct,marker=marker,color=col,label=level)
            ax.fill_between(g.dose,g.lower95,g.upper95,color=col,alpha=.13)
        ax.axhline(0,color='.35',lw=.7)
        ax.set(xticks=DOSES,xlabel='Target yaw amplitude (%)',title='Yaw-rich donor' if relation=='yaw_rich' else 'No-yaw donor')
    grid[0].set_ylabel('Federated gain over local (%)')
    grid[1].legend(title='Mismatch')
    save(fig,'gain_curves')
    fig,grid=plt.subplots(2,3,figsize=(11,4.8),layout='constrained')
    for i,relation in enumerate(['yaw_rich','no_yaw']):
        for ax,method in zip(grid[i],['Federated SS','Personalized ARX','Weighted ARX']):
            g=cells.query("method==@method and relation==@relation").pivot(index='level',columns='dose',values='gain_pct').loc[LEVELS,DOSES]
            im=ax.imshow(g,aspect='auto',cmap='RdBu',norm=colors.Normalize(-65,65))
            for j,k in np.ndindex(g.shape):
                v=g.iat[j,k]
                ax.text(k,j,f'{v:.1f}',ha='center',va='center',color='white' if abs(v)>40 else 'black',fontsize=8)
            ax.set(xticks=range(6),xticklabels=DOSES,yticks=range(3),yticklabels=LEVELS,title=method)
            if i==1: ax.set_xlabel('Target yaw amplitude (%)')
        grid[i,0].set_ylabel('Yaw-rich donor' if i==0 else 'No-yaw donor')
    fig.colorbar(im,ax=grid.ravel().tolist(),shrink=.8,label='Gain over local (%)')
    save(fig,'gain_heatmap')
    tasks=pd.read_csv(OUT/'test_tasks.csv').query("level=='high' and dose==25 and relation=='yaw_rich'")
    fig,grid=plt.subplots(1,3,figsize=(10,3.5),sharex=True,sharey=True,layout='constrained')
    order=['hover','roll','pitch','yaw','mixed','no_yaw']
    for ax,axis in zip(grid,'pqr'):
        for k,(method,(color,mark,ls)) in enumerate(styles.items()):
            g=tasks[tasks.method==method].set_index('task').loc[order]
            ax.scatter(g['rmse_'+axis],np.arange(6)+.10*(k-1.5),c=color,marker=mark,s=19,label='Central / Fed' if method=='Federated SS' else method)
        ax.set(xlabel='RMSE (rad/s)',title={'p':'Roll','q':'Pitch','r':'Yaw'}[axis],yticks=range(6),yticklabels=order)
    grid[0].invert_yaxis()
    grid[2].legend(loc='lower right',fontsize=7)
    save(fig,'task_axes')

if __name__=='__main__':
    main()

