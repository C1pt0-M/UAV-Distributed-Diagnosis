import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from native import OUT

def main():
    s=pd.read_csv(OUT/'comparison.csv').query("pool=='all' and axis=='r'")
    fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
    for ctrl,col,off in [('base','#255572',-.08),('alt','#b35a2e',.08)]:
        d=s[s.controller==ctrl].set_index('method')
        names=['Random','MMD','XinWLS','IF_prior','Complement','v4','Binary','Regression','Rank']
        axes[0].scatter(1000*d.loc[names,'mean_gain'],np.arange(len(names))+off,color=col,label=ctrl)
        names2=['Regression','Reg_positive','Reg_lower','v4']
        axes[1].scatter(100*d.loc[names2,'negative_rate'],np.arange(4)+off,color=col)
    axes[0].set_yticks(range(len(names)),names)
    axes[0].set_xlabel('Mean yaw benefit (mrad/s)')
    axes[0].axvline(0,color='gray',lw=1)
    axes[0].legend(frameon=False)
    axes[1].set_yticks(range(4),['Always share (reg.)','Positive gain','Lower bound','Always share (v4)'])
    axes[1].set_xlabel('Groups with negative transfer (%)')
    for ax in axes:ax.grid(axis='x',alpha=.2);ax.invert_yaxis()
    fig.savefig(OUT/'overview.png',dpi=175,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':main()
