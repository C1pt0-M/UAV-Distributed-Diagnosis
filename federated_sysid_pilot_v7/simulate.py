from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from engine import compile_plant,simulate_batch,OUT
from config import CONFIG,DEVELOP,HOLD,DOSES,REPS,TASKS

def main():
    OUT.mkdir(exist_ok=True)
    compile_plant()
    pd.DataFrame.from_dict(CONFIG,orient='index',columns=['mass','Jxx','Jyy','Izz','tau','Ct','Cm','yaw_rate_gain']).rename_axis('device').to_csv(OUT/'devices.csv')
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for split in ['train','reference','test']:
            plan=[]
            for j,d in enumerate(DEVELOP+HOLD):
                # Common random numbers within cohort allow single-parameter paired donor contrasts.
                offset=7110000+100000*(d.startswith('C'))+200000*(d in HOLD)
                if split=='train':
                    for rep in REPS:
                        for i in range(4):
                            seed=offset+rep*100+i
                            plan.extend((d,d,'local','mixed',dose,rep,i,seed) for dose in DOSES)
                            plan.extend((d,d,r,'mixed',dose,rep,i,seed+10000) for r,dose in [('rich',100),('no_yaw',0)])
                elif (split=='reference')==(d in DEVELOP):
                    for q,task in enumerate(TASKS):
                        for i in range(8 if split=='reference' else 10):
                            plan.append((d,d,'eval',task,100,-1,i,offset+20000+100*q+i))
            raw=np.lib.format.open_memmap(OUT/f'{split}.npy','w+',dtype='f8',shape=(len(plan),350,15))
            refs=np.lib.format.open_memmap(OUT/f'{split}_refs.npy','w+',dtype='f8',shape=(len(plan),350,4))
            batches=[plan[i:i+24] for i in range(0,len(plan),24)]
            pos=0
            for batch in pool.map(simulate_batch,batches):
                for z,ref in batch:
                    raw[pos],refs[pos]=z,ref
                    rows.append((split,pos,*plan[pos][1:],z[:,8].min(),abs(z[:,12:14]).max()))
                    pos+=1
            raw.flush()
            refs.flush()
            print(split,len(plan),flush=True)
    f=pd.DataFrame(rows,columns=['split','row','device','role','task','dose','rep','i','seed','min_alt','max_tilt'])
    assert f.min_alt.min()>2 and f.max_tilt.max()<1
    f.to_csv(OUT/'flights.csv',index=False)
if __name__=='__main__': main()



