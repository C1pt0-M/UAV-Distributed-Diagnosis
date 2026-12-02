import hashlib
import json
import ctypes
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from native import OUT,ARCHIVE,COLUMNS,compile_plant,trajectory

DOSES=[0,5,7.5,10,12.5,15,20,25,100]
TASKS=['hover','roll','pitch','yaw','mixed','no_yaw']
CM=np.geomspace(1.779e-7,2.783e-7,13)
A=np.array([1.515,.0211,.0219,.0366,.0214,1.681e-5,CM[-1]])
B=np.array([1.4,.029125,.029125,.0366*(.055225/.0366)**(1/3),.0214,1.105e-5,CM[0]])
C=np.sqrt(A*B)
C[4]=np.sqrt(.0214*.05)
C[6]=CM[6]
TARGETS={'A':A,'B':B,'C':C}
CONFIG={}
for target,param in TARGETS.items():
    for k,cm in enumerate(CM):
        config=param.copy()
        config[6]=cm
        CONFIG[f'{target}{k:02}']=config
MATCH={'A':12,'B':0,'C':6}
REPS=range(8)
N=4

def open_dll():
    dll=ctypes.CDLL(str(OUT/'plant.dll'))
    array=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    dll.flight.argtypes=[array,array,ctypes.c_int,ctypes.c_int,ctypes.c_int,array]
    dll.flight.restype=None
    return dll

def simulate_batch(batch):
    dll=open_dll()
    output=[]
    for target,device,role,task,dose,rep,i,seed in batch:
        ref=trajectory(task,seed,350)
        ref[:,2]*=dose/100
        raw=np.empty((350,15))
        dll.flight(CONFIG[device],ref,len(raw),0,seed+3000000,raw)
        if not np.isfinite(raw).all() or not np.allclose(np.diff(raw[:,7]),.02,atol=1e-10):
            raise ValueError(device)
        output.append((raw,ref))
    return output

def main():
    OUT.mkdir(exist_ok=True)
    dll=compile_plant()
    pd.DataFrame.from_dict(CONFIG,orient='index',columns=['mass','Jxx','Jyy','Izz','tau','Ct','Cm']).rename_axis('device').to_csv(OUT/'devices.csv')
    pulse=np.zeros((80,4))
    pulse[:,3]=.55
    pulse[10:25,2]=.03
    pulse[25:40,2]=-.03
    probe={}
    for device,param in CONFIG.items():
        raw=np.empty((80,15))
        dll.flight(param,pulse,80,1,931112,raw)
        probe[device]=raw
    np.savez(OUT/'probe.npz',command=pulse,**probe)
    pd.DataFrame([(t,k,CM[k]/TARGETS[t][6],np.sqrt(np.mean((probe[f'{t}{k:02}'][:,11]-probe[f'{t}{MATCH[t]:02}'][:,11])**2)))
        for t in TARGETS for k in range(13)],columns=['target','k','cm_ratio','yaw_probe_rms']).to_csv(OUT/'probe.csv',index=False)
    plans={'train':[],'devref':[],'test':[]}
    for j,t in enumerate(TARGETS):
        base=3210000+j*100000
        for rep in REPS:
            for i in range(N):
                seed=base+rep*100+i
                plans['train'].extend((t,f'{t}{MATCH[t]:02}','local','mixed',d,rep,i,seed) for d in DOSES)
                for k in range(13):
                    plans['train'].extend((t,f'{t}{k:02}',r,'mixed',d,rep,i,seed+10000)
                        for r,d in [('rich',100),('no_yaw',0)])
        for split,n,offset in [('devref',6,20000),('test',10,30000)]:
            if split=='devref' and t=='C':
                continue
            for q,task in enumerate(TASKS):
                for i in range(n):
                    plans[split].append((t,f'{t}{MATCH[t]:02}','evaluate',task,100,-1,i,base+offset+100*q+i))
    manifest=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for split,plan in plans.items():
            traces=np.lib.format.open_memmap(OUT/f'{split}_telemetry.npy','w+',dtype='f8',shape=(len(plan),350,15))
            refs=np.lib.format.open_memmap(OUT/f'{split}_refs.npy','w+',dtype='f8',shape=(len(plan),350,4))
            batches=[plan[i:i+24] for i in range(0,len(plan),24)]
            pos=0
            for result in pool.map(simulate_batch,batches):
                for raw,ref in result:
                    traces[pos],refs[pos]=raw,ref
                    *fields,seed=plan[pos]
                    manifest.append((split,pos,*fields,seed,seed+3000000,raw[:,8].min(),abs(raw[:,12:14]).max()))
                    pos+=1
                if pos%480==0:
                    print(split,pos,'/',len(plan),flush=True)
            traces.flush()
            refs.flush()
    f=pd.DataFrame(manifest,columns=['split','row','target','device','role','task','dose','rep','i','group','noise_seed','min_alt','max_tilt'])
    if f.min_alt.min()<2 or f.max_tilt.max()>1:
        raise ValueError('Flight envelope')
    f.to_csv(OUT/'flights.csv',index=False)
    (OUT/'schema.json').write_text(json.dumps(dict(columns=COLUMNS,archive=str(ARCHIVE),sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        reference_columns=['roll_rad','pitch_rad','yaw_rate_rad_s','altitude_offset_m']),indent=2))
    print(f.groupby(['target','split']).size(),flush=True)

if __name__=='__main__':
    main()

