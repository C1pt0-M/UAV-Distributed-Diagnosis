import hashlib
import json
import numpy as np
import pandas as pd
from native import OUT, ARCHIVE, COLUMNS, compile_plant, trajectory

DOSES = [0,5,7.5,10,12.5,15,17.5,20,22.5,25,100]
TASKS = ['hover','roll','pitch','yaw','mixed','no_yaw']
REPS = range(8)
N = 4
AXES = {'Izz':[3], 'Cm':[6], 'tau':[4], 'joint':[3,4,6]}
LEVELS = {'low':1/3,'medium':2/3,'high':1.}
A = np.array([1.515,.0211,.0219,.0366,.0214,1.681e-5,2.783e-7])
ratio = np.ones(7)
ratio[[3,4,6]] = [(.055225/.0366)**(1/3), .05/.0214, 1.779/2.783]
B = np.array([1.4,.029125,.029125,A[3]*ratio[3],.0214,1.105e-5,2.783e-7])
TARGETS = {'A':A,'B':B}
CONFIG = {}
ROUTES = []
for target,baseline in TARGETS.items():
    CONFIG[target] = baseline
    ROUTES.append((target,'matched','zero',target))
    for factor,indices in AXES.items():
        for level,scale in LEVELS.items():
            donor = f'{target}_{factor}_{level}'
            params = baseline.copy()
            params[indices] *= ratio[indices]**scale
            CONFIG[donor] = params
            ROUTES.append((target,factor,level,donor))

def main():
    OUT.mkdir(exist_ok=True)
    dll = compile_plant()
    cols = ['mass','Jxx','Jyy','Izz','tau','Ct','Cm']
    pd.DataFrame.from_dict(CONFIG,orient='index',columns=cols).rename_axis('device').to_csv(OUT/'devices.csv')
    pd.DataFrame(ROUTES,columns=['target','factor','level','donor']).to_csv(OUT/'routes.csv',index=False)
    def run(device,ref,seed,probe=False):
        rows = np.empty((len(ref),15))
        dll.flight(CONFIG[device],ref,len(ref),int(probe),seed,rows)
        if not np.isfinite(rows).all() or not np.allclose(np.diff(rows[:,7]),.02,atol=1e-10):
            raise ValueError(device)
        return rows
    pulse = np.zeros((80,4))
    pulse[:,3]=.55
    pulse[10:25,2]=.03
    pulse[25:40,2]=-.03
    resp={k:run(k,pulse,911123,True) for k in CONFIG}
    np.savez(OUT/'probe.npz',commands=pulse,**resp)
    pd.DataFrame([(a,f,l,d,np.mean((resp[a][:,11]-resp[d][:,11])**2)**.5)
        for a,f,l,d in ROUTES],columns=['target','factor','level','device','yaw_rms_diff']).to_csv(OUT/'probe.csv',index=False)
    plan=[]
    for rep in REPS:
        for i in range(N):
            for target in TARGETS:
                plan.extend((target,'train','local','mixed',dose,rep,i,2210000+rep*100+i) for dose in DOSES)
            for device in CONFIG:
                plan.extend((device,'train',role,'mixed',dose,rep,i,2310000+rep*100+i)
                    for role,dose in [('yaw_rich',100),('no_yaw',0)])
    for split,n,start in [('validation',3,2410000),('test',10,2510000)]:
        for j,task in enumerate(TASKS):
            for i in range(n):
                plan.extend((a,split,'evaluate',task,100,-1,i,start+100*j+i) for a in TARGETS)
    traces=np.lib.format.open_memmap(OUT/'telemetry.npy','w+',dtype='f8',shape=(len(plan),350,15))
    refs=np.lib.format.open_memmap(OUT/'references.npy','w+',dtype='f8',shape=(len(plan),350,4))
    manifest=[]
    for fid,(device,split,role,task,dose,rep,i,seed) in enumerate(plan):
        ref=trajectory(task,seed,350)
        ref[:,2]*=dose/100
        rows=run(device,ref,seed+3000000)
        traces[fid],refs[fid]=rows,ref
        manifest.append((fid,device,split,role,task,dose,rep,i,seed,seed+3000000,seed,rows[:,8].min(),abs(rows[:,12:14]).max()))
        if (fid+1)%500==0:
            print('Simulated',fid+1,'/',len(plan),flush=True)
    traces.flush()
    refs.flush()
    f=pd.DataFrame(manifest,columns=['flight','device','split','role','task','dose','rep','index','trajectory_seed','noise_seed','group','min_alt','max_tilt'])
    if f.min_alt.min()<2 or f.max_tilt.max()>1:
        raise ValueError('Flight outside envelope')
    f.to_csv(OUT/'flights.csv',index=False)
    (OUT/'schema.json').write_text(json.dumps(dict(columns=COLUMNS,archive=str(ARCHIVE),sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        sources=['Exp1_MinModelTemp_init.m','CopterSim/external/XML/F450.xml',
        'Firmware/Tools/sitl_gazebo/models/iris/iris.sdf.jinja'],ref_cols=['roll_rad','pitch_rad','yaw_rate_rad_s','altitude_offset_m']),indent=2))
    print(f.groupby('split').size())

if __name__=='__main__':
    main()

