import hashlib
import json
import numpy as np
import pandas as pd
from native import OUT, ARCHIVE, compile_plant, trajectory, COLUMNS

DOSES = [0,10,25,50,75,100]
LEVELS = ['low','medium','high']
TASKS = ['hover','roll','pitch','yaw','mixed','no_yaw']
REPS = range(8)
N = 4
BASE = np.array([1.515,.0211,.0219,.0366,.0214,1.681e-5,2.783e-7])
END = BASE.copy()
# A full Iris Izz with fixed Jxx/Jyy would violate the inertia triangle inequality.
END[3] *= (.055225 / BASE[3])**(1/3)
END[4] = .05
END[6] = 1.779e-7
CONFIG = {c: BASE*(END/BASE)**fraction for c,fraction in
          [('target',0),('low',1/3),('medium',2/3),('high',1)]}

def main():
    OUT.mkdir(exist_ok=True)
    plant = compile_plant()
    cols = ['mass_kg','Jxx','Jyy','Jzz','tau_s','Ct','Cm']
    pd.DataFrame.from_dict(CONFIG,orient='index',columns=cols).rename_axis('device').to_csv(OUT/'devices.csv')
    def run(device,ref,noise,probe=False):
        rows = np.empty((len(ref),len(COLUMNS)))
        plant.flight(CONFIG[device],ref,len(ref),probe,noise,rows)
        if not np.isfinite(rows).all() or not np.allclose(np.diff(rows[:,7]),.02,atol=1e-9):
            raise ValueError('Invalid telemetry')
        return rows
    probe = np.zeros((80,4))
    probe[:,3] = .55
    probe[10:25,2] = .03
    probe[25:40,2] = -.03
    responses = {c:run(c,probe,901001,True) for c in CONFIG}
    np.savez(OUT/'probe.npz',commands=probe,**responses)
    probe_rms = [np.sqrt(np.mean((r[:,11]-responses['target'][:,11])**2)) for r in responses.values()]
    pd.DataFrame({'device':CONFIG.keys(),'yaw_response_rms_difference':probe_rms}).to_csv(OUT/'probe.csv',index=False)
    if not np.all(np.diff(probe_rms)>0):
        raise ValueError('Nominal mismatch ordering failed identical-input yaw response check')
    records, traces, references = [], [], []
    def add(device,split,role,task,dose,rep,i,seed):
        ref = trajectory(task,seed,350)
        ref[:,2] *= dose/100
        noise = seed+3000000
        rows = run(device,ref,noise)
        records.append((len(traces),device,split,role,task,dose,rep,i,seed,noise,seed,
                        rows[:,8].min(),abs(rows[:,12:14]).max()))
        traces.append(rows)
        references.append(ref)
    for rep in REPS:
        for i in range(N):
            for dose in DOSES:
                add('target','train','local','mixed',dose,rep,i,1210000+rep*100+i)
            for level in LEVELS:
                for relation,dose in [('yaw_rich',100),('no_yaw',0)]:
                    add(level,'train',relation,'mixed',dose,rep,i,1310000+rep*100+i)
    for split,count,start in [('validation',3,1410000),('test',10,1510000)]:
        for j,task in enumerate(TASKS):
            for i in range(count):
                add('target',split,'evaluate',task,100,-1,i,start+j*100+i)
    manifest = pd.DataFrame(records,columns=['flight','device','split','role','task','dose','rep','index',
        'trajectory_seed','noise_seed','group','min_alt_m','max_tilt_rad'])
    if manifest.min_alt_m.min()<2 or manifest.max_tilt_rad.max()>1:
        raise ValueError('Flight envelope check failed')
    manifest.to_csv(OUT/'flights.csv',index=False)
    np.save(OUT/'telemetry.npy',np.array(traces))
    np.save(OUT/'references.npy',np.array(references))
    (OUT/'schema.json').write_text(json.dumps(dict(columns=COLUMNS,reference_columns=['roll_rad','pitch_rad',
        'yaw_rate_rad_s','altitude_offset_m'],archive=str(ARCHIVE),sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        unchanged_physics='Generated constructor, plant.cpp sets initial conditions and overrides devices.csv fields',
        sources=['Exp1_MinModelTemp_init.m','CopterSim/external/XML/F450.xml | Param7,11',
        'Firmware/Tools/sitl_gazebo/models/iris/iris.sdf.jinja | base_link/inertia/izz']),indent=2),encoding='utf8')
    print(manifest.groupby('split').size(),flush=True)

if __name__=='__main__':
    main()

