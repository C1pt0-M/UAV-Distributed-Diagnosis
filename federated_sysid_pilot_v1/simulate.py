from pathlib import Path
import ctypes
import hashlib
import json
import os
import subprocess
import tempfile
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
INSTALL = Path(os.getenv('RFLY_ROOT', 'D:/PX4PSP'))
ARCHIVE = INSTALL / 'RflySimAPIs/4.RflySimModel/3.CustExps/e0_AdvApiExps/5.ParamAPI/3.DynModiParams/MulticopterModel.zip'
CLIENTS = ['base', 'mass', 'inertia', 'motor', 'thrust', 'combined']
BASE = [1.515, .0211, .0219, .0366, .0214, 1.681e-5]
OTHER = [1.4, .029125, .029125, .055225, .05, 1.105e-5]
CONFIG = dict(zip(CLIENTS, [BASE, [OTHER[0], *BASE[1:]], [BASE[0], *OTHER[1:4], *BASE[4:]],
    [*BASE[:4], OTHER[4], BASE[5]], [*BASE[:5], OTHER[5]], OTHER]))
TASKS = ['hover', 'roll', 'pitch', 'yaw', 'mixed', 'no_yaw']
COLUMNS = ['p','q','r','roll_cmd','pitch_cmd','yaw_cmd','collective','time','altitude','true_p','true_q','true_r','roll','pitch','yaw']

def compile_plant():
    archive_hash = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    if archive_hash != 'e0e1cd3b90ac8326a06d565d5670f01307657c7cbffbb0b0ad4c61cec9a9e6d3':
        raise ValueError('RflySim generated model archive differs from experiment version')
    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        with zipfile.ZipFile(ARCHIVE) as z:
            z.extractall(directory)
        src = directory / 'Python/Exp1_MinModelTemp_ert_rtw'
        subprocess.run(['g++','-O2','-std=c++17','-shared','-static','-I'+str(src),
            '-I'+str(directory/'R2017b/simulink/include'), str(src/'Exp1_MinModelTemp.cpp'),
            str(ROOT/'plant.cpp'),'-o',str(OUT/'plant.dll')],check=True)
    dll = ctypes.CDLL(str(OUT/'plant.dll'))
    array = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    dll.flight.argtypes = [array,array,ctypes.c_int,ctypes.c_int,ctypes.c_int,array]
    dll.flight.restype = None
    return dll

def trajectory(task, seed, frames):
    rng = np.random.default_rng(seed)
    t = np.arange(frames)[:,None,None]*.02
    freq = rng.uniform(.22,1.05,(4,3))
    wave = np.sum(np.sin(2*np.pi*t*freq+rng.uniform(-np.pi,np.pi,(4,3)))*[.52,.31,.17],axis=2)
    amps = {'hover':[0,0,0], 'roll':[.25,0,0], 'pitch':[0,.25,0], 'yaw':[0,0,.65],
        'mixed':[.22,.22,.6], 'no_yaw':[.22,.22,0]}[task]
    return np.ascontiguousarray(wave * [*amps,.3])

def main():
    OUT.mkdir(exist_ok=True)
    plant = compile_plant()
    params = ['mass_kg','Jxx','Jyy','Jzz','motor_tau_s','thrust_coefficient']
    pd.DataFrame.from_dict(CONFIG,orient='index',columns=params).rename_axis('client').to_csv(OUT/'clients.csv')
    metadata = {'archive':str(ARCHIVE),'sha256':hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        'source_mass_tau_ct':'CopterSim/external/XML/F450.xml, ModelInfo Param0/11/6',
        'source_variant_inertia':'Firmware/Tools/sitl_gazebo/models/iris/iris.sdf.jinja, base_link',
        'default':'native Exp1_MinModelTemp generated constructor, all other physical settings untouched',
        'columns':COLUMNS, 'gyro_units':'rad/s','domain':'RflySim generated model in software, custom controller'}
    (OUT/'provenance.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    def run(client, references, seed, probe=False):
        rows = np.empty((len(references),15))
        plant.flight(np.array(CONFIG[client]), references, len(references), probe, seed, rows)
        if not np.isfinite(rows).all() or not np.allclose(np.diff(rows[:,7]),.02,atol=1e-9):
            raise ValueError('Invalid telemetry/timebase')
        return rows
    probe = np.zeros((75,4))
    probe[:,3] = .55
    probe[10:20,0] = .014
    probe[25:35,1] = .014
    probe[40:52,2] = .025
    response = {c:run(c,probe,500,True) for c in CLIENTS}
    np.savez_compressed(OUT/'probe.npz',commands=probe,**response)
    pd.DataFrame([{'client':c,'rate_rms_diff':np.mean((s[:,9:12]-response['base'][:,9:12])**2)**.5,
        'altitude_max_diff_m':abs(s[:,8]-response['base'][:,8]).max()} for c,s in response.items()]).to_csv(OUT/'probe.csv',index=False)
    flights, manifest = [], []
    for client_num, client in enumerate(CLIENTS):
        for role, count, offset in [('train',16,10000),('validation',2,30000),('test',4,40000)]:
            for task_num, task in enumerate(TASKS):
                for i in range(count):
                    group = offset+task_num*100+i
                    # Common test missions pair clients, training missions are independent across clients.
                    seed = group + (client_num*100000 if role=='train' else 0)
                    sensor_seed = 700000+client_num*100000+group
                    ref = trajectory(task,seed,350)
                    rows = run(client,ref,sensor_seed)
                    manifest.append([len(flights),client,task,role,i,seed,sensor_seed,group,
                        rows[:,8].min(),abs(rows[:,12:14]).max(),abs(rows[:,:3]-rows[:,9:12]).max()])
                    flights.append(rows)
    manifest = pd.DataFrame(manifest,columns=['id','client','task','split','index','trajectory_seed','sensor_seed','group','min_alt_m','max_tilt_rad','gyro_true_max_diff'])
    manifest.to_csv(OUT/'flights.csv',index=False)
    np.save(OUT/'telemetry.npy',np.array(flights))
    if manifest.min_alt_m.min() < 2 or manifest.max_tilt_rad.max()>1.0:
        raise ValueError('Ground clearance or tilt outside designed flight envelope')
    print(manifest.groupby('split').size(),flush=True)

if __name__ == '__main__':
    main()

