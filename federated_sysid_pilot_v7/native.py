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


