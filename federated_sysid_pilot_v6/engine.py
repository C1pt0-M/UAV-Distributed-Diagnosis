import hashlib
import json
import ctypes
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from native import OUT,ARCHIVE,COLUMNS,compile_plant,trajectory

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


from config import CONFIG
