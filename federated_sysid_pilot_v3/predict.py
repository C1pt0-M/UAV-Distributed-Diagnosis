import argparse
import numpy as np
import pandas as pd
from fit import METHODS,design
from native import OUT

def main():
    parser=argparse.ArgumentParser(description='Rebuild one setting of flight-by-flight 100 ms predictions.')
    parser.add_argument('case',type=int)
    parser.add_argument('output',help='Output .npz filename')
    args=parser.parse_args()
    a=pd.read_csv(OUT/'cases.csv').set_index('case').loc[args.case,'target']
    w=np.load(OUT/'coefficients.npy',mmap_mode='r')[args.case]
    ids=np.load(OUT/'heldout_index.npz')[a]
    raw=np.load(OUT/'telemetry.npy',mmap_mode='r')[ids]
    t=np.arange(54,345)
    x,_=design(raw)
    np.savez_compressed(args.output,flight_ids=ids,origin=t,methods=METHODS,observed=raw[:,t+5,:3],
        prediction=x[None]@w[:,None]+raw[:,t,:3][None])

if __name__=='__main__':
    main()

