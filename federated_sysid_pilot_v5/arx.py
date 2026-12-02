import numpy as np
P=np.diag([0., *[1.]*35])
RIDGE,OFFSET,AUX=.0001,.03,.25

def design(raw):
    t=np.arange(54,raw.shape[1]-5)
    lag=t[:,None]-np.arange(5)
    gyro=raw[:,lag,:3].reshape(len(raw),len(t),15)
    ctrl=(raw[:,lag,3:7]-[0,0,0,.55])/[.05,.05,.05,.2]
    x=np.concatenate([np.ones((*gyro.shape[:2],1)),gyro,ctrl.reshape(len(raw),len(t),20)],axis=2)
    return x,raw[:,t+5,:3]-raw[:,t,:3]


