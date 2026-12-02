import struct
import json
import numpy as np
TRI=np.triu_indices(36)
def packet(x,y):
    data = np.r_[(x.T@x)[TRI], (x.T@y).ravel()].astype('<f8')
    return struct.pack('<Q',len(y)) + data.tobytes()

def unpack(blob):
    values = np.frombuffer(blob,dtype='<f8',offset=8)
    g = np.zeros((36,36))
    g[TRI] = values[:len(TRI[0])]
    g[TRI[::-1]] = g[TRI]
    return struct.unpack_from('<Q',blob)[0], g, values[len(TRI[0]):].reshape(36,3)

def coverage(u):
    cov = np.cov(u.T)
    eig = np.linalg.eigvalsh(cov)
    fraction = eig / eig.sum()
    return dict(cov=json.dumps(cov.tolist()), spectrum=json.dumps(eig.tolist()),lambda_min=eig[0],
        condition=eig[-1]/eig[0],effective_rank=np.exp(-np.sum(fraction*np.log(fraction))),yaw_variance=cov[2,2])


