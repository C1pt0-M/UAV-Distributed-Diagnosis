import numpy as np
DEVELOP=list('JKLMN')
HOLD=list('DEFGH')
TASKS=['hover','roll','pitch','yaw','mixed','no_yaw']
DOSES=[0,5,10,15,20,25,100]
REPS=range(8)
# Fractions on log scales in order Cm, Izz, tau.
FRACTIONS=dict(J=(0,.2,.1),K=(1,.2,.1),L=(0,.75,.95),M=(1,.75,.95),N=(0,.2,.95),
    D=(.1,.1,.25),E=(.9,.1,.25),F=(.1,.9,.8),G=(.9,.9,.8),H=(.1,.1,.8))
def parameters(f):
    cm=1.779e-7*(2.783/1.779)**f[0]
    izz=.0366*(.055225/.0366)**(f[1]/3)
    tau=.0214*(.05/.0214)**f[2]
    return np.array([1.515,.0211,.0219,izz,tau,1.681e-5,cm])
CONFIG={k:parameters(v) for k,v in FRACTIONS.items()}

