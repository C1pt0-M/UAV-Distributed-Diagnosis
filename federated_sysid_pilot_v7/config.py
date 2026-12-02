import numpy as np
TRAIN=list("JKLMN")
CAL=[f"C{i}" for i in range(1,5)]
BASE=[f"T{i}" for i in range(1,5)]
DEVELOP=TRAIN+CAL
HOLD=BASE+[t+"_alt" for t in BASE]
TASKS=['hover','roll','pitch','yaw','mixed','no_yaw']
DOSES=[0,5,10,15,20,25,100]
REPS=range(8)
FRACTIONS=dict(J=(0,.2,.1),K=(1,.2,.1),L=(0,.75,.95),M=(1,.75,.95),N=(0,.2,.95),
    C1=(.14,.28,.76),C2=(.85,.81,.22),C3=(.46,.63,.51),C4=(.66,.09,.36),
    T1=(.06,.54,.67),T2=(.91,.22,.41),T3=(.31,.83,.19),T4=(.71,.46,.87))
def parameters(key):
    cm,izz,tau=FRACTIONS[key.split('_')[0]]
    return np.array([1.515,.0211,.0219,.0366*(.055225/.0366)**(izz/3),
        .0214*(.05/.0214)**tau,1.681e-5,1.779e-7*(2.783/1.779)**cm,.12 if key.endswith('_alt') else .15])
CONFIG={k:parameters(k) for k in DEVELOP+HOLD}
