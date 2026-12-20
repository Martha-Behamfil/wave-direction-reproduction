"""Apply to training, validation and test; keep source cache read-only."""
import numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent/'full_m0'
COEF=np.load(P/'h10_m0_cols279_302_by_hour.npy',mmap_mode='r')
def overlay(A,t):
    x=np.array(A,copy=True)
    assert x.shape[-1] in (347,358)
    x[...,279:303]=COEF[t]
    return x
def target_degrees(predictor,doy,hour):
    # Use a shallow copy so old predictions remain available for comparison.
    from copy import copy
    model=copy(predictor)
    with np.load(P.parent.parent/'models/scs/m0_table.npz') as z:
        model.M0={k:z[k] for k in ('m0_s_mwd','m0_c_mwd')}
    for start in range(0,len(doy),512):
        yield model.m0_deg(doy[start:start+512],hour[start:start+512])
# Fill ax["M0S"], ax["M0C"] with sin/cos of degrees converted to radians.
# Also pass the new table into every calendar extension and tail self-test.
