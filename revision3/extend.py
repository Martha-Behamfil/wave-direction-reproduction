import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fit_long as p
import numpy as np
L=168
tr_end=p.cfg['training_end_exclusive']['scs'];v=p.cfg['validation_end_exclusive']['scs']
a,f,b=p.inputs('scs',True)
tr=np.arange(168,tr_end-L);val=np.arange(tr_end,v-L,24)
assert len(a)==v and tr[-1]+L<tr_end<=val[0] and val[-1]+L<v
n=a.shape[1];assert n==563
G=f[tr].T@f[tr];H=np.zeros((11,2*n))
for start in range(0,len(tr),2048):
 r=tr[start:start+2048];d=np.deg2rad(p.direction(a,r[0]+L,r[-1]+L+1,False)-b[r+L])
 H+=f[r].T@np.stack([np.sin(d),np.cos(d)],axis=-1).reshape(len(r),-1)
y=p.direction(a,tr_end,v,False)[val+L-tr_end];m=b[val+L].astype(float)
res=[]
for lam in (5000,50000,100000,200000,500000,1000000,2000000,5000000,10000000):
 W=np.linalg.solve(G+np.eye(11)*lam,H)
 pred=(f[val]@W).reshape(len(val),n,2)
 x=(np.degrees(np.arctan2(pred[:,:,0],pred[:,:,1]))+m)%360
 score=float(p.err(x,y).mean())
 print(lam,score,flush=True)
 res.append(dict(lead_h=L,penalty=lam,validation_mae=score,n=len(val)*n,last_train_target=tr[-1]+L,last_val_target=val[-1]+L))
assert abs(res[0]['validation_mae']-27.13266391)<1e-6 and abs(res[1]['validation_mae']-27.12130919)<1e-6
p.writecsv(p.out/'scs168_validation_only.csv',res)
