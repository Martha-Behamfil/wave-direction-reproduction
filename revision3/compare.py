"""Reconcile independently regenerated results with the versioned reference."""
from pathlib import Path
import csv,math,os
p=Path(__file__).resolve().parent
def rows(f):return list(csv.DictReader(f.open(encoding="utf-8-sig")))
for file in ['scs_validation_curve','west_validation_curve','scs168_validation_only','scs_long','west_long','buoy_long','replayed_statistics','sensitivity_paired','table10_all','calendar_block_details','block_diagnostic','buoy540_decomposition']:
 a=rows(Path(os.environ.get('WAVE_OUTPUT',p.parent/'output'))/'revision3/long'/(file+'.csv'));b=rows(p/'reference'/(file+'.csv'))
 assert len(a)==len(b)>0
 worst=0
 for i,(x,y) in enumerate(zip(a,b)):
  assert x.keys()==y.keys()
  for k in x:
   if x[k]==y[k]:continue
   delta=abs(float(x[k])-float(y[k]))
   assert delta<=1e-8,(file,i,k,x[k],y[k])
   worst=max(worst,delta)
 print('PASS',file,len(a),worst)


