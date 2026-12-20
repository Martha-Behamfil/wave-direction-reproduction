from pathlib import Path
import sys, numpy as np, torch,json,csv
device=sys.argv[1] if len(sys.argv)>1 else 'cpu'
assert device in ('cpu','cuda')
ar=Path(__file__).resolve().parent/'R1'
p=ar/'public_delta'
sys.path.insert(0,str(p))
import model_architectures_r3 as m
x=np.load(p/'frozen_inputs_r3.npz')
y=np.load(p/'reference_outputs_r3.npz')
rows=[]
for run in json.loads((p/'reference_r3.json').read_text())['runs']:
 key=run['run_id']
 net=m.build_model(run['arch'],28,14)
 net.load_state_dict(torch.load(ar/f'weights/{key}/best.pt',map_location='cpu',weights_only=True),strict=True)
 net.to(device).eval()
 with torch.inference_mode():
  z=net(torch.tensor(x['hist'],device=device),torch.tensor(x['aux'],device=device),torch.arange(563,device=device),torch.tensor(x['target'],device=device)).double().cpu().numpy()
 a=x['anchor_direction'][:,None]+np.degrees(np.arctan2(z[:,::2],z[:,1::2]))
 d=abs((a-y[key+'__pred_deg']+180)%360-180)
 assert np.isfinite(d).all()
 f=np.load(ar/f'per_issue/{key}.npz')
 print(key,d.max(0))
 for j,L in enumerate(x['leads']):
  row=dict(key=key,L=L,maxdiff=d[:,j].max(),n_over=int((d[:,j]>1e-4).sum()),mae_delta='')
  if j<3:
   assert x['valid'][:,j].all() and f[f'L{L}_issue_idx'][0]==x['issue_idx']
   row['mae_delta']=abs(np.mean(abs((a[:,j]-x['truth'][:,j]+180)%360-180))-f[f'L{L}_error_total'][0]/563)
  rows.append(row)
target=Path(sys.argv[2]) if len(sys.argv)>2 else ar.parent.parent/'output'
target.mkdir(parents=True,exist_ok=True)
with (target/f'r1_{device}_detail.csv').open('w',newline='') as fp:
 w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(max(r['mae_delta'] for r in rows if r['mae_delta']!=''))

assert len(rows)==84 and all(z['maxdiff']<=1e-4 for z in rows if z['L'] in [1,3,6])

