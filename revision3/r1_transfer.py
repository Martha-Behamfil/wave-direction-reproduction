"""Additional R1 numerical comparison between CUDA inference and CPU reference angles.

The first-issue sample contains 563 cells. The transfer metric is the absolute
difference of circular MAEs for each of 1, 3 and 6 h. Report the original
pointwise 0.0001-degree diagnostic alongside it for all seven outputs.
"""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
import torch
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'R1')
parser.add_argument('--strict-points',action='store_true')
args=parser.parse_args()
folder=args.root/'public_delta'
sys.path.insert(0,str(folder))
import model_architectures_r3 as models
if not torch.cuda.is_available():
    raise RuntimeError("This supplemental comparison requires CUDA.")
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
def check_hash(f,digest):
    if hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
        raise ValueError('Digest mismatch: '+f.name)
def difference(a,b):
    return np.abs((a-b+180.)%360.-180.)
ref=json.loads((folder/'reference_r3.json').read_text(encoding='utf-8'))
check_hash(folder/'frozen_inputs_r3.npz',ref['frozen_inputs_sha256'])
fx=np.load(folder/'frozen_inputs_r3.npz',allow_pickle=False)
cpu=np.load(folder/'reference_outputs_r3.npz',allow_pickle=False)
assert list(fx['leads'])==ref['leads']==[1,3,6,12,24,48,72]
assert int(fx['issue_idx'])==210384 and len(fx['hist'])==563
keys=['hist','aux','target']
H,A,T=[torch.as_tensor(np.ascontiguousarray(fx[k]),device='cuda') for k in keys]
idx=torch.arange(563,device='cuda')
anchor=fx['anchor_direction'].astype('f8')
truth=fx['truth'].astype('f8')
rows=[]
for run in ref['runs']:
    key=run['run_id']
    f=args.root/'weights'/key/'best.pt'
    check_hash(f,run['best_pt_sha256'])
    net=models.build_model(run['arch'],28,14)
    net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True)
    assert sum(v.numel() for v in net.parameters())==run['n_params']
    net=net.to('cuda').eval()
    with torch.inference_mode():
        sc=net(H,A,idx,T).double().cpu().numpy()
    pred=(anchor[:,None]+np.degrees(np.arctan2(sc[:,0::2],sc[:,1::2])))%360.
    reference=cpu[key+'__pred_deg'].astype('f8')
    assert pred.shape==reference.shape==(563,7)
    diff=difference(pred,reference)
    if not np.isfinite(diff).all(): raise ValueError(key)
    for j,h in enumerate(ref['leads']):
        row=dict(run=key,h=h,max_angle_difference_deg=float(diff[:,j].max()),
                 above_point_tolerance=int((diff[:,j]>1e-4).sum()))
        if h in (1,3,6):
            assert np.all(fx['valid'][:,j]) and np.isfinite(truth[:,j]).all()
            mae_cpu=float(difference(reference[:,j],truth[:,j]).mean())
            mae_gpu=float(difference(pred[:,j],truth[:,j]).mean())
            row.update(n=563,mae_cpu=mae_cpu,mae_cuda=mae_gpu,absolute_mae_gap_deg=abs(mae_cpu-mae_gpu))
        rows.append(row)
assert len(rows)==84 and len({v['run'] for v in rows})==12
gaps=[t['absolute_mae_gap_deg'] for t in rows if 'absolute_mae_gap_deg' in t]
assert len(gaps)==36
ok=all(t<=1e-5 for t in gaps)
points=all(t['above_point_tolerance']==0 for t in rows)
three_points=all(t['above_point_tolerance']==0 for t in rows if t['h'] in (1,3,6))
summary=dict(three_lead_points_pass=three_points,device=torch.cuda.get_device_name(0),torch=torch.__version__,tf32=False,
             precision='float32 forward, float64 angular decoding',transfer_tolerance_deg=1e-5,
             three_lead_mae_passes=sum(v<=1e-5 for v in gaps),max_mae_gap_deg=max(gaps),
             point_tolerance_deg=1e-4,all_points_pass=points,
             max_point_gap_per_lead={h:max(x['max_angle_difference_deg'] for x in rows if x['h']==h) for h in ref['leads']})
args.out.parent.mkdir(exist_ok=True,parents=True)
args.out.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n',encoding='utf8')
print(json.dumps(summary))
if not ok or not three_points or (args.strict_points and not points): sys.exit(1)

