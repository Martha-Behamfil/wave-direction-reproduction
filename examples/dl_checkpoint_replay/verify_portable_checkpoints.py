"""Replay a fixed held-out forecast from each original deep-learning checkpoint."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

import model_architectures as models
from official_autoformer_model import TxAutoformer
from worker_timesnet_model import TxTimesNet


HERE = Path(__file__).resolve().parent


def open_checkpoint(archive, row):
    for name in row['asset_members']:
        if name in archive.NameToInfo:
            data=archive.read(name)
            if sha256(data).hexdigest()!=row['checkpoint_sha256']:
                raise ValueError(f"Checkpoint checksum mismatch for {row['run_key']}")
            return io.BytesIO(data)
    return None


def spatial_history(history, indices, points):
    patch_ids=indices[points]
    windows=history[np.maximum(patch_ids,0),:,:8].transpose(0,3,1,2,4)
    return np.where(patch_ids[:,None,:,:,None]>=0,windows,np.float32(0))


def replay(row, ckpt, fixture, device, tolerance):
    architecture=row['architecture']
    shape=4*len(row['model_leads']),2*len(row['model_leads'])
    spatial=architecture in {'convlstm','convlstm_spatial'}
    if spatial:
        model=models.TxSpatialConvLSTM(*shape)
    elif architecture=='autoformer' and row['protocol']=='fixed_short':
        model=TxAutoformer(*shape)
    elif architecture=='timesnet' and row['protocol']=='shared_m0_task':
        model=TxTimesNet(*shape)
    else:
        model=models.build_model(architecture,*shape)
    state=torch.load(ckpt,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    model.to(device).eval()
    h,a,tf,base,truth,valid=fixture[row['input_case']]
    points=np.flatnonzero(np.isfinite(h).all(axis=(1,2))&np.isfinite(a).all(axis=1)&np.isfinite(tf).all(axis=1))
    pieces=[]
    with torch.inference_mode():
        for offset in range(0,len(points),row['batch_size']):
            p=points[offset:offset+row['batch_size']]
            history=spatial_history(h,fixture['patch_ids'],p) if spatial else h[p]
            tensors=(torch.as_tensor(x,device=device) for x in (history,a[p],p,tf[p]))
            pieces.append(model(*tensors).double().cpu().numpy())
    raw=np.concatenate(pieces).reshape(len(points),len(row['model_leads']),2)
    if not np.isfinite(raw).all() or not np.any(raw!=0,axis=2).all():
        raise ValueError(f"Invalid directional output for {row['run_key']}")
    direction=np.degrees(np.arctan2(raw[...,0],raw[...,1]))
    if row['target']=='residual_m0':
        direction+=base[points]
    if row['target']=='residual_persistence':
        direction+=fixture['anchor_direction'][points,None]
    checks=[]
    for ref in row['reference_scores']:
        i=row['model_leads'].index(ref['lead_h'])
        use=valid[points,i]
        error=np.abs((direction[use,i]-truth[points[use],i]+180.0)%360.0-180.0)
        difference=abs(float(error.mean())-ref['mean_circular_error_deg'])
        checks.append(dict(lead_h=ref['lead_h'],count=len(error),reference_count=ref['count'],
                           mean_absolute_error_difference_deg=difference,
                           passed=len(error)==ref['count'] and difference<=tolerance))
    return dict(run_key=row['run_key'],passed=all(check['passed'] for check in checks),scores=checks)


def load_fixture(path, cases):
    with np.load(path,allow_pickle=False) as data:
        fixture={name:data[name] for name in ('patch_ids','anchor_direction')}
        fixture.update({case:tuple(data[f'{case}_{field}'] for field in ('hist','aux','target','m0','truth','valid'))
                        for case in cases})
    return fixture


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights-zip',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--only',nargs='+',help='Optional exact run keys')
    p.add_argument('--allow-missing',action='store_true',help='Report partial coverage without treating it as complete')
    p.add_argument('--output',type=Path,default=Path('output/portable_checkpoint_replay.json'))
    a=p.parse_args()
    torch.set_num_threads(4)
    metadata=json.loads((HERE/'reference_scores.json').read_text(encoding='utf-8'))
    rows=[x for x in metadata['runs'] if not a.only or x['run_key'] in a.only]
    if not rows or a.only and {x['run_key'] for x in rows} != set(a.only):
        raise ValueError('No checkpoint, or an unknown checkpoint, was selected.')
    fixture_path=HERE/'frozen_inputs.npz'
    if sha256(fixture_path.read_bytes()).hexdigest()!=metadata['input_sha256']:
        raise ValueError('The frozen input digest does not match.')
    fixture=load_fixture(fixture_path,{row['input_case'] for row in rows})
    results=[]
    missing=[]
    with ZipFile(a.weights_zip) as archive:
        for row in rows:
            checkpoint=open_checkpoint(archive,row)
            if checkpoint is None:
                missing.append(row['run_key'])
                continue
            result=replay(row,checkpoint,fixture,a.device,metadata['tolerance_deg'])
            results.append(result)
            print(f"{row['run_key']} {'PASS' if result['passed'] else 'FAIL'}",flush=True)
    failed=[item['run_key'] for item in results if not item['passed']]
    passed=sum(item['passed'] for item in results)
    summary=dict(issue_idx=metadata['issue_idx'],tolerance_deg=metadata['tolerance_deg'],device=a.device,
                 expected_runs=len(rows),passed_runs=passed,failed=failed,missing=missing,
                 complete=passed==len(rows),checks=results)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(f'{passed}/{len(rows)} checkpoints passed. {len(missing)} absent, {len(failed)} failed.',flush=True)
    return 1 if failed or not results or (missing and not a.allow_missing) else 0


if __name__=='__main__':
    raise SystemExit(main())
