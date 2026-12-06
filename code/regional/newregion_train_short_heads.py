"""Regional short-lead heads: original h10 features, train labels <=2023, no test read.

Fits both existing ridge designs; validation selection is a separate stage.
"""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='4'
import argparse
import gc
import hashlib
import json
import msvcrt
import subprocess
import sys
import time
import numpy as np
import torch
from e23_replay import load_feature_pipeline

R=Path(__file__).resolve().parents[1]
AXIS=Path('local_inputs/P021/newregion_axis_v1')
P=R/'newregion_formal_v1'
SOURCE=R/'handoff_e23_20261104/01_original_scripts/e23_ours_full.py'
LEADS=[6,12,24,48,72]
STRIDES={6:1,12:12,24:1,48:1,72:12}
LAMBDAS=[.2,.5,1.,2.,5.,10.,25.,50.,100.,200.]

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    q=p.with_suffix('.part');q.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)
def save(p,**a):
    q=p.with_suffix('.part')
    with q.open('wb') as f:np.savez(f,**a)
    q.replace(p)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--verify-fixture',type=Path)
    args=ap.parse_args()
    if args.verify_fixture:
        z=np.load(args.verify_fixture,allow_pickle=False)
        w=np.load(str(z['weight_file']),allow_pickle=False)['W_A']
        got=np.einsum('pf,pfq->pq',z['features'].astype(float),w[z['point_id']].astype(float))
        diff=float(np.abs(got-z['expected']).max())
        assert diff<=1e-10,diff
        print(json.dumps(dict(fixture_points=len(got),max_abs_diff=diff)),flush=True);return
    O=P/('short_heads_smoke' if args.smoke else 'short_heads');O.mkdir(exist_ok=True)
    lock=(O/'train.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    while not (P/'preprocessing_complete.json').exists():
        write(O/'status.json',dict(stage='waiting_for_training_preprocessing',test_required=False));time.sleep(20)
    prep=read(P/'preprocessing_complete.json')
    assert prep['train_months']==60 and prep['validation_observations_used']==0 and prep['test_observations_used']==0
    config=dict(version='newregion_short_heads_v1',smoke=bool(args.smoke),leads=LEADS,variant='h10',feature_dimension=347,
                feature_source_sha256=sha(SOURCE),training_source_digest=prep['training_source_digest'],
                training_issue_stride_hours={str(k):v for k,v in STRIDES.items()},
                training_label_end='2023-12-31T23',history_context_hours=168,
                continuous_axis=True,half_year_padding_or_common720_cutoff=False,
                target='mwd only',designs=['A_absolute_sincos','B_M0_relative_rotation'],lambda_grid=LAMBDAS,
                validation_rule='Complete 2024 only; aggregate actual valid pair error sums/counts across the whole validation year, per lead.',
                validation_selection_performed=False,test_data_read=False,
                numerical_backend='torch float64 batched normal equations; saved candidates float32',
                source_code_sha256=sha(Path(__file__)))
    if (O/'config.json').exists():assert read(O/'config.json')==config
    else:write(O/'config.json',config)
    if (O/'training_complete.json').exists():print('SHORT HEADS ALREADY TRAINED',flush=True);return
    pipeline=load_feature_pipeline(SOURCE,P/'regional_grid_meta.npz',P,AXIS,variant='h10',substep=1)
    assert pipeline.n==prep['spatial_points'] and pipeline.F_H==347
    feat=np.load(AXIS/'feat.npy',mmap_mode='r');clock=np.load(AXIS/'axis_clock.npz',allow_pickle=False)
    doy,hour=clock['doy'].astype(float),clock['hour'].astype(float)
    year=np.load(AXIS/'year.npy',allow_pickle=False);tr_hi=int(np.flatnonzero(year==2024)[0]);assert tr_hi==43824
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n,F=pipeline.n,347
    checkpoint=O/'training_recovery.npz'
    if checkpoint.exists():
        z=np.load(checkpoint,allow_pickle=False)
        assert str(z['source_digest'])==prep['training_source_digest']
        assert str(z['config_sha256'])==sha(O/'config.json')
        next_row=int(z['next_row']);counts=z['counts'].copy()
        gram=torch.as_tensor(z['gram'].copy(),device=device,dtype=torch.float64)
        rhs=torch.as_tensor(z['rhs'].copy(),device=device,dtype=torch.float64)
    else:
        next_row=168;counts=np.zeros((len(LEADS),n),dtype=np.int64)
        gram=torch.zeros((len(LEADS),n,F,F),device=device,dtype=torch.float64)
        rhs=torch.zeros((len(LEADS),n,F,4),device=device,dtype=torch.float64)
    config_hash=sha(O/'config.json');iteration=0;t0=time.time();last_fixture=None
    hi_limit=min(tr_hi-6,168+512) if args.smoke else tr_hi-6
    for lo in range(next_row,hi_limit,256):
        hi=min(lo+256,hi_limit);times=np.arange(lo,hi);start=lo-168
        a=np.asarray(feat[start:hi],dtype=np.float32)
        rec=dict(doy=doy[start:hi],hour=hour[start:hi],u=a[:,:,2],v=a[:,:,3],true={})
        for v,j in zip(('mwd','mdww','mdts'),(0,4,6)):
            rec['true'][v]=(np.rad2deg(np.arctan2(a[:,:,j],a[:,:,j+1]))%360).astype(np.float32)
        built=pipeline.build_feats(rec,0)[168:]
        assert built.shape==(hi-lo,n,F)
        finite_input=np.isfinite(built).all(2)
        x=torch.as_tensor(np.where(np.isfinite(built),built,0).transpose(1,0,2).copy(),device=device,dtype=torch.float64)
        for k,L in enumerate(LEADS):
            ids=np.flatnonzero((times+L<tr_hi)&(times%STRIDES[L]==0))
            if not len(ids):continue
            t=times[ids];target=np.asarray(feat[t+L,:,:2],dtype=float)
            valid=finite_input[ids]&np.isfinite(target).all(2)&(np.hypot(target[:,:,0],target[:,:,1])>0)
            angle=np.arctan2(np.where(valid,target[:,:,0],0),np.where(valid,target[:,:,1],1))
            bs=pipeline.base_full(doy[t+L],hour[t+L],'mwd').astype(float)
            base=np.arctan2(bs[:,:,0],bs[:,:,1])
            relative=np.arctan2(np.sin(angle-base),np.cos(angle-base))
            y=np.stack((np.sin(angle),np.cos(angle),np.sin(relative),np.cos(relative)),2)
            w=torch.as_tensor(valid.T.copy(),device=device,dtype=torch.float64)
            xx=x.index_select(1,torch.as_tensor(ids,device=device))*w[:,:,None]
            yy=torch.as_tensor(y.transpose(1,0,2).copy(),device=device,dtype=torch.float64)*w[:,:,None]
            gram[k]+=xx.transpose(1,2)@xx;rhs[k]+=xx.transpose(1,2)@yy
            counts[k]+=valid.sum(0)
            del xx,yy,w
        last_fixture=(built[-1].copy(),hi-1)
        iteration+=1
        if iteration%16==0 or hi==hi_limit:
            assert torch.isfinite(gram).all() and torch.isfinite(rhs).all()
            save(checkpoint,gram=gram.cpu().numpy(),rhs=rhs.cpu().numpy(),counts=counts,next_row=np.array(hi),
                 source_digest=np.array(prep['training_source_digest']),config_sha256=np.array(config_hash))
        write(O/'status.json',dict(stage='training_normal_equations',next_issue_row=hi,last_training_target_allowed=tr_hi-1,
                                  total_issue_end=hi_limit,elapsed_seconds=time.time()-t0,device=str(device),test_data_read=False))
        print('SHORT HEAD TRAIN',hi,hi_limit,round(time.time()-t0,1),flush=True)
        del x,a,built,rec;gc.collect()
    assert (counts>0).all()
    candidates=[];identity=torch.eye(F,device=device,dtype=torch.float64)[None]
    grid=[1.] if args.smoke else LAMBDAS
    for k,L in enumerate(LEADS):
        for lam in grid:
            coeff=torch.linalg.solve(gram[k]+lam*identity,rhs[k])
            assert torch.isfinite(coeff).all()
            weights=coeff.cpu().numpy().astype(np.float32)
            name=f'L{L}_lambda{str(lam).replace(".","p")}.npz'
            save(O/name,W_A=weights[:,:,:2],W_B=weights[:,:,2:],training_counts=counts[k],lead=np.array(L),ridge_lambda=np.array(lam))
            candidates.append(dict(lead=L,ridge_lambda=lam,file=name,sha256=sha(O/name)))
            print('TRAINED CANDIDATE',L,lam,flush=True)
    chosen=next(x for x in candidates if x['lead']==6 and x['ridge_lambda']==1.)
    weights=np.load(O/chosen['file'],allow_pickle=False)['W_A'];ff,last=last_fixture
    ids=np.arange(min(n,8));inputs=ff[ids]
    expected=np.einsum('pf,pfq->pq',inputs.astype(float),weights[ids].astype(float))
    save(O/'reload_fixture.npz',features=inputs,point_id=ids,issue_row=np.array(last),weight_file=np.array(str((O/chosen['file']).resolve())),expected=expected)
    probe=subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--verify-fixture',str((O/'reload_fixture.npz').resolve())],capture_output=True,text=True,encoding='utf-8',timeout=120)
    assert probe.returncode==0,(probe.stdout,probe.stderr)
    verification=json.loads(probe.stdout.strip())
    result=dict(status='training_candidate_models_fitted_independent_reload_verified',smoke=bool(args.smoke),
                candidates=candidates,model_selection_performed=False,test_data_read=False,training_labels_end='2023-12-31T23',
                training_source_digest=prep['training_source_digest'],reload=verification,elapsed_seconds=time.time()-t0)
    write(O/'training_complete.json',result);write(O/'status.json',result)
    print('SHORT HEAD TRAINING COMPLETE',len(candidates),flush=True)

if __name__=='__main__':main()
