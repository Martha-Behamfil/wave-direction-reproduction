"""Aggregate the complete 2024 validation year for regional ridge selection."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import gc,hashlib,json,msvcrt,time
import numpy as np
import torch
from e23_replay import load_feature_pipeline

R=Path(__file__).resolve().parents[1]
P=R/'newregion_formal_v1';TRAIN=P/'short_heads_1_3';OUT=P/'short_selected_1_3';OUT.mkdir(exist_ok=True)
AXIS=Path('local_inputs/P024/newregion_axis_v1')
SOURCE=R/'handoff_e23_20261104/01_original_scripts/e23_ours_full.py'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    q=p.with_suffix('.part');q.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)
def save(p,**a):
    q=p.with_suffix('.part')
    with q.open('wb') as f:np.savez(f,**a)
    q.replace(p)

def main():
    lock=(OUT/'selection.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    while not (TRAIN/'training_complete.json').exists():time.sleep(20)
    while True:
        state=read(AXIS/'state.json');missing=[f'2024{m:02d}' for m in range(1,13) if f'2024{m:02d}' not in state['months']]
        if not missing:break
        write(OUT/'status.json',dict(stage='waiting_for_complete_validation',missing=missing));time.sleep(30)
    cfg=read(TRAIN/'config.json');trained=read(TRAIN/'training_complete.json')
    assert not trained['smoke'] and not trained['test_data_read']
    leads=cfg['leads'];lambdas=cfg['lambda_grid'];n=len(np.load(P/'regional_grid_meta.npz',allow_pickle=False)['wind_clim'][0,0])
    candidate={(x['lead'],x['ridge_lambda']):x for x in trained['candidates']}
    coeff=[]
    for L in leads:
        row=[]
        for lam in lambdas:
            rec=candidate[(L,lam)];f=TRAIN/rec['file'];assert sha(f)==rec['sha256']
            z=np.load(f,allow_pickle=False);row.append(np.concatenate((z['W_A'],z['W_B']),axis=2))
        coeff.append(row)
    coeff=np.asarray(coeff)
    assert coeff.shape==(len(leads),len(lambdas),n,271,4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    w=torch.as_tensor(coeff.transpose(2,3,0,1,4).reshape(n,271,-1).copy(),device=device,dtype=torch.float64)
    pipe=load_feature_pipeline(SOURCE,P/'regional_grid_meta.npz',P,AXIS,variant='h9',substep=1)
    feat=np.load(AXIS/'feat.npy',mmap_mode='r');clock=np.load(AXIS/'axis_clock.npz',allow_pickle=False)
    doy,hour=clock['doy'].astype(float),clock['hour'].astype(float)
    year=np.load(AXIS/'year.npy',allow_pickle=False);vlo=int(np.flatnonzero(year==2024)[0]);vhi=int(np.flatnonzero(year==2025)[0])
    assert vlo==43824 and vhi==52608
    config=dict(version='regional_2024_whole_year_selection_1_3_v2',training_source_digest=trained['training_source_digest'],
                training_result_sha256=sha(TRAIN/'training_complete.json'),source_code_sha256=sha(Path(__file__)),
                validation_month_sources={f'2024{m:02d}':state['months'][f'2024{m:02d}'] for m in range(1,13)},
                label_rows=[vlo,vhi-1],issue_step_hours=1,leads=leads,lambda_grid=lambdas,
                criterion='Aggregate valid pair circular error sum divided by valid pair count across all 2024, separate actual target endpoint per lead.',
                tie_rule='Design A before B, then ascending lambda',test_observations_read=False,
                no_refit_on_validation=True,known_calendar_conditions_may_cross_year=True)
    if (OUT/'config.json').exists():assert read(OUT/'config.json')==config
    else:write(OUT/'config.json',config)
    if (OUT/'selection_complete.json').exists():print('SELECTION ALREADY COMPLETE',flush=True);return
    digest=sha(OUT/'config.json');recfile=OUT/'recovery.npz'
    if recfile.exists():
        z=np.load(recfile,allow_pickle=False);assert str(z['config_sha256'])==digest
        total=z['error_sum'].copy();counts=z['counts'].copy();start_row=int(z['next_row'])
    else:
        total=np.zeros((len(leads),len(lambdas),2));counts=np.zeros(len(leads),dtype=np.int64);start_row=vlo
    t0=time.time();iteration=0
    for lo in range(start_row,vhi-min(leads),256):
        hi=min(lo+256,vhi-min(leads));times=np.arange(lo,hi);start=lo-168
        a=np.asarray(feat[start:hi],dtype=np.float32)
        rec=dict(doy=doy[start:hi],hour=hour[start:hi],u=a[:,:,2],v=a[:,:,3],true={})
        for v,j in zip(('mwd','mdww','mdts'),(0,4,6)):
            rec['true'][v]=(np.rad2deg(np.arctan2(a[:,:,j],a[:,:,j+1]))%360).astype(np.float32)
        F=pipe.build_feats(rec,0)[168:];valid_input=np.isfinite(F).all(2)
        x=torch.as_tensor(np.where(np.isfinite(F),F,0).transpose(1,0,2).copy(),device=device,dtype=torch.float64)
        values=(x@w).reshape(n,len(times),len(leads),len(lambdas),4).permute(2,3,1,0,4)
        assert torch.isfinite(values).all()
        for k,L in enumerate(leads):
            ids=np.flatnonzero(times+L<vhi)
            if not len(ids):continue
            t=times[ids];target=np.asarray(feat[t+L,:,:2],dtype=float)
            valid=valid_input[ids]&np.isfinite(target).all(2)&(np.hypot(target[:,:,0],target[:,:,1])>0)
            truth=np.arctan2(np.where(valid,target[:,:,0],0),np.where(valid,target[:,:,1],1))
            truth=torch.as_tensor(truth,device=device);mask=torch.as_tensor(valid,device=device)
            z=values[k,:,ids,:,:]
            absolute=torch.atan2(z[:,:,:,0],z[:,:,:,1])
            rel=torch.atan2(z[:,:,:,2],z[:,:,:,3])
            base=pipe.base_full(doy[t+L],hour[t+L],'mwd').astype(float)
            base=torch.as_tensor(np.arctan2(base[:,:,0],base[:,:,1]),device=device)
            rotated=torch.where((z[:,:,:,2]**2+z[:,:,:,3]**2)>0,rel+base[None],torch.zeros_like(rel))
            for d,pred in enumerate((absolute,rotated)):
                error=torch.abs(torch.atan2(torch.sin(pred-truth[None]),torch.cos(pred-truth[None])))*(180/np.pi)
                total[k,:,d]+=torch.where(mask[None],error,torch.zeros_like(error)).sum((1,2)).cpu().numpy()
            counts[k]+=int(valid.sum())
        iteration+=1
        if iteration%8==0 or hi==vhi-min(leads):
            save(recfile,error_sum=total,counts=counts,next_row=np.array(hi),config_sha256=np.array(digest))
        write(OUT/'status.json',dict(stage='validation_only_selection',next_issue_row=hi,end_issue_row_exclusive=vhi-min(leads),
                                     elapsed_seconds=time.time()-t0,test_observations_read=False))
        print('VALIDATION',hi,vhi-min(leads),round(time.time()-t0,1),flush=True)
        del a,rec,F,x,values;gc.collect()
    assert (counts>0).all()
    mean=total/counts[:,None,None];selected=[]
    for k,L in enumerate(leads):
        best=int(np.argmin(mean[k].T.reshape(-1)));d,j=divmod(best,len(lambdas));lam=lambdas[j]
        source=TRAIN/candidate[(L,lam)]['file'];z=np.load(source,allow_pickle=False)
        output=OUT/f'L{L}_selected.npz';design='AB'[d]
        save(output,W=z['W_'+design],design=np.array(design),lead=np.array(L),ridge_lambda=np.array(lam),
             training_counts=z['training_counts'],validation_count=np.array(counts[k]),validation_mae=np.array(mean[k,j,d]))
        selected.append(dict(lead=L,design=design,ridge_lambda=lam,validation_mae=float(mean[k,j,d]),
                             validation_count=int(counts[k]),file=output.name,sha256=sha(output),training_candidate_sha256=sha(source)))
        print('SELECTED',L,design,lam,float(mean[k,j,d]),flush=True)
    save(OUT/'validation_scores.npz',error_sum=total,counts=counts,mean_error=mean,leads=np.array(leads),lambdas=np.array(lambdas))
    result=dict(status='regional_linear_heads_selected_on_complete_2024',selected=selected,
                no_refit_on_validation=True,test_observations_read=False,selection_config_sha256=digest,
                elapsed_seconds=time.time()-t0,scope='Linear-head stage only; clean 6h residual head and long-lead slow correction remain separate stages.')
    write(OUT/'selection_complete.json',result);write(OUT/'status.json',result)
    print('SELECTION COMPLETE',flush=True)

if __name__=='__main__':main()
