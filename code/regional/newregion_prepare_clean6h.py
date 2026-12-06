"""Prepare the same clean 351-column residual-head protocol for the new region."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import gc,hashlib,json,msvcrt,time
import numpy as np
from e23_replay import load_feature_pipeline

R=Path(__file__).resolve().parents[1];P=R/'newregion_formal_v1';OUT=P/'clean6h';OUT.mkdir(exist_ok=True)
AXIS=Path('local_inputs/P025/newregion_axis_v1')
SOURCE=R/'handoff_e23_20261104/01_original_scripts/e23_ours_full.py'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    q=p.with_suffix('.part');q.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)

def main():
    lock=(OUT/'prepare.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    selected=read(P/'short_selected/selection_complete.json')
    entry=next(x for x in selected['selected'] if x['lead']==6)
    head=P/'short_selected'/entry['file'];assert sha(head)==entry['sha256']
    weights=np.load(head,allow_pickle=False)['W'];n=weights.shape[0]
    assert entry['design']=='A','The extracted residual-head material must explicitly support the selected design.'
    feat=np.load(AXIS/'feat.npy',mmap_mode='r');year=np.load(AXIS/'year.npy',allow_pickle=False)
    clock=np.load(AXIS/'axis_clock.npz',allow_pickle=False);doy,hour=clock['doy'].astype(float),clock['hour'].astype(float)
    meta=np.load(P/'regional_grid_meta.npz',allow_pickle=False);jj,ii=np.where(meta['ocean'])
    lat=((meta['lat'][jj]-10)/10).astype(np.float32);lon=((meta['lon'][ii]-100)/20).astype(np.float32)
    assert len(jj)==n
    tr_hi=int(np.flatnonzero(year==2024)[0]);val_hi=int(np.flatnonzero(year==2025)[0])
    spec=dict(version='regional_clean_6h_material_v1',features=351,feature_columns=['h10 columns0..346','linear sin','linear cos','normalized latitude','normalized longitude'],
              train_years=list(range(2019,2024)),train_issue_rows_per_year=64,validation_year=2024,validation_issue_rows=256,
              spatial_points=n,train_rng_seed=4326,validation_rng_seed=4327,train_target_end_row=tr_hi-1,validation_target_end_row=val_hi-1,
              linear_head_sha256=sha(head),linear_design=entry['design'],feature_source_sha256=sha(SOURCE),test_data_read=False,
              coordinates='Original deterministic encoding: (latitude-10)/10 and (longitude-100)/20; fit the new head on regional values, never reuse main-region GBM weights.',
              source_code_sha256=sha(Path(__file__)))
    if (OUT/'data_spec.json').exists():assert read(OUT/'data_spec.json')==spec
    else:write(OUT/'data_spec.json',spec)
    pipe=load_feature_pipeline(SOURCE,P/'regional_grid_meta.npz',P,AXIS,variant='h10',substep=1)
    def choose(y,size,rng):
        rows=np.flatnonzero(year==y);eligible=rows[(rows>=168)&(rows+6<=rows[-1])]
        return np.sort(rng.choice(eligible,min(size,len(eligible)),replace=False))
    rng=np.random.default_rng(4326);tr=np.concatenate([choose(y,64,rng) for y in range(2019,2024)])
    va=choose(2024,256,np.random.default_rng(4327))
    assert (tr+6<tr_hi).all() and (va>=tr_hi).all() and (va+6<val_hi).all()
    assert not np.intersect1d(tr+6,va+6).size
    for group,issues in [('train',tr),('validation',va)]:
        complete=OUT/f'{group}_complete.json'
        if complete.exists():continue
        count=len(issues)*n;temp=OUT/f'{group}_X351.part.npy'
        X=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float32,shape=(count,351))
        truth=np.empty(count,np.float32);linear=np.empty(count,np.float32);valid=np.zeros(count,bool)
        done=0;t0=time.time()
        while done<len(issues):
            stop=done+1
            while stop<len(issues) and issues[stop]-issues[done]<=256:stop+=1
            rows=issues[done:stop];lo=int(rows[0])-168;hi=int(rows[-1])+1
            a=np.asarray(feat[lo:hi],dtype=np.float32)
            rec=dict(doy=doy[lo:hi],hour=hour[lo:hi],u=a[:,:,2],v=a[:,:,3],true={})
            for v,j in zip(('mwd','mdww','mdts'),(0,4,6)):
                rec['true'][v]=(np.rad2deg(np.arctan2(a[:,:,j],a[:,:,j+1]))%360).astype(np.float32)
            F=pipe.build_feats(rec,0)[rows-lo]
            sc=np.einsum('tnf,nfq->tnq',F.astype(float),weights.astype(float),optimize=True)
            degree=(np.rad2deg(np.arctan2(sc[:,:,0],sc[:,:,1]))%360).astype(np.float32)
            raw=np.asarray(feat[rows+6,:,:2],dtype=float)
            true=(np.rad2deg(np.arctan2(raw[:,:,0],raw[:,:,1]))%360).astype(np.float32)
            good=np.isfinite(F).all(2)&np.isfinite(raw).all(2)&(np.square(raw).sum(2)>1e-12)&np.isfinite(degree)
            assert good.all(),'Preserve keys and add an explicit missing-data protocol if a regional input is invalid.'
            pos=slice(done*n,stop*n)
            X[pos,:347]=F.reshape(-1,347)
            extra=np.stack((np.sin(np.deg2rad(degree)),np.cos(np.deg2rad(degree)),
                            np.broadcast_to(lat,degree.shape),np.broadcast_to(lon,degree.shape)),axis=2)
            X[pos,347:]=extra.reshape(-1,4);truth[pos]=true.reshape(-1);linear[pos]=degree.reshape(-1);valid[pos]=good.reshape(-1)
            done=stop
            write(OUT/'data_state.json',dict(stage='preparing_train_validation_only',group=group,issues_done=done,issues_total=len(issues),test_labels_used=False))
            print('CLEAN HEAD INPUTS',group,done,len(issues),round(time.time()-t0,1),flush=True)
            del a,rec,F,sc,raw,extra;gc.collect()
        X.flush();del X;temp.replace(OUT/f'{group}_X351.npy')
        np.savez_compressed(OUT/f'{group}_keys_labels.npz',issue_idx=np.repeat(issues,n),grid_id=np.tile(np.arange(n),len(issues)),
                            target_idx=np.repeat(issues+6,n),truth_deg=truth,linear_prediction_deg=linear,valid=valid)
        write(complete,dict(status='verified',rows=count,issues=len(issues),spatial_points=n,
                            target_min=int(issues.min()+6),target_max=int(issues.max()+6),train_validation_target_intersection=0,
                            test_labels_used=False,X_columns=351,data_spec_sha256=sha(OUT/'data_spec.json')))
    write(OUT/'data_state.json',dict(status='legal_train_validation_inputs_ready',test_labels_used=False,model_fitted=False))
    print('REGIONAL CLEAN INPUTS COMPLETE',flush=True)

if __name__=='__main__':main()
