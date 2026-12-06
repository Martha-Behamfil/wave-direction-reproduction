"""Regional 120/168/240h slow11 and season3, following the received legal B2 formulas."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import argparse,hashlib,json,msvcrt,subprocess,sys,time
import numpy as np
from newregion_fit_preprocessing import interpolate

R=Path(__file__).resolve().parents[1]
P=R/'newregion_formal_v1';OUT=P/'slow_selected';OUT.mkdir(exist_ok=True)
AXIS=Path('local_inputs/P023/newregion_axis_v1')
SOURCE=R/'handoff_legal_b2_reproduction_20261104/01_B2_weight_generation/_b2_legal_v1.py'
LEADS=[120,168,240]
LAMS=[.25,.5,2.,10.,50.,200.,1000.,5000.]

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    q=p.with_suffix('.part');q.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)
def save(p,**a):
    q=p.with_suffix('.part')
    with q.open('wb') as f:np.savez(f,**a)
    q.replace(p)

def slow_fields(u,v,doy):
    def trailing(x,w):
        c=np.r_[0.,np.cumsum(x,dtype=np.float64)]
        stop=np.arange(1,len(x)+1);start=np.maximum(0,stop-w)
        return (c[stop]-c[start])/(stop-start)
    u24,v24,u72,v72,u168,v168=(trailing(a,w) for w in (24,72,168) for a in (u,v))
    return np.stack((u24,v24,u72,v72,u168,v168,u24-u168,v24-v168,
                     np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25),np.ones(len(doy))),axis=1)

def predict(f,W,base):
    rot=np.einsum('tf,nfq->tnq',f,W)
    b=np.deg2rad(base)
    return np.rad2deg(np.arctan2(np.sin(b)*rot[:,:,1]+np.cos(b)*rot[:,:,0],
                                np.cos(b)*rot[:,:,1]-np.sin(b)*rot[:,:,0]))%360

def self_check():
    n=400;doy=np.arange(n)/24+1
    u=np.full(n,2.);v=np.full(n,-3.)
    a=slow_fields(u,v,doy)
    np.testing.assert_allclose(a[:,:6],np.tile([2,-3,2,-3,2,-3],(n,1)))
    np.testing.assert_allclose(a[:,6:8],0,atol=1e-12)
    u[300]=99;b=slow_fields(u,v,doy);np.testing.assert_array_equal(a[:300],b[:300])
    weights=np.array([[[np.sin(np.deg2rad(10.)),np.cos(np.deg2rad(10.))]]])
    np.testing.assert_allclose(predict(np.ones((2,1)),weights,np.full((2,1),30.)),40.,atol=1e-10)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--verify',type=Path);args=ap.parse_args()
    if args.verify:
        z=np.load(args.verify,allow_pickle=False);w=np.load(str(z['weights']),allow_pickle=False)['W']
        got=predict(z['features'],w,z['base']);delta=np.abs((got-z['expected']+180)%360-180)
        assert delta.max()<=1e-10
        print(json.dumps(dict(max_prediction_delta_deg=float(delta.max()),pairs=int(delta.size))));return
    self_check()
    lock=(OUT/'training.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    prep=read(P/'preprocessing_complete.json');assert prep['train_months']==60
    state=read(AXIS/'state.json');assert all(f'2024{m:02d}' in state['months'] for m in range(1,13))
    config=dict(version='newregion_B2_slow_v1',source_legal_B2_sha256=sha(SOURCE),training_source_digest=prep['training_source_digest'],
                leads=LEADS,lambda_grid=LAMS,model_features={'slow11':11,'season3':3},
                target='Relative rotation sin(theta-M0), cos(theta-M0); compose predicted rotation with target-time M0.',
                training_labels_end='2023-12-31T23',validation_year=2024,validation_issue_stride_hours=24,
                test_observations_read=False,training_only_M0_sha256=sha(P/'m0_table.npz'),
                numeric_note='Regional means and trailing sums accumulated in float64, matching the shared frozen numerical specification; historical main-region B2 artifacts are unchanged.',
                coefficient_storage='float64, preserving the validation-scored fitted coefficients exactly',
                source_code_sha256=sha(Path(__file__)))
    if (OUT/'config.json').exists():assert read(OUT/'config.json')==config
    else:write(OUT/'config.json',config)
    if (OUT/'training_selection_complete.json').exists():print('ALREADY COMPLETE',flush=True);return
    feat=np.load(AXIS/'feat.npy',mmap_mode='r');year=np.load(AXIS/'year.npy',allow_pickle=False)
    tr_hi=int(np.flatnonzero(year==2024)[0]);val_hi=int(np.flatnonzero(year==2025)[0])
    assert tr_hi==43824 and val_hi==52608
    clock=np.load(AXIS/'axis_clock.npz',allow_pickle=False);doy,hour=clock['doy'][:val_hi].astype(float),clock['hour'][:val_hi].astype(float)
    raw=np.asarray(feat[:val_hi,:,:2],dtype=float);truth=np.rad2deg(np.arctan2(raw[:,:,0],raw[:,:,1]))%360
    um=np.nanmean(np.asarray(feat[:val_hi,:,2],dtype=float),axis=1)
    vm=np.nanmean(np.asarray(feat[:val_hi,:,3],dtype=float),axis=1)
    assert np.isfinite(um).all() and np.isfinite(vm).all()
    f11=slow_fields(um,vm,doy);f3=f11[:,[8,9,10]];m0=np.load(P/'m0_table.npz',allow_pickle=False);meta=np.load(P/'regional_grid_meta.npz',allow_pickle=False)
    db,hb=meta['doy_bins'],meta['hour_bins']
    def base(rows):
        s=interpolate(doy[rows],hour[rows],m0['m0_s_mwd'],db,hb)
        c=interpolate(doy[rows],hour[rows],m0['m0_c_mwd'],db,hb)
        return np.rad2deg(np.arctan2(s,c))%360
    all_results=[]
    for L in LEADS:
        tr=np.arange(168,tr_hi-L);vr=np.arange(tr_hi,val_hi-L,24)
        assert tr[-1]+L<tr_hi<=vr[0] and vr[-1]+L<val_hi
        assert not np.intersect1d(tr+L,vr+L).size
        gt=truth[tr+L];bt=base(tr+L);valid=np.isfinite(gt)
        d=np.deg2rad(np.where(valid,(gt-bt+180)%360-180,0.))
        target=np.stack((np.sin(d),np.cos(d)),2)
        gv=truth[vr+L];bv=base(vr+L);ok=np.isfinite(gv)
        for kind,F in [('slow11',f11),('season3',f3)]:
            X=F[tr];dim=X.shape[1]
            # Weighted per-grid normal matrices preserve missing-target masks.
            if valid.all():
                gram=np.broadcast_to(X.T@X,(gt.shape[1],dim,dim)).copy()
            else:gram=np.einsum('tf,tn,tg->nfg',X,valid.astype(float),X,optimize=True)
            rhs=np.einsum('tf,tnq->nfq',X,np.where(valid[:,:,None],target,0.),optimize=True)
            scores=[];best=None
            for lam in LAMS:
                W=np.linalg.solve(gram+lam*np.eye(dim)[None],rhs)
                assert np.isfinite(W).all()
                pred=predict(F[vr],W,bv);e=np.abs((pred-gv+180)%360-180)
                mae=float(e[ok].sum()/ok.sum());scores.append(dict(ridge_lambda=lam,validation_mae=mae))
                if best is None or mae<best[0]:best=(mae,lam,W)
            mae,lam,W=best;path=OUT/f'L{L}_{kind}_weights.npz'
            save(path,W=W,ridge_lambda=np.array(lam),lead=np.array(L),train_issue=tr,val_issue=vr)
            fx=OUT/f'L{L}_{kind}_fixture.npz'
            save(fx,features=F[vr[:3]],base=bv[:3],expected=predict(F[vr[:3]],W,bv[:3]),weights=np.array(str(path.resolve())))
            check=subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--verify',str(fx.resolve())],capture_output=True,text=True,encoding='utf8',timeout=60)
            assert check.returncode==0,(check.stdout,check.stderr)
            entry=dict(lead=L,features=kind,ridge_lambda=lam,validation_mae=mae,validation_pairs=int(ok.sum()),
                       n_training_issues=len(tr),training_target_last_row=int(tr[-1]+L),validation_target_first_row=int(vr[0]+L),
                       train_validation_target_intersection=0,file=path.name,sha256=sha(path),
                       validation_grid=scores,independent_reload=json.loads(check.stdout.strip()))
            all_results.append(entry);write(OUT/'progress.json',dict(completed=all_results,test_observations_read=False))
            print('TRAINED AND VALIDATED',L,kind,lam,mae,flush=True)
    result=dict(status='regional_long_heads_trained_selected_independently_reloaded',models=all_results,
                test_observations_read=False,training_source_digest=prep['training_source_digest'],
                scope='Regional 120/168/240h stages for the eight-lead external evaluation, not additional main-region baseline runs.')
    write(OUT/'training_selection_complete.json',result)
    print('REGIONAL LONG HEADS COMPLETE',flush=True)

if __name__=='__main__':main()
