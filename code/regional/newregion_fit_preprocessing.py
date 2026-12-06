"""Fit regional preprocessing on 2019-2023 only, as soon as all 60 months are verified.

No validation or test observations are accessed. Recovery commits are atomic.
"""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '4'
import hashlib
import json
import msvcrt
import time
import numpy as np

R = Path(__file__).resolve().parents[1]
AXIS = Path('local_inputs/P020/newregion_axis_v1')
OUT = R / 'newregion_formal_v1'
OUT.mkdir(exist_ok=True)
MONTHS = [f'{y}{m:02d}' for y in range(2019, 2024) for m in range(1, 13)]
VARS = ('mwd', 'mdww', 'mdts')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def write(p, d):
    q = p.with_suffix('.part')
    q.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding='utf-8')
    q.replace(p)


def save_npz(p, **arrays):
    q = p.with_suffix('.part')
    with q.open('wb') as f:
        np.savez(f, **arrays)
    q.replace(p)


def gaussian(doy, hour, db, hb, sd, sh):
    d = (doy[:, None] - db[None, :] + 182.625) % 365.25 - 182.625
    h = (hour[:, None] - hb[None, :] + 12) % 24 - 12
    return (np.exp(-.5*(d/sd)**2)[:, :, None] * np.exp(-.5*(h/sh)**2)[:, None, :]).reshape(len(doy), -1)


def interpolate(doy, hour, table, db, hb):
    di = np.clip(np.searchsorted(db, doy), 1, len(db)-1)
    hi = np.clip(np.searchsorted(hb, hour), 1, len(hb)-1)
    fd = np.clip((doy-db[di-1])/(db[di]-db[di-1]), 0, 1)
    fh = np.clip((hour-hb[hi-1])/(hb[hi]-hb[hi-1]), 0, 1)
    tail = (None,) * (table.ndim-2)
    expand = lambda x:x[(slice(None),)+tail]
    return (expand((1-fd)*(1-fh))*table[di-1, hi-1]
            + expand((1-fd)*fh)*table[di-1, hi]
            + expand(fd*(1-fh))*table[di, hi-1]
            + expand(fd*fh)*table[di, hi])


def main():
    lock = (OUT/'preprocessing.lock').open('a+b')
    lock.write(b'0'); lock.flush(); lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    while True:
        state = read(AXIS/'state.json')
        missing = [m for m in MONTHS if m not in state['months']]
        if not missing:
            break
        write(OUT/'status.json', dict(stage='waiting_for_training_months', missing=missing,
                                      required=60, verified=60-len(missing), test_download_required=False))
        print('WAIT TRAINING MONTHS', missing, flush=True)
        time.sleep(30)
    sources = {m:state['months'][m] for m in MONTHS}
    source_digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    if (OUT/'preprocessing_complete.json').exists():
        assert read(OUT/'preprocessing_complete.json')['training_source_digest'] == source_digest
        print('PREPROCESSING ALREADY VERIFIED', flush=True)
        return
    feat = np.load(AXIS/'feat.npy', mmap_mode='r')
    clock = np.load(AXIS/'axis_clock.npz', allow_pickle=False)
    doy, hour = clock['doy'].astype(float), clock['hour'].astype(float)
    year = np.load(AXIS/'year.npy', allow_pickle=False)
    tr_hi = int(np.flatnonzero(year == 2024)[0])
    assert tr_hi == 43824
    grid = np.load(AXIS/'grid.npz', allow_pickle=False)
    n = feat.shape[1]
    db = np.linspace(365.25/146, 365.25-365.25/146, 73)
    hb = np.linspace(1, 23, 12)
    bins = len(db)*len(hb)
    policy = dict(version='newregion_preprocessing_v1', training_years=[2019,2023],
                  training_source_digest=source_digest, training_sources=sources,
                  data_origin='2019-01-01T00', training_target_last='2023-12-31T23',
                  test_or_validation_data_read=False, m0_gaussian_sigmas=[10,3],
                  wind_gaussian_sigmas=[15,4], spatial_PCA_modes_per_field=4,
                  m0_semantics='Weighted circular sums then unit-normalize each bin before bilinear interpolation, following e53.',
                  missing_direction_PCA='Match e74: missing direction contributes zero rotated angle (sin=0,cos=1); never substitute missing prediction targets.',
                  source_code_sha256=sha(Path(__file__)))
    write(OUT/'frozen_preprocessing_spec.json', policy)
    recovery = OUT/'climatology_recovery.npz'
    if recovery.exists():
        z = np.load(recovery, allow_pickle=False)
        assert str(z['source_digest']) == source_digest
        sums, count, norm_s, norm_q, norm_n = (z[k].copy() for k in ('sums','count','norm_s','norm_q','norm_n'))
        done = set(z['done_months'].tolist())
    else:
        sums = np.zeros((bins,n,8)); count = np.zeros((bins,n,5))
        norm_s = np.zeros(8); norm_q = np.zeros(8); norm_n = np.zeros(8, dtype=np.int64); done = set()
    for m in MONTHS:
        if m in done:
            continue
        lo, hi = sources[m]['rows']; hi += 1
        assert 0 <= lo < hi <= tr_hi and np.all((year[lo:hi]>=2019)&(year[lo:hi]<=2023))
        a = np.asarray(feat[lo:hi], dtype=np.float64)
        gm = gaussian(doy[lo:hi], hour[lo:hi], db, hb, 10, 3)
        gw = gaussian(doy[lo:hi], hour[lo:hi], db, hb, 15, 4)
        for j, offset in enumerate((0,4,6)):
            valid = np.isfinite(a[:,:,offset]) & np.isfinite(a[:,:,offset+1])
            sums[:,:,2*j] += gm.T @ np.where(valid,a[:,:,offset],0.)
            sums[:,:,2*j+1] += gm.T @ np.where(valid,a[:,:,offset+1],0.)
            count[:,:,j] += gm.T @ valid.astype(float)
        for j, offset in enumerate((2,3)):
            valid = np.isfinite(a[:,:,offset])
            sums[:,:,6+j] += gw.T @ np.where(valid,a[:,:,offset],0.)
            count[:,:,3+j] += gw.T @ valid.astype(float)
        finite = np.isfinite(a)
        norm_s += np.where(finite,a,0).sum((0,1))
        norm_q += np.where(finite,a*a,0).sum((0,1))
        norm_n += finite.sum((0,1))
        done.add(m)
        save_npz(recovery,source_digest=np.array(source_digest),done_months=np.array(sorted(done)),
                 sums=sums,count=count,norm_s=norm_s,norm_q=norm_q,norm_n=norm_n)
        write(OUT/'status.json',dict(stage='fitting_training_climatologies',months_done=len(done),months_required=60))
        print('CLIMATOLOGY FIT',m,len(done),flush=True)
    assert (count > 0).all() and (norm_n > 0).all()
    m0 = {}
    for j,v in enumerate(VARS):
        s,c = sums[:,:,2*j]/count[:,:,j], sums[:,:,2*j+1]/count[:,:,j]
        length = np.hypot(s,c)+1e-12
        m0['m0_s_'+v]=(s/length).reshape(73,12,n).astype(np.float32)
        m0['m0_c_'+v]=(c/length).reshape(73,12,n).astype(np.float32)
    wind = (sums[:,:,6:8]/count[:,:,3:5]).reshape(73,12,n,2).astype(np.float32)
    mean = norm_s/norm_n
    std = np.sqrt(np.maximum(norm_q/norm_n-mean*mean,0))
    assert np.isfinite(std).all() and (std>0).all()
    save_npz(OUT/'m0_table.npz',**m0)
    meta = dict(ocean=grid['ocean'],lat=grid['latitude'],lon=grid['longitude'],doy_bins=db,hour_bins=hb,
                wind_clim=wind,sc_raw=np.array(20.),sc_ano=np.array(10.),k_dpy=np.array(3),k_dph=np.array(2),n_feat=np.array(11))
    save_npz(OUT/'regional_grid_meta.npz',**meta)
    save_npz(OUT/'normalization.npz',mean=mean,std=std,count=norm_n)
    # Eight spatial fields, each a time x ocean-point matrix. Never average space before PCA.
    fields = ['w_u','w_v']+[f'{v}_{q}' for v in VARS for q in ('s','c')]
    pca_rec = OUT/'pca_recovery.npz'
    if pca_rec.exists():
        z=np.load(pca_rec,allow_pickle=False); assert str(z['source_digest'])==source_digest
        grams,total,cnt=(z[k].copy() for k in ('grams','total','cnt')); done=set(z['done_months'].tolist())
    else:
        grams=np.zeros((8,n,n));total=np.zeros((8,n));cnt=np.zeros(8,dtype=np.int64);done=set()
    for m in MONTHS:
        if m in done:continue
        lo,hi=sources[m]['rows'];hi+=1
        for start in range(lo,hi,512):
            stop=min(start+512,hi);a=np.asarray(feat[start:stop],dtype=np.float64)
            wc=interpolate(doy[start:stop],hour[start:stop],wind,db,hb)
            assert np.isfinite(a[:,:,2:4]).all()
            values=[(a[:,:,2]-wc[:,:,0])/10.,(a[:,:,3]-wc[:,:,1])/10.]
            for v,offset in zip(VARS,(0,4,6)):
                bs=interpolate(doy[start:stop],hour[start:stop],m0['m0_s_'+v],db,hb)
                bc=interpolate(doy[start:stop],hour[start:stop],m0['m0_c_'+v],db,hb)
                base=np.arctan2(bs,bc);valid=np.isfinite(a[:,:,offset])&np.isfinite(a[:,:,offset+1])
                angle=np.arctan2(np.where(valid,a[:,:,offset],0.),np.where(valid,a[:,:,offset+1],1.))
                d=np.where(valid,np.arctan2(np.sin(angle-base),np.cos(angle-base)),0.)
                values.extend((np.sin(d),np.cos(d)))
            for j,x in enumerate(values):
                assert x.shape==(stop-start,n) and np.isfinite(x).all()
                grams[j]+=x.T@x;total[j]+=x.sum(0);cnt[j]+=len(x)
        done.add(m)
        save_npz(pca_rec,source_digest=np.array(source_digest),done_months=np.array(sorted(done)),grams=grams,total=total,cnt=cnt)
        write(OUT/'status.json',dict(stage='fitting_training_spatial_PCA',months_done=len(done),months_required=60))
        print('SPATIAL PCA FIT',m,len(done),flush=True)
    eof={};variance={}
    for j,key in enumerate(fields):
        assert cnt[j]==tr_hi
        mu=total[j]/cnt[j];cov=grams[j]/cnt[j]-np.outer(mu,mu)
        eig,basis=np.linalg.eigh((cov+cov.T)/2)
        ix=np.argsort(eig)[::-1][:4];basis=basis[:,ix]
        assert (eig[ix]>0).all()
        for k in range(4):
            if basis[np.argmax(np.abs(basis[:,k])),k]<0:basis[:,k]*=-1
        eof['eof_'+key]=basis.astype(np.float32);eof['mu_'+key]=mu.astype(np.float32)
        variance[key]=(eig[ix]/np.maximum(eig,0).sum()).tolist()
    save_npz(OUT/'eof_basis_h10.npz',**eof)
    # New-process users load only committed parameter files; training source manifest stays pinned.
    for name in ('m0_table.npz','regional_grid_meta.npz','normalization.npz','eof_basis_h10.npz'):
        with np.load(OUT/name,allow_pickle=False) as z:
            assert all(np.isfinite(z[k]).all() for k in z.files)
    result=dict(status='training_only_preprocessing_fitted_reload_checked',training_source_digest=source_digest,
                train_months=60,validation_observations_used=0,test_observations_used=0,
                first_training_time='2019-01-01T00',last_training_time='2023-12-31T23',spatial_points=n,
                PCA_matrices_shape=[tr_hi,n],PCA_fields=fields,PCA_modes_per_field=4,explained_variance=variance,
                artifacts={name:sha(OUT/name) for name in ('m0_table.npz','regional_grid_meta.npz','normalization.npz','eof_basis_h10.npz')},
                source_code_sha256=sha(Path(__file__)),prediction_models_fitted=False,
                next_step='Fit correction heads on training labels only; select parameters on complete 2024 validation; test remains inference-only.')
    write(OUT/'preprocessing_complete.json',result);write(OUT/'status.json',result)
    print('TRAINING PREPROCESSING COMPLETE',n,flush=True)


if __name__=='__main__':
    main()
