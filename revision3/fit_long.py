import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
"""Refit the two locked slow11 long-lead chains without using test targets."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[name]='4'
from common import *
import sys, time
sys.path.insert(0,str((repo/'code/scs').resolve()))
from refit_scs_long_m0 import slow_features, interpolate
cfg=read(out/'sensitivity_protocol.json')
leads=cfg['leads']
def design(feat,day,west):
    if not west:return slow_features(feat,day)
    def rolling(x,w):
        c=np.r_[0.,np.cumsum(x,dtype=float)]
        stop=np.arange(1,len(x)+1);start=np.maximum(0,stop-w)
        return (c[stop]-c[start])/(stop-start)
    means=[np.nanmean(feat[:,:,i].astype(float),axis=1) for i in (2,3)]
    m=[rolling(a,w) for w in [24,72,168] for a in means]
    return np.column_stack(m+[m[0]-m[4],m[1]-m[5],np.sin(2*np.pi*day/365.25),np.cos(2*np.pi*day/365.25),np.ones(len(day))])
def inputs(region,trainval):
    west=region=='west';p=axes/region
    a=np.load(p/'feat.npy',mmap_mode='r')
    v=cfg['validation_end_exclusive'][region]
    if trainval:a=a[:v]
    if west:
        q=np.load(p/'axis_clock.npz');d=q['doy'].astype(float);h=q['hour'].astype(float)
        gm=wc/'regional_grid_meta.npz';cl=wc/'m0_table.npz'
    else:
        ts=np.load(p/'times.npy');days=ts.astype('datetime64[D]')
        d=((days-days.astype('datetime64[Y]').astype('datetime64[D]')).astype(int)+1).astype(float)
        h=(ts.astype('datetime64[h]')-days).astype(int).astype(float)
        gm=repo/'model_assets/scs_feature_source/models/grid_meta.npz';cl=sc/'m0_table.npz'
    f=design(a,d[:len(a)],west)
    assert np.isfinite(f).all()
    first=0 if trainval else v
    grid=np.load(gm);model=np.load(cl)
    db,hb=grid['doy_bins'],grid['hour_bins'];si=model['m0_s_mwd'];co=model['m0_c_mwd']
    pri=np.empty((len(a)-first,a.shape[1]),dtype=float if west else 'f4')
    for i in range(first,len(a),512):
        j=min(i+512,len(a));par=(d[i:j],h[i:j],db,hb)
        ang=np.rad2deg(np.arctan2(interpolate(si,*par),interpolate(co,*par)))
        pri[i-first:j-first]=ang%360 if west else ang
    return a,f,pri
def direction(a,i,j,west):
    x=a[i:j,:,:2].astype(float)
    assert np.isfinite(x).all() and np.all(np.any(x!=0,axis=2))
    y=np.rad2deg(np.arctan2(x[:,:,0],x[:,:,1]))
    return y%360 if west else y
def reference(region):
    rows=list(csv.DictReader((root/'reference'/f'{region}_validation_curve.csv').open(encoding='utf-8-sig')))
    return {L:({float(r['penalty']):float(r['validation_mae']) for r in rows if int(r['lead_h'])==L and int(r['original_grid'])},next(float(r['penalty']) for r in rows if int(r['lead_h'])==L and int(r['selected'])),root/'models'/f'{region}_L{L}_fit.npz') for L in leads}
def fit(region):
    west=region=='west'
    trains=cfg['training_end_exclusive'][region];v=cfg['validation_end_exclusive'][region]
    models=reference(region)
    assert sorted(models)==leads
    joint=sorted(set.intersection(*(set(r[0]) for r in models.values())))
    avg={l:float(np.mean([r[0][l] for r in models.values()])) for l in joint}
    common=min(avg,key=avg.get)
    a,f,b=inputs(region,True)
    print('Fit',region,common,'rows',len(a),flush=True)
    assert len(a)==v
    n=a.shape[1]
    truth=direction(a,0,len(a),west)
    result=[];refs=[]
    for L in leads:
        curve,orig,old=models[L]
        assert list(curve)==[lam for lam in cfg['grid'] if not (not west and L==4320 and lam==.25)]
        tr=np.arange(168,trains-L);val=np.arange(trains,v-L,24)
        assert tr[-1]+L<trains<=val[0] and val[-1]+L<v
        y=truth[val+L];m=b[val+L].astype(float)
        gram=f[tr].T@f[tr]
        rhs=np.zeros((11,n*2))
        for i in range(0,len(tr),2048):
            r=tr[i:i+2048];d=truth[r+L]-b[r+L]
            d=np.deg2rad((d+180)%360-180 if west else d)
            rhs+=f[r].T@np.stack([np.sin(d),np.cos(d)],axis=-1).reshape(len(r),-1)
        weights={};scores={}
        for lam in sorted(list(curve)+cfg['external_validation_only']):
            w=np.linalg.solve(gram+np.eye(11)*lam,rhs)
            pred=(f[val]@w).reshape(len(val),n,2)
            x=(np.degrees(np.arctan2(pred[:,:,0],pred[:,:,1]))+m)%360
            score=float(err(x,y).mean());scores[lam]=score
            if lam in curve:
                assert abs(score-curve[lam])<1e-6,(L,score,curve[lam])
            if lam in (orig,common,50):weights[lam]=w.reshape(11,n,2).transpose(1,0,2)
        measured=min(curve,key=scores.get)
        assert measured==orig,(L,measured,orig)
        archived=np.load(old)['original']
        delta=float(np.max(abs(weights[orig]-archived)))
        print('fit check',region,L,orig,'max weight diff',delta,flush=True)
        assert delta<1e-6,(L,delta)
        for lam in scores:
            result.append(dict(region=region,lead_h=L,penalty=lam,original_grid=int(lam in curve),selected=int(lam==orig),validation_mae=scores[lam],gap_from_original=scores[lam]-scores[orig],n_pairs=len(val)*n))
        savepath=out/f'{region}_L{L}_fit.npz'
        np.savez_compressed(savepath,original=weights[orig],common=weights[common],fixed50=weights[50.],lam=[orig,common,50.])
        refs.append(dict(lead=L,training_target_last=int(tr[-1]+L),validation_target_first=int(val[0]+L),validation_target_last=int(val[-1]+L),selected=orig,grid_edge_diagnostic=min(scores,key=scores.get),max_curve_diff=max(abs(scores[k]-curve[k]) for k in curve),max_weight_difference=delta,sha256=sha(savepath)))
    writecsv(out/f'{region}_validation_curve.csv',result)
    save(out/f'{region}_lock.json',dict(protocol_sha256=sha(out/'sensitivity_protocol.json'),original_grid_pooled_means=avg,regional_common=common,fixed=50,models=refs))
def test(region):
    import gc
    west=region=='west'
    v=cfg['validation_end_exclusive'][region]
    lock=read(out/f'{region}_lock.json')
    assert lock['protocol_sha256']==sha(out/'sensitivity_protocol.json')
    a,f,b=inputs(region,False)
    n=a.shape[1];arms=cfg['test_arms'];records=[];pairs=[]
    if west:
        pair=np.load(repo/'evidence/west_coast/buoy14_paired_predictions.npz')
        target,idx,mask,obs,base0=[pair[k] for k in ('target_rows','point_id','common_mask','obs','M0')]
        assert int(mask.sum())==19211
        print('buoy M0 max diff',np.max(err(b[target-v][:,idx],base0)),flush=True)
        assert np.max(err(b[target-v][:,idx],base0))<1e-4

    truth=direction(a,v,len(a),west)
    for item in lock['models']:
        L=item['lead'];path=out/f'{region}_L{L}_fit.npz'
        assert sha(path)==item['sha256']
        wf=np.load(path)
        ti=np.arange(v,len(a)-L); y=truth[L:];z=b[L:].astype(float);count=np.full(len(ti),n,dtype='i4')
        with np.load(root/'models'/f'{region}_L{L}_sums.npz') as check:
            assert np.array_equal(ti,check['issue_idx']) and np.array_equal(count,check['count'])
            oy,oz=check['original'],check['M0']
        sums={'M0':err(z,y).sum(1)}
        if west:pairsout={'target_rows':target,'mask':mask,'obs':obs,'M0':base0,'stations':pair['stations'],'era5':pair['ERA5_reference']}
        for arm,lam in zip(arms,wf['lam']):
            W=wf[arm].transpose(1,0,2).reshape(11,-1)
            pred=np.empty_like(z)
            for i in range(0,len(ti),512):
                t=ti[i:i+512]
                scpair=(f[t]@W).reshape(len(t),n,2)
                pred[i:i+len(t)]=(z[i:i+len(t)]+np.degrees(np.arctan2(scpair[:,:,0],scpair[:,:,1])))%360
            sums[arm]=err(pred,y).sum(1)
            dd=(sums[arm]-sums['M0']).sum()/count.sum()
            md=np.max(abs(sums['original']-oy)/count);mb=np.max(abs(sums['M0']-oz)/count)
            print('eval',region,L,arm,'diff',round(dd,6),'max issue mismatch',md,mb,flush=True)
            assert md < 1e-4 and mb < 1e-4
            records.append(dict(region=region,lead_h=L,arm=arm,penalty=lam,n=count.sum(),m0_mae=sums['M0'].sum()/count.sum(),mae=sums[arm].sum()/count.sum(),vs_m0=dd,vs_original=(sums[arm]-sums['original']).sum()/count.sum(),max_issue_mismatch=md,max_issue_m0_mismatch=mb))
            if west:
                x=pred[target-v-L][:,idx];pub=pair['prediction'][:,:,list(pair['leads']).index(L)]
                if arm=='original':
                    discrepancy=np.max(err(x[mask],pub[mask]))
                    print('buoy max',discrepancy)
                    assert discrepancy<2e-4
                pairsout[arm]=x
                for k,station in enumerate(['ALL']+list(pair['stations'])):
                    valid=mask.copy()
                    if k:valid&=(np.arange(5)==k-1)[None,:]
                    u=x[valid];o=obs[valid];m=base0[valid];r=pairsout['era5'][valid]
                    diff=err(u,o)-err(m,o);delta=(u-m+180)%360-180
                    pairs.append(dict(lead_h=L,group=station,arm=arm,penalty=lam,n=valid.sum(),m0_mae=err(m,o).mean(),mae=err(u,o).mean(),vs_m0=diff.mean(),vs_original=(err(u,o)-err(pairsout['original'][valid],o)).mean(),mean_abs_correction=np.mean(abs(delta)),worse_fraction=np.mean(diff>0),opposite_given_worse=np.mean((delta*((o-m+180)%360-180)<0)[diff>0]),era5_samekeys_vs_m0=(err(u,r)-err(m,r)).mean(),original_max_roundoff=discrepancy))
        np.savez_compressed(out/f'{region}_L{L}_sums.npz',issue_idx=ti,count=count,**sums)
        if west:np.savez_compressed(out/f'buoy_L{L}.npz',**pairsout)
        gc.collect()
    writecsv(out/f'{region}_long.csv',records)
    if west: writecsv(out/'buoy_long.csv',pairs)
if __name__=='__main__':
    for reg in ['west','scs']:
        fit(reg)
    for reg in ['west','scs']:test(reg)
    print('ALL VALIDATION AND EVALUATION CHECKS PASSED')

