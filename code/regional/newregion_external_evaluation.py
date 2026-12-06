"""Frozen regional models against QC buoy observations and paired ECMWF forecasts."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import csv,datetime,hashlib,json,msvcrt,time
import numpy as np
from e23_replay import load_feature_pipeline
from lightgbm_atomic_io import load_text
from newregion_fit_preprocessing import interpolate

R=Path(__file__).resolve().parents[1];P=R/'newregion_formal_v1';OUT=P/'external_evaluation';OUT.mkdir(exist_ok=True)
A=Path('local_inputs/P027/oe_control_training')
AXIS=A/'newregion_axis_v1';DATA=A/'newregion_data/task_external'
SOURCE=R/'handoff_e23_20261104/01_original_scripts/e23_ours_full.py'
LEADS=[6,12,24,48,72,120,168,240]

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    q=p.with_suffix('.part');q.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)
def save(p,**a):
    q=p.with_suffix('.part')
    with q.open('wb') as f:np.savez_compressed(f,**a)
    q.replace(p)
def issue_time(value):
    s=str(value)
    for fmt in ('%Y%m%d%H%M%S','%Y%m%d%H','%Y%m%d'):
        try:return np.datetime64(datetime.datetime.strptime(s,fmt),'h')
        except ValueError:pass
    return np.datetime64(s,'h')
def calendar(t):
    t=np.atleast_1d(t).astype('datetime64[h]');day=t.astype('datetime64[D]');year=t.astype('datetime64[Y]').astype('datetime64[D]')
    return ((day-year)/np.timedelta64(1,'D')).astype(float)+1,((t-day)/np.timedelta64(1,'h')).astype(float)
def error(p,t):return np.abs((p-t+180)%360-180)

def main():
    lock=(OUT/'evaluation.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    selected=read(P/'short_selected/selection_complete.json')
    long=read(P/'slow_selected/training_selection_complete.json')
    head=P/'clean6h/angular_head_v1p1_atomic_save';head_sel=read(head/'selection_frozen_before_test.json')
    assert not head_sel['test_labels_read']
    models={};pins={}
    for x in selected['selected']:
        f=P/'short_selected'/x['file'];assert sha(f)==x['sha256']
        z=np.load(f,allow_pickle=False);models[x['lead']]=(x['design'],z['W'].copy());pins[str(f)]=sha(f)
    for x in long['models']:
        if x['features']!='slow11':continue
        f=P/'slow_selected'/x['file'];assert sha(f)==x['sha256']
        models[x['lead']]=('slow11',np.load(f,allow_pickle=False)['W'].copy());pins[str(f)]=sha(f)
    for key in ('sin','cos'):
        f=head/f'gbm_{key}.txt';assert sha(f)==head_sel['models'][key]['model_sha256'];pins[str(f)]=sha(f)
    for f in (P/'m0_table.npz',P/'regional_grid_meta.npz',P/'eof_basis_h10.npz',head/'selection_frozen_before_test.json'):
        pins[str(f)]=sha(f)
    config=dict(version='newregion_external_pairing_v1',leads=LEADS,models=pins,beta=float(head_sel['beta']),
                training_years=[2019,2023],validation_year=2024,model_selection_complete_before_this_evaluation=True,
                issue_source='177 frozen ECMWF issue keys, exact UTC',reference='Frozen QC total-mean buoy wave direction',
                tasks='Offline ERA5 historical-input replay forecasting; no claim of verified operational data arrival.',
                spatial_rule='Fixed half-degree wave model cells; model wind is coincident with these wave cells, not the separate nearest-buoy quarter-degree wind diagnostic.',
                primary_comparisons=['proposed_minus_ECMWF','proposed_minus_M0'],
                statistical_family='6 spatial summaries (overall + 5 sites) x 8 leads x 2 contrasts = 96 Holm comparisons',
                main_block_hours=168,sensitivity_block_hours=336,B=5000,bootstrap_rule='Same sampled issue-time blocks carry all sites; error sums divided by paired valid counts.',
                raw_p='Two-sided add-one; minimum 2/(B+1). No historical preregistration claim.',
                source_code_sha256=sha(Path(__file__)))
    if (OUT/'frozen_evaluation_config.json').exists():assert read(OUT/'frozen_evaluation_config.json')==config
    else:write(OUT/'frozen_evaluation_config.json',config)
    if (OUT/'final_results.json').exists():print('EXTERNAL EVALUATION ALREADY COMPLETE',flush=True);return
    coords=read(DATA/'coords/station_coords.json')['stations'];stations=list(coords)
    mapping=read(R/'handoff_m0eof_index_v4_20261104/02_index/v4.json')['station_mapping']
    grid=np.load(AXIS/'grid.npz',allow_pickle=False)
    point=[]
    for st in stations:
        lat,lon=mapping[st]['wave']['lat'],mapping[st]['wave']['lon']
        ix=np.flatnonzero((grid['point_latitude']==lat)&(grid['point_longitude']==lon));assert len(ix)==1
        point.append(int(ix[0]))
    point=np.array(point);n=len(grid['point_latitude'])
    pipe=load_feature_pipeline(SOURCE,P/'regional_grid_meta.npz',P,AXIS,variant='h10',substep=1)
    feat=np.load(AXIS/'feat.npy',mmap_mode='r');clock=np.load(AXIS/'axis_clock.npz',allow_pickle=False)
    doy,hour=clock['doy'].astype(float),clock['hour'].astype(float)
    meta=np.load(P/'regional_grid_meta.npz',allow_pickle=False);table=np.load(P/'m0_table.npz',allow_pickle=False)
    db,hb=meta['doy_bins'],meta['hour_bins']
    def base(t):
        d,h=calendar(t)
        s=interpolate(d,h,table['m0_s_mwd'],db,hb);c=interpolate(d,h,table['m0_c_mwd'],db,hb)
        return np.rad2deg(np.arctan2(s,c))%360
    gbm={v:load_text(head/f'gbm_{v}.txt') for v in ('sin','cos')}
    ec=np.load(DATA/'ecmwf/station_values_v2.npz',allow_pickle=False)
    issues=np.array([issue_time(x) for x in ec['issues']]);assert len(issues)==177 and np.array_equal(ec['leads'],LEADS)
    obs={}
    for st in stations:
        z=np.load(DATA/'obs_qc'/f'{st}_dir_series.npz',allow_pickle=False)
        t=z['time'].astype('datetime64[h]').astype(np.int64);assert len(t)==len(np.unique(t))
        obs[st]=dict(zip(t,z['theta']))
    origin=np.datetime64('2019-01-01T00','h');records=[]
    rp=OUT/'records_recovery.json'
    if rp.exists():
        recovery=read(rp);assert recovery['config_sha256']==sha(OUT/'frozen_evaluation_config.json')
        records=recovery['records'];done_issues=int(recovery['issues_done'])
    else:done_issues=0
    t0=time.time()
    for i in range(done_issues,len(issues)):
        issue=issues[i];row=int((issue-origin)/np.timedelta64(1,'h'));assert row>=168
        a=np.asarray(feat[row-168:row+1],dtype=np.float32)
        rec=dict(doy=doy[row-168:row+1],hour=hour[row-168:row+1],u=a[:,:,2],v=a[:,:,3],true={})
        for v,j in zip(('mwd','mdww','mdts'),(0,4,6)):
            rec['true'][v]=(np.rad2deg(np.arctan2(a[:,:,j],a[:,:,j+1]))%360).astype(np.float32)
        F=pipe.build_feats(rec,0)[-1,point];valid_F=np.isfinite(F).all(1)
        local_ready=np.isfinite(a[:,point,:]).all((0,2))
        um=np.nanmean(a[:,:,2].astype(float),axis=1);vm=np.nanmean(a[:,:,3].astype(float),axis=1)
        means=[x[-w:].mean() for w in (24,72,168) for x in (um,vm)]
        slow=np.array(means+[means[0]-means[4],means[1]-means[5],np.sin(2*np.pi*doy[row]/365.25),np.cos(2*np.pi*doy[row]/365.25),1.])
        predictions={};bases={}
        for L in LEADS:
            target=issue+np.timedelta64(L,'h');b=base(target)[0,point];bases[L]=b
            design,W=models[L]
            if design=='slow11':
                rot=np.einsum('f,pfq->pq',slow,W[point]);rad=np.deg2rad(b)
                pred=np.rad2deg(np.arctan2(np.sin(rad)*rot[:,1]+np.cos(rad)*rot[:,0],np.cos(rad)*rot[:,1]-np.sin(rad)*rot[:,0]))%360
            else:
                sc=np.einsum('pf,pfq->pq',F.astype(float),W[point].astype(float))
                pred=np.rad2deg(np.arctan2(sc[:,0],sc[:,1]))%360
                if design=='B':
                    rad=np.deg2rad(b)
                    pred=np.rad2deg(np.arctan2(np.sin(rad)*sc[:,1]+np.cos(rad)*sc[:,0],np.cos(rad)*sc[:,1]-np.sin(rad)*sc[:,0]))%360
                if L==6:
                    lin=pred.astype(np.float32)
                    X=np.empty((len(point),351),np.float32);X[:,:347]=F
                    X[:,347:]=np.stack((np.sin(np.deg2rad(lin)),np.cos(np.deg2rad(lin)),
                                       (grid['point_latitude'][point]-10)/10,(grid['point_longitude'][point]-100)/20),axis=1)
                    rs,rc=(gbm[k].predict(X,num_threads=4) for k in ('sin','cos'))
                    delta=np.rad2deg(np.arctan2(rs,rc)).astype(np.float32)
                    pred=(lin+float(head_sel['beta'])*delta)%360
            predictions[L]=pred
        for s,st in enumerate(stations):
            for j,L in enumerate(LEADS):
                target=issue+np.timedelta64(L,'h');key=int(target.astype(np.int64))
                truth=float(obs[st].get(key,np.nan));prediction=float(predictions[L][s]);m0=float(bases[L][s]);ecmwf=float(ec[st][i,j])
                target_row=int((target-origin)/np.timedelta64(1,'h'))
                era5=float(np.rad2deg(np.arctan2(*feat[target_row,point[s],:2]))%360) if 0<=target_row<len(feat) else float('nan')
                valid=bool(local_ready[s] and valid_F[s] and np.isfinite(truth) and np.isfinite(prediction) and np.isfinite(m0) and np.isfinite(ecmwf))
                records.append(dict(issue=str(issue),issue_idx=row,station=st,point_id=int(point[s]),lead_h=L,target=str(target),
                                    obs_deg=truth,proposed_deg=prediction,M0_deg=m0,ECMWF_deg=ecmwf,ERA5_deg=era5,
                                    raw_station_input_ready=bool(local_ready[s]),feature_valid=bool(valid_F[s]),paired_valid=valid,
                                    wave_lat=mapping[st]['wave']['lat'],wave_lon=mapping[st]['wave']['lon'],
                                    model_wind_lat=mapping[st]['wave']['lat'],model_wind_lon=mapping[st]['wave']['lon']))
        if (i+1)%12==0 or i+1==len(issues):write(rp,dict(config_sha256=sha(OUT/'frozen_evaluation_config.json'),issues_done=i+1,records=records))
        print('EXTERNAL ISSUE',i+1,len(issues),round(time.time()-t0,1),flush=True)
    assert len(records)==7080
    with (OUT/'paired_predictions.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    row_issue=np.array([np.datetime64(x['issue'],'h').astype(np.int64) for x in records]);lead=np.array([x['lead_h'] for x in records])
    site=np.array([x['station'] for x in records]);valid=np.array([x['paired_valid'] for x in records])
    truth=np.array([x['obs_deg'] for x in records]);methods=['proposed','ECMWF','M0','ERA5']
    errs={k:error(np.array([x[k+'_deg'] for x in records]),truth) for k in methods}
    B=5000;outputs=[]
    for group in ['ALL']+stations:
        for L in LEADS:
            mask=valid&(lead==L)&((site==group) if group!='ALL' else True)
            assert mask.any(),(group,L)
            entry=dict(group=group,lead=L,n=int(mask.sum()),mae={k:float(errs[k][mask].mean()) for k in methods})
            for baseline in ('ECMWF','M0'):
                diff=errs['proposed']-errs[baseline];point_mean=float(diff[mask].mean());intervals={}
                for block,seed in [(168,20261106),(336,20261107)]:
                    ids=(row_issue-row_issue.min())//block;nb=int(ids.max())+1
                    sums=np.bincount(ids[mask],weights=diff[mask],minlength=nb);counts=np.bincount(ids[mask],minlength=nb)
                    draw=np.random.default_rng(seed).integers(0,nb,(B,nb))
                    denominator=counts[draw].sum(1);assert (denominator>0).all()
                    boot=sums[draw].sum(1)/denominator
                    ci=np.quantile(boot,[.025,.975]);p=min(1.,2*min((int((boot<=0).sum())+1)/(B+1),(int((boot>=0).sum())+1)/(B+1)))
                    intervals[str(block)]=dict(ci95=ci.tolist(),p_raw_add_one=p,n_time_blocks=nb)
                entry['proposed_minus_'+baseline]=dict(point_mean=point_mean,blocks=intervals)
            outputs.append(entry)
    tests=[(e,k,e[k]['blocks']['168']['p_raw_add_one']) for e in outputs for k in ('proposed_minus_ECMWF','proposed_minus_M0')]
    assert len(tests)==96
    order=np.argsort([x[2] for x in tests],kind='stable');previous=0.
    for rank,index in enumerate(order):
        e,k,p=tests[int(index)];previous=max(previous,min(1.,(96-rank)*p));e[k]['p_Holm_96']=previous
    result=dict(status='regional_buoy_ECMWF_matched_evaluation_complete',rows=7080,paired_valid=int(valid.sum()),
                predictions_sha256=sha(OUT/'paired_predictions.csv'),config_sha256=sha(OUT/'frozen_evaluation_config.json'),
                scope='Independent frozen buoy-reference test. Negative proposed-minus-reference differences mean lower proposed MAE; point advantage does not alone imply statistical support.',
                summaries=outputs,primary_family=96,block_hours=[168,336],B=B,
                observation_QC_files={st:sha(DATA/'obs_qc'/f'{st}_dir_series.npz') for st in stations},
                ECMWF_source_sha256=sha(DATA/'ecmwf/station_values_v2.npz'))
    write(OUT/'final_results.json',result)
    print('EXTERNAL EVALUATION COMPLETE',int(valid.sum()),flush=True)

if __name__=='__main__':main()
