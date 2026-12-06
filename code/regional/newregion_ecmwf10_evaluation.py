"""Add public3h/360h to the frozen177-issue ECMWF cohort, keeping original8 unchanged."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import csv,json,hashlib,sys,subprocess,time
import numpy as np
from newregion14_shared import ExtendedRegionalPredictor,R,P,O,MISSING,read,sha,write,err

A=Path('local_inputs/P026/oe_control_training')
DATA=A/'newregion_data/task_external';EX=R/'ecmwf_extra_leads_20261105'
D=O/'external_ECMWF10';D.mkdir(exist_ok=True)
LEADS=[3,6,12,24,48,72,120,168,240,360]

def main():
    assert read(EX/'station_extraction.json')['status']=='354_files_1770_values_verified'
    oldpath=P/'external_evaluation/paired_predictions.csv';original=sha(oldpath)
    with oldpath.open(encoding='utf-8',newline='') as f:old=list(csv.DictReader(f))
    assert len(old)==7080
    oldlookup={(x['issue'],x['station'],int(x['lead_h'])):x for x in old}
    sites=list(dict.fromkeys(x['station'] for x in old));issues=list(dict.fromkeys(x['issue'] for x in old))
    coord=read(DATA/'coords/station_coords.json')['stations'];assert set(sites)==set(coord)
    ec=np.load(EX/'station_values_extra.npz',allow_pickle=False)
    assert [str(x).replace('-','')[:8] for x in issues]==ec['issues'].tolist()
    model=ExtendedRegionalPredictor();points={st:int(next(x['point_id'] for x in old if x['station']==st)) for st in sites}
    obs={}
    for st in sites:
        z=np.load(DATA/'obs_qc'/f'{st}_dir_series.npz',allow_pickle=False)
        t=z['time'].astype('datetime64[h]').astype('int64');assert len(np.unique(t))==len(t)
        obs[st]=dict(zip(t,z['theta']))
    config=dict(version='regional_ECMWF10_public_extension_v1',leads=LEADS,issue_count=177,stations=sites,
        original8_predictions_sha256=original,extra_station_values_sha256=sha(EX/'station_values_extra.npz'),
        frozen_model_hashes=model.model_files,model_training='2019-2023 targets only',selection='2024 only, no changes',
        reference='Independent QC buoy total mean wave direction',family=120,
        statistical_family='(overall +5sites) x10leads x2contrasts; Holm120 extension, preserves previous96-family stage',
        blocks=[168,336],B=5000,source_sha256=sha(Path(__file__)),
        direction='mwd FROM convention, circular absolute distance',
        scope='ERA5 is a separate reference series, not an ECMWF forecast or substitute for inaccessible horizons',
        extra_horizons_not_in_this_product=[1,540,720,4320],no_refitting=True)
    write(D/'frozen_evaluation_config.json',config)
    recovery=D/'records_recovery.json';records=[];done=0
    if recovery.exists():
        rr=read(recovery);assert rr['config_sha256']==sha(D/'frozen_evaluation_config.json')
        records,done=rr['records'],rr['issues_done']
    replay=[];stored=np.load(O/'missing_full_test/prediction_deg.npy',mmap_mode='r')
    for i in range(done,len(issues)):
        issue=issues[i];it=np.datetime64(issue,'h');r=int((it-np.datetime64('2019-01-01','h'))/np.timedelta64(1,'h'))
        F,slow,ready,_=model.features(r)
        predictions={};bases={}
        for L in (3,360):
            design,W=model.newmodels[L];b=model.base(r+L)[0];bases[L]=b
            sc=np.einsum('pf,pfq->pq',F[:,:271].astype(float),W.astype(float)) if L==3 else np.einsum('f,pfq->pq',slow,W)
            predictions[L]=np.rad2deg(np.arctan2(sc[:,0],sc[:,1]))%360 if design=='A' else model.rotate(sc,b)
            if i in (0,60,120) and r+L<len(model.feat):
                pids=np.array(list(points.values()));reference=stored[r-52608,pids,MISSING.index(L)]
                delta=float(err(predictions[L][pids],reference).max());assert delta<1e-4
                replay.append(dict(issue=issue,lead=L,n=5,max_delta_deg=delta))
        for st in sites:
            p=points[st]
            for L in LEADS:
                if L not in (3,360):records.append(oldlookup[issue,st,L]);continue
                target=it+np.timedelta64(L,'h');tr=r+L;truth=float(obs[st].get(int(target.astype('int64')),np.nan))
                pred=float(predictions[L][p]);b=float(bases[L][p]);v=float(ec[st][i,[3,360].index(L)])
                era=float(np.rad2deg(np.arctan2(*model.feat[tr,p,:2]))%360) if 0<=tr<len(model.feat) else float('nan')
                template=oldlookup[issue,st,6]
                row=dict(template);row.update(lead_h=L,target=str(target),obs_deg=truth,proposed_deg=pred,M0_deg=b,ECMWF_deg=v,ERA5_deg=era,
                    raw_station_input_ready=bool(ready[p]),feature_valid=bool(np.isfinite(F[p]).all()),
                    paired_valid=bool(ready[p] and np.isfinite([truth,pred,b,v]).all()))
                records.append(row)
        if (i+1)%12==0 or i+1==len(issues):
            write(recovery,dict(config_sha256=sha(D/'frozen_evaluation_config.json'),issues_done=i+1,records=records))
            print('PAIRED10 ISSUE',i+1,177,flush=True)
    assert len(records)==8850 and len({(x['issue'],x['station'],int(x['lead_h'])) for x in records})==8850
    with (D/'paired_predictions.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(old[0]));w.writeheader();w.writerows(records)
    with (D/'paired_predictions.csv').open(encoding='utf-8',newline='') as f:new=list(csv.DictReader(f))
    newlookup={(x['issue'],x['station'],int(x['lead_h'])):x for x in new}
    assert all(newlookup[k]==v for k,v in oldlookup.items()) and sha(oldpath)==original
    if not replay and (D/'prediction_gate.json').exists():
        replay=read(D/'prediction_gate.json')['raw_inference_vs_fullwindow_checks']
    assert len(replay)==6 and all(x['n']==5 and x['max_delta_deg']<1e-4 for x in replay)
    write(D/'prediction_gate.json',dict(status='passed',old7080_records_unchanged=True,total_rows=8850,source_hash=original,
        raw_inference_vs_fullwindow_checks=replay,models_fitted=False,extra_source_verified_files=354))
    # Same independently audited bootstrap algorithm, explicit new120-family scope.
    source=R/'control_tools/newregion_external_statistics.py';s=source.read_text(encoding='utf-8')
    assert "D=R/'newregion_formal_v1/external_evaluation'" in s and s.count('7080')==1
    s=s.replace("R=Path(__file__).resolve().parents[1];D=",f"R=Path({str(R)!r});D=")
    s=s.replace("D=R/'newregion_formal_v1/external_evaluation'","D=R/'newregion_formal_v2_14lead/external_ECMWF10'")
    s=s.replace('7080','8850').replace('96','120').replace('external_statistics_v1p1_empty_estimators_explicit','external10_statistics_v1_empty_estimators_explicit')
    worker=D/'statistics_worker.py';worker.write_text(s,encoding='utf-8')
    write(D/'statistics_algorithm_provenance.json',dict(original_source_sha256=sha(source),derived_source_sha256=sha(worker),
        changes=['output directory','8850 candidate rows','120 comparison family','version label'],algorithm_unchanged=True))
    subprocess.run([sys.executable,'-u',str(worker)],check=True)
    result=read(D/'final_results.json');assert result['rows']==8850 and result['primary_family']==120
    write(D/'acceptance.json',dict(status='extra354files_and_10lead_pairing_complete',rows=8850,paired_valid=result['paired_valid'],
        source_verified_files=354,training_or_selection_repeated=False,old8_results_preserved=True,statistics_family=120,
        independent_prediction_gate_sha256=sha(D/'prediction_gate.json'),results_sha256=sha(D/'final_results.json'),
        download_state_sha256=sha(EX/'download_state.json'),source_sha256=sha(Path(__file__))))
    print('ECMWF10 COMPLETE',result['paired_valid'],flush=True)
if __name__=='__main__':main()
