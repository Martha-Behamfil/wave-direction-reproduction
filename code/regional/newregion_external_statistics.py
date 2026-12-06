"""Paired external statistics; explicitly account for empty bootstrap estimators."""
from pathlib import Path
import csv,hashlib,json
import numpy as np

R=Path(__file__).resolve().parents[1];D=R/'newregion_formal_v1/external_evaluation'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def error(a,b):return np.abs((a-b+180)%360-180)

def main():
    config=json.loads((D/'frozen_evaluation_config.json').read_text(encoding='utf-8'))
    with (D/'paired_predictions.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==7080
    issues=np.array([np.datetime64(r['issue'],'h').astype(np.int64) for r in rows])
    sites=np.array([r['station'] for r in rows]);leads=np.array([int(r['lead_h']) for r in rows])
    valid=np.array([r['paired_valid']=='True' for r in rows])
    methods=['proposed','ECMWF','M0','ERA5'];truth=np.array([float(r['obs_deg']) for r in rows])
    errs={k:error(np.array([float(r[k+'_deg']) for r in rows]),truth) for k in methods}
    assert len(np.unique(issues))==177 and np.isfinite(truth[valid]).all()
    for k in ('proposed','ECMWF','M0'):assert np.isfinite(errs[k][valid]).all()
    spec=dict(version='external_statistics_v1p1_empty_estimators_explicit',prediction_sha256=sha(D/'paired_predictions.csv'),
              frozen_model_evaluation_config_sha256=sha(D/'frozen_evaluation_config.json'),source_code_sha256=sha(Path(__file__)),
              family=96,main_block_hours=168,sensitivity_block_hours=336,B_requested=5000,
              resampling='Same global issue-time block draws carry all sites; paired error sums divided by resampled valid counts.',
              empty_estimator='For an individual spatial/lead stratum, discard only bootstrap draws with zero paired cases; save actual B_eff and compute add-one p using B_eff+1. Require at least 98% usable draws.',
              timing='Implementation correction after a zero-denominator assertion; predictions, models, comparison family and block lengths are unchanged.',
              interpretation='Unadjusted individual CIs; support claims use 96-family Holm-adjusted 7-day p. 14-day intervals are sensitivity only.')
    (D/'statistics_config_v1p1.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
    outputs=[];B=5000;draws={}
    for block,seed in [(168,20261106),(336,20261107)]:
        ids=(issues-issues.min())//block;nb=int(ids.max())+1
        draws[block]=(ids,nb,np.random.default_rng(seed).integers(0,nb,(B,nb)))
    for group in ['ALL']+list(dict.fromkeys(sites.tolist())):
        for L in config['leads']:
            mask=valid&(leads==L)&((sites==group) if group!='ALL' else True)
            assert mask.any()
            entry=dict(group=group,lead=L,n=int(mask.sum()),mae={},method_counts={})
            for k in methods:
                good=mask&np.isfinite(errs[k]);entry['mae'][k]=float(errs[k][good].mean());entry['method_counts'][k]=int(good.sum())
            for ref in ('ECMWF','M0'):
                diff=errs['proposed']-errs[ref];point=float(diff[mask].mean());intervals={}
                for block in (168,336):
                    ids,nb,draw=draws[block]
                    sums=np.bincount(ids[mask],weights=diff[mask],minlength=nb)
                    counts=np.bincount(ids[mask],minlength=nb)
                    den=counts[draw].sum(1);usable=den>0;effective=int(usable.sum());assert effective>=.98*B
                    boot=sums[draw[usable]].sum(1)/den[usable]
                    p=min(1.,2*min((int((boot<=0).sum())+1)/(effective+1),(int((boot>=0).sum())+1)/(effective+1)))
                    intervals[str(block)]=dict(ci95=np.quantile(boot,[.025,.975]).tolist(),p_raw_add_one=p,
                                               blocks_total=nb,blocks_with_data=int((counts>0).sum()),
                                               B_requested=B,B_effective=effective,empty_draws=B-effective,
                                               minimum_resolvable_two_sided_p=2/(effective+1))
                entry['proposed_minus_'+ref]=dict(point_mean=point,blocks=intervals)
            outputs.append(entry)
    tests=[(e,k,e[k]['blocks']['168']['p_raw_add_one']) for e in outputs for k in ('proposed_minus_ECMWF','proposed_minus_M0')]
    assert len(tests)==96
    order=np.argsort([x[2] for x in tests],kind='stable');previous=0
    for rank,i in enumerate(order):
        e,k,p=tests[int(i)];previous=max(previous,min(1.,(96-rank)*p));e[k]['p_Holm_96']=previous
    report=dict(status='regional_buoy_ECMWF_matched_evaluation_complete',rows=len(rows),paired_valid=int(valid.sum()),
                predictions_sha256=sha(D/'paired_predictions.csv'),statistics_config_sha256=sha(D/'statistics_config_v1p1.json'),
                frozen_evaluation_config_sha256=sha(D/'frozen_evaluation_config.json'),summaries=outputs,
                supported_primary_tests=sum(e[k]['p_Holm_96']<.05 for e,k,p in tests),
                primary_family=96,scope='Frozen independent buoy-reference evaluation; negative proposed-minus-reference differences mean lower proposed MAE, not equivalence or causal attribution.')
    q=D/'final_results.part';q.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(D/'final_results.json')
    with (D/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        fields=['group','lead','n','proposed','ECMWF','M0','ERA5','diff_vs_ECMWF','pHolm_vs_ECMWF','diff_vs_M0','pHolm_vs_M0']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for e in outputs:
            x={k:e[k] for k in ('group','lead','n')};x.update(e['mae'])
            for ref in ('ECMWF','M0'):
                x['diff_vs_'+ref]=e['proposed_minus_'+ref]['point_mean'];x['pHolm_vs_'+ref]=e['proposed_minus_'+ref]['p_Holm_96']
            w.writerow(x)
    print(json.dumps(dict(status=report['status'],paired_valid=int(valid.sum()),overall=[e for e in outputs if e['group']=='ALL']),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
