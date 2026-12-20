"""Compute observed-direction comparisons from the v2.1.0 pairs and a separate linear-head reference."""
from pathlib import Path
import csv,os
p=Path(__file__).resolve().parent
out=Path(os.environ.get('WAVE_OUTPUT',p.parent/'output'))/'revision3';out.mkdir(parents=True,exist_ok=True)
repo=p.parent
def rows(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
def save(name,rr):
 with (out/name).open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
dd=repo/'data/datawell'
qc={i['rec_id']:i for i in rows(dd/'halfhour_qc.csv')}
assert len(qc)==40 and sum(i['decision']=='KEEP' for i in qc.values())==28
raw=rows(dd/'raw/observed_wave_summaries.csv')
issues=[]
for x in raw:
 q=qc[x['qc_record_id']]
 assert q['decision']=='KEEP' and q['nearest_target_hour_utc']==x['target_hour_utc']
 if abs(float(x['peak_period_s'])-float(q['Tp']))>1e-6:
  issues.append(dict(record=q['rec_id'],published=x['peak_period_s'],qc_Tp=q['Tp'],target=x['target_hour_utc']))
assert not issues,issues
print('All 14 peak periods match the quality-control records.')
obs=rows(repo/'evidence/datawell/hourly_pairs.csv')
lin={r['target_hour_utc']:r for r in rows(p/'field_14.csv')}
assert len(lin)==len(obs)==14 and set(lin)=={x['matched_target_hour_utc'] for x in obs}=={x['target_hour_utc'] for x in raw}
dec={x['window']:float(x['archived_rounded_deg']) for x in rows(p/'stations.csv')}
rr=[]
for ref in rows(p/'reference/datawell_windows.csv'):
 scenario=ref['scenario'];group=ref['group'];w=group[-2:]
 y=[x for x in obs if group=='all' or (x['window'][:2]==w) !=group.startswith('omit_')]
 assert int(ref['n'])==len(y)
 result=dict(scenario=scenario,group=group,n=len(y))
 for k,field in [('M0','M0full_new_deg'),('ERA5','ERA5_mwd_deg'),('1h','proposed_1h_deg'),('6h','proposed_6h_final_GBM_deg'),('24h','proposed_24h_R3lin_deg'),('linear6h',None)]:
  def error(x):
   angle=float(x[field] if field else lin[x['matched_target_hour_utc']]['P6_R3lin_linear_same_key_deg'])
   truth=float(x['obs_'+scenario.split('_')[0]+'_dir_deg_raw'])+(dec[x['window'][:2]] if scenario.endswith('wmm') else 0)
   return abs((angle-truth+180)%360-180)
  result[k]=sum(map(error,y))/len(y)
  if field: assert abs(result[k]-float(ref[k]))<1e-8,(scenario,group,k,result[k],ref[k])
 rr.append(result)
assert len(rr)==28 and abs(rr[0]['linear6h']-14.11)<0.005
save('field_windows.csv',rr)
print('PASS: 28 Datawell summaries',rr[0])


import numpy as np,itertools
def calculate(method,field,reference,raw):
 e=np.array([abs((float(x[field])-float(x[raw])+180)%360-180) for x in obs])
 windows=[e[[x['window'].startswith(k) for x in obs]] for k in ('W1','W2','W3')]
 assert [len(w) for w in windows]==[9,4,1]
 resample=[np.concatenate(parts).mean() for parts in itertools.product(windows,repeat=3)]
 loo=[np.concatenate(parts).mean() for parts in itertools.combinations(windows,2)]
 q1,med,q3=np.percentile(e,[25,50,75])
 return dict(reference=reference,model=method,mae=e.mean(),W1=windows[0].mean(),W2=windows[1].mean(),W3=windows[2].mean(),q1=q1,median=med,q3=q3,loo_min=min(loo),loo_max=max(loo),window_boot_sd=np.std(resample,ddof=0)),e
D=[]; byhour=[dict(window=x['window'],target=x['matched_target_hour_utc']) for x in obs]
for typ in ('mean','peak'):
 for meth,field in zip(('M0','ERA5','1 h','6 h','24 h'),('M0full_new_deg','ERA5_mwd_deg','proposed_1h_deg','proposed_6h_final_GBM_deg','proposed_24h_R3lin_deg')):
  row,e=calculate(meth,field,typ,'obs_'+typ+'_dir_deg_raw');D.append(row)
  for j,v in enumerate(e):byhour[j][typ+'_'+meth]=v
assert [round(x['mae'],2) for x in D]==[41.17,12.91,12.70,15.54,25.62,42.02,13.76,13.54,16.39,26.47]
save('datawell_14h.csv',byhour)
save('Table_11g.csv',D)
