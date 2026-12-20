import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
ar=dev=out
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
import sys
sys.path.insert(0,str(repo/'code/statistics'))
from block_bootstrap import bootstrap_family
o=read(repo/'data/statistical_inputs/families.json')['families']['m5_seasons']
a=np.load(repo/o['ledger']); tests=[]
for i,r in enumerate(o['comparisons']):
 sl=slice(*a['offset'][i:i+2]); t,s,c=[a[k][sl] for k in ['key','sums','counts']]
 tests.append(dict(**r,keys=t,sums=s,counts=c))
orig=rows(dev/'table10_intervals.csv')
for days in [7,14,28]:
 for r in bootstrap_family(tests,days,200000,o['seed']):
  if days==28:orig.append({k:r[k] for k in orig[0]})
  else:assert abs(float(next(x for x in orig if x['group']==r['group'] and x['block_days']==str(days))['holm_p'])-r['holm_p'])<1e-10
with (ar/'table10_all.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=orig[0]);w.writeheader();w.writerows(orig)
print(orig[-3:])
