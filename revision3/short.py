"""Recalculate short-lead contrasts from issue totals. No local project imports."""
from pathlib import Path
import os,sys,csv,json,hashlib,math
import numpy as np
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p))
from early_stop import update
from block_bootstrap import bootstrap_family
out=Path(os.environ.get('WAVE_OUTPUT',p.parent/'output'))/'revision3';out.mkdir(parents=True,exist_ok=True)
weights={x['path']:x['sha256'] for x in json.loads((p.parent/'data/release_assets.json').read_text())['assets'][-1]['files']}
def registered(path):
 k=path.relative_to(p.parent).as_posix()
 if path.exists():assert sha(path)==weights[k],k
 return weights[k]
def rows(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
def save(path,rr):
 with path.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check(a,b,tag,eps=1e-9):
 assert abs(float(a)-float(b))<=eps,(tag,a,b)
def parent(arch):return p/('R2' if arch in ['gru','itrans','tcn'] else 'R3')
f=p/'R4/selection_before_test.json'
assert sha(f)==f.with_suffix('.sha256').read_text().split()[0]
s=json.loads(f.read_text(encoding='utf-8-sig'))
assert s['early_stop_py_sha256']==sha(p/'early_stop.py') and not s['incomplete']
sel=s['items'];curves=rows(p/'R4/curves.csv');summ=[]
assert len(curves)==2099 and len(sel)==21
for tag,a in sel.items():
 rr=[x for x in curves if x['id']==tag]
 assert list(map(lambda c:int(c['step']),rr))==list(range(250,a['steps_done']+1,250))
 scores=[float(x['validation']) for x in rr]
 for y,x in zip(scores,rr):check(y,sum(float(x['mae'+k]) for k in '136')/3,tag,1.1e-6)
 # The resumed first 64 log entries have six decimals. Use the preserved unrounded winner, as in r5_train.py.
 if a['mode']=='resume':
  assert (int(np.argmin(scores[:64]))+1)*250==a['prefix_best_step']
  check(min(scores[:64]),a['prefix_best_score'],tag,5.01e-7)
  scores[a['prefix_best_step']//250-1]=a['prefix_best_score']
 state=update(None,16000,min(scores[:64]))
 for i,y in enumerate(scores[64:],65):state=update(state,250*i,y)
 assert state['stop'] and state['patience_hit']==a['patience_hit'] and state['cap_hit']==a['cap_hit']
 assert (int(np.argmin(scores))+1)*250==a['final_best_step']
 assert (int(np.argmin(scores[:64]))+1)*250==a['prefix_best_step']
 check(min(scores),a['final_best_score'],tag)
 check(min(scores[:64]),a['prefix_best_score'],tag)
 assert registered(p/'R4/weights'/tag/'best.pt')==a['final_best_sha256']
 pre=(p/'R4/prefix16' if a['mode']=='restart' else parent(a['arch'])/'weights')/tag/'best.pt'
 assert registered(pre)==a['prefix_best_sha256']
 summ.append(dict(id=tag,mode=a['mode'],last_anchor=state['anchor_step'],best=a['final_best_step'],stop=state['step'],cap=state['cap_hit'],best_score=min(scores)))
save(out/'stops.csv',summ)
print('Stop decisions verified:',len(summ),'caps',sum(x['cap'] for x in summ),'beyond 16k',sum(x['best']>16000 for x in summ),flush=True)
archs=['dlinear','itrans','patchtst','tcn','bilstm','gru','lstm']
pairs={k:[] for k in ['new_minus_old','proposed_minus_new','final_minus_prefix16','proposed_minus_final']}
data=[];keys=[];seed_rows=[]
for L in [1,3,6]:
 z=np.load(p/f'totals/L{L}.npz')
 t=z['issue'];n=z['count'];N=int(n.sum());prop=z['proposed']
 assert np.array_equal(t,np.arange(210384,223376-L)) and np.all(n==563)
 def load(file):
  with np.load(file,allow_pickle=False) as v:
   for k,y in [('issue_idx',t),('n_by_issue',n)]:np.testing.assert_array_equal(v[f'L{L}_{k}'],y)
   y=v[f'L{L}_error_total'];assert np.isfinite(y).all() and np.all((0<=y)&(y<=180*n))
   return y
 for arch in archs:
  yy=[]
  for index,seed in enumerate([42,43,44]):
   tag=f'{arch}__s{seed}'
   old=z[arch][index];new=load(parent(arch)/'per_issue'/(tag+'.npz'))
   pre=load(p/'R4/prefix16'/tag/'per_issue.npz') if sel[tag]['mode']=='restart' else new
   fin=load(p/'R4/per_issue'/(tag+'.npz'))
   yy.append((old,new,pre,fin))
   seed_rows.append(dict(lead=L,arch=arch,seed=seed,old=old.sum()/N,parent=new.sum()/N,prefix16=pre.sum()/N,final=fin.sum()/N,delta_same_run=(fin-pre).sum()/N))
  a,b,c,d=np.mean(yy,axis=0)
  data.append(dict(lead=L,arch=arch,old=a.sum()/N,parent=b.sum()/N,prefix16=c.sum()/N,final=d.sum()/N,proposed=prop.sum()/N,delta_same_run=(d-c).sum()/N,gap=(d-prop).sum()/N,ar24=z['ar24'].sum()/N,persistence=z['persistence'].sum()/N))
  for fam,y in zip(pairs,[b-a,prop-b,d-c,prop-d]):
   pairs[fam].append(dict(family=fam,group=arch,lead_h=L,n=N,exposure_hours=len(t),keys=t-t.min(),counts=n,sums=y,difference_deg=y.sum()/N))
save(out/'means.csv',data);save(out/'per_seed.csv',seed_rows)
for rnd in [3,4]:
 for suffix,rr in [('means',data),('seeds',seed_rows)]:
  for row in rows(p/'reference'/f'R{rnd}_{suffix}.csv'):
   x,=[y for y in rr if all(str(y[k])==row[k] for k in ['lead','arch']+(['seed'] if suffix=='seeds' else []))]
   for k in ['old','new'] if rnd==3 else ['parent','prefix16','final','delta_same_run']:
    check(x['parent' if k=='new' else k],row[k],(k,row['arch'],row['lead']))
   if suffix=='means':
    for k in ['proposed','ar24','persistence']:check(x[k],row[k],k)
print('Per-issue checks passed',len(data),len(seed_rows),flush=True)
stats=[]
for fam,v in pairs.items():
 rnd=3 if fam in ['new_minus_old','proposed_minus_new'] else 4
 gold=[r for r in rows(p/'reference'/f'R{rnd}_paired.csv') if r['family']==fam]
 assert len(gold)==63
 for days in (7,14,28):
  for x in bootstrap_family(v,days,200000,20261203):
   r,=[y for y in gold if y['group']==x['group'] and int(y['lead_h'])==x['lead_h'] and int(y['block_days'])==days]
   for k in ('n','blocks_with_pairs','B_usable','exceedances','p_centered','holm_p','ci95_low','ci95_high','difference_deg'):
    check(x[k],r[k],(fam,k,x['group'],days))
   stats.append(x)
 print(fam,len(gold),'passed',flush=True)
assert len(stats)==252
save(out/'short_stats.csv',stats)

