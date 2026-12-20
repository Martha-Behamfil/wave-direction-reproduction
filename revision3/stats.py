import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
"""Third revision. Paired analysis using the released calendar blocks and family definitions."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='4'
from common import *
import sys
sys.path.insert(0,str((repo/'code/statistics').resolve()))
from block_bootstrap import bootstrap_family
cfg=read(out/'sensitivity_protocol.json')
def original_run():
    src=read(repo/'data/statistical_inputs/families.json')['families']
    def key(r):
        return tuple(str(r[k]) for k in ['family','lead_h','group','reference','block_days'])
    fields=['family','lead_h','group','reference','n','difference_deg','block_days','calendar_blocks','blocks_with_pairs','B_requested','B_usable','exceedances','p_centered','ci95_low','ci95_high','holm_p']
    rows=[]; detail=[];audit=[]
    for id in ['m5_folds','m5_seasons','west_ecmwf','west_buoys']:
        o=src[id]; ref=repo/o['reference'];f=repo/o['ledger']
        gold={key(r):r for r in csv.DictReader(ref.open(encoding='utf-8-sig')) if r['family'] in o['reference_family']}
        a=np.load(f);tests=[]; ds=[]
        for i,r in enumerate(o['comparisons']):
            sl=slice(*a['offset'][i:i+2]); t,s,c=[a[k][sl] for k in ['key','sums','counts']]
            assert np.sum(c)==r['n'] and abs(s.sum()/c.sum()-r['difference_deg'])<1e-9
            tests.append(dict(**r,keys=t,sums=s,counts=c))
            if r['group']=='ALL' and (id,r['lead_h'],r['reference']) in [('west_ecmwf',360,'ECMWF'),('west_buoys',540,'M0')]:
                for days in o['days']:
                    h=24*days;nb=(r['exposure_hours']-1)//h+1
                    n=np.bincount(t//h,weights=c,minlength=nb); e=np.bincount(t//h,weights=s,minlength=nb)
                    for bi in range(nb):
                        detail.append(dict(dataset=id,lead_h=r['lead_h'],reference=r['reference'],days=days,block=bi+1,pairs=int(n[bi]),mae_difference=e[bi]/n[bi] if n[bi] else '',error_sum=e[bi]))
        assert len(tests)==o['size'] and len(gold)==len(tests)*len(o['days'])
        for days in o['days']:
            z=bootstrap_family(tests,days,cfg['B'],o['seed'])
            for r in z:
                h=gold[key(r)]
                for k in fields[4:]:ds.append(abs(float(h[k])-float(r[k])))
                rows.append({k:r[k] for k in fields})
        print(id,len(gold),max(ds),flush=True)
        assert max(ds)<1e-8
        audit.append(dict(id=id,rows=len(gold),max_abs_discrepancy=max(ds),sha256_input=sha(f),sha256_reference=sha(ref)))
    save(out/'reference_check.json',audit)
    writecsv(out/'replayed_statistics.csv',rows)
    writecsv(out/'calendar_block_details.csv',detail)
    writecsv(out/'table10_intervals.csv',[r for r in rows if r['family'].startswith('M5_')])
    writecsv(out/'table11_key_comparisons.csv',[r for r in rows if r['group']=='ALL' and (r['lead_h'],r['reference']) in [(360,'ECMWF'),(540,'M0')]])
def sensitivity():
    ans=[]
    for reg in ['west','scs','buoy']:
        rr='west' if reg=='buoy' else reg
        for cmp in cfg['comparisons']:
            tests=[]
            arm,ref=cmp.split('-')
            for L in cfg['leads']:
                w=np.load(out/f'{rr}_L{L}_fit.npz')
                lam,orig=w['lam'][cfg['test_arms'].index(arm)],w['lam'][0]
                a=np.load(out/(f'buoy_L{L}.npz' if reg=='buoy' else f'{reg}_L{L}_sums.npz'))
                chosen=arm
                if lam==orig:
                    assert np.max(abs(a[arm]-a['original']))<1e-5
                    chosen='original'
                def add(group,t,s,n):
                    assert np.array_equal(t,np.arange(len(t))) and np.all(n>=0)
                    tests.append(dict(dataset=reg,contrast=cmp,lead_h=L,group=group,penalty=lam,original_penalty=orig,n=n.sum(),difference_deg=s.sum()/n.sum(),exposure_hours=len(t),keys=t,sums=s,counts=n))
                if reg=='buoy':
                    d=err(a[chosen],a['obs'])-err(a[ref],a['obs'])
                    for i,g in enumerate(['ALL']+list(a['stations'])):
                        mask=a['mask'].copy()
                        if i:mask&=np.arange(5)==i-1
                        add(str(g),a['target_rows']-a['target_rows'][0],np.where(mask,d,0).sum(1),mask.sum(1))
                else:
                    add('ALL',a['issue_idx']-a['issue_idx'][0],a[chosen]-a[ref],a['count'])
            assert len(tests)==(42 if reg=='buoy' else 7)
            for days in cfg['days']:
                block=bootstrap_family(tests,days,cfg['B'],cfg['seed'])
                assert all(x['holm_p']==1 and x['difference_deg']==0 for x in block if ref=='original' and x['penalty']==x['original_penalty'])
                ans.extend(block)
                print(reg,cmp,days,len(block),flush=True)
    assert len(ans)==672
    writecsv(out/'sensitivity_paired.csv',ans)
    writecsv(out/'buoy540_paired.csv',[r for r in ans if r['dataset']=='buoy' and r['lead_h']==540])
if __name__=='__main__':
    original_run()
    sensitivity()
    print('PASS')

