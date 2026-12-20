import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
def attribution():
    a=np.load(out/'buoy_L540.npz')
    z=np.load(repo/'evidence/west_coast/buoy14_paired_predictions.npz')
    m=a['mask']; base0=a['M0']
    rows=[]
    for arm in ['published','fixed50']:
        x=z['prediction'][:,:,list(z['leads']).index(540)] if arm=='published' else a[arm]
        for source,y in [('buoy',a['obs']),('ERA5',a['era5'])]:
            for i,group in enumerate(['ALL']+list(a['stations'])):
                mask=m.copy()
                if i:mask&=np.arange(5)==i-1
                d=err(x[mask],y[mask])-err(base0[mask],y[mask])
                dx=(x[mask]-base0[mask]+180)%360-180
                dy=(y[mask]-base0[mask]+180)%360-180
                assert np.isfinite(d).all()
                wrong=(dx*dy<0)&(d>0);other=(d>0)&~wrong;improved=d<0
                assert abs(d.mean()-sum(d[r].sum()/len(d) for r in [wrong,other,improved]))<1e-10
                rows.append(dict(arm=arm,reference=source,group=group,n=len(d),mae_change=d.mean(),mean_abs_correction=abs(dx).mean(),fraction_worse=(d>0).mean(),fraction_of_worse_opposite=wrong.sum()/(d>0).sum(),opposite_contribution=d[wrong].sum()/len(d),other_worsening_contribution=d[other].sum()/len(d),improving_contribution=d[improved].sum()/len(d)))
    writecsv(out/'buoy540_decomposition.csv',rows)
def diagnostic():
    with (out/'calendar_block_details.csv').open(encoding='utf-8-sig') as f:a=list(csv.DictReader(f))
    with (out/'table11_key_comparisons.csv').open(encoding='utf-8-sig') as f:b=list(csv.DictReader(f))
    results=[]
    for r in b:
        sub=[x for x in a if x['reference']==r['reference'] and x['days']==r['block_days']]
        m=len(sub);n=np.array([float(x['pairs']) for x in sub]);s=np.array([float(x['error_sum']) for x in sub])
        avg=s[n>0]/n[n>0];t=s.sum()/n.sum()
        assert abs(t-float(r['difference_deg']))<1e-12
        rng=np.random.default_rng(20261201+int(r['block_days'])*100+m)
        weights=rng.multinomial(m,[1/m]*m,size=200000).astype(float)
        nn=weights@n; v=((weights@s)[nn>0])/nn[nn>0]
        assert (abs(v-t)>=abs(t)).sum()==int(r['exceedances'])
        results.append(dict(**r,min_block=avg.min(),max_block=avg.max(),boot_sd=v.std(),tails_left=int((v<=t-abs(t)).sum()),tails_right=int((v>=t+abs(t)).sum())))
    writecsv(out/'block_diagnostic.csv',results)
if __name__=='__main__':attribution();diagnostic()
