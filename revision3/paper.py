"""Compare displayed numbers against the underlying records using their printed precision."""
from pathlib import Path
import re,json,csv,os
from collections import Counter
p=Path(__file__).resolve().parent
out=Path(os.environ.get('WAVE_OUTPUT',p.parent/'output'))/'revision3'
long=out/'long' if os.environ.get('WAVE_REFIT')=='1' else p/'reference'
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as a:return list(csv.DictReader(a))
def table(name):
    global key
    key=name
    return [list(x.values()) for x in rows(p.parent/'reference_tables'/('Table_'+name+'.csv'))]
def check(x,y,places):
    v=float(str(x).replace('−','-').replace('*','').replace(',',''))
    if abs(v-float(y))>0.50001*10**(-places):raise ValueError((key,x,y))
    counts[key]+=1
def numbers(s):return re.findall(r'[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?',s.replace('−','-'))
counts=Counter()
for region,label,lam,orig,low,high in table('6(b)'):
    lead='4320' if label=='180 d' else label.split()[0]
    src=rows(long/('scs_validation_curve.csv' if region=='South China Sea' else 'west_validation_curve.csv'))
    vals={float(x['penalty']):x for x in src if x['lead_h']==lead}
    assert vals[float(lam)]['selected']=='1'
    for x,y in [(orig,float(lam)),(low,.025),(high,50000)]:check(x,vals[y]['validation_mae'],6)
def arch(a):return a.lower().replace('itransformer','itrans')
stats=rows(out/'short_stats.csv')
def group(a,l,f):
    t=[v for v in stats if v['group']==arch(a) and v['lead_h']==l and v['family']==f]
    assert sorted(map(int,[v['block_days'] for v in t]))==[7,14,28]
    return sorted(t,key=lambda x:int(x['block_days']))
means=rows(out/'means.csv')
for lead,a,m,ci in table('7(e)'):
    l=lead.split()[0]
    v,=[x for x in means if x['arch']==arch(a) and x['lead']==l]
    check(m,v['final'],3)
    s=group(a,l,'proposed_minus_final')[0]
    for x,k in zip(numbers(ci),['difference_deg','ci95_low','ci95_high'],strict=True):check(x,s[k],3)
stops={v['id']:v for v in rows(out/'stops.csv')}
for a,params,*ss in table('7(f)'):
    for seed,cell in enumerate(ss,42):
        z=stops[arch(a)+'__s'+str(seed)]
        for x,f in zip(numbers(cell),['best','stop'],strict=True):check(x,z[f],0)
for a,*vals in table('7(g)'):
    for j,v in enumerate(vals):
        s=group(a,['1','3','6'][j%3],['new_minus_old','final_minus_prefix16'][j//3])
        check(v,s[0]['difference_deg'],3)
        assert ('*' in v)==all(float(x['holm_p'])<.05 for x in s),(a,j)
ten=rows(long/'table10_all.csv')
for name,*cells in table('10(c)'):
    tag=name.replace('Fold ','f').replace('Main fold','main').replace('-','–').strip('†')
    for cell,day in zip(cells,['7','14','28'],strict=True):
        x,y,pval,num=numbers(cell)
        item,=[e for e in ten if e['group']==tag and e['block_days']==day]
        check(x,item['ci95_low'],3);check(y,item['ci95_high'],3);check(num,item['blocks_with_pairs'],0)
        assert abs(float(pval)-float(item['holm_p']))<=max(5.01e-9,5.01e-4*float(pval)),(tag,day,pval,item['holm_p'])
        counts[key]+=1
for fold,year,*vals in table('10(d)'):
    item,=[e for e in rows(p/'reference/m5_selection_mwd.csv') if e['fold']==fold.replace('Fold ','f').replace('Main fold','main')]
    for x,L in zip(vals[:3],[1,5,25],strict=True):check(x,item['valMAE_M0base_lam%d.0'%L],6)
    check(vals[-1],item['argmin_M0base_corrected'],0)
    halves=[e for e in rows(p/'reference/m5_validation_by_half.csv') if e['fold']==item['fold']]
    assert [float(e['lambda_value']) for e in halves]==[1,5,25]
    assert [int(e['selected']) for e in halves].count(1)==1
    for e in halves:
        assert e['validation_year']==year
        mean=(float(e['jan_jun_mae_deg'])+float(e['jul_dec_mae_deg']))/2
        assert abs(mean-float(e['equal_half_year_mean_deg']))<1e-9
        assert abs(mean-float(item['valMAE_M0base_lam'+e['lambda_value']]))<1e-9
    selected=min(halves,key=lambda e: float(e['equal_half_year_mean_deg']))
    assert int(selected['selected'])==1 and float(selected['lambda_value'])==float(vals[-1])
for lead,ref,n,d,*values in table('11(b)_continued'):
    for cell,day in zip(values,['7','14','28'],strict=True):
        v,=[x for x in rows(long/'block_diagnostic.csv') if x['lead_h']==lead.split()[0] and x['reference']==ref and x['block_days']==day]
        check(n,v['n'],0);check(d,v['difference_deg'],2)
        pv,b=numbers(cell);check(pv,v['holm_p'],5);check(b,v['blocks_with_pairs'],0)
for ref,model,u,v,w,interval,sd in table('11(g)'):
    item,=[q for q in rows(out/'Table_11g.csv') if q['reference']==ref.split()[0].lower() and q['model']==model]
    for x,k in zip([u,v,w,*numbers(interval),sd],['W1','W2','W3','median','q1','q3','window_boot_sd'],strict=True):check(x,item[k],2)
(out/'table_checks.json').write_text(json.dumps(dict(comparisons=counts,source_long=long.name),indent=2)+'\n',encoding='utf-8')
print('Displayed values verified',dict(counts))

