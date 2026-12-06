"""Decode the354 already-QC'ed public3h/360h files; no network or fitting."""
from pathlib import Path
import hashlib,json,csv,datetime
import numpy as np
import eccodes as ec

R=Path(__file__).resolve().parents[1]
D=R/'ecmwf_extra_leads_20261105'
A=Path('local_inputs/P028/oe_control_training')
DATA=A/'newregion_data/task_external'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    q=p.with_suffix('.part');q.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8');q.replace(p)
def decode(path,coords,issue,L):
    found=[];metadata={}
    with path.open('rb') as f:
        while True:
            g=ec.codes_grib_new_from_file(f)
            if g is None:break
            try:
                if int(ec.codes_get(g,'paramId'))!=140230:continue
                assert int(ec.codes_get(g,'dataDate'))==int(issue)
                assert int(ec.codes_get(g,'dataTime'))==0
                assert int(ec.codes_get(g,'endStep'))==L
                metadata={}
                for key in ('dataDate','dataTime','endStep','shortName','paramId','gridType','Ni','Nj','dataType','marsStream','edition'):
                    try:metadata[key]=ec.codes_get(g,key)
                    except ec.CodesInternalError:metadata[key]=None
                values={}
                for station,(lat,lon) in coords.items():
                    point=ec.codes_grib_find_nearest(g,float(lat),float(lon)%360,is_lsm=False,npoints=1)[0]
                    value=float(point['value']);assert np.isfinite(value) and 0<=value<=360,(path,station,point)
                    values[station]={k:float(point[k]) for k in ('lat','lon','value','distance')}
                    values[station]['index']=int(point['index'])
                found.append(values)
            finally:ec.codes_release(g)
    assert len(found)==1,(path,len(found))
    return found[0],metadata

def main():
    state=read(D/'download_state.json');items=state['items']
    assert len(items)==354 and all(x['status']=='verified' for x in items)
    coords=read(DATA/'coords/station_coords.json')['stations']
    old=np.load(DATA/'ecmwf/station_values_v2.npz',allow_pickle=False)
    # Source-level decoder cross-check against the accepted8lead extraction.
    oldissues=[str(x)[:8] for x in old['issues']];oldleads=old['leads'].tolist()
    source=R.parent/'OE_manuscript_20261011/first_revision/download_handoff_v2_20261102/ECMWF_additional_fields/ecmwf_wave'
    checks=[]
    for issue,L in [('20260314',6),('20260322',120),('20260408',48)]:
        p=source/issue/f'{issue}000000-{L}h-wave-fc.grib2'
        got,meta=decode(p,coords,issue,L)
        for st in coords:
            reference=float(old[st][oldissues.index(issue),oldleads.index(L)])
            delta=abs((got[st]['value']-reference+180)%360-180)
            assert delta<1e-4,(st,issue,L,delta,got[st],reference)
            checks.append(dict(issue=issue,lead=L,station=st,delta_deg=delta))
    write(D/'decoder_crosscheck.json',dict(status='passed',checks=checks,max_delta_deg=max(x['delta_deg'] for x in checks),code_sha256=sha(Path(__file__))))
    issues=sorted({x['issue'] for x in items});assert issues==oldissues
    leads=[3,360];arrays={st:np.full((len(issues),2),np.nan) for st in coords};rows=[]
    for n,x in enumerate(items):
        issue,L=x['issue'],x['lead_h'];p=D/f'{issue}000000-{L}h-wave-fc.grib2'
        assert sha(p)==x['qc']['sha256'],p
        got,meta=decode(p,coords,issue,L)
        for st,v in got.items():
            arrays[st][issues.index(issue),leads.index(L)]=v['value']
            rows.append(dict(issue=issue,lead=L,station=st,**v,metadata=meta,source_sha256=x['qc']['sha256']))
        if (n+1)%30==0:print('DECODE',n+1,len(items),flush=True)
    assert len(rows)==1770 and all(np.isfinite(a).all() for a in arrays.values())
    with (D/'station_values_extra.npz').open('wb') as f:np.savez_compressed(f,issues=np.array(issues),leads=np.array(leads),**arrays)
    write(D/'station_extraction.json',dict(status='354_files_1770_values_verified',files=354,station_values=len(rows),records=rows,
          rule='ecCodes geometric nearest regular0.25degree gridpoint; no interpolation or ocean-search substitution; mwd FROM convention unchanged',
          decoder_crosscheck_sha256=sha(D/'decoder_crosscheck.json'),station_values_sha256=sha(D/'station_values_extra.npz'),source_sha256=sha(Path(__file__))))
    print('EXTRACTION COMPLETE',flush=True)
if __name__=='__main__':main()
