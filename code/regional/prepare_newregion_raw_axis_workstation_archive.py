"""Canonical raw regional input axis; no fitted statistics, future fill or model training."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import json,hashlib,zipfile,time,msvcrt
import numpy as np,xarray as xr
from fullwindow_v2_core import calendar_coordinates
R=Path(__file__).resolve().parents[1]
D=Path('local_inputs/P019/newregion_axis_v1')
D.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):
    q=p.with_suffix('.part');q.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8');q.replace(p)
lock=(D/'prepare.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
def datasets(archive,key,digest):
    out=D/'streams'/key/digest[:16];out.mkdir(exist_ok=True,parents=True);result={}
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for i,n in enumerate([n for n in z.namelist() if n.endswith('.nc')]):
            p=out/f'stream_{i}.nc'
            if not p.exists():
                temp=p.with_suffix('.part');temp.write_bytes(z.read(n));temp.replace(p)
            ds=xr.open_dataset(p).sortby('latitude',ascending=False).sortby('longitude')
            role='wind' if 'u10' in ds else 'wave'
            assert role not in result;result[role]=ds
    assert set(result)=={'wind','wave'};return result
reg=read(R/'newregion_month_registry.json');first=reg['months']['201901'];digest=sha(Path(first['archive']))
ds=datasets(first['archive'],'201901',digest);wv=ds['wave']
lat=wv.latitude.values.copy();lon=wv.longitude.values.copy();mask=np.isfinite(wv.swh.values).any(0)
for x in ds.values():x.close()
jj,ii=np.where(mask);points=len(jj)
origin=np.datetime64('2019-01-01T00','h');end=np.datetime64('2026-07-01T00','h');T=int((end-origin)/np.timedelta64(1,'h'))
assert T==65712 and mask.shape==(19,31)
cfg=dict(version='newregion_raw_axis_v1',origin=str(origin),end_exclusive=str(end),T=T,points=points,
    channels=['mwd_sin','mwd_cos','u10','v10','mdww_sin','mdww_cos','mdts_sin','mdts_cos'],
    mask_source='201901 training-month swh finite at least once; no validation/test-derived ocean mask',mask_archive_sha256=digest,
    wind_mapping='Exact coincident quarter-degree wind cells at half-degree wave coordinates; no angular interpolation',
    source_pinning='First accepted source for a committed month remains pinned, additional sources never silently overwrite it',
    missing_policy='Unloaded months remain NaN and are separately identified; no fitted parameters or imputation')
if (D/'config.json').exists():assert read(D/'config.json')==cfg
else:
    write(D/'config.json',cfg)
    np.savez_compressed(D/'grid.npz',latitude=lat,longitude=lon,ocean=mask,row=jj,col=ii,point_latitude=lat[jj],point_longitude=lon[ii])
    feat=np.lib.format.open_memmap(D/'feat.npy',mode='w+',dtype=np.float32,shape=(T,points,8));feat[:]=np.nan;feat.flush();del feat
    doy,hour=calendar_coordinates(str(origin),np.arange(T));clock=origin+np.arange(T)*np.timedelta64(1,'h')
    year=clock.astype('datetime64[Y]').astype(np.int64)+1970
    np.save(D/'year.npy',year);np.savez_compressed(D/'axis_clock.npz',doy=doy,hour=hour,origin=np.array(str(origin)))
feat=np.load(D/'feat.npy',mmap_mode='r+')
state=read(D/'state.json') if (D/'state.json').exists() else dict(months={},source_code_sha256=sha(Path(__file__)))
while True:
    reg=read(R/'newregion_month_registry.json')
    for key,rec in sorted(reg['months'].items()):
        if key in state['months']:continue
        p=Path(rec['archive']);digest=sha(p)
        if 'sha256' in rec:assert digest==rec['sha256']
        ds=datasets(p,key,digest);wind,wave=ds['wind'],ds['wave']
        try:
            tw='valid_time' if 'valid_time' in wave.coords else 'time';tu='valid_time' if 'valid_time' in wind.coords else 'time'
            ct=wave[tw].values.astype('datetime64[h]');cu=wind[tu].values.astype('datetime64[h]')
            assert np.array_equal(ct,cu) and np.all(np.diff(ct)==np.timedelta64(1,'h'))
            assert np.array_equal(wave.latitude.values,lat) and np.array_equal(wave.longitude.values,lon)
            wind=wind.sel(latitude=lat,longitude=lon)
            assert np.array_equal(wind.latitude.values,lat) and np.array_equal(wind.longitude.values,lon)
            data=np.full((len(ct),points,8),np.nan,np.float32)
            for v,j in [('mwd',0),('mdww',4),('mdts',6)]:
                a=wave[v].values[:,mask].astype(np.float64);r=np.deg2rad(a)
                data[:,:,j]=np.sin(r).astype(np.float32);data[:,:,j+1]=np.cos(r).astype(np.float32)
                good=np.isfinite(a);back=np.rad2deg(np.arctan2(data[:,:,j].astype(float),data[:,:,j+1].astype(float)))%360
                assert np.abs((back[good]-a[good]+180)%360-180).max()<1e-4
                assert np.array_equal(np.isfinite(data[:,:,j]),good)
            data[:,:,2]=wind.u10.values[:,mask];data[:,:,3]=wind.v10.values[:,mask]
            rows=((ct-origin)/np.timedelta64(1,'h')).astype(np.int64)
            assert np.array_equal(rows,np.arange(rows[0],rows[-1]+1)) and rows[0]>=0 and rows[-1]<T
            feat[rows]=data;feat.flush()
            state['months'][key]=dict(archive=str(p),sha256=digest,source_status=rec['status'],rows=[int(rows[0]),int(rows[-1])],
                n_hours=len(rows),finite_by_channel=np.isfinite(data).sum((0,1)).astype(int).tolist())
            write(D/'state.json',state);print('RAW MONTH COMMITTED',key,flush=True)
        finally:
            for x in ds.values():x.close()
    train=[f'{y}{m:02d}' for y in range(2019,2024) for m in range(1,13)];val=[f'2024{m:02d}' for m in range(1,13)]
    ready=all(k in state['months'] for k in train+val)
    marker=dict(status='raw_axis_building' if not ready else 'train_validation_raw_inputs_ready',committed_months=len(state['months']),train_months=sum(k in state['months'] for k in train),
                validation_months=sum(k in state['months'] for k in val),T=T,points=points,formal_model_fitted=False)
    write(R/'newregion_raw_axis_status.json',marker)
    if ready and not (D/'training_validation_source_freeze.json').exists():
        pin={k:state['months'][k] for k in train+val};write(D/'training_validation_source_freeze.json',dict(config=cfg,months=pin,source_code_sha256=state['source_code_sha256']))
    if len(state['months'])==90:break
    time.sleep(60)
