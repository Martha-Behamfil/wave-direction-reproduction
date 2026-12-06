"""Build the h10 cache from the South China Sea arrays in PROJECT/e2_data.

Example: python code/dl_short_residual/build_cache.py --project scs_work --cache scs_work/h10_cache
Requires Windows, about 175 GB of cache space and at least 12 GiB initially available RAM.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import argparse,gc,hashlib,inspect,json,msvcrt,shutil,sys,time
import numpy as np
import psutil
from feature_cache import H10Cache

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while x:=f.read(8*1024*1024):h.update(x)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',required=True);ap.add_argument('--cache',required=True)
    args=ap.parse_args();project=Path(args.project).resolve();dest=Path(args.cache).resolve()
    dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/'builder.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    started=time.time();state={'pid':os.getpid(),'project':str(project),'status':'starting'}
    def save(status,**extra):
        state.update(status=status,updated=time.time(),elapsed=time.time()-started,**extra)
        tmp=dest/'state.tmp';tmp.write_text(json.dumps(state,indent=2),encoding='utf-8');tmp.replace(dest/'state.json')
    try:
        shape=np.load(project/'e2_data/feat.npy',mmap_mode='r').shape
        payload=shape[0]*shape[1]*347*4
        committed=sum(p.stat().st_size for p in dest.glob('block_*.npy') if p.with_suffix('.json').exists())
        if shutil.disk_usage(dest).free < max(0,payload-committed)+8*1024**3:
            save('insufficient_disk',expected_payload=payload,free=shutil.disk_usage(dest).free)
            raise SystemExit('Not enough free disk space for the h10 cache.')
        if psutil.virtual_memory().available<12*1024**3:
            save('insufficient_memory',available=psutil.virtual_memory().available)
            raise SystemExit('At least 12 GiB of available RAM is required.')
        # This process is a data builder; it never changes or launches an existing training run.
        os.environ.pop('OE_H10_CACHE_CONFIG',None);os.environ.pop('OE_AXIS_CLOCK',None)
        os.environ['PAPER_SCS_WORK']=str(project)
        os.environ['PAPER_SCS_AXIS']=str(project/'e2_data')
        import _tx_common as tx
        assert Path(tx.D).resolve()==(project/'e2_data').resolve(),'Project path does not match _tx_common.D'
        save('loading_original_axis');ax=tx.load_axis()
        assert len(ax['doy'])==ax['T']==shape[0]
        source={"feat":sha(project/'e2_data/feat.npy'),"year":sha(project/'e2_data/year.npy'),
                "predictor":sha(inspect.getfile(type(ax['p']))),
                "doy_hour":hashlib.sha256(ax['doy'].tobytes()+ax['hour'].tobytes()).hexdigest()}
        for name in ('grid_meta.npz','m0_table.npz','eof_basis_h10.npz'):
            source[name]=sha(Path(ax['p'].model_dir)/name)
        signature=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()
        cfg=dict(root=str(dest),total_rows=ax['T'],points=ax['n'],features=347,block_rows=512,
                 signature=signature,context=168,numpy_build_version=np.__version__,source=source)
        (dest/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
        cache=H10Cache(dest,ax['T'],ax['n'],347,512,signature,create=True)
        count=(ax['T']+511)//512
        def build(bi):
            if cache.ready(bi):return
            first,last=bi*512,min((bi+1)*512,ax['T']);lo=max(0,first-168)
            win=dict(doy=ax['doy'][lo:last],hour=ax['hour'][lo:last],u=ax['_u'][lo:last],v=ax['_v'][lo:last],
                     true={k:v[lo:last] for k,v in ax['_true'].items()})
            F=ax['p'].build_feats(win,0,'h10');cache.write_block(bi,F[first-lo:last-lo]);del F,win;gc.collect()
        rng=np.random.default_rng(909);cases=[]
        for name,anchor in [('adjacent',300),('year_boundary',8760),('train_val',ax['tr_hi']),('val_test',ax['te_lo'])]:
            t=anchor+rng.integers(-70,71,256);p=rng.integers(0,ax['n'],256);cases.append((name,t,p))
        for bi in sorted({int(i) for _,t,_ in cases for i in t//512}):build(bi)
        direct,_=tx.make_build_aux(ax);checks=[]
        for name,t,p in cases:
            a=time.perf_counter();old=direct(t,p)[:,:347];old_s=time.perf_counter()-a
            a=time.perf_counter();new=cache.gather(t,p);new_s=time.perf_counter()-a
            delta=float(np.nanmax(np.abs(old-new)))
            good=np.array_equal(np.isfinite(old),np.isfinite(new)) and delta<1e-4
            rec=dict(case=name,max_abs_delta=delta,passed=bool(good),original_s=old_s,cached_s=new_s)
            checks.append(rec);print(json.dumps(rec),flush=True)
            assert good,rec
        (dest/'pilot_equivalence.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
        for bi in range(count):
            build(bi)
            if bi%20==0:
                n=sum(cache.ready(i) for i in range(count));save('building',committed=n,total=count)
                print(f'cache {n}/{count}, elapsed={time.time()-started:.1f}s',flush=True)
        cache.close();save('complete',committed=count,total=count,checks=checks)
        print('H10 CACHE COMPLETE; original training sources untouched',flush=True)
    except Exception as e:
        save('failed',error_type=type(e).__name__,error=str(e)[:1500]);raise

if __name__=='__main__':main()
