"""Bounded, cached ERA5 reads: official Zarr-v2 and public daily NetCDF-CDF2.

Credentials are attached only to the explicitly configured ECMWF host. Public
Google reads use a separate client. Missing objects are errors, never invented
zero-filled scientific observations.
"""
from pathlib import Path
import concurrent.futures,itertools,hashlib,json,struct,threading,time
from urllib.parse import urlparse
import requests
import numpy as np
import numcodecs

class MissingObjectError(RuntimeError):
    pass

class HTTP:
    def __init__(self,cache,token=None,host=None,workers=4):
        self.root=Path(cache);self.root.mkdir(parents=True,exist_ok=True)
        self.token,self.host,self.workers=token,host,workers
        self.local=threading.local();self.bytes=0;self.guard=threading.Lock()
        self.executor=concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    def map(self,func,items):
        futures=[self.executor.submit(func,x) for x in items]
        try:
            for f in futures:yield f.result()
        except BaseException:
            for f in futures:f.cancel()
            concurrent.futures.wait(futures)
            raise
    def session(self):
        if not hasattr(self.local,'session'):self.local.session=requests.Session()
        return self.local.session
    def get(self,url,start=None,length=None):
        public_key=url+(f'#{start}:{length}' if start is not None else '')
        digest=hashlib.sha256(public_key.encode()).hexdigest();p=self.root/(digest+'.bin');meta=self.root/(digest+'.json')
        if p.exists() and meta.exists():
            raw=p.read_bytes();m=json.loads(meta.read_text())
            if len(raw)==m['bytes'] and hashlib.sha256(raw).hexdigest()==m['sha256']:return raw
        headers={'Cache-Control':'no-cache'}
        if self.token:
            assert urlparse(url).hostname==self.host,'Credential origin is not the authorised official host'
            headers['Authorization']='Bearer '+self.token
        if start is not None:headers['Range']=f'bytes={start}-{start+length-1}'
        last=None
        for attempt in range(5):
            try:
                response=self.session().get(url,headers=headers,timeout=(12,90),allow_redirects=False)
                if response.status_code==429:
                    time.sleep(min(60,float(response.headers.get('Retry-After','15'))));continue
                response.raise_for_status()
                raw=response.content
                if start is not None:
                    assert response.status_code==206,'Range must not fall back to an entire global field'
                    assert response.headers.get('Content-Range','').startswith(f'bytes {start}-{start+length-1}/')
                    assert len(raw)==length
                if 'Content-Length' in response.headers:assert len(raw)==int(response.headers['Content-Length'])
                m=dict(url=url,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),etag=response.headers.get('ETag'))
                suffix=f'.part.{threading.get_ident()}'
                tmp=p.with_suffix(suffix);tmp.write_bytes(raw);tmp.replace(p)
                tmp=meta.with_suffix(suffix);tmp.write_text(json.dumps(m));tmp.replace(meta)
                with self.guard:self.bytes+=len(raw)
                return raw
            except Exception as exc:
                last=exc
                if isinstance(exc,requests.HTTPError) and response.status_code in (401,403,404):break
                if isinstance(exc,(requests.ConnectionError,requests.Timeout)):
                    # Replace a stale pooled TLS/proxy connection, keeping TLS
                    # certificate verification enabled on every retry.
                    if hasattr(self.local,'session'):
                        self.local.session.close();del self.local.session
                time.sleep(min(16,2**attempt))
        code=getattr(getattr(last,'response',None),'status_code',None)
        if code==404:raise MissingObjectError(f'Object absent: {urlparse(url).hostname}{urlparse(url).path}') from None
        raise RuntimeError(f'HTTP read failed: {urlparse(url).hostname}{urlparse(url).path} status={code} {type(last).__name__}') from None


class Zarr2:
    def __init__(self,base,http,metadata=None,missing_chunk_proof=None):
        self.base,self.http=base.rstrip('/'),http
        self.meta=metadata if metadata is not None else json.loads(http.get(self.base+'/.zmetadata'))['metadata']
        self.missing_chunk_proof=missing_chunk_proof
        self.confirmed_missing=set()
        assert self.meta['.zgroup']['zarr_format']==2
    def keys(self):return [k[:-8] for k in self.meta if k.endswith('/.zarray')]
    def read(self,var,indices):
        m=self.meta[var+'/.zarray'];assert not m.get('filters')
        assert m['zarr_format']==2 and len(indices)==len(m['shape'])
        ix=[np.asarray(a,dtype=np.int64) for a in indices]
        assert all(a.ndim==1 and len(a)>0 and a.min()>=0 and a.max()<n for a,n in zip(ix,m['shape']))
        out=np.empty(tuple(map(len,ix)),dtype=m['dtype']);filled=np.zeros(out.shape,bool)
        chunks=m['chunks'];codec=numcodecs.get_codec(m['compressor']) if m['compressor'] else None
        combinations=list(itertools.product(*[np.unique(a//c) for a,c in zip(ix,chunks)]))
        def get(b):
            separator=m.get('dimension_separator','.')
            try:
                if (var,b) in self.confirmed_missing:raise MissingObjectError('Previously confirmed absent object')
                raw=self.http.get(self.base+'/'+var+'/'+separator.join(map(str,b)))
            except MissingObjectError:
                # Format-2 permits implicit fill chunks. Accept one only for the
                # actual requested cells independently proved structurally NaN.
                if not (m['fill_value']=='NaN' and self.missing_chunk_proof is not None and self.missing_chunk_proof(var,b,ix,chunks)):
                    raise
                self.confirmed_missing.add((var,b))
                return b,np.full(chunks,np.nan,dtype=m['dtype'])
            raw=codec.decode(raw) if codec else raw
            array=np.frombuffer(raw,dtype=m['dtype'])
            assert array.size==np.prod(chunks),'Unexpected edge chunk encoding'
            return b,array.reshape(chunks,order=m['order'])
        def assign(iterator):
            for b,a in iterator:
                pos=[np.flatnonzero(v//c==bi) for v,c,bi in zip(ix,chunks,b)]
                local=[v[p]-bi*c for v,p,c,bi in zip(ix,pos,chunks,b)]
                out[np.ix_(*pos)]=a[np.ix_(*local)];filled[np.ix_(*pos)]=True
        if hasattr(self.http,'map'):assign(self.http.map(get,combinations))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.http.workers) as pool:assign(pool.map(get,combinations))
        assert filled.all()
        return out
    def coordinate(self,var):
        m=self.meta[var+'/.zarray'];assert len(m['shape'])==1
        return self.read(var,[np.arange(m['shape'][0])])


DTYPES={1:np.dtype('i1'),2:np.dtype('S1'),3:np.dtype('>i2'),4:np.dtype('>i4'),5:np.dtype('>f4'),6:np.dtype('>f8')}
class CDF2Header:
    def __init__(self,raw):
        self.raw,self.pos=raw,0
        assert raw[:4]==b'CDF\x02','Only classic NetCDF 64-bit-offset format is handled here'
        self.pos=4;self.num_records=self.u32()
        tag,n=self.u32(),self.u32();assert tag in (0,10)
        self.dimensions=[(self.string(),self.u32()) for _ in range(n)]
        self.global_attrs=self.attrs();tag,n=self.u32(),self.u32();assert tag in (0,11)
        self.variables={}
        for _ in range(n):
            name=self.string();nd=self.u32();dims=[self.u32() for _ in range(nd)];attrs=self.attrs();kind=self.u32();vsize=self.u32();begin=self.u64()
            shape=[self.dimensions[d][1] or self.num_records for d in dims]
            self.variables[name]=dict(shape=shape,dim_names=[self.dimensions[d][0] for d in dims],attrs=attrs,
                dtype=DTYPES[kind],vsize=vsize,begin=begin,record=bool(dims and self.dimensions[dims[0]][1]==0))
        self.record_stride=sum(v['vsize'] for v in self.variables.values() if v['record'])
    def u32(self):
        a=struct.unpack_from('>I',self.raw,self.pos)[0];self.pos+=4;return a
    def u64(self):
        a=struct.unpack_from('>Q',self.raw,self.pos)[0];self.pos+=8;return a
    def string(self):
        n=self.u32();a=self.raw[self.pos:self.pos+n].decode();self.pos+=(n+3)//4*4;return a
    def attrs(self):
        tag,n=self.u32(),self.u32();assert tag in (0,12);result={}
        for _ in range(n):
            name=self.string();kind=self.u32();count=self.u32();d=DTYPES[kind];size=count*d.itemsize
            a=self.raw[self.pos:self.pos+size];self.pos+=(size+3)//4*4
            if kind==2:value=a.decode()
            else:
                v=np.frombuffer(a,dtype=d);value=v[0].item() if count==1 else v.copy()
            result[name]=value
        return result


class DailyCDF2:
    def __init__(self,url,http):
        self.url,self.http=url,http
        self.header=CDF2Header(http.get(url,0,16384))
    def coordinate(self,name):
        v=self.header.variables[name];assert not v['record'] and len(v['shape'])==1
        n=int(np.prod(v['shape']));return np.frombuffer(self.http.get(self.url,v['begin'],n*v['dtype'].itemsize),dtype=v['dtype']).copy()
    def read(self,name,ti,lat_indices,lon_indices):
        v=self.header.variables[name];assert v['dim_names']==['time','latitude','longitude']
        shape=v['shape'];size=v['dtype'].itemsize;lat=np.asarray(lat_indices);lon=np.asarray(lon_indices)
        assert np.all(np.diff(lat)>0) and np.all(np.diff(lon)>0)
        a,b=int(lat.min()),int(lat.max());c,d=int(lon.min()),int(lon.max())
        span=(b-a)*shape[2]+d-c+1
        def get(t):
            record_step=self.header.record_stride if v['record'] else shape[1]*shape[2]*size
            off=v['begin']+int(t)*record_step+(a*shape[2]+c)*size
            raw=self.http.get(self.url,off,span*size)
            x=np.frombuffer(raw,dtype=v['dtype'])
            index=(lat-a)[:,None]*shape[2]+(lon-c)[None,:]
            x=x[index];attrs=v['attrs'];missing=np.zeros(x.shape,bool)
            for k in ('_FillValue','missing_value'):
                if k in attrs:missing|=x==attrs[k]
            value=x.astype(np.float64)*attrs.get('scale_factor',1)+attrs.get('add_offset',0)
            value[missing]=np.nan
            return value
        if hasattr(self.http,'map'):return np.stack(list(self.http.map(get,ti)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.http.workers) as pool:return np.stack(list(pool.map(get,ti)))
