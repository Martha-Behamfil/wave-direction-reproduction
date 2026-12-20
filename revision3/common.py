from pathlib import Path
import numpy as np, json,hashlib,os,csv,io
root=Path(__file__).resolve().parent
repo=root.parent
build=Path(os.environ.get('WAVE_OUTPUT',repo/'output')).resolve()
axes=build/'axes'
wc=root/'models/west'
sc=root/'models/scs'
out=build/'revision3/long'
out.mkdir(exist_ok=True,parents=True)

(out/'sensitivity_protocol.json').write_bytes((root/'sensitivity_protocol.json').read_bytes())
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def save(f,data):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=lambda o:o.item() if isinstance(o,np.generic) else o.tolist()),encoding='utf-8')
    tmp.replace(f)
def writecsv(f,rows):
    with f.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def err(x,y):return np.abs((x-y+180)%360-180)
