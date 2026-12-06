# -*- coding: utf-8 -*-
'R2b common.'
import os, sys, json, hashlib, datetime, io
sys.stdout.reconfigure(encoding="utf-8")

R1 = 'local_inputs/P014/lunwen_xiugai'                      
R2 = os.path.join(R1, '_second_revision_R2_20261201')                                          
R2B = os.path.join(R2, 'round_2_20261202')                                               
INBOX = os.path.join(R2B, "inbox")
PROTO = os.path.join(INBOX, 'shared_training_protocol')
SCRIPTS = os.path.join(R2B, "scripts"); RUNS = os.path.join(R2B, "runs")
OUT = os.path.join(R2B, "out"); LOGS = os.path.join(R2B, "logs"); GPUQ = os.path.join(R2B, "gpu_queue")
T2CODE = os.path.join(R2, 'T2_M0_residual_entry', "code")                                        
H10TOOL = os.path.join(R1, "_h10_tool")                                                 
CACHE_DIR = 'local_inputs/P015/h10_cache_v1'                   
SRC_PRED = 'local_inputs/P016/src'

_PF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2b_paths.json")
if os.path.exists(_PF):
    _ov = json.load(io.open(_PF, encoding="utf-8"))
    R2B = _ov.get("R2B", os.path.join(R2, 'round_2_20261202')); R2 = _ov.get("R2", R2); R1 = _ov.get("R1", R1)
    INBOX = os.path.join(R2B, "inbox"); PROTO = os.path.join(INBOX, 'shared_training_protocol')
    SCRIPTS = os.path.join(R2B, "scripts"); RUNS = os.path.join(R2B, "runs")
    OUT = os.path.join(R2B, "out"); LOGS = os.path.join(R2B, "logs"); GPUQ = os.path.join(R2B, "gpu_queue")
    T2CODE = _ov.get("T2CODE", os.path.join(R2, 'T2_M0_residual_entry', "code")); H10TOOL = _ov.get("H10TOOL", os.path.join(R1, "_h10_tool"))
    CACHE_DIR = _ov.get("CACHE_DIR", CACHE_DIR); SRC_PRED = _ov.get("SRC_PRED", SRC_PRED)
for d_ in (SCRIPTS, RUNS, OUT, LOGS, GPUQ):
    os.makedirs(d_, exist_ok=True)

def setup_paths():
    for p in (R1, T2CODE, H10TOOL, SCRIPTS, os.path.join(R1, "_evalv2_tool")):
        if p not in sys.path:
            sys.path.insert(0, p)

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()

def atomic_json(obj, path):
    tmp = path + ".tmp"
    io.open(tmp, "w", encoding="utf-8").write(json.dumps(obj, ensure_ascii=False, indent=1, default=str))
    os.replace(tmp, path)

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def load_protocol():
    return json.load(open(os.path.join(PROTO, "protocol.json"), encoding="utf-8"))

def load_val_list(group):
    'Load val list.'
    p = os.path.join(PROTO, f"validation_{group}.npz")
    import numpy as np
    z = np.load(p, allow_pickle=False)
    d = {k: z[k].copy() for k in z.keys()}
    d["file_sha256"] = sha256_file(p)
    return d

def get_cache():
    'Get cache.'
    from feature_cache import H10Cache
    c = json.load(open(os.path.join(CACHE_DIR, "config.json"), encoding="utf-8"))
    return H10Cache(c["root"], c["total_rows"], c["points"], c["features"], c["block_rows"], c["signature"]), c
