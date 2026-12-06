# -*- coding: utf-8 -*-
'R4 common.'
import os, sys, json, hashlib, datetime, io, time
sys.stdout.reconfigure(encoding="utf-8")

R1 = 'local_inputs/P007/lunwen_xiugai'                      
R2 = os.path.join(R1, '_second_revision_R2_20261201')                                          
R3 = os.path.join(R2, 'round_3_20261202')                                                
R4 = os.path.join(R2, 'round_4_20261203')                                                
INBOX = os.path.join(R4, "inbox")
R2B = os.path.join(R2, 'round_2_20261202')                                               
SCRIPTS = os.path.join(R4, "scripts"); RUNS = os.path.join(R4, "runs")
OUT = os.path.join(R4, "out"); LOGS = os.path.join(R4, "logs")
T2CODE = os.path.join(R2, 'T2_M0_residual_entry', "code")
H10TOOL = os.path.join(R1, "_h10_tool")
CACHE_DIR = 'local_inputs/P008/h10_cache_v1'
NEW = os.path.join(R3, "inbox")                       
E3 = os.path.join(R3, "runs", "eval3")                
V2 = os.path.join(R3, "runs", "v2")                   
for d_ in (SCRIPTS, RUNS, OUT, LOGS):
    os.makedirs(d_, exist_ok=True)

def setup_paths():
    for p in (R1, T2CODE, H10TOOL, SCRIPTS, os.path.join(R1, "_evalv2_tool"), R2B + r"\scripts", os.path.join(R3, "scripts")):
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
    for _ in range(8):                       
        try:
            os.replace(tmp, path); return
        except PermissionError:
            time.sleep(1.0)
    os.replace(tmp, path)

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def load_protocol():
    return json.load(open(os.path.join(R2B, "inbox", 'shared_training_protocol', "protocol.json"), encoding="utf-8"))

def get_cache():
    from feature_cache import H10Cache
    c = json.load(open(os.path.join(CACHE_DIR, "config.json"), encoding="utf-8"))
    return H10Cache(c["root"], c["total_rows"], c["points"], c["features"], c["block_rows"], c["signature"]), c
