# -*- coding: utf-8 -*-
'R5 common.'
import os, sys, json, hashlib, datetime, io, time
sys.stdout.reconfigure(encoding="utf-8")

R1 = os.path.abspath(os.environ.get("PAPER_SCS_WORK", "./scs_work"))
R2 = os.path.join(R1, '_second_revision_R2_20261201')
R2B = os.path.join(R2, 'round_2_20261202')                       
R3 = os.path.join(R2, 'round_3_20261202')                          
R5 = os.path.join(R2, 'round_5_20261204')                          
INBOX = os.path.join(R5, "inbox")
EXTRACTED = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../configs/short_residual"))
SCRIPTS = os.path.join(R5, "scripts"); RUNS = os.path.join(R5, "runs")
OUT = os.path.join(R5, "out"); LOGS = os.path.join(R5, "logs")
T2CODE = os.path.join(R2, 'T2_M0_residual_entry', "code")
H10TOOL = os.path.join(R1, "_h10_tool")
CACHE_DIR = os.path.abspath(os.environ.get("PAPER_H10_CACHE", os.path.join(R1, "h10_cache")))
T1DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../configs/short_residual"))
for d_ in (SCRIPTS, RUNS, OUT, LOGS):
    os.makedirs(d_, exist_ok=True)

def setup_paths():
    for p in (R1, T2CODE, H10TOOL, SCRIPTS, os.path.join(R1, "_evalv2_tool"), R2B + r"\scripts"):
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

def cache_config_path():
    return os.environ.get("PAPER_H10_CONFIG", os.path.join(CACHE_DIR, "config.json"))

def get_cache():
    from feature_cache import H10Cache
    c = json.load(open(cache_config_path(), encoding="utf-8"))
    return H10Cache(CACHE_DIR, c["total_rows"], c["points"], c["features"], c["block_rows"], c["signature"]), c

ARCHS = ["dlinear", "itrans", "patchtst"]
SEEDS = [42, 43, 44]
LEADS_EVAL = [1, 3, 6]
EXP_VERSION = "r2short_respersist_v1"
TARGET_MODE = "residual_persistence"
