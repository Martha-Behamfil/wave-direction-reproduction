# -*- coding: utf-8 -*-
'R3 common.'
import os, sys, json, hashlib, datetime, io, time
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("PAPER_SCS_WORK", "./scs_work")).resolve()
R1 = str(WORK)
R3 = str(WORK/"round3")
RUNS = str(WORK/"round3/runs")
OUT = str(WORK/"round3/out")
NEW = str(ROOT/"model_assets/scs_preprocessing")
PROTO = str(ROOT/"configs/dl_shared")
CACHE_DIR = str(Path(os.environ.get("PAPER_H10_CACHE",WORK/"h10_cache")).resolve())
H10TOOL = str(ROOT/"code/dl_short_residual")
T2CODE = str(ROOT/"code/dl_shared")
GPUQ = str(WORK/"queue")
SRC_PRED = str(ROOT/"model_assets/scs_feature_source/src")

def setup_paths():
    sys.path[:0] = [H10TOOL, T2CODE, str(ROOT/"code/dl_current"),str(ROOT/"examples/dl_checkpoint_replay")]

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
    return json.load(open(os.path.join(PROTO,"protocol.json"), encoding="utf-8"))

def get_cache():
    from feature_cache import H10Cache
    c = json.load(open(os.environ.get("PAPER_H10_CONFIG",os.path.join(CACHE_DIR, "config.json")), encoding="utf-8"))
    return H10Cache(CACHE_DIR, c["total_rows"], c["points"], c["features"], c["block_rows"], c["signature"]), c
