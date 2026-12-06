"""Optional, read-only feature/time-axis acceleration for the approved training code."""
import json
import os
from pathlib import Path
import numpy as np
from feature_cache import H10Cache

_CACHE = None

def get_cache():
    global _CACHE
    if _CACHE is None:
        c = json.loads(Path(os.environ["OE_H10_CACHE_CONFIG"]).read_text(encoding="utf-8"))
        _CACHE = H10Cache(c["root"], c["total_rows"], c["points"], c["features"],
                          c["block_rows"], c["signature"])
    return _CACHE

def combine(times, points, slow11):
    t = np.asarray(times, dtype=np.int64)
    F = get_cache().gather(t, points)
    return np.concatenate([F, slow11[t]], axis=1)

def load_clock():
    f = Path(os.environ["OE_AXIS_CLOCK"])
    z = np.load(f, allow_pickle=False)
    c = json.loads(Path(os.environ["OE_H10_CACHE_CONFIG"]).read_text(encoding="utf-8"))
    assert str(z["source_signature"]) == c["signature"], "Time-axis source signature mismatch"
    doy, hour = z["doy"], z["hour"]
    assert len(doy) == len(hour) == c["total_rows"]
    z.close()
    return doy, hour
