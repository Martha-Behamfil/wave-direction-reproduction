# -*- coding: utf-8 -*-
"""T4 shared helpers (read-only on all existing files)."""
import os, json, hashlib
import numpy as np
import pandas as pd
import xarray as xr

ROOT = 'local_inputs/P067/lunwen_xiugai'
OUTD = os.path.join(ROOT, '_second_revision_R2_20261201', 'T4_M5_four_folds')
E1 = os.path.join(ROOT, 'e1_results')
DATA = 'local_inputs/P068/data'
WAVES = os.path.join(DATA, 'WAVES')
WIND = os.path.join(DATA, 'WIND')
DIRS = ['mwd', 'mdww', 'mdts']

def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 22), b''):
            h.update(ch)
    return h.hexdigest()

def circ_err(p, a):
    d = np.abs(p - a) % 360
    return np.where(d <= 180, d, 360 - d)

def time_axis(pairs):
    """Replicate load_pair() time intersection (e1_full_v2.py L108-128) without loading data arrays.
    Returns dict(doy, hour, year, month, times) per concatenated row, plus per-part sizes."""
    parts = []
    for (yy, hh) in pairs:
        fw = os.path.join(WAVES, f'{yy}_{hh}_waves.nc')
        fu = os.path.join(WIND, f'{yy}_{hh}_wind.nc')
        with xr.open_dataset(fw) as ds:
            t = pd.DatetimeIndex(ds['time'].values)
        with xr.open_dataset(fu) as du:
            tk = 'valid_time' if 'valid_time' in du.dims else 'time'
            tu = pd.DatetimeIndex(du[tk].values)
        _, isel, iu = np.intersect1d(t.values, tu.values, return_indices=True)
        ti = t[isel]
        parts.append(pd.DataFrame({'doy': ti.dayofyear.values.astype(float), 'hour': ti.hour.values.astype(float),
                                   'year': ti.year.values, 'month': ti.month.values, 'dayofmonth': ti.day.values,
                                   'times': ti.values, 'part': f'{yy}_{hh}'}))
    df = pd.concat(parts, ignore_index=True)
    # absolute hourly index from 2001-01-01 00:00 (e2 axis convention, ANCHOR 2025-01-01 = 210384)
    t0 = pd.Timestamp('2001-01-01 00:00')
    df['abs_idx'] = ((pd.to_datetime(df['times']) - t0) / pd.Timedelta(hours=1)).astype(np.int64)
    return df

# ---- verbatim copy of paired_block_stats (from _m5_ws_main.py L25-59 == _a5v3_wind_tool_20261104/01_tools/paired_block_statistics.py) ----
def weighted_block_totals(diff, blocks):
    diff = np.asarray(diff, dtype=np.float64)
    blocks = np.asarray(blocks)
    assert diff.ndim == 1 and blocks.shape == diff.shape and np.isfinite(diff).all()
    unique, inverse = np.unique(blocks, return_inverse=True)
    return unique, np.bincount(inverse, weights=diff), np.bincount(inverse)

def paired_block_stats(diff, issue_idx, block_hours=168, anchor_idx=210384,
                       nboot=5000, seed=20261104, valid=None):
    diff = np.asarray(diff, dtype=np.float64)
    issue = np.asarray(issue_idx, dtype=np.int64)
    assert issue.shape == diff.shape
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)
        assert mask.shape == issue.shape
        diff, issue = diff[mask], issue[mask]
    assert len(diff) > 0 and np.isfinite(diff).all()
    blocks = (issue - anchor_idx) // block_hours
    ids, sums, counts = weighted_block_totals(diff, blocks)
    assert len(ids) >= 2
    point = float(sums.sum() / counts.sum())
    assert abs(point - float(diff.mean())) < 1e-10
    rng = np.random.default_rng(seed)
    boot = np.empty(nboot, dtype=np.float64)
    for lo in range(0, nboot, 1000):
        hi = min(nboot, lo + 1000)
        ix = rng.integers(0, len(ids), size=(hi - lo, len(ids)))
        boot[lo:hi] = sums[ix].sum(1) / counts[ix].sum(1)
    p = min(1.0, 2 * (min(np.count_nonzero(boot <= 0), np.count_nonzero(boot >= 0)) + 1) / (nboot + 1))
    return dict(mean_difference=point, ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                p_raw_add_one=p, n=int(counts.sum()), n_blocks=len(ids), nboot=nboot,
                block_hours=block_hours, anchor_issue_idx=int(anchor_idx), seed=seed,
                min_resolvable_p=2 / (nboot + 1))

def daily_block_bootstrap(e_ref, e_m5, ok, day_key, nboot=1000, seed=7):
    """Verbatim replication of e1_full_v2.py L433-460 bootstrap (daily blocks, rng default_rng(7))."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(day_key)
    blk_idx = {d: np.where(day_key == d)[0] for d in uniq}
    ok_all = ok
    e6, e7 = e_ref, e_m5
    diffs, m6s, m7s = [], [], []
    for _ in range(nboot):
        sel = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([blk_idx[d] for d in sel])
        okb = ok_all[idx]
        m6s.append(e6[idx][okb].mean()); m7s.append(e7[idx][okb].mean())
        diffs.append(e6[idx][okb].mean() - e7[idx][okb].mean())
    return dict(v6_mae=[float(np.percentile(m6s, 2.5)), float(np.percentile(m6s, 97.5))],
                v7D_mae=[float(np.percentile(m7s, 2.5)), float(np.percentile(m7s, 97.5))],
                gain=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], n_days=int(len(uniq)))
