# -*- coding: utf-8 -*-
"""C2 step 5: NDBC five US stations — direction convention, spectral-mean construction formula, counts, evidence.
Read-only. Outputs C2_ndbc_counts.csv, C2_ndbc_evidence.json."""
import os, sys, json, hashlib
from collections import defaultdict
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
ROOT = 'local_inputs/P045/lunwen_xiugai'
NB = os.path.join(ROOT, 'Buoy observations', "NDBC"); QD = os.path.join(ROOT, "_era5_ascii", "obs_qc")
OUTD = os.path.join(ROOT, '_second_revision_R2_20261201', 'round_2_20261202', "out", "C2_datawell")
MISS = {99.0, 99.9, 999.0, 9999.0}
ST = {"46013": (38.242, -123.301), "46042": (36.750, -122.424), "46059": (38.067, -129.895), "46025": (33.765, -119.077), "46026": (37.750, -122.838)}
def cerr(p, a):
    d = np.abs(np.asarray(p, np.float64) - np.asarray(a, np.float64)) % 360.0
    return np.where(d <= 180, d, 360 - d)
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
out = {"stations": ST}
rows = []
tot_h1 = 0
for st in ST:
    z = np.load(os.path.join(QD, f"{st}_dir_series.npz"), allow_pickle=True)
    t = z["time"].astype(str); th = z["theta"]
    per = defaultdict(lambda: [0, 0])
    for ti, v in zip(t, th):
        k = ti[:7]; per[k][0] += 1; per[k][1] += int(np.isfinite(v))
    h1 = sum(v[1] for k, v in per.items() if k.startswith("2026-0") and k <= "2026-06")
    y25 = sum(v[1] for k, v in per.items() if k.startswith("2025"))
    h1_rows = sum(v[0] for k, v in per.items() if k.startswith("2026-0") and k <= "2026-06")
    tot_h1 += h1
    flags = z["flags"].astype(str) if "flags" in z.files else None
    rows.append(dict(station=st, lat=ST[st][0], lon=ST[st][1], series_first=t[0], series_last=t[-1], total_hour_rows=len(t), finite_total=int(np.isfinite(th).sum()),
                     finite_2025=int(y25), finite_2026H1=int(h1), hour_rows_2026H1=int(h1_rows), missing_2026H1=int(h1_rows - h1),
                     months_2026=";".join("%s:%d/%d" % (k[5:], per[k][1], per[k][0]) for k in sorted(per) if k.startswith("2026")),
                     months_2025=";".join("%s:%d/%d" % (k[5:], per[k][1], per[k][0]) for k in sorted(per) if k.startswith("2025")),
                     npz_keys=",".join(z.files), npz_sha256=sha256_of(os.path.join(QD, f"{st}_dir_series.npz"))[:16]))
    out[st] = dict(keys=z.files, dtypes={k: str(z[k].dtype) for k in z.files}, flag_counts=({k: int(v) for k, v in zip(*np.unique(flags, return_counts=True))} if flags is not None else None))
    # raw-file header evidence for 2026M1
    hdr = {}
    for prod in ("swden", "swdir", "swr1", "swdir2", "swr2", "stdmet"):
        p = os.path.join(NB, st, "2026M1", prod + ".txt")
        if os.path.exists(p):
            L = open(p, encoding="utf-8", errors="replace").read().splitlines()
            hdr[prod] = [L[0][:160], (L[1][:160] if prod == "stdmet" else L[1][:100])]
        else:
            hdr[prod] = "MISSING"
    out[st]["headers_2026M1"] = hdr
    # raw-file inventory for 2026
    inv = {}
    for m in sorted(os.listdir(os.path.join(NB, st))):
        if m.startswith("2026"):
            d = os.path.join(NB, st, m); inv[m] = sorted(f for f in os.listdir(d))
    out[st]["raw_2026_dirs"] = inv
out["SUM_2026H1"] = tot_h1
# ---- independent re-synthesis from raw swden/swdir/swr1 for several station-months (formula of the frozen note)
def read_spec(dirp, prod):
    lines = [l for l in open(os.path.join(dirp, prod + ".txt"), encoding="utf-8", errors="replace").read().splitlines() if l.strip()]
    hdr = [float(x) for x in lines[0].lstrip("#").split()[5:]]
    rows = {}
    for l in lines[1:]:
        parts = l.split()
        if len(parts) < 6: continue
        try:
            key = (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
            rows[key] = np.array([float(x) if float(x) not in MISS else np.nan for x in parts[5:]], dtype=np.float64)
        except ValueError: continue
    return np.array(hdr), rows, lines[0]
RES = {}
for st, mon in [("46013", "2026M1"), ("46013", "2026M6"), ("46025", "2026M4"), ("46042", "2026M5"), ("46059", "2026M3"), ("46026", "2026M2")]:
    d = os.path.join(NB, st, mon)
    if not os.path.isdir(d): RES[f"{st}_{mon}"] = "dir missing"; continue
    freqs, S, _ = read_spec(d, "swden"); _, D, _ = read_spec(d, "swdir"); _, R1, _ = read_spec(d, "swr1")
    z = np.load(os.path.join(QD, f"{st}_dir_series.npz"), allow_pickle=True)
    frozen = {str(a)[:13]: float(b) for a, b in zip(z["time"], z["theta"])}
    diffs = []; minutes = defaultdict(set); n_ok = n_rej = 0; r1_raw_med = []
    for key in sorted(S.keys() & D.keys() & R1.keys()):
        s, dd, r = S[key], D[key], R1[key]
        r1_raw_med.append(float(np.nanmedian(r)))
        ok = np.isfinite(s) & np.isfinite(dd) & np.isfinite(r) & (s >= 0) & (dd >= 0) & (dd < 360)
        if ok.sum() < 20: n_rej += 1; continue
        f = freqs[ok]; df = np.zeros_like(f); df[1:-1] = (f[2:] - f[:-2]) / 2; df[0], df[-1] = f[1] - f[0], f[-1] - f[-2]
        w = s[ok] * (r[ok] * 0.01) * df
        E = float((w * np.sin(np.deg2rad(dd[ok]))).sum()); N = float((w * np.cos(np.deg2rad(dd[ok]))).sum())
        th = float(np.mod(np.rad2deg(np.arctan2(E, N)), 360.0)); k = "%04d-%02d-%02dT%02d" % key[:4]
        minutes[key[:4]].add(key[4]); n_ok += 1
        if k in frozen and np.isfinite(frozen[k]): diffs.append(float(cerr(th, frozen[k])))
    # which frame defines the hour: compare :40-frame vs :10-frame syntheses with the frozen series
    fr = {"40": [], "10": []}
    for key in sorted(S.keys() & D.keys() & R1.keys()):
        if key[4] not in (10, 40): continue
        s, dd, r = S[key], D[key], R1[key]; ok = np.isfinite(s) & np.isfinite(dd) & np.isfinite(r) & (s >= 0) & (dd >= 0) & (dd < 360)
        if ok.sum() < 20: continue
        f = freqs[ok]; df = np.zeros_like(f); df[1:-1] = (f[2:] - f[:-2]) / 2; df[0], df[-1] = f[1] - f[0], f[-1] - f[-2]
        w = s[ok] * (r[ok] * 0.01) * df; th = float(np.mod(np.rad2deg(np.arctan2((w * np.sin(np.deg2rad(dd[ok]))).sum(), (w * np.cos(np.deg2rad(dd[ok]))).sum())), 360.0))
        k = "%04d-%02d-%02dT%02d" % key[:4]
        if k in frozen and np.isfinite(frozen[k]): fr["40" if key[4] == 40 else "10"].append(float(cerr(th, frozen[k])))
    RES[f"{st}_{mon}"] = {"hours_ok": n_ok, "hours_rejected_lt20_bands": n_rej, "row_minutes": sorted(set(m for v in minutes.values() for m in v)), "rows_per_hour_median": float(np.median([len(v) for v in minutes.values()])),
                          "raw_r1_median": float(np.median(r1_raw_med)), "n_bands": int(len(freqs)), "f_range": [float(freqs.min()), float(freqs.max())],
                          "theta_vs_frozen_all_frames": {"n": len(diffs), "max_circ_diff": max(diffs) if diffs else None, "mean": float(np.mean(diffs)) if diffs else None},
                          "frame_check": {"40-frame_max": max(fr["40"]) if fr["40"] else None, "40-frame_mean": float(np.mean(fr["40"])) if fr["40"] else None, "10-frame_max": max(fr["10"]) if fr["10"] else None, "10-frame_mean": float(np.mean(fr["10"])) if fr["10"] else None}}
out["resynthesis"] = RES
# ---- archived synthesis code (formula) : locate _obs_synth.py in archive dumps
code_ev = {}
for fn in ("T3_05b_ndbc_obsqc_dump.txt", "T3_05a_ndbc_scripts_dump.txt"):
    p = os.path.join(ROOT, '_second_revision_R2_20261201', 'T3_scs_field_observations', fn)
    if os.path.exists(p):
        txt = open(p, encoding="utf-8", errors="replace").read()
        for key in ("atan2", "0.01", "degT", "swdir", "swr1"):
            i = txt.find(key)
            code_ev[key] = txt[max(0, i - 300): i + 300].replace("\n", " | ") if i >= 0 else None
out["archive_code_evidence"] = code_ev
out["freeze_note"] = open(os.path.join(QD, 'frozen_observation_series_v1.md'), encoding="utf-8").read()
out["freeze_note_sha256"] = sha256_of(os.path.join(QD, 'frozen_observation_series_v1.md'))
with open(os.path.join(OUTD, "C2_ndbc_counts.csv"), "w", encoding="utf-8-sig", newline="") as f:
    import csv
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
json.dump(out, open(os.path.join(OUTD, "C2_ndbc_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
for r in rows: print(r["station"], r["series_first"], r["series_last"], "finite_total", r["finite_total_rows"] if "finite_total_rows" in r else r["finite_total"], "2025", r["finite_2025"], "2026H1", r["finite_2026H1"], "rows", r["hour_rows_2026H1"])
print("SUM 2026H1", tot_h1)
print(json.dumps(RES, indent=1, ensure_ascii=False))
print(json.dumps({k: out[k]["headers_2026M1"] for k in ("46013",)}, ensure_ascii=False, indent=1))
print(json.dumps(code_ev, ensure_ascii=False, indent=1)[:3000])
