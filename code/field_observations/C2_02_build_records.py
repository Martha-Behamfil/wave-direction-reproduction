# -*- coding: utf-8 -*-
"""C2 step 2: build the FULL raw record table of the three SCS Datawell windows with QC decisions (no ERA5-diff filter).
Read-only on sources. Outputs (OUTD):
  C2_records_full.csv / .json   one row per raw half-hour record (+ non-half-hour raw rows, excluded) with keep/exclude + reason
  C2_gps_fixes.csv              all GPS fixes of the three windows
  C2_raw_blocks.csv             raw displacement blocks parsed from .wft (W2/W3) with Welch Hs/Tp/Tz + wsum statistics
  C2_time_lag_evidence.csv      evidence that .his row S describes raw block [S-60,S-30] (fingerprint match table)
  C2_other_logs.csv             non-HG1 / 8dian receiver logs mapped to HG1 rows (clock offsets)
  C2_missing_records.csv        expected half-hourly records that are absent
Time conventions established from the files themselves (see C2_time_lag_evidence.csv):
  W1 (Waves5, DWR MkIV-type, buoy clock, GPS-synchronised 00:47:27Z): record stamped T covers [T-~30min, T] (END-stamped).
  W2/W3 (DWR-MkIII via HG1 receiver): raw displacement block stamped [B,B+30] (receiver receipt clock) is measured in
     real time; the .his spectrum row stamped S (receiver label) is the spectrum of raw block [S-60,S-30]; the GPS fix
     labelled S is the position at the END of that block (S-30)."""
import os, sys, re, csv, json, math, hashlib, datetime as dt
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy import signal
ROOT = 'local_inputs/P042/lunwen_xiugai'
B = os.path.join(ROOT, 'Buoy observations')
OUTD = os.path.join(ROOT, '_second_revision_R2_20261201', 'round_2_20261202', "out", "C2_datawell")
LOG = []
def P(*a):
    s = " ".join(str(x) for x in a); LOG.append(s); print(s, flush=True)
def rd(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
def gc_km(a, b, c, d):
    R = 6371.0088; p1, p2 = math.radians(a), math.radians(c); dl = math.radians(d - b); dp = p2 - p1
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))
def cerr(p, a):
    d = abs(p - a) % 360.0
    return d if d <= 180 else 360 - d
def cmean(deg, w=None):
    a = np.deg2rad(np.asarray(deg, float)); w = np.ones_like(a) if w is None else np.asarray(w, float)
    return float(np.mod(np.degrees(np.arctan2((w * np.sin(a)).sum(), (w * np.cos(a)).sum())), 360.0))
def ewm(dirs, E):
    """energy-weighted mean direction: atan2(sum E sin, sum E cos); E = S(f)*df per band."""
    a = np.deg2rad(np.asarray(dirs, float)); E = np.asarray(E, float); ok = np.isfinite(a) & np.isfinite(E) & (E > 0)
    if not ok.any(): return float("nan"), float("nan"), 0
    S_ = (E[ok] * np.sin(a[ok])).sum(); C_ = (E[ok] * np.cos(a[ok])).sum()
    return float(np.mod(np.degrees(np.arctan2(S_, C_)), 360.0)), float(np.hypot(S_, C_) / E[ok].sum()), int(ok.sum())
FILES_USED = {}
def used(path, role):
    FILES_USED[path] = role
RECS, GPS, RAWBLK, LAG, OTHER, MISSING, SUB5 = [], [], [], [], [], [], []
def add_rec(**k):
    k["rec_id"] = "R%03d" % (len(RECS) + 1); RECS.append(k); return k

# =====================================================================================================================
# W1: Waves5 per-message CSV export (two folders), tab separated, no header
# =====================================================================================================================
JAN = os.path.join(B, "20260125")
def read_tab(path):
    used(path, "W1 Waves5 message export"); rows = []
    for line in rd(path):
        parts = [x.strip() for x in line.split("\t")]
        if not parts or not parts[0]: continue
        rows.append(parts)
    return rows
FREQ = []; DFREQ = []
for k in range(100):
    if k < 46: f = 0.025 + 0.005 * k; df = 0.005
    elif k < 79: f = -0.20 + 0.010 * k; df = 0.010
    else: f = -0.98 + 0.020 * k; df = 0.020
    FREQ.append(round(f, 4)); DFREQ.append(df)
FREQ = np.array(FREQ); DFREQ = np.array(DFREQ)
w1_rows = {}   # ts -> dict
w1_src = {}
DUP21 = []
for fold in ("1", "2"):
    d = os.path.join(JAN, fold, "1")
    F = {tag: os.path.join(d, "20260125{%s}.csv" % tag) for tag in ("0xF20", "0xF21", "0xF23", "0xF25", "0xF26", "0xF28", "0xF29", "0xF80", "0xF81", "0xFC1", "0xFC3")}
    for tag, p in F.items():
        if not os.path.exists(p): P("W1 missing", p); continue
        used(p, "W1 Waves5 %s" % tag)
    f20 = read_tab(F["0xF20"]); f21 = read_tab(F["0xF21"])
    f23 = {r[0]: r for r in read_tab(F["0xF23"])} if os.path.exists(F["0xF23"]) else {}
    f25 = read_tab(F["0xF25"]) if os.path.exists(F["0xF25"]) else []   # F26-type content (Hm0,Tz,...,Tp,Dirp,Sprp)
    f26 = read_tab(F["0xF26"]) if os.path.exists(F["0xF26"]) else []   # F25-type content (Hmax, THmax, ...)
    f29 = {r[0]: r for r in read_tab(F["0xF29"])} if os.path.exists(F["0xF29"]) else {}
    f80 = read_tab(F["0xF80"]) if os.path.exists(F["0xF80"]) else []
    f81 = {r[0]: r for r in read_tab(F["0xF81"])} if os.path.exists(F["0xF81"]) else {}
    fc1 = {r[0]: r for r in read_tab(F["0xFC1"])} if os.path.exists(F["0xFC1"]) else {}
    fc3 = {r[0]: r for r in read_tab(F["0xFC3"])} if os.path.exists(F["0xFC3"]) else {}
    for r in f80:
        if len(r) >= 4:
            GPS.append(dict(window="W1_2026-01-25", source=os.path.relpath(F["0xF80"], B), fix_time_utc=r[0][:19], lat=float(r[2]), lon=float(r[3]), quality=""))
    P("W1 folder %s: F20 rows %d, F21 rows %d, F25-file(F26-type) rows %d, F26-file(F25-type) rows %d, F23 %d, F80 %d" % (fold, len(f20), len(f21), len(f25), len(f26), len(f23), len(f80)))
    m21 = {r[0]: r for r in f21}
    for r in f20:
        ts = r[0]
        if ts in w1_rows:
            DUP21.append(dict(ts=ts, folder=fold, S_identical=bool(np.allclose(np.array([float(x) for x in r[3:103]]), w1_rows[ts]["S"], equal_nan=True))))
            continue
        ns = int(float(r[2])); s = np.array([float(x) if x not in ("", "MM") else np.nan for x in r[3:103]])
        rec = dict(window="W1_2026-01-25", folder=fold, ts=ts, buoy_id=r[1], nsgmt=ns, S=s, n_fields_f20=len(r))
        if ts in m21:
            r21 = m21[ts]; assert len(r21) == 203, ("F21 field count", len(r21))
            rec["alpha1"] = np.array([float(x) if x not in ("", "MM") else np.nan for x in r21[3:103]])
            rec["spread"] = np.array([float(x) if x not in ("", "MM") else np.nan for x in r21[103:203]])
            rec["n_fields_f21"] = len(r21)
        else:
            rec["alpha1"] = np.full(100, np.nan); rec["spread"] = np.full(100, np.nan)
        rec["f23"] = f23.get(ts); rec["f29"] = f29.get(ts); rec["fc1"] = fc1.get(ts); rec["fc3"] = fc3.get(ts); rec["f81"] = f81.get(ts)
        w1_rows[ts] = rec
    for r in f25:
        if len(r) >= 15 and r[0] in w1_rows:
            w1_rows[r[0]]["f26type"] = r
    for r in f26:
        if len(r) >= 12 and r[0] in w1_rows:
            w1_rows[r[0]]["f25type"] = r
# dedupe: folder 2 repeats the 03:00 record (same values) -> keep folder-1 copy but note
P("W1 distinct spectra timestamps: %d ; rows present in both folders: %s" % (len(w1_rows), DUP21))
syslog_p = os.path.join(JAN, "1", "SYSLOG.TXT")
SYSLOG = rd(syslog_p) if os.path.exists(syslog_p) else []
if os.path.exists(syslog_p): used(syslog_p, "W1 buoy SYSLOG")
fc1_first = None
for ts in sorted(w1_rows):
    o = w1_rows[ts]; S = o["S"]; al = o["alpha1"]; ns = o["nsgmt"]
    E = S * DFREQ
    ok = np.isfinite(S) & np.isfinite(al)
    Eok = np.where(ok, E, 0.0)
    m0 = float(Eok.sum()); hm0 = 4 * math.sqrt(m0) if m0 > 0 else float("nan")
    k = int(np.argmax(np.where(ok, Eok, -1)))
    md, R, nb = ewm(np.where(ok, al, np.nan), np.where(ok, E, np.nan))
    m058, R058, nb058 = ewm(np.where(ok & (FREQ <= 0.58), al, np.nan), np.where(ok & (FREQ <= 0.58), E, np.nan))
    f26 = o.get("f26type"); f25 = o.get("f25type"); f23 = o.get("f23"); f29 = o.get("f29"); fc1 = o.get("fc1")
    t = dt.datetime.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S")
    valid_time = t.year >= 2026
    if valid_time:
        # END-stamped: block ends at T; 17 segments ~ 30 min, 12 segments ~ 20 min (clock set 00:47:27Z, first segment 00:48)
        bmin = 30 if ns >= 15 else (20 if ns == 12 else (round(3.75 * ns, 2)))
        b_end = t; b_start = t - dt.timedelta(minutes=bmin)
    else:
        bmin = float("nan"); b_end = b_start = None
    # GPS: fixes nearest to block start and end
    g = [x for x in GPS if x["window"] == "W1_2026-01-25"]
    def nearest_fix(tt):
        if tt is None or not g: return None
        return min(g, key=lambda x: abs((dt.datetime.strptime(x["fix_time_utc"], "%Y-%m-%dT%H:%M:%S") - tt).total_seconds()))
    g_end = nearest_fix(b_end); g_start = nearest_fix(b_start)
    # summary (F26-type): ts,id,Nsgmt,Hm0,Tz,T1,TI,Tc,Tdw2,Tdw1,Tpc,eps,Tp,Speak,Dirp,Sprp
    # F26-type summary columns (verified by value matching with F20/F21): ts,id,Nsgmt,Hm0,Tz,T1,TI,Tc,Tdw2,Tdw1,eps,Tp,Speak,Dirp,Sprp
    summ = [float(x) for x in f26[3:15]] if f26 else [float("nan")] * 12
    Hm0, Tz, T1, TI, Tc, Tdw2, Tdw1, eps, Tp, Speak, Dirp, Sprp = summ
    Tpc = float("nan")
    st = None; nvalid = None; nexcl = None
    if f23 is not None and len(f23) >= 4:
        try:
            maskv = int(float(f23[2])); nvalid = bin(maskv).count("1")   # bit per segment used (131071 = 17 bits set)
            nexcl = int(ns - nvalid)
        except Exception:
            pass
    hmax = float(f25[2]) if f25 else float("nan"); thmax = float(f25[3]) if f25 else float("nan")
    n29 = int(float(f29[3])) if f29 else None
    h13 = float(f29[9]) if f29 else float("nan"); hav = float(f29[11]) if f29 else float("nan")
    flags = []
    if not valid_time: flags.append("TIME_INVALID(before GPS clock set)")
    elif ns == 1: flags.append("SINGLE_SEGMENT_SPECTRUM(Nsgmt=1, 3.75-min transitional slot, not a 30-min record)")
    if valid_time and nexcl: flags.append("NOTE_SEGMENTS_EXCLUDED(%d of %d)" % (nexcl, ns))
    if valid_time and ns > 1:
        if not (2 <= Tp <= 20): flags.append("TP_OUT_OF_RANGE")
        if not (0.05 <= Hm0 <= 4): flags.append("HS_OUT_OF_RANGE")
        if hmax > 4: flags.append("HMAX_OUT_OF_RANGE")
        if Sprp > 60: flags.append("SPREAD_GT60")
    if g_end and g_start and valid_time and ns > 1:
        mv = gc_km(g_start["lat"], g_start["lon"], g_end["lat"], g_end["lon"])
        if mv > 1.0: flags.append("GPS_MOVING")
    else:
        mv = float("nan")
    hard = [f for f in flags if not f.startswith("NOTE")]
    decision = "EXCLUDE" if hard else ("KEEP" if valid_time and ns > 1 else "EXCLUDE")
    if valid_time and ns == 1: decision = "EXCLUDE"
    if valid_time and ns > 1 and not hard: decision = "KEEP"
    add_rec(window="W1_2026-01-25", source_log="Waves5 export (buoy clock)", source_file="20260125\\%s\\1\\20260125{0xF20}.csv+{0xF21}.csv+{0xF25}.csv" % o["folder"],
            record_type="Waves5 F20/F21 spectrum + F26-type summary", stamp_utc=ts[:19], instrument="Datawell Waves5 export, buoy ID %s, firmware F004.17 (FC1), CAT4 module" % o["buoy_id"],
            block_start_utc=b_start.strftime("%Y-%m-%dT%H:%M:%S") if b_start else "", block_end_utc=b_end.strftime("%Y-%m-%dT%H:%M:%S") if b_end else "",
            block_min=bmin if valid_time else "", n_segments=ns, status_flag="", segments_valid=nvalid, segments_excluded=nexcl if nexcl else 0,
            Tp=Tp, Dirp_raw=Dirp, Sprp=Sprp, Tz=Tz, Hs_m=Hm0, Hmax_m=hmax, THmax=thmax, n_waves=n29 if n29 else "", H13=h13, Hav=hav,
            gps_lat=g_end["lat"] if g_end else float("nan"), gps_lon=g_end["lon"] if g_end else float("nan"), gps_fix_time=g_end["fix_time_utc"] if g_end else "",
            move_during_block_km=mv if mv == mv else "",
            spectrum_file="F20 (S(f), 100 bands) + F21 (alpha1, spread)", n_bands=nb, f_min_hz=float(FREQ[ok].min()) if ok.any() else float("nan"), f_max_hz=float(FREQ[ok].max()) if ok.any() else float("nan"),
            Hm0_spec=hm0, peak_f=float(FREQ[k]) if ok.any() else float("nan"), peakband_dir=float(al[k]) if ok.any() else float("nan"), peakband_spr=float(o["spread"][k]) if ok.any() else float("nan"),
            mean_dir_raw=md, R=R, mean_dir_le058=m058, R_le058=R058, Sst_C=float(o["f81"][2]) if o.get("f81") else float("nan"),
            qc_flags=";".join(flags), decision=decision,
            reason=("kept: 30-min record, stationary GPS, physical ranges OK" + ("; note: %d segment(s) excluded by the buoy" % nexcl if nexcl else "")) if decision == "KEEP" else "; ".join(flags))
W1_STATION = dict(lat=float(np.median([x["lat"] for x in GPS if x["window"] == "W1_2026-01-25"])), lon=float(np.median([x["lon"] for x in GPS if x["window"] == "W1_2026-01-25"])))
P("W1 station (median of all fixes): %.5f %.5f ; n fixes %d" % (W1_STATION["lat"], W1_STATION["lon"], sum(1 for x in GPS if x["window"] == "W1_2026-01-25")))

# =====================================================================================================================
# W2 / W3 : DWR-MkIII via receiver logs (.his/.hiw/.spt/GPS.txt/.kml/.wft)
# =====================================================================================================================
FS = 1.28
re_h = re.compile(r"<h>([^<]+)</h>"); re_n = re.compile(r"<n>([^<]+)</n>"); re_w = re.compile(r"<w>([^<]+)</w>"); re_t = re.compile(r'<m t="([^"]+)"')
re_wsum = re.compile(r'<wsum timestamp="([^"]+)">(.*?)</wsum>', flags=re.S); re_prm = re.compile(r'<prm name="([^"]+)"[^>]*>([^<]+)</prm>')
re_sdat = re.compile(r'<sdat ready="([^"]+)"[^>]*>(.*?)</sdat>', flags=re.S); re_bin = re.compile(r'<bin f="([^"]+)">(.*?)</bin>')
def parse_wft(path, win):
    used(path, "%s .wft raw displacement XML" % win)
    txt = open(path, encoding="utf-8", errors="replace").read()
    out_blocks = []
    t = np.array([x.rstrip("Z")[:23] for x in re_t.findall(txt)], dtype="datetime64[ms]")
    if len(t):
        h = np.array([float(x) for x in re_h.findall(txt)]); n = np.array([float(x) for x in re_n.findall(txt)]); w = np.array([float(x) for x in re_w.findall(txt)])
        dt_ = np.diff(t).astype("timedelta64[s]").astype(float)
        cuts = np.r_[0, np.where(dt_ > 10)[0] + 1, len(t)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            # split blocks longer than 35 min at half-hour boundaries (receiver files may span two cycles)
            sub = [(a, b)]
            if (b - a) / FS > 35 * 60:
                half = [i for i in range(a + 1, b) if str(t[i])[14:19] in ("00:00", "00:01", "00:02", "30:00", "30:01", "30:02")]
                if half:
                    sub = []
                    prev_ = a
                    for i in half:
                        sub.append((prev_, i)); prev_ = i
                    sub.append((prev_, b))
            for a, b in sub:
              if b - a > 600:
                hh = signal.detrend(h[a:b]); f, Sp = signal.welch(hh, fs=FS, nperseg=256, noverlap=128, window="hann")
                m = (f >= 0.03) & (f <= 0.58); df = f[1] - f[0]; m0 = (Sp[m] * df).sum(); m2 = (Sp[m] * f[m] ** 2 * df).sum()
                k = int(np.argmax(np.where(m, Sp, -1)))
                # raw cross-spectral direction at the peak band (sign convention calibrated below)
                _, Snh = signal.csd(signal.detrend(n[a:b]), hh, fs=FS, nperseg=256, noverlap=128); _, Swh = signal.csd(signal.detrend(w[a:b]), hh, fs=FS, nperseg=256, noverlap=128)
                mm = (f >= f[k] - 0.02) & (f <= f[k] + 0.02)
                a1 = (Snh[mm].real * Sp[mm]).sum() / Sp[mm].sum(); b1 = (Swh[mm].real * Sp[mm]).sum() / Sp[mm].sum()
                out_blocks.append(dict(window=win, wft_file=os.path.relpath(path, B), start=str(t[a])[:19], end=str(t[b - 1])[:19], n=int(b - a),
                                       Hs_welch=float(4 * np.sqrt(m0)), Tp_welch=float(1 / f[k]), Tz_welch=float(np.sqrt(m0 / m2)), a1=float(a1), b1=float(b1)))
    ws = re_wsum.findall(txt)
    for ts_, body in ws:
        pr = {a: float(b) for a, b in re_prm.findall(body)}
        for blk in out_blocks:
            if blk["start"][:16] == ts_[:16]:
                blk.update(coverage=pr.get("Coverage"), Hmax_wsum=pr.get("Hmax"), THmax_wsum=pr.get("T(Hmax)"), H13=pr.get("H[1/3]"), TH13=pr.get("T(H[1/3])"), Hav=pr.get("Hav"), Tav=pr.get("Tav"), eps_wsum=pr.get("eps"), NumWaves=pr.get("NumWaves"))
    sd = []
    for ready, body in re_sdat.findall(txt):
        bins = re_bin.findall(body)
        arr = []
        for f_, inner in bins:
            d_ = dict(re.findall(r"<(\w+)>([^<]+)</\1>", inner))
            try: arr.append((float(f_), float(d_["psd"]), float(d_["dir"]), float(d_["spr"])))
            except Exception: pass
        if len(arr) == 64: sd.append((ready[:19], arr))
    return out_blocks, sd
def parse_spt(path):
    L = rd(path)
    hdr = [x.strip() for x in L[:12]]
    rows = []
    for l in L[12:]:
        p = [x.strip() for x in l.split(",")]
        if len(p) >= 6:
            try: rows.append((float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])))
            except ValueError: pass
    return hdr, rows
def parse_his(path):
    used(path, "receiver .his"); rows = []
    for l in rd(path):
        p = [x.strip() for x in l.split(",")]
        if len(p) >= 19 and "T" in p[0]:
            rows.append(dict(ts=p[0][:19], Tp=float(p[1]), Dirp=float(p[2]), Sprp=float(p[3]), Tz=float(p[4]), Hs_cm=float(p[5]), TI=float(p[6]), T1=float(p[7]), Tc=float(p[8]),
                             Tdw2=float(p[9]), Tdw1=float(p[10]), Tpc=float(p[11]), nu=float(p[12]), eps=float(p[13]), Qp=float(p[14]), Ss=float(p[15]), Tref=float(p[16]), Tsea=float(p[17]), flag=p[18]))
    return rows
def parse_hiw(path):
    used(path, "receiver .hiw (wave list summary)"); rows = {}
    for l in rd(path):
        p = [x.strip() for x in l.split(",")]
        if len(p) >= 12 and "T" in p[0]:
            rows[p[0][:19]] = dict(top_dirs=[p[2], p[4], p[6], p[8]], top_pers=[p[3], p[5], p[7], p[9]], eps=float(p[10]), N=int(p[11]))
    return rows
def parse_gps(path, win, tag):
    if not os.path.exists(path): return []
    used(path, "receiver GPS.txt (%s)" % tag); out = []
    for l in rd(path):
        p = l.split()
        if len(p) >= 4 and "T" in p[0]:
            out.append(dict(window=win, source=os.path.relpath(path, B), fix_time_utc=p[0][:19], lat=float(p[2]), lon=float(p[3]), quality=p[1]))
    return out
def parse_kml(path, win):
    if not os.path.exists(path): return []
    used(path, "receiver .kml GPS track"); K = rd(path); out = []
    for i in range(len(K)):
        m = re.search(r"<name>(20\d\d-[^<]+)</name>", K[i])
        if m and i + 2 < len(K):
            c = re.search(r"<coordinates>([^<]+)</coordinates>", K[i + 2])
            if c:
                lo, la = [float(x) for x in c.group(1).split(",")[:2]]
                out.append(dict(window=win, source=os.path.relpath(path, B), fix_time_utc=m.group(1)[:19], lat=la, lon=lo, quality="kml"))
    return out
WIN = {"W2_2026-04-03": dict(dir=os.path.join(B, '3 April (afternoon, 10 valid records)', "2026", "04"), date="2026-04-03", other=[os.path.join(B, '3 April (afternoon, 10 valid records)', "2026", "2026-04.his")], tag="W2"),
       "W3_2026-04-05": dict(dir=os.path.join(B, '5 April (afternoon, seven valid records)', "2026", "04"), date="2026-04-05", other=[os.path.join(B, '5 April (afternoon, seven valid records)', "2026", '8 grid points', "2026-04.his")], tag="W3")}
STATION = {}
for win, cfg in WIN.items():
    d = cfg["dir"]; date = cfg["date"]; tag = cfg["tag"]
    his = parse_his(os.path.join(d, "HG1}2026-04.his")); hiw = parse_hiw(os.path.join(d, "HG1}2026-04.hiw"))
    gps = parse_gps(os.path.join(d, "HG1}2026-04 GPS.txt"), win, "HG1") + parse_kml(os.path.join(d, "HG1}2026-04.kml"), win)
    # merge: prefer GPS.txt; add kml fixes not in GPS.txt
    have = set(x["fix_time_utc"] for x in gps if x["quality"] != "kml")
    for x in gps:
        pass
    gfix = {}
    for x in gps:
        if x["fix_time_utc"] not in gfix or x["quality"] != "kml": gfix[x["fix_time_utc"]] = x
    for x in sorted(gfix.values(), key=lambda z: z["fix_time_utc"]): GPS.append(x)
    gfix = sorted(gfix.values(), key=lambda z: z["fix_time_utc"])
    # raw blocks / decoded spectra (sdat) from the HG1-folder .wft files only (other receiver logs duplicate the same data)
    blocks, sdats = [], []
    for fn in sorted(os.listdir(d)):
        if fn.lower().endswith(".wft"):
            bl, sd = parse_wft(os.path.join(d, fn), win); blocks += bl; sdats += sd
    blocks.sort(key=lambda z: z["start"])
    for blk in blocks: blk["window"] = win; RAWBLK.append(blk)
    # station = median of the window-date fixes within 0.5 km of the last fix of that date
    gdate = [x for x in gfix if x["fix_time_utc"][:10] == date]
    last = gdate[-1]; near = [x for x in gdate if gc_km(x["lat"], x["lon"], last["lat"], last["lon"]) < 0.5]
    STATION[win] = dict(lat=float(np.median([x["lat"] for x in near])), lon=float(np.median([x["lon"] for x in near])), n_fixes=len(near), first=near[0]["fix_time_utc"], last=near[-1]["fix_time_utc"])
    P("%s station (median of %d fixes within 0.5 km of last fix): %.5f %.5f [%s .. %s]" % (win, len(near), STATION[win]["lat"], STATION[win]["lon"], STATION[win]["first"], STATION[win]["last"]))
    # GPS speed between consecutive fixes
    for i in range(len(gfix)):
        if i > 0:
            dkm = gc_km(gfix[i - 1]["lat"], gfix[i - 1]["lon"], gfix[i]["lat"], gfix[i]["lon"]); hrs = (dt.datetime.strptime(gfix[i]["fix_time_utc"], "%Y-%m-%dT%H:%M:%S") - dt.datetime.strptime(gfix[i - 1]["fix_time_utc"], "%Y-%m-%dT%H:%M:%S")).total_seconds() / 3600.0
            gfix[i]["move_km"] = dkm; gfix[i]["dt_h"] = hrs; gfix[i]["dist_to_station_km"] = gc_km(gfix[i]["lat"], gfix[i]["lon"], STATION[win]["lat"], STATION[win]["lon"])
    for x in gfix:
        if "move_km" not in x: x["move_km"] = float("nan"); x["dt_h"] = float("nan"); x["dist_to_station_km"] = gc_km(x["lat"], x["lon"], STATION[win]["lat"], STATION[win]["lon"])
    gmap = {x["fix_time_utc"]: x for x in gfix}
    # --- expected half-hourly stamps: from first raw block start to last raw block end (+60 min label) ---
    first_b = min(dt.datetime.strptime(b["start"][:16], "%Y-%m-%dT%H:%M").replace(minute=0 if dt.datetime.strptime(b["start"][:16], "%Y-%m-%dT%H:%M").minute < 30 else 30) for b in blocks)
    last_b = max(dt.datetime.strptime(b["end"][:13], "%Y-%m-%dT%H") for b in blocks)
    his_by = {r["ts"]: r for r in his}
    prev = None
    for r in his:
        S = dt.datetime.strptime(r["ts"], "%Y-%m-%dT%H:%M:%S")
        # matched raw block: start nearest to S-60
        target = S - dt.timedelta(minutes=60)
        blk = min(blocks, key=lambda z: abs((dt.datetime.strptime(z["start"][:16], "%Y-%m-%dT%H:%M") - target).total_seconds()))
        off = (dt.datetime.strptime(blk["start"][:16], "%Y-%m-%dT%H:%M") - target).total_seconds() / 60.0
        if abs(off) > 5:
            P("%s: .his %s has no logged raw block at S-60 (closest offset %.0f min) -> unmatched" % (win, S.strftime("%H:%M"), off))
            blk = dict(start=(S - dt.timedelta(minutes=60)).strftime("%Y-%m-%dT%H:%M:%S"), end=(S - dt.timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S"), Hs_welch=float("nan"), Tp_welch=float("nan"), Tz_welch=float("nan"), Hmax_wsum=None, NumWaves=None, unmatched=True)
        LAG.append(dict(window=win, his_stamp=S.strftime("%Y-%m-%dT%H:%M"), his_Hs=r["Hs_cm"] / 100, his_Tp=r["Tp"], his_Tz=r["Tz"], matched_raw_block_start=blk["start"], matched_raw_block_end=blk["end"],
                        block_start_minus_S60_min=off, raw_Hs_welch=blk["Hs_welch"], raw_Tp_welch=blk["Tp_welch"], raw_Tz_welch=blk["Tz_welch"], raw_Hmax_wsum=blk.get("Hmax_wsum"), raw_NumWaves=blk.get("NumWaves"),
                        dHs=round(r["Hs_cm"] / 100 - blk["Hs_welch"], 3), dTz=round(r["Tz"] - blk["Tz_welch"], 3), dTp=round(r["Tp"] - blk["Tp_welch"], 3),
                        alt_lag30_Hs=(min(blocks, key=lambda z: abs((dt.datetime.strptime(z["start"][:16], "%Y-%m-%dT%H:%M") - (S - dt.timedelta(minutes=30))).total_seconds()))["Hs_welch"]),
                        alt_lag0_Hs=(min(blocks, key=lambda z: abs((dt.datetime.strptime(z["start"][:16], "%Y-%m-%dT%H:%M") - S).total_seconds()))["Hs_welch"])))
        # spectrum .spt file with the same label S
        spt = os.path.join(d, "HG1}%s.spt" % (S.strftime("%Y-%m-%dT%Hh") + "%02dZ" % S.minute))
        hdr = None; rows = []; md = R = hm0 = pk = pkd = pks = float("nan"); nb = 0
        if os.path.exists(spt):
            used(spt, "%s .spt spectrum" % tag); hdr, rows = parse_spt(spt)
            if rows:
                f = np.array([x[0] for x in rows]); Sf = np.array([x[1] for x in rows]); dr = np.array([x[2] for x in rows]); sp = np.array([x[3] for x in rows])
                df = np.where(f <= 0.1005, 0.005, 0.010); E = Sf * df
                md, R, nb = ewm(dr, E); hm0 = 4 * math.sqrt(E.sum()); kk = int(np.argmax(E)); pk = float(f[kk]); pkd = float(dr[kk]); pks = float(sp[kk])
        else:
            P("%s: .spt missing for label %s" % (win, S.strftime("%H:%M")))
        # sdat cross-check (same label)
        sd_m = [a for (rdy, a) in sdats if rdy[:16] == r["ts"][:16]]
        sd_md = float("nan")
        if sd_m:
            f = np.array([x[0] for x in sd_m[0]]); Sf = np.array([x[1] for x in sd_m[0]]); dr = np.array([x[2] for x in sd_m[0]])
            df = np.where(f <= 0.1005, 0.005, 0.010); sd_md, _, _ = ewm(dr, Sf * df)
        # GPS: end-of-block position = fix labelled S ; start position = fix labelled S-30
        g_end = gmap.get(S.strftime("%Y-%m-%dT%H:%M:%S")) or gmap.get(S.strftime("%Y-%m-%dT%H:%M:00"))
        g_st = gmap.get((S - dt.timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S"))
        # hiw row labelled (block start) = S-60
        hw = hiw.get((S - dt.timedelta(minutes=60)).strftime("%Y-%m-%dT%H:%M:%S"))
        mv = gc_km(g_st["lat"], g_st["lon"], g_end["lat"], g_end["lon"]) if (g_end and g_st) else float("nan")
        dist = gc_km(g_end["lat"], g_end["lon"], STATION[win]["lat"], STATION[win]["lon"]) if g_end else float("nan")
        flags = []
        if r["flag"].strip() != "7": flags.append("STATUS_FLAG_%s" % r["flag"].strip())
        if not g_end: flags.append("GPS_FIX_MISSING")
        elif dist > 1.0: flags.append("GPS_NOT_AT_STATION(%.1f km)" % dist)
        if g_end and g_st and mv > 1.0: flags.append("GPS_MOVING(%.1f km in block)" % mv)
        if prev is not None and abs(prev["Tp"] - r["Tp"]) < 1e-6 and abs(prev["Dirp"] - r["Dirp"]) < 0.05 and abs(prev["Hs_cm"] - r["Hs_cm"]) < 1e-6 and prev["ts"][:13] == r["ts"][:13]:
            flags.append("DUPLICATE_OF_PREVIOUS(same spectrum re-sent; no new measurement)")
        if not (2 <= r["Tp"] <= 20): flags.append("TP_OUT_OF_RANGE(%.2f s)" % r["Tp"])
        if r["Hs_cm"] > 300: flags.append("HS_OUT_OF_RANGE")
        if blk.get("Hmax_wsum") and blk["Hmax_wsum"] > 4: flags.append("HMAX_OUT_OF_RANGE(%.2f m raw)" % blk["Hmax_wsum"])
        if r["Sprp"] > 60: flags.append("SPREAD_GT60(%.1f)" % r["Sprp"])
        if abs(off) > 5: flags.append("NOTE_raw_block_not_logged(block nominal S-60..S-30)")
        hard = [x for x in flags if not x.startswith("NOTE")]
        decision = "EXCLUDE" if hard else "KEEP"
        add_rec(window=win, source_log="HG1 receiver log (.his)", source_file=os.path.relpath(os.path.join(d, "HG1}2026-04.his"), B), record_type="DWR-MkIII .his summary row (+ .spt spectrum)",
                stamp_utc=r["ts"], instrument="Datawell DWR_MkIII (wft header), receiver site HG1; no serial number in files",
                block_start_utc=blk["start"], block_end_utc=blk["end"], block_min=30, n_segments="", status_flag=r["flag"].strip(), segments_valid="", segments_excluded="",
                Tp=r["Tp"], Dirp_raw=r["Dirp"], Sprp=r["Sprp"], Tz=r["Tz"], Hs_m=r["Hs_cm"] / 100, Hmax_m=float(hdr[3]) if hdr else float("nan"), THmax=float("nan"),
                n_waves=hw["N"] if hw else "", top_wave_dirs=(",".join(hw["top_dirs"]) if hw else ""),
                gps_lat=g_end["lat"] if g_end else float("nan"), gps_lon=g_end["lon"] if g_end else float("nan"), gps_fix_time=g_end["fix_time_utc"] if g_end else "",
                dist_to_station_km=dist, move_during_block_km=mv if mv == mv else "",
                spectrum_file=os.path.basename(spt) if os.path.exists(spt) else "MISSING", n_bands=nb, f_min_hz=0.025 if nb else float("nan"), f_max_hz=0.58 if nb else float("nan"),
                Hm0_spec=hm0, peak_f=pk, peakband_dir=pkd, peakband_spr=pks, mean_dir_raw=md, R=R, mean_dir_le058=md, R_le058=R, sdat_mean_dir=sd_md,
                spt_hdr_Hs_cm=float(hdr[1]) if hdr else float("nan"), spt_hdr_Tz=float(hdr[2]) if hdr else float("nan"),
                raw_Hs_welch=blk["Hs_welch"], raw_Tp_welch=blk["Tp_welch"], raw_Tz_welch=blk["Tz_welch"], raw_Hmax_wsum=blk.get("Hmax_wsum"), raw_NumWaves=blk.get("NumWaves"),
                Tsea=r["Tsea"], eps=r["eps"], qc_flags=";".join(flags), decision=decision,
                reason="kept: status flag 7, stationary GPS at station during block, Tp/Hs/Hmax in range, spread<=60" if decision == "KEEP" else "; ".join(flags))
        prev = r
    # missing records (window date only; block start rounded to the half hour before adding the 60-min label lag)
    allblocks = sorted(set(b["start"][:16] for b in blocks))
    for bstart in allblocks:
        if bstart[:10] != date: continue
        blk = [b for b in blocks if b["start"][:16] == bstart][0]
        tb0 = dt.datetime.strptime(bstart, "%Y-%m-%dT%H:%M")
        tb0 = (tb0 + dt.timedelta(minutes=15)).replace(minute=0 if tb0.minute < 15 or tb0.minute >= 45 else 30)
        S = tb0 + dt.timedelta(minutes=60)
        if S.strftime("%Y-%m-%dT%H:%M:%S") not in his_by:
            MISSING.append(dict(window=win, expected_his_stamp=S.strftime("%Y-%m-%dT%H:%M"), raw_block_start=blk["start"], raw_block_end=blk["end"], raw_Hs_welch=blk["Hs_welch"], raw_Tp_welch=blk["Tp_welch"], raw_Tz_welch=blk["Tz_welch"], raw_Hmax_wsum=blk.get("Hmax_wsum"),
                                buoy_state=("stationary at station" if ((min(gfix, key=lambda x: abs((dt.datetime.strptime(x["fix_time_utc"], "%Y-%m-%dT%H:%M:%S") - S).total_seconds()))["dist_to_station_km"] < 1) and (min(gfix, key=lambda x: abs((dt.datetime.strptime(x["fix_time_utc"], "%Y-%m-%dT%H:%M:%S") - S).total_seconds())).get("move_km", 9) < 1)) else "away from station / moving"),
                                reason="no .his row (spectrum message not logged by HG1 receiver) although raw displacement block exists; no saved .spt" if not os.path.exists(os.path.join(d, "HG1}%s.spt" % (S.strftime("%Y-%m-%dT%Hh") + "%02dZ" % S.minute))) else "no .his row although .spt exists"))
    # 5-min sub-block Hs diagnostic for GPS timing (harbour departure / station arrival fingerprints)
    for fn in sorted(os.listdir(d)):
        if not fn.lower().endswith(".wft"): continue
        txt = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
        tt = [x.rstrip("Z")[:19] for x in re_t.findall(txt)]; hh = [float(x) for x in re_h.findall(txt)]
        if not tt: continue
        ta = np.array(tt, dtype="datetime64[s]"); ha = np.array(hh)
        dk = np.diff(ta).astype("timedelta64[s]").astype(float); cuts = np.r_[0, np.where(dk > 10)[0] + 1, len(ta)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            for s0 in range(a, b - 380, 384):   # 5-min windows
                seg = signal.detrend(ha[s0:s0 + 384]); f_, S_ = signal.welch(seg, fs=FS, nperseg=256, noverlap=192); m_ = (f_ >= 0.03) & (f_ <= 0.58)
                SUB5.append(dict(window=win, t_start=str(ta[s0])[:19], Hs_5min=float(4 * np.sqrt((S_[m_] * (f_[1] - f_[0])).sum())), heave_std=float(seg.std())))
    # other receiver logs -> map by identical values
    for op in cfg["other"]:
        if not os.path.exists(op): continue
        for r in parse_his(op):
            m = [h for h in his if abs(h["Tp"] - r["Tp"]) < 1e-6 and abs(h["Dirp"] - r["Dirp"]) < 0.05 and abs(h["Hs_cm"] - r["Hs_cm"]) < 1e-6]
            OTHER.append(dict(window=win, other_log=os.path.relpath(op, B), other_stamp=r["ts"], Tp=r["Tp"], Dirp=r["Dirp"], Hs_cm=r["Hs_cm"], matches_HG1_stamp=m[0]["ts"] if m else "", clock_offset_min=(dt.datetime.strptime(r["ts"], "%Y-%m-%dT%H:%M:%S") - dt.datetime.strptime(m[0]["ts"], "%Y-%m-%dT%H:%M:%S")).total_seconds() / 60 if m else ""))
# other GPS files
for win, cfg in WIN.items():
    for p in [os.path.join(os.path.dirname(os.path.dirname(cfg["dir"])), "2026", "2026-04 GPS.txt"), os.path.join(os.path.dirname(os.path.dirname(cfg["dir"])), "2026", '8 grid points', "2026-04 GPS.txt")]:
        if os.path.exists(p):
            for x in parse_gps(p, win, "other"): GPS.append(x)

# =====================================================================================================================
# assign grid cell (nearest ocean cell of the study grid to each window's station) and distances
# =====================================================================================================================
gm = np.load(os.path.join(ROOT, "e2_data", "grid_mapping.npz"))
G_LAT, G_LON, OCEAN, P2R, P2C = gm["lat"], gm["lon"], gm["ocean"], gm["pt_to_row"], gm["pt_to_col"]
def nearest_pts(la, lo, k=3):
    c = []
    for pt in range(len(P2R)):
        c.append((gc_km(la, lo, float(G_LAT[P2R[pt]]), float(G_LON[P2C[pt]])), pt, float(G_LAT[P2R[pt]]), float(G_LON[P2C[pt]])))
    c.sort(); return c[:k]
GRID = {}
for win, pos in list(STATION.items()) + [("W1_2026-01-25", W1_STATION)]:
    GRID[win] = nearest_pts(pos["lat"], pos["lon"], 4)
    P("grid %s: station %.5f,%.5f -> nearest ocean cells %s" % (win, pos["lat"], pos["lon"], [(round(a, 3), b, c, d) for a, b, c, d in GRID[win]]))
for r in RECS:
    win = r["window"]; pt = GRID[win][0][1]
    r["grid_pt"] = pt; r["grid_lat"] = GRID[win][0][2]; r["grid_lon"] = GRID[win][0][3]
    if r["gps_lat"] == r["gps_lat"]:
        r["dist_to_cell_km"] = gc_km(r["gps_lat"], r["gps_lon"], r["grid_lat"], r["grid_lon"])
    else:
        r["dist_to_cell_km"] = float("nan")
    if win.startswith("W1"): r["dist_to_station_km"] = gc_km(r["gps_lat"], r["gps_lon"], W1_STATION["lat"], W1_STATION["lon"]) if r["gps_lat"] == r["gps_lat"] else float("nan")

# =====================================================================================================================
# write outputs
# =====================================================================================================================
def wcsv(name, rows, order=None):
    if not rows: return
    cols = order or list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in cols: cols.append(k)
    with open(os.path.join(OUTD, name), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow({c: (round(v, 6) if isinstance(v, float) else v) for c, v in r.items()})
base = ["rec_id", "window", "source_log", "source_file", "record_type", "stamp_utc", "instrument", "block_start_utc", "block_end_utc", "block_min", "n_segments", "status_flag", "segments_valid", "segments_excluded",
        "Tp", "Dirp_raw", "Sprp", "Tz", "Hs_m", "Hmax_m", "THmax", "n_waves", "top_wave_dirs", "gps_lat", "gps_lon", "gps_fix_time", "dist_to_station_km", "move_during_block_km", "grid_pt", "grid_lat", "grid_lon", "dist_to_cell_km",
        "spectrum_file", "n_bands", "f_min_hz", "f_max_hz", "Hm0_spec", "peak_f", "peakband_dir", "peakband_spr", "mean_dir_raw", "R", "mean_dir_le058", "R_le058", "sdat_mean_dir", "spt_hdr_Hs_cm", "spt_hdr_Tz",
        "raw_Hs_welch", "raw_Tp_welch", "raw_Tz_welch", "raw_Hmax_wsum", "raw_NumWaves", "Tsea", "eps", "Sst_C", "qc_flags", "decision", "reason"]
wcsv("C2_records_full.csv", RECS, base)
wcsv("C2_gps_fixes.csv", GPS, ["window", "source", "fix_time_utc", "lat", "lon", "quality", "move_km", "dt_h", "dist_to_station_km"])
wcsv("C2_raw_blocks.csv", RAWBLK)
wcsv("C2_time_lag_evidence.csv", LAG)
wcsv("C2_other_logs.csv", OTHER)
wcsv("C2_missing_records.csv", MISSING)
wcsv("C2_gps_lag_diagnostic_5min.csv", SUB5)
json.dump(dict(records=RECS, station=STATION, W1_station=W1_STATION, grid={k: v for k, v in GRID.items()}, files_used=FILES_USED, syslog=SYSLOG[:12],
               fc1_first=fc1_first), open(os.path.join(OUTD, "C2_records_full.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
open(os.path.join(OUTD, "C2_02_build_records_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
P("records: %d ; KEEP: %d ; EXCLUDE: %d" % (len(RECS), sum(r["decision"] == "KEEP" for r in RECS), sum(r["decision"] != "KEEP" for r in RECS)))
for win in ("W1_2026-01-25", "W2_2026-04-03", "W3_2026-04-05"):
    sub = [r for r in RECS if r["window"] == win]
    P("%s: raw rows %d, half-hourly %d, keep %d, exclude %d" % (win, len(sub), sum(1 for r in sub if r["block_min"] not in ("", 3.75)), sum(r["decision"] == "KEEP" for r in sub), sum(r["decision"] != "KEEP" for r in sub)))
