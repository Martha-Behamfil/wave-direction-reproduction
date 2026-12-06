# -*- coding: utf-8 -*-
'Val lists.'





import sys, os, json, hashlib
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

WD = os.environ.get("OE_RUN_DIR", 'local_inputs/P083/project_data')
E1 = os.path.join(WD, "e1_results")


GROUPS = {
    "short": {"leads": [1, 3, 6, 12, 24, 48, 72], "val_rng": 777,
              "window": 'Issue interval [tr_hi+CTX+1, te_lo-maxL-1), original short-lead protocol'},
    "long": {"leads": [120, 168, 240, 360, 540, 720], "val_rng": 778,
             "window": 'Issue interval [tr_hi+CTX+1, te_lo-maxL-1), original long-lead protocol'},
    "180d": {"leads": [4320], "val_rng": 779,
             "window": 'Closed issue interval [201600,206063] in the frozen _b2_axis180 protocol. All targets are in 2024.'},
}

def generate(ax, group, n=256):
    'Generate.'
    g = GROUPS[group]
    leads = g["leads"]
    T, npts, tr_hi, te_lo = ax["T"], ax["n"], ax["tr_hi"], ax["te_lo"]
    maxL = max(leads)
    if group == "180d":
        lo, hi = tr_hi, te_lo - 1 - maxL          
    else:
        lo, hi = tr_hi + 168 + 1, te_lo - maxL - 1  
    rng = np.random.default_rng(g["val_rng"])
    va = rng.integers(lo, hi + 1, size=n)
    vp = rng.integers(0, npts, size=n)
    
    M0S, M0C, CALS, CALC = ax["M0S"], ax["M0C"], ax["CALS"], ax["CALC"]
    cond_ok = np.ones(n, bool)
    for L in leads:
        cond_ok &= np.isfinite(M0S[va + L, vp]) & np.isfinite(M0C[va + L, vp])
        cond_ok &= np.isfinite(CALS[va + L]) & np.isfinite(CALC[va + L])
    label_ok = np.ones(n, bool)
    for L in leads:
        s = ax["feat"][va + L, vp, 0]; c = ax["feat"][va + L, vp, 1]
        label_ok &= np.isfinite(s) & np.isfinite(c) & ~((s == 0) & (c == 0))
    digest = hashlib.md5(np.concatenate([va.astype(np.int32), vp.astype(np.int32)]).tobytes()).hexdigest()[:12]
    return {"group": group, "issue_idx": va.astype(np.int32), "grid_id": vp.astype(np.int32),
            "leads": leads, "valid": label_ok & cond_ok, "label_ok": label_ok,
            "cond_ok": cond_ok, "digest": digest, "window": g["window"], "val_rng": g["val_rng"]}

def save_list(ax, group):
    d = generate(ax, group)
    f = os.path.join(E1, f"_val_list_{group}.npz")
    np.savez_compressed(f, issue_idx=d["issue_idx"], grid_id=d["grid_id"],
                        valid=d["valid"], label_ok=d["label_ok"], cond_ok=d["cond_ok"],
                        leads=np.array(d["leads"], np.int32))
    meta = {"group": d["group"], "digest": d["digest"], "window": d["window"],
            "val_rng": d["val_rng"], "n": len(d["issue_idx"]),
            "n_valid": int(d["valid"].sum()), "n_label_ok": int(d["label_ok"].sum()),
            "note": 'Fixed validation sample of 256 keys for model selection. This list is shared within the group and independent of training seeds. Full-window evaluation is reported separately.'}
    json.dump(meta, open(os.path.join(E1, f"_val_list_{group}_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    return meta

def load_list(group):
    z = np.load(os.path.join(E1, f"_val_list_{group}.npz"))
    meta = json.load(open(os.path.join(E1, f"_val_list_{group}_meta.json"), encoding="utf-8"))
    return z, meta

if __name__ == "__main__":
    from _tx_common import load_axis
    ax = load_axis()
    out = {}
    for grp in GROUPS:
        m = save_list(ax, grp)
        out[grp] = m
        print(f"{grp}: digest={m['digest']}, valid{m['n_valid']}/{m['n']} (targetok={m['n_label_ok']})")
    print('Created the fixed validation list with a separate random generator, shared within the group.')
