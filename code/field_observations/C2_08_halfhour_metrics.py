# -*- coding: utf-8 -*-
"""C2 step 8: pooled / per-window metrics for the half-hour record sets (kept vs all) from C2_halfhour_appendix.csv, plus a few
summary numbers used in the findings report. Read-only."""
import os, sys, csv, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
ROOT = 'local_inputs/P046/lunwen_xiugai'
OUTD = os.path.join(ROOT, '_second_revision_R2_20261201', 'round_2_20261202', "out", "C2_datawell")
A = list(csv.DictReader(open(os.path.join(OUTD, "C2_halfhour_appendix.csv"), encoding="utf-8-sig")))
def met(errs):
    e = np.asarray(errs, float)
    return (int(e.size), float(e.mean()), float(np.sqrt((e ** 2).mean())), float(np.median(e)))
out = {}
for setname, sel in (("kept", [r for r in A if r["decision"] == "KEEP"]), ("all_halfhourly", A)):
    for od in ("peak", "mean"):
        for north in ("raw", "plus11_Jan_rule", "minus10p71_Apr_rule"):
            res = {}
            for w in ("W1_2026-01-25", "W2_2026-04-03", "W3_2026-04-05", "POOLED"):
                rows = [r for r in sel if w == "POOLED" or r["window"] == w]
                res[w] = {m: met([float(r["err_%s_%s_%s" % (od, north, m)]) for r in rows]) for m in ("ERA5", "M0", "prop_L1", "prop_L6", "prop_L24")}
                res[w]["distinct_hours"] = len(set(r["nearest_target_hour_utc"] for r in rows))
            out["%s|%s|%s" % (setname, od, north)] = res
json.dump(out, open(os.path.join(OUTD, "C2_halfhour_metrics.json"), "w", encoding="utf-8"), indent=1)
for k in out:
    if k.endswith("|raw"):
        print(k, {w: (out[k][w]["ERA5"][0], round(out[k][w]["ERA5"][1], 2), round(out[k][w]["M0"][1], 2), round(out[k][w]["prop_L1"][1], 2), round(out[k][w]["prop_L6"][1], 2), round(out[k][w]["prop_L24"][1], 2), out[k][w]["distinct_hours"]) for w in out[k]})
# distance ranges
for w in ("W1_2026-01-25", "W2_2026-04-03", "W3_2026-04-05"):
    k = [float(r["dist_to_cell_km"]) for r in A if r["window"] == w and r["decision"] == "KEEP" and r["dist_to_cell_km"]]
    print(w, "kept dist to cell km min/max", round(min(k), 3), round(max(k), 3), "n", len(k))
