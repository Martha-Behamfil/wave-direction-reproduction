"""Regenerate the manuscript's paired comparisons from deposited signed totals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from block_bootstrap import bootstrap_family


ROOT = Path(__file__).resolve().parents[2]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def from_file(entry):
    result = []
    with np.load(ROOT/entry["ledger"], allow_pickle=False) as fields:
        off = fields["offset"]
        keys, counts, sums = (fields[k] for k in ("key", "counts", "sums"))
    assert len(off) == len(entry["comparisons"]) + 1
    assert (np.diff(off)>0).all() and off[-1] == len(keys) == len(counts) == len(sums)
    for j, item in enumerate(entry["comparisons"]):
        start, stop = off[j:j+2]
        n, d = counts[start:stop], sums[start:stop]
        assert n.sum() == item["n"]
        assert np.isclose(d.sum()/n.sum(),item["difference_deg"],rtol=0,atol=1e-10)
        result.append(dict(item,keys=keys[start:stop],sums=d,counts=n))
    return result


def key(row):
    return (row["family"], int(row["lead_h"]), row["group"], row["reference"], int(row["block_days"]))


def audit(rows, saved):
    ref = {key(r):r for r in saved}
    assert len(rows)==len(ref)
    worst = dict(point=0.0, ci=0.0, holm=0.0, p=0.0)
    for r in rows:
        old = ref[key(r)]
        for c in ("n","calendar_blocks","blocks_with_pairs","B_usable","exceedances"):
            assert int(r[c])==int(old[c]), (key(r),c,r[c],old[c])
        deltas = dict(point=abs(r["difference_deg"]-float(old["difference_deg"])),
                      ci=max(abs(r[k]-float(old[k])) for k in ("ci95_low","ci95_high")),
                      holm=abs(r["holm_p"]-float(old["holm_p"])),
                      p=abs(r["p_centered"]-float(old["p_centered"])))
        for k,d in deltas.items():
            assert d < (1e-9 if k in {"point","ci"} else 1e-12), (key(r),k,d)
            worst[k] = max(worst[k],d)
    return worst


def reconstruct(out, families=None):
    data = json.loads((ROOT/"data/statistical_inputs/families.json").read_text(encoding="utf-8"))
    records = {}
    for name, entry in data["families"].items():
        if families is not None and name not in families:
            continue
        rows = from_file(entry)
        results = [value for days in entry["days"]
                   for value in bootstrap_family(rows,days,data["replicates"],entry["seed"])]
        reference = [r for r in read_csv(ROOT/entry["reference"]) if r["family"] in entry["reference_family"]]
        diffs = audit(results,reference)
        write_csv(out/f"{name}.csv",results)
        records[name] = dict(comparison_rows=len(results),max_abs_differences=diffs)
        print(f"{name}  {len(results)} rows verified",flush=True)
        if name == "short_frozen_ledger":
            # The early archived driver applied Holm across 77 rows. The
            # manuscript declares distinct families of sizes 70 and 7.
            # Calculate the declared families as well and expose both ledgers.
            from block_bootstrap import holm
            separate=[]
            for days in entry["days"]:
                subset=[r for r in results if r["block_days"]==days]
                for family in entry["reference_family"]:
                    items=[dict(r) for r in subset if r["family"]==family]
                    for r,adj in zip(items,holm([r["p_centered"] for r in items]),strict=True):
                        r["holm_p"]=float(adj)
                        separate.append(r)
            by_key = {key(r):r for r in results}
            flips=[key(r) for r in separate if (r["holm_p"]<.05)!=(by_key[key(r)]["holm_p"]<.05)]
            write_csv(out/"short_declared_separate_holm.csv",separate)
            records[name]["separate_holm_decision_changes"] = flips
    return records


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=Path("output/statistics"))
    args.add_argument("--families", nargs="+", help="Optional named subset for a quick check")
    opts = args.parse_args()
    result=reconstruct(opts.out,opts.families)
    opts.out.mkdir(parents=True, exist_ok=True)
    (opts.out/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("Verified statistical rows:",sum(r["comparison_rows"] for r in result.values()),flush=True)


if __name__=="__main__":
    main()
