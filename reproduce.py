"""Regenerate and cross-check the third-revision results and figures."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from shutil import copy2
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parent
STATS = ROOT / "code/statistics"


def run(args, logs):
    stem=Path(args[0]).stem
    with (logs/(stem+".log")).open("w",encoding="utf-8") as stream:
        process=subprocess.run([sys.executable,"-B","-X","utf8",*map(str,args)],cwd=ROOT,
                               stdout=stream,stderr=subprocess.STDOUT,check=False)
    if process.returncode:
        details=(logs/(stem+".log")).read_text(encoding="utf-8").strip()
        raise RuntimeError(f"{stem} exited with {process.returncode}\n{details[-8000:]}")
    print(f"{stem}: passed",flush=True)


def verify_axis(path, records, region):
    result={}
    for name,digest in records.items():
        with (path/name).open("rb") as f:
            actual=file_digest(f,"sha256").hexdigest()
        assert actual==digest,(region,name,actual,digest)
        result[name]=actual
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"output")
    p.add_argument("--quick",action="store_true",help="Check manifests and point estimates only")
    p.add_argument("--rebuild-axes",action="store_true",help="Rebuild both installed raw ERA5 datasets")
    p.add_argument("--assets",type=Path,help="Install original release archives from this directory first")
    p.add_argument("--figure-dpi",type=int,default=300)
    args=p.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
    os.environ.setdefault("OMP_NUM_THREADS","4")
    os.environ.setdefault("MKL_NUM_THREADS","4")
    start=perf_counter()
    out=args.output.resolve()
    logs=out/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    report={"scope":"Manifest and point estimates" if args.quick else "Statistical replay, figure generation and revision 3 checks"}
    if args.assets is not None:
        run(["install_data.py","--assets",args.assets.resolve()],logs)
    use_fixture=[] if args.quick else ["--cpu-fixture"]
    run(["run_checks.py",*use_fixture,"--log",out/"quick_checks.json"],logs)
    report["quick_checks"]=str((out/"quick_checks.json").relative_to(out))
    if not args.quick:
        run(["code/field_observations/reproduce_table11f.py"],logs)
        field=json.loads((logs/"reproduce_table11f.log").read_text(encoding="utf-8"))
        run(["code/statistics/replay_paper_statistics.py","--out",out/"statistics"],logs)
        sys.path.insert(0,str(STATS))
        from verify_paper_tables import verify
        cells=verify(out/"statistics",out/"tables",field)
        report.update(base_checked_numerical_tables=cells,base_checked_numerical_positions=sum(cells.values()))
        figures=out/"figures"
        run(["code/figures/render_figures.py","--out",figures,"--dpi",str(args.figure_dpi)],logs)
        for f in (ROOT/"reference_figures").glob("Fig*.png"):
            copy2(f,figures/f.name)
        assert {p.name for p in figures.glob("*.png")}>={f"Fig{i:02d}.png" for i in range(1,16)}
        report["figures"]={"regenerated":[4,8,9,10,11,12,13,14,15],
                            "versioned_originals":[1,2,3,5,6,7],
                            "complete_reference_figure_sets":"reference_figures/manuscript"}
        tables=out/"tables/manuscript_layout"
        tables.mkdir(exist_ok=True)
        for f in (ROOT/"reference_tables").iterdir():
            if f.is_file():
                copy2(f,tables/f.name)
        report["layout_table_count"]=len(list(tables.glob("Table_*.csv")))
    if args.rebuild_axes:
        scs=out/"axes/scs"
        west=out/"axes/west"
        run(["code/era5_axis/build_scsera5_axis.py","--raw",ROOT/"data/raw/era5_scs","--out",scs],logs)
        run(["code/era5_axis/build_west_axis.py","--raw",ROOT/"data/raw/era5_west","--out",west],logs)
        scsv=json.loads((ROOT/"configs/scs_axis/verification.json").read_text(encoding="utf-8"))
        s={"feat.npy":scsv["feat_sha256"],**{n:scsv[n+"_sha256"] for n in ("times.npy","year.npy","month.npy")}}
        w=json.loads((ROOT/"configs/west_axis_verification.json").read_text(encoding="utf-8"))
        report["axes"]={"scs":verify_axis(scs,s,"scs"),"west":verify_axis(west,w,"west")}
        run(["code/scs/replay_short_heads.py","--axis",scs],logs)
        short=json.loads((logs/"replay_short_heads.log").read_text(encoding="utf-8"))
        report["scs_short_raw_axis_probe"]={
            "issue_lead_means":len(short),"forecasts":sum(row["n"] for row in short),
            "max_abs_issue_mae_delta_deg":max(row["abs_delta"] for row in short)}
        run(["code/regional/evaluate_frozen_west.py","--axis",west,"--out",out/"west_raw_probe","--probe"],logs)
        report["west_raw_axis_probe"]=json.loads((out/"west_raw_probe/recompute_summary.json").read_text(encoding="utf-8"))[
            "in_situ_prediction_check"]
    if not args.quick:
        os.environ.update(WAVE_OUTPUT=str(out), WAVE_DPI=str(args.figure_dpi),
                          WAVE_REFIT="1" if args.rebuild_axes else "0")
        steps=["short","field"]
        if args.rebuild_axes:
            steps.extend(["fit_long","extend","stats","season","diagnostic","compare"])
        steps.extend(["paper","plots"])
        for stage in steps:
            run(["revision3/"+stage+".py"],logs)
        report["revision3_stages"]=steps
        report["revision3_tables"]=json.loads((out/"revision3/table_checks.json").read_text(encoding="utf8"))
        report["figures"]["additional_panels"]=["Fig08_training.png","Fig14_validation.png"]
        for item in report["figures"]["additional_panels"]:
            assert (figures/item).stat().st_size>0,item
    report["elapsed_seconds"]=round(perf_counter()-start,2)
    (out/"reproduction_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
