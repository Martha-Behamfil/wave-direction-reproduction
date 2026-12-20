"""Evaluate a selected South China Sea persistence-residual model on the 2025+ axis.

Example from the source root:
    python revision3/training/evaluate.py --checkpoint revision3/R4/weights/gru__s42/best.pt --probe --out output/gru-probe
    python revision3/training/evaluate.py --checkpoint output/fit-gru42/best.pt --out output/gru-full

Leave validation.json beside a new best.pt. Choose a new output directory each time.
The default rebuilds h10 features in memory, one aligned 512-hour block at a time.
One forward pass uses one complete issue grid. Only 1, 3 and 6 h enter the scores.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np
import torch

LEADS = (1, 3, 6, 12, 24, 48, 72)
SCORED = LEADS[:3]
BEGIN, END, POINTS = 210384, 223376, 563


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def identify(root, checkpoint):
    """Bind the model to its archived protocol or its own training log."""
    digest = sha(checkpoint)
    rel = root / "revision3"
    meta = read(root / "data/release_assets.json")
    files = next(a["files"] for a in meta["assets"] if a["name"] == "revision3-checkpoints.zip")
    path = checkpoint.resolve().as_posix()
    direct = [f for f in files if path.endswith("/" + f["path"])]
    if direct:
        require(direct[0]["sha256"] == digest, "Checkpoint hash differs from the release manifest.")
    log = checkpoint.with_name("validation.json")
    if log.is_file() and not direct:
        run = read(log)
        require(run["history"] and run["protocol"] in ("five-year", "matched", "early"), "Invalid fit log.")
        info = dict(arch=run["arch"], seed=run["seed"], protocol=run["protocol"],
                    selected_step=run["history"][-1]["best_step"], checkpoint_sha256=digest,
                    source="fresh fit", smoke=run["smoke"], native_rnn=run.get("native_rnn", False))
        return info, None
    matches = direct or [f for f in files if f["sha256"] == digest]
    require(matches, "Unknown checkpoint. Keep the validation.json file from train.py beside best.pt.")
    f = matches[0]
    _, group, folder, tag, _ = f["path"].split("/")
    arch, seed = tag.split("__s")
    if group == "R4":
        lock = rel / "R4/selection_before_test.json"
        require(sha(lock) == lock.with_suffix(".sha256").read_text().split()[0], "Invalid selection record.")
        record = read(lock)["items"][tag]
        key = "prefix" if folder == "prefix16" else "final"
        require(record[key + "_best_sha256"] == digest, "Weight differs from locked selection.")
    reference = (rel / group / "prefix16" / tag / "per_issue.npz" if folder == "prefix16"
                 else rel / group / "per_issue" / (tag + ".npz"))
    info = dict(arch=arch, seed=int(seed), protocol={"R1":"five-year", "R2":"matched",
                "R3":"matched", "R4":"early"}[group], checkpoint_sha256=digest,
                source=f["path"], smoke=False, native_rnn=False)
    return info, reference


def conditions(ax, overlay, five):
    """Append only calendar and climatology features for targets past the axis end."""
    idx = np.arange(BEGIN, END + max(LEADS))
    dates = np.datetime64("2001-01-01T00") + idx.astype("timedelta64[h]")
    days = dates.astype("datetime64[D]")
    doy = ((days - days.astype("datetime64[Y]").astype("datetime64[D]")).astype(int) + 1).astype(float)
    hour = (idx % 24).astype(float)
    count = END - BEGIN
    require(np.array_equal(doy[:count], ax["doy"][BEGIN:]) and
            np.array_equal(hour[:count], ax["hour"][BEGIN:]), "Calendar mismatch.")
    if five:
        degrees = ax["p"].m0_deg(doy, hour)
    else:
        degrees = np.concatenate(list(overlay.target_degrees(ax["p"], doy, hour)))
    rad = np.deg2rad(degrees.astype(np.float32))
    phi = 2 * np.pi * doy / 365.25
    sin, cos = np.sin(rad), np.cos(rad)
    sy, cy = np.sin(phi).astype(np.float32), np.cos(phi).astype(np.float32)
    require(np.isfinite(rad).all() and rad.shape == (len(idx), POINTS), "Invalid M0 angles.")

    def at(t):
        cols = []
        for lead in LEADS:
            j = t + lead - BEGIN
            cols.extend((sin[j], cos[j], np.full(POINTS, sy[j], np.float32), np.full(POINTS, cy[j], np.float32)))
        return np.stack(cols, axis=1)
    return at


def feature_rows(ax, overlay, five, cache):
    """Recreate the public cache builder's block boundaries and left history."""
    indices = np.arange(POINTS)
    block, first = None, None

    def at(t):
        nonlocal block, first
        ti = np.full(POINTS, t)
        if cache is None:
            start = (t // 512) * 512
            if start != first:
                block = None
                first = start
                lo = max(0, start - 168)
                sl = slice(lo, min(END, start + 512))
                window = dict(doy=ax["doy"][sl], hour=ax["hour"][sl], u=ax["_u"][sl], v=ax["_v"][sl],
                              true={k:v[sl] for k,v in ax["_true"].items()})
                block = ax["p"].build_feats(window, 0, "h10")[start-lo:]
            base = block[t-first]
        else:
            base = cache.gather(ti, indices)
        aux = np.concatenate([base, np.broadcast_to(ax["SLOW11"][t], (POINTS, 11))], axis=1)
        return (aux if five else overlay.overlay(aux, ti)).astype(np.float32)
    return at


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2], help="Source root")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Study checkpoint or train.py best.pt")
    ap.add_argument("--axis", type=Path, help="Rebuilt SCS directory, default output/axes/scs")
    ap.add_argument("--cache", type=Path, help="Optional base h10 directory generated by build_cache.py")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--native-rnn", action="store_true", help="Use native recurrent operations on CUDA")
    ap.add_argument("--probe", action="store_true", help="Only first and last eligible issue of each lead")
    ap.add_argument("--out", type=Path, required=True, help="New output directory")
    args = ap.parse_args()
    started = perf_counter()
    root = args.root.resolve()
    here = root / "revision3/training"
    axis = args.axis or root / "output/axes/scs"
    info, reference = identify(root, args.checkpoint)
    require(not args.out.exists(), "Choose an unused output directory.")
    if info["smoke"] and not args.probe:
        raise ValueError("Smoke-test models are only for --probe.")
    device = args.device
    if device == "auto":
        device = "cpu" if args.probe or not torch.cuda.is_available() else "cuda"
    require(device == "cpu" or torch.cuda.is_available(), "CUDA is unavailable.")
    native = device == "cuda" and info["arch"] in ("gru", "bilstm", "lstm") and (args.native_rnn or info["native_rnn"])
    if native:
        torch.backends.cudnn.enabled = False
    os.environ["PAPER_SCS_AXIS"] = str(axis.resolve())
    sys.path[:0] = [str(here), str(root / "code/dl_short_residual")]
    import _tx_common as tx
    import overlay
    from feature_cache import H10Cache
    print("Evaluating", info["source"], device, "probe" if args.probe else "full window", flush=True)
    conf = read(root / "configs/scs_axis/verification.json")
    for name in ("feat.npy", "year.npy", "times.npy"):
        key = "feat_sha256" if name == "feat.npy" else name + "_sha256"
        require(sha(axis/name) == conf[key], "Axis hash mismatch: " + name)
    model = tx.build_model(info["arch"], 28, 14)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()
    ax = tx.load_axis()
    require((ax["T"], ax["n"], ax["te_lo"], ax["tr_hi"]) == (END, POINTS, BEGIN, 201600), "Axis mismatch.")
    five = info["protocol"] == "five-year"
    cache = None
    if args.cache:
        cfg = read(args.cache / "config.json")
        source = cfg["source"]
        require(cfg["signature"] == hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
                "Cache signature mismatch.")
        require(source["feat"] == conf["feat_sha256"] and source["year"] == conf["year.npy_sha256"],
                "Cache axis mismatch.")
        for name in ("m0_table.npz", "eof_basis_h10.npz", "grid_meta.npz"):
            require(sha(Path(ax["p"].model_dir)/name) == source[name], "Incompatible cache source: " + name)
        cache = H10Cache(args.cache, END, POINTS, 347, 512, cfg["signature"])
    history = tx.make_build_hist(ax, *tx.channel_stats(ax))
    aux_at = feature_rows(ax, overlay, five, cache)
    tf_at = conditions(ax, overlay, five)
    print("Axis and conditioning inputs ready.", flush=True)
    with np.load(here/"axes.npz", allow_pickle=False) as ref:
        keys = {lead:ref[f"L{lead}_issue_idx"] for lead in SCORED}
        counts = {lead:ref[f"L{lead}_n_by_issue"] for lead in SCORED}
    for lead in SCORED:
        require(np.array_equal(keys[lead], np.arange(BEGIN, END-lead)), "Invalid reference issue index.")
    master = sorted({int(t) for v in keys.values() for t in (v[0], v[-1])}) if args.probe else keys[1]
    result = {lead:[] for lead in SCORED}
    grids = np.arange(POINTS)
    feat = ax["feat"]
    with torch.no_grad():
        for i, step in enumerate(master):
            t = int(step)
            H = history(np.full(POINTS, t), grids)
            A, TF = aux_at(t), tf_at(t)
            mask = np.isfinite(H).all((1,2)) & np.isfinite(A).all(1) & np.isfinite(TF).all(1)
            inputs = [torch.as_tensor(np.ascontiguousarray(data[mask]), device=device)
                      for data in (H, A, grids.astype(np.int64), TF)]
            raw = model(*inputs).reshape(-1, 7, 2).double().cpu().numpy()
            require(np.isfinite(raw).all(), "Non-finite model output.")
            delta = np.degrees(np.arctan2(raw[...,0], raw[...,1]))
            anc = feat[t, mask, :2].astype(np.float64)
            require(np.isfinite(anc).all() and np.any(anc != 0, axis=1).all(), "Invalid issue direction.")
            anchor = np.degrees(np.arctan2(anc[:,0], anc[:,1]))
            for j, lead in enumerate(SCORED):
                if t >= END-lead or (args.probe and t not in (BEGIN, END-1-lead)):
                    continue
                sc = feat[t+lead, mask, :2].astype(np.float64)
                use = np.isfinite(sc).all(1) & (sc != 0).any(1)
                truth = np.degrees(np.arctan2(sc[use,0], sc[use,1])) % 360.0
                pred = (anchor[use] + delta[use,j]) % 360.0
                diff = np.abs(pred - truth) % 360.0
                total = float(np.minimum(diff, 360.0 - diff).sum())
                result[lead].append((t, int(use.sum()), total))
            if (i+1) % 500 == 0:
                print("Issues evaluated", i+1, "/", len(master), flush=True)
    output = {}
    scores = {}
    for lead in SCORED:
        tag = f"L{lead}_"
        idx, n, err = map(np.asarray, zip(*result[lead]))
        sel = [0, -1] if args.probe else slice(None)
        require(np.array_equal(keys[lead][sel], idx) and np.array_equal(counts[lead][sel], n), "Key/count mismatch.")
        require(np.isfinite(err).all() and np.all((err >= 0) & (err <= 180*n)), "Invalid circular error.")
        output[tag+"issue_idx"] = idx.astype(np.int64)
        output[tag+"n_by_issue"] = n.astype(np.int32)
        output[tag+"error_total"] = err.astype(np.float64)
        row = dict(issues=len(idx), pairs=int(n.sum()), mae_deg=float(err.sum()/n.sum()))
        if reference is not None:
            with np.load(reference, allow_pickle=False) as v:
                require(np.array_equal(v[tag+"issue_idx"][sel],idx) and
                        np.array_equal(v[tag+"n_by_issue"][sel],n), "Archived key/count mismatch.")
                stored = v[tag+"error_total"][sel]
            row["archived_mae_deg"] = float(stored.sum()/n.sum())
            row["mae_change_deg"] = row["mae_deg"] - row["archived_mae_deg"]
            row["max_issue_mae_change_deg"] = float(np.max(np.abs(err-stored)/n))
        scores[str(lead)] = row
    report = dict(scope="first and last issues only" if args.probe else "full window",
                  model=info, device=device, native_rnn=native, torch=torch.__version__, numpy=np.__version__,
                  feature_path="cache" if cache else "on demand", units="degrees", leads=scores,
                  elapsed_seconds=round(perf_counter()-started, 2))
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out/("probe.npz" if args.probe else "per_issue.npz"), **output)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

