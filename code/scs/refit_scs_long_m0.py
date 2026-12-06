"""Refit the SCS long forecast heads using the selected R2 climatology."""

import json
from pathlib import Path

import numpy as np

from rebuild_scs_m0 import clock_values, AXIS, CONTROL, MODELS, OUT, TRAIN_END, VAL_END, digest, interpolate


LEADS = (120, 168, 240, 360, 540, 720, 4320)
LAMBDAS = (0.25, 0.5, 2.0, 10.0, 50.0, 200.0, 1000.0, 5000.0)
RESULT = OUT / "long_forecasts"


def circ_error(forecast, truth):
    return np.abs((forecast - truth + 180) % 360 - 180)


def slow_features(feat, doy):
    # Preserve the archived B2 reductions and window construction.
    uv = [np.nanmean(feat[:, :, c], axis=1) for c in (6, 7)]

    def trail(x, w):
        sums = np.cumsum(np.insert(x, 0, 0.0))
        out = np.empty(len(x))
        out[w-1:] = (sums[w:] - sums[:-w]) / w
        out[:w-1] = sums[1:w] / np.arange(1, w)
        return out

    u24, v24, u72, v72, u168, v168 = [trail(x, w) for w in (24, 72, 168) for x in uv]
    return np.column_stack((u24, v24, u72, v72, u168, v168, u24-u168, v24-v168,
                            np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25), np.ones(len(doy))))


def predict(features, weights, base):
    rotation = features @ weights.reshape(weights.shape[0], -1)
    a = rotation.reshape(len(features), base.shape[1], 2)
    return (base + np.rad2deg(np.arctan2(a[..., 0], a[..., 1]))) % 360


def main():
    selection = json.loads((OUT / "selection_and_provenance.json").read_text(encoding="utf-8"))
    source = OUT / "m0_table.npz"
    assert selection["table_sha256"] == digest(source)
    RESULT.mkdir(exist_ok=True)
    feat = np.load(AXIS / "feat.npy", mmap_mode="r")
    clock=clock_values()
    with np.load(MODELS / "grid_meta.npz") as grid, np.load(source) as m0:
        doy, hr = clock["doy"], clock["hour"]
        db, hb = grid["doy_bins"], grid["hour_bins"]
        sin, cos = m0["m0_s_mwd"], m0["m0_c_mwd"]

    def direction(rows):
        labels = feat[rows, :, :2].astype(float)
        assert np.isfinite(labels).all() and np.any(labels != 0, axis=2).all()
        return np.rad2deg(np.arctan2(labels[..., 0], labels[..., 1]))

    def prior(start, stop):
        angle = np.empty((stop-start, feat.shape[1]), dtype=np.float32)
        for i in range(start, stop, 512):
            j = min(i+512, stop)
            args = doy[i:j], hr[i:j], db, hb
            angle[i-start:j-start] = np.rad2deg(np.arctan2(interpolate(sin, *args), interpolate(cos, *args)))
        return angle

    # Fit and select across all leads before accessing any test targets.
    trainval_base = prior(0, VAL_END)
    f = slow_features(feat[:VAL_END], doy[:VAL_END])
    specs = {"slow11": f, "season3": f[:, -3:]}
    cert = dict(m0_sha256=selection["table_sha256"], fit_target_last_row=TRAIN_END-1,
                validation_target_last_row=VAL_END-1, per_lead={})
    for h in LEADS:
        tr = np.arange(168, TRAIN_END-h)
        vr = np.arange(TRAIN_END, VAL_END-h, 24)
        assert (tr+h)[-1] < TRAIN_END <= (vr+h)[0] <= (vr+h)[-1] < VAL_END
        targets = direction(vr+h)
        base = trainval_base[vr+h].astype(float)
        rhs_by_model = {k: np.zeros((v.shape[1], feat.shape[1]*2)) for k, v in specs.items()}
        for j in range(0, len(tr), 2048):
            key = tr[j:j+2048]
            delta = np.deg2rad(direction(key+h) - trainval_base[key+h])
            s = np.stack((np.sin(delta), np.cos(delta)), axis=-1).reshape(len(key), -1)
            for k, matrix in specs.items():
                rhs_by_model[k] += matrix[key].T @ s
        info = {"n_train_times": len(tr), "n_validation_times": len(vr),
                "m0_val_deg": float(circ_error(base, targets).mean())}
        for name, design in specs.items():
            gram = design[tr].T @ design[tr]
            eye = np.eye(gram.shape[0])
            curve = {}
            for lam in (LAMBDAS[1:] if h == 4320 else LAMBDAS):
                w = np.linalg.solve(gram + lam*eye, rhs_by_model[name]).reshape(gram.shape[0], feat.shape[1], 2)
                err = float(circ_error(predict(design[vr], w, base), targets).mean())
                curve[lam] = err
            best = min(curve, key=curve.__getitem__)
            w = np.linalg.solve(gram + best*eye, rhs_by_model[name]).reshape(gram.shape[0], feat.shape[1], 2)
            path = RESULT / f"L{h}_{name}.npz"
            np.savez_compressed(path, W=w.transpose(1, 0, 2), lam=best)
            info[name] = dict(lam=best, scores=curve, sha256=digest(path))
        cert["per_lead"][h] = info
        print(f"{h} h validation locked", flush=True)
    (RESULT / "selection_before_test.json").write_text(json.dumps(cert, indent=2), encoding="utf-8")
    base_test = prior(VAL_END, len(doy))
    f = slow_features(feat, doy)
    summary = {}
    for h in LEADS:
        te = np.arange(VAL_END, len(doy)-h)
        methods = ("slow11", "season3", "m0")
        sums = np.empty((len(te), 3))
        weights = {}
        for name in methods[:2]:
            path = RESULT / f"L{h}_{name}.npz"
            assert cert["per_lead"][h][name]["sha256"] == digest(path)
            with np.load(path) as saved:
                weights[name] = saved["W"].transpose(1, 0, 2)
        for a in range(0, len(te), 512):
            b = min(a+512, len(te))
            keys = te[a:b]
            y = direction(keys+h)
            base = base_test[keys+h-VAL_END].astype(float)
            sums[a:b, 0] = circ_error(predict(f[keys], weights["slow11"], base), y).sum(1)
            sums[a:b, 1] = circ_error(predict(f[keys, -3:], weights["season3"], base), y).sum(1)
            sums[a:b, 2] = circ_error(base, y).sum(1)
        n = np.full(len(te), feat.shape[1], dtype=np.int32)
        np.savez_compressed(RESULT / f"L{h}_sufficient.npz", issue_idx=te, target_idx=te+h,
                            lead=h, methods=methods, error_by_issue=sums, n_by_issue=n)
        summary[h] = dict(zip(methods, (sums.sum(0)/n.sum()).tolist()))
    (RESULT / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
