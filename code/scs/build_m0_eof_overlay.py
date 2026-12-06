"""Rebuild the 24 shared-in-space H10 columns after the M0 change."""

import json
import os
from pathlib import Path
import sys

import numpy as np

from rebuild_scs_m0 import AXIS, CONTROL, MODELS, OUT, ROOT, TRAIN_END, clock_values, digest


FIELDS = ("mwd", "mdww", "mdts")
SLOT = slice(279, 303)
CHUNK = 2000


def anomaly(p, feat, doy, hour, field, start, stop):
    i = 2 * FIELDS.index(field)
    raw = feat[start:stop, :, i:i+2]
    angle = np.mod(np.rad2deg(np.arctan2(raw[:, :, 0], raw[:, :, 1])), 360).astype(np.float32)
    s, c = p._sc(angle)
    bs, bc = p.m0_sc(doy[start:stop], hour[start:stop], field)
    d = np.arctan2(s, c) - np.arctan2(bs, bc)
    d = np.arctan2(np.sin(d), np.cos(d))
    return (np.sin(d).astype(np.float32), np.cos(d).astype(np.float32))


def fit_basis(p, feat, doy, hour, reference):
    n = feat.shape[1]
    result = {k: v for k, v in reference.items() if k.endswith(("w_u", "w_v"))}
    for field in FIELDS:
        mean = np.zeros((2, n))
        gram = np.zeros((2, n, n))
        for start in range(0, TRAIN_END, CHUNK):
            for j, a in enumerate(anomaly(p, feat, doy, hour, field, start, min(start + CHUNK, TRAIN_END))):
                vals = a.astype(np.float64)
                mean[j] += vals.sum(axis=0)
                gram[j] += vals.T @ vals
        for j, component in enumerate(("s", "c")):
            name = f"{field}_{component}"
            mu = mean[j] / TRAIN_END
            w, vec = np.linalg.eigh(gram[j] / TRAIN_END - np.outer(mu, mu))
            top = vec[:, np.argsort(w)[::-1][:4]]
            signs = np.sign((top * reference[f"eof_{name}"]).sum(axis=0))
            assert np.all(signs)
            result[f"eof_{name}"] = (top * signs).astype(np.float32)
            result[f"mu_{name}"] = mu.astype(np.float32)
        print("EOF trained for", field, flush=True)
    return result


def project(p, feat, doy, hour, basis):
    coefficient = np.empty((len(doy), 24), dtype=np.float32)
    for start in range(0, len(doy), CHUNK):
        stop = min(start + CHUNK, len(doy))
        offset = 0
        for field in FIELDS:
            for component, vals in zip(("s", "c"), anomaly(p, feat, doy, hour, field, start, stop)):
                name = f"{field}_{component}"
                coefficient[start:stop, offset:offset+4] = (vals - basis[f"mu_{name}"]) @ basis[f"eof_{name}"]
                offset += 4
    return coefficient


def main():
    source = OUT / "m0_table.npz"
    cert = json.loads((OUT / "selection_and_provenance.json").read_text(encoding="utf-8"))
    assert digest(source) == cert["table_sha256"]
    config = Path(os.environ.get("PAPER_H10_CONFIG", CONTROL / "h10_cache/config.json"))
    os.environ["OE_H10_CACHE_CONFIG"] = str(config.resolve())
    sys.path[:0] = [str(ROOT / "code/dl_shared"), str(ROOT / "model_assets/scs_feature_source/src")]
    from cached_aux import get_cache
    from predictor import Predictor

    p = Predictor(model_dir=str(MODELS))
    feat = np.load(AXIS / "feat.npy", mmap_mode="r")
    times = clock_values()
    with np.load(source) as new:
        doy, hour, table = times["doy"], times["hour"], dict(new)
    legacy = dict(p.EOF)
    p.M0 = table
    path_basis = OUT / "eof_basis_h10.npz"
    basis_index = OUT / "eof_basis_inputs.json"
    basis_inputs = dict(m0_sha256=digest(source), feat_sha256=cert["feat_sha256"],
                        legacy_eof_sha256=digest(MODELS / "eof_basis_h10.npz"))
    if path_basis.exists() and basis_index.exists() and json.loads(
            basis_index.read_text(encoding="utf-8")) == dict(basis_inputs, output=digest(path_basis)):
        with np.load(path_basis, allow_pickle=False) as resume:
            basis = dict(resume)
    else:
        basis = fit_basis(p, feat, doy, hour, legacy)
        np.savez_compressed(path_basis, **basis)
        basis_index.write_text(json.dumps(dict(basis_inputs, output=digest(path_basis)), indent=2),
                               encoding="utf-8")
    p.EOF = basis
    coefficients = project(p, feat, doy, hour, basis)
    assert np.isfinite(coefficients).all()
    cache = get_cache()
    differences = []
    for row in (220, 4344, 100000, 201599, 201600, 210384, 223296):
        indices = np.arange(row-7, row+8)
        start = int(indices[0])-168
        fields = {}
        for j, v in enumerate(FIELDS):
            fields[v] = np.mod(np.rad2deg(np.arctan2(feat[start:row+8, :, j*2],
                                                     feat[start:row+8, :, j*2+1])), 360).astype(np.float32)
        data = dict(doy=doy[start:row+8], hour=hour[start:row+8], u=feat[start:row+8, :, 6],
                    v=feat[start:row+8, :, 7], true=fields)
        selected = np.arange(len(indices)) * 31
        reference = p.build_feats(data, 0, "h10")[indices-start, selected]
        previous = cache.gather(indices, selected)
        previous[:, SLOT] = coefficients[indices]
        np.testing.assert_array_equal(np.isfinite(previous), np.isfinite(reference))
        differences.append(float(np.max(np.abs(reference-previous))))
    assert max(differences) < 1e-4, differences
    path_coef = OUT / "h10_m0_cols279_302_by_hour.npy"
    np.save(path_coef, coefficients, allow_pickle=False)
    info = dict(m0_sha256=digest(source), eof_sha256=digest(path_basis), coefficient_sha256=digest(path_coef),
                base_cache_signature=cache.signature, changed_h10_columns_0_based=list(range(SLOT.start, SLOT.stop)),
                eof_fit_last=TRAIN_END-1, shape=coefficients.shape, reference_abs_deltas=differences)
    (OUT / "h10_m0_overlay_provenance.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
