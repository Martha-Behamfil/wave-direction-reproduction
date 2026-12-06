"""Small reusable paired statistics implementation; no file IO on import."""
import numpy as np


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
    assert len(ids) >= 2, "At least two genuine timestamp blocks are required"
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
                block_hours=block_hours, anchor_issue_idx=anchor_idx, seed=seed,
                min_resolvable_p=2 / (nboot + 1),
                p_formula="min(1,2*(min(count(bootstrap_mean<=0),count(bootstrap_mean>=0))+1)/(B+1))",
                weighting="resampled block error totals divided by resampled valid sample totals")


def holm(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    assert p.ndim == 1 and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted
