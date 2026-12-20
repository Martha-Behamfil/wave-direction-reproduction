"""Canonical centered paired calendar-block bootstrap and Holm correction."""

import numpy as np

def holm(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    assert p.ndim == 1 and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted

def equal(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)

def daily_dependence(keys, sums, counts, length):
    day = keys // 24
    n = np.bincount(day, weights=counts, minlength=length)
    numer = np.bincount(day, weights=sums, minlength=length)
    daily = np.divide(numer, n, out=np.full(length, np.nan), where=n > 0)
    result = {"days_with_pairs": int(np.count_nonzero(n))}
    for lag in (1, 7, 14, 28):
        a, b = daily[:-lag], daily[lag:]
        paired = np.isfinite(a) & np.isfinite(b)
        x, y = a[paired], b[paired]
        r = np.corrcoef(x, y)[0, 1] if len(x) >= 3 and min(x.std(), y.std()) > 0 else None
        result[f"acf_lag{lag}d"] = None if r is None else float(r)
        result[f"acf_lag{lag}d_count"] = len(x)
    return result

def bootstrap_family(rows, days, replicates, seed):
    # Draw from the full calendar of each comparison. Within a calendar, the same
    # weights carry all methods and stations. A sampled empty block has S=N=0.
    hours = days * 24
    block_sizes = [(r["exposure_hours"] - 1) // hours + 1 for r in rows]
    outputs = []
    for size in sorted(set(block_sizes)):
        members = [r for r, nb in zip(rows, block_sizes) if nb == size]
        numer = np.column_stack([np.bincount(r["keys"] // hours, weights=r["sums"],
                                             minlength=size) for r in members])
        denom = np.column_stack([np.bincount(r["keys"] // hours, weights=r["counts"],
                                             minlength=size) for r in members])
        points = numer.sum(0) / denom.sum(0)
        equal(points, [r["difference_deg"] for r in members])
        rng = np.random.default_rng(seed + days * 100 + size)
        boot = np.full((replicates, len(members)), np.nan)
        for start in range(0, replicates, 4096):
            stop = min(start + 4096, replicates)
            weights = rng.multinomial(size, [1 / size] * size, size=stop - start).astype(float)
            n, s = weights @ denom, weights @ numer
            np.divide(s, n, out=boot[start:stop], where=n > 0)
        for j, row in enumerate(members):
            b = boot[:, j]
            b = b[np.isfinite(b)]
            point, block_n = points[j], denom[:, j]
            assert len(b) > replicates * 0.95 and np.count_nonzero(block_n) >= 2
            # Centered absolute-tail bootstrap, i.e. S* - theta_hat N* under H0.
            tails = int(np.sum(np.abs(b - point) >= abs(point)))
            p = (tails + 1) / (len(b) + 1)
            d = {k: v for k, v in row.items() if k not in ("keys", "sums", "counts", "exposure_hours")}
            d.update(block_days=days, calendar_blocks=size, blocks_with_pairs=int(np.count_nonzero(block_n)),
                     count_balance_index=float(block_n.sum() ** 2 / (block_n @ block_n)),
                     B_requested=replicates, B_usable=len(b), exceedances=tails,
                     p_centered=p, p_mc_se=float(np.sqrt(p * (1 - p) / len(b))),
                     mc_floor_hit=tails == 0, ci95_low=float(np.quantile(b, 0.025)),
                     ci95_high=float(np.quantile(b, 0.975)))
            outputs.append(d)
    adjusted = holm([r["p_centered"] for r in outputs])
    for row, p in zip(outputs, adjusted):
        row["holm_p"] = float(p)
    return outputs

