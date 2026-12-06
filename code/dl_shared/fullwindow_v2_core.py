"""Boundary, known-calendar and one-forward scoring primitives for full-window evaluation."""
import numpy as np

def window_plan(total_rows, issue_start, points, leads, limit_hours=0):
    end = total_rows - min(leads) - 1
    if limit_hours:
        end = min(end, issue_start + limit_hours - 1)
    counts = {int(L): max(0, min(end, total_rows - L - 1) - issue_start + 1) * points for L in leads}
    return end, counts

def calendar_coordinates(origin, rows):
    times = np.datetime64(origin, 'h') + np.asarray(rows, dtype=np.int64).astype('timedelta64[h]')
    days = times.astype('datetime64[D]')
    years = days.astype('datetime64[Y]').astype('datetime64[D]')
    doy = (days - years).astype('timedelta64[D]').astype(np.int64) + 1
    hour = (times - days.astype('datetime64[h]')).astype('timedelta64[h]').astype(np.int64)
    return doy, hour

class KnownTargetConditions:
    """Extend only calendar/climatology lookup, never actual observations."""
    def __init__(self, ax, leads, origin='2001-01-01T00'):
        self.ax, self.leads, self.total = ax, leads, ax['T']
        self.future_lookups = 0
        extra = max(leads) - min(leads)
        doy, hour = calendar_coordinates(origin, np.arange(self.total, self.total + extra))
        if extra:
            angle = np.deg2rad(ax['p'].m0_deg(doy, hour))
            self.future = dict(M0S=np.sin(angle).astype(np.float32), M0C=np.cos(angle).astype(np.float32),
                               CALS=np.sin(2*np.pi*doy/365.25).astype(np.float32),
                               CALC=np.cos(2*np.pi*doy/365.25).astype(np.float32))
        else:
            self.future = {}

    def __call__(self, issue, point):
        cols = []
        for lead in self.leads:
            rows = issue + lead
            past = rows < self.total
            self.future_lookups += int((~past).sum())
            for name in ('M0S', 'M0C', 'CALS', 'CALC'):
                values = np.empty(len(rows), np.float32)
                if name.startswith('M0'):
                    values[past] = self.ax[name][rows[past], point[past]]
                    if (~past).any():
                        values[~past] = self.future[name][rows[~past] - self.total, point[~past]]
                else:
                    values[past] = self.ax[name][rows[past]]
                    if (~past).any():
                        values[~past] = self.future[name][rows[~past] - self.total]
                cols.append(values)
        return np.stack(cols, axis=1)

def predict_once_and_score(predict, label_reader, issue, point, leads, total_rows):
    """One model call returns every head; labels are read only inside the real data axis."""
    y = np.asarray(predict(), dtype=np.float64).reshape(len(issue), len(leads), 2)
    if not np.isfinite(y).all() or not (np.sum(y*y, axis=2) > 1e-20).all():
        raise ValueError('Non-finite or undefined model direction; preserve last evaluation checkpoint')
    degrees = np.rad2deg(np.arctan2(y[:, :, 0], y[:, :, 1])) % 360
    error = np.zeros((len(issue), len(leads)), np.float64)
    valid = np.zeros_like(error, dtype=bool)
    for li, lead in enumerate(leads):
        covered = issue + lead < total_rows
        positions = np.flatnonzero(covered)
        if not len(positions):
            continue
        target = np.asarray(label_reader(issue[positions] + lead, point[positions]), dtype=np.float64)
        ok = np.isfinite(target).all(axis=1) & np.any(target != 0, axis=1)
        positions = positions[ok]
        truth = np.rad2deg(np.arctan2(target[ok, 0], target[ok, 1])) % 360
        error[positions, li] = np.abs((degrees[positions, li] - truth + 180) % 360 - 180)
        valid[positions, li] = True
    degrees[~valid] = np.nan
    return degrees.astype(np.float32), error, valid

def spatial_patches(feat, issue, point, patch_ids, mean, std, context=168):
    """Vectorized version of the original geographic-patch reader, with land exactly zero."""
    pids = patch_ids[np.asarray(point)]
    hist_rows = np.asarray(issue)[:, None] - context + np.arange(context)[None, :]
    safe = np.maximum(pids, 0)
    values = feat[hist_rows[:, :, None, None], safe[:, None, :, :], :8]
    values = np.nan_to_num((values - mean[:8]) / std[:8], 0)
    return np.where((pids >= 0)[:, None, :, :, None], values, np.float32(0)).astype(np.float32)
