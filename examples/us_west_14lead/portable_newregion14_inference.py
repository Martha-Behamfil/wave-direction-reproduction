"""Portable frozen regional replay from past-only raw fields (no fitting or labels).

Arithmetic follows the accepted newregion_external_evaluation and
newregion_full_reanalysis_test. The original E23 feature prefix is executed by
the existing AST loader; original training statements are never executed.
"""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '4'
import hashlib
import json
import numpy as np
from e23_replay import load_feature_pipeline
from lightgbm_atomic_io import load_text

LEADS = [1, 3, 6, 12, 24, 48, 72, 120, 168, 240, 360, 540, 720, 4320]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calendar(times):
    t = np.atleast_1d(times).astype('datetime64[h]')
    day = t.astype('datetime64[D]')
    year = t.astype('datetime64[Y]').astype('datetime64[D]')
    return ((day-year)/np.timedelta64(1, 'D')).astype(float)+1, ((t-day)/np.timedelta64(1, 'h')).astype(float)


def interpolate(doy, hour, table, db, hb):
    di = np.clip(np.searchsorted(db, doy), 1, len(db)-1)
    hi = np.clip(np.searchsorted(hb, hour), 1, len(hb)-1)
    fd = np.clip((doy-db[di-1])/(db[di]-db[di-1]), 0, 1)
    fh = np.clip((hour-hb[hi-1])/(hb[hi]-hb[hi-1]), 0, 1)
    tail = (None,) * (table.ndim-2)
    def expand(x):
        return x[(slice(None),)+tail]
    return (expand((1-fd)*(1-fh))*table[di-1, hi-1]
            + expand((1-fd)*fh)*table[di-1, hi]
            + expand(fd*(1-fh))*table[di, hi-1]
            + expand(fd*fh)*table[di, hi])


class PortableRegionalPredictor:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.meta = np.load(self.root/'model/regional_grid_meta.npz', allow_pickle=False)
        self.table = np.load(self.root/'model/m0_table.npz', allow_pickle=False)
        self.grid = np.load(self.root/'grid.npz', allow_pickle=False)
        self.n = len(self.grid['point_latitude'])
        self.pipe = load_feature_pipeline(self.root/'original/e23_ours_full.py',
                                         self.root/'model/regional_grid_meta.npz',
                                         self.root/'model', self.root,
                                         variant='h10', substep=1)
        self.models = {}
        for x in [dict(v, portable_folder=folder) for folder in ('short_selected','short_selected_1_3') for v in read(self.root/'model'/folder/'selection_complete.json')['selected']]:
            path = self.root/'model'/x['portable_folder']/x['file']
            assert sha(path) == x['sha256']
            self.models[x['lead']] = (x['design'], np.load(path, allow_pickle=False)['W'])
        for x in [dict(v, portable_folder=folder) for folder in ('slow_selected','slow_selected_extended') for v in read(self.root/'model'/folder/'training_selection_complete.json')['models']]:
            if x['features'] != 'slow11':
                continue
            path = self.root/'model'/x['portable_folder']/x['file']
            assert sha(path) == x['sha256']
            self.models[x['lead']] = ('slow11', np.load(path, allow_pickle=False)['W'])
        head = self.root/'model/clean6h'
        selected = read(head/'selection_frozen_before_test.json')
        assert not selected['test_labels_read']
        self.beta = float(selected['beta'])
        self.gbm = {}
        for k in ('sin', 'cos'):
            path = head/f'gbm_{k}.txt'
            assert sha(path) == selected['models'][k]['model_sha256']
            self.gbm[k] = load_text(path)
        assert sorted(self.models) == LEADS

    def predict(self, history, times):
        a = np.asarray(history, dtype=np.float32)
        times = np.asarray(times).astype('datetime64[h]')
        assert a.shape == (169, self.n, 8) and times.shape == (169,)
        assert np.all(np.diff(times) == np.timedelta64(1, 'h'))
        doy, hour = calendar(times)
        rec = dict(doy=doy, hour=hour, u=a[:, :, 2], v=a[:, :, 3], true={})
        for v, j in zip(('mwd', 'mdww', 'mdts'), (0, 4, 6)):
            rec['true'][v] = (np.rad2deg(np.arctan2(a[:, :, j], a[:, :, j+1])) % 360).astype(np.float32)
        F = self.pipe.build_feats(rec, 0)[-1]
        assert F.shape == (self.n, 347)
        valid = np.isfinite(a).all((0, 2)) & np.isfinite(F).all(1)
        um = np.nanmean(a[:, :, 2].astype(float), axis=1)
        vm = np.nanmean(a[:, :, 3].astype(float), axis=1)
        means = [x[-w:].mean() for w in (24, 72, 168) for x in (um, vm)]
        slow = np.array(means + [means[0]-means[4], means[1]-means[5],
                               np.sin(2*np.pi*doy[-1]/365.25), np.cos(2*np.pi*doy[-1]/365.25), 1.])
        assert np.isfinite(slow).all()
        prediction = np.full((self.n, len(LEADS)), np.nan)
        base = np.empty_like(prediction)
        for j, L in enumerate(LEADS):
            d, h = calendar(times[-1] + np.timedelta64(L, 'h'))
            s = interpolate(d, h, self.table['m0_s_mwd'], self.meta['doy_bins'], self.meta['hour_bins'])
            c = interpolate(d, h, self.table['m0_c_mwd'], self.meta['doy_bins'], self.meta['hour_bins'])
            b = (np.rad2deg(np.arctan2(s, c)) % 360)[0]
            base[:, j] = b
            design, W = self.models[L]
            if design == 'slow11':
                sc = np.einsum('f,pfq->pq', slow, W)
            else:
                sc = np.einsum('pf,pfq->pq', F[:, :W.shape[1]].astype(float), W.astype(float))
            if design in ('slow11', 'B'):
                rad = np.deg2rad(b)
                pred = np.rad2deg(np.arctan2(np.sin(rad)*sc[:, 1]+np.cos(rad)*sc[:, 0],
                                            np.cos(rad)*sc[:, 1]-np.sin(rad)*sc[:, 0])) % 360
            else:
                pred = np.rad2deg(np.arctan2(sc[:, 0], sc[:, 1])) % 360
            if L == 6:
                lin = pred.astype(np.float32)
                X = np.empty((self.n, 351), np.float32)
                X[:, :347] = F
                X[:, 347:] = np.stack((np.sin(np.deg2rad(lin)), np.cos(np.deg2rad(lin)),
                                       (self.grid['point_latitude']-10)/10,
                                       (self.grid['point_longitude']-100)/20), axis=1)
                rs, rc = (self.gbm[k].predict(X, num_threads=4) for k in ('sin', 'cos'))
                delta = np.rad2deg(np.arctan2(rs, rc)).astype(np.float32)
                pred = (lin+self.beta*delta) % 360
            prediction[:, j] = pred
        return prediction, base, valid


def main():
    root = Path(__file__).resolve().parent
    manifest = read(root/'SHA256_MANIFEST.json')
    for name, item in manifest.items():
        assert sha(root/name) == item['sha256'], name
    fixture = np.load(root/'raw_history_fixture.npz', allow_pickle=False)
    model = PortableRegionalPredictor(root)
    changes, base_changes, checks = [], [], 0
    for i, issue in enumerate(fixture['issue_time']):
        times = fixture['history_time'][i]
        assert times[-1] == issue and times[0] == issue-np.timedelta64(168, 'h')
        p, b, ready = model.predict(fixture['history'][i], times)
        points = fixture['point_id']
        assert ready[points].all()
        distance = lambda x, y: np.abs((x-y+180) % 360-180)
        changes.append(float(distance(p[points], fixture['expected_prediction'][i]).max()))
        base_changes.append(float(distance(b[points], fixture['expected_M0'][i]).max()))
        checks += len(points)*len(LEADS)
    largest, largest_base = max(changes), max(base_changes)
    assert largest < 1e-4 and largest_base < 1e-4, (largest, largest_base)
    result = dict(status='portable_regional_raw_history_replay_passed',issues=len(changes),
                  grid_points_in_each_raw_field=model.n,checked_site_lead_predictions=checks,
                  max_prediction_delta_deg=largest,max_M0_delta_deg=largest_base,
                  history_hours=169,leads=LEADS,beta=model.beta,labels_or_fitting_accessed=False,
                  scope='Raw past-field slice through frozen preprocessing/features and all14 frozen heads; not retraining or monthly-NetCDF ingestion verification.')
    (root/'verification_result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
