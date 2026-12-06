"""Prepare short-lead reference evidence and integrate the checked nine-run return."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_short_return import check_archive
from control_followup import atomic_json, stamp
from finalize_r2_compute import EARLIER, END, ROOT, START, add, proposed
from recalculate_frozen_statistics import bootstrap_family, source_digest, write_csv
from rebuild_scs_m0 import AXIS, CONTROL, MODELS, OUT as M0_OUTPUT, interpolate
from refit_scs_long_m0 import circ_error


def classical(lead, t, n):
    path = EARLIER / f'T1b_ar24_L{lead}_lag00_intercept.npz'
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['issue_idx'], t)
        np.testing.assert_array_equal(z['n_by_issue'], n)
        return path, z['persistence_t_error_total'], z['ar24_error_total']


def m0_reference():
    table = M0_OUTPUT / 'm0_table.npz'
    clock_path = CONTROL / 'axis_clock.npz'
    grid_path = MODELS / 'grid_meta.npz'
    axis = AXIS / 'feat.npy'
    selection = json.loads((M0_OUTPUT / 'selection_and_provenance.json').read_text(encoding='utf-8'))
    assert source_digest(table) == selection['table_sha256']
    with np.load(clock_path, allow_pickle=False) as clock, np.load(grid_path, allow_pickle=False) as grid, np.load(table, allow_pickle=False) as m0:
        doy, hour = clock['doy'], clock['hour']
        db, hb = grid['doy_bins'], grid['hour_bins']
        sin, cos = m0['m0_s_mwd'], m0['m0_c_mwd']
    feat = np.load(axis, mmap_mode='r')
    n_all, sums = [], []
    for start in range(START, END, 512):
        stop = min(start + 512, END)
        args = doy[start:stop], hour[start:stop], db, hb
        estimate = np.rad2deg(np.arctan2(interpolate(sin, *args), interpolate(cos, *args))).astype(np.float32)
        labels = feat[start:stop, :, :2].astype(float)
        valid = np.isfinite(labels).all(axis=2) & (labels != 0).any(axis=2) & np.isfinite(estimate)
        truth = np.rad2deg(np.arctan2(labels[..., 0], labels[..., 1]))
        n_all.extend(valid.sum(axis=1))
        sums.extend(np.where(valid, circ_error(estimate, truth), 0.0).sum(axis=1))
    return np.array(n_all), np.array(sums), [table, grid_path, clock_path, axis]


def references():
    report = {}
    count_by_target, sums_by_target, m0_sources = m0_reference()
    m0_hashes = {str(p.relative_to(ROOT.parent)): source_digest(p) for p in m0_sources}
    for lead in (1, 3, 6, 12, 24, 48, 72):
        source, t, n, error = proposed(lead)
        classical_source, persistence, ar24 = classical(lead, t, n)
        np.testing.assert_array_equal(count_by_target[t + lead - START], n)
        m0 = sums_by_target[t + lead - START]
        m0_source = ROOT / 'worker_round_3_acceptance' / 'out' / 'A3_ablation' / f'R3_test_perissue_L{lead}.npz'
        if m0_source.exists():
            with np.load(m0_source, allow_pickle=False) as z:
                np.testing.assert_array_equal(z['issue_idx'], t)
                np.testing.assert_array_equal(z['m0full_n_by_issue'], n)
                np.testing.assert_allclose(m0 / n, z['m0full_err_sum_by_issue'] / n, rtol=0, atol=1e-4)
        count = int(n.sum())
        report[str(lead)] = {
            'pairs': count,
            'proposed_mae': float(error.sum() / count),
            'persistence_mae': float(persistence.sum() / count),
            'ar24_mae': float(ar24.sum() / count),
            'full_train_m0_mae': float(m0.sum() / count),
            'input_sha256': {str(p.relative_to(ROOT.parent)): source_digest(p)
                             for p in (source, classical_source)},
        }
    atomic_json(HERE / 'short_lead_four_matched_references.json', {'m0_inputs': m0_hashes, 'leads': report})
    return report


def paired(path):
    bundle = HERE / 'handoff_files'
    protocol = json.loads((bundle / 'return_protocol.json').read_text(encoding='utf-8'))
    with np.load(bundle / 'test_keys_and_valid_counts_by_lead.npz', allow_pickle=False) as reference:
        results = check_archive(path, protocol, reference)
    families = {'proposed_vs_residual': [], 'residual_vs_persistence': [], 'residual_vs_ar24': []}
    per_seed = []
    for lead in protocol['leads']:
        _, t, n, error = proposed(lead)
        _, persistence, ar24 = classical(lead, t, n)
        for arch in ('dlinear', 'itrans', 'patchtst'):
            values = [results[f'{arch}__s{s}'][lead][2] for s in (42, 43, 44)]
            maes = np.array([v.sum() / n.sum() for v in values])
            per_seed.append({'arch': arch, 'lead_h': lead, 'seed42': maes[0],
                             'seed43': maes[1], 'seed44': maes[2],
                             'mean': maes.mean(), 'sd_ddof1': maes.std(ddof=1)})
            predicted = np.mean(values, axis=0)
            add(families['proposed_vs_residual'], 'proposed_vs_residual', lead, arch, 'residual', t, n, error, predicted)
            add(families['residual_vs_persistence'], 'residual_vs_persistence', lead, arch, 'persistence', t, n, predicted, persistence)
            add(families['residual_vs_ar24'], 'residual_vs_ar24', lead, arch, 'ar24', t, n, predicted, ar24)
    write_csv(HERE / 'short_lead_baseline_per_seed_errors.csv', per_seed)
    for family, rows in families.items():
        assert len(rows) == 9
        stats = [row for b in (7, 14, 28) for row in bootstrap_family(rows, b, 200_000, 20261203)]
        write_csv(HERE / f'short_lead_baseline_{family}_9_paired_comparisons.csv', stats)
    stamp('accepted_short_return', file_sha256=source_digest(path), runs=9, statistical_families=3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--return-zip', type=Path)
    args = parser.parse_args()
    if args.return_zip:
        paired(args.return_zip)
    else:
        report = references()
        stamp('waiting_for_task_return', block_families_reviewed=8, reference_leads=len(report), task_runs_required=9)
        for lead, row in report.items():
            print(lead, {k: round(v, 5) for k, v in row.items() if isinstance(v, float)}, flush=True)


if __name__ == '__main__':
    main()
