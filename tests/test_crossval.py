"""
Leave-water-years-out and leave-basin-out cross-validation (crossval.py, PyTorch 2.x).
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

import crossval
import windowing


def _station(site_id, huc8, has_upstream, n_days=400, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2020-01-01', periods=n_days, freq='D')
    doy = dates.dayofyear.to_numpy()
    base = 200.0 + 180.0 * np.sin(2.0 * np.pi * (doy - 100) / 365.25).clip(0.0)
    flow_min = np.maximum(base + rng.normal(0.0, 12.0, n_days), 10.0)
    flow_max = flow_min + np.abs(rng.normal(25.0, 8.0, n_days))
    df = pd.DataFrame({
        'Date': dates,
        'site_id': site_id,
        'huc8': huc8,
        'Min Flow': flow_min,
        'Max Flow': flow_max,
        'TMIN': 20.0 + 120.0 * np.sin(2.0 * np.pi * (doy - 105) / 365.25),
        'TMAX': 140.0 + 130.0 * np.sin(2.0 * np.pi * (doy - 105) / 365.25),
        'precipitation': np.maximum(rng.exponential(1.2, n_days) - 0.5, 0.0),
        'SWE': np.maximum(20.0 * np.sin(2.0 * np.pi * (doy - 15) / 365.25), 0.0),
        'soil_moisture': 0.0,
        'sm_observed': 0,
        'drought_index': 0.0,
        'reservoir_storage': 0.0,
        'reservoir_release': 0.0,
        'reservoir_observed': 0,
        'upstream_flow': (flow_max * 0.6 if has_upstream else 0.0),
        'upstream_observed': (1 if has_upstream else 0),
        'upstream_known_days': (3 if has_upstream else 0),
        **{c: 0.0 for c in windowing.BASIN_PRECIP_FEATURES},
        'basin_precip_observed': 0,
    })
    return df


def _report(mean, folds):
    leads = 14
    return {'n_folds': len(folds), 'windows': 100, 'mean_error_pct': mean,
            'pooled': {'all': {'error_pct': {'model': [mean] * leads, 'persistence': [mean + 1] * leads}}},
            'folds': [{'fold': i, 'test_water_years': [2020 + i], 'windows': 20, 'mean_error_pct': f}
                      for i, f in enumerate(folds)]}


def test_compare_reports_b_minus_a_by_lead_and_fold(tmp_path):
    a, b = tmp_path / 'a.json', tmp_path / 'b.json'
    a.write_text(json.dumps(_report(8.0, [8.5, 7.5, 8.0])))
    b.write_text(json.dumps(_report(7.5, [8.0, 7.7, 7.0])))
    md = crossval.compare(str(a), str(b))
    assert '| B − A | -0.50' in md
    assert 'B is better in 2 of 3 folds' in md


def test_cross_validation_end_to_end_on_synthetic_years(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    import normalize_data

    monkeypatch.setenv('OPENFLOW_LSTM_UNITS', '16')
    monkeypatch.setenv('OPENFLOW_BATCH_SIZE', '64')
    monkeypatch.setenv('OPENFLOW_FEATURE_SET', 'distilled')
    monkeypatch.setenv('OPENFLOW_TRAIN_REAL_FORECASTS', '0')
    monkeypatch.setenv('OPENFLOW_SEASONAL_ENCODER', '0')
    frame = pd.concat([_station('USGS:08276500', '13020101', True, n_days=5 * 365, seed=1),
                       _station('USGS:09114500', '14020002', False, n_days=5 * 365, seed=2)],
                      ignore_index=True)
    base = str(tmp_path)
    data = normalize_data.normalize_data(frame, artifacts_dir=base)
    os.makedirs(os.path.join(base, 'openFlowML'))
    data.to_csv(os.path.join(base, 'openFlowML', 'normalized_data.csv'), index=False)

    assert crossval.main(['--base-path', base, '--folds', '3', '--epochs', '1', '--cpu']) == 0

    with open(os.path.join(base, 'cv_report.json')) as f:
        report = json.load(f)
    assert report['backend'] == 'torch'
    assert report['n_folds'] == 3 and len(report['folds']) == 3
    years = [y for fold in report['folds'] for y in fold['test_water_years']]
    assert years == sorted(set(years))
    assert report['windows'] == sum(fold['windows'] for fold in report['folds'])
    assert set(report['pooled']['stations']) == {'USGS:08276500', 'USGS:09114500'}
    assert 'band' in report['pooled']['all']
    assert 'Cross-validation: 3 leave-water-years-out folds' in open(os.path.join(base, 'cv_report.md')).read()


def test_leave_basin_out_cv_end_to_end_with_static_attributes(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    import normalize_data

    monkeypatch.setenv('OPENFLOW_LSTM_UNITS', '16')
    monkeypatch.setenv('OPENFLOW_BATCH_SIZE', '64')
    monkeypatch.setenv('OPENFLOW_FEATURE_SET', 'distilled')
    monkeypatch.setenv('OPENFLOW_STATIC_ATTRIBUTES', '1')
    monkeypatch.setenv('OPENFLOW_SPECIFIC_DISCHARGE', '1')
    monkeypatch.setenv('OPENFLOW_TRAIN_REAL_FORECASTS', '0')
    monkeypatch.setenv('OPENFLOW_SEASONAL_ENCODER', '0')
    frame = pd.concat([_station('USGS:08276500', '13020101', True, n_days=400, seed=1),
                       _station('USGS:09114500', '14020002', False, n_days=400, seed=2)],
                      ignore_index=True)
    base = str(tmp_path)
    os.makedirs(os.path.join(base, 'openFlowML'))
    frame.to_csv(os.path.join(base, 'openFlowML', 'combined_data_all_sites.csv'), index=False)
    data = normalize_data.normalize_data(frame, artifacts_dir=base)
    data.to_csv(os.path.join(base, 'openFlowML', 'normalized_data.csv'), index=False)

    assert crossval.main(['--base-path', base, '--mode', 'leave-basin-out', '--folds', '2', '--epochs', '1', '--cpu']) == 0

    report = json.loads(open(os.path.join(base, 'cv_report.json')).read())
    assert report['mode'] == 'leave-basin-out'
    assert report['static_attributes'] is True
    assert report['flow_units'] == 'mm_day'
    assert report['n_folds'] == 2
    held_sites = [s for fold in report['folds'] for s in fold['test_sites']]
    assert sorted(held_sites) == ['USGS:08276500', 'USGS:09114500']
    assert 'leave-basin-out folds (zero-shot transfer)' in open(os.path.join(base, 'cv_report.md')).read()
