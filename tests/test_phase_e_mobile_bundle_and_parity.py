"""
Phase E & Final Quality-Audit verification suite:
  1. Phase B–D Quality Audit fixes:
     - MetaStacker smooth linear interpolation of conformal scales across hourly (72h) vs daily (14d) horizons
     - Non-US (Chile DGA:10704002) `ml_inference.prepare_inputs` auto-timezone (America/Santiago),
       zero US-only api.weather.gov Stage IV calls, Southern Hemisphere +pi solar phase, and global area_km2 fallback
     - `torch_train.train_pipeline(..., static_schema='global')` 14-feature HydroATLAS training
  2. Phase E Golden Parity Vectors:
     - Colorado snowmelt/monsoon river (`DWR:CLAFTCCO`) + Chilean Patagonian glacial river (`DGA:10704002`)
     - Exact preprocessing invariants, tail mass conservation, and PyTorch <-> ONNX parity (< 1e-4)
  3. Phase E Mobile Release Bundle Packager & Release Gate:
     - Full `export_mobile_bundle.build_mobile_bundle` + `verify_mobile_bundle`
     - SHA-256 checksum verification + tamper detection
     - CoreML 8+ iOS18 FP16 bundle size budget (< 5 MB) + native rolled `mil.lstm` ops
     - `basins.sqlite` catalog integrity (US + Chile 14-feature rows)
     - Reference spec (`docs/ON_DEVICE_INFERENCE_V3.md`) & Swift parity math (`docs/swift/OpenFlowOnDeviceMath.swift`)
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_ROOT = os.path.join(REPO_ROOT, 'openFlowML')
if ML_ROOT not in sys.path:
    sys.path.insert(0, ML_ROOT)


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _has_coreml() -> bool:
    try:
        import coremltools  # noqa: F401
        return True
    except ImportError:
        return False


def _has_ort() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _has_torch(), reason='PyTorch not installed')
def test_audit_meta_stacker_smooth_hourly_conformal_interpolation():
    """Audit Fix #1: 72-hour fusion interpolates Day-1..Day-14 conformal scales smoothly instead of jumping to Day-14."""
    import torch
    import meta_stacker as ms

    net = ms.MetaStackerNet(num_specialists=4, context_dim=5, hidden_dim=16, max_steps=14)
    with torch.no_grad():
        # Ramp base scale cleanly from 0.05 (Day 1) to 0.70 (Day 14)
        ramp = torch.linspace(0.05, 0.70, 14).view(1, 14)
        net.q_lo_scale.copy_(ramp)
        net.q_hi_scale.copy_(ramp)

    n_fc = 72
    l1_p = np.full((1, n_fc, 4), 5.0, dtype='float32')
    l1_m = np.ones((1, n_fc, 4), dtype='float32')
    ctx = np.zeros((1, n_fc, 5), dtype='float32')  # zero disagreement & neural_width -> pure conformal scale
    out = ms.predict_meta_stacker(net, l1_p, l1_m, ctx)
    half_hi = out['fused_quantiles'][0, :, 2] - out['fused_quantiles'][0, :, 1]
    # Hour 0 must match tight Day-1 scale (~0.05), NOT jump to Day-14 scale (~0.70)!
    assert half_hi[0] == pytest.approx(0.05, abs=0.01)
    assert half_hi[-1] == pytest.approx(0.70, abs=0.01)
    assert half_hi[0] < half_hi[36] < half_hi[-1]


def test_audit_non_us_chile_inference_timezone_solar_and_no_us_basin_precip(monkeypatch):
    """Audit Fixes #3 & #5: Chile DGA inference auto-uses America/Santiago, skips US Stage IV/NWS, and flips solar phase."""
    import combine_data
    import ml_inference
    import normalize_data
    from data import gauge_providers, get_basin_precip, global_catalog

    # Fail loudly if US-only Stage IV/NWS basin precip is ever called for a Chilean river!
    def _forbid_us_basin_precip(*a, **kw):
        raise AssertionError("US-only get_basin_precip.inference_daily must not be called for Chile!")

    monkeypatch.setattr(get_basin_precip, 'inference_daily', _forbid_us_basin_precip)

    dates_hist = pd.date_range('2025-10-01', '2026-01-15', freq='D')
    flow_df = pd.DataFrame({
        'Date': dates_hist.strftime('%Y-%m-%d'),
        'Min Flow': np.full(len(dates_hist), 10000.0),
        'Max Flow': np.full(len(dates_hist), 10000.0),
    })
    wx_hist = pd.DataFrame({
        'Date': dates_hist.strftime('%Y-%m-%d'),
        'TMIN': np.full(len(dates_hist), 60.0),
        'TMAX': np.full(len(dates_hist), 210.0),
        'precipitation': np.full(len(dates_hist), 2.0),
    })
    dates_fc = pd.date_range('2026-01-16', periods=14, freq='D', name='Date')
    wx_fc = pd.DataFrame({
        'TMIN': np.full(14, 70.0),
        'TMAX': np.full(14, 220.0),
        'precipitation': np.full(14, 1.0),
    }, index=dates_fc)

    seen_tz = {}

    def _fake_fetch_flow(site_id, start, end):
        return flow_df.copy()

    def _fake_fetch_and_proc(prefix, sid, start, end, flow, **kw):
        return {
            'noaa_data': wx_hist.copy(),
            'swe_data': pd.DataFrame(columns=['Date', 'SWE']),
            'sm_data': pd.DataFrame(columns=['Date', 'soil_moisture']),
            'drought_data': pd.DataFrame(columns=['Date', 'drought_index']),
            'reservoir_data': pd.DataFrame(columns=['Date', 'reservoir_storage', 'reservoir_release']),
            'basin_precip_data': pd.DataFrame(),
            'upstream_data': pd.DataFrame(columns=['Date', 'upstream_flow']),
            'upstream_known_days': 0,
            'energy_data': pd.DataFrame(),
            'hydro_data': pd.DataFrame(),
            'gridded_swe_data': pd.DataFrame(),
            'prior_data': pd.DataFrame(columns=['Date', 'prior_flow']),
            'gw_data': pd.DataFrame(columns=['Date', 'gw_storage_index']),
            'huc8': 'CL107',
            'latitude': -43.1856,
            'longitude': -71.8628,
        }

    def _fake_forecast_weather(lat, lon, tz, site_id=None):
        seen_tz['tz'] = tz
        return wx_fc.copy()

    monkeypatch.setattr(gauge_providers, 'fetch_daily_flow', _fake_fetch_flow)
    monkeypatch.setattr(combine_data, 'fetch_and_process_data', _fake_fetch_and_proc)
    monkeypatch.setattr(ml_inference, 'forecast_weather', _fake_forecast_weather)

    art = {
        'training_config': {
            'encoder_days': 60,
            'decoder_days': 14,
            'encoder_features': ['TMIN', 'TMAX', 'precipitation', 'Min Flow', 'Max Flow', 'doy_sin', 'doy_cos'],
            'decoder_features': ['TMIN', 'TMAX', 'precipitation', 'doy_sin', 'doy_cos'],
            'target_features': ['Min Flow', 'Max Flow'],
            'static_schema': 'global',
            'static_features': list(global_catalog.GLOBAL_STATIC_FEATURE_NAMES),
            'static_scalers': {f: {'mean': 0.0, 'scale': 1.0} for f in global_catalog.GLOBAL_STATIC_FEATURE_NAMES},
            'flow_units': 'mm_day',   # forces global area_km2 fallback check!
            'disabled_sources': ['SMAP', 'DROUGHT', 'RESERVOIR', 'UPSTREAM', 'ENERGY',
                                 'HYDRO_FORCING', 'GRIDDED_SWE', 'GROUNDWATER', 'PRIOR'],
        },
        'scalers': {
            'TMIN': {'mean': 50.0, 'scale': 50.0, 'transform': 'identity'},
            'TMAX': {'mean': 180.0, 'scale': 50.0, 'transform': 'identity'},
            'precipitation': {'mean': 0.5, 'scale': 0.8, 'transform': 'log1p'},
            'Min Flow': {'mean': 1.5, 'scale': 1.0, 'transform': 'log1p'},
            'Max Flow': {'mean': 1.5, 'scale': 1.0, 'transform': 'log1p'},
        },
        'station_index': {},
        'basin_index': {},
        'registry': {},
        'station_attributes': {},  # deliberately empty -> tests Chile flagship area_km2 + static fallback!
    }

    prep = ml_inference.prepare_inputs('DGA:10704002', art, today='2026-01-15')
    assert seen_tz['tz'] == 'America/Santiago'
    assert prep['info']['area_km2'] == pytest.approx(4460.0)
    assert prep['inputs']['static_input'].shape == (1, 14)
    assert np.isfinite(prep['inputs']['static_input']).all()
    # Verify Southern Hemisphere solar phase (+pi) on Jan 16 decoder day 0
    dec_x = prep['inputs']['decoder_input'][0]
    exp_sin, exp_cos = normalize_data.solar_day_of_year_features(pd.Series(['2026-01-16']), latitude=-43.1856)
    assert dec_x[0, 3] == pytest.approx(exp_sin[0], abs=1e-5)
    assert dec_x[0, 4] == pytest.approx(exp_cos[0], abs=1e-5)


@pytest.mark.skipif(not _has_torch(), reason='PyTorch not installed')
def test_phase_e_mobile_bundle_golden_vectors_tamper_gate_and_swift_contract(tmp_path):
    """End-to-end Phase E release bundle build, SHA-256 verification, tamper rejection, and Colorado+Chile parity."""
    import export_mobile_bundle as emb
    import golden_vectors as gv
    import meta_stacker as ms
    import triple_clock_model as tcm

    student = tcm.TripleClockHydroModel(
        encoder_features=28,
        decoder_features=18,
        target_features=2,
        static_features=14,
        seasonal_features=8,
        seasonal_steps=36,
        hourly_encoder_features=8,
        hourly_decoder_features=8,
        lstm_units=64,
        seasonal_units=16,
        hourly_units=32,
        use_hydro_moe=False,
    )
    meta = ms.MetaStackerNet(num_specialists=4, context_dim=5, hidden_dim=24, max_steps=14)

    bundle_dir = str(tmp_path / 'release_v3')
    built = emb.build_mobile_bundle(
        bundle_dir,
        student,
        meta,
        model_version='v3.0.0-test',
        export_coreml=_has_coreml(),
    )
    assert os.path.exists(built['manifest_path'])
    assert os.path.exists(built['contract_path'])
    assert os.path.exists(built['golden_path'])
    assert os.path.exists(built['sqlite_path'])

    # Full release gate verification
    ver = emb.verify_mobile_bundle(bundle_dir)
    assert ver['verified'] is True
    assert ver['basin_count'] >= 10
    assert ver['coreml_total_bytes'] < 5 * 1024 * 1024
    if _has_ort():
        assert ver['parity']['student_onnx_max_diff'] < 1e-4
        assert ver['parity']['meta_onnx_max_diff'] < 1e-4
    assert ver['parity']['colorado_poudre_tail_mass_err'] < 1e-4
    assert ver['parity']['chile_futaleufu_tail_mass_err'] < 1e-4

    # Check golden vectors contain both Colorado snowmelt/monsoon & Chile Patagonia glacial cases
    with open(built['golden_path']) as f:
        gv_doc = json.load(f)
    assert set(gv_doc['rivers'].keys()) == {'colorado_poudre', 'chile_futaleufu'}
    assert gv_doc['rivers']['colorado_poudre']['site_id'] == 'DWR:CLAFTCCO'
    assert gv_doc['rivers']['chile_futaleufu']['site_id'] == 'DGA:10704002'
    assert gv_doc['model_vectors']['student']['cases']['chile_futaleufu']['site_id'] == 'DGA:10704002'
    # Verify Chile meta case has routing weight strictly 0.0
    cl_w = np.asarray(gv_doc['model_vectors']['meta']['cases']['chile_futaleufu']['expected_outputs']['fused_weights'])
    assert float(np.max(np.abs(cl_w[:, :, 1]))) == 0.0

    # Tamper detection: modifying any artifact must fail SHA-256 verification
    with open(built['contract_path'], 'a') as f:
        f.write(' ')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        emb.verify_mobile_bundle(bundle_dir)

    # Verify Phase E documentation & Swift reference parity file exist and define all contract symbols
    spec_path = os.path.join(REPO_ROOT, 'docs', 'ON_DEVICE_INFERENCE_V3.md')
    swift_path = os.path.join(REPO_ROOT, 'docs', 'swift', 'OpenFlowOnDeviceMath.swift')
    assert os.path.isfile(spec_path)
    assert os.path.isfile(swift_path)
    swift_src = open(swift_path, encoding='utf-8').read()
    for sym in ('solarDayOfYear', 'cfsToSpecificDischarge', 'specificDischargeToCfs',
                'scaleValue', 'invertValue', 'eckhardtBaseflow', 'glacierMeltIndex',
                'synthesizeTailHourly', 'OpenFlowGoldenParityDocument'):
        assert sym in swift_src


@pytest.mark.skipif(not _has_torch(), reason='PyTorch not installed')
def test_post_integration_torch_triple_clock_pipeline_end_to_end(tmp_path):
    """End-to-end smoke of torch_train.train_triple_clock_pipeline -> KD -> GBDT -> Meta -> Phase E verified bundle."""
    import hourly_windowing
    import normalize_data
    import release_check
    import torch_train
    from data import global_catalog

    dates = pd.date_range('2024-01-01', periods=320, freq='D')
    doy = dates.day_of_year.to_numpy(dtype=float)
    rows = []
    for sid, huc, lat, base_q in (
        ('USGS:09070500', '14010001', 39.64, 1400.0),
        ('DGA:10704002', 'CL107', -43.18, 9500.0),
    ):
        q = base_q * (1.0 + 0.4 * np.sin(2.0 * np.pi * doy / 365.25))
        rows.append(pd.DataFrame({
            'site_id': sid,
            'huc8': huc,
            'latitude': lat,
            'Date': dates,
            'Min Flow': q * 0.92,
            'Max Flow': q * 1.08,
            'TMIN': 20.0 + 90.0 * np.sin(2.0 * np.pi * doy / 365.25),
            'TMAX': 140.0 + 100.0 * np.sin(2.0 * np.pi * doy / 365.25),
            'precipitation': np.maximum(0.0, 2.5 + 3.0 * np.cos(2.0 * np.pi * doy / 30.0)),
            'SWE': np.maximum(0.0, 120.0 * np.cos(2.0 * np.pi * (doy - 90.0) / 365.25)),
            'upstream_flow': 0.0,
            'upstream_observed': 0,
            'upstream_known_days': 0,
        }))
    raw = pd.concat(rows, ignore_index=True)

    art_dir = str(tmp_path / 'tc_run')
    norm = normalize_data.normalize_data(raw, artifacts_dir=art_dir)
    with open(os.path.join(art_dir, 'scalers.json')) as f:
        scalers = json.load(f)
    with open(os.path.join(art_dir, 'station_index.json')) as f:
        station_index = json.load(f)
    with open(os.path.join(art_dir, 'basin_index.json')) as f:
        basin_index = json.load(f)

    # Provide native hourly obs for the US gauge only (Chile stays daily-only to test masked multi-task!)
    hrs = pd.date_range('2024-01-01', periods=320 * 24, freq='h', tz='UTC')
    h_df = pd.DataFrame({
        'time_utc': hrs,
        'flow_cfs': 1400.0 + 120.0 * np.sin(2.0 * np.pi * hrs.hour.to_numpy() / 24.0),
        'precip_h': 0.1,
        'temp_h': 10.0,
        'srad_h': 200.0,
    })
    hourly_by_site = {
        'USGS:09070500': hourly_windowing.build_station_hourly_index(h_df, flow_scaler=scalers.get('Max Flow')),
    }

    res = torch_train.train_triple_clock_pipeline(
        norm, scalers, station_index, basin_index,
        base_path=art_dir,
        hourly_by_site=hourly_by_site,
        station_attrs=global_catalog.build_global_catalog(include_chile_flagships=True),
        feature_set='distilled',
        static_schema='global',
        use_seasonal_encoder=True,
        lstm_units=16,
        seasonal_units=8,
        hourly_units=8,
        student_lstm_units=12,
        student_seasonal_units=8,
        student_hourly_units=8,
        use_hydro_moe=True,
        distill_student=True,
        ensemble_size=1,
        epochs=1,
        student_epochs=1,
        meta_epochs=5,
        batch_size=16,
        force_cpu=True,
        export_artifacts=True,
        export_coreml=_has_coreml(),
    )

    for key in ('model_path', 'teacher_path', 'meta_path', 'gbdt_path'):
        assert os.path.isfile(res[key])
    for fname in ('training_config.json', 'upstream_gauges.json', 'basin_zones.json',
                  'quality_report.json', 'manifest.json', 'basins.sqlite',
                  'mobile_contract.json', 'golden_parity_vectors.json'):
        assert os.path.isfile(os.path.join(art_dir, fname)), f"Missing {fname}"
    assert res['training_config']['architecture'] == 'triple_clock_mts_lstm'
    assert res['exported']['verification']['verified'] is True

    # Verify release_check accepts the bundle schema & SHA-256 digests (ignoring only 1-epoch synthetic quality gate)
    rc_issues = [p for p in release_check.problems(art_dir) if not p.startswith('quality gate failed')]
    if _has_coreml():
        assert rc_issues == []
    else:
        assert all(p.startswith('no mobile model') for p in rc_issues)

