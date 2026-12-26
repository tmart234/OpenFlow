"""
Offline verification suite for:
  1. Smart Zero-Auth Reservoir Operations:
     - 4-to-6 column reservoir_mapping.txt parsing (capacity_af + outflow_nws_lid)
     - Scale-invariant causal physics (fill_frac, headroom_mm, fill_change_7d, spill_risk, release_mm)
     - Strict 0.0 neutrality on unregulated basins & zero future leakage
     - Decoder planned/held release windowing (build_windows == build_indexed_windows parity)
     - Zero-auth NWPS planned-release live fetch + dead-channel pruning
  2. Triple-Clock + Level-2 OpenFlowMeta (PyTorch & ONNX) + Tabular GBDT Live Inference & Fusion:
     - ml_inference.load_artifacts auto-detecting Triple-Clock + OpenFlowMeta + tabular_gbdt.pkl
     - predict / predict_full returning daily, native 96h + mass-conserving tail hourly, and GBDT
     - OpenFlowMeta ONNX lead-bin evaluation across hourly horizons (T=72 vs T_onnx=14)
     - fusion.blend_forecasts with native ml_hourly + ONNX OpenFlowMeta + meta_flow_scaler
  3. Post-Training Hindcast Charts wired into torch_train.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_DIR = os.path.join(REPO_ROOT, 'openFlowML')
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)


# ---------------------------------------------------------------------------
# 1. Smart Zero-Auth Reservoir Operations
# ---------------------------------------------------------------------------

def test_reservoir_mapping_extended_6col_and_planned_release(tmp_path, monkeypatch):
    from data import get_reservoir, nwps

    cfg = tmp_path / 'reservoirs.txt'
    cfg.write_text(
        "# 6-col extended + 4-col legacy mix\n"
        "USGS:09234500, Flaming Gorge Reservoir, 3001, 3002, 3788700, GRZU1\n"
        "USGS:09163500, Blue Mesa Reservoir, 76, , 940800\n"
        "USGS:09163500, Ruedi Reservoir, 711, 716, 102373, RUDC2\n"
        "USGS:LEGACY, Legacy Dam, 10, 11\n"
    )

    # Backward-compatible 3-tuple API unchanged
    legacy = get_reservoir.load_mapping(str(cfg))
    assert legacy['USGS:09234500'] == [('Flaming Gorge Reservoir', '3001', '3002')]
    assert legacy['USGS:LEGACY'] == [('Legacy Dam', '10', '11')]

    # Rich specs, summed capacities, outflow LIDs & known days
    assert get_reservoir.site_capacity_af('USGS:09234500', str(cfg)) == pytest.approx(3788700.0)
    assert get_reservoir.site_capacity_af('USGS:09163500', str(cfg)) == pytest.approx(940800.0 + 102373.0)
    assert get_reservoir.site_capacity_af('USGS:LEGACY', str(cfg)) is None
    assert get_reservoir.site_outflow_lids('USGS:09234500', str(cfg)) == ['GRZU1']
    assert get_reservoir.site_outflow_lids('USGS:09163500', str(cfg)) == ['RUDC2']
    assert get_reservoir.site_known_days('USGS:09234500', 14, str(cfg)) == get_reservoir.RESERVOIR_RFC_KNOWN_DAYS
    assert get_reservoir.site_known_days('USGS:LEGACY', 14, str(cfg)) == 0
    assert get_reservoir.site_known_days('USGS:UNREGULATED', 14, str(cfg)) == 0

    # Zero-auth NWPS planned-release fetch
    fc_times = pd.date_range('2026-05-10 00:00', periods=72, freq='h', tz='UTC')
    fake_payload = {
        'forecast': {
            'data': [
                {'validTime': t.isoformat(), 'primary': 5.0, 'secondary': 1.8}  # kcfs -> 1800 cfs
                for t in fc_times
            ]
        }
    }
    monkeypatch.setattr(nwps, 'get_stageflow', lambda lid: fake_payload if lid == 'GRZU1' else None)
    dates = pd.date_range('2026-05-10', periods=7, freq='D')
    planned = get_reservoir.fetch_live_planned_release('USGS:09234500', dates, tz='UTC', mapping_path=str(cfg))
    assert planned.iloc[0] == pytest.approx(1800.0)
    assert planned.iloc[2] == pytest.approx(1800.0)
    assert np.isnan(planned.iloc[5])


def test_reservoir_physics_causal_scale_invariant_and_neutral_on_unregulated():
    from data import hydro_state

    n = 40
    dates = pd.date_range('2025-05-01', periods=n, freq='D')

    # Unregulated river: all 5 physics features MUST be identically 0.0
    df_unreg = pd.DataFrame({
        'Date': dates,
        'Max Flow': np.full(n, 500.0),
        'reservoir_storage': np.zeros(n),
        'reservoir_release': np.zeros(n),
        'reservoir_observed': np.zeros(n, dtype='int64'),
        'melt_potential_idx': np.full(n, 100.0),
        'rain_near': np.full(n, 10.0),
    })
    p_unreg = hydro_state.compute_reservoir_physics(df_unreg, site_id='USGS:UNREG')
    for col in hydro_state.RESERVOIR_PHYSICS_FEATURES:
        assert (p_unreg[col] == 0.0).all()

    # Regulated river rising from 50% full -> 95% full under snowmelt
    cap = 100_000.0
    area = 1000.0
    storage = np.linspace(50_000.0, 95_000.0, n)
    release = np.full(n, 1000.0)
    df_reg = pd.DataFrame({
        'Date': dates,
        'Max Flow': np.full(n, 1200.0),
        'reservoir_storage': storage,
        'reservoir_release': release,
        'reservoir_observed': np.ones(n, dtype='int64'),
        'melt_potential_idx': np.full(n, 100.0),
        'rain_near': np.zeros(n),
    })
    p_reg = hydro_state.compute_reservoir_physics(df_reg, site_id='USGS:REG', capacity_af=cap, area_km2=area)
    assert p_reg['reservoir_fill_frac'].iloc[0] == pytest.approx(0.50)
    assert p_reg['reservoir_fill_frac'].iloc[-1] == pytest.approx(0.95)
    # Headroom = (cap - storage) * 1.2334818 / area_km2 (mm)
    assert p_reg['reservoir_headroom_mm'].iloc[0] == pytest.approx(50_000.0 * hydro_state.AF_TO_MM_PER_KM2 / area)
    assert p_reg['reservoir_headroom_mm'].iloc[-1] < p_reg['reservoir_headroom_mm'].iloc[0]
    # Positive 7-day filling slope
    assert p_reg['reservoir_fill_change_7d'].iloc[15] > 0.0
    # Spill risk is 0 when fill_frac <= 0.70, strictly positive when fill_frac == 0.95
    assert p_reg['reservoir_spill_risk'].iloc[0] == pytest.approx(0.0)
    assert p_reg['reservoir_spill_risk'].iloc[-1] == pytest.approx(0.25 * 100.0)
    # Specific release matches watershed mm/day units
    assert p_reg['reservoir_release_mm'].iloc[0] == pytest.approx(1000.0 * hydro_state.CFS_TO_MM_DAY_PER_KM2 / area)

    # Strict causality (even without configured capacity_af): perturbing day 30 must not touch day 20
    df_pert = df_reg.copy()
    df_pert.loc[30:, 'reservoir_storage'] = 500_000.0
    p_a = hydro_state.compute_reservoir_physics(df_reg, site_id='USGS:NOCAP', area_km2=area)
    p_b = hydro_state.compute_reservoir_physics(df_pert, site_id='USGS:NOCAP', area_km2=area)
    for col in hydro_state.RESERVOIR_PHYSICS_FEATURES:
        assert p_a[col].iloc[20] == pytest.approx(p_b[col].iloc[20])


def test_reservoir_decoder_window_indexed_parity_and_dead_pruning():
    import windowing

    # 1) Regulated WITH RFC schedule (known_days=5) vs WITHOUT RFC schedule (known_days=0) vs Unregulated
    fut = np.array([1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4])
    obs = np.ones(7)
    vals_k5, mask_k5 = windowing.reservoir_release_decoder_window(fut, obs, known_days=5, last_release=1.0, last_observed=1.0)
    np.testing.assert_allclose(vals_k5, [1.2, 1.4, 1.6, 1.8, 2.0, 2.0, 2.0])
    np.testing.assert_allclose(mask_k5, [1, 1, 1, 1, 1, 0, 0])

    vals_k0, mask_k0 = windowing.reservoir_release_decoder_window(fut, obs, known_days=0, last_release=1.0, last_observed=1.0)
    np.testing.assert_allclose(vals_k0, np.full(7, 1.0))
    np.testing.assert_allclose(mask_k0, np.zeros(7))

    vals_u, mask_u = windowing.reservoir_release_decoder_window(np.zeros(7), np.zeros(7), known_days=0, last_release=0.0, last_observed=0.0)
    np.testing.assert_allclose(vals_u, np.zeros(7))
    np.testing.assert_allclose(mask_u, np.zeros(7))

    # 2) Dead-channel pruning drops all reservoir encoder + decoder channels when 0 regulated stations
    dead_scalers = {
        c: {'mean': 0.0, 'scale': 1.0}
        for c in ('reservoir_storage', 'reservoir_release', *windowing.RESERVOIR_PHYSICS_FEATURES)
    }
    p_enc, p_dec, dropped = windowing.prune_dead_features(
        list(windowing.DISTILLED_ENCODER_FEATURES),
        list(windowing.DISTILLED_DECODER_FEATURES),
        scalers=dead_scalers,
    )
    for col in windowing.DISTILLED_RESERVOIR_FEATURES:
        assert col not in p_enc and col in dropped
    for col in windowing.RESERVOIR_DECODER_FEATURES:
        assert col not in p_dec and col in dropped

    # 3) build_windows vs build_indexed_windows bit-for-bit parity with reservoir_release_fc
    n = 90
    dates = pd.date_range('2024-01-01', periods=n, freq='D')
    df = pd.DataFrame({
        'Date': dates,
        'site_id': 'USGS:09234500',
        'station_idx': 1,
        'basin_idx': 1,
        'Min Flow': np.linspace(0.0, 1.0, n),
        'Max Flow': np.linspace(0.1, 1.1, n),
        'TMIN': np.zeros(n),
        'TMAX': np.ones(n),
        'precipitation': np.zeros(n),
        'SWE': np.zeros(n),
        'soil_moisture': np.zeros(n),
        'sm_observed': np.zeros(n, dtype='int64'),
        'drought_index': np.zeros(n),
        'reservoir_storage': np.linspace(0.0, 1.0, n),
        'reservoir_release': np.linspace(0.2, 1.2, n),
        'reservoir_release_mm': np.linspace(0.3, 1.3, n),
        'reservoir_observed': np.ones(n, dtype='int64'),
        'reservoir_known_days': np.full(n, 5, dtype='int64'),
        'upstream_flow': np.zeros(n),
        'upstream_observed': np.zeros(n, dtype='int64'),
        'upstream_known_days': np.zeros(n, dtype='int64'),
        **{c: np.zeros(n) for c in windowing.BASIN_PRECIP_FEATURES},
        'basin_precip_observed': np.zeros(n, dtype='int64'),
        'doy_sin': np.zeros(n),
        'doy_cos': np.ones(n),
    })
    enc_d, dec_d, _ = windowing.resolve_feature_set('distilled')
    samps = windowing.build_windows(df, 60, 14, encoder_features=enc_d, decoder_features=dec_d)
    idx_ds = windowing.build_indexed_windows(df, 60, 14, encoder_features=enc_d, decoder_features=dec_d)
    samps_idx = idx_ds.to_samples()
    assert len(samps) == len(samps_idx) > 0
    np.testing.assert_allclose(samps[0].decoder_X, samps_idx[0].decoder_X, atol=1e-6)
    rk_col = dec_d.index('reservoir_release_known')
    np.testing.assert_allclose(samps[0].decoder_X[:, rk_col], [1, 1, 1, 1, 1] + [0] * 9)


# ---------------------------------------------------------------------------
# 2. Triple-Clock + OpenFlowMeta (PyTorch & ONNX) + GBDT Live Inference & Fusion
# ---------------------------------------------------------------------------

def test_triple_clock_end_to_end_live_inference_meta_onnx_and_hindcast_charts(tmp_path):
    pytest.importorskip('torch')
    pytest.importorskip('onnxruntime')
    import fusion
    import meta_stacker as ms
    import ml_inference
    import routing
    import torch_train
    from test_phase_b_pytorch_and_distillation import _synthetic_phase_b_dataset

    _, norm, scalers, st_idx, ba_idx = _synthetic_phase_b_dataset(
        tmp_path, n_days=420, sites=('USGS:10000001', 'USGS:10000002'),
    )
    run_dir = tmp_path / 'tc_bundle'
    res = torch_train.train_triple_clock_pipeline(
        norm, scalers, st_idx, ba_idx,
        base_path=str(run_dir),
        station_attrs={},
        feature_set='distilled',
        static_schema='global',
        prune_dead_features=False,
        use_static_attributes=True,
        use_seasonal_encoder=True,
        lstm_units=24,
        seasonal_units=12,
        hourly_units=16,
        student_lstm_units=16,
        student_seasonal_units=8,
        student_hourly_units=12,
        use_hydro_moe=True,
        distill_student=True,
        ensemble_size=1,
        epochs=1,
        student_epochs=1,
        meta_epochs=10,
        batch_size=32,
        steady_stride=3,
        force_cpu=True,
        export_artifacts=True,
        export_coreml=False,
    )

    # Verify post-training hindcast charts were automatically written!
    assert len(res['hindcast_charts']) >= 1
    for p in res['hindcast_charts']:
        assert os.path.isfile(p) and p.endswith('_hindcast.png')

    # Verify ml_inference loads Triple-Clock ONNX + OpenFlowMeta ONNX + tabular_gbdt.pkl!
    art_onnx = ml_inference.load_artifacts(str(run_dir), with_model=True, backend='onnx')
    art_pt = ml_inference.load_artifacts(str(run_dir), with_model=True, backend='torch')
    assert art_onnx['architecture'] == 'triple_clock_mts_lstm'
    assert art_onnx['backend'] == 'onnx'
    assert art_onnx['meta_stacker'] is not None and art_onnx['meta_backend'] == 'onnx'
    assert art_onnx['tabular_gbdt'] is not None
    assert art_pt['backend'] == 'torch'
    assert art_pt['meta_stacker'] is not None and art_pt['meta_backend'] == 'torch'

    tc = art_onnx['training_config']
    rng = np.random.default_rng(99)
    anchor = pd.Timestamp('2025-06-01')
    dates = pd.date_range(anchor + pd.Timedelta(days=1), periods=14, name='Date')
    prepared = {
        'inputs': {
            'encoder_input': rng.normal(0, 0.3, size=(1, 60, len(tc['encoder_features']))).astype('float32'),
            'decoder_input': rng.normal(0, 0.3, size=(1, 14, len(tc['decoder_features']))).astype('float32'),
            'persistence_input': np.array([[0.2, 0.3]], dtype='float32'),
            'static_input': rng.normal(0, 0.5, size=(1, len(tc['static_features']))).astype('float32'),
            'seasonal_input': rng.normal(0, 0.3, size=(1, 36, len(tc['seasonal_features']))).astype('float32'),
            'hourly_encoder_input': rng.normal(0, 0.2, size=(1, 72, 8)).astype('float32'),
            'hourly_decoder_input': rng.normal(0, 0.2, size=(1, 96, 8)).astype('float32'),
            'hourly_persistence_input': np.array([[0.25]], dtype='float32'),
        },
        'anchor': anchor,
        'dates': dates,
        'info': {'flow_units': tc.get('flow_units', 'cfs'), 'area_km2': None},
    }

    full_onnx = ml_inference.predict_full(art_onnx, prepared)
    full_pt = ml_inference.predict_full(art_pt, prepared)

    # Daily, native hourly (96h + 240h mass-conserving tail = 336h!), and GBDT all present & match PyTorch <-> ONNX
    assert len(full_onnx['daily']) == 14
    assert full_onnx['hourly'] is not None and len(full_onnx['hourly']) == 336
    assert full_onnx['gbdt_daily'] is not None and len(full_onnx['gbdt_daily']) == 14
    np.testing.assert_allclose(full_onnx['daily']['max_cfs'], full_pt['daily']['max_cfs'], rtol=1e-3, atol=1e-1)
    np.testing.assert_allclose(full_onnx['hourly']['flow_cfs'], full_pt['hourly']['flow_cfs'], rtol=1e-3, atol=1e-1)

    # Verify ONNX OpenFlowMeta runs over a 72-hour horizon and blends with native ml_hourly + GBDT!
    grid = pd.date_range('2025-06-01 00:00', periods=24 + 96, freq='h', tz='UTC')
    inow = 24
    base = np.full(len(grid), 350.0)
    ef = routing.EnsembleForecast(central=base, low=base * 0.85, high=base * 1.15, members=base[None, :])
    meta_sc = ml_inference._mean_flow_scaler(art_onnx['scalers'])
    gbdt_h = np.repeat(full_onnx['gbdt_daily']['gbdt_cfs'].to_numpy()[:4], 24)

    blended_onnx = fusion.blend_forecasts(
        grid, inow, ef, full_onnx['daily'], 'UTC',
        ml_hourly=full_onnx['hourly'],
        meta_stacker=art_onnx['meta_stacker'],
        gbdt_hourly=gbdt_h,
        dor=25.0,
        meta_flow_scaler=meta_sc,
    )
    blended_pt = fusion.blend_forecasts(
        grid, inow, ef, full_pt['daily'], 'UTC',
        ml_hourly=full_pt['hourly'],
        meta_stacker=art_pt['meta_stacker'],
        gbdt_hourly=gbdt_h,
        dor=25.0,
        meta_flow_scaler=meta_sc,
    )
    assert blended_onnx is not None and blended_onnx['fusion_method'] == 'meta_stacker'
    assert np.isfinite(blended_onnx['central']).all()
    assert (blended_onnx['low'][inow:] <= blended_onnx['central'][inow:] + 1e-5).all()
    assert (blended_onnx['central'][inow:] <= blended_onnx['high'][inow:] + 1e-5).all()
    # ONNX MetaStacker agrees closely with PyTorch MetaStacker on the hourly grid
    np.testing.assert_allclose(blended_onnx['central'][inow:], blended_pt['central'][inow:], rtol=0.05, atol=10.0)

    # Also verify exact ONNX <-> PyTorch parity at native daily horizon (T == 14)
    l1_p = rng.normal(0.0, 0.4, size=(2, 14, 4)).astype('float32')
    l1_m = np.ones((2, 14, 4), dtype='float32')
    l1_m[:, :, 1] = 0.0
    out_onnx = ms.predict_meta_stacker(art_onnx['meta_stacker'], l1_p, l1_m)
    out_pt = ms.predict_meta_stacker(art_pt['meta_stacker'], l1_p, l1_m)
    np.testing.assert_allclose(out_onnx['fused_pred'], out_pt['fused_pred'], atol=1e-4)
    np.testing.assert_allclose(out_onnx['fused_quantiles'], out_pt['fused_quantiles'], atol=1e-4)
