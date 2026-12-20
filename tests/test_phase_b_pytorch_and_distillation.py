"""
Offline tests for Phase B:
  - PyTorch 2.x Dual-Clock / Residual Seq2Seq model, QuantileBand & conformal calibration
  - Zero-copy IndexedTorchDataset & adaptive event-aware striding
  - ONNX export + ONNX Runtime numerical parity & zero-TF ml_inference backend
  - CoreML 8+ (iOS18 MLProgram) export with native rolled `mil.lstm` ops
  - Multi-NWP (ECMWF + GFS + ICON) live & archived forecasts + all-channel injection
  - Distilled physics interaction features & Leave-One-Group-Out ablation runner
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


def _synthetic_phase_b_dataset(tmp_path, n_days=900, sites=('USGS:10000001', 'USGS:10000002', 'USGS:10000003'), seed=23):
    import normalize_data
    from data import hydro_state

    rng = np.random.default_rng(seed)
    dates = pd.date_range('2019-01-01', periods=n_days, freq='D')
    frames = []
    for idx_s, sid in enumerate(sites):
        t = np.linspace(0, 8 * np.pi, n_days)
        base = 180.0 * (idx_s + 1) + 90.0 * np.sin(t)
        # Inject sharp spring rises so adaptive stride & rising-limb calibration have active events
        pulses = np.where((np.arange(n_days) % 90 >= 40) & (np.arange(n_days) % 90 <= 50), 220.0, 0.0)
        flow = np.maximum(base + pulses + rng.normal(0, 8.0, n_days), 5.0)
        d = pd.DataFrame({
            'Date': dates,
            'site_id': sid,
            'huc8': f'1019000{idx_s + 1}',
            'Min Flow': flow * 0.92,
            'Max Flow': flow * 1.08,
            'TMIN': -10.0 + 140.0 * np.sin(t),
            'TMAX': 90.0 + 140.0 * np.sin(t),
            'precipitation': rng.exponential(2.5, n_days),
            'SWE': np.maximum(0.0, 180.0 * np.cos(t)),
            'soil_moisture': 0.25 + 0.04 * rng.normal(size=n_days),
            'sm_observed': np.ones(n_days, dtype='int64'),
            'drought_index': np.zeros(n_days),
            'reservoir_storage': np.zeros(n_days),
            'reservoir_release': np.zeros(n_days),
            'reservoir_observed': np.zeros(n_days, dtype='int64'),
            'upstream_flow': flow * 0.55,
            'upstream_observed': np.ones(n_days, dtype='int64'),
            'upstream_known_days': np.full(n_days, 5, dtype='int64'),
            'rain_local': rng.exponential(1.4, n_days),
            'rain_mid': rng.exponential(1.1, n_days),
            'rain_far': rng.exponential(0.8, n_days),
            'snow_local': np.maximum(0.0, 3.0 * np.cos(t)),
            'snow_mid': np.maximum(0.0, 4.0 * np.cos(t)),
            'snow_far': np.maximum(0.0, 5.0 * np.cos(t)),
            'basin_precip_observed': np.ones(n_days, dtype='int64'),
            'srad': 16.0 + 6.0 * np.sin(t),
            'pet': 3.5 + 1.5 * np.sin(t),
            'vpd': 1.0 + 0.3 * np.sin(t),
            'energy_observed': np.ones(n_days, dtype='int64'),
            'precip_max1h': rng.exponential(0.6, n_days),
            'precip_max3h': rng.exponential(1.2, n_days),
            'precip_wet_hours': rng.integers(0, 6, n_days).astype(float),
            'precip_intensity_observed': np.ones(n_days, dtype='int64'),
            'sm_surface': 0.22 + 0.03 * rng.normal(size=n_days),
            'sm_rootzone': 0.28 + 0.03 * rng.normal(size=n_days),
            'hydro_sm_observed': np.ones(n_days, dtype='int64'),
            'sm_deep': 0.30 + 0.02 * np.sin(t * 0.5),
            'soil_temp_surf': 7.0 + 6.0 * np.sin(t),
            'soil_frozen_frac': (np.sin(t) < -0.5).astype(float),
            'deep_soil_observed': np.ones(n_days, dtype='int64'),
            'swe_low': np.zeros(n_days),
            'swe_mid': np.maximum(0.0, 140.0 * np.cos(t)),
            'swe_high': np.maximum(0.0, 320.0 * np.cos(t)),
            'delta_swe_mid': np.zeros(n_days),
            'delta_swe_high': np.zeros(n_days),
            'gridded_swe_observed': np.ones(n_days, dtype='int64'),
            'prior_flow': np.zeros(n_days),
            'prior_observed': np.zeros(n_days, dtype='int64'),
            'gw_storage_index': rng.normal(0.0, 0.5, n_days),
            'gw_observed': np.ones(n_days, dtype='int64'),
        })
        hs = hydro_state.compute_hydro_state(d, site_id=sid)
        for col in hydro_state.HYDRO_STATE_FEATURES:
            d[col] = hs[col].to_numpy(dtype='float64')
        phys = hydro_state.compute_physics_interactions(d, site_id=sid)
        for col in hydro_state.PHYSICS_DISTILLED_FEATURES:
            d[col] = phys[col].to_numpy(dtype='float64')
        frames.append(d)

    raw = pd.concat(frames, ignore_index=True)
    art_dir = tmp_path / 'norm_art'
    art_dir.mkdir(exist_ok=True)
    norm = normalize_data.normalize_data(raw, artifacts_dir=str(art_dir))
    with open(art_dir / 'scalers.json') as f:
        scalers = json.load(f)
    with open(art_dir / 'station_index.json') as f:
        st_idx = json.load(f)
    with open(art_dir / 'basin_index.json') as f:
        ba_idx = json.load(f)
    return raw, norm, scalers, st_idx, ba_idx


# ---------------------------------------------------------------------------
# 1. Multi-NWP Live Forecasts & All-Channel Causal Previous Runs (No TF/Torch)
# ---------------------------------------------------------------------------

def test_phase_b_multimodel_live_forecast_blends_and_computes_intermodel_spread(monkeypatch):
    from data import get_forecast

    dates = ['2025-06-01', '2025-06-02']
    hours = [f'{d}T{h:02d}:00' for d in dates for h in range(24)]

    def _mm_item(p_ec, p_gfs, p_ico, tmax_ec, tmax_gfs, tmax_ico, srad_base, p_hr_ec, p_hr_gfs):
        return {
            'daily': {
                'time': dates,
                'temperature_2m_min_ecmwf_ifs025': [2.0, 3.0],
                'temperature_2m_min_gfs_seamless': [4.0, 5.0],
                'temperature_2m_min_icon_seamless': [3.0, 4.0],
                'temperature_2m_max_ecmwf_ifs025': [tmax_ec, tmax_ec],
                'temperature_2m_max_gfs_seamless': [tmax_gfs, tmax_gfs],
                'temperature_2m_max_icon_seamless': [tmax_ico, tmax_ico],
                'precipitation_sum_ecmwf_ifs025': [p_ec, 0.0],
                'precipitation_sum_gfs_seamless': [p_gfs, 0.0],
                'precipitation_sum_icon_seamless': [p_ico, 0.0],
                'shortwave_radiation_sum_ecmwf_ifs025': [srad_base, srad_base],
                'shortwave_radiation_sum_gfs_seamless': [srad_base + 2.0, srad_base + 2.0],
                'et0_fao_evapotranspiration_ecmwf_ifs025': [4.0, 4.0],
                'et0_fao_evapotranspiration_gfs_seamless': [6.0, 6.0],
            },
            'hourly': {
                'time': hours,
                'precipitation_ecmwf_ifs025': [p_hr_ec] * 48,
                'precipitation_gfs_seamless': [p_hr_gfs] * 48,
                'vapour_pressure_deficit_ecmwf_ifs025': [1.0] * 48,
                'vapour_pressure_deficit_gfs_seamless': [1.4] * 48,
            },
        }

    calls = []

    class _Resp:
        def json(self):
            # 2 coords: gauge + 1 alpine elevation band
            return [
                _mm_item(0.0, 6.0, 12.0, 18.0, 22.0, 20.0, 10.0, 0.2, 0.4),   # gauge
                _mm_item(4.0, 10.0, 16.0, 10.0, 14.0, 12.0, 20.0, 2.0, 4.0),  # high band
            ]

    def fake_req(url, params=None, **kw):
        calls.append(params)
        return _Resp()

    monkeypatch.setattr(get_forecast.data_utils, 'request_with_retry', fake_req)

    df = get_forecast.get_open_meteo_multimodel_forecast(
        39.5, -106.0, days=2, extra_coords=[(39.9, -106.4)], multicoord_intensity=True,
    )
    assert len(calls) == 1
    assert 'ecmwf_ifs025' in calls[0]['models'] and 'gfs_seamless' in calls[0]['models']
    # Gauge-collocated blend: mean(0, 6, 12) = 6.0 mm; std([0, 6, 12]) = sqrt(24) ~= 4.899
    assert df['precipitation'].iloc[0] == pytest.approx(6.0)
    assert df['precip_spread_intermodel'].iloc[0] == pytest.approx(np.std([0.0, 6.0, 12.0]))
    # Gauge TMAX blend: mean(18, 22, 20) = 20 C; temp_spread_intermodel in tenths C = std([18,22,20]) * 10
    assert df['TMAX'].iloc[0] == pytest.approx(20.0)
    assert df['temp_spread_intermodel'].iloc[0] == pytest.approx(np.std([18.0, 22.0, 20.0]) * 10.0)
    # High-band srad averaged: mean(20, 22) = 21.0; storm max1h blended from high band mean(2.0, 4.0)=3.0
    assert df['srad'].iloc[0] == pytest.approx(21.0)
    assert df['precip_max1h'].iloc[0] == pytest.approx(3.0)


def test_phase_b_multimodel_previous_runs_causal_and_all_channel_injection():
    import windowing
    from data import get_gefs_reforecast

    valid_day = pd.Timestamp('2025-05-10')
    times = [f'{valid_day.strftime("%Y-%m-%d")}T{h:02d}:00' for h in range(24)]

    def _make_payload(day1_ecmwf_p):
        return {
            'hourly': {
                'time': times,
                # Lead 2 (issued May 8): ECMWF=24mm/day (1.0/hr), GFS=0mm/day
                'precipitation_previous_day2_ecmwf_ifs025': [1.0] * 24,
                'precipitation_previous_day2_gfs_seamless': [0.0] * 24,
                'temperature_2m_previous_day2_ecmwf_ifs025': [4.0] * 12 + [14.0] * 12,
                'temperature_2m_previous_day2_gfs_seamless': [6.0] * 12 + [18.0] * 12,
                'shortwave_radiation_previous_day2_ecmwf_ifs025': [200.0] * 24,
                'shortwave_radiation_previous_day2_gfs_seamless': [250.0] * 24,
                'et0_fao_evapotranspiration_previous_day2_ecmwf_ifs025': [0.2] * 24,
                'et0_fao_evapotranspiration_previous_day2_gfs_seamless': [0.3] * 24,
                'vapour_pressure_deficit_previous_day2_ecmwf_ifs025': [1.0] * 24,
                'vapour_pressure_deficit_previous_day2_gfs_seamless': [1.4] * 24,
                # Lead 1 (issued May 9 — 1 day AFTER Lead 2): vary to verify ZERO leakage into Lead 2
                'precipitation_previous_day1_ecmwf_ifs025': [day1_ecmwf_p / 24.0] * 24,
                'precipitation_previous_day1_gfs_seamless': [0.0] * 24,
                'temperature_2m_previous_day1_ecmwf_ifs025': [5.0] * 12 + [15.0] * 12,
                'temperature_2m_previous_day1_gfs_seamless': [5.0] * 12 + [15.0] * 12,
            }
        }

    df_a = get_gefs_reforecast.parse_open_meteo_previous_runs('USGS:1', _make_payload(10.0), leads=(1, 2))
    df_b = get_gefs_reforecast.parse_open_meteo_previous_runs('USGS:1', _make_payload(999.0), leads=(1, 2))

    row_a = df_a[df_a['lead_day'] == 2].iloc[0]
    row_b = df_b[df_b['lead_day'] == 2].iloc[0]
    # Strict causality: Lead-1 change must NOT touch Lead-2 spread or values!
    assert row_a['precip_spread_intermodel'] == pytest.approx(row_b['precip_spread_intermodel'])
    assert row_a['precip_ens_std'] == pytest.approx(np.std([24.0, 0.0]))
    assert row_a['fc_pet'] == pytest.approx(0.5 * (4.8 + 7.2))
    assert row_a['fc_vpd'] == pytest.approx(1.2)
    assert row_a['fc_precip_max1h'] == pytest.approx(0.5)

    # All-channel consistent decoder replacement on FULL schema keeps energy_known & precip_intensity_known == 1.0
    full_cols = [
        'TMIN', 'TMAX', 'precipitation',
        'srad', 'pet', 'vpd', 'energy_known',
        'precip_max1h', 'precip_max3h', 'precip_wet_hours', 'precip_intensity_known',
        'precip_ens_std', 'precip_ens_p90', 'temp_ens_std', 'ens_spread_known',
        'forcing_is_forecast',
    ]
    scalers = {
        c: {'mean': 0.0, 'scale': 1.0}
        for c in ('TMIN', 'TMAX', 'precipitation', 'srad', 'pet', 'vpd',
                  'precip_max1h', 'precip_max3h', 'precip_wet_hours',
                  'temp_mean', 'temp_range', 'rain_near', 'rain_far', 'snow_basin')
    }
    lookup = windowing._index_reforecast_for_site(df_a, 'USGS:1')
    issue = pd.Timestamp('2025-05-08')
    dec_full = np.full((3, len(full_cols)), 99.0, dtype=float)
    dec_full[:, full_cols.index('energy_known')] = 1.0
    dec_full[:, full_cols.index('precip_intensity_known')] = 1.0
    dec_full[:, full_cols.index('forcing_is_forecast')] = 0.0
    windowing.apply_reforecast_to_window(dec_full, issue, lookup, scalers, dec_features=full_cols)
    # lead_day=2 is index d=1
    assert dec_full[1, full_cols.index('forcing_is_forecast')] == 1.0
    assert dec_full[1, full_cols.index('energy_known')] == 1.0
    assert dec_full[1, full_cols.index('precip_intensity_known')] == 1.0
    assert dec_full[1, full_cols.index('pet')] == pytest.approx(row_a['fc_pet'])
    assert dec_full[1, full_cols.index('vpd')] == pytest.approx(1.2)
    assert dec_full[1, full_cols.index('precip_max1h')] == pytest.approx(0.5)

    # Distilled schema replacement populates temp_mean, temp_range, rain_near, rain_far, snow_basin, inter-model spread
    dist_cols = list(windowing.DISTILLED_DECODER_FEATURES)
    dec_dist = np.full((3, len(dist_cols)), 99.0, dtype=float)
    dec_dist[:, dist_cols.index('forcing_is_forecast')] = 0.0
    windowing.apply_reforecast_to_window(dec_dist, issue, lookup, scalers, dec_features=dist_cols)
    assert dec_dist[1, dist_cols.index('forcing_is_forecast')] == 1.0
    assert dec_dist[1, dist_cols.index('temp_mean')] == pytest.approx(0.5 * (row_a['fc_TMIN'] + row_a['fc_TMAX']) / 10.0)
    assert dec_dist[1, dist_cols.index('rain_near')] == pytest.approx(row_a['fc_precipitation'])
    assert dec_dist[1, dist_cols.index('precip_spread_intermodel')] > 0.0


# ---------------------------------------------------------------------------
# 2. Physics-Engineered Distilled Features & Config Profile (No TF/Torch)
# ---------------------------------------------------------------------------

def test_phase_b_physics_distilled_features_and_schema_resolution():
    import config as openflow_config
    import windowing
    from data import hydro_state

    # Headwater basin with empty mid & far zones: rain_far falls back cleanly to rain_near (never dead zero!)
    n = 30
    df = pd.DataFrame({
        'Date': pd.date_range('2024-05-01', periods=n, freq='D'),
        'TMIN': np.full(n, 20.0),   # 2.0 C
        'TMAX': np.full(n, 140.0),  # 14.0 C -> temp_mean = 8.0 C, temp_range = 12.0 C
        'precipitation': np.full(n, 10.0),
        'rain_local': np.full(n, 12.0),
        'rain_mid': np.zeros(n),
        'rain_far': np.zeros(n),
        'snow_local': np.zeros(n),
        'snow_mid': np.zeros(n),
        'snow_far': np.zeros(n),
        'basin_precip_observed': np.ones(n, dtype='int64'),
        'srad': np.full(n, 20.0),
        'energy_observed': np.ones(n, dtype='int64'),
        'swe_mid': np.concatenate([np.full(15, 50.0), np.zeros(15)]),
        'swe_high': np.concatenate([np.full(15, 150.0), np.zeros(15)]),
        'gridded_swe_observed': np.ones(n, dtype='int64'),
        'sm_deep': np.linspace(0.25, 0.35, n),
        'deep_soil_observed': np.ones(n, dtype='int64'),
    })
    phys = hydro_state.compute_physics_interactions(df, site_id='USGS:HEADWATER_UNMAPPED')
    assert phys['temp_mean'].iloc[0] == pytest.approx(8.0)
    assert phys['temp_range'].iloc[0] == pytest.approx(12.0)
    assert phys['rain_near'].iloc[0] == pytest.approx(12.0)
    assert phys['rain_far'].iloc[0] == pytest.approx(12.0)
    # Melt potential & rain-on-snow active on day 0 (swe_basin=100 > 10), zero on day 20 (swe_basin=0)
    assert phys['melt_potential_idx'].iloc[0] == pytest.approx(8.0 * 20.0)
    assert phys['melt_potential_idx'].iloc[20] == pytest.approx(0.0)
    assert phys['rain_on_snow_idx'].iloc[0] == pytest.approx(12.0 * 8.0)
    assert phys['rain_on_snow_idx'].iloc[20] == pytest.approx(0.0)

    # Strict causality of sm_deep_anom: perturbing day 25 must not alter day 20
    df2 = df.copy()
    df2.loc[25:, 'sm_deep'] = 0.90
    phys2 = hydro_state.compute_physics_interactions(df2, site_id='USGS:HEADWATER_UNMAPPED')
    assert phys['sm_deep_anom'].iloc[20] == pytest.approx(phys2['sm_deep_anom'].iloc[20])

    # Schema resolution: distilled drops ~50% of channels & eliminates US-only columns
    enc_f, dec_f, _ = windowing.resolve_feature_set('full', use_seasonal_encoder=True)
    enc_d, dec_d, seas_d = windowing.resolve_feature_set('distilled', use_seasonal_encoder=True)
    assert len(enc_d) < 0.55 * len(enc_f)
    assert len(dec_d) < 0.65 * len(dec_f)
    assert seas_d and len(seas_d) < len(windowing.SEASONAL_FEATURES)
    for us_only in ('SWE', 'drought_index', 'soil_moisture', 'gw_storage_index', 'prior_flow', 'burn_severity_index'):
        assert us_only not in enc_d and us_only not in dec_d

    # RTX 6000 Ada PyTorch profile resolves cleanly from openflow_config.json
    prof = openflow_config.resolve_profile('rtx6000_ada_torch')
    env = openflow_config.profile_to_env(prof)
    assert env['OPENFLOW_BACKEND'] == 'torch'
    assert env['OPENFLOW_FEATURE_SET'] == 'distilled'
    assert env['OPENFLOW_BF16'] == '1'
    assert env['OPENFLOW_MULTIMODEL_FORECAST'] == '1'
    assert env['OPENFLOW_DISABLE_PRIOR'] == '1'


# ---------------------------------------------------------------------------
# 3. PyTorch 2.x Model, Indexed Loader, Export (ONNX + CoreML 8+) & Ablation
# ---------------------------------------------------------------------------

def test_phase_b_torch_model_dual_clock_dropouts_forget_bias_and_conformal_band(tmp_path):
    torch = pytest.importorskip('torch')
    import torch_model

    torch.manual_seed(7)
    net = torch_model.FlowSeq2SeqModel(
        num_stations=4,
        num_basins=3,
        encoder_features=12,
        decoder_features=8,
        target_features=2,
        encoder_days=30,
        decoder_days=7,
        lstm_units=16,
        station_dropout=0.5,
        basin_dropout=0.5,
        upstream_change_index=3,
        quantiles=torch_model.DEFAULT_QUANTILES,
        static_features=6,
        seasonal_steps=6,
        seasonal_features=4,
        seasonal_units=8,
        forget_gate_bias=3.0,
    )

    # Verify Jozefowicz +3.0 forget-gate bias initialization on all 3 LSTMs
    for lstm, u in ((net.seasonal_lstm, 8), (net.encoder_lstm, 16), (net.decoder_lstm, 16)):
        b_ih = lstm.bias_ih_l0.detach().numpy()
        np.testing.assert_allclose(b_ih[u:2 * u], np.full(u, 3.0))

    # StationDropout & BasinDropout active in train(), no-op in eval()
    net.train()
    ids = torch.full((200,), 2, dtype=torch.int64)
    dropped_s = net.station_drop(ids)
    dropped_b = net.basin_drop(ids)
    assert (dropped_s == 0).any() and (dropped_s == 2).any()
    assert (dropped_b == 0).any() and (dropped_b == 2).any()
    net.eval()
    assert torch.equal(net.station_drop(ids), ids)
    assert torch.equal(net.basin_drop(ids), ids)

    # Forward pass, non-crossing quantiles, and 3-stage split-conformal calibration
    rng = np.random.default_rng(12)
    n = 120
    inputs_np = {
        'encoder_input': rng.normal(size=(n, 30, 12)).astype('float32'),
        'decoder_input': rng.normal(size=(n, 7, 8)).astype('float32'),
        'persistence_input': rng.normal(size=(n, 2)).astype('float32'),
        'station_input': rng.integers(1, 3, size=(n,), dtype='int32'),
        'basin_input': rng.integers(1, 3, size=(n,), dtype='int32'),
        'static_input': rng.normal(size=(n, 6)).astype('float32'),
        'seasonal_input': rng.normal(size=(n, 6, 4)).astype('float32'),
    }
    y_np = inputs_np['persistence_input'][:, None, :] + rng.normal(0.15, 0.35, size=(n, 7, 2)).astype('float32')

    out = torch_model.predict_numpy(net, inputs_np, device='cpu')
    pt, band = out[torch_model.POINT_OUTPUT], out[torch_model.QUANTILE_OUTPUT]
    assert pt.shape == (n, 7, 2)
    assert band.shape == (n, 7, 2, 5)
    # Median slot == point forecast and strictly non-crossing across all quantiles
    np.testing.assert_allclose(band[..., 2], pt, atol=1e-6)
    assert (np.diff(band, axis=-1) >= -1e-6).all()

    scale = torch_model.calibrate_band(
        net, inputs_np, y_np, torch_model.DEFAULT_QUANTILES,
        min_station_windows=20, min_rise_windows=10, device='cpu',
    )
    assert scale.shape == (7, 2, 2) and np.isfinite(scale).all()

    # Ensemble & checkpoint round-trip parity
    ens = torch_model.TorchEnsemble([net, net])
    ckpt_path = str(tmp_path / 'lstm_model.pt')
    torch_model.save_checkpoint(ens, ckpt_path)
    loaded = torch_model.load_checkpoint(ckpt_path, map_location='cpu')
    out_before = torch_model.predict_numpy(ens, {k: v[:4] for k, v in inputs_np.items()}, device='cpu')
    out_after = torch_model.predict_numpy(loaded, {k: v[:4] for k, v in inputs_np.items()}, device='cpu')
    np.testing.assert_allclose(out_before[torch_model.POINT_OUTPUT], out_after[torch_model.POINT_OUTPUT], atol=1e-6)
    np.testing.assert_allclose(out_before[torch_model.QUANTILE_OUTPUT], out_after[torch_model.QUANTILE_OUTPUT], atol=1e-6)


def test_phase_b_torch_train_export_onnx_coreml_ios18_and_zero_tf_inference(tmp_path):
    pytest.importorskip('torch')
    pytest.importorskip('onnxruntime')
    import export_torch
    import ml_inference
    import torch_train
    import windowing

    _, norm, scalers, st_idx, ba_idx = _synthetic_phase_b_dataset(tmp_path, n_days=420, sites=('USGS:10000001', 'USGS:10000002'))

    # Verify adaptive_event_indices keeps 100% of high-change windows while thinning steady windows
    enc_d, dec_d, seas_d = windowing.resolve_feature_set('distilled', use_seasonal_encoder=True)
    idx_ds = windowing.build_indexed_windows(
        norm, 60, 14, scalers=scalers, encoder_features=enc_d, decoder_features=dec_d,
        seasonal_features=seas_d,
    )
    keep = torch_train.adaptive_event_indices(idx_ds, steady_stride=3, change_threshold=0.5)
    assert 0 < len(keep) < len(idx_ds)
    tgt, pers = idx_ds.targets_and_persistence()
    high_delta = np.flatnonzero(np.max(np.abs(tgt - pers[:, None, :]), axis=(1, 2)) >= 0.5)
    assert set(high_delta.tolist()).issubset(set(keep.tolist()))

    # End-to-end PyTorch training with distilled schema + Dual-Clock seasonal + export
    run_dir = tmp_path / 'torch_run'
    res = torch_train.train_pipeline(
        norm, scalers, st_idx, ba_idx,
        base_path=str(run_dir),
        station_attrs={},
        feature_set='distilled',
        prune_dead_features=False,
        use_static_attributes=False,
        use_seasonal_encoder=True,
        lstm_units=16,
        seasonal_units=8,
        ensemble_size=2,
        epochs=2,
        patience=2,
        batch_size=32,
        steady_stride=2,
        final_refit=True,
        force_cpu=True,
        export_artifacts=True,
    )
    assert os.path.exists(run_dir / 'lstm_model.pt')
    assert os.path.exists(run_dir / 'lstm_model.onnx')
    assert os.path.exists(run_dir / 'manifest.json')
    assert res['quality_report'] is not None
    assert res['exported']['onnx']['parity_max_abs_diff'] < 1e-4

    # CoreML 8+ iOS18 MLProgram native rolled mil.lstm verification (when coremltools installed)
    if res['exported']['coreml'] is not None:
        cm = res['exported']['coreml']
        assert os.path.exists(cm['zip_path'])
        assert cm['rolled_lstm_ops'] >= 6, f"Expected >= 6 native rolled lstm ops for 2-member Dual-Clock, got {cm['rolled_lstm_ops']}"
        assert cm['output_names'] == [export_torch.OUTPUT_NAME, export_torch.BAND_OUTPUT_NAME]

    # Verify ml_inference loads both ONNX (zero-TF/zero-PyTorch) and PyTorch identically
    art_onnx = ml_inference.load_artifacts(str(run_dir), with_model=True, backend='onnx')
    art_pt = ml_inference.load_artifacts(str(run_dir), with_model=True, backend='torch')
    assert art_onnx['backend'] == 'onnx'
    assert art_pt['backend'] == 'torch'

    sample = idx_ds.to_samples()[0]
    prepared = {
        'inputs': {
            'encoder_input': sample.encoder_X[None].astype('float32'),
            'decoder_input': sample.decoder_X[None].astype('float32'),
            'persistence_input': sample.persistence_anchor[None].astype('float32'),
            'station_input': np.array([sample.station_idx], dtype='int32'),
            'basin_input': np.array([sample.basin_idx], dtype='int32'),
            'seasonal_input': sample.seasonal_X[None].astype('float32'),
        },
        'anchor': sample.anchor_date,
        'dates': pd.date_range(sample.anchor_date + pd.Timedelta(days=1), periods=14, name='Date'),
        'info': {},
    }
    fc_onnx = ml_inference.predict(art_onnx, prepared)
    fc_pt = ml_inference.predict(art_pt, prepared)
    assert list(fc_onnx.columns) == list(fc_pt.columns)
    assert 'max_q95_cfs' in fc_onnx.columns
    np.testing.assert_allclose(fc_onnx['max_cfs'].to_numpy(), fc_pt['max_cfs'].to_numpy(), rtol=1e-3, atol=1e-2)
    np.testing.assert_allclose(fc_onnx['max_q95_cfs'].to_numpy(), fc_pt['max_q95_cfs'].to_numpy(), rtol=1e-3, atol=1e-2)


def test_phase_b_leave_one_group_out_ablation_runner(tmp_path):
    pytest.importorskip('torch')
    import ablation

    assert ablation.classify_ablation_delta(0.25, tolerance_pct=0.10) == 'KEEP'
    assert ablation.classify_ablation_delta(-0.25, tolerance_pct=0.10) == 'DROP'
    assert ablation.classify_ablation_delta(0.04, tolerance_pct=0.10) == 'NEUTRAL'

    _, norm, scalers, st_idx, ba_idx = _synthetic_phase_b_dataset(tmp_path, n_days=1450)
    report = ablation.run_leave_one_group_out(
        norm, scalers, len(st_idx), len(ba_idx),
        feature_set='distilled',
        groups=['energy', 'physics_interactions'],
        mode='water-year',
        folds=2,
        members=1,
        epochs=1,
        lstm_units=8,
        batch_size=64,
        steady_stride=3,
        force_cpu=True,
    )
    assert report['feature_set'] == 'distilled'
    assert np.isfinite(report['baseline']['mean_error_pct'])
    assert len(report['ablations']) == 2
    assert {r['group'] for r in report['ablations']} == {'energy', 'physics_interactions'}
    md = ablation.to_markdown(report)
    assert 'Leave-One-Group-Out Feature Ablation' in md
    assert '`energy`' in md and '`physics_interactions`' in md
