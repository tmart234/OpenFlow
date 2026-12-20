"""
Regression tests for all Phase A ML training and dataset collection fixes (B1-B18).

Every test runs 100% offline with zero network calls. Tests that require
TensorFlow guard themselves with `pytest.importorskip('tensorflow')` so the
non-TF dev suite and the TF 2.13 model-smoke suite both stay green.
"""

from datetime import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ML_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'openFlowML')
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)


def _synthetic_normalized_df(n_days=220, sites=('USGS:00000001', 'USGS:00000002'), seed=7):
    """Build a synthetic normalized dataset matching normalize_data output."""
    import normalize_data
    from data import hydro_state

    rng = np.random.default_rng(seed)
    dates = pd.date_range('2018-01-01', periods=n_days, freq='D')
    frames = []
    for idx_s, sid in enumerate(sites):
        base = 200.0 * (idx_s + 1) + 80.0 * np.sin(np.linspace(0, 6 * np.pi, n_days))
        flow = np.maximum(base + rng.normal(0, 10.0, n_days), 5.0)
        d = pd.DataFrame({
            'Date': dates,
            'site_id': sid,
            'huc8': f'1019000{idx_s + 1}',
            'Min Flow': flow * 0.9,
            'Max Flow': flow * 1.1,
            'TMIN': -20.0 + 150.0 * np.sin(np.linspace(0, 4 * np.pi, n_days)),
            'TMAX': 80.0 + 150.0 * np.sin(np.linspace(0, 4 * np.pi, n_days)),
            'precipitation': rng.exponential(2.0, n_days),
            'SWE': np.maximum(0.0, 200.0 * np.cos(np.linspace(0, 4 * np.pi, n_days))),
            'soil_moisture': 0.25 + 0.05 * rng.normal(size=n_days),
            'sm_observed': np.ones(n_days, dtype='int64'),
            'drought_index': np.zeros(n_days),
            'reservoir_storage': np.zeros(n_days),
            'reservoir_release': np.zeros(n_days),
            'reservoir_observed': np.zeros(n_days, dtype='int64'),
            'upstream_flow': flow * 0.5,
            'upstream_observed': np.ones(n_days, dtype='int64'),
            'upstream_known_days': np.full(n_days, 5, dtype='int64'),
            'rain_local': rng.exponential(1.5, n_days),
            'rain_mid': rng.exponential(1.2, n_days),
            'rain_far': rng.exponential(1.0, n_days),
            'snow_local': np.zeros(n_days),
            'snow_mid': np.zeros(n_days),
            'snow_far': np.zeros(n_days),
            'basin_precip_observed': np.ones(n_days, dtype='int64'),
            'srad': 15.0 + 5.0 * np.sin(np.linspace(0, 4 * np.pi, n_days)),
            'pet': 3.5 + 1.5 * np.sin(np.linspace(0, 4 * np.pi, n_days)),
            'vpd': 1.0 + 0.3 * np.sin(np.linspace(0, 4 * np.pi, n_days)),
            'energy_observed': np.ones(n_days, dtype='int64'),
            'precip_max1h': rng.exponential(0.5, n_days),
            'precip_max3h': rng.exponential(1.0, n_days),
            'precip_wet_hours': rng.integers(0, 5, n_days).astype(float),
            'precip_intensity_observed': np.ones(n_days, dtype='int64'),
            'sm_surface': 0.22 + 0.03 * rng.normal(size=n_days),
            'sm_rootzone': 0.28 + 0.03 * rng.normal(size=n_days),
            'hydro_sm_observed': np.ones(n_days, dtype='int64'),
            'sm_deep': 0.30 + 0.01 * rng.normal(size=n_days),
            'soil_temp_surf': 8.0 + 5.0 * np.sin(np.linspace(0, 4 * np.pi, n_days)),
            'soil_frozen_frac': np.zeros(n_days),
            'deep_soil_observed': np.ones(n_days, dtype='int64'),
            'swe_low': np.zeros(n_days),
            'swe_mid': np.maximum(0.0, 120.0 * np.cos(np.linspace(0, 4 * np.pi, n_days))),
            'swe_high': np.maximum(0.0, 300.0 * np.cos(np.linspace(0, 4 * np.pi, n_days))),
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
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    return raw, normalize_data


# ---------------------------------------------------------------------------
# B1: Pruned-feature column indexing in evaluate, hindcast, live_forcing
# ---------------------------------------------------------------------------

def test_b1_evaluate_and_hindcast_respect_pruned_feature_lists(tmp_path):
    import evaluate
    import hindcast
    import windowing

    raw, normalize_data = _synthetic_normalized_df(n_days=140, sites=('USGS:00000001',))
    norm = normalize_data.normalize_data(raw, artifacts_dir=str(tmp_path))
    with open(tmp_path / 'scalers.json') as f:
        scalers = json.load(f)

    # Prune dead features (e.g. reservoir, prior, forecast-spread cols) so
    # active_enc_features and active_dec_features have DIFFERENT lengths/indices
    # than windowing.ENCODER_FEATURES / windowing.DECODER_FEATURES.
    enc_pruned, dec_pruned, pruned = windowing.prune_dead_features(
        windowing.ENCODER_FEATURES, windowing.DECODER_FEATURES,
        scalers=scalers, disabled_sources=['RESERVOIR', 'PRIOR'],
        real_forecast_training=False,
    )
    assert pruned
    assert enc_pruned.index('upstream_observed') != windowing.ENCODER_FEATURES.index('upstream_observed')
    assert len(dec_pruned) < len(windowing.DECODER_FEATURES)

    samples = windowing.build_windows(
        norm, encoder_days=30, decoder_days=7, scalers=scalers,
        encoder_features=enc_pruned, decoder_features=dec_pruned,
    )
    assert samples
    pred = np.stack([s.target_Y for s in samples]).astype('float32')

    # evaluate.forecasts must succeed with pruned schemas and align upstream_change correctly.
    ev = evaluate.forecasts(
        samples, pred, scalers,
        encoder_features=enc_pruned, decoder_features=dec_pruned,
    )
    assert ev['obs'].shape == (len(samples), 7)
    assert not np.allclose(ev['upstream'], ev['persistence'])

    # Also succeeds cleanly when upstream_observed/upstream_change were pruned out.
    enc_no_up = [c for c in enc_pruned if not c.startswith('upstream')]
    dec_no_up = [c for c in dec_pruned if not c.startswith('upstream')]
    samples_no_up = windowing.build_windows(
        norm, encoder_days=30, decoder_days=7, scalers=scalers,
        encoder_features=enc_no_up, decoder_features=dec_no_up,
    )
    ev_no_up = evaluate.forecasts(
        samples_no_up, np.stack([s.target_Y for s in samples_no_up]), scalers,
        encoder_features=enc_no_up, decoder_features=dec_no_up,
    )
    np.testing.assert_allclose(ev_no_up['upstream'], ev_no_up['persistence'])

    # hindcast.hindcast_series and write_hindcast_charts must use encoder_features
    # rather than crashing on pruned index positions.
    series = hindcast.hindcast_series(
        samples_no_up[0], samples_no_up[0].target_Y, scalers,
        encoder_features=enc_no_up,
    )
    assert len(series['predicted_max']) == 7
    assert np.all(np.isfinite(series['predicted_max']))
    chart_paths = hindcast.write_hindcast_charts(
        samples_no_up, np.stack([s.target_Y for s in samples_no_up]), scalers,
        str(tmp_path / 'charts'), encoder_features=enc_no_up,
    )
    assert len(chart_paths) == 1 and os.path.exists(chart_paths[0])


def test_b1_live_forcing_archived_inputs_uses_active_decoder_schema(tmp_path):
    import live_forcing
    import windowing

    raw, normalize_data = _synthetic_normalized_df(n_days=120, sites=('USGS:00000001',))
    norm = normalize_data.normalize_data(raw, artifacts_dir=str(tmp_path))
    with open(tmp_path / 'scalers.json') as f:
        scalers = json.load(f)

    enc_pruned, dec_pruned, _ = windowing.prune_dead_features(
        windowing.ENCODER_FEATURES, windowing.DECODER_FEATURES,
        scalers=scalers, disabled_sources=['RESERVOIR', 'PRIOR'],
        real_forecast_training=False,
    )
    samples = windowing.build_windows(
        norm, encoder_days=30, decoder_days=7, scalers=scalers,
        encoder_features=enc_pruned, decoder_features=dec_pruned,
    )[:5]
    x, _ = windowing.stack(samples)

    issue = samples[0].anchor_date + pd.Timedelta(days=29)
    fc_rows = []
    for k in range(1, 8):
        fc_rows.append({
            'site': 'USGS:00000001',
            'kind': 'station',
            'date': issue + pd.Timedelta(days=k),
            'lead': k,
            'tmin_c': 0.0, 'tmax_c': 10.0, 'tmean_c': 5.0, 'precip_mm': 5.0,
        })
    table = pd.DataFrame(fc_rows)

    x_arch, mask = live_forcing.archived_inputs(
        samples, x, scalers, table, decoder_features=dec_pruned,
    )
    assert x_arch['decoder_input'].shape == (5, 7, len(dec_pruned))
    assert bool(mask[0])

    # Mismatched decoder_features raises an explicit ValueError instead of corrupting wrong columns.
    with pytest.raises(ValueError, match="decoder_features"):
        live_forcing.archived_inputs(samples, x, scalers, table, decoder_features=windowing.DECODER_FEATURES)


# ---------------------------------------------------------------------------
# B2: Feature store incremental refresh recomputes hydro_state + inference history
# ---------------------------------------------------------------------------

def test_b2_feature_store_incremental_refresh_matches_cold_build_hydro_state(tmp_path):
    from data import feature_store, hydro_state

    dates = pd.date_range('2022-01-01', periods=420, freq='D')
    rng = np.random.default_rng(11)
    full_base = pd.DataFrame({
        'Date': dates,
        'site_id': 'USGS:09000001',
        'huc8': '10190001',
        'Min Flow': 100.0 + 40.0 * np.sin(np.linspace(0, 4 * np.pi, len(dates))),
        'Max Flow': 120.0 + 45.0 * np.sin(np.linspace(0, 4 * np.pi, len(dates))),
        'TMIN': 0.0,
        'TMAX': 100.0,
        'precipitation': rng.uniform(0.0, 8.0, len(dates)),
        'pet': np.full(len(dates), 3.0),
        'sm_rootzone': np.full(len(dates), 0.25),
        'hydro_sm_observed': np.ones(len(dates), dtype='int64'),
        'soil_moisture': np.full(len(dates), 0.25),
        'sm_observed': np.ones(len(dates), dtype='int64'),
    })

    def fake_fetch(site_id, s, e):
        sub = full_base[(full_base['Date'] >= pd.Timestamp(s).normalize())
                        & (full_base['Date'] <= pd.Timestamp(e).normalize())].copy()
        hs = hydro_state.compute_hydro_state(sub, site_id=site_id)
        for c in hydro_state.HYDRO_STATE_FEATURES:
            sub[c] = hs[c].to_numpy(dtype='float64')
        return sub.reset_index(drop=True)

    # Cold full build up to day 400.
    cold_400, st1 = feature_store.load_or_update_station(
        'USGS:09000001', dates[0], dates[399], fake_fetch, str(tmp_path), refresh_days=14,
    )
    assert st1 == 'rebuilt'

    # Incremental refresh advancing 20 days to day 419.
    inc_420, st2 = feature_store.load_or_update_station(
        'USGS:09000001', dates[0], dates[419], fake_fetch, str(tmp_path), refresh_days=14,
    )
    assert st2 == 'incremental'

    # Compare against a fresh cold build over all 420 days: wb_365d, wb_90d,
    # api_30, and baseflow_q on the trailing refreshed days MUST match exactly!
    cold_420 = fake_fetch('USGS:09000001', dates[0], dates[419])
    for col in ('wb_365d', 'wb_90d', 'api_30', 'baseflow_q', 'recession_30d'):
        np.testing.assert_allclose(
            inc_420[col].to_numpy(), cold_420[col].to_numpy(), rtol=1e-6, atol=1e-6,
            err_msg=f"Incremental refresh corrupted {col} on trailing rows",
        )


# ---------------------------------------------------------------------------
# B3: Groundwater 14-day well overlap + fixed baseline preservation
# ---------------------------------------------------------------------------

def test_b3_groundwater_short_refresh_and_fixed_baselines(monkeypatch):
    from data import get_groundwater

    get_groundwater._WELL_CACHE.clear()
    rdb_catalog = (
        "# comment\n"
        "agency_cd\tsite_no\tparm_cd\tdata_type_cd\tbegin_date\tend_date\tcount_nu\n"
        "5s\t15s\t5s\t2s\t10d\t10d\t6n\n"
        "USGS\t395000105100001\t72019\tdv\t2000-01-01\t2026-06-30\t9000\n"
    )

    class _Resp:
        text = rdb_catalog

    monkeypatch.setattr(get_groundwater.data_utils, 'request_with_retry', lambda *a, **k: _Resp())
    # 14-day incremental refresh must still discover the active well (used to require >= 30d overlap).
    wells = get_groundwater.find_basin_wells(
        '10190007', start_date='2026-06-15', end_date='2026-06-29',
    )
    assert wells == ['395000105100001']

    # Multi-year training history: median depth = 20 ft, IQR/1.349 ~ 2 ft.
    train_dates = pd.date_range('2015-01-01', periods=1000, freq='D')
    rng = np.random.default_rng(3)
    train_df = pd.DataFrame({
        'Date': train_dates,
        'site_no': '395000105100001',
        'depth_ft': 20.0 + rng.normal(0.0, 2.0, len(train_dates)),
    })
    # Fit baseline strictly up to 2017-01-01; future extreme drought after cutoff must NOT shift baseline.
    drought_dates = pd.date_range('2018-01-01', periods=30, freq='D')
    drought_df = pd.DataFrame({
        'Date': drought_dates,
        'site_no': '395000105100001',
        'depth_ft': np.full(len(drought_dates), 28.0),  # 4 sigma deeper = severe drought
    })
    combined_wells = pd.concat([train_df, drought_df], ignore_index=True)
    b_causal = get_groundwater.fit_well_baselines(combined_wells, fit_end_date='2017-01-01')
    b_train_only = get_groundwater.fit_well_baselines(train_df)
    assert abs(b_causal['395000105100001']['median'] - b_train_only['395000105100001']['median']) < 0.25

    # On a 30-day severe drought window with fixed baseline, anomaly must stay deeply negative (< -2.5),
    # NOT self-normalized to ~0!
    anom_fixed = get_groundwater.standardize_well_anomalies(drought_df, baseline_stats=b_causal)
    assert (anom_fixed['gw_storage_index'] < -2.5).all()


# ---------------------------------------------------------------------------
# B4: Forecast dispersion causality, GEFS APCP deaccumulation, decoder masking
# ---------------------------------------------------------------------------

def test_b4_previous_runs_and_historical_forecast_are_strictly_causal():
    from data import get_gefs_reforecast

    # 1. Previous Runs: mutating Day-1 forecast (issued later) must NOT alter
    #    Day-7 forecast's precip_ens_std / temp_ens_std (issued 6 days earlier).
    hours = pd.date_range('2025-05-01', periods=48, freq='h')
    base_hourly = {'time': [t.strftime('%Y-%m-%dT%H:%M') for t in hours]}
    for k in (1, 3, 7):
        base_hourly[f'precipitation_previous_day{k}'] = [0.5] * 48
        base_hourly[f'temperature_2m_previous_day{k}'] = [15.0] * 48

    alt_hourly = {k: list(v) for k, v in base_hourly.items()}
    # Huge revision on Day-1 run (issued 6 days AFTER the Day-7 run).
    alt_hourly['precipitation_previous_day1'] = [5.0] * 48
    alt_hourly['temperature_2m_previous_day1'] = [30.0] * 48

    df_base = get_gefs_reforecast.parse_open_meteo_previous_runs('USGS:1', {'hourly': base_hourly}, leads=(1, 3, 7))
    df_alt = get_gefs_reforecast.parse_open_meteo_previous_runs('USGS:1', {'hourly': alt_hourly}, leads=(1, 3, 7))

    d7_base = df_base[df_base['lead_day'] == 7].reset_index(drop=True)
    d7_alt = df_alt[df_alt['lead_day'] == 7].reset_index(drop=True)
    np.testing.assert_allclose(d7_base['precip_ens_std'], d7_alt['precip_ens_std'])
    np.testing.assert_allclose(d7_base['temp_ens_std'], d7_alt['temp_ens_std'])
    # Meanwhile Day-1 (which sees Day-7, Day-3, and Day-1) DOES reflect the revision spread!
    d1_alt = df_alt[df_alt['lead_day'] == 1]
    assert (d1_alt['precip_ens_std'] > 0.0).all()

    # 2. Historical Forecast: mutating future days (days 10-14) must NOT change
    #    dispersion for rows issued on day 5.
    h2 = pd.date_range('2021-06-01', periods=15 * 24, freq='h')
    p_base = [0.2 if (i // 24) % 2 == 0 else 0.8 for i in range(len(h2))]
    t_base = [12.0 + (i // 24) * 0.5 for i in range(len(h2))]
    p_mut = list(p_base)
    t_mut = list(t_base)
    for i in range(9 * 24, len(h2)):
        p_mut[i] = 20.0
        t_mut[i] = 35.0

    hf_a = get_gefs_reforecast.parse_open_meteo_historical_forecast(
        'USGS:1', {'hourly': {'time': [t.strftime('%Y-%m-%dT%H:%M') for t in h2],
                              'precipitation': p_base, 'temperature_2m': t_base}}, leads=(1, 3))
    hf_b = get_gefs_reforecast.parse_open_meteo_historical_forecast(
        'USGS:1', {'hourly': {'time': [t.strftime('%Y-%m-%dT%H:%M') for t in h2],
                              'precipitation': p_mut, 'temperature_2m': t_mut}}, leads=(1, 3))
    early_a = hf_a[hf_a['issue_date'] <= pd.Timestamp('2021-06-08')].reset_index(drop=True)
    early_b = hf_b[hf_b['issue_date'] <= pd.Timestamp('2021-06-08')].reset_index(drop=True)
    np.testing.assert_allclose(early_a['precip_ens_std'], early_b['precip_ens_std'])
    np.testing.assert_allclose(early_a['temp_ens_std'], early_b['temp_ens_std'])


def test_b4_gefs_idx_ranges_and_apcp_deaccumulation():
    from data import get_gefs_reforecast

    idx_text = (
        "1:0:d=2015010100:APCP:surface:0-3 hour acc fcst:ENS=low-res ctl\n"
        "2:100:d=2015010100:APCP:surface:0-6 hour acc fcst:ENS=low-res ctl\n"
        "3:200:d=2015010100:APCP:surface:6-9 hour acc fcst:ENS=low-res ctl\n"
        "4:300:d=2015010100:APCP:surface:6-12 hour acc fcst:ENS=low-res ctl\n"
        "5:400:d=2015010100:APCP:surface:240-246 hour acc fcst:ENS=low-res ctl\n"
    )
    entries = get_gefs_reforecast.parse_grib_idx(idx_text)
    ranges = get_gefs_reforecast.select_gefs_idx_ranges(entries, max_lead_hours=240, apcp_6h_only=True)
    # Only the 0-6h (100..199) and 6-12h (300..399) records should be selected!
    assert ranges == [(100, 199), (300, 399)]

    # Constant 1 mm/h rain over 24h -> 3h buckets = 3 mm, 6h buckets = 6 mm.
    # Total daily precip MUST be 24 mm (not 36 mm from summing both 3h & 6h!).
    steps = [3, 6, 9, 12, 15, 18, 21, 24]
    vals = [3, 6, 3, 6, 3, 6, 3, 6]
    daily = get_gefs_reforecast.deaccumulate_gefs_precip(steps, vals)
    assert daily[1] == pytest.approx(24.0)


def test_b4_apply_reforecast_masks_unreplaced_observed_future_forcing():
    import windowing

    dec_feats = list(windowing.DECODER_FEATURES)
    dec = np.ones((7, len(dec_feats)), dtype=float)
    dec[:, dec_feats.index('forcing_is_forecast')] = 0.0
    issue = pd.Timestamp('2024-06-01')
    lookup = {
        (issue, 1): {'fc_TMIN': 50.0, 'fc_TMAX': 200.0, 'fc_precipitation': 4.0, 'fc_srad': 18.0,
                     'precip_ens_std': 1.0, 'precip_ens_p90': 6.0, 'temp_ens_std': 10.0},
    }
    scalers = {
        'TMIN': {'mean': 0.0, 'scale': 100.0},
        'TMAX': {'mean': 100.0, 'scale': 100.0},
        'precipitation': {'transform': 'log1p', 'mean': 0.0, 'scale': 1.0},
        'srad': {'mean': 15.0, 'scale': 5.0},
    }
    out = windowing.apply_reforecast_to_window(dec, issue, lookup, scalers, dec_features=dec_feats)
    # Day 0 (lead 1) had real forecast injected -> forcing_is_forecast == 1 and
    # unreplaced observed zone precip / intensity / PET+VPD must be masked to 0!
    assert out[0, dec_feats.index('forcing_is_forecast')] == 1.0
    assert out[0, dec_feats.index('basin_precip_known')] == 0.0
    assert out[0, dec_feats.index('rain_local')] == 0.0
    assert out[0, dec_feats.index('precip_intensity_known')] == 0.0
    assert out[0, dec_feats.index('precip_max1h')] == 0.0
    assert out[0, dec_feats.index('pet')] == 0.0
    assert out[0, dec_feats.index('vpd')] == 0.0
    # Day 1 (lead 2) had no forecast -> stays untouched observed weather.
    assert out[1, dec_feats.index('forcing_is_forecast')] == 0.0
    assert out[1, dec_feats.index('rain_local')] == 1.0


# ---------------------------------------------------------------------------
# B6: Flow DV/IV seam parity + prefer_dv
# ---------------------------------------------------------------------------

def test_b6_get_flow_dv_mean_only_iv_tail_has_no_seam_jump(monkeypatch):
    from data import get_flow

    dv_rdb = (
        "# comment\n"
        "agency_cd\tsite_no\tdatetime\t123_00060_00003\t123_00060_00003_cd\n"
        "5s\t15s\t20d\t14n\t10s\n"
        "USGS\t09000001\t2026-06-01\t100.0\tA\n"
        "USGS\t09000001\t2026-06-02\t110.0\tA\n"
    )
    # Trailing IV day 2026-06-03 has intraday swing 80..140 (mean = 110).
    iv_rdb = (
        "USGS\t09000001\t2026-06-03 06:00\tMDT\t80.0\tP\n"
        "USGS\t09000001\t2026-06-03 18:00\tMDT\t140.0\tP\n"
    )

    class _Resp:
        def __init__(self, text):
            self.text = text

    def fake_req(url, params=None, **kw):
        if 'nwis/dv' in url:
            return _Resp(dv_rdb)
        return _Resp(iv_rdb)

    monkeypatch.setattr(get_flow.data_utils, 'request_with_retry', fake_req)
    # prefer_dv=True queries DV even on a short 3-day inference window.
    df = get_flow.get_daily_flow_data(
        '09000001', datetime(2026, 6, 1), datetime(2026, 6, 3), prefer_dv=True,
    )
    tail = df[pd.to_datetime(df['Date']) == pd.Timestamp('2026-06-03')].iloc[0]
    # Because DV was mean-only (00003), IV tail must aggregate as daily mean (110 == 110), not 80/140!
    assert tail['Min Flow'] == pytest.approx(110.0)
    assert tail['Max Flow'] == pytest.approx(110.0)


# ---------------------------------------------------------------------------
# B7, B12, B14: hydro_state area weighting, calendar outage grid, soil masking,
#               combine_data no-bfill, and Dual-Clock seasonal outage / CV leakage
# ---------------------------------------------------------------------------

def test_b7_b12_b14_hydro_state_area_weights_outage_grid_and_sm_mask():
    from data import hydro_state

    # B7: Area-weighted zone precip (local=80 km2, mid=20 km2, far=0 km2).
    zones = {
        'USGS:AREA': {
            'zones': {
                'local': {'area_km2': 80.0},
                'mid': {'area_km2': 20.0},
                'far': {'area_km2': 0.0},
            }
        }
    }
    w = hydro_state.basin_precip_weights('USGS:AREA', zones=zones)
    assert w == pytest.approx({'local': 0.8, 'mid': 0.2, 'far': 0.0})

    df_z = pd.DataFrame({
        'Date': pd.date_range('2023-05-01', periods=5, freq='D'),
        'Min Flow': [100.0] * 5,
        'Max Flow': [100.0] * 5,
        'precipitation': [0.0] * 5,
        'rain_local': [10.0] * 5, 'snow_local': [0.0] * 5,
        'rain_mid': [20.0] * 5, 'snow_mid': [0.0] * 5,
        'rain_far': [0.0] * 5, 'snow_far': [0.0] * 5,
        'basin_precip_observed': [1] * 5,
        'pet': [0.0] * 5,
    })
    hs_z = hydro_state.compute_hydro_state(df_z, site_id='USGS:AREA', zones=zones)
    # Weighted basin precip = 0.8*10 + 0.2*20 = 12 mm/day -> day 0 wb_90d == 12.0 (NOT (10+20)/3 = 10!).
    assert hs_z['wb_90d'].iloc[0] == pytest.approx(12.0)

    # B12: 60-day outage gap in Date must decay API-30 over 60 calendar days (0.9^60 ~ 0.0018),
    #      NOT 1 row (0.9^1 = 0.9)!
    d_pre = pd.date_range('2023-01-01', periods=10, freq='D')
    d_post = pd.date_range('2023-03-12', periods=5, freq='D')  # 60-day gap after Jan 10
    df_gap = pd.DataFrame({
        'Date': list(d_pre) + list(d_post),
        'Min Flow': [100.0] * 15,
        'Max Flow': [100.0] * 15,
        'precipitation': [0.0] * 9 + [50.0] + [0.0] * 5,
        'pet': [0.0] * 15,
    })
    hs_gap = hydro_state.compute_hydro_state(df_gap, site_id='USGS:GAP')
    # On Mar 12 (61 days after 50 mm storm on Jan 10), API must have decayed to < 0.2 mm!
    assert hs_gap['api_30'].iloc[10] < 0.2
    # And recession_30d on Mar 12 must NOT synthesize a huge positive jump from 0 cfs!
    assert abs(hs_gap['recession_30d'].iloc[10]) < 1e-6

    # B14: Unobserved soil moisture (hydro_sm_observed=0, sm_observed=0) must NOT read
    #      non-zero bfilled/imputed values into sm_effective_sat or sm_sat_deficit_mm;
    #      it must fall back to the neutral 0.5 / field-capacity default!
    df_sm = pd.DataFrame({
        'Date': pd.date_range('2023-05-01', periods=4, freq='D'),
        'Min Flow': [100.0] * 4,
        'Max Flow': [100.0] * 4,
        'precipitation': [0.0] * 4,
        'sm_rootzone': [0.44, 0.44, 0.44, 0.44],
        'hydro_sm_observed': [0, 0, 1, 1],
        'soil_moisture': [0.44, 0.44, 0.44, 0.44],
        'sm_observed': [0, 0, 1, 1],
    })
    hs_sm = hydro_state.compute_hydro_state(df_sm, site_id='USGS:SM')
    assert hs_sm['sm_effective_sat'].iloc[0] == pytest.approx(0.5)
    assert hs_sm['sm_effective_sat'].iloc[2] > 0.8
    assert hs_sm['sm_sat_deficit_mm'].iloc[0] > hs_sm['sm_sat_deficit_mm'].iloc[2]


def test_b14_combine_data_does_not_bfill_hydro_sm_deep_or_gw():
    import combine_data

    dates = pd.date_range('2022-01-01', periods=10, freq='D')
    noaa = pd.DataFrame({'Date': dates, 'TMIN': 0.0, 'TMAX': 100.0, 'precipitation': 1.0})
    flow = pd.DataFrame({'Date': dates, 'Min Flow': 100.0, 'Max Flow': 120.0})
    # Only days 5..9 have hydro SM and GW observations -> days 0..4 MUST NOT be bfilled!
    hydro = pd.DataFrame({
        'Date': dates[5:],
        'precip_max1h': 1.0, 'precip_max3h': 2.0, 'precip_wet_hours': 2.0,
        'sm_surface': 0.35, 'sm_rootzone': 0.42, 'sm_deep': 0.38,
        'soil_temp_surf': 10.0, 'soil_frozen_frac': 0.0,
    })
    gw = pd.DataFrame({'Date': dates[5:], 'gw_storage_index': -1.5})

    merged = combine_data.merge_dataframes(
        noaa, flow, 'USGS:NO_BFILL', dates[0], dates[-1],
        hydro_data=hydro, gw_data=gw,
    )
    assert (merged['hydro_sm_observed'].iloc[:5] == 0).all()
    assert (merged['sm_rootzone'].iloc[:5] == 0.0).all()
    assert (merged['sm_deep'].iloc[:5] == 0.0).all()
    assert (merged['gw_storage_index'].iloc[:5] == 0.0).all()
    assert merged['sm_rootzone'].iloc[5] == pytest.approx(0.42)
    assert merged['gw_storage_index'].iloc[5] == pytest.approx(-1.5)


def test_b12_dual_clock_seasonal_cv_excludes_seasonal_lookback_leakage():
    import windowing

    # Create dummy WindowedSamples spanning WY 2016..2022 with 36x10d = 360-day seasonal_X.
    samples = []
    for d in pd.date_range('2015-10-01', '2022-09-01', freq='15D'):
        samples.append(windowing.WindowedSample(
            encoder_X=np.zeros((30, 2), dtype='float32'),
            decoder_X=np.zeros((7, 2), dtype='float32'),
            target_Y=np.zeros((7, 2), dtype='float32'),
            persistence_anchor=np.zeros((2,), dtype='float32'),
            station_idx=1,
            basin_idx=1,
            site_id='USGS:1',
            anchor_date=d,
            seasonal_X=np.zeros((36, len(windowing.SEASONAL_FEATURES)), dtype='float32'),
        ))

    folds = windowing.water_year_folds(samples, n_folds=3, encoder_days=30, decoder_days=7)
    for fold in folds:
        held_years = {
            windowing.water_year(s.anchor_date + pd.Timedelta(days=29))
            for s in (fold.val + fold.test)
        }
        for s in fold.train:
            issue = s.anchor_date + pd.Timedelta(days=29)
            seas_start = issue - pd.Timedelta(days=360 - 1)
            end = issue + pd.Timedelta(days=7)
            span_wys = set(range(windowing.water_year(seas_start), windowing.water_year(end) + 1))
            assert not (span_wys & held_years), (
                f"Training window {s.anchor_date.date()} seasonal lookback leaks into held years {held_years}"
            )


# ---------------------------------------------------------------------------
# B5: Zero-copy IndexedWindowDataset parity + streaming TF training
# ---------------------------------------------------------------------------

def test_b5_indexed_window_dataset_matches_build_windows_bit_for_bit(tmp_path):
    import windowing

    raw, normalize_data = _synthetic_normalized_df(n_days=200)
    norm = normalize_data.normalize_data(raw, artifacts_dir=str(tmp_path))
    with open(tmp_path / 'scalers.json') as f:
        scalers = json.load(f)

    static_vecs = {'USGS:00000001': np.array([0.1, 0.2], dtype='float32'),
                   'USGS:00000002': np.array([-0.3, 0.5], dtype='float32')}
    enc_feats = list(windowing.ENCODER_FEATURES[:12])
    dec_feats = list(windowing.DECODER_FEATURES[:10])
    seas_feats = list(windowing.SEASONAL_FEATURES)

    samples = windowing.build_windows(
        norm, encoder_days=30, decoder_days=7, scalers=scalers,
        static_vectors=static_vecs, encoder_features=enc_feats,
        decoder_features=dec_feats, seasonal_features=seas_feats,
    )
    splits = windowing.chronological_split(samples, val_frac=0.15, test_frac=0.15, embargo_days=7)
    tr_x, tr_y = windowing.stack(splits.train)
    va_x, va_y = windowing.stack(splits.val)
    te_x, te_y = windowing.stack(splits.test)

    idx_all = windowing.build_indexed_windows(
        norm, encoder_days=30, decoder_days=7, scalers=scalers,
        static_vectors=static_vecs, encoder_features=enc_feats,
        decoder_features=dec_feats, seasonal_features=seas_feats,
    )
    tr_ds, va_ds, te_ds = idx_all.chronological_split(val_frac=0.15, test_frac=0.15, embargo_days=7)
    assert (len(tr_ds), len(va_ds), len(te_ds)) == (len(splits.train), len(splits.val), len(splits.test))

    for ds, ref_x, ref_y in ((tr_ds, tr_x, tr_y), (va_ds, va_x, va_y), (te_ds, te_x, te_y)):
        bx, by = ds.get_batch(np.arange(len(ds)))
        np.testing.assert_allclose(by, ref_y, rtol=0, atol=1e-6)
        for k in ref_x:
            np.testing.assert_allclose(bx[k], ref_x[k], rtol=0, atol=1e-6, err_msg=f"Mismatch on {k}")

    # Concat matches train+val+test.
    cat_ds = windowing.IndexedWindowDataset.concat([tr_ds, va_ds, te_ds])
    assert len(cat_ds) == len(tr_ds) + len(va_ds) + len(te_ds)


def test_b5_b10_b11_b18_tf_indexed_loader_basin_dropout_nse_and_refit_scaling(tmp_path, monkeypatch):
    pytest.importorskip('tensorflow')
    import model as model_mod
    import train
    import windowing

    # B10: basin_dropout is wired onto basin_input with StationDropout.
    net = model_mod.build_encoder_decoder(
        num_stations=4, num_basins=3, encoder_features=6, decoder_features=5,
        target_features=2, encoder_days=14, decoder_days=4, lstm_units=8,
        station_dropout=0.25, basin_dropout=0.25,
        quantiles=[0.1, 0.5, 0.9], loss_type='nse', nse_per_station_weighted=True,
    )
    layer_names = {ly.name for ly in net.layers}
    assert 'station_dropout' in layer_names
    assert 'basin_dropout' in layer_names
    bdrop = net.get_layer('basin_dropout')
    assert isinstance(bdrop, model_mod.StationDropout)
    assert bdrop.rate == pytest.approx(0.25)

    # B11: station_nse_weights gives higher weight to low-variance stations than high-variance ones.
    st_ids = np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype='int32')
    y_var = np.concatenate([
        np.array([[[0.0, 0.0]], [[0.05, 0.05]], [[-0.05, -0.05]], [[0.0, 0.0]]]),
        np.array([[[-2.0, -2.0]], [[2.0, 2.0]], [[-2.0, -2.0]], [[2.0, 2.0]]]),
    ], axis=0).astype('float32')
    w_nse = train.station_nse_weights(st_ids, y_var, eps=0.1)
    assert w_nse[0] > w_nse[4] * 10.0
    assert w_nse.mean() == pytest.approx(1.0, abs=1e-5)

    # B11: openflow_config.json RTX 6000 profiles use unbiased 'huber' (not asymmetric_huber).
    with open(os.path.join(REPO_ROOT, 'openflow_config.json')) as f:
        cfg_json = json.load(f)
    assert cfg_json['profiles']['rtx6000_core']['loss_type'] == 'huber'
    assert cfg_json['profiles']['rtx6000_regional']['loss_type'] == 'huber'

    # B18: _scale_lr_schedule scales epoch count by step_ratio (70% -> 100% refit).
    lrs = [1e-3] * 10 + [5e-4] * 10
    scaled = train._scale_lr_schedule(lrs, step_ratio=0.7)
    assert len(scaled) == 14
    assert scaled[0] == pytest.approx(1e-3)
    assert scaled[-1] == pytest.approx(5e-4)

    # B5: _make_fit_dataset generator path (forced via tiny threshold) & IndexedWindowDataset
    #     both fit, predict, and calibrate_band cleanly under TensorFlow 2.13!
    raw, normalize_data = _synthetic_normalized_df(n_days=120)
    norm = normalize_data.normalize_data(raw, artifacts_dir=str(tmp_path))
    with open(tmp_path / 'scalers.json') as f:
        scalers = json.load(f)
    enc_f = list(windowing.ENCODER_FEATURES[:8])
    dec_f = list(windowing.DECODER_FEATURES[:6])
    idx_ds = windowing.build_indexed_windows(
        norm, encoder_days=14, decoder_days=4, scalers=scalers,
        encoder_features=enc_f, decoder_features=dec_f,
    )
    tr_ds, va_ds, te_ds = idx_ds.chronological_split(val_frac=0.2, test_frac=0.2, embargo_days=4)
    tr_y, tr_p = tr_ds.targets_and_persistence()
    va_y, va_p = va_ds.targets_and_persistence()
    tr_w = train.sample_weights({'persistence_input': tr_p, 'station_input': tr_ds.station_indices()}, tr_y)
    va_w = train.sample_weights({'persistence_input': va_p, 'station_input': va_ds.station_indices()}, va_y)

    monkeypatch.setattr(train, 'ENCODER_DAYS', 14)
    monkeypatch.setattr(train, 'DECODER_DAYS', 4)
    monkeypatch.setattr(train, 'LSTM_UNITS', 8)
    monkeypatch.setattr(train, 'EPOCHS', 2)
    monkeypatch.setattr(train, 'ENSEMBLE_SIZE', 1)
    monkeypatch.setattr(train, 'BATCH_SIZE', 16)
    members, schedules = train.fit_members(
        3, 3, (tr_ds, None, tr_w), (va_ds, None, va_w),
        encoder_features=enc_f, decoder_features=dec_f,
    )
    ens = model_mod.average_ensemble(members)
    scale = model_mod.calibrate_band(ens, va_ds, va_y, train.QUANTILES)
    assert scale.shape == (4, 2, 2)
    pred_te = ens.predict(te_ds.to_tf_dataset(batch_size=16, include_targets=False), verbose=0)
    assert model_mod.point_forecast(pred_te).shape == (len(te_ds), 4, 2)

    all_ds = windowing.IndexedWindowDataset.concat([tr_ds, va_ds, te_ds])
    all_y, all_p = all_ds.targets_and_persistence()
    all_w = train.sample_weights({'persistence_input': all_p, 'station_input': all_ds.station_indices()}, all_y)
    refit_m = train.refit_members(
        3, 3, (all_ds, None, all_w), schedules,
        encoder_features=enc_f, decoder_features=dec_f,
        step_ratio=len(tr_ds) / max(len(all_ds), 1),
    )
    refit_ens = model_mod.average_ensemble(refit_m)
    pred_refit = refit_ens.predict(te_ds.to_tf_dataset(batch_size=16, include_targets=False), verbose=0)
    assert model_mod.point_forecast(pred_refit).shape == (len(te_ds), 4, 2)

    # Also test _make_fit_dataset generator fallback above _PROTO_SAFE_MAX_BYTES.
    monkeypatch.setattr(train, '_PROTO_SAFE_MAX_BYTES', 1)
    bx, by = tr_ds.get_batch(np.arange(min(20, len(tr_ds))))
    y_fit, w_fit = model_mod.fit_targets(ens, by, tr_w[:len(by)])
    gen_ds = train._make_fit_dataset(bx, y_fit, w_fit, batch_size=8, shuffle=True, seed=42)
    batches = list(gen_ds)
    assert sum(int(b[0]['encoder_input'].shape[0]) for b in batches) == len(by)


# ---------------------------------------------------------------------------
# B8, B9, B2/B3 inference parity in ml_inference.prepare_inputs
# ---------------------------------------------------------------------------

def test_b2_b3_b8_b9_ml_inference_parity_and_history_span(tmp_path, monkeypatch):
    import ml_inference
    from data import get_basin_precip, get_gridded_swe

    seen = {}
    days_450 = pd.date_range('2025-01-01', periods=450, freq='D')

    def fake_flow(site_id, start, end, nws_lid=None, tz='America/Denver'):
        seen['flow_span_days'] = (pd.Timestamp(end) - pd.Timestamp(start)).days
        return pd.DataFrame({'Date': days_450, 'Min Flow': 150.0, 'Max Flow': 180.0})

    def fake_fetch(prefix, sid, start, end, flow_df, **kw):
        seen['seasonal_density_during_fetch'] = get_gridded_swe._seasonal_density_enabled()
        seen['multicoord_during_fetch'] = os.environ.get('OPENFLOW_HYDRO_MULTICOORD')
        seen['gw_baselines'] = kw.get('gw_baselines')
        seen['fetch_long_gw_baseline'] = kw.get('fetch_long_gw_baseline')
        return {
            'noaa_data': pd.DataFrame({'Date': days_450, 'TMIN': 0.0, 'TMAX': 100.0, 'precipitation': 1.0}),
            'swe_data': pd.DataFrame({'Date': days_450, 'SWE': 10.0}),
            'sm_data': pd.DataFrame(columns=['Date', 'soil_moisture']),
            'drought_data': pd.DataFrame(columns=['Date', 'drought_index']),
            'reservoir_data': pd.DataFrame(columns=['Date', 'reservoir_storage', 'reservoir_release']),
            'basin_precip_data': pd.DataFrame(columns=['Date', *get_basin_precip.FEATURE_COLUMNS]),
            'upstream_data': pd.DataFrame({'Date': days_450, 'upstream_flow': 90.0}),
            'upstream_known_days': 4,
            'energy_data': pd.DataFrame(columns=['Date', 'srad', 'pet', 'vpd']),
            'hydro_data': pd.DataFrame(columns=['Date', 'precip_max1h', 'precip_max3h', 'precip_wet_hours',
                                                'sm_surface', 'sm_rootzone', 'sm_deep',
                                                'soil_temp_surf', 'soil_frozen_frac']),
            'gridded_swe_data': pd.DataFrame(columns=['Date', 'swe_low', 'swe_mid', 'swe_high',
                                                      'delta_swe_mid', 'delta_swe_high']),
            'prior_data': pd.DataFrame(columns=['Date', 'prior_flow']),
            'gw_data': pd.DataFrame(columns=['Date', 'gw_storage_index']),
            'huc8': '10190001',
        }

    def fake_weather(lat, lon, tz='America/Denver'):
        f_dates = pd.date_range(days_450[-1], periods=15, freq='D', name='Date')
        return pd.DataFrame({'TMIN': 0.0, 'TMAX': 100.0, 'precipitation': 0.0}, index=f_dates)

    def fake_zones_daily(site_id, today=None, encoder_days=30, decoder_days=7, tz='America/Denver'):
        idx = pd.date_range(days_450[0], days_450[-1] + pd.Timedelta(days=15), freq='D', name='Date')
        data = {c: 0.0 for c in get_basin_precip.FEATURE_COLUMNS}
        data['basin_precip_observed'] = 0
        return pd.DataFrame(data, index=idx)

    def fake_routed_up(site_id, up_cfg, all_days, start):
        return pd.DataFrame({'upstream_flow': 90.0}, index=all_days)

    monkeypatch.setattr(ml_inference, '_flow', fake_flow)
    monkeypatch.setattr(ml_inference.combine_data, 'fetch_and_process_data', fake_fetch)
    monkeypatch.setattr(ml_inference, 'forecast_weather', fake_weather)
    monkeypatch.setattr(ml_inference, '_coords', lambda *a: {'lat': 40.0, 'lon': -105.5})
    monkeypatch.setattr(ml_inference, '_routed_upstream', fake_routed_up)
    monkeypatch.setattr(ml_inference.get_basin_precip, 'inference_daily', fake_zones_daily)

    # Minimal artifacts: wb_365d active, seasonal_snow_density=True, hydro_multicoord=False,
    # gw_baselines persisted, and USGS:UNSEEN absent from upstream_known_days!
    enc_feats = ['Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'precipitation', 'wb_365d',
                 'upstream_flow', 'upstream_observed']
    dec_feats = ['TMIN', 'TMAX', 'precipitation', 'upstream_flow', 'upstream_known',
                 'upstream_change', 'doy_sin', 'doy_cos']
    scalers = {c: {'mean': 0.0, 'scale': 1.0} for c in set(enc_feats) | set(dec_feats)}
    scalers['Min Flow'] = {'mean': 5.0, 'scale': 1.0, 'transform': 'log1p'}
    scalers['Max Flow'] = {'mean': 5.0, 'scale': 1.0, 'transform': 'log1p'}
    scalers['upstream_flow'] = {'mean': 4.5, 'scale': 1.0, 'transform': 'log1p'}
    artifacts = {
        'training_config': {
            'encoder_days': 30,
            'decoder_days': 7,
            'encoder_features': enc_feats,
            'decoder_features': dec_feats,
            'upstream_known_days': {},  # zero-shot river absent from training map!
            'seasonal_snow_density': True,
            'hydro_multicoord': False,
            'gw_baselines': {'395000105100001': {'median': 20.0, 'scale': 2.0}},
            'disabled_sources': ['SMAP', 'PRIOR'],
        },
        'scalers': scalers,
        'station_index': {'USGS:TRAINED': 1},
        'basin_index': {'10190001': 1},
        'registry': {
            'USGS:UNSEEN': {'upstream': [{'site_id': 'USGS:UP1', 'lag_days': 3, 'weight': 1.0}]},
        },
        'station_attributes': {},
    }

    monkeypatch.delenv('OPENFLOW_SEASONAL_SNOW_DENSITY', raising=False)
    monkeypatch.delenv('OPENFLOW_HYDRO_MULTICOORD', raising=False)

    res = ml_inference.prepare_inputs(
        'USGS:UNSEEN', artifacts, today=days_450[-1] + pd.Timedelta(days=1),
    )
    inputs = res['inputs']
    # B2: Must have fetched >= 30 + 365 days so wb_365d has full 365-day support.
    assert seen['flow_span_days'] >= 395
    # B3: Forwarded training gw_baselines.
    assert seen['gw_baselines'] == {'395000105100001': {'median': 20.0, 'scale': 2.0}}
    # B8: Mirrored training flags during fetch and restored env afterward.
    assert seen['seasonal_density_during_fetch'] is True
    assert seen['multicoord_during_fetch'] == '0'
    assert 'OPENFLOW_SEASONAL_SNOW_DENSITY' not in os.environ
    assert 'OPENFLOW_HYDRO_MULTICOORD' not in os.environ
    # B9: Zero-shot river fell back to get_upstream.known_days (lag=3 -> 3 known days), not 0!
    up_known = inputs['decoder_input'][0, :, dec_feats.index('upstream_known')]
    assert up_known[:3].sum() == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# B17 & B18: Deduplicated gridMET/ERA5 fetches, single normalize, GPU venv hash
# ---------------------------------------------------------------------------

def test_b17_gridmet_zone_and_point_daily_fetches_each_var_once(monkeypatch):
    from data import get_basin_precip

    calls = []
    dates = pd.date_range('2024-06-01', periods=4, freq='D')
    la = np.array([40.0, 40.5, 41.0])
    lo = np.array([-106.0, -105.5, -105.0])

    def fake_subset(var_key, south, north, west, east, start, end):
        calls.append(var_key)
        if var_key == 'pr':
            arr = np.full((4, 3, 3), 10.0)
        elif var_key == 'tmmn':
            arr = np.full((4, 3, 3), 278.15)  # 5 C
        else:
            arr = np.full((4, 3, 3), 293.15)  # 20 C
        return dates, la, lo, arr

    monkeypatch.setattr(get_basin_precip, '_gridmet_subset', fake_subset)
    cfg = {
        'zones': {
            'local': {'area_km2': 100.0, 'rings': [[[-106.1, 39.9], [-104.9, 39.9], [-104.9, 41.1], [-106.1, 41.1], [-106.1, 39.9]]]},
            'mid': {'area_km2': 0.0, 'rings': []},
            'far': {'area_km2': 0.0, 'rings': []},
        },
        'ungauged': {'area_km2': 0.0, 'rings': []},
        'points': [],
    }
    z_df, pt_df = get_basin_precip.gridmet_zone_and_point_daily(cfg, 40.5, -105.5, dates[0], dates[-1])
    assert calls == ['pr', 'tmmn', 'tmmx']
    assert len(z_df) == 4 and len(pt_df) == 4
    assert pt_df['TMIN'].iloc[0] == pytest.approx(50.0)
    assert pt_df['TMAX'].iloc[0] == pytest.approx(200.0)
    assert pt_df['precipitation'].iloc[0] == pytest.approx(10.0)
    assert z_df['rain_local'].iloc[0] == pytest.approx(10.0)


def test_b17_era5_piggybacks_snow_depth_for_gridded_swe(monkeypatch):
    from data import get_gridded_swe, get_hydro_forcing

    http_calls = []
    hours = pd.date_range('2023-03-01', periods=72, freq='h')
    payload = {
        'hourly': {
            'time': [t.strftime('%Y-%m-%dT%H:%M') for t in hours],
            'precipitation': [0.5] * 72,
            'soil_moisture_0_to_7cm': [0.25] * 72,
            'soil_moisture_7_to_28cm': [0.28] * 72,
            'soil_moisture_28_to_100cm': [0.30] * 72,
            'soil_moisture_100_to_255cm': [0.32] * 72,
            'soil_temperature_0_to_7cm': [2.0] * 72,
            'soil_temperature_7_to_28cm': [2.5] * 72,
            'snow_depth': [0.4] * 72,  # 0.4 m * 250 = 100 mm SWE
        }
    }

    class _Resp:
        def json(self):
            return [payload, payload]

    def fake_req(url, params=None, **kw):
        http_calls.append((url, params.get('hourly', '')))
        return _Resp()

    monkeypatch.setattr(get_hydro_forcing.data_utils, 'request_with_retry', fake_req)
    monkeypatch.setattr(get_gridded_swe, '_resolve_band_points',
                        lambda *a, **k: {'low': (40.0, -105.5), 'mid': (40.0, -105.5), 'high': (40.5, -105.8)})
    monkeypatch.setattr(get_gridded_swe, '_fetch_points_swe',
                        lambda *a, **k: pytest.fail('get_gridded_swe should reuse precomputed snow_depth!'))
    monkeypatch.delenv('OPENFLOW_SEASONAL_SNOW_DENSITY', raising=False)

    shared_swe = {}
    hy = get_hydro_forcing.fetch_era5_daily(
        40.0, -105.5, '2023-03-01', '2023-03-03',
        extra_coords=[(40.0, -105.5), (40.5, -105.8)],
        snow_depth_out=shared_swe,
    )
    assert not hy.empty
    assert len(http_calls) == 1
    assert 'snow_depth' in http_calls[0][1]
    assert set(shared_swe.keys()) == {(40.0, -105.5), (40.5, -105.8)}

    swe_df = get_gridded_swe.get_gridded_swe(
        'USGS:SHARED', 40.0, -105.5, '2023-03-01', '2023-03-03',
        precomputed_by_coord=shared_swe,
    )
    assert len(swe_df) == 3
    assert swe_df['swe_high'].iloc[0] == pytest.approx(100.0)


def test_b17_save_combined_data_skips_normalize_when_env_set(tmp_path, monkeypatch):
    import combine_data

    (tmp_path / 'openFlowML').mkdir()
    monkeypatch.setattr(
        combine_data.normalize_data, 'normalize_data',
        lambda *a, **k: pytest.fail('normalize_data should not be called when OPENFLOW_SKIP_COMBINE_NORMALIZE=1'),
    )
    monkeypatch.setenv('OPENFLOW_SKIP_COMBINE_NORMALIZE', '1')
    df = pd.DataFrame({'Date': ['2024-01-01'], 'site_id': ['USGS:1'], 'Min Flow': [10.0], 'Max Flow': [12.0]})
    out = combine_data.save_combined_data({'USGS:1': df}, str(tmp_path))
    assert len(out) == 1
    assert (tmp_path / 'openFlowML' / 'combined_data_all_sites.csv').exists()
    assert not (tmp_path / 'openFlowML' / 'normalized_data.csv').exists()


def test_b18_gpu_workflows_and_script_sync_venv_on_requirements_hash():
    paths = [
        os.path.join(REPO_ROOT, '.github', 'workflows', 'ml_training.yml'),
        os.path.join(REPO_ROOT, '.github', 'workflows', 'sync_dataset.yml'),
        os.path.join(REPO_ROOT, '.github', 'workflows', 'crossval.yml'),
        os.path.join(REPO_ROOT, 'scripts', 'train_rtx6000.sh'),
    ]
    for p in paths:
        with open(p) as f:
            txt = f.read()
        assert '.requirements.sha256' in txt, f"{p} missing .requirements.sha256 dependency sync guard"
        assert 'requirements-gpu.txt' in txt and 'constraints-train.txt' in txt


# ---------------------------------------------------------------------------
# Audit hardening regression tests (B3, B4, B5, B6, B12, B13, B16, B17, GFS)
# ---------------------------------------------------------------------------

def test_audit_b3_b6_feature_store_incremental_long_gw_baseline_and_mean_only_flow_splice(tmp_path, monkeypatch):
    from data import feature_store, get_groundwater

    # --- B3a: fit_well_baselines refuses future leakage when pre-cutoff has < min_samples ---
    dates_short = pd.date_range('2022-01-01', periods=200, freq='D')
    df_post = pd.DataFrame({
        'Date': dates_short,
        'site_no': 'W_LATE',
        'depth_ft': np.linspace(10.0, 20.0, len(dates_short)),
    })
    fitted_post = get_groundwater.fit_well_baselines(
        df_post, fit_end_date='2022-03-01', min_samples=120)
    assert 'W_LATE' not in fitted_post

    # --- B3b: incremental short-window fetch with baselines_path fits 10y causal baseline ---
    #     and does NOT pollute _BASELINE_REGISTRY when short window runs without ref fetch.
    monkeypatch.setattr(get_groundwater, '_BASELINE_REGISTRY', {})
    monkeypatch.setattr(get_groundwater, 'find_basin_wells', lambda *a, **k: ['W1'])

    long_dates = pd.date_range('2015-01-01', '2025-01-31', freq='D')
    long_vals = 50.0 + 2.0 * np.sin(np.linspace(0, 20 * np.pi, len(long_dates)))
    # Shift post-2023 depth deeper by +20 ft to verify causal 70% cutoff ignores late shift
    long_vals[long_dates >= '2023-01-01'] += 20.0
    full_df = pd.DataFrame({'Date': long_dates, 'site_no': 'W1', 'depth_ft': long_vals})

    fetch_spans = []

    def fake_fetch_frames(wells, start, end):
        s_ts, e_ts = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        fetch_spans.append((e_ts - s_ts).days)
        sub = full_df[(full_df['Date'] >= s_ts) & (full_df['Date'] <= e_ts)]
        return sub[sub['site_no'].isin(wells)].copy()

    monkeypatch.setattr(get_groundwater, '_fetch_well_dv_frames', fake_fetch_frames)
    bpath = str(tmp_path / 'gw_baselines.json')
    out = get_groundwater.get_groundwater_anomaly(
        '10190001', '2025-01-01', '2025-01-31', lat=39.5, lon=-106.0,
        baselines_path=bpath, fetch_long_baseline=False,
    )
    assert not out.empty
    assert any(span >= 3600 for span in fetch_spans), f"Expected 10-year ref fetch, got spans={fetch_spans}"
    assert os.path.exists(bpath)
    with open(bpath) as f:
        persisted = json.load(f)
    assert 'W1' in persisted
    # Causal 70% cutoff is ~2022-01 (pre-shift ~50 ft), so median stays near 50 rather than ~70.
    assert abs(persisted['W1']['median'] - 50.0) < 3.0
    # 2025 depth (~70 ft, deeper than ~50 ft baseline) -> negative anomaly (drier).
    assert float(out['gw_storage_index'].mean()) < -1.0

    # Short window without baselines_path and without fetch_long_baseline must not cache short fit.
    monkeypatch.setattr(get_groundwater, '_BASELINE_REGISTRY', {})
    _ = get_groundwater.get_groundwater_anomaly(
        '10190001', '2025-01-01', '2025-01-31', lat=39.5, lon=-106.0,
        baselines_path=None, fetch_long_baseline=False,
    )
    assert 'W1' not in get_groundwater._BASELINE_REGISTRY

    # --- B6: _splice_tail collapses IV-fallback diurnal range on mean-only cached stations ---
    cached_dates = pd.date_range('2025-01-01', periods=40, freq='D')
    cached = pd.DataFrame({
        'Date': cached_dates,
        'Min Flow': np.full(40, 100.0),
        'Max Flow': np.full(40, 100.0),
    })
    tail_dates = pd.date_range('2025-02-05', periods=10, freq='D')
    tail = pd.DataFrame({
        'Date': tail_dates,
        'Min Flow': np.full(10, 90.0),
        'Max Flow': np.full(10, 110.0),
    })
    spliced = feature_store._splice_tail(
        cached, tail, tail_start=pd.Timestamp('2025-02-05'), refresh_days=5)
    assert len(spliced) == 45
    np.testing.assert_allclose(spliced['Min Flow'].to_numpy(), spliced['Max Flow'].to_numpy())
    assert spliced['Max Flow'].iloc[-1] == pytest.approx(100.0)


def test_audit_b12_b16_b17_ml_inference_seasonal_outage_grid_gridmet_reuse_and_watershed_forecast(
    tmp_path, monkeypatch
):
    import combine_data
    import ml_inference
    import windowing
    from data import basin_zones, get_basin_precip, get_forecast, get_hydro_forcing

    # --- B16/B17a: forecast_weather batches watershed coords in ONE Open-Meteo call ---
    om_calls = []
    dates_fc = pd.date_range('2025-06-01', periods=3, freq='D')
    hours_fc = pd.date_range('2025-06-01', periods=72, freq='h')

    def _om_item(tmin, tmax, p_sum, srad, pet, vpd, p_hr):
        return {
            'daily': {
                'time': [d.strftime('%Y-%m-%d') for d in dates_fc],
                'temperature_2m_min': [tmin] * 3,
                'temperature_2m_max': [tmax] * 3,
                'precipitation_sum': [p_sum] * 3,
                'shortwave_radiation_sum': [srad] * 3,
                'et0_fao_evapotranspiration': [pet] * 3,
            },
            'hourly': {
                'time': [h.strftime('%Y-%m-%dT%H:%M') for h in hours_fc],
                'precipitation': [p_hr] * 72,
                'vapour_pressure_deficit': [vpd] * 72,
            },
        }

    class _FakeResp:
        def json(self):
            # 3 coords: gauge, low/mid band, high band
            return [
                _om_item(5.0, 20.0, 2.0, 10.0, 2.0, 0.8, 0.2),   # gauge
                _om_item(1.0, 14.0, 6.0, 14.0, 4.0, 1.2, 1.0),   # band 1
                _om_item(-2.0, 10.0, 10.0, 18.0, 6.0, 1.6, 3.0), # band 2
            ]

    def fake_om_req(url, params=None, **kw):
        om_calls.append(params)
        return _FakeResp()

    monkeypatch.setattr(get_forecast.data_utils, 'request_with_retry', fake_om_req)
    monkeypatch.setattr(get_forecast, 'get_open_meteo_ensemble', lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(
        get_hydro_forcing, '_resolve_watershed_coords',
        lambda sid, lat, lon, zones=None: [(39.6, -106.1), (39.9, -106.4)],
    )
    monkeypatch.delenv('OPENFLOW_DISABLE_ENERGY', raising=False)
    monkeypatch.delenv('OPENFLOW_DISABLE_HYDRO_FORCING', raising=False)
    monkeypatch.setenv('OPENFLOW_HYDRO_MULTICOORD', '1')

    fw = ml_inference.forecast_weather(39.5, -106.0, 'America/Denver', days=3, site_id='USGS:TEST')
    assert len(om_calls) == 1
    assert ',' in str(om_calls[0]['latitude'])
    # Gauge-collocated temperature/precip preserved (tenths deg C for TMIN/TMAX)
    assert fw['TMIN'].iloc[0] == pytest.approx(50.0)
    assert fw['TMAX'].iloc[0] == pytest.approx(200.0)
    assert fw['precipitation'].iloc[0] == pytest.approx(2.0)
    # Watershed-averaged energy (mean of bands 14&18=16, 4&6=5, 1.2&1.6=1.4)
    assert fw['srad'].iloc[0] == pytest.approx(16.0)
    assert fw['pet'].iloc[0] == pytest.approx(5.0)
    assert fw['vpd'].iloc[0] == pytest.approx(1.4)
    # Multi-coord storm max (max of 1.0 and 3.0 mm/h)
    assert fw['precip_max1h'].iloc[0] == pytest.approx(3.0)

    # With OPENFLOW_HYDRO_MULTICOORD=0, energy still averages watershed while intensity stays at gauge
    monkeypatch.setenv('OPENFLOW_HYDRO_MULTICOORD', '0')
    fw_single_int = ml_inference.forecast_weather(39.5, -106.0, 'America/Denver', days=3, site_id='USGS:TEST')
    assert fw_single_int['srad'].iloc[0] == pytest.approx(16.0)
    assert fw_single_int['precip_max1h'].iloc[0] == pytest.approx(0.2)

    # --- B12 + B17b: prepare_inputs reuses basin_zone_gridmet AND aligns seasonal grid across outages ---
    anchor = pd.Timestamp('2025-07-01')
    # Build 120 calendar days with a 20-day gauge outage in the older seasonal segment
    # (contiguous last 60 days intact for encoder_days=20).
    all_dates = pd.date_range(anchor - pd.Timedelta(days=119), anchor, freq='D')
    outage_mask = (all_dates >= anchor - pd.Timedelta(days=65)) & (all_dates <= anchor - pd.Timedelta(days=46))
    kept_dates = all_dates[~outage_mask]

    flow_df = pd.DataFrame({
        'Date': kept_dates.strftime('%Y-%m-%d'),
        'Min Flow': np.linspace(50.0, 150.0, len(kept_dates)),
        'Max Flow': np.linspace(60.0, 170.0, len(kept_dates)),
    })
    noaa_df = pd.DataFrame({
        'Date': all_dates,
        'TMIN': np.full(len(all_dates), 20.0),
        'TMAX': np.full(len(all_dates), 150.0),
        'precipitation': np.where(all_dates < anchor - pd.Timedelta(days=70), 25.0, 0.0),
    })
    pre_gm = pd.DataFrame(
        {c: np.zeros(len(all_dates)) for c in get_basin_precip.FEATURE_COLUMNS},
        index=pd.DatetimeIndex(all_dates, name='Date'),
    )
    pre_gm['tmean_local'] = 10.0

    # Mock fetch_and_process_data to return precomputed basin_zone_gridmet
    monkeypatch.setattr(ml_inference, '_coords', lambda sid: {'lat': 39.5, 'lon': -106.0})
    monkeypatch.setattr(ml_inference, '_flow', lambda *a, **k: flow_df)
    monkeypatch.setattr(
        combine_data, 'fetch_and_process_data',
        lambda *a, **k: {
            'noaa_data': noaa_df,
            'swe_data': pd.DataFrame(columns=['Date', 'SWE']),
            'sm_data': pd.DataFrame(columns=['Date', 'soil_moisture']),
            'drought_data': pd.DataFrame(columns=['Date', 'drought_index']),
            'reservoir_data': pd.DataFrame(columns=['Date', 'reservoir_storage', 'reservoir_release']),
            'huc8': '10190001',
            'upstream_data': pd.DataFrame(columns=['Date', 'upstream_flow']),
            'upstream_known_days': 0,
            'basin_precip_data': pre_gm[get_basin_precip.FEATURE_COLUMNS].reset_index(),
            'basin_zone_gridmet': pre_gm,
            'energy_data': pd.DataFrame(columns=['Date', *get_basin_precip.ENERGY_COLUMNS]),
            'hydro_data': pd.DataFrame(columns=['Date', *get_hydro_forcing.ALL_COLUMNS]),
            'gridded_swe_data': pd.DataFrame(),
            'prior_data': pd.DataFrame(columns=['Date', 'prior_flow']),
            'gw_data': pd.DataFrame(columns=['Date', 'gw_storage_index']),
        },
    )
    fc_idx = pd.date_range(anchor + pd.Timedelta(days=1), periods=7, name='Date')
    monkeypatch.setattr(
        ml_inference, 'forecast_weather',
        lambda lat, lon, tz, site_id=None: pd.DataFrame(
            {'TMIN': 20.0, 'TMAX': 150.0, 'precipitation': 0.0}, index=fc_idx),
    )
    monkeypatch.setattr(
        get_basin_precip, 'gridmet_zone_daily',
        lambda *a, **k: pytest.fail('gridmet_zone_daily must NOT be re-fetched when basin_zone_gridmet is present!'),
    )
    monkeypatch.setattr(get_basin_precip, 'fetch_stage4', lambda *a, **k: None)
    monkeypatch.setattr(get_basin_precip, 'nws_points_hourly', lambda *a, **k: {})
    monkeypatch.setattr(
        basin_zones, 'station_zones',
        lambda sid, zones=None: {'points': [], 'weights': {z: [] for z in basin_zones.ZONES}},
    )

    observed_passed = []
    orig_inf_daily = get_basin_precip.inference_daily

    def spy_inf_daily(*a, **k):
        observed_passed.append(k.get('observed'))
        return orig_inf_daily(*a, **k)

    monkeypatch.setattr(get_basin_precip, 'inference_daily', spy_inf_daily)

    enc_cols = ['Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'precipitation']
    dec_cols = ['TMIN', 'TMAX', 'precipitation']
    seas_cols = ['precipitation']
    scalers = {
        'Min Flow': {'mean': 0.0, 'scale': 100.0},
        'Max Flow': {'mean': 0.0, 'scale': 100.0},
        'TMIN': {'mean': 0.0, 'scale': 100.0},
        'TMAX': {'mean': 0.0, 'scale': 100.0},
        'precipitation': {'mean': 0.0, 'scale': 10.0},
    }
    art = {
        'scalers': scalers,
        'station_index': {'USGS:TEST': 1},
        'basin_index': {'10190001': 1},
        'registry': {},
        'station_attributes': {},
        'training_config': {
            'encoder_days': 20,
            'decoder_days': 5,
            'encoder_features': enc_cols,
            'decoder_features': dec_cols,
            'target_features': ['Min Flow', 'Max Flow'],
            'seasonal_features': seas_cols,
            'seasonal_steps': 10,
            'seasonal_block_days': 10,
            'disabled_sources': ['SMAP', 'DROUGHT', 'RESERVOIR', 'UPSTREAM', 'ENERGY',
                                 'HYDRO_FORCING', 'GRIDDED_SWE', 'GROUNDWATER', 'PRIOR'],
        },
    }
    prep = ml_inference.prepare_inputs('USGS:TEST', art, today=anchor, tz='America/Denver')
    assert len(observed_passed) == 1 and observed_passed[0] is not None
    # Seasonal grid: 10 blocks x 10 days = 100 days ending at anchor (days -99..0).
    # Storm (25.0 -> scaled 2.5) happened on days -119..-71, i.e., days -99..-71 = blocks 0, 1, 2.
    # Outage was on days -65..-46 (blocks 3, 4, 5). Without calendar reindexing, blocks 0..2
    # would shift forward by 20 days into blocks 2..4!
    seas = prep['inputs']['seasonal_input'][0, :, 0]  # shape (10,)
    assert seas[0] == pytest.approx(2.5)
    assert seas[1] == pytest.approx(2.5)
    assert seas[4] == pytest.approx(0.0)
    assert seas[5] == pytest.approx(0.0)

    # When BASIN_PRECIP is disabled, inference_daily is skipped entirely.
    art['training_config']['disabled_sources'] = [
        *art['training_config']['disabled_sources'], 'BASIN_PRECIP',
    ]
    observed_passed.clear()
    _ = ml_inference.prepare_inputs('USGS:TEST', art, today=anchor, tz='America/Denver')
    assert len(observed_passed) == 0


def test_audit_b4_apply_reforecast_masks_missing_srad_and_unreplaced_prior():
    import windowing

    dec_cols = [
        'TMIN', 'TMAX', 'precipitation',
        'srad', 'pet', 'vpd', 'energy_known',
        'prior_flow', 'prior_known', 'prior_change',
        'forcing_is_forecast',
    ]
    scalers = {
        c: {'mean': 0.0, 'scale': 1.0}
        for c in ('TMIN', 'TMAX', 'precipitation', 'srad', 'pet', 'vpd', 'prior_flow')
    }
    issue = pd.Timestamp('2024-05-01')

    def _base_dec():
        arr = np.full((3, len(dec_cols)), 9.9, dtype=float)
        arr[:, dec_cols.index('energy_known')] = 1.0
        arr[:, dec_cols.index('prior_known')] = 1.0
        arr[:, dec_cols.index('forcing_is_forecast')] = 0.0
        return arr

    # Case 1: fc_srad and fc_prior_flow both absent -> srad, pet, vpd, energy_known,
    # prior_flow, prior_known, prior_change must ALL be masked to 0.0.
    dec1 = _base_dec()
    lookup1 = {
        (issue, 1): {'fc_TMIN': 1.0, 'fc_TMAX': 2.0, 'fc_precipitation': 3.0},
    }
    windowing.apply_reforecast_to_window(dec1, issue, lookup1, scalers, dec_features=dec_cols)
    assert dec1[0, dec_cols.index('forcing_is_forecast')] == 1.0
    for c in ('srad', 'pet', 'vpd', 'energy_known', 'prior_flow', 'prior_known', 'prior_change'):
        assert dec1[0, dec_cols.index(c)] == 0.0, f"{c} leaked observed future value"

    # Case 2: fc_srad supplied (GEFS style), fc_pet/vpd and fc_prior_flow absent ->
    # srad keeps forecast fc_srad, pet/vpd/energy_known and prior_* are masked to 0.0.
    dec2 = _base_dec()
    lookup2 = {
        (issue, 1): {'fc_TMIN': 1.0, 'fc_TMAX': 2.0, 'fc_precipitation': 3.0, 'fc_srad': 4.5},
    }
    windowing.apply_reforecast_to_window(dec2, issue, lookup2, scalers, dec_features=dec_cols)
    assert dec2[0, dec_cols.index('srad')] == pytest.approx(4.5)
    for c in ('pet', 'vpd', 'energy_known', 'prior_flow', 'prior_known', 'prior_change'):
        assert dec2[0, dec_cols.index(c)] == 0.0

    # Case 3: genuine fc_prior_flow + fc_prior_change supplied -> replaced cleanly.
    dec3 = _base_dec()
    lookup3 = {
        (issue, 1): {
            'fc_TMIN': 1.0, 'fc_TMAX': 2.0, 'fc_precipitation': 3.0,
            'fc_prior_flow': 5.2, 'fc_prior_change': 0.7,
        },
    }
    windowing.apply_reforecast_to_window(dec3, issue, lookup3, scalers, dec_features=dec_cols)
    assert dec3[0, dec_cols.index('prior_flow')] == pytest.approx(5.2)
    assert dec3[0, dec_cols.index('prior_change')] == pytest.approx(0.7)
    assert dec3[0, dec_cols.index('prior_known')] == 1.0


def test_audit_b13_nwm_only_live_prior_gauge_alignment_and_config_default(monkeypatch):
    from data import get_nwm_prior

    with open(os.path.join(REPO_ROOT, 'openflow_config.json')) as f:
        cfg = json.load(f)
    for prof_name in ('github_cpu', 'rtx6000_core', 'rtx6000_regional'):
        assert cfg['profiles'][prof_name]['disable_prior'] is True

    # RFC absent; NWM reads 2x gauge on overlap days (Nov 1-2) and 600 cfs on forecast days (Nov 3-4).
    nwm_series = pd.Series(
        [400.0, 400.0, 600.0, 600.0],
        index=pd.date_range('2026-11-01', periods=4, name='Date'),
    )
    obs_flow = pd.DataFrame({
        'Date': ['2026-10-31', '2026-11-01', '2026-11-02'],
        'Min Flow': [190.0, 180.0, 190.0],
        'Max Flow': [210.0, 220.0, 210.0],
    })
    monkeypatch.delenv('OPENFLOW_DISABLE_PRIOR', raising=False)
    monkeypatch.setattr(get_nwm_prior, 'resolve_reach_id', lambda *a, **k: 99999)
    monkeypatch.setattr(get_nwm_prior, 'fetch_nwm_live_daily', lambda rid, tz='UTC': nwm_series)

    df = get_nwm_prior.fetch_live_prior(
        'USGS:08276500', nws_lid=None, tz='UTC', observed_flow=obs_flow
    ).set_index('Date')
    assert df.loc['2026-11-01', 'prior_flow'] == pytest.approx(200.0)
    assert df.loc['2026-11-03', 'prior_flow'] == pytest.approx(300.0)
    assert df.loc['2026-11-04', 'prior_flow'] == pytest.approx(300.0)


def test_audit_b5_indexed_cv_folds_match_build_windows_and_crossval_indexed_path(tmp_path, monkeypatch):
    import crossval
    import windowing

    # 4+ water years across 3 stations in 3 distinct HUC8 basins so both
    # water_year_folds(n_folds=3) and leave_basin_out_folds(n_folds=3) exercise all branches.
    raw, normalize_data = _synthetic_normalized_df(
        n_days=1500, sites=('USGS:00000001', 'USGS:00000002', 'USGS:00000003'), seed=11)
    norm = normalize_data.normalize_data(raw, artifacts_dir=str(tmp_path))
    with open(tmp_path / 'scalers.json') as f:
        scalers = json.load(f)

    seas_feats = list(windowing.SEASONAL_FEATURES)
    dense = windowing.build_windows(
        norm, 30, 7, scalers=scalers, seasonal_features=seas_feats,
        seasonal_steps=6, seasonal_block_days=10)
    idx_ds = windowing.build_indexed_windows(
        norm, 30, 7, scalers=scalers, seasonal_features=seas_feats,
        seasonal_steps=6, seasonal_block_days=10)

    # 1. water_year_folds bit-for-bit parity (including Dual-Clock seasonal lookback)
    dense_wy = windowing.water_year_folds(dense, n_folds=3, encoder_days=30, decoder_days=7, seasonal_days=60)
    idx_wy = idx_ds.water_year_folds(n_folds=3, seasonal_days=60)
    assert len(dense_wy) == len(idx_wy) == 3
    for d_fold, (i_tr, i_va, i_te) in zip(dense_wy, idx_wy):
        for d_part, i_part in ((d_fold.train, i_tr), (d_fold.val, i_va), (d_fold.test, i_te)):
            i_samples = i_part.to_samples()
            assert len(d_part) == len(i_samples)
            assert [(s.site_id, s.anchor_date) for s in d_part] == [
                (s.site_id, s.anchor_date) for s in i_samples
            ]
            if d_part:
                np.testing.assert_allclose(d_part[0].encoder_X, i_samples[0].encoder_X, atol=1e-6)
                np.testing.assert_allclose(d_part[0].decoder_X, i_samples[0].decoder_X, atol=1e-6)
                np.testing.assert_allclose(d_part[0].target_Y, i_samples[0].target_Y, atol=1e-6)
                np.testing.assert_allclose(d_part[0].seasonal_X, i_samples[0].seasonal_X, atol=1e-6)

    # 2. leave_basin_out_folds bit-for-bit parity (including zeroed station/basin overrides)
    dense_lbo = windowing.leave_basin_out_folds(dense, n_folds=3, embargo_days=7)
    idx_lbo = idx_ds.leave_basin_out_folds(n_folds=3, embargo_days=7)
    assert len(dense_lbo) == len(idx_lbo) == 3
    for d_fold, (i_tr, i_va, i_te) in zip(dense_lbo, idx_lbo):
        for d_part, i_part in ((d_fold.train, i_tr), (d_fold.val, i_va), (d_fold.test, i_te)):
            i_samples = i_part.to_samples()
            assert len(d_part) == len(i_samples)
            assert [(s.site_id, s.anchor_date, s.station_idx, s.basin_idx) for s in d_part] == [
                (s.site_id, s.anchor_date, s.station_idx, s.basin_idx) for s in i_samples
            ]
        # Verify held-out test set zeroed station_idx and unseen basin_idx
        assert (i_te.station_indices() == 0).all()
        assert (i_te.basin_indices() == 0).all()


def test_audit_b5_crossval_indexed_loader_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip('tensorflow')
    import crossval
    import train

    raw, normalize_data = _synthetic_normalized_df(
        n_days=1500, sites=('USGS:00000001', 'USGS:00000002', 'USGS:00000003'), seed=11)
    norm = normalize_data.normalize_data(raw, artifacts_dir=str(tmp_path))
    with open(tmp_path / 'scalers.json') as f:
        scalers = json.load(f)

    monkeypatch.setenv('OPENFLOW_INDEXED_LOADER', '1')
    monkeypatch.setattr(train, 'EPOCHS', 1)
    monkeypatch.setattr(train, 'LSTM_UNITS', 8)
    monkeypatch.setattr(train, 'QUANTILES', ())
    monkeypatch.setattr(train, 'USE_STATIC_ATTRIBUTES', False)
    monkeypatch.setattr(train, 'USE_SEASONAL_ENCODER', False)
    monkeypatch.setattr(train, 'TRAIN_REAL_FORECASTS', False)
    monkeypatch.setattr(train, 'PRUNE_DEAD_FEATURES', False)

    rep_wy = crossval.cross_validate(
        norm, scalers, num_stations=4, num_basins=4, folds=2, members=1, mode='water-year')
    assert rep_wy['n_folds'] == 2 and rep_wy['windows'] > 0
    assert np.isfinite(rep_wy['mean_error_pct'])

    rep_lbo = crossval.cross_validate(
        norm, scalers, num_stations=4, num_basins=4, folds=2, members=1, mode='leave-basin-out')
    assert rep_lbo['mode'] == 'leave-basin-out' and rep_lbo['n_folds'] == 2 and rep_lbo['windows'] > 0
    assert np.isfinite(rep_lbo['mean_error_pct'])


def test_audit_gfs_bridge_bias_aligns_soil_temp_and_frozen_frac(monkeypatch):
    from data import get_hydro_forcing

    today = pd.Timestamp.now().normalize()
    start = today - pd.Timedelta(days=10)
    era_dates = pd.date_range(start, today - pd.Timedelta(days=2), freq='D')
    gfs_dates = pd.date_range(today - pd.Timedelta(days=5), today, freq='D')

    # ERA5 archive has cold soil (-2.0 C, frozen_frac=1.0); GFS bridge has a +4.0 C warm bias
    # (2.0 C, frozen_frac=0.5) on the 4-day overlap and (2.5 C, frozen_frac=0.4) on trailing days.
    era_hours = pd.date_range(era_dates[0], era_dates[-1] + pd.Timedelta(hours=23), freq='h')
    era_payload = {
        'hourly': {
            'time': [t.strftime('%Y-%m-%dT%H:%M') for t in era_hours],
            'precipitation': [0.0] * len(era_hours),
            'soil_moisture_0_to_7cm': [0.25] * len(era_hours),
            'soil_moisture_7_to_28cm': [0.28] * len(era_hours),
            'soil_moisture_28_to_100cm': [0.28] * len(era_hours),
            'soil_moisture_100_to_255cm': [0.30] * len(era_hours),
            'soil_temperature_0_to_7cm': [-2.0] * len(era_hours),
            'soil_temperature_7_to_28cm': [-2.0] * len(era_hours),
        }
    }

    class _EraResp:
        def json(self):
            return era_payload

    gfs_df = pd.DataFrame({
        'Date': gfs_dates,
        'precip_max1h': np.zeros(len(gfs_dates)),
        'precip_max3h': np.zeros(len(gfs_dates)),
        'precip_wet_hours': np.zeros(len(gfs_dates)),
        'sm_surface': np.full(len(gfs_dates), 0.35),
        'sm_rootzone': np.full(len(gfs_dates), 0.38),
        'sm_deep': np.full(len(gfs_dates), np.nan),
        'soil_temp_surf': [2.0, 2.0, 2.0, 2.0, 2.5, 2.5],
        'soil_frozen_frac': [0.5, 0.5, 0.5, 0.5, 0.4, 0.6],
    })

    monkeypatch.setattr(get_hydro_forcing.data_utils, 'request_with_retry', lambda *a, **k: _EraResp())
    monkeypatch.setattr(get_hydro_forcing, 'fetch_gfs_recent_daily', lambda *a, **k: gfs_df.copy())

    out = get_hydro_forcing.fetch_era5_daily(39.5, -106.0, start, today).set_index('Date')
    # Overlap offset on soil_temp_surf = -2.0 - 2.0 = -4.0 -> trailing 2.5 becomes -1.5.
    assert out.loc[today - pd.Timedelta(days=1), 'soil_temp_surf'] == pytest.approx(-1.5)
    assert out.loc[today, 'soil_temp_surf'] == pytest.approx(-1.5)
    # Overlap offset on soil_frozen_frac = 1.0 - 0.5 = +0.5 -> trailing 0.4 -> 0.9, 0.6 -> clipped 1.0.
    assert out.loc[today - pd.Timedelta(days=1), 'soil_frozen_frac'] == pytest.approx(0.9)
    assert out.loc[today, 'soil_frozen_frac'] == pytest.approx(1.0)
    assert (out['soil_frozen_frac'].dropna() >= 0.0).all()
    assert (out['soil_frozen_frac'].dropna() <= 1.0).all()

