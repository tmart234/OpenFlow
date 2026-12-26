"""
Comprehensive offline + TensorFlow verification tests for Phases 6, 7, and 8:
  - Phase 6: 2018+ Open-Meteo Historical Forecast stitching, dead-channel
    pruning, expanded 19-river CO/Green/WY/UT registry + basin_zones +
    station_attributes + KNOWN_REACH_IDS + FALLBACK_COORDS coverage.
  - Phase 7: Saxton & Rawls (2006) pedotransfer soil hydraulics, Eckhardt (2005)
    baseflow separation, recession slopes, API-30, 90/365d water balance,
    dynamic MTBS post-wildfire recovery (wildfire_burns.json), deep vadose soil
    moisture & frozen ground, physics-aware routing abstraction, watershed
    gridMET energy, seasonal Sturm alpine snow density, basin SNOTEL HUC8
    aggregation, and USGS NWIS groundwater monitoring well anomalies.
  - Phase 8: Fast USGS DV min/max/mean parser & multi-year routing, 150-river
    Mountain West regional curation with 150,000 km^2 cap & state quotas,
    Dual-Clock seasonal causal windowing, ForgetGateBiasInitializer,
    AsymmetricHuberLoss, BasinNormalizedNSELoss, and 7-input inference +
    Daily Mobile Feature Feed round-trip.
"""

from datetime import datetime
import json
import os

import numpy as np
import pandas as pd
import pytest
import requests_mock

import combine_data
import feature_feed
import ml_inference
import normalize_data
import windowing
from data import (
    basin_zones,
    build_station_attributes as bsa,
    curate_regional_sites as crs,
    get_basin_precip,
    get_flow,
    get_gefs_reforecast,
    get_gridded_swe,
    get_groundwater,
    get_hydro_forcing,
    get_nwm_prior,
    get_swe,
    get_upstream,
    hydro_state,
)


# ==========================================================================
# Phase 6: Real-forecast 2018+ reach, dead-channel pruning, 19-river roster
# ==========================================================================

NEW_CORE_RIVERS = [
    ('poudre', 'DWR:CLAFTCCO', 'FTDC2'),
    ('yampa', 'USGS:09260050', 'YDLC2'),
    ('animas', 'USGS:09361500', 'DRGC2'),
    ('green-warren', 'USGS:09188500', 'WBRW4'),
    ('green-greendale', 'USGS:09234500', 'GRZU1'),
    ('green-jensen', 'USGS:09261000', 'JESU1'),
    ('green-river-ut', 'USGS:09315000', 'GRVU1'),
    ('cisco', 'USGS:09180500', 'CLRU1'),
    ('snake-alpine', 'USGS:13022500', 'ALPW4'),
    ('north-platte', 'USGS:06627000', 'SRAW4'),
    ('san-juan', 'USGS:09379500', 'BFFU1'),
]


@pytest.mark.parametrize('alias,site_id,lid', NEW_CORE_RIVERS)
def test_new_co_wy_ut_rivers_fully_registered_and_cataloged(alias, site_id, lid):
    reg = get_upstream.load_registry()
    zones = basin_zones.load_zones()
    attrs = bsa.load_station_attributes()

    sid_a, cfg_a = get_upstream.resolve_site(alias, reg)
    sid_l, _ = get_upstream.resolve_site(lid, reg)
    assert sid_a == site_id
    assert sid_l == site_id
    assert cfg_a['nws_lid'] == lid
    assert site_id in get_nwm_prior.KNOWN_REACH_IDS
    assert site_id in ml_inference.FALLBACK_COORDS
    assert site_id in zones and zones[site_id]['contributing_area_km2'] > 0
    assert site_id in attrs and attrs[site_id]['area_km2'] > 0
    assert all(f in attrs[site_id]['features'] for f in bsa.STATIC_FEATURE_NAMES)


def test_open_meteo_historical_forecast_parser_builds_lead_days():
    times = [f'2019-06-0{d}T{h:02d}:00' for d in (1, 2, 3) for h in range(24)]
    payload = {
        'hourly': {
            'time': times,
            'temperature_2m': [10.0 if h < 12 else 22.0 for _ in range(3) for h in range(24)],
            'precipitation': [0.5 if h == 14 else 0.0 for _ in range(3) for h in range(24)],
            'shortwave_radiation': [400.0 for _ in range(72)],
        }
    }
    df = get_gefs_reforecast.parse_open_meteo_historical_forecast('USGS:TEST', payload, leads=(1, 2))
    assert not df.empty
    assert set(df['lead_day']) == {1, 2}
    # For valid_date 2019-06-03, lead_day 1 -> issue 2019-06-02
    row = df[(df['issue_date'] == '2019-06-02') & (df['lead_day'] == 1)].iloc[0]
    assert row['fc_TMIN'] == pytest.approx(100.0)
    assert row['fc_TMAX'] == pytest.approx(220.0)
    assert row['fc_precipitation'] == pytest.approx(0.5)
    assert row['fc_srad'] == pytest.approx(400.0 * 24 * 0.0036, rel=1e-3)


def test_prune_dead_features_drops_constant_zero_and_disabled_groups():
    scalers = {
        'Min Flow': {'mean': 5.0, 'scale': 1.2, 'transform': 'log1p'},
        'Max Flow': {'mean': 5.2, 'scale': 1.2, 'transform': 'log1p'},
        'TMIN': {'mean': 20.0, 'scale': 80.0, 'transform': 'identity'},
        'TMAX': {'mean': 150.0, 'scale': 90.0, 'transform': 'identity'},
        'precipitation': {'mean': 0.5, 'scale': 1.1, 'transform': 'log1p'},
        'soil_moisture': {'mean': 0.0, 'scale': 1.0, 'transform': 'identity'},
        'reservoir_storage': {'mean': 0.0, 'scale': 1.0, 'transform': 'identity'},
        'reservoir_release': {'mean': 0.0, 'scale': 1.0, 'transform': 'identity'},
        'prior_flow': {'mean': 0.0, 'scale': 1.0, 'transform': 'log1p'},
        'gw_storage_index': {'mean': 0.0, 'scale': 1.0, 'transform': 'identity'},
    }
    enc, dec, dropped = windowing.prune_dead_features(
        windowing.ENCODER_FEATURES,
        windowing.DECODER_FEATURES,
        scalers=scalers,
        disabled_sources=['SMAP', 'RESERVOIR'],
        real_forecast_training=False,
    )
    for col in ('soil_moisture', 'sm_observed', 'reservoir_storage', 'reservoir_release',
                'reservoir_observed', 'prior_flow', 'prior_observed', 'gw_storage_index', 'gw_observed'):
        assert col not in enc
        assert col in dropped
    for col in ('prior_flow', 'prior_known', 'prior_change', 'forcing_is_forecast',
                'ens_spread_known', *windowing.ENSEMBLE_SPREAD_FEATURES):
        assert col not in dec
        assert col in dropped
    # Protected core columns are never dropped
    for col in ('Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'precipitation', 'doy_sin', 'doy_cos'):
        assert col in enc


# ==========================================================================
# Phase 7: Hydrogeology, Saturation, Soil Physics, Wildfire & Groundwater
# ==========================================================================

def test_saxton_rawls_soil_hydraulics_and_effective_saturation():
    sandy = bsa.compute_soil_hydraulics(sand_pct=75.0, clay_pct=8.0, om_pct=1.5)
    clayey = bsa.compute_soil_hydraulics(sand_pct=15.0, clay_pct=48.0, om_pct=2.0)

    assert 0.03 <= sandy['theta_wp'] < sandy['theta_fc'] < sandy['theta_sat'] <= 0.65
    assert 0.03 <= clayey['theta_wp'] < clayey['theta_fc'] < clayey['theta_sat'] <= 0.65
    # Clay retains far more bound water at wilting point and field capacity than sand.
    assert clayey['theta_wp'] > sandy['theta_wp']
    assert clayey['theta_fc'] > sandy['theta_fc']
    assert sandy['awc'] > 0.0 and clayey['awc'] > 0.0

    assert bsa.effective_saturation(sandy['theta_wp'], sandy['theta_wp'], sandy['theta_sat']) == pytest.approx(0.0)
    assert bsa.effective_saturation(sandy['theta_sat'], sandy['theta_wp'], sandy['theta_sat']) == pytest.approx(1.0)
    assert bsa.saturation_deficit_mm(sandy['theta_fc'], sandy['theta_sat'], depth_mm=1000.0) > 0.0


def test_eckhardt_baseflow_recession_water_balance_and_wildfire_recovery():
    # Synthetic hydrograph: baseflow 100 cfs, sharp storm peak 900 cfs, exponential recession.
    q = np.full(80, 100.0)
    q[20] = 900.0
    q[21:60] = 100.0 + 800.0 * np.exp(-0.18 * np.arange(1, 40))

    bf, qf = hydro_state.eckhardt_baseflow(q, alpha=0.98, bfi_max=0.65)
    assert np.all(bf >= 0.0)
    assert np.all(bf <= q + 1e-9)
    assert np.all((qf >= 0.0) & (qf <= 1.0))
    # Storm peak has high quickflow fraction; late recession returns mostly to baseflow.
    assert qf[20] > 0.75
    assert qf[55] < qf[20]

    rec7, rec30 = hydro_state.recession_slopes(q)
    # Day 30 (vs day 23) and day 50 (vs day 20) are strictly on the receding limb.
    assert rec7[30] < 0.0
    assert rec30[50] < 0.0

    # Water balance positive when P > PET, negative when PET > P.
    wb_wet = hydro_state.rolling_water_balance(np.full(100, 5.0), np.full(100, 2.0), window=90)
    wb_dry = hydro_state.rolling_water_balance(np.full(100, 0.5), np.full(100, 5.0), window=90)
    assert wb_wet[-1] == pytest.approx(270.0)
    assert wb_dry[-1] < -300.0

    # Dynamic post-wildfire recovery for Cache la Poudre:
    # 2012 High Park Fire decayed by 2019, then massive jump after 2020 Cameron Peak Fire.
    dates = pd.DatetimeIndex(['1985-01-01', '2019-07-01', '2020-11-01', '2024-11-01'])
    bsi = hydro_state.burn_severity_index(dates, 'DWR:CLAFTCCO')
    assert bsi[0] == pytest.approx(0.0)       # before major recorded fires
    assert bsi[1] < 0.03                      # 2012 High Park Fire largely recovered by 2019
    assert bsi[2] > 0.15                      # ~20% of Poudre basin burned in 2020 Cameron Peak
    assert 0.02 < bsi[3] < bsi[2] * 0.5       # exponential recovery after 4 years


def test_checked_in_wildfire_burns_covers_major_western_fires():
    burns = hydro_state.load_wildfire_burns()
    assert len(burns) >= 50
    for sid in ('DWR:CLAFTCCO', 'USGS:09361500', 'USGS:06627000', 'USGS:09070500'):
        assert sid in burns and len(burns[sid]) >= 1


def test_physics_effective_abstraction_texture_frozen_and_burn():
    dry_sand = get_basin_precip.effective_abstraction_mm(0.12, theta_wp=0.06, theta_sat=0.44)
    wet_sand = get_basin_precip.effective_abstraction_mm(0.38, theta_wp=0.06, theta_sat=0.44)
    frozen = get_basin_precip.effective_abstraction_mm(0.20, theta_wp=0.06, theta_sat=0.44, soil_frozen_frac=1.0)
    burned = get_basin_precip.effective_abstraction_mm(0.20, theta_wp=0.06, theta_sat=0.44, burn_severity=0.35)
    unburned = get_basin_precip.effective_abstraction_mm(0.20, theta_wp=0.06, theta_sat=0.44, burn_severity=0.0)

    assert wet_sand < dry_sand
    assert frozen < unburned
    assert burned < unburned
    # Backward-compatible 1-arg call unchanged
    assert get_basin_precip.effective_abstraction_mm(None) == pytest.approx(get_basin_precip.ABSTRACTION_MM_PER_DAY)


def test_hydro_forcing_deep_soil_frozen_ground_and_multicoord_aggregation():
    times = [f'2025-01-15T{h:02d}:00' for h in range(24)]
    payload_cold = {
        'hourly': {
            'time': times,
            'precipitation': [0.0] * 24,
            'soil_moisture_0_to_7cm': [0.22] * 24,
            'soil_moisture_7_to_28cm': [0.24] * 24,
            'soil_moisture_28_to_100cm': [0.26] * 24,
            'soil_moisture_100_to_255cm': [0.31] * 24,
            'soil_temperature_0_to_7cm': [-2.5] * 24,
            'soil_temperature_7_to_28cm': [-1.0] * 24,
        }
    }
    hf = get_hydro_forcing._parse_era5_payload(payload_cold)
    daily = get_hydro_forcing.summarize_hourly_frame(hf)
    assert daily.loc[0, 'sm_deep'] == pytest.approx(0.31)
    # Depth-weighted 0-28 cm topsoil temperature: (7 * -2.5 + 21 * -1.0) / 28 = -1.375 deg C
    assert daily.loc[0, 'soil_temp_surf'] == pytest.approx(-1.375)
    assert daily.loc[0, 'soil_frozen_frac'] == pytest.approx(1.0)


def test_seasonal_snow_density_sturm_curve():
    dates = pd.DatetimeIndex(['2024-11-01', '2025-02-01', '2025-05-15'])
    dens = get_gridded_swe.seasonal_snow_density(dates)
    assert 160.0 <= dens.iloc[0] <= 190.0
    assert 220.0 <= dens.iloc[1] <= 280.0
    assert 350.0 <= dens.iloc[2] <= 425.0
    assert dens.iloc[0] < dens.iloc[1] < dens.iloc[2]

    times = [f'2025-05-15T{h:02d}:00' for h in range(24)]
    payload = {'hourly': {'time': times, 'snow_depth': [1.0] * 24}}
    s_const = get_gridded_swe._parse_hourly_swe_block(payload, use_seasonal_density=False)
    s_seas = get_gridded_swe._parse_hourly_swe_block(payload, use_seasonal_density=True)
    assert s_const.iloc[0] == pytest.approx(250.0)
    assert s_seas.iloc[0] > 350.0


def test_get_basin_swe_aggregates_headwater_hucs(monkeypatch):
    zones = {
        'USGS:TEST': {
            'zones': {'local': {'area_km2': 100.0}, 'mid': {'area_km2': 200.0}, 'far': {'area_km2': 300.0}},
            'points': [
                {'lat': 40.1, 'lon': -106.1, 'zone': 'far'},
                {'lat': 39.9, 'lon': -106.3, 'zone': 'mid'},
                {'lat': 39.5, 'lon': -107.0, 'zone': 'local'},
            ],
        }
    }
    huc_by_lat = {40.1: '14010001', 39.9: '14010002', 39.5: '14010005', 39.4: '14010005'}
    snotel_by_huc = {'14010001': ['101:CO:SNTL'], '14010002': ['102:CO:SNTL'], '14010005': []}
    seen = {}

    monkeypatch.setattr(get_swe, 'get_huc_id', lambda lat, lon, level=8: huc_by_lat.get(round(lat, 1)))
    monkeypatch.setattr(get_swe, 'get_snotel_station_triplets', lambda h: snotel_by_huc.get(h, []))

    def fake_ts(triplets, s, e):
        seen['triplets'] = list(triplets)
        return pd.DataFrame({'Date': ['2025-04-01'], 'SWE': [18.5]})

    monkeypatch.setattr(get_swe, 'get_swe_timeseries', fake_ts)
    df = get_swe.get_basin_swe('USGS:TEST', 39.4, -107.1, datetime(2025, 4, 1), datetime(2025, 4, 1), zones=zones)
    assert seen['triplets'] == ['101:CO:SNTL', '102:CO:SNTL']
    assert df.loc[0, 'SWE'] == pytest.approx(18.5)


def test_get_groundwater_parses_rdb_and_inverts_depth_to_anomaly():
    # 12 days of steadily rising water table (depth decreases from 31 ft -> 20 ft)
    lines = [
        "# USGS GW",
        "agency_cd\tsite_no\tdatetime\t12345_72019_00003\t12345_72019_00003_cd",
        "5s\t15s\t20d\t14n\t10s",
    ]
    for d in range(1, 13):
        lines.append(f"USGS\t400000105000001\t2024-01-{d:02d}\t{32.0 - d:.1f}\tA")
    parsed = get_groundwater.parse_gw_dv_rdb('\n'.join(lines))
    assert len(parsed) == 12
    df = get_groundwater.standardize_well_anomalies(parsed)
    assert list(df.columns) == ['Date', 'gw_storage_index']
    # Shallower water table (20 ft vs 31 ft) -> HIGHER groundwater storage -> positive index!
    assert df.iloc[0]['gw_storage_index'] < 0.0
    assert df.iloc[-1]['gw_storage_index'] > 0.0


def test_combine_and_normalize_attach_phase7_state_and_specific_baseflow():
    dates = pd.date_range('2024-04-01', periods=45, freq='D')
    noaa = pd.DataFrame({'Date': dates, 'TMIN': 20.0, 'TMAX': 140.0, 'precipitation': 2.0})
    flow = pd.DataFrame({'Date': dates, 'Min Flow': 200.0 + np.arange(45) * 5.0,
                         'Max Flow': 250.0 + np.arange(45) * 6.0})
    hydro = pd.DataFrame({
        'Date': dates,
        'precip_max1h': 1.0, 'precip_max3h': 2.0, 'precip_wet_hours': 3.0,
        'sm_surface': 0.25, 'sm_rootzone': 0.28,
        'sm_deep': 0.32, 'soil_temp_surf': 4.0, 'soil_frozen_frac': 0.0,
    })
    gw = pd.DataFrame({'Date': dates, 'gw_storage_index': np.linspace(-0.5, 0.8, 45)})

    merged = combine_data.merge_dataframes(
        noaa, flow, 'DWR:CLAFTCCO', datetime(2024, 4, 1), datetime(2024, 5, 15),
        hydro_data=hydro, gw_data=gw, huc8='10190007',
    )
    for col in (*windowing.DEEP_SOIL_FEATURES, 'deep_soil_observed',
                *windowing.HYDRO_STATE_FEATURES, 'gw_storage_index', 'gw_observed'):
        assert col in merged.columns
    assert (merged['deep_soil_observed'] == 1).all()
    assert (merged['gw_observed'] == 1).all()
    assert (merged['burn_severity_index'] > 0.0).all()

    # Specific discharge converts baseflow_q alongside Min/Max Flow
    assert 'baseflow_q' in normalize_data.SPECIFIC_DISCHARGE_COLUMNS
    norm = normalize_data.normalize_data(merged, station_areas_km2={'DWR:CLAFTCCO': 2720.0})
    assert norm is not None
    assert np.isfinite(norm[windowing.HYDRO_STATE_FEATURES].to_numpy()).all()


# ==========================================================================
# Phase 8: Fast USGS DV, 150-River Curation, Dual-Clock & Losses
# ==========================================================================

def test_get_flow_dv_minmax_mean_parser_and_multiyear_fast_path():
    rdb = (
        "# USGS DV\n"
        "agency_cd\tsite_no\tdatetime\t1_00060_00001\t1_00060_00001_cd\t"
        "2_00060_00002\t2_00060_00002_cd\t3_00060_00003\t3_00060_00003_cd\n"
        "5s\t15s\t20d\t14n\t10s\t14n\t10s\t14n\t10s\n"
        "USGS\t09261000\t2023-06-01\t5200\tA\t4800\tA\t5000\tA\n"
        "USGS\t09261000\t2023-06-02\t\t\t\t\t4600\tA\n"
        "USGS\t09261000\t2023-06-03\tIce\tA\tIce\tA\t-999999\tA\n"
    )
    rows = get_flow._parse_rdb_dv_minmax_mean(rdb)
    assert rows == [('2023-06-01', 4800.0, 5200.0), ('2023-06-02', 4600.0, 4600.0)]

    with requests_mock.Mocker() as m:
        m.get(get_flow.USGS_DV_URL, text=rdb)
        m.get(get_flow.USGS_IV_URL, text="# no iv needed\n")
        df = get_flow.get_daily_flow_data('09261000', datetime(2022, 1, 1), datetime(2023, 6, 2))
        assert len(df) == 2
        assert df.loc[0, 'Min Flow'] == 4800.0 and df.loc[0, 'Max Flow'] == 5200.0
        assert any('/nwis/dv/' in r.url for r in m.request_history)
        assert not any('/nwis/iv/' in r.url for r in m.request_history)


def test_curate_regional_sites_150k_cap_pinned_and_checked_in_catalog():
    cands = [
        {'site_id': 'USGS:09315000', 'state': 'UT', 'name': 'Green River at Green River, UT',
         'huc8': '14060008', 'area_km2': 116000.0, 'begin_date': '1995-01-01',
         'end_date': '2026-10-01', 'count_nu': 11500},
        {'site_id': 'USGS:09306500', 'state': 'UT', 'name': 'White River near Watson, UT',
         'huc8': '14050007', 'area_km2': 10400.0, 'begin_date': '2005-01-01',
         'end_date': '2026-10-01', 'count_nu': 7800},
    ]
    sel = crs.filter_candidates(
        cands, as_of=pd.Timestamp('2026-10-15'),
        pinned_site_ids=['USGS:09306500'], state_quotas={'UT': 2},
    )
    assert [r['site_id'] for r in sel] == ['USGS:09306500', 'USGS:09315000']

    # Verify checked-in curated perennial regional catalog & station_attributes coverage
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    reg_sites = bsa._read_site_list(os.path.join(repo_root, '.github', 'site_ids_regional.txt'))
    attrs = bsa.load_station_attributes()
    assert len(reg_sites) == 192
    for removed in ('USGS:06627000', 'USGS:11070500', 'USGS:11069500', 'USGS:08361000', 'USGS:11046000'):
        assert removed not in reg_sites
    for sid in reg_sites:
        assert sid in attrs, f"Missing station_attributes for regional site {sid}"
        assert attrs[sid]['area_km2'] > 0
        assert len(attrs[sid]['features']) == len(bsa.STATIC_FEATURE_NAMES)


def test_dual_clock_seasonal_blocks_strictly_causal_and_stacks():
    dates = pd.date_range('2020-01-01', periods=450, freq='D')
    df = pd.DataFrame({
        'Date': dates,
        'site_id': 'USGS:TEST',
        'station_idx': 1,
        'basin_idx': 1,
        'Min Flow': np.linspace(0.0, 4.5, 450),
        'Max Flow': np.linspace(0.1, 4.6, 450),
        'TMIN': 0.0, 'TMAX': 1.0, 'precipitation': 0.0,
        'SWE': np.sin(np.linspace(0, 4 * np.pi, 450)),
        'soil_moisture': 0.0, 'sm_observed': 0,
        'drought_index': 0.0,
        'reservoir_storage': 0.0, 'reservoir_release': 0.0, 'reservoir_observed': 0,
        'upstream_flow': 0.0, 'upstream_observed': 0,
        **{c: 0.0 for c in windowing.BASIN_PRECIP_FEATURES},
        'basin_precip_observed': 0,
        'doy_sin': 0.0, 'doy_cos': 1.0,
    })
    samples = windowing.build_windows(
        df, encoder_days=60, decoder_days=14,
        seasonal_features=windowing.SEASONAL_FEATURES,
    )
    assert len(samples) > 300
    assert samples[0].seasonal_X.shape == (windowing.SEASONAL_STEPS, len(windowing.SEASONAL_FEATURES))

    # Strict causality: corrupting future days (> anchor_idx) must NOT alter sample k's seasonal_X
    df_mut = df.copy()
    anchor_idx = 300 + 60 - 1
    df_mut.loc[anchor_idx + 1:, 'Min Flow'] = 9999.0
    samples_mut = windowing.build_windows(
        df_mut, encoder_days=60, decoder_days=14,
        seasonal_features=windowing.SEASONAL_FEATURES,
    )
    np.testing.assert_allclose(samples[300].seasonal_X, samples_mut[300].seasonal_X)

    stacked_x, _ = windowing.stack(samples[:8])
    assert 'seasonal_input' in stacked_x
    assert stacked_x['seasonal_input'].shape == (8, windowing.SEASONAL_STEPS, len(windowing.SEASONAL_FEATURES))


def test_phase8_model_dual_clock_forget_bias_losses_and_roundtrip(tmp_path):
    tf = pytest.importorskip('tensorflow')
    import model as model_mod

    # 1. ForgetGateBiasInitializer sets [units:2*units] to forget_bias=3.0
    init = model_mod.ForgetGateBiasInitializer(3.0)
    b = init((32,), dtype=tf.float32).numpy()
    np.testing.assert_array_equal(b[:8], np.zeros(8))
    np.testing.assert_array_equal(b[8:16], np.full(8, 3.0))
    np.testing.assert_array_equal(b[16:], np.zeros(16))

    # 2. AsymmetricHuberLoss penalizes flood underprediction > overprediction
    aloss = model_mod.AsymmetricHuberLoss(delta=0.05, underpredict_weight=2.0)
    l_under = float(aloss(tf.constant([[[1.0, 1.0]]]), tf.constant([[[0.5, 0.5]]])).numpy())
    l_over = float(aloss(tf.constant([[[0.5, 0.5]]]), tf.constant([[[1.0, 1.0]]])).numpy())
    assert l_under == pytest.approx(2.0 * l_over, rel=1e-5)

    # 3. BasinNormalizedNSELoss returns finite positive scalar
    nseloss = model_mod.BasinNormalizedNSELoss(eps=0.1)
    y_t = tf.constant(np.linspace(0.0, 2.0, 28).reshape(2, 7, 2), dtype=tf.float32)
    y_p = y_t + 0.1
    assert float(nseloss(y_t, y_p).numpy()) > 0.0

    # 4. Build, fit, save, reload 7-input Dual-Clock + static + QuantileBand model
    n_static = len(bsa.STATIC_FEATURE_NAMES)
    n_seas = len(windowing.SEASONAL_FEATURES)
    net = model_mod.build_encoder_decoder(
        num_stations=3, num_basins=2,
        encoder_features=len(windowing.ENCODER_FEATURES),
        decoder_features=len(windowing.DECODER_FEATURES),
        target_features=2, encoder_days=60, decoder_days=14,
        lstm_units=8, seasonal_steps=36, seasonal_features=n_seas, seasonal_units=8,
        static_features=n_static, forget_gate_bias=3.0,
        loss_type='asymmetric_huber', quantiles=model_mod.DEFAULT_QUANTILES,
        upstream_change_index=windowing.DECODER_FEATURES.index('upstream_change'),
    )
    assert model_mod.has_static_input(net) and model_mod.has_seasonal_input(net) and model_mod.has_band(net)
    rng = np.random.default_rng(7)
    x = {
        'encoder_input': rng.standard_normal((4, 60, len(windowing.ENCODER_FEATURES))).astype('float32'),
        'decoder_input': rng.standard_normal((4, 14, len(windowing.DECODER_FEATURES))).astype('float32'),
        'persistence_input': rng.standard_normal((4, 2)).astype('float32'),
        'station_input': np.array([1, 2, 1, 0], dtype='int32'),
        'basin_input': np.array([1, 1, 2, 0], dtype='int32'),
        'static_input': rng.standard_normal((4, n_static)).astype('float32'),
        'seasonal_input': rng.standard_normal((4, 36, n_seas)).astype('float32'),
    }
    y = rng.standard_normal((4, 14, 2)).astype('float32')
    yt, _ = model_mod.fit_targets(net, y)
    net.fit(x, yt, epochs=1, batch_size=2, verbose=0)
    pred1 = net.predict(x, verbose=0)

    h5 = str(tmp_path / 'dual_clock.h5')
    net.save(h5)
    reloaded = tf.keras.models.load_model(h5, custom_objects=model_mod.CUSTOM_OBJECTS)
    pred2 = reloaded.predict(x, verbose=0)
    np.testing.assert_allclose(pred1[model_mod.POINT_OUTPUT], pred2[model_mod.POINT_OUTPUT], atol=1e-5)


def test_dual_clock_inference_and_feature_feed_roundtrip(monkeypatch):
    tf = pytest.importorskip('tensorflow')
    import model as model_mod

    today = pd.Timestamp('2026-11-02')
    days = pd.date_range(today - pd.Timedelta(days=400), today)
    rng = np.random.default_rng(42)
    flow = pd.DataFrame({'Date': days, 'Min Flow': 250 + rng.random(len(days)) * 40,
                         'Max Flow': 310 + rng.random(len(days)) * 40})
    fetched = {
        'noaa_data': pd.DataFrame({'Date': days, 'TMIN': 0.0, 'TMAX': 120.0, 'precipitation': 1.0}),
        'swe_data': pd.DataFrame({'Date': days, 'SWE': 5.0}),
        'sm_data': pd.DataFrame(columns=['Date', 'soil_moisture']),
        'drought_data': pd.DataFrame(columns=['Date', 'drought_index']),
        'reservoir_data': pd.DataFrame(columns=['Date', 'reservoir_storage', 'reservoir_release']),
        'huc8': '10190007',
        'upstream_data': pd.DataFrame(columns=['Date', 'upstream_flow']),
        'upstream_known_days': 0,
        'basin_precip_data': pd.DataFrame(columns=['Date', *get_basin_precip.FEATURE_COLUMNS]),
        'gw_data': pd.DataFrame({'Date': days, 'gw_storage_index': 0.2}),
    }
    monkeypatch.setattr(ml_inference, '_coords', lambda s: {'lat': 40.66, 'lon': -105.22})
    monkeypatch.setattr(ml_inference, '_flow', lambda s, a, b, **k: flow)
    monkeypatch.setattr(combine_data, 'fetch_and_process_data', lambda *a, **k: fetched)
    wx_days = pd.date_range(today, today + pd.Timedelta(days=14), name='Date')
    monkeypatch.setattr(ml_inference, 'forecast_weather', lambda lat, lon, tz: pd.DataFrame(
        {'TMIN': 10.0, 'TMAX': 110.0, 'precipitation': 0.5}, index=wx_days))
    z_days = pd.date_range(today - pd.Timedelta(days=60), today + pd.Timedelta(days=14), name='Date')
    zd = pd.DataFrame({c: 0.0 for c in get_basin_precip.FEATURE_COLUMNS}, index=z_days)
    zd['basin_precip_observed'] = 0
    monkeypatch.setattr(get_basin_precip, 'inference_daily', lambda *a, **k: zd)

    enc_feats = ['Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'precipitation', 'SWE',
                 'baseflow_q', 'gw_storage_index', 'gw_observed', 'doy_sin', 'doy_cos']
    dec_feats = ['TMIN', 'TMAX', 'precipitation', 'lead_day_norm', 'doy_sin', 'doy_cos']
    seas_feats = ['Min Flow', 'Max Flow', 'SWE', 'baseflow_q']
    static_feats = list(bsa.STATIC_FEATURE_NAMES)
    scalers = {c: {'mean': 1.0, 'scale': 2.0, 'transform': 'log1p' if c in ('Min Flow', 'Max Flow', 'precipitation', 'baseflow_q') else 'identity'}
               for c in ('Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'precipitation', 'SWE', 'baseflow_q', 'gw_storage_index')}
    net = model_mod.build_encoder_decoder(
        num_stations=2, num_basins=2,
        encoder_features=len(enc_feats), decoder_features=len(dec_feats),
        target_features=2, encoder_days=60, decoder_days=14,
        lstm_units=8, static_features=len(static_feats),
        seasonal_steps=36, seasonal_features=len(seas_feats), seasonal_units=8,
        station_dropout=0.0, dropout=0.0,
    )
    attrs = bsa.load_station_attributes()
    art = {
        'model': net,
        'scalers': scalers,
        'station_index': {'DWR:CLAFTCCO': 1},
        'basin_index': {'10190007': 1},
        'station_attributes': attrs,
        'registry': get_upstream.load_registry(),
        'version': 'test-phase8',
        'training_config': {
            'encoder_days': 60, 'decoder_days': 14,
            'encoder_features': enc_feats, 'decoder_features': dec_feats,
            'target_features': ['Min Flow', 'Max Flow'],
            'static_features': static_feats,
            'static_scalers': bsa.fit_static_scalers(attrs, ['DWR:CLAFTCCO'], static_feats),
            'seasonal_features': seas_feats, 'seasonal_steps': 36, 'seasonal_block_days': 10,
            'flow_units': 'mm_day',
            'station_areas_km2': {'DWR:CLAFTCCO': 2720.0},
            'num_stations': 2, 'num_basins': 2,
            'disabled_sources': ['SMAP', 'DROUGHT', 'RESERVOIR', 'UPSTREAM', 'BASIN_PRECIP',
                                 'ENERGY', 'HYDRO_FORCING', 'GRIDDED_SWE', 'PRIOR'],
        },
    }
    prep = ml_inference.prepare_inputs('DWR:CLAFTCCO', art, today=today)
    assert prep['inputs']['seasonal_input'].shape == (1, 36, len(seas_feats))
    assert prep['inputs']['static_input'].shape == (1, len(static_feats))

    payload = feature_feed.build_station_feed('DWR:CLAFTCCO', art, prepared=prep)
    feature_feed.verify_feed_payload(payload, training_config=art['training_config'])
    df_direct = ml_inference.predict(art, prep)
    df_feed = ml_inference.predict_from_feed(art, payload)
    np.testing.assert_allclose(df_direct['max_cfs'].to_numpy(), df_feed['max_cfs'].to_numpy(), rtol=1e-4)


def test_train_compute_config_batch_sizing_and_tf_dataset(monkeypatch):
    pytest.importorskip('tensorflow')
    import train

    monkeypatch.delenv('OPENFLOW_BATCH_SIZE', raising=False)
    assert train.effective_batch_size(has_gpu=False) == 64
    assert train.effective_batch_size(has_gpu=True) == 256

    monkeypatch.setenv('OPENFLOW_BATCH_SIZE', 'auto')
    assert train.effective_batch_size(has_gpu=False) == 64
    assert train.effective_batch_size(has_gpu=True) == 256

    monkeypatch.setenv('OPENFLOW_BATCH_SIZE', '512')
    assert train.effective_batch_size(has_gpu=False) == 512
    assert train.effective_batch_size(has_gpu=True) == 512

    monkeypatch.setenv('OPENFLOW_USE_GPU', '0')
    monkeypatch.setenv('OPENFLOW_BATCH_SIZE', 'auto')
    info = train.configure_compute()
    assert info['device'] == 'cpu'
    assert info['batch_size'] == 64
    assert info['gpus'] == []

    x = {'encoder_input': np.zeros((10, 4, 2), dtype='float32')}
    y = np.zeros((10, 2, 2), dtype='float32')
    w = np.ones((10, 2), dtype='float32')
    ds = train._make_fit_dataset(x, y, w, batch_size=4, shuffle=True, seed=7)
    batches = list(ds)
    assert len(batches) == 3
    assert batches[0][0]['encoder_input'].shape == (4, 4, 2)


def test_workflows_preserve_4h_cpu_limit_and_support_rtx6000_runner():
    yaml = pytest.importorskip('yaml')
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    workflows_dir = os.path.join(repo_root, '.github', 'workflows')
    for fname in ('ml_training.yml', 'crossval.yml', 'sync_dataset.yml'):
        path = os.path.join(workflows_dir, fname)
        with open(path) as f:
            doc = yaml.safe_load(f)
        on_cfg = doc.get(True) or doc.get('on')
        inputs = on_cfg['workflow_dispatch']['inputs']
        # GitHub Actions enforces <= 25 workflow_dispatch inputs per workflow.
        assert len(inputs) <= 25, f"{fname} has {len(inputs)} workflow_dispatch inputs (>25)"
        assert inputs['profile']['default'] == 'active_config'
        assert {'active_config', 'github_cpu', 'rtx6000_core', 'rtx6000_regional'} <= set(inputs['profile']['options'])
        assert 'resolve-config' in doc['jobs']
        main_job_name = [k for k in doc['jobs'] if k != 'resolve-config'][0]
        job = doc['jobs'][main_job_name]
        assert job['needs'] == 'resolve-config'
        assert int(job['timeout-minutes']) <= 240
        assert 'needs.resolve-config.outputs.runs_on_json' in str(job['runs-on'])
        if fname == 'ml_training.yml':
            export_steps = [s for s in job['steps'] if 'Export mobile artifacts' in s.get('name', '')]
            assert export_steps and export_steps[0]['env'].get('CUDA_VISIBLE_DEVICES') == ''


def test_openflow_config_one_line_profile_switch_and_cpu_budget(tmp_path, monkeypatch):
    import config as openflow_config
    from data import get_hydro_forcing

    cfg = openflow_config.load_config()
    assert cfg['active_profile'] == 'github_cpu'

    cpu = openflow_config.resolve_profile('github_cpu')
    assert cpu['runner'] == 'ubuntu-latest'
    assert cpu['runs_on_json'] == '["ubuntu-latest"]'
    assert cpu['site_ids_file'] == '.github/site_ids_cpu.txt'
    assert cpu['training_years'] == 15
    assert cpu['hydro_multicoord'] is False
    assert cpu['reforecast_start'] == '2024-01-01'

    # Verify github_cpu roster stays strictly within the 4-hour river-year cap
    # and still includes Poudre, Yampa, Green (Jensen), and Snake (Alpine).
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(repo_root, cpu['site_ids_file'])) as f:
        cpu_sites = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith('#')]
    assert len(cpu_sites) == 12
    assert cpu_sites.count('DWR:CLAFTCCO') == 1
    assert cpu_sites.count('USGS:09261000') == 1
    assert cpu_sites.count('USGS:09260050') == 1
    assert cpu_sites.count('USGS:13022500') == 1
    assert len(cpu_sites) * cpu['training_years'] <= 200

    # One-line switch to rtx6000_core / rtx6000_regional flips runner, sites, years, and Dual-Clock.
    gpu_core = openflow_config.resolve_profile('rtx6000_core')
    assert gpu_core['runner'] == 'self-hosted-gpu'
    assert gpu_core['runs_on_json'] == '["self-hosted", "linux", "gpu"]'
    assert gpu_core['site_ids_file'] == '.github/site_ids.txt'
    assert gpu_core['training_years'] == 25
    assert gpu_core['use_seasonal_encoder'] is True
    assert gpu_core['hydro_multicoord'] is True

    gpu_reg = openflow_config.resolve_profile('rtx6000_regional')
    assert gpu_reg['site_ids_file'] == '.github/site_ids_regional.txt'
    assert gpu_reg['lstm_units'] == 256
    assert gpu_reg['batch_size'] == 512

    # Blank / profile_default overrides leave profile values untouched; explicit overrides win.
    overridden = openflow_config.resolve_profile(
        'active_config',
        overrides={'runner': 'profile_default', 'lstm_units': '', 'training_years': '10'},
    )
    assert overridden['profile'] == 'github_cpu'
    assert overridden['runner'] == 'ubuntu-latest'
    assert overridden['lstm_units'] == 64
    assert overridden['training_years'] == 10

    # CLI --github-output writes valid key=value lines.
    gh_out = tmp_path / 'gh_out.txt'
    assert openflow_config.main(['--profile', 'rtx6000_core', '--github-output', str(gh_out)]) == 0
    out_text = gh_out.read_text()
    assert 'profile=rtx6000_core\n' in out_text
    assert 'runs_on_json=["self-hosted", "linux", "gpu"]\n' in out_text

    # OPENFLOW_HYDRO_MULTICOORD=0 disables multi-coord expansion in get_hydro_forcing.
    seen = {}
    def _fake_era5(lat, lon, start_date, end_date, tz='America/Denver', extra_coords=None):
        seen['extra_coords'] = extra_coords
        return get_hydro_forcing._empty()
    monkeypatch.setattr(get_hydro_forcing, 'fetch_era5_daily', _fake_era5)
    monkeypatch.setenv('OPENFLOW_HYDRO_MULTICOORD', '0')
    get_hydro_forcing.get_hydro_forcing(40.66, -105.22, '2024-05-01', '2024-05-03', site_id='DWR:CLAFTCCO')
    assert seen['extra_coords'] is None
