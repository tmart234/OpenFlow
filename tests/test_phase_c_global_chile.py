"""
Phase C verification suite: Global-First Data Spine
(Pluggable GaugeProvider + Caravan/CAMELS-CL + DGA Chile + Global HydroATLAS
14-feature Static Catalog + Open-Meteo GloFAS v4 + Southern Hemisphere Solar
Alignment + Glacial Melt/SPEI + Causal Daily Operational Forecast Archiver).
"""

import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_ROOT = os.path.join(REPO_ROOT, 'openFlowML')
if ML_ROOT not in sys.path:
    sys.path.insert(0, ML_ROOT)


def _make_mock_caravan_dir(tmp_path):
    """Create a realistic mini Caravan directory with CAMELS-CL Futaleufu + US basin."""
    root = tmp_path / 'caravan'
    for sub, gid, lat, lon, area, elev, glacier, dor in (
        ('camelscl', 'camelscl_10704002', -43.1856, -71.8628, 4460.0, 1120.0, 4.8, 120.0),
        ('camels', 'camels_09070500', 39.6446, -107.0780, 11380.0, 2650.0, 0.2, 85.0),
    ):
        attr_dir = root / 'attributes' / sub
        ts_dir = root / 'timeseries' / 'csv' / sub
        attr_dir.mkdir(parents=True, exist_ok=True)
        ts_dir.mkdir(parents=True, exist_ok=True)

        pd.DataFrame([{
            'gauge_id': gid,
            'gauge_name': f'Test {gid}',
            'country': 'CL' if sub == 'camelscl' else 'US',
            'gauge_lat': lat,
            'gauge_lon': lon,
            'area': area,
        }]).to_csv(attr_dir / f'attributes_other_{sub}.csv', index=False)

        pd.DataFrame([{
            'gauge_id': gid,
            'ele_mt_sav': elev,
            'slp_dg_sav': 185.0,   # tenths of deg -> 18.5 deg
            'ari_ix_sav': 312.5,   # 100 * P/PET -> PET/P = 0.32
            'pre_mm_syr': 2450.0 if sub == 'camelscl' else 620.0,
            'tmp_dc_syr': 64.0 if sub == 'camelscl' else 42.0,
            'snd_pc_sav': 46.0,
            'cly_pc_sav': 18.0,
            'kar_pc_sse': 2.1,
            'for_pc_sse': 58.0,
            'gla_pc_sse': glacier,
            'dor_pc_pva': dor,     # tenths of % -> 12.0% / 8.5%
        }]).to_csv(attr_dir / f'attributes_hydroatlas_{sub}.csv', index=False)

        pd.DataFrame([{
            'gauge_id': gid,
            'frac_snow': 0.42 if sub == 'camelscl' else 0.65,
        }]).to_csv(attr_dir / f'attributes_caravan_{sub}.csv', index=False)

        dates = pd.date_range('2023-01-01', periods=120, freq='D')
        t_idx = np.arange(len(dates), dtype=float)
        # Austral summer peak in Jan for Chile; spring rise for US
        q_mm = 4.0 + 2.5 * np.cos(2 * np.pi * t_idx / 365.0)
        pd.DataFrame({
            'date': dates.strftime('%Y-%m-%d'),
            'streamflow': q_mm,
            'temperature_2m_min': 2.0 + 3.0 * np.cos(2 * np.pi * t_idx / 365.0),
            'temperature_2m_max': 14.0 + 4.0 * np.cos(2 * np.pi * t_idx / 365.0),
            'total_precipitation_sum': np.where(t_idx % 5 == 0, 12.0, 0.5),
            'surface_net_solar_radiation_mean': 180.0 + 40.0 * np.cos(2 * np.pi * t_idx / 365.0),
            'potential_evaporation_sum': 2.5,
            'snow_depth_water_equivalent_mean': np.maximum(0.0, 80.0 - 0.5 * t_idx),
            'volumetric_soil_water_layer_1': 0.28,
            'volumetric_soil_water_layer_2': 0.30,
            'volumetric_soil_water_layer_3': 0.32,
            'volumetric_soil_water_layer_4': 0.34,
            'soil_temperature_level_1': 6.0,
        }).to_csv(ts_dir / f'{gid}.csv', index=False)
    return root


def test_phase_c_gauge_providers_dga_chile_caravan_and_timezone(tmp_path, monkeypatch):
    from data import gauge_providers
    import combine_data

    # Offline timezone resolution across continents (never hardcodes America/Denver for Chile)
    assert gauge_providers.resolve_timezone(-43.1856, -71.8628) == 'America/Santiago'
    assert gauge_providers.resolve_timezone(-51.7, -72.5) == 'America/Punta_Arenas'
    assert gauge_providers.resolve_timezone(39.64, -107.07) == 'America/Denver'
    assert gauge_providers.resolve_timezone(46.8, 8.2) == 'Europe/Zurich'
    assert gauge_providers.resolve_timezone(-35.3, 149.1) == 'Australia/Sydney'

    assert gauge_providers.is_us_site('USGS:09070500') is True
    assert gauge_providers.is_us_site('DWR:CLAFTCCO') is True
    assert gauge_providers.is_us_site('DGA:10704002') is False
    assert gauge_providers.is_us_site('CARAVAN:camelscl_10704002') is False

    # Curated Chile flagship coords resolve offline
    fut_coords = gauge_providers.get_coordinates('DGA:10704002')
    assert fut_coords is not None
    assert fut_coords['lat'] == pytest.approx(-43.1856, abs=1e-3)
    assert fut_coords['lon'] == pytest.approx(-71.8628, abs=1e-3)

    # DGA JSON payload parser converts m3/s -> cfs cleanly
    dga_daily = gauge_providers.parse_dga_daily_payload({
        'data': [
            {'fecha': '2025-01-10', 'caudal': 100.0},
            {'fecha': '2025-01-11', 'caudal': 150.0},
            {'fecha': '2025-01-12', 'caudal': -99.0},  # invalid sentinel skipped
        ]
    })
    assert len(dga_daily) == 2
    assert dga_daily['Min Flow'].iloc[0] == pytest.approx(100.0 * gauge_providers.M3S_TO_CFS, rel=1e-4)
    assert dga_daily['Max Flow'].iloc[1] == pytest.approx(150.0 * gauge_providers.M3S_TO_CFS, rel=1e-4)

    dga_hourly = gauge_providers.parse_dga_hourly_payload([
        {'fecha_hora': '2025-01-10 12:00:00', 'caudal': 80.0},
        {'fecha_hora': '2025-01-10 13:00:00', 'caudal': 90.0},
    ])
    assert len(dga_hourly) == 2
    assert dga_hourly['flow_cfs'].iloc[0] == pytest.approx(80.0 * gauge_providers.M3S_TO_CFS, rel=1e-4)

    # USGS IV RDB hourly parser preserves timestamps + timezone offset
    rdb = (
        "# comment\n"
        "agency_cd\tsite_no\tdatetime\ttz_cd\t00060\n"
        "USGS\t09070500\t2024-06-01 10:00\tMDT\t1200\n"
        "USGS\t09070500\t2024-06-01 10:15\tMDT\t1220\n"
        "USGS\t09070500\t2024-06-01 11:00\tMDT\t-999999\n"
    )
    parsed_iv = gauge_providers.parse_usgs_iv_rdb_hourly(rdb)
    assert len(parsed_iv) == 2
    assert parsed_iv[0][0].endswith('-06:00')

    # Caravan zero-network ingestion for CAMELS-CL Futaleufu via combine_data.fetch_station_merged
    caravan_root = _make_mock_caravan_dir(tmp_path)
    monkeypatch.setenv('OPENFLOW_CARAVAN_DIR', str(caravan_root))
    cprov = gauge_providers.CaravanProvider(caravan_dir=str(caravan_root))
    basins = cprov.list_basins()
    assert 'CARAVAN:camelscl_10704002' in basins
    assert 'CARAVAN:camels_09070500' in basins

    merged_cl = combine_data.fetch_station_merged(
        'CARAVAN:camelscl_10704002',
        pd.Timestamp('2023-01-01'),
        pd.Timestamp('2023-04-30'),
    )
    assert len(merged_cl) == 120
    assert merged_cl['site_id'].iloc[0] == 'CARAVAN:camelscl_10704002'
    assert merged_cl['latitude'].iloc[0] == pytest.approx(-43.1856, abs=1e-3)
    for col in ('Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'baseflow_q', 'melt_potential_idx', 'sm_deep_anom'):
        assert col in merged_cl.columns
        assert np.isfinite(merged_cl[col].to_numpy(dtype=float)).all()


def test_phase_c_global_static_catalog_harmonization_and_sqlite_export(tmp_path):
    from data import global_catalog

    caravan_root = _make_mock_caravan_dir(tmp_path)
    catalog = global_catalog.build_global_catalog(
        caravan_dir=str(caravan_root),
        include_chile_flagships=True,
    )
    # Harmonizes US StreamCat + Curated Chile flagships + Caravan HydroATLAS
    assert 'USGS:09070500' in catalog
    assert 'DGA:10704002' in catalog
    assert 'DGA:11536004' in catalog
    assert 'CARAVAN:camelscl_10704002' in catalog

    for sid in ('USGS:09070500', 'DGA:10704002', 'DGA:11536004', 'CARAVAN:camelscl_10704002'):
        gf = global_catalog.extract_global_features(catalog[sid])
        assert gf is not None
        assert list(gf.keys()) == global_catalog.GLOBAL_STATIC_FEATURE_NAMES
        assert all(np.isfinite(v) for v in gf.values())

    # Baker Patagonia has strong glacial fraction & zero regulation; Futaleufu has wet low aridity
    baker = global_catalog.extract_global_features(catalog['DGA:11536004'])
    assert baker['glacier_pct'] > 10.0
    assert baker['degree_of_regulation'] == pytest.approx(0.0)
    fut = global_catalog.extract_global_features(catalog['CARAVAN:camelscl_10704002'])
    assert fut['aridity_idx'] == pytest.approx(0.32, abs=0.02)
    assert fut['degree_of_regulation'] == pytest.approx(12.0, abs=0.5)

    # Fit z-score scalers & produce finite float32 (14,) vectors
    sids = ['USGS:09070500', 'DGA:10704002', 'DGA:11536004']
    scalers = global_catalog.fit_global_static_scalers(catalog, sids)
    vecs = global_catalog.build_global_static_vectors(sids, catalog, scalers)
    for sid in sids:
        assert vecs[sid].shape == (14,)
        assert vecs[sid].dtype == np.float32
        assert np.isfinite(vecs[sid]).all()

    # Export compact SQLite catalog for Phase E on-device iOS bundle
    db_path = str(tmp_path / 'basins.sqlite')
    n_written = global_catalog.export_compact_sqlite(catalog, db_path)
    assert n_written >= 10
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT country, lat, tz, global_features_json FROM basins WHERE site_id=?",
            ('DGA:10704002',),
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row[0] == 'CL'
    assert row[1] == pytest.approx(-43.1856, abs=1e-3)
    assert row[2] == 'America/Santiago'
    assert len(json.loads(row[3])) == 14


def test_phase_c_southern_hemisphere_solar_phase_and_glacier_spei():
    import normalize_data
    from data import hydro_state

    # Jan 1 in Southern Hemisphere (lat = -43) should match ~Jul 2 in Northern Hemisphere (lat = +40)
    jan1 = pd.Series(['2025-01-01'])
    jul2 = pd.Series(['2025-07-02'])
    s_north_jul, c_north_jul = normalize_data.solar_day_of_year_features(jul2, latitude=40.0)
    s_south_jan, c_south_jan = normalize_data.solar_day_of_year_features(jan1, latitude=-43.2)
    assert s_south_jan[0] == pytest.approx(s_north_jul[0], abs=0.02)
    assert c_south_jan[0] == pytest.approx(c_north_jul[0], abs=0.02)

    # Default (no latitude) stays bit-for-bit identical to Northern Hemisphere
    df_default = pd.DataFrame({'Date': ['2025-01-01', '2025-07-02']})
    df_north = pd.DataFrame({'Date': ['2025-01-01', '2025-07-02'], 'latitude': [40.0, 40.0]})
    df_south = pd.DataFrame({'Date': ['2025-01-01', '2025-07-02'], 'latitude': [-43.2, -43.2]})
    normalize_data.add_day_of_year_features(df_default)
    normalize_data.add_day_of_year_features(df_north)
    normalize_data.add_day_of_year_features(df_south)
    np.testing.assert_allclose(df_default['doy_sin'], df_north['doy_sin'], atol=1e-12)
    np.testing.assert_allclose(df_default['doy_cos'], df_north['doy_cos'], atol=1e-12)
    # Southern Hemisphere is opposite phase (-sin, -cos) on same calendar day
    np.testing.assert_allclose(df_south['doy_sin'], -df_north['doy_sin'], atol=1e-12)
    np.testing.assert_allclose(df_south['doy_cos'], -df_north['doy_cos'], atol=1e-12)

    # Glacial ablation index is zero when glacier_pct == 0 and positive on warm sunny glacial days
    g_zero = hydro_state.compute_glacier_melt_index([12.0, -2.0], [300.0, 300.0], glacier_pct=0.0)
    g_baker = hydro_state.compute_glacier_melt_index([12.0, -2.0], [300.0, 300.0], glacier_pct=14.5)
    assert np.all(g_zero == 0.0)
    assert g_baker[0] > 3.0 and g_baker[1] == 0.0

    # Causal SPEI proxy: dry anomaly after wet baseline goes negative without peeking into future
    precip = np.concatenate([np.full(150, 5.0), np.zeros(90)])
    pet = np.full(240, 3.0)
    spei_full = hydro_state.compute_spei_proxy(precip, pet, window=60, min_baseline_days=60)
    spei_prefix = hydro_state.compute_spei_proxy(precip[:150], pet[:150], window=60, min_baseline_days=60)
    np.testing.assert_allclose(spei_full[:150], spei_prefix, atol=1e-12)  # strictly causal
    assert spei_full[-1] < -1.0


def test_phase_c_glofas_v4_prior_and_causal_forecast_archiver(tmp_path, monkeypatch):
    from data import archive_forecasts, get_glofas_prior
    from data.utils import data_utils

    # Mock Open-Meteo GloFAS v4 ensemble JSON response for Rio Futaleufu
    mock_payload = {
        'daily': {
            'time': ['2026-01-10', '2026-01-11', '2026-01-12', '2026-01-13', '2026-01-14'],
            'river_discharge': [200.0, 210.0, 220.0, 260.0, 280.0],
            'river_discharge_mean': [200.0, 210.0, 225.0, 270.0, 290.0],
            'river_discharge_p25': [180.0, 190.0, 200.0, 230.0, 240.0],
            'river_discharge_p75': [220.0, 230.0, 250.0, 310.0, 340.0],
        }
    }

    class _FakeResp:
        def json(self):
            return mock_payload

    monkeypatch.setattr(data_utils, 'request_with_retry', lambda *a, **kw: _FakeResp())
    monkeypatch.delenv('OPENFLOW_DISABLE_PRIOR', raising=False)

    # Gauge reads 1.5x coarse GloFAS cell on overlap days Jan 10-11 -> live forecast scales by 1.5x
    obs_flow = pd.DataFrame({
        'Date': ['2026-01-10', '2026-01-11'],
        'Min Flow': [300.0 * get_glofas_prior.M3S_TO_CFS, 315.0 * get_glofas_prior.M3S_TO_CFS],
        'Max Flow': [300.0 * get_glofas_prior.M3S_TO_CFS, 315.0 * get_glofas_prior.M3S_TO_CFS],
    })
    live = get_glofas_prior.fetch_global_prior_live(
        'DGA:10704002', -43.1856, -71.8628, observed_flow=obs_flow, forecast_days=3,
    )
    assert len(live) == 5
    # Jan 14 (290 m3/s * 1.5 bias alignment -> 435 m3/s in cfs)
    assert live['prior_flow'].iloc[-1] == pytest.approx(435.0 * get_glofas_prior.M3S_TO_CFS, rel=1e-3)
    assert live['glofas_spread'].iloc[-1] == pytest.approx(150.0 * get_glofas_prior.M3S_TO_CFS, rel=1e-3)

    # Causal forecast archiver drops past/same-day rows (lead_day <= 0) and deduplicates idempotently
    snap = archive_forecasts.normalize_snapshot_rows(
        'DGA:10704002', 'glofas', live, issue_date='2026-01-11',
    )
    assert list(snap['lead_day']) == [1, 2, 3]
    assert (snap['valid_date'] > snap['issue_date']).all()

    arch_dir = str(tmp_path / 'forecast_archive')
    archive_forecasts.save_forecast_snapshot(snap, arch_dir, 'DGA:10704002')
    archive_forecasts.save_forecast_snapshot(snap, arch_dir, 'DGA:10704002')  # idempotent
    loaded = archive_forecasts.load_forecast_archive(arch_dir, ['DGA:10704002'], source='glofas')
    assert len(loaded) == 3
    assert loaded['flow_cfs'].iloc[-1] == pytest.approx(435.0 * get_glofas_prior.M3S_TO_CFS, rel=1e-3)
