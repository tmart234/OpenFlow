"""
Tests for Pillars 1-4:
  1. Zero-copy bf16 + peak-preserving Triple-Clock Hydro-MoE & RTX 6000 Ada profile
  2. USACE CWMS zero-auth reservoir operations & live planned releases (Summersville / Bluestone)
  3. Privileged Teacher-only sources (SNODAS 1km, GRACE-FO, MRMS 1km) & $0 Zero-Auth Student invariant
  4. West Virginia / Appalachian rivers registry, StreamCat attributes, NLDI basin zones & status parser
"""

import json
import os
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_ROOT = os.path.join(REPO_ROOT, 'openFlowML')
SCRIPTS_ROOT = os.path.join(REPO_ROOT, 'scripts')
for _p in (ML_ROOT, SCRIPTS_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# 1. USACE CWMS Zero-Auth Reservoirs & Mapping
# ---------------------------------------------------------------------------

def test_cwms_series_parsing_and_case_preserved_mapping():
    from data import get_reservoir

    mapping_path = os.path.join(REPO_ROOT, '.github', 'reservoir_mapping.txt')
    specs = get_reservoir.load_reservoir_specs(mapping_path)
    assert 'USGS:03192000' in specs  # Gauley (Summersville Dam)
    assert 'USGS:03185400' in specs  # New River Gorge (Bluestone Dam)

    gauley = specs['USGS:03192000'][0]
    assert gauley['storage_id'] == 'USACE:LRH:Summersville-Lake.Stor.Inst.15Minutes.0.OBS'
    assert gauley['release_id'] == 'USACE:LRH:Summersville-Outflow.Flow.Inst.15Minutes.0.OBS'
    assert gauley['capacity_af'] > 300000.0
    # Crucial: USACE CWMS forecast ID preserves exact mixed case (not uppercased like 5-char NWS LIDs)
    assert gauley['outflow_nws_lid'] == 'USACE:LRH:Summersville-Outflow.Flow.Inst.1Hour.0.CELRH-FCST-DAILY'

    bluestone = specs['USGS:03185400'][0]
    assert bluestone['outflow_nws_lid'] == 'USACE:LRH:Bluestone-Outflow.Flow.Inst.1Hour.0.CELRH-FCST-DAILY'

    # Western NWS LIDs remain uppercase
    assert specs['USGS:09234500'][0]['outflow_nws_lid'] == 'GRZU1'


def test_cwms_fetch_and_live_planned_release():
    from data import get_reservoir

    t0 = int(pd.Timestamp('2026-09-12 06:00:00Z').timestamp() * 1000)
    t1 = int(pd.Timestamp('2026-09-12 18:00:00Z').timestamp() * 1000)
    t2 = int(pd.Timestamp('2026-09-13 12:00:00Z').timestamp() * 1000)
    fake_payload = {
        'values': [
            [t0, 2600.0, 0],
            [t1, 2800.0, 0],
            [t2, 2400.0, 0],
            [t2 + 3600_000, None, 5],
            [t2 + 7200_000, -99.0, 0],
        ]
    }

    class _Resp:
        status_code = 200
        def json(self):
            return fake_payload

    with patch('data.get_reservoir.data_utils.request_with_retry', return_value=_Resp()):
        df = get_reservoir.fetch_reservoir_series(
            'USACE:LRH:Summersville-Outflow.Flow.Inst.15Minutes.0.OBS',
            '2026-09-12', '2026-09-13',
        )
        assert list(df.columns) == ['Date', 'value']
        assert len(df) == 2
        assert df.loc[0, 'value'] == pytest.approx(2700.0)
        assert df.loc[1, 'value'] == pytest.approx(2400.0)

        # Also test tz-aware dates handling cleanly in fetch_live_planned_release
        dates = pd.date_range('2026-09-12', periods=2, freq='D', tz='UTC')
        planned = get_reservoir.fetch_live_planned_release('USGS:03192000', dates)
        assert len(planned) == 2
        assert planned.iloc[0] == pytest.approx(2700.0)
        assert planned.iloc[1] == pytest.approx(2400.0)


# ---------------------------------------------------------------------------
# 2. Privileged Teacher Sources (SNODAS, GRACE-FO, MRMS) & Zero-Auth Student
# ---------------------------------------------------------------------------

def test_snodas_grace_mrms_pure_extractors():
    from data import get_grace, get_mrms, get_snodas

    # SNODAS 1km masked grid extraction (big-endian int16 buffer)
    grid = np.full((10, 10), -9999, dtype='>i2')
    grid[3, 4] = 250  # 250 mm SWE
    lat = get_snodas.SNODAS_MAX_LAT - (3 + 0.5) * ((get_snodas.SNODAS_MAX_LAT - get_snodas.SNODAS_MIN_LAT) / 10)
    lon = get_snodas.SNODAS_MIN_LON + (4 + 0.5) * ((get_snodas.SNODAS_MAX_LON - get_snodas.SNODAS_MIN_LON) / 10)
    pts = get_snodas.parse_snodas_swe_at_points(
        grid.tobytes(),
        {'USGS:03066000': (lat, lon), 'USGS:nodata': (get_snodas.SNODAS_MAX_LAT - 0.1, get_snodas.SNODAS_MIN_LON + 0.1)},
        nrows=10, ncols=10,
    )
    assert pts['USGS:03066000'] == pytest.approx(250.0)
    assert pts['USGS:nodata'] is None

    # GRACE-FO grid extraction with [0, 360] lon convention & scale factor
    lats = np.array([37.5, 38.5, 39.5])
    lons = np.array([279.5, 280.5, 281.5])  # ~ -80.5 deg E (West Virginia!)
    dates = pd.date_range('2024-01-15', periods=3, freq='30D')
    lwe = np.zeros((3, 3, 3), dtype=np.float64)
    lwe[:, 1, 1] = [4.0, 2.0, -1.0]
    sf = np.full((3, 3), 1.25)
    g_out = get_grace.extract_grace_grid_series(lats, lons, dates, lwe, {'USGS:03185400': (38.4, -79.5)}, scale_factors=sf)
    assert len(g_out['USGS:03185400']) == 3
    assert g_out['USGS:03185400']['grace_tws_anom'].tolist() == pytest.approx([5.0, 2.5, -1.25])

    # MRMS 1km radar hourly max collapse + negative nodata filtering
    m_df = get_mrms.collapse_hourly_mrms_to_daily_max(pd.DataFrame({
        'time_utc': ['2024-06-01T00:00:00Z', '2024-06-01T14:00:00Z', '2024-06-01T15:00:00Z', '2024-06-02T03:00:00Z'],
        'precip_1h_mm': [-999.0, 12.5, 38.2, -3.0],
    }))
    assert len(m_df) == 1
    assert m_df.loc[0, 'Date'] == '2024-06-01'
    assert m_df.loc[0, 'mrms_precip_max1h'] == pytest.approx(38.2)


def test_zero_auth_student_strips_all_privileged_channels_and_keeps_rain_sat(monkeypatch):
    import combine_data
    import ml_inference
    import windowing

    # All privileged satellite/radar channels are strictly absent from Student
    for col in ('soil_moisture', 'sm_observed',
                'snodas_swe', 'snodas_observed',
                'grace_tws_anom', 'grace_observed',
                'mrms_precip_max1h', 'mrms_observed'):
        assert col in windowing.PRIVILEGED_TEACHER_FEATURES
        assert col not in windowing.DISTILLED_ENCODER_FEATURES
        assert col not in windowing.DISTILLED_DECODER_FEATURES

    # Zero-auth rain/saturation signals are present in Student
    for col in ('api_30', 'sm_sat_deficit_mm', 'precip_max1h'):
        assert col in windowing.DISTILLED_ENCODER_FEATURES
    assert 'precip_max1h' in windowing.DISTILLED_DECODER_FEATURES

    # Ratio constraints for compact Student
    assert len(windowing.DISTILLED_ENCODER_FEATURES) < 0.55 * len(windowing.ENCODER_FEATURES)
    assert len(windowing.DISTILLED_DECODER_FEATURES) < 0.65 * len(windowing.DECODER_FEATURES)

    # combine_data integrates SNODAS, GRACE (with causal ffill), and MRMS
    dates = pd.date_range('2024-05-01', periods=20, freq='D').strftime('%Y-%m-%d')
    flow_df = pd.DataFrame({'Date': dates, 'Min Flow': np.linspace(100, 200, 20), 'Max Flow': np.linspace(120, 240, 20)})
    weather_df = pd.DataFrame({'Date': dates, 'TMIN': 50.0, 'TMAX': 180.0, 'PRCP': 2.0})
    snodas_df = pd.DataFrame({'Date': [dates[0], dates[1]], 'snodas_swe': [120.0, 110.0]})
    grace_df = pd.DataFrame({'Date': [dates[2]], 'grace_tws_anom': [6.5]})
    mrms_df = pd.DataFrame({'Date': [dates[5]], 'mrms_precip_max1h': [28.0]})
    merged = combine_data.merge_dataframes(
        weather_df, flow_df, 'USGS:03185400', dates[0], dates[-1],
        snodas_data=snodas_df, grace_data=grace_df, mrms_data=mrms_df,
    )
    assert merged.loc[0, 'snodas_observed'] == 1 and merged.loc[0, 'snodas_swe'] == pytest.approx(120.0)
    assert merged.loc[5, 'snodas_observed'] == 0
    # GRACE observed on day 2 and causally forward-filled after day 2 (0 before day 2)
    assert merged.loc[1, 'grace_observed'] == 0 and merged.loc[1, 'grace_tws_anom'] == pytest.approx(0.0)
    assert merged.loc[2, 'grace_observed'] == 1 and merged.loc[15, 'grace_tws_anom'] == pytest.approx(6.5)
    assert merged.loc[5, 'mrms_observed'] == 1 and merged.loc[5, 'mrms_precip_max1h'] == pytest.approx(28.0)

    # Zero-auth Student inference auto-disables all 4 privileged sources
    for k in ('SMAP', 'SNODAS', 'GRACE', 'MRMS'):
        monkeypatch.delenv(f'OPENFLOW_DISABLE_{k}', raising=False)
    ml_inference._mirror_disabled_sources(
        {
            'encoder_features': list(windowing.DISTILLED_ENCODER_FEATURES),
            'decoder_features': list(windowing.DISTILLED_DECODER_FEATURES),
        },
        {},
    )
    assert os.environ.get('OPENFLOW_DISABLE_SMAP') == '1'
    assert os.environ.get('OPENFLOW_DISABLE_SNODAS') == '1'
    assert os.environ.get('OPENFLOW_DISABLE_GRACE') == '1'
    assert os.environ.get('OPENFLOW_DISABLE_MRMS') == '1'


# ---------------------------------------------------------------------------
# 3. RTX 6000 Ada Profile & Zero-Copy Triple-Clock Peak-Loss Pipeline
# ---------------------------------------------------------------------------

def test_profiles_and_zero_copy_triple_clock_distillation():
    import config
    import distill
    import windowing

    ada = config.resolve_profile('rtx6000_ada_torch')
    assert ada['triple_clock'] is True
    assert ada['hydro_moe'] is True
    assert ada['distill_student'] is True
    assert ada['asymmetric_smap_distill'] is True
    assert ada['static_schema'] == 'global'
    assert ada['disable_snodas'] is False
    assert ada['disable_grace'] is False
    assert ada['disable_mrms'] is False

    ci = config.resolve_profile('github_cpu')
    assert ci.get('triple_clock', False) is False
    assert ci['disable_snodas'] is True
    assert ci['disable_grace'] is True
    assert ci['disable_mrms'] is True

    # Tiny synthetic end-to-end IndexedTripleClockDataset -> fit -> distill -> calibrate -> predict
    import hourly_windowing as hw

    n_days = 110
    dates = pd.date_range('2023-01-01', periods=n_days, freq='D')
    enc_cols = ['Min Flow', 'Max Flow', 'PRCP', 'api_30', 'soil_moisture', 'grace_tws_anom']
    dec_cols = ['PRCP', 'TMAX', 'precip_max1h']
    seas_cols = ['Min Flow', 'PRCP', 'TMAX', 'api_30']
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        'Date': dates,
        'site_id': 'USGS:03070260',
        'station_idx': 1,
        'basin_idx': 1,
        'Min Flow': rng.normal(0.0, 0.3, n_days).astype(np.float32),
        'Max Flow': rng.normal(0.1, 0.3, n_days).astype(np.float32),
        'PRCP': rng.normal(0.0, 0.5, n_days).astype(np.float32),
        'TMAX': rng.normal(0.0, 0.5, n_days).astype(np.float32),
        'api_30': rng.normal(0.0, 0.4, n_days).astype(np.float32),
        'precip_max1h': rng.normal(0.0, 0.4, n_days).astype(np.float32),
        'soil_moisture': rng.normal(0.0, 0.2, n_days).astype(np.float32),
        'grace_tws_anom': rng.normal(0.0, 0.2, n_days).astype(np.float32),
    })
    daily_ds = windowing.build_indexed_windows(
        df, encoder_days=20, decoder_days=7,
        encoder_features=enc_cols, decoder_features=dec_cols,
        static_vectors={'USGS:03070260': np.zeros(14, dtype=np.float32)},
        seasonal_features=seas_cols, seasonal_steps=6, seasonal_block_days=5,
    )
    tc_ds = distill.IndexedTripleClockDataset(daily_ds, hourly_by_site={}, encoder_hours=24, decoder_hours=24, tail_days=6)
    assert len(tc_ds) > 10

    model_kwargs = dict(
        encoder_days=20,
        encoder_features=len(enc_cols),
        decoder_days=7,
        decoder_features=len(dec_cols),
        target_features=2,
        hourly_encoder_features=len(hw.HOURLY_ENCODER_FEATURES),
        hourly_decoder_features=len(hw.HOURLY_DECODER_FEATURES),
        hourly_encoder_hours=24,
        hourly_decoder_hours=24,
        tail_days=6,
        static_features=14,
        seasonal_steps=6,
        seasonal_features=len(seas_cols),
        lstm_units=16,
        seasonal_units=8,
        hourly_units=8,
        use_hydro_moe=True,
        num_experts=4,
        quantiles=(0.05, 0.25, 0.5, 0.75, 0.95),
    )
    teacher, t_metrics = distill.fit_triple_clock_member_indexed(
        tc_ds, model_kwargs, val_ds=tc_ds, epochs=2, batch_size=16,
        peak_loss_weight=0.06, underpredict_weight=1.05, device='cpu',
    )
    assert np.isfinite(t_metrics['train_loss'])

    # Student sees ONLY the 4 zero-auth features (strips soil_moisture & grace_tws_anom!)
    s_idx = [0, 1, 2, 3]
    student, d_stats = distill.distill_triple_clock_indexed(
        teacher, tc_ds, val_ds=tc_ds,
        student_encoder_indices=s_idx,
        student_lstm_units=12, student_seasonal_units=8, student_hourly_units=8,
        epochs=2, batch_size=16, peak_loss_weight=0.06, device='cpu',
    )
    assert student.config['encoder_features'] == 4
    assert np.isfinite(d_stats['kd_loss'])
    assert 'daily_conformal_scale_mean' in d_stats

    preds = distill.predict_triple_clock_indexed(student, tc_ds.with_encoder_indices(s_idx), batch_size=16)
    assert preds['daily_flow'].shape == (len(tc_ds), 7, 2)
    assert preds['hourly_flow'].shape == (len(tc_ds), 24, 1)


# ---------------------------------------------------------------------------
# 4. West Virginia Rivers & Status Parser
# ---------------------------------------------------------------------------

def test_west_virginia_registry_attributes_and_zones():
    from data import build_station_attributes as bsa, get_upstream, global_catalog as gc

    with open(os.path.join(REPO_ROOT, '.github', 'site_ids_regional.txt')) as f:
        regional = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith('#')]
    assert len(regional) >= 205

    wv_sites = [
        'USGS:03185400', 'USGS:03184000', 'USGS:03183500', 'USGS:03192000',
        'USGS:03190400', 'USGS:03187500', 'USGS:03070260', 'USGS:03069500',
        'USGS:03068800', 'USGS:03066000', 'USGS:03070500', 'USGS:03054500',
        'USGS:03076500',
    ]
    for sid in wv_sites:
        assert sid in regional

    reg = get_upstream.load_registry()
    for alias, expected in [
        ('new-river', 'USGS:03185400'),
        ('gauley', 'USGS:03192000'),
        ('cheat', 'USGS:03070260'),
        ('cheat-narrows', 'USGS:03069500'),
        ('greenbrier', 'USGS:03183500'),
        ('tygart', 'USGS:03054500'),
        ('upper-yough', 'USGS:03076500'),
        ('blackwater', 'USGS:03066000'),
        ('big-sandy', 'USGS:03070500'),
        ('cranberry', 'USGS:03187500'),
        ('shavers-fork', 'USGS:03068800'),
        ('meadow', 'USGS:03190400'),
    ]:
        sid, cfg = get_upstream.resolve_site(alias, reg)
        assert sid == expected
        assert cfg['timezone'] == 'America/New_York'

    attrs = bsa.load_station_attributes()
    with open(os.path.join(ML_ROOT, 'data', 'basin_zones.json')) as f:
        zones = json.load(f)
    for sid in wv_sites:
        assert sid in attrs, f"Missing StreamCat attributes for {sid}"
        assert attrs[sid]['area_km2'] > 50.0
        g = gc.streamcat_record_to_global(attrs[sid])
        assert np.isfinite(g['karst_perm_idx'])
        assert np.isfinite(g['degree_of_regulation'])
        assert sid in zones, f"Missing NLDI basin zones for {sid}"
        assert len(zones[sid]['points']) >= 1

    # Free-flowing Cheat Canyon has much lower DOR than USACE Summersville-regulated Gauley
    dor_cheat = gc.streamcat_record_to_global(attrs['USGS:03070260'])['degree_of_regulation']
    dor_gauley = gc.streamcat_record_to_global(attrs['USGS:03192000'])['degree_of_regulation']
    assert dor_cheat < 10.0, f"Expected low DOR on free-flowing Cheat, got {dor_cheat}"
    assert dor_gauley > dor_cheat + 10.0, f"Expected higher DOR on regulated Gauley ({dor_gauley}) vs Cheat ({dor_cheat})"


def test_status_parser_handles_triple_clock_epochs(tmp_path):
    import status

    log = tmp_path / 'run.log'
    log.write_text(
        "==> Starting RTX 6000 Ada PyTorch run: profile=rtx6000_ada_torch triple_clock=1 hydro_moe=1\n"
        "==> Reusing existing combined_data_all_sites.csv (skipping stages 1-5)\n"
        "2026-12-27 02:00:00,000 - INFO - PyTorch compute: device=cuda\n"
        "2026-12-27 02:01:00,000 - INFO - Training member 1/3 — Epoch 1/35 train_loss=0.12 val_loss=0.10\n"
        "2026-12-27 02:02:00,000 - INFO - Training member 1/3 — Epoch 2/35 train_loss=0.11 val_loss=0.09\n"
        "2026-12-27 02:03:00,000 - INFO - Training member 1/3 — Epoch 3/35 train_loss=0.10 val_loss=0.08\n"
        "2026-12-27 02:04:00,000 - INFO - Training member 1/3 — Epoch 4/35 train_loss=0.09 val_loss=0.07\n"
    )
    st = status.parse_log(str(log))
    assert st['active_idx'] == 5
    assert 'member 1/3' in st['details']['train']
    assert 'refit' not in st['details']['train']
    assert 'ep 4/' in st['details']['train']
    assert st['stage_eta_min']['train'] is not None and st['stage_eta_min']['train'] > 0
