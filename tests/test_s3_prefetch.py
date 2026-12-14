"""Unit tests for zero-rate-limit ERA5 S3 and parallel NWM pre-extracted cache hooks."""

import os
import sys
import pandas as pd
import pytest

ML_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "openFlowML")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from data import get_gridded_swe, get_hydro_forcing, get_nwm_prior


def test_hydro_preextracted_cache_hit(tmp_path, monkeypatch):
    lat, lon = 39.1328, -109.0270
    ii = round((lat + 90.0) / 0.1)
    jj = round((lon + 180.0) / 0.1) % 3600
    csv_path = tmp_path / f"hydro_cell_{ii}_{jj}.csv"
    dates = pd.date_range("2020-01-01", "2020-01-10", freq="D")
    pd.DataFrame({
        "Date": dates,
        "precip_max1h": [1.5] * len(dates),
        "precip_max3h": [2.5] * len(dates),
        "precip_wet_hours": [2.0] * len(dates),
        "sm_surface": [0.22] * len(dates),
        "sm_rootzone": [0.28] * len(dates),
        "sm_deep": [0.31] * len(dates),
        "soil_temp_surf": [3.5] * len(dates),
        "soil_frozen_frac": [0.0] * len(dates),
    }).to_csv(csv_path, index=False)

    monkeypatch.setenv("OPENFLOW_ERA5_SERIES_DIR", str(tmp_path))
    called = []
    monkeypatch.setattr(get_hydro_forcing.data_utils, "request_with_retry",
                        lambda *a, **kw: called.append(a) or None)

    df = get_hydro_forcing.fetch_era5_daily(lat, lon, "2020-01-01", "2020-01-10")
    assert len(df) == 10
    assert pytest.approx(df["sm_rootzone"].iloc[0]) == 0.28
    assert called == [], "Should not hit Open-Meteo archive HTTP API on full cache hit"


def test_swe_preextracted_cache_hit(tmp_path, monkeypatch):
    lat, lon = 39.1328, -109.0270
    ii = round((lat + 90.0) / 0.1)
    jj = round((lon + 180.0) / 0.1) % 3600
    csv_path = tmp_path / f"swe_cell_{ii}_{jj}.csv"
    dates = pd.date_range("2020-01-01", "2020-01-10", freq="D")
    pd.DataFrame({
        "Date": dates,
        "snow_depth_m": [0.40] * len(dates),
    }).to_csv(csv_path, index=False)

    monkeypatch.setenv("OPENFLOW_ERA5_SERIES_DIR", str(tmp_path))
    monkeypatch.setenv("OPENFLOW_SEASONAL_SNOW_DENSITY", "0")
    called = []
    monkeypatch.setattr(get_gridded_swe.data_utils, "request_with_retry",
                        lambda *a, **kw: called.append(a) or None)

    res = get_gridded_swe._fetch_points_swe([(lat, lon)], pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-10"))
    s = res[(lat, lon)]
    assert len(s) == 10
    assert pytest.approx(s.iloc[0]) == 0.40 * get_gridded_swe.SNOW_DEPTH_TO_SWE_MM
    assert called == [], "Should not hit Open-Meteo archive HTTP API on SWE cache hit"


def test_nwm_preextracted_cache_hit(tmp_path, monkeypatch):
    reach_id = 3176490  # USGS:09163500
    csv_path = tmp_path / f"{reach_id}.csv"
    dates = pd.date_range("2020-06-01", "2020-06-05", freq="D")
    pd.DataFrame({
        "Date": dates,
        "prior_flow": [12000.0, 13000.0, 14000.0, 13500.0, 12500.0],
    }).to_csv(csv_path, index=False)

    monkeypatch.setenv("OPENFLOW_NWM_PRIOR_DIR", str(tmp_path))
    monkeypatch.setattr(get_nwm_prior, "_open_nwm_zarr",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should not open remote S3 Zarr")))

    df = get_nwm_prior.fetch_historical_prior("USGS:09163500", "2020-06-01", "2020-06-05")
    assert len(df) == 5
    assert pytest.approx(df["prior_flow"].iloc[2]) == 14000.0
