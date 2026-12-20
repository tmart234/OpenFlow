"""
Continuous soil moisture and sub-daily rainfall intensity forcing.

Supplies two high-value hydrological feature groups that cover 1979-present
without SMAP's 2015 start date or frozen-ground / RFI gaps:

  1. Continuous volumetric soil moisture (m^3/m^3):
       sm_surface  -- top layer (0-7 cm ERA5-Land / 0-10 cm NLDAS-2 Noah)
       sm_rootzone -- root zone (7-100 cm depth-weighted ERA5-Land / 10-100 cm NLDAS-2)
  2. Sub-daily precipitation intensity (critical for Aug-Oct monsoon storms):
       precip_max1h     -- daily max 1-hour rainfall (mm/h)
       precip_max3h     -- daily max rolling 3-hour rainfall (mm/3h)
       precip_wet_hours -- hours with >= 0.5 mm/h rain (0..24)

Sources (controlled by OPENFLOW_HYDRO_SOURCE = auto | nldas | era5):
  - `era5` (zero auth, works everywhere including local CLI and mobile proxies):
      * Historical (1950 -> ~5 days ago): Open-Meteo ERA5-Land hourly archive
        (https://archive-api.open-meteo.com/v1/archive, models=era5_land).
      * Trailing 0-7 days bridge: Open-Meteo GFS hourly analysis (`past_days`).
  - `nldas` (NASA Earthdata, 1/8 deg CONUS radar-disaggregated hourly precip +
      4-layer Noah soil moisture via earthaccess + h5py):
      * Uses EARTHDATA_USERNAME / EARTHDATA_PASSWORD when configured in CI,
        bridged over the trailing ~4-day NLDAS latency window with zero-auth
        Open-Meteo hourly GFS so live inference always reaches today.
  - `auto` (default): uses `era5` unless `OPENFLOW_HYDRO_SOURCE=nldas` is
      explicitly requested (ERA5-Land guarantees 100% training/inference parity
      without requiring Earthdata credentials on mobile/local clients; NLDAS-2
      is available for Earthdata-authenticated CI ablations and Feature Store
      runs).

Set OPENFLOW_DISABLE_HYDRO_FORCING=1 to disable both groups for ablations.
"""

from datetime import datetime, timedelta
import logging
import os
import shutil
import tempfile
from typing import Optional

import numpy as np
import pandas as pd

from data.utils import data_utils

logger = logging.getLogger(__name__)

ERA5_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
# Open-Meteo's `era5_land` archive returns all-null `precipitation` hours;
# `era5_seamless` serves 9 km ERA5-Land soil moisture alongside continuous
# hourly ERA5 precipitation so both feature groups are populated.
ERA5_ARCHIVE_MODEL = "era5_seamless"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

NLDAS_FORA_SHORT_NAME = "NLDAS_FORA0125_H"
NLDAS_NOAH_SHORT_NAME = "NLDAS_NOAH0125_H"
NLDAS_VERSION = "2.0"
NLDAS_BATCH_SIZE = 48

INTENSITY_COLUMNS = ['precip_max1h', 'precip_max3h', 'precip_wet_hours']
SOIL_COLUMNS = ['sm_surface', 'sm_rootzone']
DEEP_SOIL_COLUMNS = ['sm_deep', 'soil_temp_surf', 'soil_frozen_frac']
ALL_COLUMNS = [*INTENSITY_COLUMNS, *SOIL_COLUMNS, *DEEP_SOIL_COLUMNS]

# Open-Meteo archive handles 5-year hourly chunks cleanly (~5 requests / 25 y).
ERA5_CHUNK_DAYS = 5 * 366
WET_HOUR_THRESHOLD_MM = 0.5
FROZEN_SOIL_THRESHOLD_C = 0.0


def _disabled() -> bool:
    return os.getenv('OPENFLOW_DISABLE_HYDRO_FORCING', '').strip() in ('1', 'true', 'True')


def hydro_source(override: Optional[str] = None) -> str:
    """Resolve active hydro forcing source: 'era5' (default) or 'nldas'."""
    raw = override if override is not None else os.getenv('OPENFLOW_HYDRO_SOURCE', '')
    src = (raw or 'era5').strip().lower()
    if src == 'auto':
        has_creds = bool(os.getenv('EARTHDATA_USERNAME') and os.getenv('EARTHDATA_PASSWORD'))
        return 'nldas' if has_creds else 'era5'
    return src if src in ('era5', 'nldas') else 'era5'


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=['Date', *ALL_COLUMNS])


def summarize_hourly_frame(hourly_df: pd.DataFrame, tz: str = 'America/Denver') -> pd.DataFrame:
    """
    Collapse an hourly frame with columns [time, precip_mm, sm_surface, sm_rootzone]
    (and optional Phase 7 [sm_deep, soil_temp_surf]) into daily
    [Date, precip_max1h, precip_max3h, precip_wet_hours, sm_surface, sm_rootzone,
    sm_deep, soil_temp_surf, soil_frozen_frac].
    Pure function used by ERA5-Land, GFS bridge, and NLDAS-2 paths.
    """
    if hourly_df is None or hourly_df.empty:
        return _empty()
    df = hourly_df.copy()
    t = pd.to_datetime(df['time'], errors='coerce')
    if t.dt.tz is not None:
        t = t.dt.tz_convert(tz).dt.tz_localize(None)
    df = df.assign(_t=t).dropna(subset=['_t']).sort_values('_t')
    if df.empty:
        return _empty()
    df['Date'] = df['_t'].dt.normalize()
    p = pd.to_numeric(df['precip_mm'], errors='coerce').clip(lower=0.0)
    df['_p'] = p
    df['_p3h'] = p.rolling(3, min_periods=1).sum()
    df['_wet'] = (p >= WET_HOUR_THRESHOLD_MM).astype(float)
    df['_sm_s'] = pd.to_numeric(df['sm_surface'], errors='coerce')
    df['_sm_r'] = pd.to_numeric(df['sm_rootzone'], errors='coerce')
    df['_sm_d'] = (pd.to_numeric(df['sm_deep'], errors='coerce')
                   if 'sm_deep' in df.columns else np.nan)
    if 'soil_temp_surf' in df.columns:
        st = pd.to_numeric(df['soil_temp_surf'], errors='coerce')
        df['_st'] = st
        df['_frozen'] = np.where(st.notna(), (st <= FROZEN_SOIL_THRESHOLD_C).astype(float), np.nan)
    else:
        df['_st'] = np.nan
        df['_frozen'] = np.nan

    grouped = df.groupby('Date', as_index=False).agg(
        precip_max1h=('_p', 'max'),
        precip_max3h=('_p3h', 'max'),
        precip_wet_hours=('_wet', lambda s: s.sum(min_count=1)),
        sm_surface=('_sm_s', 'mean'),
        sm_rootzone=('_sm_r', 'mean'),
        sm_deep=('_sm_d', 'mean'),
        soil_temp_surf=('_st', 'mean'),
        soil_frozen_frac=('_frozen', 'mean'),
    )
    return grouped[['Date', *ALL_COLUMNS]].sort_values('Date').reset_index(drop=True)


def _parse_era5_payload(payload: dict) -> pd.DataFrame:
    hourly = (payload or {}).get('hourly') or {}
    times = hourly.get('time') or []
    if not times:
        return pd.DataFrame()
    n = len(times)

    def _col(name):
        vals = hourly.get(name)
        if vals is None or len(vals) != n:
            return np.full(n, np.nan, dtype=float)
        return pd.to_numeric(pd.Series(vals), errors='coerce').to_numpy(dtype=float)

    sm_0_7 = _col('soil_moisture_0_to_7cm')
    sm_7_28 = _col('soil_moisture_7_to_28cm')
    sm_28_100 = _col('soil_moisture_28_to_100cm')
    sm_100_255 = _col('soil_moisture_100_to_255cm')
    st_0_7 = _col('soil_temperature_0_to_7cm')
    st_7_28 = _col('soil_temperature_7_to_28cm')
    # Depth-weighted root zone (21 cm in 7-28 cm layer + 72 cm in 28-100 cm layer).
    w1, w2 = 21.0, 72.0
    both = np.isfinite(sm_7_28) & np.isfinite(sm_28_100)
    root = np.where(both, (w1 * sm_7_28 + w2 * sm_28_100) / (w1 + w2),
                    np.where(np.isfinite(sm_7_28), sm_7_28, sm_28_100))
    # Depth-weighted top 28 cm soil temperature (frozen-ground / infiltration control).
    both_t = np.isfinite(st_0_7) & np.isfinite(st_7_28)
    st_surf = np.where(both_t, (7.0 * st_0_7 + 21.0 * st_7_28) / 28.0,
                       np.where(np.isfinite(st_0_7), st_0_7, st_7_28))
    return pd.DataFrame({
        'time': times,
        'precip_mm': _col('precipitation'),
        'sm_surface': sm_0_7,
        'sm_rootzone': root,
        'sm_deep': sm_100_255,
        'soil_temp_surf': st_surf,
    })


def _parse_gfs_bridge_payload(payload: dict) -> pd.DataFrame:
    hourly = (payload or {}).get('hourly') or {}
    times = hourly.get('time') or []
    if not times:
        return pd.DataFrame()
    n = len(times)

    def _col(name):
        vals = hourly.get(name)
        if vals is None or len(vals) != n:
            return np.full(n, np.nan, dtype=float)
        return pd.to_numeric(pd.Series(vals), errors='coerce').to_numpy(dtype=float)

    # GFS soil layers: 0-1, 1-3, 3-9 cm -> surface; 9-27, 27-81 cm -> root zone.
    s1, s2, s3 = _col('soil_moisture_0_to_1cm'), _col('soil_moisture_1_to_3cm'), _col('soil_moisture_3_to_9cm')
    surf = np.nanmean(np.vstack([s1, s2, s3]), axis=0)
    r1, r2 = _col('soil_moisture_9_to_27cm'), _col('soil_moisture_27_to_81cm')
    both = np.isfinite(r1) & np.isfinite(r2)
    root = np.where(both, (18.0 * r1 + 54.0 * r2) / 72.0,
                    np.where(np.isfinite(r1), r1, r2))
    t0, t6, t18 = _col('soil_temperature_0cm'), _col('soil_temperature_6cm'), _col('soil_temperature_18cm')
    st_stack = np.vstack([t0, t6, t18])
    has_st = np.isfinite(st_stack).any(axis=0)
    st_surf = np.full(n, np.nan, dtype=float)
    if has_st.any():
        st_surf[has_st] = np.nanmean(st_stack[:, has_st], axis=0)
    return pd.DataFrame({
        'time': times,
        'precip_mm': _col('precipitation'),
        'sm_surface': surf,
        'sm_rootzone': root,
        'sm_deep': np.full(n, np.nan, dtype=float),
        'soil_temp_surf': st_surf,
    })


def _aggregate_point_frames(frames: list) -> pd.DataFrame:
    """Combine multiple watershed sample-point daily frames into one basin summary."""
    valid = [f for f in frames if f is not None and not f.empty]
    if not valid:
        return _empty()
    if len(valid) == 1:
        return valid[0].sort_values('Date').reset_index(drop=True)
    stacked = pd.concat(valid, ignore_index=True)
    # Peak convective rain intensity takes the basin max (or 75th percentile);
    # volumetric soil moisture & soil temperature take the spatial mean.
    agg = stacked.groupby('Date', as_index=False).agg(
        precip_max1h=('precip_max1h', 'max'),
        precip_max3h=('precip_max3h', 'max'),
        precip_wet_hours=('precip_wet_hours', 'mean'),
        sm_surface=('sm_surface', 'mean'),
        sm_rootzone=('sm_rootzone', 'mean'),
        sm_deep=('sm_deep', 'mean'),
        soil_temp_surf=('soil_temp_surf', 'mean'),
        soil_frozen_frac=('soil_frozen_frac', 'mean'),
    )
    return agg[['Date', *ALL_COLUMNS]].sort_values('Date').reset_index(drop=True)




def _era5_series_dir() -> Optional[str]:
    d = os.getenv('OPENFLOW_ERA5_SERIES_DIR', '').strip()
    if d:
        return d if os.path.isdir(d) else None
    default = os.path.expanduser('~/.cache/openflow_era5_series')
    return default if os.path.isdir(default) else None


def _load_preextracted_hydro(coord: tuple, start: pd.Timestamp,
                             end: pd.Timestamp) -> Optional[pd.DataFrame]:
    sdir = _era5_series_dir()
    if not sdir:
        return None
    ii = int(np.clip(round((float(coord[0]) + 90.0) / 0.1), 0, 1800))
    jj = int(round((float(coord[1]) + 180.0) / 0.1)) % 3600
    path = os.path.join(sdir, f"hydro_cell_{ii}_{jj}.csv")
    if not os.path.exists(path):
        path = os.path.join(sdir, f"hydro_{coord[0]:.4f}_{coord[1]:.4f}.csv")
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, parse_dates=['Date'])
        if df.empty or 'Date' not in df.columns:
            return None
        df['Date'] = pd.to_datetime(df['Date']).dt.normalize()
        # Require pre-extracted series to cover requested start (within 14d).
        if df['Date'].min() > start + pd.Timedelta(days=14):
            return None
        sub = df[(df['Date'] >= start) & (df['Date'] <= end)].copy()
        for col in ALL_COLUMNS:
            if col not in sub.columns:
                sub[col] = np.nan
        return sub[['Date', *ALL_COLUMNS]].sort_values('Date').reset_index(drop=True)
    except Exception:
        return None


def fetch_era5_daily(lat: float, lon: float, start_date, end_date,
                     tz: str = 'America/Denver',
                     extra_coords: Optional[list] = None,
                     *,
                     snow_depth_out: Optional[dict] = None) -> pd.DataFrame:
    """
    Fetch daily rainfall intensity + 4-layer continuous soil moisture (including
    100-255 cm deep vadose) + soil temperature / frozen-ground fraction from
    Open-Meteo's ERA5-Seamless archive, bridging the ~5-day archive lag with
    Open-Meteo GFS hourly analysis so recent dates always have values.

    When `extra_coords` (list of `(lat, lon)` tuples, e.g. elevation tertiles
    from `basin_zones.json`) is provided, queries all unique points in a single
    batched Open-Meteo request and aggregates across the watershed.

    When `snow_depth_out` (a dict) is provided, also requests `snow_depth` in
    the exact same ERA5-Seamless + GFS calls and populates
    `snow_depth_out[(lat, lon)] = daily_swe_series_mm` so `get_gridded_swe`
    can skip its duplicate Open-Meteo round-trips.
    """
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    today = pd.Timestamp.now().normalize()
    archive_end = min(end, today - pd.Timedelta(days=2))

    raw_coords = ([(round(float(a), 4), round(float(b), 4)) for a, b in extra_coords]
                  if extra_coords else [(round(float(lat), 4), round(float(lon), 4))])
    coords = list(dict.fromkeys(raw_coords))
    lats_param = ','.join(f"{a:.4f}" for a, _ in coords) if len(coords) > 1 else coords[0][0]
    lons_param = ','.join(f"{b:.4f}" for _, b in coords) if len(coords) > 1 else coords[0][1]

    want_swe = snow_depth_out is not None
    swe_parser = None
    if want_swe:
        from data import get_gridded_swe
        swe_parser = get_gridded_swe._parse_hourly_swe_block
    hourly_fields = (
        'precipitation,soil_moisture_0_to_7cm,'
        'soil_moisture_7_to_28cm,soil_moisture_28_to_100cm,'
        'soil_moisture_100_to_255cm,'
        'soil_temperature_0_to_7cm,soil_temperature_7_to_28cm'
    )
    if want_swe:
        hourly_fields = hourly_fields + ',snow_depth'

    parts_by_coord = {c: [] for c in coords}
    swe_parts_by_coord = {c: [] for c in coords} if want_swe else None
    uncached_coords = []
    cached_hydro_missing_swe = set()
    if start <= archive_end:
        for c in coords:
            cached_df = _load_preextracted_hydro(c, start, archive_end)
            if cached_df is not None and not cached_df.empty:
                parts_by_coord[c].append(cached_df)
                if want_swe:
                    from data import get_gridded_swe
                    cached_swe = get_gridded_swe._load_preextracted_swe(c, start, archive_end)
                    if cached_swe is not None and not cached_swe.empty:
                        swe_parts_by_coord[c].append(cached_swe)
                    else:
                        cached_hydro_missing_swe.add(c)
            else:
                uncached_coords.append(c)
    if start <= archive_end and uncached_coords:
        u_lats = ','.join(f"{a:.4f}" for a, _ in uncached_coords) if len(uncached_coords) > 1 else uncached_coords[0][0]
        u_lons = ','.join(f"{b:.4f}" for _, b in uncached_coords) if len(uncached_coords) > 1 else uncached_coords[0][1]
        for cs, ce in data_utils.date_chunks(start.to_pydatetime(), archive_end.to_pydatetime(), ERA5_CHUNK_DAYS):
            params = {
                'latitude': u_lats,
                'longitude': u_lons,
                'start_date': cs.strftime('%Y-%m-%d'),
                'end_date': ce.strftime('%Y-%m-%d'),
                'hourly': hourly_fields,
                'models': ERA5_ARCHIVE_MODEL,
                'timezone': tz,
            }
            resp = data_utils.request_with_retry(ERA5_ARCHIVE_URL, params=params, timeout=180)
            if resp is None:
                logger.warning("ERA5-Land chunk %s..%s failed",
                               params['start_date'], params['end_date'])
                continue
            try:
                raw = resp.json()
            except ValueError:
                continue
            items = raw if isinstance(raw, list) else [raw]
            if len(items) != len(uncached_coords):
                items = items[:1]
                coord_iter = uncached_coords[:1]
            else:
                coord_iter = uncached_coords
            for c, item in zip(coord_iter, items):
                hf = _parse_era5_payload(item)
                if not hf.empty:
                    parts_by_coord[c].append(summarize_hourly_frame(hf, tz=tz))
                if want_swe and swe_parser is not None:
                    daily_swe = swe_parser(item)
                    if not daily_swe.empty:
                        swe_parts_by_coord[c].append(daily_swe)

    per_point = []
    for c in coords:
        plist = parts_by_coord[c]
        if plist:
            df_c = (pd.concat(plist, ignore_index=True)
                    .sort_values('Date').drop_duplicates('Date', keep='last').reset_index(drop=True))
            per_point.append(df_c)
    era = _aggregate_point_frames(per_point)

    if want_swe:
        for c in coords:
            if c in cached_hydro_missing_swe:
                continue
            slist = swe_parts_by_coord[c]
            s = pd.concat(slist).sort_index() if slist else pd.Series(dtype=float)
            snow_depth_out[c] = s[~s.index.duplicated(keep='last')].dropna()

    # Bridge the trailing ~5-day ERA5-Land lag (or full recent inference window
    # up to 92 days if archive-api rate-limited) with zero-auth GFS past_days.
    need_bridge = end >= today - pd.Timedelta(days=10)
    if need_bridge:
        bridge_days = 10 if not era.empty else int(np.clip((today - start).days + 2, 10, 92))
        gfs_swe_out = {} if want_swe else None
        bridge = fetch_gfs_recent_daily(
            lat, lon, past_days=bridge_days, tz=tz, extra_coords=extra_coords,
            **({'snow_depth_out': gfs_swe_out} if want_swe else {}),
        )
        if want_swe and gfs_swe_out:
            for c in coords:
                if c in cached_hydro_missing_swe:
                    continue
                tail = gfs_swe_out.get(c, pd.Series(dtype=float))
                series = snow_depth_out.get(c, pd.Series(dtype=float))
                if not series.empty and not tail.empty:
                    both = pd.concat([series, tail], axis=1, keys=['e', 'g']).dropna()
                    both = both[both['g'] > 1.0]
                    if len(both) >= 2:
                        ratio = float(np.clip(np.median(both['e'] / both['g']), 0.3, 3.0))
                        tail = tail * ratio
                    tail = tail[tail.index > series.index.max()]
                if not tail.empty:
                    snow_depth_out[c] = tail.sort_index() if series.empty else pd.concat([series, tail]).sort_index()
        if not bridge.empty:
            bridge = bridge[(bridge['Date'] >= start) & (bridge['Date'] <= end)].copy()
            if era.empty:
                era = bridge.reset_index(drop=True)
            else:
                last_valid = era.dropna(subset=['sm_rootzone'])['Date'].max()
                if pd.notna(last_valid):
                    # Bias-align GFS soil moisture & soil temp onto ERA5-Land scale over overlap days.
                    overlap = era.merge(bridge, on='Date', suffixes=('_e', '_g'))
                    for col in SOIL_COLUMNS:
                        ov = overlap[[f'{col}_e', f'{col}_g']].dropna()
                        if len(ov) >= 2:
                            shift = float(np.median(ov[f'{col}_e'] - ov[f'{col}_g']))
                            bridge[col] = np.clip(bridge[col] + shift, 0.0, 1.0)
                    for col, bounds in (('soil_temp_surf', None), ('soil_frozen_frac', (0.0, 1.0))):
                        if f'{col}_e' in overlap.columns and f'{col}_g' in overlap.columns:
                            ov = overlap[[f'{col}_e', f'{col}_g']].dropna()
                            if len(ov) >= 2:
                                shift = float(np.median(ov[f'{col}_e'] - ov[f'{col}_g']))
                                shifted = bridge[col] + shift
                                bridge[col] = (np.clip(shifted, bounds[0], bounds[1])
                                               if bounds is not None else shifted)
                    # Carry slow-varying 100-255 cm deep vadose moisture forward from ERA5.
                    deep_valid = era['sm_deep'].dropna()
                    if len(deep_valid):
                        bridge['sm_deep'] = float(deep_valid.iloc[-1])
                    tail = bridge[bridge['Date'] > last_valid]
                else:
                    tail = bridge
                if not tail.empty:
                    era = (pd.concat([era, tail], ignore_index=True)
                           .sort_values('Date').drop_duplicates('Date', keep='last')
                           .reset_index(drop=True))
    return era


def fetch_gfs_recent_daily(lat: float, lon: float, past_days: int = 10,
                           tz: str = 'America/Denver',
                           extra_coords: Optional[list] = None,
                           *,
                           snow_depth_out: Optional[dict] = None) -> pd.DataFrame:
    """Zero-auth trailing-days bridge from Open-Meteo GFS hourly analysis."""
    raw_coords = ([(round(float(a), 4), round(float(b), 4)) for a, b in extra_coords]
                  if extra_coords else [(round(float(lat), 4), round(float(lon), 4))])
    coords = list(dict.fromkeys(raw_coords))
    lats_param = ','.join(f"{a:.4f}" for a, _ in coords) if len(coords) > 1 else coords[0][0]
    lons_param = ','.join(f"{b:.4f}" for _, b in coords) if len(coords) > 1 else coords[0][1]
    want_swe = snow_depth_out is not None
    hourly_fields = (
        'precipitation,soil_moisture_0_to_1cm,soil_moisture_1_to_3cm,'
        'soil_moisture_3_to_9cm,soil_moisture_9_to_27cm,soil_moisture_27_to_81cm,'
        'soil_temperature_0cm,soil_temperature_6cm,soil_temperature_18cm'
    )
    if want_swe:
        hourly_fields = hourly_fields + ',snow_depth'
    params = {
        'latitude': lats_param,
        'longitude': lons_param,
        'past_days': int(np.clip(past_days, 1, 92)),
        'forecast_days': 1,
        'hourly': hourly_fields,
        'timezone': tz,
    }
    resp = data_utils.request_with_retry(OPEN_METEO_FORECAST_URL, params=params, timeout=60)
    if resp is None:
        return _empty()
    try:
        raw = resp.json()
    except ValueError:
        return _empty()
    items = raw if isinstance(raw, list) else [raw]
    swe_parser = None
    if want_swe:
        from data import get_gridded_swe
        swe_parser = get_gridded_swe._parse_hourly_swe_block
    frames = []
    coord_iter = coords if len(items) == len(coords) else coords[:1]
    for c, item in zip(coord_iter, items):
        hf = _parse_gfs_bridge_payload(item)
        if not hf.empty:
            frames.append(summarize_hourly_frame(hf, tz=tz))
        if want_swe and swe_parser is not None:
            daily_swe = swe_parser(item)
            if not daily_swe.empty:
                snow_depth_out[c] = daily_swe
    return _aggregate_point_frames(frames)


def get_recent_hourly_rain(lat: float, lon: float, past_days: int = 30) -> pd.Series:
    """
    Hourly observed precipitation (mm/h, UTC DatetimeIndex) over the past
    `past_days` from Open-Meteo (zero auth). Used by flow_forecast.py to
    disaggregate daily ungauged basin rain into the actual storm hours.
    """
    params = {
        'latitude': round(float(lat), 4),
        'longitude': round(float(lon), 4),
        'past_days': int(np.clip(past_days, 1, 92)),
        'forecast_days': 1,
        'hourly': 'precipitation',
        'timezone': 'UTC',
    }
    resp = data_utils.request_with_retry(OPEN_METEO_FORECAST_URL, params=params, timeout=60)
    if resp is None:
        return pd.Series(dtype=float)
    try:
        hourly = resp.json().get('hourly') or {}
    except ValueError:
        return pd.Series(dtype=float)
    times = hourly.get('time') or []
    vals = hourly.get('precipitation') or []
    if not times or len(times) != len(vals):
        return pd.Series(dtype=float)
    idx = pd.to_datetime(times, utc=True)
    return pd.Series(pd.to_numeric(vals, errors='coerce'), index=idx, dtype=float).clip(lower=0.0)


def _resolve_watershed_coords(site_id: Optional[str], lat: float, lon: float,
                              zones: Optional[dict] = None) -> Optional[list]:
    """
    Resolve representative elevation-band (lat, lon) points across a station's
    contributing watershed for basin-averaged soil moisture and frozen-ground
    sampling. Returns None when `site_id` is omitted or unmapped so callers
    fall back cleanly to the single gauge coordinate.
    """
    if not site_id:
        return None
    try:
        from data import basin_zones, get_gridded_swe
        if basin_zones.station_zones(site_id, zones) is None:
            return None
        pts = get_gridded_swe._resolve_band_points(site_id, lat, lon, zones=zones)
        coords = list(dict.fromkeys(
            (round(float(c[0]), 4), round(float(c[1]), 4))
            for c in pts.values() if c is not None
        ))
        return coords if len(coords) > 1 else None
    except Exception as e:
        logger.debug("Watershed coord resolution fell back to gauge point for %s: %s", site_id, e)
        return None


def get_latest_soil_state(lat: float, lon: float,
                          site_id: Optional[str] = None,
                          zones: Optional[dict] = None) -> dict:
    """Latest volumetric root-zone/surface soil moisture & frozen-ground fraction."""
    out = {'sm_rootzone': None, 'sm_surface': None,
           'soil_temp_surf': None, 'soil_frozen_frac': None}
    try:
        extra = _resolve_watershed_coords(site_id, lat, lon, zones=zones)
        df = fetch_gfs_recent_daily(lat, lon, past_days=3, extra_coords=extra)
        for col in out:
            if col in df.columns:
                valid = df[col].dropna()
                if len(valid):
                    out[col] = float(valid.iloc[-1])
    except Exception as e:
        logger.debug("Latest soil state lookup failed: %s", e)
    return out


def get_latest_soil_moisture(lat: float, lon: float) -> Optional[float]:
    """Latest volumetric root-zone soil moisture (m^3/m^3) for routing abstraction."""
    try:
        df = fetch_gfs_recent_daily(lat, lon, past_days=3)
        valid = df['sm_rootzone'].dropna()
        return float(valid.iloc[-1]) if len(valid) else None
    except Exception as e:
        logger.debug("Latest soil moisture lookup failed: %s", e)
        return None


# --------------------------------------------------------------------------
# NASA Earthdata NLDAS-2 (1/8 deg CONUS hourly precip + Noah LSM soil moisture)
# --------------------------------------------------------------------------

def _extract_nldas_point(nc_path: str, lat: float, lon: float,
                         var_names: tuple) -> dict:
    """Extract nearest-gridpoint values from one NLDAS-2 NetCDF-4/HDF5 file."""
    import h5py
    out = {}
    with h5py.File(nc_path, 'r') as f:
        lats = np.asarray(f['lat'][:], dtype=float)
        lons = np.asarray(f['lon'][:], dtype=float)
        iy = int(np.argmin(np.abs(lats - lat)))
        ix = int(np.argmin(np.abs(lons - lon)))
        for v in var_names:
            if v not in f:
                continue
            ds = f[v]
            arr = np.asarray(ds[...], dtype=float)
            val = float(arr[0, iy, ix] if arr.ndim == 3 else arr[iy, ix])
            fill = ds.attrs.get('_FillValue', -9999.0)
            fill = float(fill[0] if np.ndim(fill) else fill)
            if not np.isfinite(val) or abs(val - fill) < 1e-3 or val < -900:
                val = np.nan
            out[v] = val
    return out


def fetch_nldas_daily(lat: float, lon: float, start_date, end_date,
                      tz: str = 'America/Denver') -> pd.DataFrame:
    """
    Fetch NLDAS-2 Primary Forcing (hourly radar-gauge precip) + Noah LSM
    (0-10 cm surface & 10-100 cm root-zone soil moisture, kg/m^2 -> m^3/m^3)
    via NASA Earthdata (`earthaccess` + `h5py`). Degrades cleanly to empty
    when credentials or dependencies are absent.
    """
    try:
        import earthaccess
        import h5py  # noqa: F401
    except ImportError as e:
        logger.warning("NLDAS-2 deps unavailable (%s)", e)
        return _empty()
    try:
        auth = earthaccess.login(strategy='environment')
        if auth is None or not getattr(auth, 'authenticated', False):
            logger.warning("Earthdata auth failed for NLDAS-2")
            return _empty()
    except Exception as e:
        logger.warning("Earthdata login error for NLDAS-2: %s", e)
        return _empty()

    start_d = pd.Timestamp(start_date).date()
    end_d = pd.Timestamp(end_date).date()
    bbox = (lon - 0.2, lat - 0.2, lon + 0.2, lat + 0.2)
    persistent_cache = os.getenv('OPENFLOW_NLDAS_CACHE_DIR', '').strip()
    cache_dir = persistent_cache or tempfile.mkdtemp(prefix='openflow_nldas_')
    ephemeral = not bool(persistent_cache)
    os.makedirs(cache_dir, exist_ok=True)

    def _pull(short_name: str, vars_: tuple) -> dict:
        granules = list(earthaccess.search_data(
            short_name=short_name, version=NLDAS_VERSION,
            temporal=(start_d, end_d), bounding_box=bbox,
        ) or [])
        if not granules:
            return {}
        by_time = {}
        for i in range(0, len(granules), NLDAS_BATCH_SIZE):
            batch = granules[i:i + NLDAS_BATCH_SIZE]
            paths = earthaccess.download(batch, local_path=cache_dir) or []
            for p in paths:
                p_str = str(p)
                try:
                    name = os.path.basename(p_str)
                    # NLDAS_FORA0125_H.A20240715.1800.020.nc -> 20240715 1800 UTC
                    parts = name.split('.')
                    ts = None
                    for idx_p, tok in enumerate(parts):
                        if tok.startswith('A') and len(tok) == 9 and tok[1:].isdigit():
                            hhmm = (parts[idx_p + 1]
                                    if idx_p + 1 < len(parts) and len(parts[idx_p + 1]) == 4
                                    else '0000')
                            ts = pd.Timestamp(f"{tok[1:5]}-{tok[5:7]}-{tok[7:9]}T{hhmm[:2]}:{hhmm[2:]}:00Z")
                            break
                    if ts is not None:
                        try:
                            by_time[ts] = _extract_nldas_point(p_str, lat, lon, vars_)
                        except Exception:
                            pass
                finally:
                    if ephemeral and os.path.exists(p_str):
                        try:
                            os.unlink(p_str)
                        except OSError:
                            pass
        return by_time

    try:
        fora = _pull(NLDAS_FORA_SHORT_NAME, ('Rainf',))
        noah = _pull(NLDAS_NOAH_SHORT_NAME, ('SoilM_0_10cm', 'SoilM_10_40cm', 'SoilM_40_100cm'))
    finally:
        if ephemeral:
            shutil.rmtree(cache_dir, ignore_errors=True)
    all_ts = sorted(set(fora) | set(noah))
    if not all_ts:
        return _empty()
    rows = []
    for ts in all_ts:
        fv = fora.get(ts, {})
        nv = noah.get(ts, {})
        # NLDAS Rainf is kg/m^2 over 1 hour == mm/h.
        # NLDAS SoilM is kg/m^2 over layer thickness (mm): divide by thickness_mm -> m^3/m^3.
        sm0 = nv.get('SoilM_0_10cm', np.nan)
        sm1 = nv.get('SoilM_10_40cm', np.nan)
        sm2 = nv.get('SoilM_40_100cm', np.nan)
        surf = sm0 / 100.0 if np.isfinite(sm0) else np.nan
        root = ((sm1 + sm2) / 900.0 if (np.isfinite(sm1) and np.isfinite(sm2))
                else (sm1 / 300.0 if np.isfinite(sm1) else np.nan))
        rows.append({'time': ts, 'precip_mm': fv.get('Rainf', np.nan),
                     'sm_surface': surf, 'sm_rootzone': root})
    return summarize_hourly_frame(pd.DataFrame(rows), tz=tz)


def get_hydro_forcing(lat: float, lon: float, start_date, end_date,
                      source_override: Optional[str] = None,
                      tz: str = 'America/Denver',
                      site_id: Optional[str] = None,
                      zones: Optional[dict] = None,
                      *,
                      snow_depth_out: Optional[dict] = None) -> pd.DataFrame:
    """
    Public API: daily [Date, precip_max1h, precip_max3h, precip_wet_hours,
    sm_surface, sm_rootzone, sm_deep, soil_temp_surf, soil_frozen_frac] for
    (lat, lon) over [start_date, end_date].

    When `site_id` is supplied and present in `basin_zones.json`, samples ERA5-Land
    + GFS across the station's low/mid/high elevation-band watershed coordinates
    rather than the canyon gauge point alone. Falls back cleanly from NLDAS-2 to
    zero-auth ERA5-Land + GFS when Earthdata credentials are unavailable.
    """
    if _disabled():
        logger.info("OPENFLOW_DISABLE_HYDRO_FORCING set -- skipping continuous SM & rain intensity")
        return _empty()
    src = hydro_source(source_override)
    if src == 'nldas':
        df = fetch_nldas_daily(lat, lon, start_date, end_date, tz=tz)
        if not df.empty:
            return df
        logger.info("NLDAS-2 unavailable; falling back to zero-auth ERA5-Land + GFS")
    multicoord = os.getenv('OPENFLOW_HYDRO_MULTICOORD', '1').strip() not in ('0', 'false', 'False')
    extra_coords = (_resolve_watershed_coords(site_id, lat, lon, zones=zones)
                    if multicoord else None)
    if snow_depth_out is not None:
        return fetch_era5_daily(
            lat, lon, start_date, end_date, tz=tz, extra_coords=extra_coords,
            snow_depth_out=snow_depth_out)
    return fetch_era5_daily(lat, lon, start_date, end_date, tz=tz, extra_coords=extra_coords)
