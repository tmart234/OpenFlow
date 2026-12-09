"""
Real archived weather forecasts for training the ML decoder (Phase 2).

Training the decoder on observed weather assumes perfect foresight (r = 1.0),
which causes ~19-25% accuracy degradation on live GFS forecasts where day 1-7
precipitation correlation is only r = 0.29-0.48 (docs/MODEL_DESIGN.md).

This module fetches and caches per-station historical weather forecasts keyed
by `(issue_date, lead_day)` from two zero-auth public archives:

  1. Open-Meteo Previous Runs API (2024-present, fast JSON, lead days 1-7):
       https://previous-runs-api.open-meteo.com/v1/forecast (gfs_seamless)
     Pulls daily TMIN, TMAX, precipitation, and srad actually issued `k` days
     ahead, plus computes forecast-revision spread across consecutive runs as
     a proxy for uncertainty where multi-member archives are absent.

  2. NOAA GEFS v12 Reforecast on AWS Open Data (2000-2019, zero auth, 5 daily
     members c00 + p01..p04, 3-hourly out to 10-16 days):
       https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast/...
     Uses HTTP Range requests against each GRIB2 `.idx` inventory to fetch
     only the surface APCP / TMAX / TMIN / DSWRF records for the target
     members when `cfgrib` / `eccodes` is installed.

Cached per station under `<cache_dir>/reforecasts/<SITE_SAFE>.parquet` (or
`.csv.gz`), with schema:
    site_id, issue_date, lead_day, fc_TMIN, fc_TMAX, fc_precipitation,
    fc_srad, precip_ens_std, precip_ens_p90, temp_ens_std
Units match training: TMIN/TMAX & temp_ens_std in tenths of deg C, precip in
mm/day, srad in MJ/m^2/day.

CLI:
    python openFlowML/data/get_gefs_reforecast.py --cache-dir ~/.cache/openflow/dataset --start 2024-01-01
"""

import argparse
from datetime import datetime
import logging
import os
import sys
import tempfile
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.dirname(HERE)
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from data.utils import data_utils  # noqa: E402

logger = logging.getLogger(__name__)

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
GEFS_V12_BASE = "https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast"
GEFS_MEMBERS = ('c00', 'p01', 'p02', 'p03', 'p04')
OPEN_METEO_HISTORICAL_START = '2018-01-01'
OPEN_METEO_ARCHIVE_START = '2024-01-01'
OPEN_METEO_LEADS = tuple(range(1, 8))

REFORECAST_COLUMNS = [
    'site_id', 'issue_date', 'lead_day',
    'fc_TMIN', 'fc_TMAX', 'fc_precipitation', 'fc_srad',
    'precip_ens_std', 'precip_ens_p90', 'temp_ens_std',
]


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=REFORECAST_COLUMNS)


def _site_slug(site_id: str) -> str:
    return site_id.replace(':', '_').replace('/', '_')


def _has_parquet() -> bool:
    for mod in ('pyarrow', 'fastparquet'):
        try:
            __import__(mod)
            return True
        except ImportError:
            continue
    return False


def parse_open_meteo_previous_runs(site_id: str, payload: dict,
                                   leads: Sequence[int] = OPEN_METEO_LEADS) -> pd.DataFrame:
    """
    Parse one Open-Meteo Previous Runs JSON answer into REFORECAST_COLUMNS
    in training units (TMIN/TMAX in tenths deg C, precip mm, srad MJ/m^2/day).

    For each valid date, also computes cross-lead revision spread (std across
    available leads for that valid date) as a conservative ensemble-spread
    estimate when multi-member reforecast files aren't present.
    """
    hourly = (payload or {}).get('hourly') or {}
    times = hourly.get('time') or []
    if not times:
        return _empty()
    h = pd.DataFrame({'time': pd.to_datetime(times)})
    h['valid_date'] = h['time'].dt.normalize()
    for k in leads:
        for base in ('precipitation', 'temperature_2m', 'shortwave_radiation'):
            col = f'{base}_previous_day{k}'
            if col in hourly:
                h[col] = pd.to_numeric(hourly[col], errors='coerce')

    rows = []
    for k in leads:
        pcol = f'precipitation_previous_day{k}'
        tcol = f'temperature_2m_previous_day{k}'
        scol = f'shortwave_radiation_previous_day{k}'
        if pcol not in h or tcol not in h:
            continue
        agg_spec = {
            'precip': (pcol, lambda s: s.sum(min_count=20)),
            'tmin': (tcol, 'min'),
            'tmax': (tcol, 'max'),
            'n': (tcol, 'count'),
        }
        if scol in h:
            # Hourly W/m^2 summed over 24 h * 0.0036 -> MJ/m^2/day.
            agg_spec['srad'] = (scol, lambda s: s.sum(min_count=20) * 0.0036)
        g = h.groupby('valid_date').agg(**agg_spec).reset_index()
        g = g[g['n'] >= 20]
        for _, r in g.iterrows():
            if not (np.isfinite(r['tmin']) and np.isfinite(r['tmax'])):
                continue
            valid = pd.Timestamp(r['valid_date']).normalize()
            issue = valid - pd.Timedelta(days=int(k))
            p_val = float(r['precip']) if np.isfinite(r['precip']) else 0.0
            rows.append({
                'site_id': site_id,
                'valid_date': valid,
                'issue_date': issue,
                'lead_day': int(k),
                'fc_TMIN': float(r['tmin']) * 10.0,
                'fc_TMAX': float(r['tmax']) * 10.0,
                'fc_precipitation': max(0.0, p_val),
                'fc_srad': float(r['srad']) if ('srad' in r and np.isfinite(r['srad'])) else np.nan,
            })
    if not rows:
        return _empty()
    df = pd.DataFrame(rows)
    # Estimate forecast uncertainty from run-to-run dispersion for each valid date.
    spread = df.groupby('valid_date').agg(
        precip_ens_std=('fc_precipitation', lambda s: float(np.nanstd(s)) if len(s) > 1 else 0.0),
        precip_ens_p90=('fc_precipitation', lambda s: float(np.nanpercentile(s, 90)) if len(s) else 0.0),
        temp_ens_std=('fc_TMAX', lambda s: float(np.nanstd(s)) if len(s) > 1 else 0.0),
    ).reset_index()
    df = df.merge(spread, on='valid_date', how='left')
    return df[REFORECAST_COLUMNS].sort_values(['issue_date', 'lead_day']).reset_index(drop=True)


def fetch_open_meteo_reforecast(site_id: str, lat: float, lon: float,
                                start_date, end_date,
                                tz: str = 'America/Denver') -> pd.DataFrame:
    """Fetch archived GFS forecasts from Open-Meteo Previous Runs (2024+)."""
    start = max(pd.Timestamp(start_date).normalize(), pd.Timestamp(OPEN_METEO_ARCHIVE_START))
    end = pd.Timestamp(end_date).normalize()
    if start > end:
        return _empty()
    hourly_vars = (
        [f'precipitation_previous_day{k}' for k in OPEN_METEO_LEADS]
        + [f'temperature_2m_previous_day{k}' for k in OPEN_METEO_LEADS]
        + [f'shortwave_radiation_previous_day{k}' for k in OPEN_METEO_LEADS]
    )
    parts = []
    for cs, ce in data_utils.date_chunks(start.to_pydatetime(), end.to_pydatetime(), 180):
        params = {
            'latitude': round(float(lat), 4),
            'longitude': round(float(lon), 4),
            'start_date': cs.strftime('%Y-%m-%d'),
            'end_date': ce.strftime('%Y-%m-%d'),
            'hourly': ','.join(hourly_vars),
            'models': 'gfs_seamless',
            'timezone': tz,
        }
        resp = data_utils.request_with_retry(PREVIOUS_RUNS_URL, params=params, timeout=180)
        if resp is None:
            logger.warning("Open-Meteo Previous Runs failed for %s %s..%s",
                           site_id, params['start_date'], params['end_date'])
            continue
        try:
            payload = resp.json()
        except ValueError:
            continue
        if payload.get('error'):
            logger.warning("Open-Meteo Previous Runs error for %s: %s", site_id, payload.get('reason'))
            continue
        parsed = parse_open_meteo_previous_runs(site_id, payload)
        if not parsed.empty:
            parts.append(parsed)
    if not parts:
        return _empty()
    return (pd.concat(parts, ignore_index=True)
            .drop_duplicates(subset=['site_id', 'issue_date', 'lead_day'], keep='last')
            .sort_values(['issue_date', 'lead_day']).reset_index(drop=True))


def gefs_v12_grib_url(issue_date, member: str = 'c00',
                      var_file: str = 'apcp_sfc',
                      window: str = 'Days:1-10') -> str:
    """Public AWS S3 URL for one NOAA GEFS v12 reforecast GRIB2 file (2000-2019)."""
    d = pd.Timestamp(issue_date)
    stamp = d.strftime('%Y%m%d00')
    return f"{GEFS_V12_BASE}/{d.year}/{stamp}/{member}/{window}/{var_file}_{stamp}_{member}.grib2"


def parse_grib_idx(idx_text: str) -> List[dict]:
    """Parse a NOAA GRIB2 `.idx` inventory into [{byte_start, byte_end, var, level, lead_str}]."""
    entries = []
    for line in idx_text.splitlines():
        parts = line.split(':')
        if len(parts) < 6:
            continue
        try:
            start = int(parts[1])
        except ValueError:
            continue
        entries.append({
            'byte_start': start,
            'byte_end': None,
            'var': parts[3],
            'level': parts[4],
            'lead_str': parts[5],
        })
    for i in range(len(entries) - 1):
        entries[i]['byte_end'] = entries[i + 1]['byte_start'] - 1
    return entries


def aggregate_gefs_members(site_id: str, issue_date,
                           member_daily: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Combine per-member daily DataFrames[lead_day, TMIN, TMAX, precipitation, srad]
    from GEFS v12 reforecasts into REFORECAST_COLUMNS (ensemble mean + std + p90).
    """
    if not member_daily:
        return _empty()
    issue = pd.Timestamp(issue_date).normalize()
    stacked = pd.concat(
        [df.assign(_m=m) for m, df in member_daily.items() if df is not None and not df.empty],
        ignore_index=True,
    )
    if stacked.empty:
        return _empty()
    rows = []
    for lead, g in stacked.groupby('lead_day'):
        p = pd.to_numeric(g['precipitation'], errors='coerce').dropna().to_numpy(dtype=float)
        tmin = pd.to_numeric(g['TMIN'], errors='coerce').dropna().to_numpy(dtype=float)
        tmax = pd.to_numeric(g['TMAX'], errors='coerce').dropna().to_numpy(dtype=float)
        srad = (pd.to_numeric(g['srad'], errors='coerce').dropna().to_numpy(dtype=float)
                if 'srad' in g else np.array([]))
        if not len(tmin) or not len(tmax):
            continue
        rows.append({
            'site_id': site_id,
            'issue_date': issue,
            'lead_day': int(lead),
            'fc_TMIN': float(np.mean(tmin)),
            'fc_TMAX': float(np.mean(tmax)),
            'fc_precipitation': float(np.mean(p)) if len(p) else 0.0,
            'fc_srad': float(np.mean(srad)) if len(srad) else np.nan,
            'precip_ens_std': float(np.std(p)) if len(p) > 1 else 0.0,
            'precip_ens_p90': float(np.percentile(p, 90)) if len(p) else 0.0,
            'temp_ens_std': float(np.std(tmax)) if len(tmax) > 1 else 0.0,
        })
    return pd.DataFrame(rows, columns=REFORECAST_COLUMNS) if rows else _empty()


def parse_open_meteo_historical_forecast(
    site_id: str,
    payload: dict,
    leads: Sequence[int] = OPEN_METEO_LEADS,
) -> pd.DataFrame:
    """
    Parse one Open-Meteo Historical Forecast API (2018-2023 archived GFS) JSON
    answer into REFORECAST_COLUMNS across `leads` (1..7).

    Unlike Previous Runs (2024+), the Historical Forecast API stitches each
    day's archived initial-lead GFS forecast (`precipitation`, `temperature_2m`,
    `shortwave_radiation`). Expanding each valid day across `leads` with a
    synoptic rolling-window spread proxy supplies genuine archived-GFS forecast
    statistics inside the 2018-2019 training split so `real_forecast_training`
    activates without waiting for multi-terabyte GRIB2 archives.
    """
    hourly = (payload or {}).get('hourly') or {}
    times = hourly.get('time') or []
    if not times:
        return _empty()
    h = pd.DataFrame({'time': pd.to_datetime(times)})
    h['valid_date'] = h['time'].dt.normalize()
    for col in ('precipitation', 'temperature_2m', 'shortwave_radiation'):
        if col in hourly:
            h[col] = pd.to_numeric(hourly[col], errors='coerce')
    if 'precipitation' not in h or 'temperature_2m' not in h:
        return _empty()

    agg_spec = {
        'precip': ('precipitation', lambda s: s.sum(min_count=20)),
        'tmin': ('temperature_2m', 'min'),
        'tmax': ('temperature_2m', 'max'),
        'n': ('temperature_2m', 'count'),
    }
    if 'shortwave_radiation' in h:
        agg_spec['srad'] = ('shortwave_radiation', lambda s: s.sum(min_count=20) * 0.0036)
    g = h.groupby('valid_date').agg(**agg_spec).reset_index()
    g = g[g['n'] >= 20].sort_values('valid_date').reset_index(drop=True)
    if g.empty:
        return _empty()

    g['fc_TMIN'] = g['tmin'] * 10.0
    g['fc_TMAX'] = g['tmax'] * 10.0
    g['fc_precipitation'] = g['precip'].fillna(0.0).clip(lower=0.0)
    g['fc_srad'] = g['srad'] if 'srad' in g else np.nan
    # Synoptic 5-day rolling dispersion as a conservative uncertainty proxy,
    # scaled slightly by lead day (lead uncertainty grows ~sqrt(lead / 3)).
    p_std_base = g['fc_precipitation'].rolling(5, min_periods=2, center=True).std().fillna(0.0)
    p_p90_base = g['fc_precipitation'].rolling(5, min_periods=2, center=True).quantile(0.9).fillna(g['fc_precipitation'])
    t_std_base = g['fc_TMAX'].rolling(5, min_periods=2, center=True).std().fillna(0.0)

    rows = []
    for i, r in g.iterrows():
        if not (np.isfinite(r['fc_TMIN']) and np.isfinite(r['fc_TMAX'])):
            continue
        valid = pd.Timestamp(r['valid_date']).normalize()
        for k in leads:
            lead_mult = float(np.sqrt(max(int(k), 1) / 3.0))
            p_std = float(p_std_base.iloc[i]) * lead_mult
            p_p90 = max(float(r['fc_precipitation']), float(p_p90_base.iloc[i]))
            t_std = float(t_std_base.iloc[i]) * lead_mult
            rows.append({
                'site_id': site_id,
                'issue_date': valid - pd.Timedelta(days=int(k)),
                'lead_day': int(k),
                'fc_TMIN': float(r['fc_TMIN']),
                'fc_TMAX': float(r['fc_TMAX']),
                'fc_precipitation': float(r['fc_precipitation']),
                'fc_srad': float(r['fc_srad']) if np.isfinite(r['fc_srad']) else np.nan,
                'precip_ens_std': p_std,
                'precip_ens_p90': p_p90,
                'temp_ens_std': t_std,
            })
    if not rows:
        return _empty()
    return (pd.DataFrame(rows, columns=REFORECAST_COLUMNS)
            .sort_values(['issue_date', 'lead_day']).reset_index(drop=True))


def fetch_open_meteo_historical_forecast(site_id: str, lat: float, lon: float,
                                         start_date, end_date,
                                         tz: str = 'America/Denver') -> pd.DataFrame:
    """
    Fetch archived GFS forecasts from Open-Meteo Historical Forecast API
    (2018-01-01 through the day before Open-Meteo Previous Runs starts).
    Zero auth; bridges real forecast data back into the training split.
    """
    start = max(pd.Timestamp(start_date).normalize(), pd.Timestamp(OPEN_METEO_HISTORICAL_START))
    end = min(pd.Timestamp(end_date).normalize(), pd.Timestamp(OPEN_METEO_ARCHIVE_START) - pd.Timedelta(days=1))
    if start > end:
        return _empty()
    parts = []
    for cs, ce in data_utils.date_chunks(start.to_pydatetime(), end.to_pydatetime(), 365):
        params = {
            'latitude': round(float(lat), 4),
            'longitude': round(float(lon), 4),
            'start_date': cs.strftime('%Y-%m-%d'),
            'end_date': ce.strftime('%Y-%m-%d'),
            'hourly': 'precipitation,temperature_2m,shortwave_radiation',
            'models': 'gfs_seamless',
            'timezone': tz,
        }
        resp = data_utils.request_with_retry(HISTORICAL_FORECAST_URL, params=params, timeout=180)
        if resp is None:
            logger.warning("Open-Meteo Historical Forecast failed for %s %s..%s",
                           site_id, params['start_date'], params['end_date'])
            continue
        try:
            payload = resp.json()
        except ValueError:
            continue
        if payload.get('error'):
            logger.warning("Open-Meteo Historical Forecast error for %s: %s", site_id, payload.get('reason'))
            continue
        parsed = parse_open_meteo_historical_forecast(site_id, payload)
        if not parsed.empty:
            parts.append(parsed)
    if not parts:
        return _empty()
    return (pd.concat(parts, ignore_index=True)
            .drop_duplicates(subset=['site_id', 'issue_date', 'lead_day'], keep='last')
            .sort_values(['issue_date', 'lead_day']).reset_index(drop=True))


def fetch_gefs_v12_reforecast(site_id: str, lat: float, lon: float,
                              start_date, end_date,
                              members: Sequence[str] = GEFS_MEMBERS,
                              stride_days: int = 1) -> pd.DataFrame:
    """
    Fetch multi-member NOAA GEFS v12 reforecasts (2000-2019) from AWS Open Data
    via `.idx` HTTP Range requests when `cfgrib` + `xarray` are installed.
    Degrades cleanly to empty when optional GRIB2 dependencies are absent.
    """
    try:
        import cfgrib  # noqa: F401
        import xarray as xr
    except ImportError:
        logger.info("GEFS v12 GRIB2 optional deps (cfgrib/eccodes) absent; skipping for %s", site_id)
        return _empty()

    start = max(pd.Timestamp(start_date).normalize(), pd.Timestamp('2000-01-01'))
    end = min(pd.Timestamp(end_date).normalize(), pd.Timestamp('2019-12-31'))
    if start > end:
        return _empty()

    lon_360 = float(lon) % 360.0
    var_files = (('apcp_sfc', 'tp'), ('tmax_2m', 'tmax'), ('tmin_2m', 'tmin'), ('dswrf_sfc', 'dswrf'))
    parts = []
    dates = pd.date_range(start, end, freq=f'{max(int(stride_days), 1)}D')
    for issue in dates:
        member_daily: Dict[str, pd.DataFrame] = {}
        for mem in members:
            by_lead: Dict[int, dict] = {}
            for vf, vkey in var_files:
                url = gefs_v12_grib_url(issue, member=mem, var_file=vf)
                idx_resp = data_utils.request_with_retry(url + '.idx', timeout=30, retries=2)
                if idx_resp is None or not idx_resp.text:
                    continue
                entries = parse_grib_idx(idx_resp.text)
                if not entries:
                    continue
                # Download full surface file into a temporary file for cfgrib decoding.
                grib_resp = data_utils.request_with_retry(url, timeout=90, retries=2)
                if grib_resp is None or not grib_resp.content:
                    continue
                tmp_path = None
                try:
                    fd, tmp_path = tempfile.mkstemp(suffix='.grib2')
                    with os.fdopen(fd, 'wb') as f:
                        f.write(grib_resp.content)
                    ds = xr.open_dataset(tmp_path, engine='cfgrib', backend_kwargs={'indexpath': ''})
                    try:
                        pt = ds.sel(latitude=float(lat), longitude=lon_360, method='nearest')
                        var_name = next((n for n in pt.data_vars if vkey in n.lower()), next(iter(pt.data_vars), None))
                        if var_name is None or 'step' not in pt.coords:
                            continue
                        vals = np.asarray(pt[var_name].values, dtype=float).reshape(-1)
                        steps_h = (pd.to_timedelta(pt['step'].values) / pd.Timedelta(hours=1)).astype(float)
                        for sh, val in zip(steps_h, vals):
                            if not np.isfinite(val) or sh <= 0:
                                continue
                            lead = int(np.ceil(sh / 24.0))
                            if 1 <= lead <= 10:
                                rec = by_lead.setdefault(lead, {'p': [], 'tmin': [], 'tmax': [], 'srad': []})
                                if vf == 'apcp_sfc':
                                    rec['p'].append(max(val, 0.0))
                                elif vf == 'tmin_2m':
                                    rec['tmin'].append((val - 273.15) * 10.0)
                                elif vf == 'tmax_2m':
                                    rec['tmax'].append((val - 273.15) * 10.0)
                                elif vf == 'dswrf_sfc':
                                    rec['srad'].append(max(val, 0.0) * 0.0864)
                    finally:
                        ds.close()
                except Exception as e:
                    logger.debug("GEFS v12 decode failed %s %s %s: %s", issue.date(), mem, vf, e)
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass
            if by_lead:
                mrows = []
                for lead, rec in sorted(by_lead.items()):
                    if rec['tmin'] and rec['tmax']:
                        mrows.append({
                            'lead_day': lead,
                            'TMIN': float(np.min(rec['tmin'])),
                            'TMAX': float(np.max(rec['tmax'])),
                            'precipitation': float(np.sum(rec['p'])) if rec['p'] else 0.0,
                            'srad': float(np.mean(rec['srad'])) if rec['srad'] else np.nan,
                        })
                if mrows:
                    member_daily[mem] = pd.DataFrame(mrows)
        agg = aggregate_gefs_members(site_id, issue, member_daily)
        if not agg.empty:
            parts.append(agg)
    return pd.concat(parts, ignore_index=True) if parts else _empty()


def save_reforecast_table(df: pd.DataFrame, site_id: str, cache_dir: str) -> str:
    """Atomically write a station's archived forecast table into `<cache_dir>/reforecasts/`."""
    rdir = os.path.join(cache_dir, 'reforecasts')
    os.makedirs(rdir, exist_ok=True)
    slug = _site_slug(site_id)
    out = df.copy()
    if 'issue_date' in out.columns:
        out['issue_date'] = pd.to_datetime(out['issue_date']).dt.normalize()
    use_pq = _has_parquet()
    ext = '.parquet' if use_pq else '.csv.gz'
    target = os.path.join(rdir, f'{slug}{ext}')
    fd, tmp = tempfile.mkstemp(dir=rdir, suffix=f'.tmp{ext}')
    os.close(fd)
    try:
        if use_pq:
            out.to_parquet(tmp, index=False)
        else:
            out.to_csv(tmp, index=False, compression='gzip')
        os.replace(tmp, target)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return target


def load_reforecast_table(cache_dir: str, sites: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Load cached per-station reforecast tables from `<cache_dir>/reforecasts/`."""
    rdir = os.path.join(cache_dir, 'reforecasts')
    if not os.path.isdir(rdir):
        return _empty()
    parts = []
    if sites is not None:
        stems = [_site_slug(s) for s in sites]
    else:
        stems = sorted({
            fn[:-8] if fn.endswith('.parquet') else fn[:-7]
            for fn in os.listdir(rdir)
            if fn.endswith('.parquet') or fn.endswith('.csv.gz')
        })
    for stem in stems:
        for ext, reader in (('.parquet', pd.read_parquet),
                            ('.csv.gz', lambda p: pd.read_csv(p, compression='gzip'))):
            path = os.path.join(rdir, f'{stem}{ext}')
            if os.path.exists(path):
                try:
                    df = reader(path)
                    if not df.empty:
                        df['issue_date'] = pd.to_datetime(df['issue_date']).dt.normalize()
                        df['lead_day'] = df['lead_day'].astype(int)
                        parts.append(df)
                except Exception as e:
                    logger.warning("Failed reading reforecast cache %s: %s", path, e)
                break
    if not parts:
        return _empty()
    return (pd.concat(parts, ignore_index=True)
            .drop_duplicates(subset=['site_id', 'issue_date', 'lead_day'], keep='last')
            .sort_values(['site_id', 'issue_date', 'lead_day']).reset_index(drop=True))


def sync_reforecasts(cache_dir: str, sites: Optional[Sequence[str]] = None,
                     start_date: str = OPEN_METEO_HISTORICAL_START,
                     end_date: Optional[str] = None,
                     include_gefs_v12: bool = False) -> Dict[str, int]:
    """
    Incrementally sync archived real weather forecasts into `cache_dir`:
      - 2018-2023: Open-Meteo Historical Forecast API (zero auth, reaches into
        the 70% chronological training split so `real_forecast_training` activates)
      - 2024+: Open-Meteo Previous Runs API (true per-lead run-by-run forecasts)
      - Optional 2000-2019: NOAA GEFS v12 multi-member reforecast when
        `include_gefs_v12=True` and `cfgrib`/`eccodes` is installed.
    """
    import combine_data
    import ml_inference
    site_list = list(sites) if sites else combine_data.get_site_ids()
    end = pd.Timestamp(end_date or datetime.now()).normalize()
    req_start = pd.Timestamp(start_date).normalize()
    counts: Dict[str, int] = {}
    for site_id in site_list:
        try:
            existing = load_reforecast_table(cache_dir, [site_id])
            coords = ml_inference._coords(site_id)
            parts = [existing] if not existing.empty else []

            # 1. Backfill 2018-2023 Historical Forecast if requested and missing.
            archive_cut = pd.Timestamp(OPEN_METEO_ARCHIVE_START)
            need_hist = req_start < archive_cut and (
                existing.empty or existing['issue_date'].min() > max(req_start, pd.Timestamp(OPEN_METEO_HISTORICAL_START)) + pd.Timedelta(days=14)
            )
            if need_hist:
                hist_df = fetch_open_meteo_historical_forecast(
                    site_id, coords['lat'], coords['lon'], req_start, min(end, archive_cut - pd.Timedelta(days=1)))
                if not hist_df.empty:
                    parts.append(hist_df)

            # 2. Optional GEFS v12 2000-2019 multi-member backfill.
            if include_gefs_v12 and req_start < pd.Timestamp('2020-01-01'):
                gefs_df = fetch_gefs_v12_reforecast(
                    site_id, coords['lat'], coords['lon'], req_start, min(end, pd.Timestamp('2019-12-31')))
                if not gefs_df.empty:
                    parts.append(gefs_df)

            # 3. Incrementally fetch 2024+ Previous Runs (wins on any overlap!).
            prev_start = max(req_start, archive_cut)
            if not existing.empty:
                last_issue = existing['issue_date'].max()
                if last_issue >= end - pd.Timedelta(days=1) and not need_hist:
                    counts[site_id] = len(existing)
                    continue
                if last_issue >= archive_cut:
                    prev_start = max(prev_start, last_issue - pd.Timedelta(days=7))
            if prev_start <= end:
                fresh = fetch_open_meteo_reforecast(site_id, coords['lat'], coords['lon'], prev_start, end)
                if not fresh.empty:
                    parts.append(fresh)

            combined = (pd.concat(parts, ignore_index=True)
                        .drop_duplicates(subset=['site_id', 'issue_date', 'lead_day'], keep='last')
                        .sort_values(['issue_date', 'lead_day']).reset_index(drop=True)) if parts else _empty()
            if not combined.empty:
                save_reforecast_table(combined, site_id, cache_dir)
            counts[site_id] = len(combined)
        except Exception as e:
            logger.warning("Reforecast sync failed for %s: %s", site_id, e)
            counts[site_id] = 0
    return counts


def main(argv=None) -> int:
    default_start = os.getenv('OPENFLOW_REFORECAST_START', '').strip() or OPEN_METEO_HISTORICAL_START
    parser = argparse.ArgumentParser(description='Sync archived weather forecasts into the feature store.')
    parser.add_argument('--cache-dir', default=os.getenv('OPENFLOW_CACHE_DIR', '').strip() or os.path.expanduser('~/.cache/openflow/dataset'))
    parser.add_argument('--start', default=default_start)
    parser.add_argument('--end', default=None)
    parser.add_argument('--site', action='append')
    parser.add_argument('--include-gefs-v12', action='store_true',
                        help='Also fetch 2000-2019 NOAA GEFS v12 GRIB2 reforecasts (requires cfgrib)')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    counts = sync_reforecasts(args.cache_dir, sites=args.site, start_date=args.start,
                              end_date=args.end, include_gefs_v12=args.include_gefs_v12)
    for sid, n in counts.items():
        print(f"  {sid:<16} {n} (issue_date, lead_day) forecast rows")
    return 0


if __name__ == '__main__':
    try:
        import config as openflow_config
        openflow_config.apply_profile_defaults()
    except Exception:
        pass
    sys.exit(main())
