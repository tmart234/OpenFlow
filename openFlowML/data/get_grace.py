"""
NASA GRACE / GRACE-FO Terrestrial Water Storage Anomaly (Deep Groundwater) — Teacher Channel.

Reads JPL Tellus Mascon RL06.x liquid water equivalent thickness (`lwe_thickness`,
cm) — a single ~30 MB global NetCDF covering **2002–present** for every river
basin on Earth — using the user's existing NASA Earthdata login during RTX 6000
Ada training ONLY.

Stripped from `OpenFlowStudent` via Asymmetric Distillation so on-device mobile
inference remains 100% **$0 and zero-auth**, while teaching the Student's
Groundwater/Baseflow expert multi-year aquifer depletion and karst recharge
carryover across both the Mountain West and Appalachia (West Virginia).

Pre-extracted per-station CSVs live in `OPENFLOW_GRACE_SERIES_DIR`
(default `~/.cache/openflow_grace_series/{SITE_SAFE}.csv`, columns
`Date,grace_tws_anom`).
"""

import argparse
from datetime import datetime
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_SERIES_DIR = os.path.expanduser("~/.cache/openflow_grace_series")
DEFAULT_NC_DIR = os.path.expanduser("~/.cache/openflow_grace")
GRACE_SHORT_NAME = "TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4"


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=['Date', 'grace_tws_anom'])


def _series_dir(override: Optional[str] = None) -> Optional[str]:
    d = (override or os.getenv('OPENFLOW_GRACE_SERIES_DIR', '')).strip()
    if d:
        return os.path.expanduser(d)
    return DEFAULT_SERIES_DIR if os.path.isdir(DEFAULT_SERIES_DIR) else None


def _site_csv_path(site_id: str, series_dir: Optional[str] = None) -> Optional[str]:
    sdir = _series_dir(series_dir)
    if not sdir:
        return None
    slug = site_id.replace(':', '_').replace('/', '_')
    return os.path.join(sdir, f"{slug}.csv")


def has_preextracted_grace(site_id: str, series_dir: Optional[str] = None) -> bool:
    p = _site_csv_path(site_id, series_dir)
    return bool(p and os.path.isfile(p))


def extract_grace_grid_series(
    lats: np.ndarray,
    lons: np.ndarray,
    dates: pd.DatetimeIndex,
    lwe_3d: np.ndarray,
    points: Dict[str, Tuple[float, float]],
    *,
    scale_factors: Optional[np.ndarray] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Pure helper extracting per-station `[Date, grace_tws_anom]` frames from
    GRACE Mascon grid arrays `(T, n_lat, n_lon)`. Handles both `[0, 360]` and
    `[-180, 180]` longitude conventions cleanly.
    """
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    lon_0_360 = bool(np.nanmax(lon_arr) > 180.0)
    data = np.asarray(lwe_3d, dtype=np.float64)
    sf = np.asarray(scale_factors, dtype=np.float64) if scale_factors is not None else None
    date_strs = pd.DatetimeIndex(dates).strftime('%Y-%m-%d')

    out: Dict[str, pd.DataFrame] = {}
    for sid, (lat, lon) in points.items():
        q_lon = (float(lon) % 360.0) if lon_0_360 else float(lon)
        i_lat = int(np.argmin(np.abs(lat_arr - float(lat))))
        i_lon = int(np.argmin(np.abs(lon_arr - q_lon)))
        vals = data[:, i_lat, i_lon].copy()
        if sf is not None and np.isfinite(sf[i_lat, i_lon]) and sf[i_lat, i_lon] > 0:
            vals = vals * float(sf[i_lat, i_lon])
        ok = np.isfinite(vals) & (np.abs(vals) < 1e4)
        if not ok.any():
            out[sid] = _empty()
            continue
        df = pd.DataFrame({'Date': date_strs[ok], 'grace_tws_anom': vals[ok]})
        df = df.groupby('Date', as_index=False)['grace_tws_anom'].mean().sort_values('Date').reset_index(drop=True)
        out[sid] = df
    return out


def extract_grace_from_netcdf(
    nc_path: str,
    points: Dict[str, Tuple[float, float]],
) -> Dict[str, pd.DataFrame]:
    """Read a downloaded JPL Tellus GRACE/GRACE-FO Mascon NetCDF file for all `points`."""
    import xarray as xr

    with xr.open_dataset(nc_path) as ds:
        var_name = 'lwe_thickness' if 'lwe_thickness' in ds else next(iter(ds.data_vars))
        lat_name = 'lat' if 'lat' in ds.coords else 'latitude'
        lon_name = 'lon' if 'lon' in ds.coords else 'longitude'
        time_name = 'time' if 'time' in ds.coords else 'Date'
        lats = ds[lat_name].values
        lons = ds[lon_name].values
        times = pd.to_datetime(ds[time_name].values)
        lwe = ds[var_name].values
        sf = ds['scale_factor'].values if 'scale_factor' in ds else None
    return extract_grace_grid_series(lats, lons, times, lwe, points, scale_factors=sf)


def get_grace_tws(
    site_id: str,
    lat: float,
    lon: float,
    start_date,
    end_date,
    *,
    series_dir: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load pre-extracted GRACE/GRACE-FO deep water storage anomaly (cm) for `site_id`.
    Returns empty when no pre-extracted GRACE series exists (100% graceful).
    """
    path = _site_csv_path(site_id, series_dir)
    if not path or not os.path.isfile(path):
        return _empty()
    try:
        df = pd.read_csv(path)
        if df.empty or 'Date' not in df.columns or 'grace_tws_anom' not in df.columns:
            return _empty()
        df['Date'] = pd.to_datetime(df['Date']).dt.normalize()
        # Include 45 days before start_date so causal ffill seeds cleanly on day 0
        s0 = pd.Timestamp(start_date).normalize() - pd.Timedelta(days=45)
        s1 = pd.Timestamp(end_date).normalize()
        df = df[(df['Date'] >= s0) & (df['Date'] <= s1)].copy()
        if df.empty:
            return _empty()
        df['grace_tws_anom'] = pd.to_numeric(df['grace_tws_anom'], errors='coerce')
        df = df.dropna(subset=['grace_tws_anom']).sort_values('Date').reset_index(drop=True)
        df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')
        return df[['Date', 'grace_tws_anom']]
    except Exception as e:
        logger.warning("Could not read GRACE cache %s: %s", path, e)
        return _empty()


def prefetch_grace_series(
    points: Dict[str, Tuple[float, float]],
    *,
    nc_path: Optional[str] = None,
    series_dir: str = DEFAULT_SERIES_DIR,
    force: bool = False,
) -> Dict[str, int]:
    """
    Download (once, ~30 MB via `earthaccess`) the global JPL GRACE/GRACE-FO Mascon
    NetCDF and extract per-station `[Date, grace_tws_anom]` CSVs for all `points`.
    Skips download/extraction cleanly when all requested stations are already cached.
    """
    os.makedirs(series_dir, exist_ok=True)
    missing = {sid: pt for sid, pt in points.items() if force or not has_preextracted_grace(sid, series_dir)}
    if not missing:
        return {}
    target_nc = nc_path or os.getenv('OPENFLOW_GRACE_NC_PATH', '').strip() or None
    if not target_nc or not os.path.isfile(target_nc):
        # Reuse any previously downloaded GRACE Mascon NetCDF in DEFAULT_NC_DIR
        if os.path.isdir(DEFAULT_NC_DIR):
            existing_nc = sorted(
                os.path.join(DEFAULT_NC_DIR, fn)
                for fn in os.listdir(DEFAULT_NC_DIR)
                if fn.endswith('.nc') or fn.endswith('.nc4')
            )
            if existing_nc:
                target_nc = existing_nc[-1]
    if not target_nc or not os.path.isfile(target_nc):
        import earthaccess
        os.makedirs(DEFAULT_NC_DIR, exist_ok=True)
        earthaccess.login(strategy='environment')
        results = earthaccess.search_data(short_name=GRACE_SHORT_NAME)
        if not results:
            results = earthaccess.search_data(short_name="TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.1_V3")
        if not results:
            raise RuntimeError("No NASA GRACE/GRACE-FO Mascon granule found via earthaccess")
        files = earthaccess.download(results[:1], local_path=DEFAULT_NC_DIR)
        target_nc = str(files[0])

    extracted = extract_grace_from_netcdf(target_nc, missing)
    counts: Dict[str, int] = {}
    for sid, df in extracted.items():
        if df.empty:
            continue
        p = _site_csv_path(sid, series_dir)
        df.to_csv(p, index=False)
        counts[sid] = len(df)
    return counts


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    parser = argparse.ArgumentParser(description='Prefetch NASA GRACE/GRACE-FO deep groundwater anomaly (Teacher channel)')
    parser.add_argument('--site-ids', required=True)
    parser.add_argument('--series-dir', default=DEFAULT_SERIES_DIR)
    parser.add_argument('--nc-path', default=None)
    args = parser.parse_args()
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import combine_data
    import ml_inference
    sids = combine_data.get_site_ids(args.site_ids)
    pts = {}
    for sid in sids:
        try:
            c = ml_inference._coords(sid)
            pts[sid] = (c['lat'], c['lon'])
        except Exception:
            pass
    res = prefetch_grace_series(pts, nc_path=args.nc_path, series_dir=args.series_dir)
    logger.info("Prefetched GRACE-FO groundwater series for %d stations into %s", len(res), args.series_dir)
