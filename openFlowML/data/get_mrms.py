"""
NOAA MRMS 1-km Hourly Radar QPE (AWS Open Data S3 `noaa-mrms-pds`) — Teacher Channel.

Multi-Radar Multi-Sensor (MRMS) `MultiSensor_QPE_01H_Pass2` on AWS S3 is 100%
FREE, ZERO-AUTH, and has ZERO rate limits, delivering 1-km hourly radar+gauge
convective rainfall intensity across CONUS (2020–present).

Particularly high-impact for **West Virginia / Appalachian flash-flood rivers**
(Gauley, Meadow, Cheat, Big Sandy, Blackwater) and Colorado summer monsoons
where localized 1-hour cloudbursts are smeared out by 9-km ERA5 reanalysis.
Used strictly as a **Teacher-only** privileged encoder channel
(`mrms_precip_max1h`, `mrms_observed`) and distilled into the zero-auth
`OpenFlowStudent`.

Pre-extracted per-station CSVs live in `OPENFLOW_MRMS_SERIES_DIR`
(default `~/.cache/openflow_mrms_series/{SITE_SAFE}.csv`, columns
`Date,mrms_precip_max1h`).
"""

import logging
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MRMS_S3_BASE = "https://noaa-mrms-pds.s3.amazonaws.com"
MRMS_PRODUCT = "CONUS/MultiSensor_QPE_01H_Pass2_00.00"
DEFAULT_SERIES_DIR = os.path.expanduser("~/.cache/openflow_mrms_series")

# CONUS MRMS 0.01 deg (~1 km) bounding box
MRMS_MIN_LAT = 20.0
MRMS_MAX_LAT = 55.0
MRMS_MIN_LON = -130.0
MRMS_MAX_LON = -60.0


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=['Date', 'mrms_precip_max1h'])


def _series_dir(override: Optional[str] = None) -> Optional[str]:
    d = (override or os.getenv('OPENFLOW_MRMS_SERIES_DIR', '')).strip()
    if d:
        return os.path.expanduser(d)
    return DEFAULT_SERIES_DIR if os.path.isdir(DEFAULT_SERIES_DIR) else None


def _site_csv_path(site_id: str, series_dir: Optional[str] = None) -> Optional[str]:
    sdir = _series_dir(series_dir)
    if not sdir:
        return None
    slug = site_id.replace(':', '_').replace('/', '_')
    return os.path.join(sdir, f"{slug}.csv")


def has_preextracted_mrms(site_id: str, series_dir: Optional[str] = None) -> bool:
    p = _site_csv_path(site_id, series_dir)
    return bool(p and os.path.isfile(p))


def is_in_mrms_conus(lat: float, lon: float) -> bool:
    return (MRMS_MIN_LAT <= float(lat) <= MRMS_MAX_LAT) and (MRMS_MIN_LON <= float(lon) <= MRMS_MAX_LON)


def collapse_hourly_mrms_to_daily_max(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse hourly 1-km MRMS QPE (`time_utc`, `precip_1h_mm`) to daily peak
    1-hour convective storm intensity `[Date, mrms_precip_max1h]`.
    """
    if hourly_df is None or hourly_df.empty:
        return _empty()
    df = hourly_df.copy()
    tcol = 'time_utc' if 'time_utc' in df.columns else 'time'
    vcol = 'precip_1h_mm' if 'precip_1h_mm' in df.columns else 'value'
    df['Date'] = pd.to_datetime(df[tcol], utc=True, errors='coerce').dt.strftime('%Y-%m-%d')
    df['val'] = pd.to_numeric(df[vcol], errors='coerce')
    # MRMS uses negative values (-3.0 / -999.0) for missing/no-coverage
    df = df.dropna(subset=['Date', 'val'])
    df = df[df['val'] >= 0.0]
    if df.empty:
        return _empty()
    out = df.groupby('Date', as_index=False)['val'].max().rename(columns={'val': 'mrms_precip_max1h'})
    return out.sort_values('Date').reset_index(drop=True)


def get_mrms_precip(
    site_id: str,
    lat: float,
    lon: float,
    start_date,
    end_date,
    *,
    series_dir: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load pre-extracted daily MRMS 1-km peak 1-hour rainfall intensity (mm/h)
    for `site_id` over `[start_date, end_date]`. Strictly graceful (empty frame)
    when MRMS cache is absent or site is outside CONUS.
    """
    if not is_in_mrms_conus(lat, lon):
        return _empty()
    path = _site_csv_path(site_id, series_dir)
    if not path or not os.path.isfile(path):
        return _empty()
    try:
        df = pd.read_csv(path)
        if df.empty or 'Date' not in df.columns or 'mrms_precip_max1h' not in df.columns:
            return _empty()
        df['Date'] = pd.to_datetime(df['Date']).dt.normalize()
        s0 = pd.Timestamp(start_date).normalize()
        s1 = pd.Timestamp(end_date).normalize()
        df = df[(df['Date'] >= s0) & (df['Date'] <= s1)].copy()
        if df.empty:
            return _empty()
        df['mrms_precip_max1h'] = pd.to_numeric(df['mrms_precip_max1h'], errors='coerce')
        df = df.dropna(subset=['mrms_precip_max1h'])
        df = df[df['mrms_precip_max1h'] >= 0.0].sort_values('Date').reset_index(drop=True)
        df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')
        return df[['Date', 'mrms_precip_max1h']]
    except Exception as e:
        logger.warning("Could not read MRMS cache %s: %s", path, e)
        return _empty()
