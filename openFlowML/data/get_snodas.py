"""
NOAA SNODAS 1-km Daily CONUS Snow Water Equivalent (SWE) — Training-Only Teacher Channel.

SNODAS (`noaadata.apps.nsidc.org/NOAA/G02158/masked/`) is 100% FREE and
ZERO-AUTH, providing 1-km assimilated snowpack SWE (product code `1034`, mm)
across CONUS (2003–present) — far sharper than 9-km ERA5 snow depth in steep
Colorado/Western alpine watersheds and high-elevation West Virginia basins
(Shavers Fork, Cheat, Blackwater).

Used strictly as a **Teacher-only** privileged encoder channel (`snodas_swe`,
`snodas_observed`) during RTX 6000 Ada training and stripped from
`OpenFlowStudent` via Asymmetric Distillation so on-device mobile inference
stays lightweight, $0, and zero-auth.

Pre-extracted per-station CSVs live in `OPENFLOW_SNODAS_SERIES_DIR`
(default `~/.cache/openflow_snodas_series/{SITE_SAFE}.csv`, columns
`Date,snodas_swe`). Run one-pass batch extraction across all sites with:
    python openFlowML/data/get_snodas.py --prefetch --site-ids .github/site_ids_regional.txt
"""

import argparse
from datetime import date, datetime, timedelta
import gzip
import io
import logging
import os
import tarfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SNODAS_BASE_URL = "https://noaadata.apps.nsidc.org/NOAA/G02158/masked"
DEFAULT_SERIES_DIR = os.path.expanduser("~/.cache/openflow_snodas_series")

# Masked CONUS SNODAS grid parameters (product 1034 = SWE, int16 big-endian, mm, nodata = -9999)
SNODAS_NCOLS = 6935
SNODAS_NROWS = 3351
SNODAS_MIN_LON = -124.73333333333333
SNODAS_MAX_LON = -66.94166666666667
SNODAS_MIN_LAT = 24.95
SNODAS_MAX_LAT = 52.875
SNODAS_NODATA = -9999

MONTH_NAMES = (
    "01_Jan", "02_Feb", "03_Mar", "04_Apr", "05_May", "06_Jun",
    "07_Jul", "08_Aug", "09_Sep", "10_Oct", "11_Nov", "12_Dec",
)


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=['Date', 'snodas_swe'])


def _series_dir(override: Optional[str] = None) -> Optional[str]:
    d = (override or os.getenv('OPENFLOW_SNODAS_SERIES_DIR', '')).strip()
    if d:
        return os.path.expanduser(d)
    return DEFAULT_SERIES_DIR if os.path.isdir(DEFAULT_SERIES_DIR) else None


def _site_csv_path(site_id: str, series_dir: Optional[str] = None) -> Optional[str]:
    sdir = _series_dir(series_dir)
    if not sdir:
        return None
    slug = site_id.replace(':', '_').replace('/', '_')
    return os.path.join(sdir, f"{slug}.csv")


def has_preextracted_snodas(site_id: str, series_dir: Optional[str] = None) -> bool:
    p = _site_csv_path(site_id, series_dir)
    return bool(p and os.path.isfile(p))


def latlon_to_snodas_rc(
    lat: float,
    lon: float,
    *,
    nrows: int = SNODAS_NROWS,
    ncols: int = SNODAS_NCOLS,
) -> Optional[Tuple[int, int]]:
    """Map WGS84 `(lat, lon)` to `(row, col)` on the masked CONUS 1-km SNODAS grid."""
    if not (SNODAS_MIN_LAT <= float(lat) <= SNODAS_MAX_LAT and SNODAS_MIN_LON <= float(lon) <= SNODAS_MAX_LON):
        return None
    dlat = (SNODAS_MAX_LAT - SNODAS_MIN_LAT) / float(nrows)
    dlon = (SNODAS_MAX_LON - SNODAS_MIN_LON) / float(ncols)
    row = int(np.clip((SNODAS_MAX_LAT - float(lat)) / dlat, 0, nrows - 1))
    col = int(np.clip((float(lon) - SNODAS_MIN_LON) / dlon, 0, ncols - 1))
    return row, col


def parse_snodas_swe_at_points(
    raw_bytes: bytes,
    points: Dict[str, Tuple[float, float]],
    *,
    nrows: int = SNODAS_NROWS,
    ncols: int = SNODAS_NCOLS,
) -> Dict[str, Optional[float]]:
    """
    Extract SWE (mm) at multiple `(lat, lon)` points from an uncompressed
    big-endian int16 SNODAS product-1034 `.dat` buffer in O(|points|) memory.
    """
    expected_bytes = int(nrows) * int(ncols) * 2
    if len(raw_bytes) < expected_bytes:
        return {sid: None for sid in points}
    grid = np.frombuffer(raw_bytes, dtype='>i2', count=int(nrows) * int(ncols)).reshape((int(nrows), int(ncols)))
    out: Dict[str, Optional[float]] = {}
    for sid, (lat, lon) in points.items():
        rc = latlon_to_snodas_rc(lat, lon, nrows=nrows, ncols=ncols)
        if rc is None:
            out[sid] = None
            continue
        r, c = rc
        # 3x3 neighborhood median around the gauge point to suppress single-cell noise
        r0, r1 = max(0, r - 1), min(nrows, r + 2)
        c0, c1 = max(0, c - 1), min(ncols, c + 2)
        patch = grid[r0:r1, c0:c1]
        valid = patch[(patch != SNODAS_NODATA) & (patch >= 0)]
        out[sid] = float(np.median(valid)) if len(valid) else None
    return out


def extract_swe_from_tar_bytes(tar_bytes: bytes, points: Dict[str, Tuple[float, float]]) -> Dict[str, Optional[float]]:
    """Extract product-1034 SWE values for `points` from a daily `SNODAS_YYYYMMDD.tar` payload."""
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode='r:*') as tf:
            for member in tf.getmembers():
                nm = member.name
                # Product 1034 = Snow Water Equivalent (.dat.gz)
                if '1034' in nm and nm.endswith('.dat.gz'):
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw = gzip.decompress(fobj.read())
                    return parse_snodas_swe_at_points(raw, points)
    except Exception as e:
        logger.debug("SNODAS tar parse failed: %s", e)
    return {sid: None for sid in points}


def get_snodas_swe(
    site_id: str,
    lat: float,
    lon: float,
    start_date,
    end_date,
    *,
    series_dir: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load pre-extracted daily 1-km SNODAS SWE (mm) for `site_id` over `[start_date, end_date]`.
    Returns an empty frame when SNODAS has not been pre-extracted for this site or
    the site lies outside CONUS.
    """
    if latlon_to_snodas_rc(lat, lon) is None:
        return _empty()
    path = _site_csv_path(site_id, series_dir)
    if not path or not os.path.isfile(path):
        return _empty()
    try:
        df = pd.read_csv(path)
        if df.empty or 'Date' not in df.columns or 'snodas_swe' not in df.columns:
            return _empty()
        df['Date'] = pd.to_datetime(df['Date']).dt.normalize()
        s0 = pd.Timestamp(start_date).normalize()
        s1 = pd.Timestamp(end_date).normalize()
        df = df[(df['Date'] >= s0) & (df['Date'] <= s1)].copy()
        if df.empty:
            return _empty()
        df['snodas_swe'] = pd.to_numeric(df['snodas_swe'], errors='coerce')
        df = df.dropna(subset=['snodas_swe']).sort_values('Date').reset_index(drop=True)
        df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')
        return df[['Date', 'snodas_swe']]
    except Exception as e:
        logger.warning("Could not read SNODAS cache %s: %s", path, e)
        return _empty()


def prefetch_snodas_series(
    points: Dict[str, Tuple[float, float]],
    start_date,
    end_date,
    *,
    series_dir: str = DEFAULT_SERIES_DIR,
    step_days: int = 1,
) -> Dict[str, int]:
    """
    One-pass daily NOAA SNODAS 1-km archive extractor for RTX 6000 Ada training.
    Downloads each daily tar ONCE and extracts all CONUS stations simultaneously.
    """
    import requests

    os.makedirs(series_dir, exist_ok=True)
    conus_pts = {sid: ll for sid, ll in points.items() if latlon_to_snodas_rc(*ll) is not None}
    if not conus_pts:
        return {}

    d0 = max(pd.Timestamp(start_date).date(), date(2003, 9, 30))
    d1 = pd.Timestamp(end_date).date()
    rows_by_site: Dict[str, List[Tuple[str, float]]] = {sid: [] for sid in conus_pts}
    sess = requests.Session()
    sess.headers.update({'User-Agent': 'OpenFlow/1.0'})

    cur = d0
    while cur <= d1:
        url = f"{SNODAS_BASE_URL}/{cur.year}/{MONTH_NAMES[cur.month - 1]}/SNODAS_{cur.strftime('%Y%m%d')}.tar"
        try:
            r = sess.get(url, timeout=45)
            if r.ok:
                vals = extract_swe_from_tar_bytes(r.content, conus_pts)
                ds = cur.strftime('%Y-%m-%d')
                for sid, v in vals.items():
                    if v is not None:
                        rows_by_site[sid].append((ds, v))
        except Exception as e:
            logger.debug("SNODAS %s skipped: %s", cur, e)
        cur += timedelta(days=max(int(step_days), 1))

    counts: Dict[str, int] = {}
    for sid, rows in rows_by_site.items():
        if not rows:
            continue
        p = _site_csv_path(sid, series_dir)
        new_df = pd.DataFrame(rows, columns=['Date', 'snodas_swe'])
        if p and os.path.isfile(p):
            old_df = pd.read_csv(p)
            new_df = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates('Date', keep='last')
        new_df = new_df.sort_values('Date').reset_index(drop=True)
        new_df.to_csv(p, index=False)
        counts[sid] = len(new_df)
    return counts


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    parser = argparse.ArgumentParser(description='Prefetch 1-km NOAA SNODAS daily SWE (zero-auth Teacher channel)')
    parser.add_argument('--site-ids', required=True, help='Path to site_ids file')
    parser.add_argument('--series-dir', default=DEFAULT_SERIES_DIR)
    parser.add_argument('--start', default='2003-10-01')
    parser.add_argument('--end', default=datetime.now().strftime('%Y-%m-%d'))
    parser.add_argument('--step-days', type=int, default=1)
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
    res = prefetch_snodas_series(pts, args.start, args.end, series_dir=args.series_dir, step_days=args.step_days)
    logger.info("Prefetched SNODAS 1-km SWE for %d stations into %s", len(res), args.series_dir)
