"""
SMAP L3 enhanced soil moisture (SPL3SMP_E v006) timeseries by HUC8.

Given a station's lat/lon and a date window, this module looks up the enclosing
HUC8 polygon, searches NASA Earthdata for every SMAP granule whose footprint
intersects that polygon over the window, downloads them (with a granule cache
shared across calls so neighboring stations don't redownload the same global
daily file), filters each granule to recommended-quality pixels inside the
polygon's bbox, and returns the daily polygon mean.

Public API:
    main(lat, lon, start_date, end_date) -> DataFrame[Date, soil_moisture]

A failure at any step (HUC8 lookup, Earthdata auth, search, download,
extraction) degrades to an empty DataFrame -- combine_data treats missing
soil moisture as "no SMAP today" (forward-filled, then site-median fallback,
plus an sm_observed indicator) rather than dropping the row.

Performance: SPL3SMP_E granules are global daily files (~30-100 MB each), so
two stations in different HUC8s on the same day pull the same granule. The
module-level _GRANULE_PATH_CACHE deduplicates within a single process; set
OPENFLOW_SMAP_CACHE_DIR to a persistent path to keep granules across runs.
"""

import argparse
import json
import logging
import os
import shutil
import tempfile
import threading
from datetime import date, datetime
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)
if not logging.getLogger().hasHandlers():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# NSIDC SMAP L3 enhanced (9 km) passive radiometer soil moisture.
SMAP_SHORT_NAME = "SPL3SMP_E"
SMAP_VERSION = "006"
# HDF5 fill value for missing pixels in the SMAP product.
FILL_VALUE = -9999.0
# Valid SMAP retrieval range for volumetric soil moisture (m^3/m^3).
VALID_MIN = 0.0
VALID_MAX = 1.0
# retrieval_qual_flag bit 0: 0 = retrieval is recommended quality, 1 = not.
# Conservative filter: drop any pixel where bit 0 is set.
QUAL_RECOMMENDED_BIT = 0
# Maximum on-disk SMAP granule cache size (MB). SPL3SMP_E global daily HDF5
# files are ~90-140 MB each; without a cap, multi-year fetches fill CI runner
# disks (~14-20 GB free) and crash the runner. Override with
# OPENFLOW_SMAP_CACHE_MAX_MB (0 = delete each granule immediately after read).
DEFAULT_CACHE_MAX_MB = 1024
# Never download a new granule if the cache filesystem has less free space
# than this threshold (MB); evict the cache first and skip if still tight.
MIN_FREE_DISK_MB = 2048

# Process-level cache so the per-station SMAP loop doesn't re-download the
# same global daily granule for every basin. Keyed by granule filename.
_GRANULE_PATH_CACHE: dict = {}

# One lock per granule so parallel station workers never download the same file
# twice or read it while another thread is still writing it.
_GRANULE_LOCKS: dict = {}
_GRANULE_LOCKS_GUARD = threading.Lock()

# (connect, read) timeouts in seconds. earthaccess sets none, so a dropped
# connection would otherwise block a worker forever.
DOWNLOAD_TIMEOUT = (30, 120)


def _granule_lock(key: str):
    with _GRANULE_LOCKS_GUARD:
        return _GRANULE_LOCKS.setdefault(key, threading.Lock())


def _apply_download_timeout(auth) -> None:
    """Make every session created by this earthaccess Auth use DOWNLOAD_TIMEOUT."""
    get_session = getattr(auth, 'get_session', None)
    if get_session is None or getattr(auth, '_openflow_timeout', False):
        return

    def _get_session(*args, **kwargs):
        session = get_session(*args, **kwargs)
        request = session.request

        def _request(method, url, **kw):
            if kw.get('timeout') is None:
                kw['timeout'] = DOWNLOAD_TIMEOUT
            return request(method, url, **kw)

        session.request = _request
        return session

    auth.get_session = _get_session
    auth._openflow_timeout = True


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=['Date', 'soil_moisture'])


def _to_date(d) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return datetime.strptime(str(d)[:10], "%Y-%m-%d").date()


def _login_earthdata():
    """
    Authenticate with NASA Earthdata via earthaccess. Returns the Auth on
    success, None on any failure -- the caller short-circuits to an empty
    series so a missing credential doesn't bring down combine_data.
    """
    try:
        import earthaccess
    except ImportError as e:
        logger.warning("earthaccess not installed: %s", e)
        return None
    try:
        strategies = ["environment", "netrc"] if (os.getenv("EARTHDATA_USERNAME") and os.getenv("EARTHDATA_PASSWORD")) else ["netrc", "environment"]
        for strat in strategies:
            try:
                auth = earthaccess.login(strategy=strat)
                if auth is not None and getattr(auth, 'authenticated', False):
                    _apply_download_timeout(auth)
                    return auth
            except Exception:
                continue
        logger.warning("Earthdata authentication did not succeed")
        return None
    except Exception as e:
        logger.warning("Earthdata authentication error: %s", e)
        return None


def _get_huc8_polygon(lat: float, lon: float):
    """
    HUC8 polygon (list of (lon, lat) tuples) enclosing the point, simplified.
    Returns None when the WBD lookup fails or the simplification dependencies
    aren't installed.
    """
    try:
        from data.utils.get_poly import get_huc_polygon, simplify_polygon
    except ImportError as e:
        logger.warning("Polygon utilities unavailable: %s", e)
        return None
    result = get_huc_polygon(lat, lon, huc_level=8)
    if not result:
        return None
    polygon, _huc_id, _attributes = result
    # HUC-aware simplification: we're always asking for HUC8 here, so pin
    # the tolerance to the HUC8 default rather than letting the caller's
    # generic 0.005 ride.
    if not polygon:
        return None
    return simplify_polygon(polygon, huc_level=8)


def _search_granules(polygon, start_date, end_date):
    """SMAP granules intersecting the polygon's bbox over the date window."""
    try:
        import earthaccess
    except ImportError as e:
        logger.warning("earthaccess not installed: %s", e)
        return []
    lons, lats = zip(*polygon)
    bbox = (min(lons), min(lats), max(lons), max(lats))
    try:
        granules = earthaccess.search_data(
            short_name=SMAP_SHORT_NAME,
            version=SMAP_VERSION,
            temporal=(_to_date(start_date), _to_date(end_date)),
            bounding_box=bbox,
        )
    except Exception as e:
        logger.warning("SMAP granule search failed: %s", e)
        return []
    return list(granules) if granules else []


def _granule_date(granule) -> Optional[date]:
    """
    Observation date for a granule. SMAP L3 filenames embed YYYYMMDD
    (e.g. SMAP_L3_SM_P_E_20240115_R18290_001.h5), so we lift it from there
    and fall back to the granule's temporal metadata if the filename pattern
    doesn't match.
    """
    try:
        links = granule.data_links() if hasattr(granule, 'data_links') else []
        for link in links or []:
            name = link.rsplit('/', 1)[-1]
            for token in name.split('_'):
                if len(token) == 8 and token.isdigit():
                    try:
                        return datetime.strptime(token, "%Y%m%d").date()
                    except ValueError:
                        continue
    except Exception:
        pass
    try:
        umm = granule.get("umm", {}) if hasattr(granule, 'get') else {}
        beg = (umm.get("TemporalExtent", {})
                  .get("RangeDateTime", {})
                  .get("BeginningDateTime"))
        if beg:
            return datetime.strptime(beg[:10], "%Y-%m-%d").date()
    except Exception:
        pass
    return None


def _extract_polygon_mean(hdf_path: str, polygon,
                          use_quality_flag: bool = True) -> Optional[float]:
    """
    Average volumetric soil moisture across all valid SMAP pixels inside the
    polygon's bounding box, across both AM and PM passes. Returns None when
    no valid pixel intersects (cloudy / RFI day, frozen ground, or polygon
    entirely off the EASE-grid for that pass).

    Pixels are filtered against the explicit fill value, the [0, 1] valid
    range, and -- when the dataset is present -- the SMAP retrieval_qual_flag
    bit 0 ("recommended quality"). Without the quality filter, winter Colorado
    retrievals include frozen-ground pixels that look numerically plausible
    but the SMAP team flags as not recommended.

    Bbox is sufficient at SMAP's 9 km grid spacing -- the HUC8 footprint is
    rarely much larger than a handful of cells and the bbox vs true polygon
    distinction is below the retrieval noise floor.
    """
    try:
        import h5py
        import numpy as np
    except ImportError as e:
        logger.warning("h5py/numpy unavailable: %s", e)
        return None

    lons, lats = zip(*polygon)
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)

    # SMAP L3 v006 splits AM and PM passes into separate top-level groups.
    pass_groups = [
        'Soil_Moisture_Retrieval_Data_AM',
        'Soil_Moisture_Retrieval_Data_PM',
        'Soil_Moisture_Retrieval_Data',
    ]

    collected = []
    try:
        with h5py.File(hdf_path, 'r') as f:
            for grp_name in pass_groups:
                if grp_name not in f:
                    continue
                grp = f[grp_name]
                if not all(k in grp for k in ('soil_moisture', 'latitude', 'longitude')):
                    continue
                sm = grp['soil_moisture'][:]
                lat = grp['latitude'][:]
                lon = grp['longitude'][:]
                in_bbox = ((lon >= min_lon) & (lon <= max_lon) &
                           (lat >= min_lat) & (lat <= max_lat))
                valid = ((sm != FILL_VALUE) & (sm >= VALID_MIN) & (sm <= VALID_MAX) &
                         (lon != FILL_VALUE) & (lat != FILL_VALUE))
                # Quality flag: drop pixels where the recommended-quality bit
                # is set. Older granules occasionally omit the dataset; in that
                # case we proceed without the filter rather than dropping all.
                if use_quality_flag and 'retrieval_qual_flag' in grp:
                    qflag = grp['retrieval_qual_flag'][:].astype('int32')
                    recommended = ((qflag >> QUAL_RECOMMENDED_BIT) & 1) == 0
                    valid = valid & recommended
                mask = in_bbox & valid
                if mask.any():
                    collected.extend(sm[mask].astype(float).tolist())
    except Exception as e:
        logger.warning("Failed to read %s: %s", hdf_path, e)
        return None

    if not collected:
        return None
    return float(sum(collected) / len(collected))


def _granule_cache_key(granule) -> Optional[str]:
    """
    Stable id for a granule, used as the cache key. Falls back through
    `.data_links()` (the most reliable per-granule identifier) before giving
    up; granules without a usable id are simply not cached.
    """
    try:
        links = granule.data_links() if hasattr(granule, 'data_links') else []
        for link in links or []:
            name = link.rsplit('/', 1)[-1]
            if name:
                return name
    except Exception:
        pass
    return None


def _get_cache_dir() -> str:
    """
    Persistent SMAP granule cache directory. Defaults to a subdirectory of the
    system tempdir; override with OPENFLOW_SMAP_CACHE_DIR to share the cache
    across runs (e.g. a CI cache action).
    """
    base = (os.environ.get('OPENFLOW_SMAP_CACHE_DIR') or
            os.path.join(tempfile.gettempdir(), 'openflow_smap_cache'))
    os.makedirs(base, exist_ok=True)
    return base


def _cache_max_bytes() -> int:
    """Maximum on-disk granule cache size in bytes (0 = delete after extract)."""
    raw = os.environ.get('OPENFLOW_SMAP_CACHE_MAX_MB', '').strip()
    if raw:
        try:
            return max(0, int(float(raw) * 1024 * 1024))
        except ValueError:
            pass
    return DEFAULT_CACHE_MAX_MB * 1024 * 1024


def _free_disk_bytes(path: str) -> Optional[int]:
    try:
        return int(shutil.disk_usage(path).free)
    except OSError:
        return None


def _evict_cache(cache_dir: str, max_bytes: int, preserve: Optional[str] = None) -> int:
    """
    Evict oldest cached files (LRU by mtime) until `cache_dir` is under
    `max_bytes` (or empty if host free disk space is below MIN_FREE_DISK_MB).
    Returns number of files removed.
    """
    preserve_abs = os.path.abspath(preserve) if preserve else None
    min_free = MIN_FREE_DISK_MB * 1024 * 1024
    free = _free_disk_bytes(cache_dir)
    budget = 0 if (free is not None and free < min_free) else max(0, int(max_bytes))

    entries = []
    total = 0
    try:
        for name in os.listdir(cache_dir):
            full = os.path.join(cache_dir, name)
            if not os.path.isfile(full):
                continue
            try:
                st = os.stat(full)
            except OSError:
                continue
            total += st.st_size
            entries.append((st.st_mtime, st.st_size, full, name))
    except OSError:
        return 0

    if total <= budget:
        return 0

    entries.sort(key=lambda e: e[0])
    removed = 0
    for _mtime, size, full, name in entries:
        if total <= budget:
            break
        if preserve_abs and os.path.abspath(full) == preserve_abs:
            continue
        try:
            os.unlink(full)
            total -= size
            removed += 1
            if _GRANULE_PATH_CACHE.get(name) == full:
                _GRANULE_PATH_CACHE.pop(name, None)
        except OSError:
            continue
    return removed


def _download_granule(granule, cache_dir):
    """Thread-safe wrapper: one download at a time per granule."""
    key = _granule_cache_key(granule)
    if not key:
        return _download_granule_unlocked(granule, cache_dir)
    with _granule_lock(key):
        return _download_granule_unlocked(granule, cache_dir)


def _download_granule_unlocked(granule, cache_dir):
    """
    Download `granule` into `cache_dir`, or return its cached path. Enforces
    the bounded disk cache (OPENFLOW_SMAP_CACHE_MAX_MB) and MIN_FREE_DISK_MB
    floor so multi-year fetches cannot exhaust host disk space. Returns None
    on failure.
    """
    key = _granule_cache_key(granule)
    if key:
        cached = _GRANULE_PATH_CACHE.get(key)
        if cached and os.path.exists(cached):
            logger.debug("Granule cache hit: %s", key)
            try:
                os.utime(cached, None)
            except OSError:
                pass
            return cached
        # Also check disk in case a previous process populated the dir.
        on_disk = os.path.join(cache_dir, key)
        if os.path.exists(on_disk):
            _GRANULE_PATH_CACHE[key] = on_disk
            try:
                os.utime(on_disk, None)
            except OSError:
                pass
            return on_disk

    max_bytes = _cache_max_bytes()
    _evict_cache(cache_dir, max_bytes)
    free = _free_disk_bytes(cache_dir)
    if free is not None and free < MIN_FREE_DISK_MB * 1024 * 1024:
        logger.warning(
            "Skipping SMAP granule download: only %.0f MB free in %s (min %d MB)",
            free / (1024 * 1024), cache_dir, MIN_FREE_DISK_MB,
        )
        return None

    try:
        import earthaccess
    except ImportError:
        return None
    # Download into a private directory and rename on success, so an interrupted
    # transfer never leaves a truncated file that looks like a cache hit.
    tmp_dir = tempfile.mkdtemp(prefix='.partial_', dir=cache_dir)
    try:
        files = earthaccess.download([granule], local_path=tmp_dir)
        # earthaccess can return exception objects in place of paths.
        if not files or not os.path.isfile(str(files[0])):
            logger.warning("Granule download failed: %s", files[0] if files else "no file returned")
            return None
        path = os.path.join(cache_dir, os.path.basename(str(files[0])))
        os.replace(str(files[0]), path)
    except Exception as e:
        logger.warning("Granule download failed: %s", e)
        return None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if key:
        _GRANULE_PATH_CACHE[key] = path
    if max_bytes > 0:
        _evict_cache(cache_dir, max_bytes, preserve=path)
    return path


def _prefetch_attempted(series_dir: str, huc8: str) -> bool:
    """True if prefetch_smap.py has already processed granules for this HUC8."""
    try:
        with open(os.path.join(series_dir, "_done_dates.json")) as f:
            meta = json.load(f)
        return bool(meta.get("dates")) and huc8 in meta.get("huc8s", [])
    except (OSError, ValueError):
        return False


def main(lat: float, lon: float, start_date, end_date) -> pd.DataFrame:
    """
    Fetch the SMAP L3 enhanced soil-moisture timeseries for the HUC8 enclosing
    (lat, lon) over [start_date, end_date].

    Returns a DataFrame with columns ['Date', 'soil_moisture'] where
    soil_moisture is volumetric m^3/m^3 in [0, 1]. Multiple AM/PM passes on
    the same day are averaged. Empty DataFrame on any failure -- the
    combine_data spine treats missing soil moisture the same way it treats
    missing SWE (defaults to 0, never drops the row).
    """
    # Fast path: check pre-extracted per-HUC8 CSV series (populated by prefetch_smap.py)
    series_dir = (os.getenv("OPENFLOW_SMAP_SERIES_DIR", "") or os.path.expanduser("~/.cache/openflow_smap_series")).strip()
    if series_dir and os.path.isdir(series_dir):
        try:
            import json as _json
            _huc8 = None
            _idx_path = os.path.join(series_dir, "_coords_index.json")
            if os.path.exists(_idx_path):
                _idx = _json.load(open(_idx_path))
                _best_d, _best_h = 0.35, None
                for _h, (_clat, _clon) in _idx.items():
                    _d = ((lat - _clat) ** 2 + (lon - _clon) ** 2) ** 0.5
                    if _d < _best_d:
                        _best_d, _best_h = _d, _h
                _huc8 = _best_h
            if not _huc8:
                from data.utils.get_poly import get_huc_polygon as _ghp
                _res = _ghp(lat, lon, huc_level=8)
                _huc8 = str(_res[1]).strip()[:8] if _res and _res[1] else None
            _csv = os.path.join(series_dir, f"{_huc8}.csv") if _huc8 else None
            if _csv and os.path.exists(_csv):
                _df = pd.read_csv(_csv)
                if not _df.empty and "Date" in _df.columns and "soil_moisture" in _df.columns:
                    _df["Date"] = pd.to_datetime(_df["Date"])
                    _s = pd.Timestamp(_to_date(start_date))
                    _e = pd.Timestamp(_to_date(end_date))
                    _sub = _df[(_df["Date"] >= _s) & (_df["Date"] <= _e)].copy()
                    if not _sub.empty:
                        _sub["soil_moisture"] = pd.to_numeric(_sub["soil_moisture"], errors="coerce")
                        _sub = _sub.dropna(subset=["soil_moisture"]).sort_values("Date").reset_index(drop=True)
                        logger.info("Loaded %d SMAP rows for HUC8 %s from pre-extracted cache", len(_sub), _huc8)
                        return _sub[["Date", "soil_moisture"]]
                # An empty result is a real answer once the prefetch has covered this
                # HUC8 (no recommended-quality retrievals, e.g. frozen or forested
                # ground). Falling through would download ~650 MB per day of history.
                if _prefetch_attempted(series_dir, _huc8):
                    logger.info("No usable SMAP retrievals for HUC8 %s in [%s, %s]",
                                _huc8, start_date, end_date)
                    return _empty()
        except Exception as _e:
            logger.debug("SMAP pre-extracted cache lookup failed: %s", _e)

    try:
        polygon = _get_huc8_polygon(lat, lon)
    except Exception as e:
        logger.warning("HUC8 polygon lookup failed: %s", e)
        return _empty()
    if not polygon:
        logger.warning("No HUC8 polygon found for (%s, %s)", lat, lon)
        return _empty()

    if _login_earthdata() is None:
        return _empty()

    granules = _search_granules(polygon, start_date, end_date)
    if not granules:
        logger.warning("No SMAP granules found in [%s, %s] for the polygon",
                       start_date, end_date)
        return _empty()
    logger.info("Found %d SMAP granules", len(granules))

    cache_dir = _get_cache_dir()
    max_bytes = _cache_max_bytes()
    rows = []
    for granule in granules:
        obs_date = _granule_date(granule)
        if obs_date is None:
            continue
        path = _download_granule(granule, cache_dir)
        if not path:
            continue
        try:
            value = _extract_polygon_mean(path, polygon)
        finally:
            if max_bytes == 0 and os.path.exists(path):
                try:
                    os.unlink(path)
                except OSError:
                    pass
                key = _granule_cache_key(granule)
                if key:
                    _GRANULE_PATH_CACHE.pop(key, None)
        if value is None:
            continue
        rows.append((obs_date.strftime('%Y-%m-%d'), value))

    if not rows:
        return _empty()

    df = pd.DataFrame(rows, columns=['Date', 'soil_moisture'])
    df['soil_moisture'] = pd.to_numeric(df['soil_moisture'], errors='coerce')
    # AM + PM passes on the same date collapse to a single daily mean.
    daily = df.groupby('Date', as_index=False)['soil_moisture'].mean()
    return daily.sort_values('Date').reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Fetch SMAP L3 enhanced soil moisture timeseries by HUC8.')
    parser.add_argument('--lat', type=float, required=True)
    parser.add_argument('--lon', type=float, required=True)
    parser.add_argument('--start-date', type=str, required=True, help='YYYY-MM-DD')
    parser.add_argument('--end-date', type=str, required=True, help='YYYY-MM-DD')
    args = parser.parse_args()
    df = main(args.lat, args.lon, args.start_date, args.end_date)
    if df.empty:
        print("No data")
    else:
        print(df.to_string(index=False))
