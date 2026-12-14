"""
Zero-rate-limit ERA5-Land + ERA5 S3 prefetcher using Open-Meteo's public AWS S3
bucket (`s3://openmeteo/data/`) and `omfiles`.

Open-Meteo's free HTTP archive API enforces hourly (5,000 weighted calls/hr) and
daily (10,000 weighted calls/day) quotas that are exhausted after just a few
25-year rivers. Open-Meteo publishes the exact underlying ERA5-Land (0.1 deg)
and ERA5 (0.25 deg) `.om` archive files publicly on AWS S3 with zero auth and
zero rate limits (`r = 0.9999+` bit-exact parity with `era5_seamless`).

This prefetcher streams hourly series for all unique gauge and elevation-band
coordinates across the configured site roster and writes tiny per-coordinate
daily CSVs into `<series_dir>` (`OPENFLOW_ERA5_SERIES_DIR`, default
`~/.cache/openflow_era5_series`):
  - `hydro_<lat:.4f>_<lon:.4f>.csv`  -> daily columns for `get_hydro_forcing.py`
  - `swe_<lat:.4f>_<lon:.4f>.csv`    -> daily mean `snow_depth_m` for `get_gridded_swe.py`

CLI:
    python openFlowML/data/prefetch_era5_s3.py --workers 32
    python openFlowML/data/prefetch_era5_s3.py --site USGS:09163500 --start-year 2001
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import json
import logging
import os
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.dirname(HERE)
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from data import basin_zones, get_gridded_swe, get_hydro_forcing  # noqa: E402

logger = logging.getLogger(__name__)

S3_BASE_URL = "https://openmeteo.s3.amazonaws.com"
DEFAULT_SERIES_DIR = os.path.expanduser("~/.cache/openflow_era5_series")
CHUNK_HOURS = 504  # 21 days per Open-Meteo `.om` chunk

ERA5_LAND_VARS = (
    "soil_moisture_0_to_7cm",
    "soil_moisture_7_to_28cm",
    "soil_moisture_28_to_100cm",
    "soil_moisture_100_to_255cm",
    "soil_temperature_0_to_7cm",
    "soil_temperature_7_to_28cm",
    "snow_depth",
)
ERA5_VARS = ("precipitation",)


class S3HttpFs:
    """Thread-local HTTP Range filesystem compatible with `omfiles.OmFileReader.from_fsspec`."""

    def __init__(self, sizes: Dict[str, int], base: str = S3_BASE_URL):
        self.base = base.rstrip("/")
        self.sizes = sizes
        self._local = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
            sess.mount("https://", adapter)
            self._local.session = sess
        return sess

    def size(self, path: str) -> int:
        if path in self.sizes:
            return self.sizes[path]
        r = self._session().head(f"{self.base}/{path}", timeout=30)
        r.raise_for_status()
        sz = int(r.headers["Content-Length"])
        self.sizes[path] = sz
        return sz

    def cat_file(self, path: str, start: Optional[int] = None, end: Optional[int] = None) -> bytes:
        headers = {}
        if start is not None and end is not None:
            headers["Range"] = f"bytes={start}-{end - 1}"
        last_err = None
        for attempt in range(4):
            try:
                r = self._session().get(f"{self.base}/{path}", headers=headers, timeout=60)
                if r.status_code in (200, 206):
                    return r.content
                last_err = RuntimeError(f"HTTP {r.status_code} for {path}")
            except requests.RequestException as e:
                last_err = e
            time.sleep(0.5 * (2 ** attempt))
        raise last_err


def coord_key(lat: float, lon: float) -> str:
    i, j = _grid_index_era5_land(lat, lon)
    return f"cell_{i}_{j}"


def hydro_csv_path(series_dir: str, lat: float, lon: float) -> str:
    return os.path.join(series_dir, f"hydro_{coord_key(lat, lon)}.csv")


def swe_csv_path(series_dir: str, lat: float, lon: float) -> str:
    return os.path.join(series_dir, f"swe_{coord_key(lat, lon)}.csv")


def _atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _grid_index_era5_land(lat: float, lon: float) -> Tuple[int, int]:
    i = int(np.clip(round((float(lat) + 90.0) / 0.1), 0, 1800))
    j = int(round((float(lon) + 180.0) / 0.1)) % 3600
    return i, j


def _grid_index_era5(lat: float, lon: float) -> Tuple[int, int]:
    i = int(np.clip(round((float(lat) + 90.0) / 0.25), 0, 720))
    j = int(round((float(lon) + 180.0) / 0.25)) % 1440
    return i, j


def _list_om_files(dataset: str, var: str, start_year: int) -> List[Tuple[str, pd.DatetimeIndex]]:
    """List `(s3_rel_path, utc_hourly_index)` covering `[start_year .. latest]`."""
    import s3fs

    fs = s3fs.S3FileSystem(anon=True)
    prefix = f"openmeteo/data/{dataset}/{var}"
    raw_files = sorted(fs.ls(prefix))
    year_files: Dict[int, str] = {}
    chunk_files: Dict[int, str] = {}
    for full in raw_files:
        name = os.path.basename(full)
        rel = full[len("openmeteo/"):] if full.startswith("openmeteo/") else full
        if name.startswith("year_") and name.endswith(".om"):
            try:
                y = int(name[5:-3])
                year_files[y] = rel
            except ValueError:
                pass
        elif name.startswith("chunk_") and name.endswith(".om"):
            try:
                cid = int(name[6:-3])
                chunk_files[cid] = rel
            except ValueError:
                pass

    selected: List[Tuple[str, pd.DatetimeIndex]] = []
    max_year = max(year_files) if year_files else start_year - 1
    for y in sorted(year_files):
        if y < start_year:
            continue
        t0 = pd.Timestamp(f"{y}-01-01", tz="UTC")
        n_hrs = 8784 if pd.Timestamp(f"{y}-01-01").is_leap_year else 8760
        selected.append((year_files[y], pd.date_range(t0, periods=n_hrs, freq="1h")))

    cutoff_utc = pd.Timestamp(f"{max_year + 1}-01-01", tz="UTC") if year_files else pd.Timestamp(f"{start_year}-01-01", tz="UTC")
    for cid in sorted(chunk_files):
        t0 = pd.Timestamp(cid * CHUNK_HOURS * 3600, unit="s", tz="UTC")
        t1 = t0 + pd.Timedelta(hours=CHUNK_HOURS - 1)
        if t1 < cutoff_utc:
            continue
        selected.append((chunk_files[cid], pd.date_range(t0, periods=CHUNK_HOURS, freq="1h")))
    return selected


def _resolve_site_coords(sites: Sequence[str], series_dir: str) -> List[Tuple[float, float]]:
    """Resolve all unique gauge + elevation-band coordinates cleanly in batch."""
    import ml_inference
    import omfiles

    cache_file = os.path.join(series_dir, "_coords_index.json")
    coord_map: Dict[str, Tuple[float, float]] = {}
    if os.path.exists(cache_file):
        try:
            raw = json.load(open(cache_file))
            for k, v in raw.items():
                if isinstance(v, list) and len(v) == 2:
                    coord_map[k] = (float(v[0]), float(v[1]))
        except Exception:
            pass

    missing_usgs = []
    for sid in sites:
        if sid in coord_map:
            continue
        c = getattr(ml_inference, 'STATION_COORDS', {}).get(sid)
        if c:
            coord_map[sid] = (float(c["lat"]), float(c["lon"]))
        elif sid.startswith("USGS:"):
            missing_usgs.append(sid.split(":", 1)[1])

    # Batch USGS NWIS site coordinate lookup (100 sites per request -> ~2s total).
    for i in range(0, len(missing_usgs), 100):
        batch = missing_usgs[i:i + 100]
        try:
            r = requests.get(
                "https://waterservices.usgs.gov/nwis/site/",
                params={"format": "rdb", "sites": ",".join(batch), "siteOutput": "basic"},
                timeout=45,
            )
            if r.status_code == 200:
                header = None
                for line in r.text.splitlines():
                    if not line or line.startswith("#"):
                        continue
                    cols = line.split("\t")
                    if header is None:
                        header = cols
                        continue
                    if cols[0].endswith("s"):
                        continue
                    row = dict(zip(header, cols))
                    sno = row.get("site_no", "").strip()
                    la, lo = row.get("dec_lat_va", "").strip(), row.get("dec_long_va", "").strip()
                    if sno and la and lo:
                        coord_map[f"USGS:{sno}"] = (float(la), float(lo))
        except Exception as e:
            logger.warning("Batch USGS coord lookup failed: %s", e)

    # Fallback for any remaining DWR/unmapped site
    for sid in sites:
        if sid not in coord_map:
            try:
                c = ml_inference._coords(sid)
                if c and "lat" in c and "lon" in c:
                    coord_map[sid] = (float(c["lat"]), float(c["lon"]))
            except Exception:
                pass

    os.makedirs(series_dir, exist_ok=True)
    with open(cache_file, "w") as f:
        json.dump({k: [v[0], v[1]] for k, v in sorted(coord_map.items())}, f, indent=2)

    # Also gather 3 elevation-band points for stations in basin_zones.json using S3 HSURF.om
    # (zero Open-Meteo Elevation API calls!).
    unique: Dict[Tuple[float, float], None] = {}
    for sid in sites:
        if sid in coord_map:
            la, lo = coord_map[sid]
            unique[(round(la, 4), round(lo, 4))] = None

    zones = basin_zones.load_zones()
    mapped_sites = [s for s in sites if basin_zones.station_zones(s, zones) is not None]
    if mapped_sites:
        try:
            fs = S3HttpFs({})
            hsurf = omfiles.OmFileReader.from_fsspec(fs, "data/copernicus_era5_land/static/HSURF.om")
            # Read Western US elevation sub-grid in ONE fast request (lat 25..55, lon -130..-95)
            i0, i1 = _grid_index_era5_land(25.0, -130.0)[0], _grid_index_era5_land(55.0, -130.0)[0] + 1
            j0, j1 = _grid_index_era5_land(25.0, -130.0)[1], _grid_index_era5_land(25.0, -95.0)[1] + 1
            hsurf_west = np.asarray(hsurf[i0:i1, j0:j1], dtype=np.float32)
            elev_cache: Dict[str, Dict[str, List[float]]] = {}
            for sid in mapped_sites:
                cfg = basin_zones.station_zones(sid, zones) or {}
                pts = cfg.get("points") or []
                if not pts:
                    continue
                elevs = []
                for p in pts:
                    ii, jj = _grid_index_era5_land(p["lat"], p["lon"])
                    val = float(hsurf_west[ii - i0, jj - j0]) if (i0 <= ii < i1 and j0 <= jj < j1) else float(hsurf[ii, jj])
                    elevs.append(val if val > -500.0 else np.nan)
                sel = get_gridded_swe.select_elevation_band_points(pts, elevs)
                if sel:
                    elev_cache[sid] = {b: [round(c[0], 4), round(c[1], 4)] for b, c in sel.items()}
                    for c in sel.values():
                        unique[(round(c[0], 4), round(c[1], 4))] = None
            with open(os.path.join(series_dir, "_band_points.json"), "w") as f:
                json.dump(elev_cache, f, indent=2)
        except Exception as e:
            logger.warning("HSURF elevation-band resolution failed (using gauge coords only): %s", e)

    return list(unique.keys())


def _prefetch_sizes(paths: Sequence[str], workers: int = 32) -> Dict[str, int]:
    """Fetch S3 Content-Length for all `.om` files once in parallel."""
    fs = S3HttpFs({})
    sizes: Dict[str, int] = {}

    def _one(p: str) -> Tuple[str, int]:
        return p, fs.size(p)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for p, sz in ex.map(_one, paths):
            sizes[p] = sz
    return sizes


def _is_cached(series_dir: str, lat: float, lon: float, start_year: int) -> bool:
    hp = hydro_csv_path(series_dir, lat, lon)
    sp = swe_csv_path(series_dir, lat, lon)
    if not (os.path.exists(hp) and os.path.exists(sp)):
        return False
    try:
        df = pd.read_csv(hp, usecols=["Date"], parse_dates=["Date"])
        if df.empty:
            return False
        min_y = df["Date"].min().year
        max_d = df["Date"].max()
        cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=14)
        return min_y <= start_year + 1 and max_d >= cutoff
    except Exception:
        return False


def prefetch_all(
    sites: Sequence[str],
    series_dir: str = DEFAULT_SERIES_DIR,
    start_year: int = 2001,
    workers: int = 32,
    tz: str = "America/Denver",
    force: bool = False,
) -> Tuple[int, int]:
    """Stream ERA5-Land + ERA5 `.om` files from S3 for all unique site coordinates."""
    import omfiles

    os.makedirs(series_dir, exist_ok=True)
    coords = _resolve_site_coords(sites, series_dir)
    seen_cells = {}
    for c in coords:
        ck = coord_key(c[0], c[1])
        if ck not in seen_cells:
            seen_cells[ck] = c
    coords = list(seen_cells.values())
    todo = [c for c in coords if force or not _is_cached(series_dir, c[0], c[1], start_year)]
    logger.info("ERA5 S3 prefetch: %d unique coords (%d already cached, %d to fetch)",
                len(coords), len(coords) - len(todo), len(todo))
    if not todo:
        return len(coords), 0

    # List .om files once per variable.
    file_lists: Dict[str, List[Tuple[str, pd.DatetimeIndex]]] = {}
    for var in ERA5_LAND_VARS:
        file_lists[var] = _list_om_files("copernicus_era5_land", var, start_year)
    for var in ERA5_VARS:
        file_lists[var] = _list_om_files("copernicus_era5", var, start_year)

    all_paths = sorted({p for lst in file_lists.values() for p, _ in lst})
    t0 = time.time()
    sizes = _prefetch_sizes(all_paths, workers=min(32, max(8, workers)))
    logger.info("Indexed %d S3 .om files across 8 variables in %.1fs", len(all_paths), time.time() - t0)

    # Read file-by-file in parallel across all 8 variables? Even better: read each
    # (var, file) ONCE and extract all `todo` coordinates in one pass so every .om
    # footer/index is parsed ONCE instead of 210 times!
    # Accumulate compact daily summaries per (coord, file) to keep peak RAM < 200 MB!
    # Wait: hourly precip_max3h + sm_rootzone combine multiple vars at the same hour,
    # so we process year-by-year / chunk-by-chunk (1 time slice across all 8 vars)!
    # Better yet: group files by aligned time period (each year YYYY, then each chunk_NNN)
    # so all 8 vars for ONE period are read in parallel for ALL `todo` coords,
    # immediately collapsed to daily rows (~365 or 21 rows per coord), and freed!

    # Build period index: period_key -> {var: (path, time_index)}
    periods: Dict[str, Dict[str, Tuple[str, pd.DatetimeIndex]]] = {}
    for var, lst in file_lists.items():
        for path, tidx in lst:
            pkey = os.path.basename(path)[:-3]  # "year_2001" or "chunk_904"
            periods.setdefault(pkey, {})[var] = (path, tidx)

    period_keys = sorted(
        periods.keys(),
        key=lambda k: (0, int(k[5:])) if k.startswith("year_") else (1, int(k[6:])),
    )

    land_ij = [_grid_index_era5_land(lat, lon) for lat, lon in todo]
    era5_ij = [_grid_index_era5(lat, lon) for lat, lon in todo]
    fs = S3HttpFs(sizes)

    hydro_parts: Dict[Tuple[float, float], List[pd.DataFrame]] = {c: [] for c in todo}
    swe_parts: Dict[Tuple[float, float], List[pd.DataFrame]] = {c: [] for c in todo}

    def _read_var_file(var: str, path: str, coords_ij: List[Tuple[int, int]]) -> Tuple[str, List[np.ndarray]]:
        reader = omfiles.OmFileReader.from_fsspec(fs, path)
        arrs = [np.asarray(reader[ii, jj, :], dtype=np.float32) for ii, jj in coords_ij]
        return var, arrs

    t_start = time.time()
    # Process periods in batches of 4 in parallel (4 periods x 8 vars = 32 concurrent readers!)
    all_var_tasks = []
    for pkey in period_keys:
        for var, (path, tidx) in periods[pkey].items():
            ij_list = era5_ij if var in ERA5_VARS else land_ij
            all_var_tasks.append((pkey, var, path, tidx, ij_list))

    # Execute periods in waves of max(1, workers // 8) to bound RAM cleanly
    wave_size = max(1, workers // 8)
    done_periods = 0
    for w_start in range(0, len(period_keys), wave_size):
        wave = period_keys[w_start:w_start + wave_size]
        wave_data: Dict[str, Dict[str, Tuple[pd.DatetimeIndex, List[np.ndarray]]]] = {pk: {} for pk in wave}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {}
            for pk in wave:
                for var, (path, tidx) in periods[pk].items():
                    ij_list = era5_ij if var in ERA5_VARS else land_ij
                    fut = ex.submit(_read_var_file, var, path, ij_list)
                    futs[fut] = (pk, var, tidx)
            for fut in as_completed(futs):
                pk, var, tidx = futs[fut]
                try:
                    _, arrs = fut.result()
                    wave_data[pk][var] = (tidx, arrs)
                except Exception as e:
                    logger.warning("Failed reading %s/%s: %s", pk, var, e)

        # Collapse each period in wave to daily rows for every coordinate
        for pk in wave:
            vmap = wave_data[pk]
            if not vmap:
                continue
            ref_tidx = next(iter(vmap.values()))[0]
            local_t = ref_tidx.tz_convert(tz).tz_localize(None)
            n = len(ref_tidx)

            def _get(vname: str, idx_c: int) -> np.ndarray:
                entry = vmap.get(vname)
                if entry is None:
                    return np.full(n, np.nan, dtype=float)
                a = entry[1][idx_c]
                if len(a) != n:
                    out = np.full(n, np.nan, dtype=float)
                    m = min(n, len(a))
                    out[:m] = a[:m]
                    return out
                return a.astype(float)

            for idx_c, coord in enumerate(todo):
                sm_0_7 = _get("soil_moisture_0_to_7cm", idx_c)
                sm_7_28 = _get("soil_moisture_7_to_28cm", idx_c)
                sm_28_100 = _get("soil_moisture_28_to_100cm", idx_c)
                sm_100_255 = _get("soil_moisture_100_to_255cm", idx_c)
                st_0_7 = _get("soil_temperature_0_to_7cm", idx_c)
                st_7_28 = _get("soil_temperature_7_to_28cm", idx_c)
                precip = _get("precipitation", idx_c)
                sd = _get("snow_depth", idx_c)

                both_sm = np.isfinite(sm_7_28) & np.isfinite(sm_28_100)
                root = np.where(both_sm, (21.0 * sm_7_28 + 72.0 * sm_28_100) / 93.0,
                                np.where(np.isfinite(sm_7_28), sm_7_28, sm_28_100))
                both_st = np.isfinite(st_0_7) & np.isfinite(st_7_28)
                st_surf = np.where(both_st, (7.0 * st_0_7 + 21.0 * st_7_28) / 28.0,
                                   np.where(np.isfinite(st_0_7), st_0_7, st_7_28))
                hf = pd.DataFrame({
                    "time": local_t,
                    "precip_mm": precip,
                    "sm_surface": sm_0_7,
                    "sm_rootzone": root,
                    "sm_deep": sm_100_255,
                    "soil_temp_surf": st_surf,
                })
                daily_h = get_hydro_forcing.summarize_hourly_frame(hf, tz=tz)
                if not daily_h.empty:
                    hydro_parts[coord].append(daily_h)

                s_sd = pd.Series(sd, index=local_t.normalize(), dtype=float)
                if s_sd.notna().any():
                    daily_sd = s_sd.groupby(level=0).mean().dropna()
                    if not daily_sd.empty:
                        swe_parts[coord].append(pd.DataFrame({
                            "Date": daily_sd.index,
                            "snow_depth_m": daily_sd.to_numpy(dtype=float),
                        }))

        done_periods += len(wave)
        elapsed = time.time() - t_start
        eta = (elapsed / max(1, done_periods)) * (len(period_keys) - done_periods)
        logger.info("ERA5 S3 progress: %d/%d periods (%.0f%%) | elapsed=%.0fs | eta=%.0fs",
                    done_periods, len(period_keys), 100.0 * done_periods / len(period_keys), elapsed, eta)

    written = 0
    for coord in todo:
        lat, lon = coord
        if hydro_parts[coord]:
            df_h = (pd.concat(hydro_parts[coord], ignore_index=True)
                    .sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True))
            _atomic_write_csv(df_h, hydro_csv_path(series_dir, lat, lon))
        if swe_parts[coord]:
            df_s = (pd.concat(swe_parts[coord], ignore_index=True)
                    .sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True))
            _atomic_write_csv(df_s, swe_csv_path(series_dir, lat, lon))
        written += 1

    logger.info("ERA5 S3 prefetch complete: wrote %d coordinates in %.1fs", written, time.time() - t_start)
    return len(coords), written


def main(argv=None) -> int:
    import combine_data

    parser = argparse.ArgumentParser(description="Pre-extract ERA5-Land + ERA5 daily series from public s3://openmeteo.")
    parser.add_argument("--series-dir", default=os.getenv("OPENFLOW_ERA5_SERIES_DIR", "").strip() or DEFAULT_SERIES_DIR)
    parser.add_argument("--start-year", type=int, default=2001)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--site", action="append")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    sites = list(args.site) if args.site else combine_data.get_site_ids()
    prefetch_all(sites, series_dir=args.series_dir, start_year=args.start_year,
                 workers=args.workers, force=args.force)
    return 0


if __name__ == "__main__":
    try:
        import config as openflow_config
        openflow_config.apply_profile_defaults()
    except Exception:
        pass
    sys.exit(main())
