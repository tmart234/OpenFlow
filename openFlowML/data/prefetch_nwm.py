"""
Parallel chunk-batched NOAA NWM v3.0 Retrospective streamflow prefetcher.

NOAA's public `s3://noaa-nwm-retrospective-3-0-pds/CONUS/zarr/chrtout.zarr`
stores hourly streamflow in `(672, 30000)` zstd-compressed chunks (~4.5 MB each).
Reading one station at a time via `xarray.sel(feature_id=rid)` downloads
~287 chunks (~1.3 GB) sequentially on 1 connection per river (~15-20 min/river).

This prefetcher groups all target rivers by their `feature_id` chunk (54 chunks
instead of 210 rivers for the Western US roster) and streams each `(tc, chunk_j)`
chunk ONCE over parallel HTTP connections, immediately computing daily mean cfs
for every target reach in that chunk and saving tiny per-reach CSVs under
`<nwm_dir>` (`OPENFLOW_NWM_PRIOR_DIR`, default `~/.cache/openflow_nwm_prior`):
  - `<reach_id>.csv`  -> `Date,prior_flow`

`get_nwm_prior.fetch_historical_prior` checks this cache first (~1 ms/station).

CLI:
    python openFlowML/data/prefetch_nwm.py --workers 16
    python openFlowML/data/prefetch_nwm.py --site USGS:09163500 --start-year 2001
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numcodecs
import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.dirname(HERE)
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from data import get_nwm_prior  # noqa: E402

logger = logging.getLogger(__name__)

NWM_HTTP_BASE = "https://noaa-nwm-retrospective-3-0-pds.s3.amazonaws.com/CONUS/zarr/chrtout.zarr"
DEFAULT_NWM_DIR = os.path.expanduser("~/.cache/openflow_nwm_prior")


def nwm_csv_path(nwm_dir: str, reach_id: int) -> str:
    return os.path.join(nwm_dir, f"{int(reach_id)}.csv")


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


def _resolve_all_reaches(sites: Sequence[str], nwm_dir: str, workers: int = 16) -> Dict[str, int]:
    cache_path = os.path.join(nwm_dir, "_reach_ids.json")
    reach_map: Dict[str, int] = {}
    if os.path.exists(cache_path):
        try:
            raw = json.load(open(cache_path))
            for k, v in raw.items():
                if v is not None:
                    reach_map[k] = int(v)
        except Exception:
            pass

    missing = [s for s in sites if s not in reach_map]
    if missing:
        def _one(s: str) -> Tuple[str, Optional[int]]:
            return s, get_nwm_prior.resolve_reach_id(s)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for s, rid in ex.map(_one, missing):
                if rid is not None:
                    reach_map[s] = int(rid)
        os.makedirs(nwm_dir, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(reach_map, f, indent=2, sort_keys=True)
    return {s: reach_map[s] for s in sites if s in reach_map}


def prefetch_all(
    sites: Sequence[str],
    nwm_dir: str = DEFAULT_NWM_DIR,
    start_year: int = 2001,
    workers: int = 16,
    force: bool = False,
) -> Tuple[int, int]:
    """Download and cache daily NWM v3.0 retrospective streamflow for all sites."""
    import s3fs
    import zarr

    os.makedirs(nwm_dir, exist_ok=True)
    reach_map = _resolve_all_reaches(sites, nwm_dir, workers=min(16, max(4, workers)))
    unique_rids = sorted(set(reach_map.values()))
    todo_rids = [rid for rid in unique_rids if force or not os.path.exists(nwm_csv_path(nwm_dir, rid))]
    logger.info("NWM v3 prefetch: %d unique reaches (%d cached, %d to fetch)",
                len(unique_rids), len(unique_rids) - len(todo_rids), len(todo_rids))
    if not todo_rids:
        return len(unique_rids), 0

    # Open Zarr consolidated metadata once to read feature_id, time, shape, scale.
    fs = s3fs.S3FileSystem(anon=True)
    store = s3fs.S3Map(root="noaa-nwm-retrospective-3-0-pds/CONUS/zarr/chrtout.zarr", s3=fs, check=False)
    root = zarr.open_consolidated(store)
    fids = root["feature_id"][:]
    times_raw = root["time"][:]
    time_units = root["time"].attrs.get("units", "hours since 1979-02-01 00:00:00")
    origin_str = time_units.split("since", 1)[1].strip() if "since" in time_units else "1979-02-01 00:00:00"
    unit = "h" if time_units.lower().startswith("hour") else ("m" if time_units.lower().startswith("min") else "s")
    times = pd.to_datetime(times_raw, unit=unit, origin=pd.Timestamp(origin_str))

    sf_arr = root["streamflow"]
    chunk_t, chunk_f = sf_arr.chunks
    total_t, total_f = sf_arr.shape
    fill_val = int(sf_arr.fill_value if sf_arr.fill_value is not None else -999900)
    scale_factor = float(sf_arr.attrs.get("scale_factor", 0.01))
    add_offset = float(sf_arr.attrs.get("add_offset", 0.0))
    codec = numcodecs.get_codec(sf_arr.compressor.get_config())

    # Determine time chunk range covering [start_year-01-01 .. end]
    start_ts = pd.Timestamp(f"{start_year}-01-01")
    t_idx_start = int(np.searchsorted(times, start_ts))
    tc_start = max(0, t_idx_start // chunk_t)
    tc_end = (total_t - 1) // chunk_t
    n_tc = tc_end - tc_start + 1

    # Group todo reaches by feature_id chunk_j
    by_chunk: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    idx_arr = np.searchsorted(fids, todo_rids)
    for rid, col in zip(todo_rids, idx_arr):
        col = int(col)
        if col < len(fids) and int(fids[col]) == int(rid):
            by_chunk[col // chunk_f].append((int(rid), col % chunk_f))
        else:
            logger.warning("Reach %d not found in chrtout.zarr feature_id", rid)

    chunk_js = sorted(by_chunk.keys())
    logger.info("NWM v3 plan: %d reaches across %d feature chunks x %d time chunks (%d total chunks)",
                sum(len(v) for v in by_chunk.values()), len(chunk_js), n_tc, len(chunk_js) * n_tc)

    local = threading.local()

    def _session() -> requests.Session:
        s = getattr(local, "session", None)
        if s is None:
            s = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
            s.mount("https://", adapter)
            local.session = s
        return s

    def _fetch_chunk(tc: int, cj: int, local_cols: List[int]) -> Optional[Tuple[int, pd.DatetimeIndex, np.ndarray]]:
        url = f"{NWM_HTTP_BASE}/streamflow/{tc}.{cj}"
        t0 = tc * chunk_t
        t1 = min(total_t, t0 + chunk_t)
        valid_t = t1 - t0
        c0 = cj * chunk_f
        c1 = min(total_f, c0 + chunk_f)
        valid_c = c1 - c0
        last_err = None
        for attempt in range(4):
            try:
                r = _session().get(url, timeout=60)
                if r.status_code == 200:
                    raw = codec.decode(r.content)
                    arr = np.frombuffer(raw, dtype="<i4").reshape(chunk_t, chunk_f)
                    sub = arr[:valid_t, local_cols].astype(np.float64)
                    sub[sub == fill_val] = np.nan
                    vals_cfs = np.maximum((sub * scale_factor + add_offset) * get_nwm_prior.M3S_TO_CFS, 0.0)
                    return tc, times[t0:t1], vals_cfs
                if r.status_code == 404:
                    return None
                last_err = RuntimeError(f"HTTP {r.status_code}")
            except Exception as e:
                last_err = e
            time.sleep(0.5 * (2 ** attempt))
        logger.warning("Failed NWM chunk %d.%d: %s", tc, cj, last_err)
        return None

    written = 0
    t_all = time.time()
    for cj_idx, cj in enumerate(chunk_js, start=1):
        entries = by_chunk[cj]
        rids_in_chunk = [e[0] for e in entries]
        local_cols = [e[1] for e in entries]
        t_cj = time.time()

        daily_frames: Dict[int, List[pd.DataFrame]] = {rid: [] for rid in rids_in_chunk}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_chunk, tc, cj, local_cols) for tc in range(tc_start, tc_end + 1)]
            for fut in as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                _, t_slice, vals_cfs = res
                dates = pd.DatetimeIndex(t_slice).normalize()
                df_blk = pd.DataFrame(vals_cfs, index=dates)
                daily_blk = df_blk.groupby(level=0).mean()
                for col_i, rid in enumerate(rids_in_chunk):
                    s = daily_blk[col_i].dropna()
                    if not s.empty:
                        daily_frames[rid].append(pd.DataFrame({
                            "Date": s.index,
                            "prior_flow": s.to_numpy(dtype=float),
                        }))

        for rid in rids_in_chunk:
            parts = daily_frames[rid]
            if parts:
                df_out = (pd.concat(parts, ignore_index=True)
                          .sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True))
                df_out = df_out[df_out["Date"] >= start_ts].reset_index(drop=True)
                _atomic_write_csv(df_out, nwm_csv_path(nwm_dir, rid))
                written += 1

        elapsed = time.time() - t_all
        eta = (elapsed / cj_idx) * (len(chunk_js) - cj_idx)
        pct = 100.0 * cj_idx / len(chunk_js)
        logger.info("NWM: %d/%d chunks (%.1f%%) | cj=%d (%d reaches, %.1fs) | total=%d/%d | elapsed=%.0fm | eta=%.0fm",
                    cj_idx, len(chunk_js), pct, cj, len(rids_in_chunk), time.time() - t_cj,
                    written, len(todo_rids), elapsed / 60.0, eta / 60.0)

    logger.info("NWM v3 prefetch complete: wrote %d reaches in %.1fs", written, time.time() - t_all)
    return len(unique_rids), written


def main(argv=None) -> int:
    import combine_data

    parser = argparse.ArgumentParser(description="Parallel chunk-batched NOAA NWM v3.0 retrospective streamflow prefetcher.")
    parser.add_argument("--nwm-dir", default=os.getenv("OPENFLOW_NWM_PRIOR_DIR", "").strip() or DEFAULT_NWM_DIR)
    parser.add_argument("--start-year", type=int, default=2001)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--site", action="append")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    sites = list(args.site) if args.site else combine_data.get_site_ids()
    prefetch_all(sites, nwm_dir=args.nwm_dir, start_year=args.start_year,
                 workers=args.workers, force=args.force)
    return 0


if __name__ == "__main__":
    try:
        import config as openflow_config
        openflow_config.apply_profile_defaults()
    except Exception:
        pass
    sys.exit(main())
