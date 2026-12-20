"""One-pass parallel NASA Earthdata SMAP L3 Enhanced (SPL3SMP_E v006) extractor.

Instead of downloading 630 MB global daily HDF5 granules repeatedly per station,
this script streams only the Western US EASE-Grid 2.0 slice via `earthaccess.open`
(HTTP byte-range requests), computes quality-filtered AM/PM polygon means for
every configured station's HUC8 in a single pass, and writes compact per-HUC8
daily CSVs under `$OPENFLOW_SMAP_SERIES_DIR` (default `~/.cache/openflow_smap_series`).

`nasa_moisture.main()` reads these per-HUC8 CSVs automatically when present.
Incremental by default: dates already present in all HUC8 CSVs are skipped.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
from datetime import date, datetime, timedelta
import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(_HERE)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from data import nasa_moisture
from data.utils import data_utils

logger = logging.getLogger(__name__)

SMAP_LAUNCH_DATE = date(2015, 4, 1)
DEFAULT_SERIES_DIR = os.path.expanduser("~/.cache/openflow_smap_series")


def _series_dir(override: Optional[str] = None) -> str:
    d = (override or os.getenv("OPENFLOW_SMAP_SERIES_DIR", "") or DEFAULT_SERIES_DIR).strip()
    os.makedirs(d, exist_ok=True)
    return d


def _huc8_from_site(site_id: str, station_attrs: dict) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    rec = station_attrs.get(site_id) or {}
    huc8 = str(rec.get("huc8") or "").strip()[:8] or None
    lat = rec.get("lat") or rec.get("latitude")
    lon = rec.get("lon") or rec.get("longitude")
    if lat is None or lon is None:
        try:
            meta = data_utils.get_site_metadata(site_id)
            lat = meta.get("latitude")
            lon = meta.get("longitude")
        except Exception:
            pass
    if not huc8 and lat is not None and lon is not None:
        try:
            huc8 = data_utils.get_huc_from_coords(float(lat), float(lon), huc_level=8)
        except Exception:
            huc8 = None
    return huc8, (float(lat) if lat is not None else None), (float(lon) if lon is not None else None)


def _load_existing_series(series_dir: str, huc8: str) -> Dict[str, float]:
    path = os.path.join(series_dir, f"{huc8}.csv")
    if not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path)
        return dict(zip(df["Date"].astype(str), pd.to_numeric(df["soil_moisture"], errors="coerce")))
    except Exception:
        return {}


def _save_series(series_dir: str, huc8: str, date_map: Dict[str, float]) -> None:
    rows = [(d, v) for d, v in sorted(date_map.items()) if pd.notna(v)]
    df = pd.DataFrame(rows, columns=["Date", "soil_moisture"])
    tmp = os.path.join(series_dir, f".{huc8}.csv.tmp")
    out = os.path.join(series_dir, f"{huc8}.csv")
    df.to_csv(tmp, index=False)
    os.replace(tmp, out)


def _compute_grid_mapping(first_granule, huc_bboxes: Dict[str, Tuple[float, float, float, float]]):
    import earthaccess
    fs = earthaccess.open([first_granule])
    with h5py.File(fs[0], "r") as f:
        # EASE-Grid 2.0 9km global coordinates (1624 x 3856): derive exact 1D axes
        # from valid non-fill pixels across AM+PM swaths (with analytical EASE-2 fallback).
        grp = f["Soil_Moisture_Retrieval_Data_AM"]
        nrows, ncols = grp["soil_moisture"].shape
        # EASE-Grid 2.0 global cylindrical equal-area exact 1D coordinates:
        # lon spans [-180, +180] uniformly; sin(lat) spans [+sin(85.0445), -sin(85.0445)] uniformly
        import math
        max_sin = math.sin(math.radians(85.0445))
        lon_1d = -180.0 + (np.arange(ncols) + 0.5) * (360.0 / ncols)
        sin_lat = max_sin - (np.arange(nrows) + 0.5) * (2.0 * max_sin / nrows)
        lat_1d = np.degrees(np.arcsin(np.clip(sin_lat, -1.0, 1.0)))
    min_lon = min(b[0] for b in huc_bboxes.values()) - 0.15
    min_lat = min(b[1] for b in huc_bboxes.values()) - 0.15
    max_lon = max(b[2] for b in huc_bboxes.values()) + 0.15
    max_lat = max(b[3] for b in huc_bboxes.values()) + 0.15

    r_idx = np.where((lat_1d >= min_lat) & (lat_1d <= max_lat))[0]
    c_idx = np.where((lon_1d >= min_lon) & (lon_1d <= max_lon))[0]
    r0, r1 = int(r_idx.min()), int(r_idx.max()) + 1
    c0, c1 = int(c_idx.min()), int(c_idx.max()) + 1

    sub_lat = lat_1d[r0:r1]
    sub_lon = lon_1d[c0:c1]

    huc_slices: Dict[str, Tuple[slice, slice]] = {}
    for huc8, (w, s, e, n) in huc_bboxes.items():
        hr = np.where((sub_lat >= s) & (sub_lat <= n))[0]
        hc = np.where((sub_lon >= w) & (sub_lon <= e))[0]
        if len(hr) == 0:
            hr = np.array([int(np.argmin(np.abs(sub_lat - 0.5 * (s + n))))])
        if len(hc) == 0:
            hc = np.array([int(np.argmin(np.abs(sub_lon - 0.5 * (w + e))))])
        huc_slices[huc8] = (slice(int(hr.min()), int(hr.max()) + 1),
                            slice(int(hc.min()), int(hc.max()) + 1))
    return (r0, r1, c0, c1), huc_slices


_WORKER_FS = None
_WORKER_BOUNDS = None
_WORKER_SLICES = None


def _init_smap_worker(bounds, huc_slices):
    global _WORKER_FS, _WORKER_BOUNDS, _WORKER_SLICES
    os.environ["TQDM_DISABLE"] = "1"
    import earthaccess
    nasa_moisture._login_earthdata()
    _WORKER_FS = earthaccess.get_fsspec_https_session()
    _WORKER_BOUNDS = bounds
    _WORKER_SLICES = huc_slices


def _process_one_url(task: Tuple[str, str]) -> Tuple[str, Dict[str, float]]:
    dstr, url = task
    r0, r1, c0, c1 = _WORKER_BOUNDS
    huc_slices = _WORKER_SLICES
    out: Dict[str, List[float]] = {h: [] for h in huc_slices}
    last_err = None
    for attempt in range(3):
        try:
            with _WORKER_FS.open(url, "rb") as fobj:
                with h5py.File(fobj, "r") as f:
                    for grp_name, sm_name, qf_name in [
                        ("Soil_Moisture_Retrieval_Data_AM", "soil_moisture", "retrieval_qual_flag"),
                        ("Soil_Moisture_Retrieval_Data_PM", "soil_moisture_pm", "retrieval_qual_flag_pm"),
                        ("Soil_Moisture_Retrieval_Data_PM", "soil_moisture", "retrieval_qual_flag"),
                    ]:
                        if grp_name not in f:
                            continue
                        grp = f[grp_name]
                        if sm_name not in grp or qf_name not in grp:
                            continue
                        sm = np.asarray(grp[sm_name][r0:r1, c0:c1], dtype=np.float32)
                        qf = np.asarray(grp[qf_name][r0:r1, c0:c1], dtype=np.uint16)
                        valid = (
                            np.isfinite(sm)
                            & (sm != nasa_moisture.FILL_VALUE)
                            & (sm >= nasa_moisture.VALID_MIN)
                            & (sm <= nasa_moisture.VALID_MAX)
                            & ((qf & 1) == 0)
                        )
                        for huc8, (rs, cs) in huc_slices.items():
                            v = valid[rs, cs]
                            if np.any(v):
                                out[huc8].append(float(np.mean(sm[rs, cs][v])))
            means = {h: float(np.mean(vals)) for h, vals in out.items() if vals}
            return dstr, means
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (2 ** attempt))
    logger.warning("SMAP granule %s failed after 3 attempts: %s", dstr, last_err)
    return dstr, {}


def prefetch(
    sites: List[str],
    start_date: date,
    end_date: date,
    series_dir: Optional[str] = None,
    workers: int = 12,
    checkpoint_every: int = 100,
) -> Dict[str, int]:
    os.environ["TQDM_DISABLE"] = "1"
    import earthaccess
    from data import build_station_attributes as bsa

    sdir = _series_dir(series_dir)
    if nasa_moisture._login_earthdata() is None:
        raise RuntimeError("NASA Earthdata authentication failed")

    import json, requests
    from data import curate_regional_sites as crs
    station_attrs = bsa.load_station_attributes()
    from data.utils import data_utils
    site_coords: Dict[str, Tuple[float, float]] = {}
    # Reuse cached site coords if available (e.g. from previous run or ERA5 S3 index)
    for cand in (
        os.path.join(sdir, "_site_coords.json"),
        os.path.expanduser("~/.cache/openflow_era5_series/_coords_index.json"),
    ):
        if os.path.exists(cand):
            try:
                raw_c = json.load(open(cand))
                for k, v in raw_c.items():
                    if k not in site_coords and isinstance(v, list) and len(v) == 2:
                        site_coords[k] = (float(v[0]), float(v[1]))
            except Exception:
                pass
    # Batch-fetch any remaining exact (lat, lon) from USGS NWIS with retry
    usgs_nos = sorted({
        sid.split(":", 1)[1] for sid in sites
        if sid.startswith("USGS:") and sid not in site_coords
    })
    for i in range(0, len(usgs_nos), 80):
        chunk = usgs_nos[i:i+80]
        r = data_utils.request_with_retry(
            "https://waterservices.usgs.gov/nwis/site/",
            params={"format": "rdb", "sites": ",".join(chunk), "siteOutput": "basic"},
            timeout=45, retries=4,
        )
        if r is not None and r.status_code == 200:
            for row in crs.parse_rdb(r.text):
                sno = (row.get("site_no") or "").strip()
                try:
                    lat = float(row.get("dec_lat_va") or "")
                    lon = float(row.get("dec_long_va") or "")
                    site_coords[f"USGS:{sno}"] = (lat, lon)
                except ValueError:
                    pass
    if site_coords:
        sc_path = os.path.join(sdir, "_site_coords.json")
        with open(sc_path + ".tmp", "w") as f:
            json.dump({k: [v[0], v[1]] for k, v in sorted(site_coords.items())}, f, indent=2)
        os.replace(sc_path + ".tmp", sc_path)
    # DWR sites fallback via get_CODWR_flow
    for sid in sites:
        if sid.startswith("DWR:") and sid not in site_coords:
            try:
                from data import get_CODWR_flow
                abbrev = sid.split(":", 1)[1]
                r = requests.get(
                    "https://dwr.state.co.us/Rest/GET/api/v2/surfacewater/surfacewaterstations/",
                    params={"abbrev": abbrev, "format": "json"}, timeout=30,
                )
                recs = r.json().get("ResultList", []) if r.status_code == 200 else []
                if recs and recs[0].get("latitude") and recs[0].get("longitude"):
                    site_coords[sid] = (float(recs[0]["latitude"]), float(recs[0]["longitude"]))
            except Exception:
                pass

    # Group sites by HUC8 (or site_id if huc8 missing) and build ~0.25 deg (~27 km) SMAP boxes
    huc_pts: Dict[str, List[Tuple[float, float]]] = {}
    for sid in sites:
        if sid not in site_coords:
            continue
        h = str((station_attrs.get(sid) or {}).get("huc8") or "").strip()[:8] or sid.replace(":", "_")
        huc_pts.setdefault(h, []).append(site_coords[sid])
    huc_bboxes: Dict[str, Tuple[float, float, float, float]] = {}
    coords_index: Dict[str, List[float]] = {}
    for h, pts in huc_pts.items():
        lats = [pt[0] for pt in pts]
        lons = [pt[1] for pt in pts]
        huc_bboxes[h] = (min(lons) - 0.25, min(lats) - 0.25, max(lons) + 0.25, max(lats) + 0.25)
        coords_index[h] = [sum(lats) / len(lats), sum(lons) / len(lons)]
    # Save coord index so nasa_moisture.main(lat, lon) resolves cache with zero WBD network calls
    idx_path = os.path.join(sdir, "_coords_index.json")
    prev_idx = {}
    if os.path.exists(idx_path):
        try:
            prev_idx = json.load(open(idx_path))
        except Exception:
            pass
    prev_idx.update(coords_index)
    with open(idx_path + ".tmp", "w") as f:
        json.dump(prev_idx, f, indent=2)
    os.replace(idx_path + ".tmp", idx_path)
    logger.info("Resolved %d unique HUC8 SMAP boxes across %d / %d stations",
                len(huc_bboxes), len(site_coords), len(sites))

    existing: Dict[str, Dict[str, float]] = {
        h: _load_existing_series(sdir, h) for h in huc_bboxes
    }
    # A date is already complete only if every HUC8 has been attempted (tracked in _done_dates.txt)
    done_file = os.path.join(sdir, "_done_dates.json")
    done_by_hucset: set = set()
    if os.path.exists(done_file):
        try:
            import json
            meta = json.load(open(done_file))
            if set(meta.get("huc8s", [])) >= set(huc_bboxes.keys()):
                done_by_hucset = set(meta.get("dates", []))
        except Exception:
            pass

    eff_start = max(start_date, SMAP_LAUNCH_DATE)
    bbox = (
        min(b[0] for b in huc_bboxes.values()) - 0.2,
        min(b[1] for b in huc_bboxes.values()) - 0.2,
        max(b[2] for b in huc_bboxes.values()) + 0.2,
        max(b[3] for b in huc_bboxes.values()) + 0.2,
    )
    granules = earthaccess.search_data(
        short_name=nasa_moisture.SMAP_SHORT_NAME,
        version=nasa_moisture.SMAP_VERSION,
        temporal=(eff_start.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")),
        bounding_box=bbox,
    )
    if not granules:
        logger.warning("No SMAP granules found in [%s, %s]", eff_start, end_date)
        return {h: len(m) for h, m in existing.items()}

    pending = [
        g for g in granules
        if (nasa_moisture._granule_date(g) is not None
            and nasa_moisture._granule_date(g).strftime("%Y-%m-%d") not in done_by_hucset)
    ]
    logger.info("SMAP granules: %d total, %d pending extraction (%d workers)",
                len(granules), len(pending), workers)
    if not pending:
        return {h: len(m) for h, m in existing.items()}

    bounds, huc_slices = _compute_grid_mapping(pending[0], huc_bboxes)
    logger.info("Fixed EASE-Grid 2.0 Western US slice: rows=%d..%d cols=%d..%d", *bounds)

    def _flush():
        import json
        for h, m in existing.items():
            _save_series(sdir, h, m)
        with open(done_file + ".tmp", "w") as f:
            json.dump({"huc8s": sorted(huc_bboxes.keys()), "dates": sorted(done_by_hucset)}, f)
        os.replace(done_file + ".tmp", done_file)

    os.environ["TQDM_DISABLE"] = "1"
    tasks: List[Tuple[str, str]] = []
    for g in pending:
        d = nasa_moisture._granule_date(g)
        links = g.data_links() if hasattr(g, "data_links") else []
        if d is not None and links:
            tasks.append((d.strftime("%Y-%m-%d"), links[0]))

    total_n = len(tasks)
    completed = 0
    t_start = time.time()
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_smap_worker,
        initargs=(bounds, huc_slices),
    ) as ex:
        futs = [ex.submit(_process_one_url, t) for t in tasks]
        for fut in as_completed(futs):
            dstr, means = fut.result()
            completed += 1
            if dstr and means:
                done_by_hucset.add(dstr)
                for h, val in means.items():
                    existing[h][dstr] = val
            elif dstr:
                done_by_hucset.add(dstr)
            if completed % 10 == 0 or completed == total_n:
                elapsed = max(0.1, time.time() - t_start)
                rate_min = (completed / elapsed) * 60.0
                eta_min = ((total_n - completed) / max(1e-6, rate_min))
                pct = 100.0 * completed / max(1, total_n)
                logger.info(
                    "SMAP: %d/%d (%.1f%%) | %.1f/min | elapsed=%.1fm | eta=%.0fm | last=%s (%d HUC8s)",
                    completed, total_n, pct, rate_min, elapsed / 60.0, eta_min, dstr, len(means),
                )
            if completed % min(checkpoint_every, 50) == 0:
                _flush()
    _flush()
    return {h: len(m) for h, m in existing.items()}


def main(argv=None) -> int:
    import combine_data
    parser = argparse.ArgumentParser(description="One-pass parallel SMAP L3 Enhanced pre-extractor")
    parser.add_argument("--start", default="2015-04-01")
    parser.add_argument("--end", default=date.today().strftime("%Y-%m-%d"))
    parser.add_argument("--series-dir", default=None)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--site", action="append", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    sites = args.site if args.site else combine_data.get_site_ids()
    s = datetime.strptime(args.start, "%Y-%m-%d").date()
    e = datetime.strptime(args.end, "%Y-%m-%d").date()
    res = prefetch(sites, s, e, series_dir=args.series_dir, workers=args.workers)
    logger.info("SMAP prefetch complete: %d HUC8 CSVs updated", len(res))
    return 0


if __name__ == "__main__":
    try:
        import config as openflow_config
        openflow_config.apply_profile_defaults()
    except Exception:
        pass
    raise SystemExit(main())
