"""
Basin groundwater storage anomaly from USGS NWIS monitoring wells (Phase 7).

Queries zero-auth USGS NWIS Daily Values (`dv`, parameter `72019` = depth to
water level, feet below land surface) for groundwater monitoring wells
(`siteType=GW`) inside the station's HUC8 (with HUC6 fallback), converts each
well's depth-to-water timeseries into a standardized storage anomaly
(`-(depth - median) / iqr`, so **positive = higher water table / wetter
aquifer**, **negative = depleted groundwater**), and averages across wells in
the basin to produce `[Date, gw_storage_index]`.

Degrades cleanly to an empty frame (`gw_observed = 0`) when no monitoring
wells report daily groundwater levels in the basin or when
`OPENFLOW_DISABLE_GROUNDWATER=1` is set.
"""

from datetime import datetime
import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data.utils import data_utils

logger = logging.getLogger(__name__)

USGS_SITE_URL = "https://waterservices.usgs.gov/nwis/site/"
USGS_DV_URL = "https://waterservices.usgs.gov/nwis/dv/"
GW_PARAM_CD = "72019"   # Depth to water level, feet below land surface
GW_CHUNK_DAYS = 10 * 366
MAX_WELLS_PER_BASIN = 5

GROUNDWATER_COLUMNS = ['gw_storage_index']

_WELL_CACHE: Dict[str, List[str]] = {}


def _disabled() -> bool:
    return os.getenv('OPENFLOW_DISABLE_GROUNDWATER', '').strip() in ('1', 'true', 'True')


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=['Date', *GROUNDWATER_COLUMNS])


def find_basin_wells(
    huc_id: Optional[str],
    max_wells: int = MAX_WELLS_PER_BASIN,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    start_date=None,
    end_date=None,
) -> List[str]:
    """
    Find USGS groundwater monitoring wells (`siteType=GW`) reporting daily
    water-level depth (`72019`) inside `huc_id` (8-digit HUC, with regional
    `bBox` fallback around `(lat, lon)` when the HUC8 has no active daily GW
    wells; USGS NWIS rejects 6-digit HUCs with HTTP 400). When `start_date` /
    `end_date` are provided, filters to `dv` series overlapping the requested
    period and ranks wells by overlap length.
    """
    huc_clean = str(huc_id).strip() if huc_id else ''
    req_start = pd.Timestamp(start_date).strftime('%Y-%m-%d') if start_date is not None else ''
    req_end = pd.Timestamp(end_date).strftime('%Y-%m-%d') if end_date is not None else ''
    cache_key = (
        f"{huc_clean}:{round(float(lat), 2) if lat is not None else ''}:"
        f"{round(float(lon), 2) if lon is not None else ''}:{req_start}:{req_end}"
    )
    if cache_key in _WELL_CACHE:
        return list(_WELL_CACHE[cache_key])

    queries: List[Dict[str, str]] = []
    if len(huc_clean) in (2, 8) and huc_clean.isdigit():
        queries.append({'huc': huc_clean})
    if lat is not None and lon is not None:
        w = round(float(lon) - 0.75, 4)
        s = round(float(lat) - 0.75, 4)
        e = round(float(lon) + 0.75, 4)
        n = round(float(lat) + 0.75, 4)
        queries.append({'bBox': f"{w},{s},{e},{n}"})
    if not queries:
        return []

    for spatial_filter in queries:
        params = {
            'format': 'rdb',
            **spatial_filter,
            'siteType': 'GW',
            'parameterCd': GW_PARAM_CD,
            'hasDataTypeCd': 'dv',
            'seriesCatalogOutput': 'true',
        }
        if req_start:
            params['startDT'] = req_start
        resp = data_utils.request_with_retry(
            USGS_SITE_URL,
            params=params,
            timeout=30,
            retries=2,
        )
        if resp is None or not resp.text:
            continue
        lines = [ln for ln in resp.text.splitlines() if ln and not ln.startswith('#')]
        if len(lines) < 3:
            continue
        hdr = lines[0].split('\t')
        scores: Dict[str, int] = {}
        for ln in lines[2:]:
            parts = ln.split('\t')
            if len(parts) < len(hdr):
                continue
            row = dict(zip(hdr, parts))
            if (row.get('parm_cd') or '').strip() != GW_PARAM_CD:
                continue
            dtype = (row.get('data_type_cd') or '').strip()
            if dtype and dtype != 'dv':
                continue
            sno = (row.get('site_no') or '').strip()
            if not sno:
                continue
            b_dt = (row.get('begin_date') or '').strip()[:10]
            e_dt = (row.get('end_date') or '').strip()[:10]
            if req_start and e_dt and e_dt < req_start:
                continue
            if req_end and b_dt and b_dt > req_end:
                continue
            try:
                cnt = int(float(row.get('count_nu') or 0))
            except ValueError:
                cnt = 0
            if cnt < 365:
                continue
            # Prefer wells with maximal overlap with the requested window.
            score = cnt
            if req_start and req_end and b_dt and e_dt:
                try:
                    ov_start = max(pd.Timestamp(req_start), pd.Timestamp(b_dt))
                    ov_end = min(pd.Timestamp(req_end), pd.Timestamp(e_dt))
                    ov_days = max(0, int((ov_end - ov_start).days))
                    if ov_days < 30:
                        continue
                    score = ov_days
                except Exception:
                    pass
            if score > scores.get(sno, 0):
                scores[sno] = score
        if scores:
            ranked = [s for s, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max_wells]]
            _WELL_CACHE[cache_key] = ranked
            return list(ranked)

    _WELL_CACHE[cache_key] = []
    return []


def parse_gw_dv_rdb(text: str) -> pd.DataFrame:
    """
    Parse a USGS Daily Values RDB response for `72019` (depth to water) into
    DataFrame[Date, site_no, depth_ft].
    """
    rows = []
    if not text:
        return pd.DataFrame(columns=['Date', 'site_no', 'depth_ft'])
    # RDB multi-site responses emit a new header block per site.
    date_idx = 2
    site_idx = 1
    val_indices: List[int] = []
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        if line.startswith('agency_cd\t'):
            hdr = line.split('\t')
            site_idx = hdr.index('site_no') if 'site_no' in hdr else 1
            date_idx = hdr.index('datetime') if 'datetime' in hdr else 2
            val_indices = [
                i for i, col in enumerate(hdr)
                if f'_{GW_PARAM_CD}_' in col and not col.endswith('_cd')
            ]
            continue
        if not line.startswith('USGS\t') or not val_indices:
            continue
        parts = line.split('\t')
        if len(parts) <= max(date_idx, site_idx):
            continue
        d_raw = parts[date_idx][:10]
        sno = parts[site_idx].strip()
        for vi in val_indices:
            if vi >= len(parts) or not parts[vi]:
                continue
            try:
                val = float(parts[vi])
            except ValueError:
                continue
            if not np.isfinite(val) or val < -50.0 or val > 5000.0:
                continue
            rows.append((d_raw, sno, val))
            break
    if not rows:
        return pd.DataFrame(columns=['Date', 'site_no', 'depth_ft'])
    df = pd.DataFrame(rows, columns=['Date', 'site_no', 'depth_ft'])
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce').dt.normalize()
    return df.dropna(subset=['Date']).reset_index(drop=True)


def standardize_well_anomalies(well_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert per-well depth-to-water (ft below surface) into a robust basin
    groundwater storage anomaly (`gw_storage_index`):
      - Higher depth = deeper water table = LOWER groundwater storage, so we negate.
      - Robustly standardize each well by `(median - depth) / max(iqr / 1.349, 0.5)`
        clipped to [-4, 4], then average across available wells per day.
    """
    if well_df is None or well_df.empty:
        return _empty()
    parts = []
    for _, grp in well_df.groupby('site_no'):
        d = pd.to_numeric(grp['depth_ft'], errors='coerce').dropna()
        if len(d) < 10:
            continue
        med = float(np.median(d))
        q75, q25 = np.percentile(d, [75, 25])
        scale = max(float(q75 - q25) / 1.349, 0.5)
        anom = np.clip((med - grp['depth_ft'].to_numpy(dtype=float)) / scale, -4.0, 4.0)
        parts.append(pd.DataFrame({'Date': grp['Date'].to_numpy(), 'gw_storage_index': anom}))
    if not parts:
        return _empty()
    stacked = pd.concat(parts, ignore_index=True)
    daily = stacked.groupby('Date', as_index=False)['gw_storage_index'].mean()
    return daily.sort_values('Date').reset_index(drop=True)


def get_groundwater_anomaly(
    huc_id: Optional[str],
    start_date,
    end_date,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
) -> pd.DataFrame:
    """
    Public API: daily `[Date, gw_storage_index]` groundwater anomaly for `huc_id`
    (with optional `(lat, lon)` regional `bBox` fallback) over `[start_date, end_date]`.
    Returns empty cleanly if disabled or no wells.
    """
    if _disabled():
        logger.info("OPENFLOW_DISABLE_GROUNDWATER set -- skipping USGS groundwater wells")
        return _empty()
    wells = find_basin_wells(
        huc_id, lat=lat, lon=lon, start_date=start_date, end_date=end_date,
    )
    if not wells:
        return _empty()
    frames = []
    start_dt = pd.Timestamp(start_date).to_pydatetime()
    end_dt = pd.Timestamp(end_date).to_pydatetime()
    for cs, ce in data_utils.date_chunks(start_dt, end_dt, GW_CHUNK_DAYS):
        resp = data_utils.request_with_retry(
            USGS_DV_URL,
            params={
                'sites': ','.join(wells),
                'parameterCd': GW_PARAM_CD,
                'startDT': cs.strftime('%Y-%m-%d'),
                'endDT': ce.strftime('%Y-%m-%d'),
                'siteStatus': 'all',
                'format': 'rdb',
            },
            timeout=60,
            retries=2,
        )
        if resp is None:
            continue
        parsed = parse_gw_dv_rdb(resp.text)
        if not parsed.empty:
            frames.append(parsed)
    if not frames:
        return _empty()
    all_wells = pd.concat(frames, ignore_index=True)
    return standardize_well_anomalies(all_wells)
