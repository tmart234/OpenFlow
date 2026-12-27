"""
USBR RISE reservoir storage + release timeseries by site.

For regulated rivers, downstream flow is heavily driven by reservoir
operations (releases) and storage state (how full the basin is). This module
maps a site_id to one or more upstream reservoirs via .github/reservoir_mapping.txt
and pulls daily storage (acre-feet) + release (cfs) from the public USBR RISE
catalog API.

Public API:
    main(site_id, start_date, end_date) -> DataFrame[Date, reservoir_storage,
                                                     reservoir_release]

Stations with no mapping entry (e.g. unregulated headwater gauges) get an
empty DataFrame back; combine_data treats that as "0 / not observed", which
is the correct semantic.
"""

import argparse
import logging
import os
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data.utils import data_utils

logger = logging.getLogger(__name__)
if not logging.getLogger().hasHandlers():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

RISE_RESULT_URL = "https://data.usbr.gov/rise/api/result"
CWMS_TS_URL = "https://cwms-data.usace.army.mil/cwms-data/timeseries"
RESERVOIR_RFC_KNOWN_DAYS = 5
CWMS_CHUNK_DAYS = 365

# Reservoir mapping config lives alongside site_ids.txt in .github/.
_DEFAULT_MAPPING = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    '.github', 'reservoir_mapping.txt',
)


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=['Date', 'reservoir_storage', 'reservoir_release'])


def _to_date(d) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return datetime.strptime(str(d)[:10], '%Y-%m-%d').date()


def load_reservoir_specs(path: Optional[str] = None) -> Dict[str, List[dict]]:
    """
    Parse `.github/reservoir_mapping.txt` (backward-compatible 4-to-6 columns):
      `site_id, reservoir_name, storage_itemId, release_itemId[, capacity_af[, outflow_nws_lid]]`

    Returns `{site_id: [{'name', 'storage_id', 'release_id', 'capacity_af', 'outflow_nws_lid'}, ...]}`.
    """
    if path is None:
        path = _DEFAULT_MAPPING
    specs: Dict[str, List[dict]] = {}
    if not os.path.exists(path):
        logger.info("No reservoir mapping file at %s -- all stations unregulated", path)
        return specs
    try:
        with open(path, 'r') as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith('#'):
                    continue
                parts = [p.strip() for p in line.split(',')]
                if len(parts) < 3:
                    logger.warning("Skipping malformed reservoir mapping line: %s", raw.rstrip())
                    continue
                site_id = parts[0]
                reservoir = parts[1]
                storage = parts[2] or None
                release = parts[3] if len(parts) >= 4 and parts[3] else None
                cap_af = None
                if len(parts) >= 5 and parts[4]:
                    try:
                        v = float(parts[4])
                        if np.isfinite(v) and v > 0.0:
                            cap_af = v
                    except ValueError:
                        logger.warning("Ignoring invalid capacity_af on line: %s", raw.rstrip())
                outflow_lid = None
                if len(parts) >= 6 and parts[5]:
                    raw_lid = parts[5]
                    outflow_lid = raw_lid if raw_lid.upper().startswith('USACE:') else raw_lid.upper()
                specs.setdefault(site_id, []).append({
                    'name': reservoir,
                    'storage_id': storage,
                    'release_id': release,
                    'capacity_af': cap_af,
                    'outflow_nws_lid': outflow_lid,
                })
    except OSError as e:
        logger.warning("Could not read reservoir mapping %s: %s", path, e)
    return specs


def load_mapping(path: Optional[str] = None) -> dict:
    """
    Parse the reservoir-mapping config into
        {site_id: [(reservoir_name, storage_itemId, release_itemId), ...]}.

    Stations without entries are simply absent from the returned dict, which
    the caller treats as "no reservoir for this station".
    """
    specs = load_reservoir_specs(path)
    return {
        sid: [(e['name'], e['storage_id'], e['release_id']) for e in entries]
        for sid, entries in specs.items()
    }


def site_capacity_af(site_id: str, mapping_path: Optional[str] = None) -> Optional[float]:
    """Sum configured usable storage capacities (acre-feet) across reservoirs mapped to `site_id`."""
    entries = load_reservoir_specs(mapping_path).get(site_id) or []
    caps = [float(e['capacity_af']) for e in entries if e.get('capacity_af') and e['capacity_af'] > 0.0]
    return float(sum(caps)) if caps else None


def site_outflow_lids(site_id: str, mapping_path: Optional[str] = None) -> List[str]:
    """Return configured zero-auth NWS NWPS/RFC operational outflow LIDs mapped to `site_id`."""
    entries = load_reservoir_specs(mapping_path).get(site_id) or []
    return [str(e['outflow_nws_lid']) for e in entries if e.get('outflow_nws_lid')]


def site_known_days(site_id: str, max_days: int = 14, mapping_path: Optional[str] = None) -> int:
    """
    Decoder horizon (days) where an operator-coordinated NWS RFC outflow
    forecast is expected for `site_id`. Returns `0` when no `outflow_nws_lid`
    is mapped (strictly causal held current release with zero leakage).
    """
    return min(RESERVOIR_RFC_KNOWN_DAYS, int(max_days)) if site_outflow_lids(site_id, mapping_path) else 0


def _parse_cwms_spec(spec: Optional[str]) -> Optional[Tuple[str, str]]:
    """Parse `USACE:<OFFICE>:<TS_NAME>` into `(office, ts_name)`; None for non-USACE specs."""
    if not spec or not str(spec).upper().startswith('USACE:'):
        return None
    parts = str(spec).split(':', 2)
    if len(parts) != 3 or not parts[1].strip() or not parts[2].strip():
        return None
    return parts[1].strip().upper(), parts[2].strip()


def fetch_cwms_series(office: str, ts_name: str, start_date, end_date) -> pd.DataFrame:
    """
    Zero-auth US Army Corps of Engineers (USACE) CWMS Data API timeseries
    fetcher (`cwms-data.usace.army.mil`), covering Eastern/Appalachian dams
    (e.g. Summersville/Gauley, Bluestone/New River, Sutton/Elk).

    Queries in 365-day chunks and collapses sub-daily observations (15-min/1-hr)
    to daily means `[Date, value]`. Returns empty DataFrame on any failure.
    """
    if not office or not ts_name:
        return pd.DataFrame(columns=['Date', 'value'])

    start = _to_date(start_date)
    end = _to_date(end_date)
    headers = {'Accept': 'application/json;version=2', 'User-Agent': 'OpenFlow/1.0'}
    rows: List[Tuple[str, float]] = []

    for cs, ce in data_utils.date_chunks(start, end, CWMS_CHUNK_DAYS):
        params = {
            'name': ts_name,
            'office': office,
            'begin': cs.strftime('%Y-%m-%dT00:00:00Z'),
            'end': ce.strftime('%Y-%m-%dT23:59:59Z'),
            'page-size': '50000',
        }
        resp = data_utils.request_with_retry(CWMS_TS_URL, params=params, headers=headers)
        if resp is None:
            continue
        try:
            payload = resp.json()
        except ValueError:
            continue
        for entry in (payload.get('values') or []):
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            ts_ms, val = entry[0], entry[1]
            if ts_ms is None or val is None:
                continue
            try:
                fval = float(val)
                if not np.isfinite(fval) or fval < 0.0:
                    continue
                day_str = pd.Timestamp(int(ts_ms), unit='ms', tz='UTC').strftime('%Y-%m-%d')
                rows.append((day_str, fval))
            except (TypeError, ValueError):
                continue

    if not rows:
        return pd.DataFrame(columns=['Date', 'value'])
    df = pd.DataFrame(rows, columns=['Date', 'value'])
    df = df.groupby('Date', as_index=False)['value'].mean()
    return df.sort_values('Date').reset_index(drop=True)


def fetch_reservoir_series(item_id, start_date, end_date) -> pd.DataFrame:
    """Dispatch `USACE:<office>:<ts>` to USACE CWMS, or numeric itemId to USBR RISE."""
    if not item_id:
        return pd.DataFrame(columns=['Date', 'value'])
    cwms = _parse_cwms_spec(item_id)
    if cwms is not None:
        return fetch_cwms_series(cwms[0], cwms[1], start_date, end_date)
    return fetch_rise_series(item_id, start_date, end_date)


def fetch_live_planned_release(
    site_id: str,
    dates: pd.DatetimeIndex,
    *,
    tz: str = 'America/Denver',
    mapping_path: Optional[str] = None,
) -> pd.Series:
    """
    Zero-auth operational reservoir release forecast (daily cfs) from:
      - Public NWS NWPS / RFC dam-outflow LIDs (e.g. `GRZU1`, `RUDC2`, `ALTC2`, `ARCN5`), OR
      - Public USACE CWMS operational forecast series (e.g.
        `USACE:LRH:Summersville-Outflow.Flow.Inst.1Hour.0.CELRH-FCST-DAILY`).

    Returns a daily `pd.Series` indexed by `dates` (NaN on days or unregulated
    stations without an active release schedule so the decoder cleanly holds
    the anchor day's current release).
    """
    raw_idx = pd.DatetimeIndex(pd.to_datetime(dates))
    idx = (raw_idx.tz_localize(None) if raw_idx.tz is not None else raw_idx).normalize()
    lids = site_outflow_lids(site_id, mapping_path)
    if not lids or len(idx) == 0:
        return pd.Series(np.nan, index=idx, dtype='float64')

    from data import nwps
    parts: List[pd.Series] = []
    for lid in lids:
        cwms = _parse_cwms_spec(lid)
        if cwms is not None:
            try:
                cdf = fetch_cwms_series(cwms[0], cwms[1], idx.min(), idx.max())
                if not cdf.empty:
                    s = pd.Series(
                        pd.to_numeric(cdf['value'], errors='coerce').to_numpy(dtype=float),
                        index=pd.DatetimeIndex(pd.to_datetime(cdf['Date'])),
                    )
                    parts.append(s.reindex(idx))
            except Exception as e:
                logger.debug("USACE CWMS planned outflow unavailable for %s (%s): %s", site_id, lid, e)
            continue
        try:
            payload = nwps.get_stageflow(lid)
            fc = nwps.parse_series(payload, 'forecast') if payload else pd.DataFrame()
            if fc is None or fc.empty:
                continue
            fc = fc.dropna(subset=['flow_cfs'])
            if fc.empty:
                continue
            local = fc.set_index('time')['flow_cfs'].tz_convert(tz)
            daily = local.groupby(local.index.date).mean()
            daily.index = pd.DatetimeIndex(daily.index)
            parts.append(daily.reindex(idx))
        except Exception as e:
            logger.debug("NWPS planned outflow unavailable for %s (%s): %s", site_id, lid, e)

    if not parts:
        return pd.Series(np.nan, index=idx, dtype='float64')
    frame = pd.concat(parts, axis=1)
    # Sum across reservoirs on days where at least one reservoir has a forecast
    valid_any = frame.notna().any(axis=1)
    total = frame.fillna(0.0).sum(axis=1)
    return total.where(valid_any, np.nan).astype('float64')


def fetch_rise_series(item_id, start_date, end_date) -> pd.DataFrame:
    """
    Pull a single RISE catalog-item timeseries as a [Date, value] frame.

    RISE's `/result` endpoint paginates; the public API caps page size, so we
    walk forward until the next-page URL is exhausted. Empty DataFrame on any
    failure -- the spine treats it as missing.
    """
    if not item_id:
        return pd.DataFrame(columns=['Date', 'value'])

    start = _to_date(start_date)
    end = _to_date(end_date)
    params = {
        'itemId': str(item_id),
        'after': start.strftime('%Y-%m-%dT00:00:00Z'),
        'before': end.strftime('%Y-%m-%dT23:59:59Z'),
        'order': 'ASC',
        'itemsPerPage': '10000',
    }
    headers = {'Accept': 'application/vnd.api+json'}

    rows: List[Tuple[str, float]] = []
    url = RISE_RESULT_URL
    next_params = params
    safety = 200  # hard cap on pagination loops to avoid runaway requests
    while url and safety > 0:
        safety -= 1
        response = data_utils.request_with_retry(url, params=next_params, headers=headers)
        if response is None:
            break
        try:
            payload = response.json()
        except ValueError:
            break
        page = payload.get('data') or []
        for item in page:
            attrs = item.get('attributes') or {}
            ts = attrs.get('dateTime') or attrs.get('resultDateTime')
            val = attrs.get('result')
            if ts is None or val is None:
                continue
            try:
                rows.append((str(ts)[:10], float(val)))
            except (TypeError, ValueError):
                continue
        # Next-page link: JSON:API uses links.next as an absolute URL with
        # query string baked in; once we follow it we drop params.
        links = payload.get('links') or {}
        nxt = links.get('next')
        # A short page is the last one. RISE still advertises a next link
        # there, and requesting it fails (retried, then abandoned), which cost
        # ~10 s and an error log per series on every training run.
        if not nxt or nxt == url or len(page) < int(params['itemsPerPage']):
            break
        url = nxt
        next_params = None

    if not rows:
        return pd.DataFrame(columns=['Date', 'value'])
    df = pd.DataFrame(rows, columns=['Date', 'value'])
    # Collapse any duplicate dates within the series (hourly -> daily).
    df = df.groupby('Date', as_index=False)['value'].mean()
    return df.sort_values('Date').reset_index(drop=True)


def get_reservoir(site_id, start_date, end_date,
                  mapping_path: Optional[str] = None) -> pd.DataFrame:
    """
    Resolve the reservoir(s) mapped to site_id, fetch storage + release from
    RISE, and return a daily DataFrame[Date, reservoir_storage, reservoir_release]
    over the requested window.

    If multiple reservoirs map to one site, storage and release are summed
    (total water held back upstream, total outflow). Returns an empty frame
    when there is no mapping entry, mirroring the SWE / SMAP graceful pattern.
    """
    mapping = load_mapping(mapping_path)
    entries = mapping.get(site_id)
    if not entries:
        return _empty()

    storage_frames = []
    release_frames = []
    for reservoir_name, storage_id, release_id in entries:
        if storage_id:
            ts = fetch_reservoir_series(storage_id, start_date, end_date)
            if not ts.empty:
                ts = ts.rename(columns={'value': 'reservoir_storage'})
                storage_frames.append(ts)
        if release_id:
            tr = fetch_reservoir_series(release_id, start_date, end_date)
            if not tr.empty:
                tr = tr.rename(columns={'value': 'reservoir_release'})
                release_frames.append(tr)
        logger.info("Site %s reservoir %s: storage=%s release=%s",
                    site_id, reservoir_name,
                    'yes' if storage_id else '-',
                    'yes' if release_id else '-')

    def _sum_by_date(frames, col):
        if not frames:
            return pd.DataFrame(columns=['Date', col])
        combined = pd.concat(frames, ignore_index=True)
        return combined.groupby('Date', as_index=False)[col].sum()

    storage_total = _sum_by_date(storage_frames, 'reservoir_storage')
    release_total = _sum_by_date(release_frames, 'reservoir_release')

    if storage_total.empty and release_total.empty:
        return _empty()

    merged = (storage_total
              .merge(release_total, on='Date', how='outer')
              .sort_values('Date')
              .reset_index(drop=True))
    if 'reservoir_storage' not in merged.columns:
        merged['reservoir_storage'] = float('nan')
    if 'reservoir_release' not in merged.columns:
        merged['reservoir_release'] = float('nan')
    return merged[['Date', 'reservoir_storage', 'reservoir_release']]


def main(site_id, start_date, end_date,
         mapping_path: Optional[str] = None) -> pd.DataFrame:
    df = get_reservoir(site_id, start_date, end_date, mapping_path=mapping_path)
    data_utils.preview_data(df)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Fetch USBR RISE reservoir storage + release for a site.')
    parser.add_argument('--site-id', type=str, required=True, help='e.g. USGS:09163500')
    parser.add_argument('--start-date', type=str, required=True, help='YYYY-MM-DD')
    parser.add_argument('--end-date', type=str, required=True, help='YYYY-MM-DD')
    parser.add_argument('--mapping', type=str, default=None,
                        help='Override path to reservoir_mapping.txt')
    args = parser.parse_args()
    main(args.site_id, args.start_date, args.end_date, mapping_path=args.mapping)
