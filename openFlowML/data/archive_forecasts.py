"""
Causal Daily Operational Forecast Archiver (Phase C).

Snapshots live operational external forecasts (`multimodel_nwp`, `glofas`, `nwm`,
`rfc`) stamped with the exact UTC `issue_date` into partitioned Parquet/JSONL
files so Level-2 Meta-Stacker training (Phase D) has strictly causal
`(site_id, issue_date, valid_date, lead_day, source, ...)` pairs with zero
hindsight leakage.

CLI usage:
    python openFlowML/data/archive_forecasts.py --archive-dir forecast_archive \
        --site DGA:10704002 --site USGS:09070500
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(_HERE)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from data import gauge_providers, get_forecast, get_glofas_prior

logger = logging.getLogger(__name__)

ARCHIVE_COLUMNS = [
    'site_id',
    'issue_date',
    'issued_at_utc',
    'valid_date',
    'lead_day',
    'source',
    'flow_cfs',
    'flow_spread_cfs',
    'tmin_c',
    'tmax_c',
    'precip_mm',
    'precip_spread_mm',
    'temp_spread_c',
]


def _safe_site_slug(site_id: str) -> str:
    return str(site_id).replace(':', '_').replace('/', '_')


def normalize_snapshot_rows(
    site_id: str,
    source: str,
    df: pd.DataFrame,
    issue_date: Optional[str] = None,
    issued_at_utc: Optional[str] = None,
) -> pd.DataFrame:
    """
    Convert a daily forecast DataFrame from any external source into the
    canonical causal forecast-archive schema, strictly dropping any rows where
    `valid_date <= issue_date` (keeping only genuine future leads >= 1).
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=ARCHIVE_COLUMNS)

    now_utc = issued_at_utc or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    iss = pd.Timestamp(issue_date or now_utc[:10]).normalize()

    work = df.copy()
    if 'Date' not in work.columns:
        return pd.DataFrame(columns=ARCHIVE_COLUMNS)
    work['valid_ts'] = pd.to_datetime(work['Date'], errors='coerce').dt.normalize()
    work = work.dropna(subset=['valid_ts'])
    work['lead_day'] = (work['valid_ts'] - iss).dt.days.astype(int)
    work = work[work['lead_day'] >= 1].copy()
    if work.empty:
        return pd.DataFrame(columns=ARCHIVE_COLUMNS)

    def _num(col_names: Sequence[str]) -> np.ndarray:
        for c in col_names:
            if c in work.columns:
                return pd.to_numeric(work[c], errors='coerce').to_numpy(dtype=float)
        return np.full(len(work), np.nan, dtype=float)

    # OpenFlow weather frames store TMIN/TMAX in tenths of deg C; normalize to deg C
    tmin = _num(['TMIN', 'tmin_c'])
    tmax = _num(['TMAX', 'tmax_c'])
    if 'TMIN' in work.columns and np.nanmax(np.abs(tmin)) > 80.0:
        tmin = tmin / 10.0
    if 'TMAX' in work.columns and np.nanmax(np.abs(tmax)) > 80.0:
        tmax = tmax / 10.0

    out = pd.DataFrame({
        'site_id': str(site_id),
        'issue_date': iss.strftime('%Y-%m-%d'),
        'issued_at_utc': now_utc,
        'valid_date': work['valid_ts'].dt.strftime('%Y-%m-%d'),
        'lead_day': work['lead_day'].to_numpy(dtype=int),
        'source': str(source),
        'flow_cfs': _num(['prior_flow', 'flow_cfs', 'Max Flow']),
        'flow_spread_cfs': _num(['glofas_spread', 'flow_spread_cfs']),
        'tmin_c': tmin,
        'tmax_c': tmax,
        'precip_mm': _num(['precipitation', 'precip_mm']),
        'precip_spread_mm': _num(['precip_spread_intermodel', 'precip_spread_mm']),
        'temp_spread_c': _num(['temp_spread_intermodel', 'temp_spread_c']),
    })
    return out.sort_values(['lead_day']).reset_index(drop=True)


def save_forecast_snapshot(
    rows: pd.DataFrame,
    archive_dir: str,
    site_id: str,
) -> Optional[str]:
    """
    Append deduplicated causal forecast rows for `site_id` under `archive_dir`.
    Deduplicates strictly on `(site_id, issue_date, valid_date, source)` so
    re-running on the same day is idempotent while historical issue dates remain
    immutable.
    """
    if rows is None or rows.empty:
        return None
    os.makedirs(archive_dir, exist_ok=True)
    slug = _safe_site_slug(site_id)
    pq_path = os.path.join(archive_dir, f'{slug}.parquet')
    jsonl_path = os.path.join(archive_dir, f'{slug}.jsonl')

    existing = load_forecast_archive(archive_dir, [site_id])
    combined = pd.concat([existing, rows], ignore_index=True) if not existing.empty else rows.copy()
    combined = combined.drop_duplicates(
        subset=['site_id', 'issue_date', 'valid_date', 'source'], keep='last',
    ).sort_values(['issue_date', 'source', 'lead_day']).reset_index(drop=True)

    try:
        combined.to_parquet(pq_path, index=False)
        return pq_path
    except Exception:
        with open(jsonl_path, 'w', encoding='utf-8') as f:
            for rec in combined.to_dict(orient='records'):
                f.write(json.dumps(rec) + '\n')
        return jsonl_path


def load_forecast_archive(
    archive_dir: str,
    sites: Optional[Sequence[str]] = None,
    source: Optional[str] = None,
) -> pd.DataFrame:
    """Load archived causal operational forecasts for `sites` (or all sites)."""
    if not archive_dir or not os.path.isdir(archive_dir):
        return pd.DataFrame(columns=ARCHIVE_COLUMNS)

    paths: List[str] = []
    if sites:
        for sid in sites:
            slug = _safe_site_slug(sid)
            for ext in ('.parquet', '.jsonl'):
                p = os.path.join(archive_dir, f'{slug}{ext}')
                if os.path.exists(p):
                    paths.append(p)
                    break
    else:
        for fn in sorted(os.listdir(archive_dir)):
            if fn.endswith('.parquet') or fn.endswith('.jsonl'):
                paths.append(os.path.join(archive_dir, fn))

    parts = []
    for p in paths:
        try:
            if p.endswith('.parquet'):
                parts.append(pd.read_parquet(p))
            else:
                with open(p, 'r', encoding='utf-8') as f:
                    recs = [json.loads(ln) for ln in f if ln.strip()]
                if recs:
                    parts.append(pd.DataFrame(recs))
        except Exception as e:
            logger.warning("Could not read forecast archive %s: %s", p, e)

    if not parts:
        return pd.DataFrame(columns=ARCHIVE_COLUMNS)
    df = pd.concat(parts, ignore_index=True)
    if source:
        df = df[df['source'] == source].copy()
    return df.reset_index(drop=True)


def archive_live_for_site(
    site_id: str,
    archive_dir: str,
    *,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    issue_date: Optional[str] = None,
    forecast_days: int = 14,
) -> Dict[str, int]:
    """Snapshot live Multi-NWP weather + GloFAS / US hydrological prior for one site."""
    if lat is None or lon is None:
        coords = gauge_providers.get_coordinates(site_id) or {}
        lat = coords.get('lat')
        lon = coords.get('lon')
    if lat is None or lon is None:
        return {}
    tz = gauge_providers.resolve_timezone(lat, lon)
    counts: Dict[str, int] = {}
    all_rows = []

    try:
        wx = get_forecast.get_open_meteo_multimodel_forecast(
            float(lat), float(lon), days=forecast_days, timezone=tz,
        )
        if wx is not None and not wx.empty:
            r = normalize_snapshot_rows(site_id, 'multimodel_nwp', wx, issue_date=issue_date)
            if not r.empty:
                all_rows.append(r)
                counts['multimodel_nwp'] = len(r)
    except Exception as e:
        logger.warning("Archive Multi-NWP failed for %s: %s", site_id, e)

    try:
        glofas = get_glofas_prior.fetch_glofas_live(
            float(lat), float(lon), past_days=7, forecast_days=forecast_days,
        )
        if glofas is not None and not glofas.empty:
            r = normalize_snapshot_rows(site_id, 'glofas', glofas, issue_date=issue_date)
            if not r.empty:
                all_rows.append(r)
                counts['glofas'] = len(r)
    except Exception as e:
        logger.warning("Archive GloFAS failed for %s: %s", site_id, e)

    if gauge_providers.is_us_site(site_id, lat=lat, lon=lon):
        try:
            from data import get_nwm_prior
            nwm = get_nwm_prior.fetch_live_prior(site_id, tz=tz)
            if nwm is not None and not nwm.empty:
                r = normalize_snapshot_rows(site_id, 'nwm_rfc', nwm, issue_date=issue_date)
                if not r.empty:
                    all_rows.append(r)
                    counts['nwm_rfc'] = len(r)
        except Exception as e:
            logger.warning("Archive NWM/RFC failed for %s: %s", site_id, e)

    if all_rows:
        save_forecast_snapshot(pd.concat(all_rows, ignore_index=True), archive_dir, site_id)
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Archive daily operational forecasts (Phase C)')
    parser.add_argument('--archive-dir', default='forecast_archive')
    parser.add_argument('--site', action='append', default=[], help='Site ID(s) to archive')
    parser.add_argument('--all-registry', action='store_true',
                        help='Archive all registered sites from data/upstream_gauges.json')
    parser.add_argument('--forecast-days', type=int, default=14)
    args = parser.parse_args(argv)
    sites = list(args.site)
    if args.all_registry:
        from data import get_upstream
        for sid in sorted((get_upstream.load_registry() or {}).keys()):
            if sid not in sites:
                sites.append(sid)
    if not sites:
        parser.error('Provide at least one --site or pass --all-registry')
    for sid in sites:
        counts = archive_live_for_site(sid, args.archive_dir, forecast_days=args.forecast_days)
        logger.info("Archived %s: %s", sid, counts)
    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    raise SystemExit(main())
