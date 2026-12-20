"""
Global Hydrological Prior: Copernicus GloFAS v4 via Open-Meteo Flood API (Phase C).

Replaces the US-only, Jan-2023-truncated NOAA NWM v3 retrospective prior globally:
  - Endpoint: `https://flood-api.open-meteo.com/v1/flood` (zero auth, 0.05 deg global)
  - Historical reanalysis: continuous **1984–present** (no 2023 temporal cliff!)
  - Live operational forecast: **14–30+ day** global ensemble river discharge
    (`river_discharge`, `river_discharge_mean`, `river_discharge_p25`,
    `river_discharge_p75`, `river_discharge_max`)
  - Works identically in Chile/Patagonia, Europe, Canada, Australia, NZ, and USA.

Also exposes `fetch_global_prior(...)` which automatically selects:
  - US sites (`OPENFLOW_PRIOR_SOURCE=auto|nwm`): NWS RFC / NWM v3 when available,
    falling back seamlessly to GloFAS v4
  - Non-US sites (or `OPENFLOW_PRIOR_SOURCE=glofas`): GloFAS v4 directly,
    with causal gauge-overlap log-ratio bias alignment.
"""

import logging
import os
from typing import Optional

import numpy as np
import pandas as pd

from data import gauge_providers
from data.get_nwm_prior import M3S_TO_CFS
from data.utils import data_utils

logger = logging.getLogger(__name__)

GLOFAS_API_URL = "https://flood-api.open-meteo.com/v1/flood"
GLOFAS_CHUNK_DAYS = 365 * 5


def prior_source(override: Optional[str] = None) -> str:
    src = (override or os.getenv('OPENFLOW_PRIOR_SOURCE', 'auto')).strip().lower()
    return src if src in ('auto', 'glofas', 'nwm') else 'auto'


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=['Date', 'prior_flow', 'glofas_spread'])


def parse_glofas_response(payload: Optional[dict]) -> pd.DataFrame:
    """
    Parse an Open-Meteo Flood API (GloFAS v4) JSON payload into daily cfs:
    `DataFrame['Date', 'prior_flow', 'glofas_spread']`.
    """
    daily = (payload or {}).get('daily') or {}
    times = daily.get('time') or []
    if not times:
        return _empty()

    # Prefer ensemble mean when requested, else deterministic river_discharge
    q_arr = daily.get('river_discharge_mean') or daily.get('river_discharge')
    if not q_arr:
        return _empty()

    p25 = daily.get('river_discharge_p25')
    p75 = daily.get('river_discharge_p75')
    q_max = daily.get('river_discharge_max')

    rows = []
    for i, d in enumerate(times):
        if i >= len(q_arr) or q_arr[i] is None:
            continue
        try:
            q_m3s = float(q_arr[i])
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(q_m3s) and q_m3s >= 0.0):
            continue
        spread = 0.0
        if p25 is not None and p75 is not None and i < len(p25) and i < len(p75):
            if p25[i] is not None and p75[i] is not None:
                try:
                    spread = max(float(p75[i]) - float(p25[i]), 0.0) * M3S_TO_CFS
                except (TypeError, ValueError):
                    spread = 0.0
        elif q_max is not None and i < len(q_max) and q_max[i] is not None:
            try:
                spread = max(float(q_max[i]) - q_m3s, 0.0) * M3S_TO_CFS
            except (TypeError, ValueError):
                spread = 0.0
        rows.append((str(d)[:10], q_m3s * M3S_TO_CFS, spread))

    if not rows:
        return _empty()
    df = pd.DataFrame(rows, columns=['Date', 'prior_flow', 'glofas_spread'])
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']).drop_duplicates(subset=['Date'], keep='last')
    df = df.sort_values('Date').reset_index(drop=True)
    return df


def fetch_glofas_historical(
    lat: float,
    lon: float,
    start_date,
    end_date,
    *,
    ensemble: bool = False,
) -> pd.DataFrame:
    """
    Fetch continuous daily GloFAS v4 historical discharge (1984–present) in cfs.
    Splits multi-decade requests into 5-year chunks to keep payloads compact.
    """
    if os.getenv('OPENFLOW_DISABLE_PRIOR', '').strip() in ('1', 'true', 'True'):
        return _empty()
    start_dt = pd.to_datetime(start_date).to_pydatetime()
    end_dt = pd.to_datetime(end_date).to_pydatetime()
    # GloFAS v4 reanalysis starts 1984-01-01
    min_dt = pd.Timestamp('1984-01-01').to_pydatetime()
    if start_dt < min_dt:
        start_dt = min_dt
    if start_dt > end_dt:
        return _empty()

    daily_vars = (
        'river_discharge,river_discharge_mean,river_discharge_p25,river_discharge_p75'
        if ensemble else 'river_discharge'
    )
    parts = []
    for cs, ce in data_utils.date_chunks(start_dt, end_dt, GLOFAS_CHUNK_DAYS):
        params = {
            'latitude': round(float(lat), 5),
            'longitude': round(float(lon), 5),
            'daily': daily_vars,
            'start_date': cs.strftime('%Y-%m-%d'),
            'end_date': ce.strftime('%Y-%m-%d'),
            'ensemble': 'true' if ensemble else 'false',
        }
        resp = data_utils.request_with_retry(GLOFAS_API_URL, params=params, timeout=60)
        if resp is None:
            continue
        try:
            chunk_df = parse_glofas_response(resp.json())
        except ValueError:
            continue
        if not chunk_df.empty:
            parts.append(chunk_df)
    if not parts:
        return _empty()
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(subset=['Date'], keep='last').sort_values('Date').reset_index(drop=True)
    return out


def align_prior_to_gauge(
    prior_df: pd.DataFrame,
    observed_flow,
    *,
    ratio_clip: tuple = (0.2, 5.0),
) -> pd.DataFrame:
    """
    Causally bias-align a coarse gridded prior (GloFAS 0.05 deg cell) to the
    target river gauge's recent observed scale using median log-ratio over
    overlap days (strictly <= max observed date).
    """
    if prior_df is None or prior_df.empty or observed_flow is None:
        return prior_df
    from data import get_nwm_prior
    obs = get_nwm_prior._daily_gauge_flow(observed_flow)
    if obs.empty:
        return prior_df
    out = prior_df.copy()
    out['Date'] = pd.to_datetime(out['Date']).dt.normalize()
    s_prior = out.set_index('Date')['prior_flow']
    overlap = s_prior.index.intersection(obs.index)
    if len(overlap) == 0:
        return out
    p_ov = s_prior.loc[overlap].to_numpy(dtype=float)
    o_ov = obs.loc[overlap].to_numpy(dtype=float)
    valid = np.isfinite(p_ov) & np.isfinite(o_ov) & (p_ov > 0.1) & (o_ov > 0.1)
    if not valid.any():
        return out
    ratio = float(np.median(o_ov[valid] / p_ov[valid]))
    ratio = float(np.clip(ratio, ratio_clip[0], ratio_clip[1]))
    out['prior_flow'] = np.maximum(out['prior_flow'].to_numpy(dtype=float) * ratio, 0.0)
    if 'glofas_spread' in out.columns:
        out['glofas_spread'] = np.maximum(out['glofas_spread'].to_numpy(dtype=float) * ratio, 0.0)
    return out


def fetch_glofas_live(
    lat: float,
    lon: float,
    *,
    past_days: int = 14,
    forecast_days: int = 14,
    observed_flow=None,
) -> pd.DataFrame:
    """
    Fetch live GloFAS v4 recent analysis + 14-day global ensemble forecast
    and causally bias-align to `observed_flow` when provided.
    """
    if os.getenv('OPENFLOW_DISABLE_PRIOR', '').strip() in ('1', 'true', 'True'):
        return _empty()
    params = {
        'latitude': round(float(lat), 5),
        'longitude': round(float(lon), 5),
        'daily': 'river_discharge,river_discharge_mean,river_discharge_p25,river_discharge_p75,river_discharge_max',
        'past_days': int(max(past_days, 1)),
        'forecast_days': int(max(forecast_days, 1)),
        'ensemble': 'true',
    }
    resp = data_utils.request_with_retry(GLOFAS_API_URL, params=params, timeout=45)
    if resp is None:
        return _empty()
    try:
        df = parse_glofas_response(resp.json())
    except ValueError:
        return _empty()
    if df.empty:
        return df
    return align_prior_to_gauge(df, observed_flow)


def fetch_global_prior_live(
    site_id: str,
    lat: Optional[float],
    lon: Optional[float],
    *,
    nws_lid: Optional[str] = None,
    usgs_id: Optional[str] = None,
    tz: Optional[str] = None,
    observed_flow=None,
    forecast_days: int = 14,
    source_override: Optional[str] = None,
) -> pd.DataFrame:
    """
    Unified live hydrological prior adapter:
      - In USA (`source == 'auto'` or `'nwm'`): tries NWS RFC / NOAA NWM v3 first,
        then falls back to GloFAS v4.
      - Outside USA (e.g. Chile/Patagonia) or `source == 'glofas'`: queries GloFAS v4.
    Returns `DataFrame['Date', 'prior_flow']` (plus `'glofas_spread'` when from GloFAS).
    """
    src = prior_source(source_override)
    use_us = (src == 'nwm') or (src == 'auto' and gauge_providers.is_us_site(site_id, lat=lat, lon=lon))
    if use_us:
        from data import get_nwm_prior
        us_df = get_nwm_prior.fetch_live_prior(
            site_id,
            nws_lid=nws_lid,
            usgs_id=usgs_id,
            tz=tz or gauge_providers.resolve_timezone(lat, lon),
            observed_flow=observed_flow,
        )
        if us_df is not None and not us_df.empty:
            return us_df
        if src == 'nwm':
            return pd.DataFrame(columns=['Date', 'prior_flow'])
    if lat is None or lon is None:
        return pd.DataFrame(columns=['Date', 'prior_flow'])
    return fetch_glofas_live(
        float(lat), float(lon),
        past_days=14, forecast_days=forecast_days, observed_flow=observed_flow,
    )
