"""
Physical / operational streamflow forecast priors: NWS RFC + NOAA NWM v3 (Phase 3).

On dam-regulated rivers (Dolores / McPhee, Conejos / Platoro, State Line /
Aspinall, Royal Gorge / Twin Lakes), human release schedules cannot be deduced
from weather alone. Meanwhile, NWS River Forecast Centers manually incorporate
scheduled releases into official RFC forecasts, and NOAA's National Water Model
(NWM v3) publishes 10-day medium-range blended ensemble forecasts for every
NHDPlus river reach in CONUS.

This module supplies one unified `prior_flow` (cfs) feature + `prior_observed`
indicator:
  - Live inference (`fetch_live_prior`):
      1. Official NWS RFC forecast at the gauge's `nws_lid` (when current)
      2. Extended / backed up by NOAA NWM v3 Operational Medium-Range Blend
         via NWPS Reach API (`https://api.water.noaa.gov/nwps/v1/reaches/{reachId}/streamflow?series=medium_range_blend`),
         keyed by the gauge's NWPS `reachId` (or NLDI `comid`) — zero auth!
      3. Bias-aligned onto the gauge's recent observed scale over overlap days
         (same splice principle as `ml_inference.splice_on_training_scale`).
  - Historical training (`fetch_historical_prior`):
      Reads daily-mean streamflow for the gauge's NWM `reachId` / `comid` from
      NOAA's public NWM v3.0 Retrospective Zarr store on AWS Open Data
      (`s3://noaa-nwm-retrospective-3-0-pds/CONUS/zarr/chrtout.zarr`) when
      `xarray` + `zarr` + `s3fs` are installed; degrades cleanly to empty
      (`prior_observed = 0`) when those optional packages are absent.

Set OPENFLOW_DISABLE_PRIOR=1 to disable for ablations.
"""

import logging
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from data import nwps
from data.utils import data_utils

logger = logging.getLogger(__name__)

NWPS_REACH_URL = "https://api.water.noaa.gov/nwps/v1/reaches/{reach_id}/streamflow"
NLDI_SITE_URL = "https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-{usgs_id}"
NWM_RETRO_ZARR = "s3://noaa-nwm-retrospective-3-0-pds/CONUS/zarr/chrtout.zarr"
NWM_RETRO_GW_ZARR = "s3://noaa-nwm-retrospective-3-0-pds/CONUS/zarr/gwout.zarr"
M3S_TO_CFS = 35.3146667

# Known NHDPlus COMID / NWM reachId cache for registered training and regional gauges.
KNOWN_REACH_IDS: Dict[str, int] = {
    # Core CO / NM stations
    'USGS:08276500': 17864594,   # Lower Taos Box
    'USGS:09070500': 1236065,    # Colorado River near Dotsero
    'USGS:09114500': 3252637,    # Gunnison River near Gunnison
    'USGS:09163500': 3176490,    # Colorado River near CO-UT State Line (Westwater)
    'USGS:09180000': 18369916,   # Dolores River near Cisco
    'USGS:06719505': 2885178,    # Clear Creek at Golden
    'DWR:ARKCANCO':  949105,     # Arkansas River at Canon City (Royal Gorge, CNCC2)
    'DWR:CONMOGCO':  17876227,   # Conejos River near Mogote
    # Phase 6/8 Colorado priority additions
    'DWR:CLAFTCCO':  2900705,    # Cache la Poudre River at Canyon Mouth (FTDC2)
    'USGS:06752000': 2900705,    # Cache la Poudre River at Canyon Mouth (USGS alias)
    'USGS:06751150': 2898187,    # North Fork Cache la Poudre below Halligan (NCHC2)
    'USGS:06752260': 2900003,    # Cache la Poudre River at Fort Collins (POUC2)
    'USGS:09260050': 3111399,    # Yampa River near Deerlodge Park (YDLC2)
    'USGS:09251000': 3109519,    # Yampa River near Maybell (MBLC2)
    'USGS:09260000': 18277857,   # Little Snake River near Lily (LILC2)
    'USGS:09361500': 17014841,   # Animas River at Durango (DRGC2)
    'USGS:09095500': 3179476,    # Colorado River near Cameo (CAMC2)
    'USGS:09304800': 1341442,    # White River below Meeker (WHIC2)
    # Phase 6/8 Green River corridor (WY -> UT -> CO -> UT)
    'USGS:09188500': 18345961,   # Green River at Warren Bridge near Daniel, WY (WBRW4)
    'USGS:09209400': 18355089,   # Green River near La Barge, WY (LABW4)
    'USGS:09217000': 10034178,   # Green River near Green River, WY (GRRW4)
    'USGS:09234500': 10040950,   # Green River near Greendale, UT (Flaming Gorge, GRZU1)
    'USGS:09261000': 1374334,    # Green River near Jensen, UT (Lodore / Split Mtn, JESU1)
    'USGS:09315000': 4931276,    # Green River at Green River, UT (Desolation/Gray, GRVU1)
    # Phase 6/8 Wyoming & Utah priority additions
    'USGS:09180500': 3379045,    # Colorado River near Cisco, UT (Moab / Fisher Towers, CLRU1)
    'USGS:09306500': 5308854,    # White River near Watson, UT (WATU1)
    'USGS:09379500': 1385518,    # San Juan River near Bluff / Mexican Hat, UT (BFFU1)
    'USGS:09406000': 10023916,   # Virgin River at Virgin, UT (VIRU1)
    'USGS:10109000': 664424,     # Logan River above State Dam near Logan, UT (LGNU1)
    'USGS:10128500': 10093110,   # Weber River near Oakley, UT (OAWU1)
    'USGS:13022500': 24432371,   # Snake River above Reservoir near Alpine, WY (ALPW4)
    'USGS:13018750': 24432645,   # Snake River below Flat Creek near Jackson, WY (JKSW4)
    'USGS:13011000': 23123437,   # Snake River near Moran, WY (JLKW4)
    'USGS:06620000': 15986337,   # North Platte River near Northgate, CO (NGTC2)
    'USGS:06625000': 15983787,   # Encampment River at Mouth near Encampment, WY (ECRW4)
    'USGS:06627000': 15985133,   # North Platte River at Saratoga, WY (SRAW4)
    'USGS:06630000': 15980585,   # North Platte River above Seminoe near Sinclair, WY (SINW4)
    'USGS:06228000': 12902364,   # Wind River at Riverton, WY (WDRW4)
    'USGS:06279500': 12802828,   # Bighorn River at Kane, WY (LVEW4)
}

_REACH_CACHE: Dict[str, Optional[int]] = dict(KNOWN_REACH_IDS)
_NWM_ZARR_CACHE: Dict[str, object] = {}


def _disabled() -> bool:
    return os.getenv('OPENFLOW_DISABLE_PRIOR', '').strip() in ('1', 'true', 'True')


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=['Date', 'prior_flow'])


def resolve_reach_id(site_id: str, nws_lid: Optional[str] = None,
                     usgs_id: Optional[str] = None) -> Optional[int]:
    """Resolve an OpenFlow site_id to its NWM reachId / NHDPlus COMID."""
    if site_id in _REACH_CACHE:
        return _REACH_CACHE[site_id]
    if nws_lid:
        meta = nwps.get_gauge(nws_lid) or {}
        rid = meta.get('reachId')
        if rid:
            try:
                _REACH_CACHE[site_id] = int(rid)
                return _REACH_CACHE[site_id]
            except (TypeError, ValueError):
                pass
    if not usgs_id and site_id.startswith('USGS:'):
        usgs_id = site_id.split(':', 1)[1]
    if usgs_id:
        resp = data_utils.request_with_retry(NLDI_SITE_URL.format(usgs_id=usgs_id), timeout=30)
        if resp is not None:
            try:
                feats = resp.json().get('features') or []
                comid = feats[0]['properties'].get('comid') if feats else None
                if comid:
                    _REACH_CACHE[site_id] = int(comid)
                    return _REACH_CACHE[site_id]
            except (ValueError, KeyError, IndexError, TypeError):
                pass
    _REACH_CACHE[site_id] = None
    return None


def parse_nwm_reach_series(payload: Optional[dict], series_key: str = 'mediumRangeBlend',
                           tz: str = 'America/Denver') -> pd.Series:
    """
    Parse one block (`mediumRangeBlend`, `shortRange`, `analysisAssimilation`)
    of an NWPS NWM reach JSON response into a daily-mean Series (cfs, Date index).
    """
    block = (payload or {}).get(series_key) or {}
    series = block.get('series') or block.get('mean') or {}
    points = series.get('data') or []
    if not points:
        return pd.Series(dtype=float)
    units = str(series.get('units') or '').lower()
    mult = M3S_TO_CFS if ('m3' in units or 'm³' in units or 'cms' in units) else 1.0
    rows = []
    for p in points:
        t, v = p.get('validTime'), p.get('flow')
        if not t or v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv < 0 or fv <= nwps.MISSING:
            continue
        rows.append((t, fv * mult))
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows, columns=['time', 'flow'])
    df['time'] = pd.to_datetime(df['time'], utc=True, errors='coerce')
    df = df.dropna(subset=['time'])
    if df.empty:
        return pd.Series(dtype=float)
    local = df.set_index('time')['flow'].tz_convert(tz)
    daily = local.groupby(local.index.date).mean()
    daily.index = pd.DatetimeIndex(daily.index, name='Date')
    return daily.sort_index()


def fetch_nwm_live_daily(reach_id: int, tz: str = 'America/Denver') -> pd.Series:
    """Fetch live NWM operational analysis + short-range + medium-range blend (daily cfs)."""
    resp = data_utils.request_with_retry(NWPS_REACH_URL.format(reach_id=int(reach_id)), timeout=30)
    parts = []
    if resp is not None:
        try:
            payload = resp.json()
            for key in ('analysisAssimilation', 'shortRange', 'mediumRange', 'mediumRangeBlend'):
                s = parse_nwm_reach_series(payload, series_key=key, tz=tz)
                if len(s):
                    parts.append(s)
        except ValueError:
            pass
    # Also try explicit medium_range_blend query if the combined payload omitted it.
    if not any(len(p) >= 5 for p in parts):
        r2 = data_utils.request_with_retry(
            NWPS_REACH_URL.format(reach_id=int(reach_id)),
            params={'series': 'medium_range_blend'}, timeout=30,
        )
        if r2 is not None:
            try:
                s2 = parse_nwm_reach_series(r2.json(), series_key='mediumRangeBlend', tz=tz)
                if len(s2):
                    parts.append(s2)
            except ValueError:
                pass
    if not parts:
        return pd.Series(dtype=float)
    combined = pd.concat(parts)
    return combined[~combined.index.duplicated(keep='last')].sort_index()


def _daily_gauge_flow(observed_flow) -> pd.Series:
    """Extract a daily-mean gauge flow Series (cfs, normalized Date index)."""
    if observed_flow is None:
        return pd.Series(dtype=float)
    if isinstance(observed_flow, pd.Series):
        s = pd.to_numeric(observed_flow, errors='coerce').dropna()
        if s.empty:
            return pd.Series(dtype=float)
        idx = pd.to_datetime(s.index, errors='coerce').normalize()
        return s.groupby(idx).mean().dropna().sort_index()
    if not isinstance(observed_flow, pd.DataFrame) or observed_flow.empty:
        return pd.Series(dtype=float)
    df = observed_flow.copy()
    dates = (pd.to_datetime(df['Date'], errors='coerce')
             if 'Date' in df.columns else pd.to_datetime(df.index, errors='coerce'))
    if 'Min Flow' in df.columns and 'Max Flow' in df.columns:
        lo = pd.to_numeric(df['Min Flow'], errors='coerce')
        hi = pd.to_numeric(df['Max Flow'], errors='coerce')
        val = 0.5 * (lo + hi)
        val = val.where(val.notna(), lo.where(lo.notna(), hi))
    elif 'flow_cfs' in df.columns:
        val = pd.to_numeric(df['flow_cfs'], errors='coerce')
    else:
        return pd.Series(dtype=float)
    out = pd.DataFrame({'Date': dates.dt.normalize(), 'flow': val}).dropna()
    if out.empty:
        return pd.Series(dtype=float)
    return out.groupby('Date')['flow'].mean().sort_index()


def fetch_live_prior(site_id: str, nws_lid: Optional[str] = None,
                     usgs_id: Optional[str] = None,
                     tz: str = 'America/Denver',
                     observed_flow: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Live daily physics/operator prior DataFrame[Date, prior_flow] in cfs:
    prefers official NWS RFC forecast where current (captures planned dam
    releases), supplemented/extended by NOAA NWM v3 medium-range blend.
    When RFC is unavailable and `observed_flow` is supplied, ratio-aligns
    the NWM-only series against overlapping gauge observations.
    """
    if _disabled():
        return _empty()
    rfc_daily = pd.Series(dtype=float)
    if nws_lid:
        try:
            payload = nwps.get_stageflow(nws_lid)
            fc = nwps.parse_series(payload, 'forecast').dropna(subset=['flow_cfs'])
            if not fc.empty:
                loc = fc.set_index('time')['flow_cfs'].tz_convert(tz)
                rfc_daily = loc.groupby(loc.index.date).mean()
                rfc_daily.index = pd.DatetimeIndex(rfc_daily.index, name='Date')
        except Exception as e:
            logger.debug("RFC live prior lookup skipped for %s: %s", nws_lid, e)

    nwm_daily = pd.Series(dtype=float)
    rid = resolve_reach_id(site_id, nws_lid=nws_lid, usgs_id=usgs_id)
    if rid is not None:
        try:
            nwm_daily = fetch_nwm_live_daily(rid, tz=tz)
        except Exception as e:
            logger.debug("NWM live prior lookup skipped for %s (%s): %s", site_id, rid, e)

    if rfc_daily.empty and nwm_daily.empty:
        return _empty()
    if rfc_daily.empty:
        out = nwm_daily
        obs_s = _daily_gauge_flow(observed_flow)
        if not obs_s.empty:
            both = pd.concat([obs_s, nwm_daily], axis=1, keys=['g', 'n']).dropna()
            both = both[(both['g'] > 0) & (both['n'] > 0)]
            if len(both):
                ratio = float(np.median(both['g'] / both['n']))
                if np.isfinite(ratio) and ratio > 0:
                    out = nwm_daily * ratio
    elif nwm_daily.empty:
        out = rfc_daily
    else:
        # Prefer RFC on days it covers; extend past RFC end with ratio-aligned NWM.
        both = pd.concat([rfc_daily, nwm_daily], axis=1, keys=['r', 'n']).dropna()
        both = both[(both['r'] > 0) & (both['n'] > 0)]
        ratio = float(np.median(both['r'] / both['n'])) if len(both) else 1.0
        tail = nwm_daily[nwm_daily.index > rfc_daily.index.max()] * ratio
        head = nwm_daily[nwm_daily.index < rfc_daily.index.min()] * ratio
        out = pd.concat([head, rfc_daily, tail]).sort_index()
        out = out[~out.index.duplicated(keep='last')]
    return pd.DataFrame({'Date': out.index, 'prior_flow': out.to_numpy(dtype=float)})


def _open_nwm_zarr(store_root: str):
    """Open and cache a public NOAA NWM v3.0 retrospective Zarr store on AWS S3."""
    if store_root in _NWM_ZARR_CACHE:
        return _NWM_ZARR_CACHE[store_root]
    import s3fs
    import xarray as xr
    import zarr  # noqa: F401
    fs = s3fs.S3FileSystem(anon=True)
    store = s3fs.S3Map(root=store_root, s3=fs, check=False)
    ds = xr.open_zarr(store, consolidated=True)
    _NWM_ZARR_CACHE[store_root] = ds
    return ds




def _nwm_prior_dir() -> Optional[str]:
    d = os.getenv('OPENFLOW_NWM_PRIOR_DIR', '').strip()
    if d:
        return d if os.path.isdir(d) else None
    default = os.path.expanduser('~/.cache/openflow_nwm_prior')
    return default if os.path.isdir(default) else None


def _load_preextracted_nwm(reach_id: int, start_date, end_date) -> Optional[pd.DataFrame]:
    ndir = _nwm_prior_dir()
    if not ndir:
        return None
    path = os.path.join(ndir, f"{int(reach_id)}.csv")
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, parse_dates=['Date'])
        if df.empty or 'Date' not in df.columns or 'prior_flow' not in df.columns:
            return None
        df['Date'] = pd.to_datetime(df['Date']).dt.normalize()
        start_ts = pd.Timestamp(start_date).normalize()
        end_ts = pd.Timestamp(end_date).normalize()
        sub = df[(df['Date'] >= start_ts) & (df['Date'] <= end_ts)].copy()
        if sub.empty:
            return _empty()
        sub['prior_flow'] = np.maximum(pd.to_numeric(sub['prior_flow'], errors='coerce'), 0.0)
        return sub[['Date', 'prior_flow']].dropna().sort_values('Date').reset_index(drop=True)
    except Exception:
        return None


def fetch_historical_prior(site_id: str, start_date, end_date,
                           nws_lid: Optional[str] = None,
                           usgs_id: Optional[str] = None) -> pd.DataFrame:
    """
    Fetch historical daily NWM v3.0 retrospective streamflow (cfs) for
    `site_id` from AWS Open Data Zarr (1979-2023) when `xarray` + `zarr` +
    `s3fs` are installed. Degrades cleanly to empty when unavailable.
    """
    if _disabled():
        logger.info("OPENFLOW_DISABLE_PRIOR set -- skipping NWM historical prior for %s", site_id)
        return _empty()
    rid = resolve_reach_id(site_id, nws_lid=nws_lid, usgs_id=usgs_id)
    if rid is None:
        return _empty()
    cached = _load_preextracted_nwm(rid, start_date, end_date)
    if cached is not None:
        return cached
    try:
        ds = _open_nwm_zarr('noaa-nwm-retrospective-3-0-pds/CONUS/zarr/chrtout.zarr')
    except ImportError:
        logger.info("NWM retrospective optional deps (xarray/zarr/s3fs) absent; skipping for %s", site_id)
        return _empty()
    except Exception as e:
        logger.warning("Failed opening NWM v3 chrtout.zarr: %s", e)
        return _empty()
    try:
        start_s = pd.Timestamp(start_date).strftime('%Y-%m-%d')
        end_s = pd.Timestamp(end_date).strftime('%Y-%m-%d')
        s = (ds['streamflow'].sel(feature_id=int(rid), time=slice(start_s, end_s))
             .resample(time='1D').mean().to_series().dropna())
        if s.empty:
            return _empty()
        df = pd.DataFrame({
            'Date': pd.DatetimeIndex(s.index).normalize(),
            'prior_flow': np.maximum(s.to_numpy(dtype=float) * M3S_TO_CFS, 0.0),
        })
        return df.sort_values('Date').reset_index(drop=True)
    except Exception as e:
        logger.warning("NWM v3 retrospective fetch failed for %s (reach %s): %s", site_id, rid, e)
        return _empty()


def fetch_historical_nwm_groundwater(site_id: str, start_date, end_date,
                                     nws_lid: Optional[str] = None,
                                     usgs_id: Optional[str] = None) -> pd.DataFrame:
    """
    Fetch historical daily NWM v3.0 retrospective groundwater bucket storage
    (`depth`, cm) and outflow (`outflow`, cfs) from `gwout.zarr` (1979-2023)
    when `xarray` + `zarr` + `s3fs` are installed. Degrades cleanly to empty.
    """
    empty = pd.DataFrame(columns=['Date', 'nwm_gw_depth', 'nwm_gw_outflow'])
    if _disabled():
        return empty
    try:
        ds = _open_nwm_zarr('noaa-nwm-retrospective-3-0-pds/CONUS/zarr/gwout.zarr')
    except Exception:
        return empty
    rid = resolve_reach_id(site_id, nws_lid=nws_lid, usgs_id=usgs_id)
    if rid is None:
        return empty
    try:
        start_s = pd.Timestamp(start_date).strftime('%Y-%m-%d')
        end_s = pd.Timestamp(end_date).strftime('%Y-%m-%d')
        sub = ds[['depth', 'outflow']].sel(feature_id=int(rid), time=slice(start_s, end_s))
        daily = sub.resample(time='1D').mean().to_dataframe().reset_index()
        if daily.empty:
            return empty
        out = pd.DataFrame({
            'Date': pd.DatetimeIndex(daily['time']).normalize(),
            'nwm_gw_depth': pd.to_numeric(daily['depth'], errors='coerce'),
            'nwm_gw_outflow': np.maximum(pd.to_numeric(daily['outflow'], errors='coerce') * M3S_TO_CFS, 0.0),
        }).dropna(subset=['nwm_gw_depth', 'nwm_gw_outflow'], how='all')
        return out.sort_values('Date').reset_index(drop=True)
    except Exception as e:
        logger.debug("NWM v3 gwout fetch skipped for %s (reach %s): %s", site_id, rid, e)
        return empty
