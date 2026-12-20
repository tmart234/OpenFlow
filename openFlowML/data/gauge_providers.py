"""
Pluggable global streamflow gauge provider registry (Phase C).

Removes the US-only `USGS:` / `DWR:` lock-in so OpenFlow can ingest and run
inference on rivers worldwide — starting with Chile / Patagonia (`DGA:` / `CL:`
and Caravan `CAMELS-CL`) alongside US gauges (`USGS:`, `DWR:`) and global
Caravan catchments (`CARAVAN:`).

Every provider exposes a uniform interface:
  - `fetch_daily(raw_id, start_date, end_date)` -> DataFrame['Date', 'Min Flow', 'Max Flow'] (cfs)
  - `fetch_hourly(raw_id, start_date, end_date)` -> DataFrame['time_utc', 'flow_cfs']
  - `get_coordinates(raw_id)` -> {'lat': float, 'lon': float} or None
  - `get_metadata(raw_id)` -> dict with optional name, area_km2, tz, country, basin_id

Also provides zero-network offline timezone resolution (`resolve_timezone`)
replacing hardcoded `'America/Denver'` across global basins.
"""

from abc import ABC, abstractmethod
import glob
import logging
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data.get_nwm_prior import M3S_TO_CFS
from data.utils import data_utils

logger = logging.getLogger(__name__)

CFS_TO_MM_DAY_PER_KM2 = 2.446575545

# Curated flagship Chilean Andes & Patagonia rivers (DGA codes + CAMELS-CL IDs).
# Coordinates, areas, and elevations are verified against DGA / CAMELS-CL public metadata.
CHILE_FLAGSHIP_STATIONS: Dict[str, dict] = {
    '10704002': {
        'site_id': 'DGA:10704002',
        'camels_cl_id': '10704002',
        'name': 'Rio Futaleufu ante Junta Malito',
        'region': 'Los Lagos / Patagonia',
        'country': 'CL',
        'lat': -43.1856,
        'lon': -71.8628,
        'area_km2': 4460.0,
        'elev_mean_m': 1120.0,
        'tz': 'America/Santiago',
        'basin_id': 'CL107',
    },
    '11536004': {
        'site_id': 'DGA:11536004',
        'camels_cl_id': '11536004',
        'name': 'Rio Baker en Angostura Chacabuco',
        'region': 'Aysen / Patagonia',
        'country': 'CL',
        'lat': -47.1258,
        'lon': -72.7358,
        'area_km2': 20930.0,
        'elev_mean_m': 1080.0,
        'tz': 'America/Santiago',
        'basin_id': 'CL115',
    },
    '05704002': {
        'site_id': 'DGA:05704002',
        'camels_cl_id': '05704002',
        'name': 'Rio Maipo en El Manzano',
        'region': 'Metropolitana / Central Andes',
        'country': 'CL',
        'lat': -33.5936,
        'lon': -70.3789,
        'area_km2': 4840.0,
        'elev_mean_m': 3120.0,
        'tz': 'America/Santiago',
        'basin_id': 'CL057',
    },
    '07321002': {
        'site_id': 'DGA:07321002',
        'camels_cl_id': '07321002',
        'name': 'Rio Maule en Armerillo',
        'region': 'Maule / Central-South Andes',
        'country': 'CL',
        'lat': -35.7022,
        'lon': -71.0803,
        'area_km2': 5465.0,
        'elev_mean_m': 1890.0,
        'tz': 'America/Santiago',
        'basin_id': 'CL073',
    },
    '08317001': {
        'site_id': 'DGA:08317001',
        'camels_cl_id': '08317001',
        'name': 'Rio Biobio en Rucalhue',
        'region': 'Biobio / South Andes',
        'country': 'CL',
        'lat': -37.7072,
        'lon': -71.9017,
        'area_km2': 7280.0,
        'elev_mean_m': 1210.0,
        'tz': 'America/Santiago',
        'basin_id': 'CL083',
    },
    '09437002': {
        'site_id': 'DGA:09437002',
        'camels_cl_id': '09437002',
        'name': 'Rio Trancura antes Rio Llafenco (Pucon)',
        'region': 'Araucania / Lake District',
        'country': 'CL',
        'lat': -39.3278,
        'lon': -71.5844,
        'area_km2': 1380.0,
        'elev_mean_m': 1040.0,
        'tz': 'America/Santiago',
        'basin_id': 'CL094',
    },
    '10414001': {
        'site_id': 'DGA:10414001',
        'camels_cl_id': '10414001',
        'name': 'Rio Petrohue en Desague Lago Todos Los Santos',
        'region': 'Los Lagos / Lake District',
        'country': 'CL',
        'lat': -41.1386,
        'lon': -72.4119,
        'area_km2': 2635.0,
        'elev_mean_m': 890.0,
        'tz': 'America/Santiago',
        'basin_id': 'CL104',
    },
    '08135002': {
        'site_id': 'DGA:08135002',
        'camels_cl_id': '08135002',
        'name': 'Rio Nuble en San Fabian',
        'region': 'Nuble / Central-South Andes',
        'country': 'CL',
        'lat': -36.5722,
        'lon': -71.5194,
        'area_km2': 1660.0,
        'elev_mean_m': 1640.0,
        'tz': 'America/Santiago',
        'basin_id': 'CL081',
    },
    '11310001': {
        'site_id': 'DGA:11310001',
        'camels_cl_id': '11310001',
        'name': 'Rio Simpson bajo Junta Coyhaique',
        'region': 'Aysen / Patagonia',
        'country': 'CL',
        'lat': -45.5572,
        'lon': -72.0994,
        'area_km2': 3680.0,
        'elev_mean_m': 820.0,
        'tz': 'America/Santiago',
        'basin_id': 'CL113',
    },
}

# Public DGA Chile / CR2 hydrometric REST endpoint (overridable via env for mirrors/tests).
DGA_DAILY_API_URL = (
    "https://snia.mop.gob.cl/dga/api/estaciones/{station_id}/caudal_diario"
)
DGA_HOURLY_API_URL = (
    "https://snia.mop.gob.cl/dga/api/estaciones/{station_id}/caudal_horario"
)
DWR_HOURLY_URL = (
    "https://dwr.state.co.us/Rest/GET/api/v2/telemetrystations/telemetrytimeserieshour/"
)

_TZ_FINDER = None
_TZ_FINDER_LOADED = False


def resolve_timezone(lat: Optional[float], lon: Optional[float],
                     default: str = 'America/Denver') -> str:
    """
    Offline IANA timezone lookup from `(lat, lon)`.

    Uses `timezonefinder` when installed; otherwise applies deterministic
    regional bounding boxes (Chile/Patagonia, US, Europe, UK, Australia, NZ,
    Japan) with an exact `Etc/GMT` solar-longitude fallback so international
    basins never silently default to `'America/Denver'`.
    """
    global _TZ_FINDER, _TZ_FINDER_LOADED
    if lat is None or lon is None:
        return default
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return default
    if not (np.isfinite(lat_f) and np.isfinite(lon_f)):
        return default

    if not _TZ_FINDER_LOADED:
        _TZ_FINDER_LOADED = True
        try:
            from timezonefinder import TimezoneFinder
            _TZ_FINDER = TimezoneFinder()
        except Exception:
            _TZ_FINDER = None
    if _TZ_FINDER is not None:
        try:
            tz = _TZ_FINDER.timezone_at(lat=lat_f, lng=lon_f)
            if tz:
                return str(tz)
        except Exception:
            pass

    # Deterministic offline regional boxes (zero network calls)
    # Chile (mainland & Patagonia)
    if -56.0 <= lat_f <= -17.5 and -76.5 <= lon_f <= -66.4:
        if lat_f < -49.0:
            return 'America/Punta_Arenas'
        return 'America/Santiago'
    # Argentina / Southern Cone east of Andes
    if -55.0 <= lat_f <= -22.0 and -66.4 < lon_f <= -53.5:
        return 'America/Argentina/Buenos_Aires'
    # Continental US + southern Canada
    if 24.0 <= lat_f <= 55.0 and -128.0 <= lon_f <= -66.0:
        if lon_f < -115.0:
            return 'America/Los_Angeles'
        if lon_f < -102.0:
            return 'America/Denver'
        if lon_f < -87.0:
            return 'America/Chicago'
        return 'America/New_York'
    # Alaska
    if 51.0 <= lat_f <= 72.0 and -170.0 <= lon_f <= -129.0:
        return 'America/Anchorage'
    # UK & Ireland
    if 49.5 <= lat_f <= 61.0 and -11.0 <= lon_f <= 2.0:
        return 'Europe/London'
    # Continental Western/Central Europe (Alps, LamaH-CE, Spain, France)
    if 35.5 <= lat_f <= 56.0 and -9.5 <= lon_f <= 20.0:
        return 'Europe/Zurich'
    # Australia (East)
    if -44.0 <= lat_f <= -10.0 and 138.0 <= lon_f <= 155.0:
        return 'Australia/Sydney'
    # New Zealand
    if -48.0 <= lat_f <= -34.0 and 165.0 <= lon_f <= 179.0:
        return 'Pacific/Auckland'
    # Japan
    if 30.0 <= lat_f <= 46.0 and 129.0 <= lon_f <= 146.0:
        return 'Asia/Tokyo'

    # Exact longitude-derived Etc/GMT fallback (POSIX sign is inverted: west = +)
    offset_h = int(np.clip(round(lon_f / 15.0), -12, 12))
    if offset_h == 0:
        return 'UTC'
    return f"Etc/GMT{-offset_h:+d}"


def split_site_id(site_id: str) -> Tuple[str, str]:
    """Split `'PREFIX:RAW_ID'` into `(prefix_upper, raw_id)`."""
    if ':' not in str(site_id):
        raise ValueError(f"Expected 'PREFIX:ID' site_id, got {site_id!r}")
    prefix, raw = str(site_id).split(':', 1)
    return prefix.strip().upper(), raw.strip()


def is_us_site(site_id: str, lat: Optional[float] = None, lon: Optional[float] = None) -> bool:
    """Return True if `site_id` belongs to a US hydrometric provider/region."""
    try:
        prefix, raw = split_site_id(site_id)
    except ValueError:
        prefix, raw = '', str(site_id)
    if prefix in ('USGS', 'DWR'):
        return True
    if prefix in ('DGA', 'CL'):
        return False
    if prefix == 'CARAVAN':
        low = raw.lower()
        if low.startswith('camels_') or low.startswith('hysets_'):
            # hysets includes Canada & US; check lat if available, else US-compatible
            if lat is not None and lon is not None:
                return 24.0 <= float(lat) <= 49.5 and -125.0 <= float(lon) <= -66.5
            return low.startswith('camels_')
        return False
    if lat is not None and lon is not None:
        return 24.0 <= float(lat) <= 49.5 and -125.0 <= float(lon) <= -66.5
    return False


def _empty_daily() -> pd.DataFrame:
    return pd.DataFrame(columns=['Date', 'Min Flow', 'Max Flow'])


def _empty_hourly() -> pd.DataFrame:
    return pd.DataFrame(columns=['time_utc', 'flow_cfs'])


class GaugeProvider(ABC):
    """Abstract base class for regional and global streamflow gauge adapters."""

    prefixes: Tuple[str, ...] = ()

    @abstractmethod
    def fetch_daily(self, raw_id: str, start_date, end_date) -> pd.DataFrame:
        """Return DataFrame['Date', 'Min Flow', 'Max Flow'] in cfs."""

    def fetch_hourly(self, raw_id: str, start_date, end_date) -> pd.DataFrame:
        """Return DataFrame['time_utc', 'flow_cfs'] (UTC hourly mean cfs), or empty."""
        return _empty_hourly()

    def get_coordinates(self, raw_id: str) -> Optional[Dict[str, float]]:
        return None

    def get_metadata(self, raw_id: str) -> Dict[str, object]:
        return {}


class USGSProvider(GaugeProvider):
    """US Geological Survey NWIS DV/IV adapter (daily mean + native hourly IV)."""

    prefixes = ('USGS',)

    def fetch_daily(self, raw_id: str, start_date, end_date) -> pd.DataFrame:
        from data import get_flow
        try:
            return get_flow.main(raw_id, start_date, end_date, prefer_dv=True)
        except TypeError:
            return get_flow.main(raw_id, start_date, end_date)

    def fetch_hourly(self, raw_id: str, start_date, end_date) -> pd.DataFrame:
        """Fetch USGS 15-min IV and aggregate cleanly onto UTC hourly timestamps."""
        from data import get_flow
        start_dt = pd.to_datetime(start_date).to_pydatetime()
        end_dt = pd.to_datetime(end_date).to_pydatetime()
        rows: List[Tuple[str, float]] = []
        for cs, ce in data_utils.date_chunks(start_dt, end_dt, get_flow.CHUNK_DAYS):
            params = {
                'sites': raw_id,
                'parameterCd': '00060',
                'startDT': cs.strftime('%Y-%m-%d'),
                'endDT': ce.strftime('%Y-%m-%d'),
                'siteStatus': 'all',
                'format': 'rdb',
            }
            resp = data_utils.request_with_retry(get_flow.USGS_IV_URL, params=params, timeout=60)
            if resp is None:
                continue
            rows.extend(parse_usgs_iv_rdb_hourly(resp.text))
        if not rows:
            return _empty_hourly()
        df = pd.DataFrame(rows, columns=['time_utc', 'flow_cfs'])
        df['time_utc'] = pd.to_datetime(df['time_utc'], utc=True, errors='coerce')
        df = df.dropna(subset=['time_utc', 'flow_cfs'])
        if df.empty:
            return _empty_hourly()
        df['time_utc'] = df['time_utc'].dt.floor('h')
        hourly = df.groupby('time_utc', as_index=False)['flow_cfs'].mean()
        return hourly.sort_values('time_utc').reset_index(drop=True)

    def get_coordinates(self, raw_id: str) -> Optional[Dict[str, float]]:
        from data.utils.get_coordinates import get_usgs_coordinates
        return get_usgs_coordinates(raw_id)


def parse_usgs_iv_rdb_hourly(text: str) -> List[Tuple[str, float]]:
    """
    Parse USGS IV RDB response preserving full timestamp + timezone offset
    (e.g. `2024-06-01 14:15` + `MDT`) into `(iso_utc_timestamp, flow_cfs)`.
    """
    tz_offsets = {
        'UTC': '+00:00', 'GMT': '+00:00',
        'EST': '-05:00', 'EDT': '-04:00',
        'CST': '-06:00', 'CDT': '-05:00',
        'MST': '-07:00', 'MDT': '-06:00',
        'PST': '-08:00', 'PDT': '-07:00',
        'AKST': '-09:00', 'AKDT': '-08:00',
    }
    out: List[Tuple[str, float]] = []
    for line in (text or '').splitlines():
        if not line.startswith('USGS\t'):
            continue
        cols = line.split('\t')
        if len(cols) < 5:
            continue
        ts_raw = cols[2].strip()
        tz_cd = cols[3].strip().upper()
        try:
            flow = float(cols[4])
        except ValueError:
            continue
        if not (np.isfinite(flow) and flow >= 0.0):
            continue
        off = tz_offsets.get(tz_cd, '+00:00')
        out.append((f"{ts_raw}{off}", flow))
    return out


class DWRProvider(GaugeProvider):
    """Colorado Division of Water Resources adapter (daily + telemetry hourly)."""

    prefixes = ('DWR',)

    def fetch_daily(self, raw_id: str, start_date, end_date) -> pd.DataFrame:
        from data import get_CODWR_flow
        return get_CODWR_flow.main(raw_id, start_date, end_date)

    def fetch_hourly(self, raw_id: str, start_date, end_date) -> pd.DataFrame:
        start_str = pd.to_datetime(start_date).strftime('%Y-%m-%d')
        end_str = pd.to_datetime(end_date).strftime('%Y-%m-%d')
        params = {
            'abbrev': raw_id,
            'parameter': 'DISCHRG',
            'startDate': start_str,
            'endDate': end_str,
            'format': 'json',
        }
        resp = data_utils.request_with_retry(DWR_HOURLY_URL, params=params, timeout=45)
        if resp is None:
            return _empty_hourly()
        try:
            items = resp.json().get('ResultList') or []
        except ValueError:
            return _empty_hourly()
        rows = []
        for it in items:
            t = it.get('measDateTime') or it.get('measDate')
            v = it.get('measValue')
            if t is None or v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv) and fv >= 0.0:
                rows.append((t, fv))
        if not rows:
            return _empty_hourly()
        df = pd.DataFrame(rows, columns=['time_utc', 'flow_cfs'])
        ts = pd.to_datetime(df['time_utc'], errors='coerce')
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize('America/Denver', ambiguous='NaT', nonexistent='shift_forward')
        df['time_utc'] = ts.dt.tz_convert('UTC').dt.floor('h')
        df = df.dropna(subset=['time_utc'])
        return df.groupby('time_utc', as_index=False)['flow_cfs'].mean().sort_values('time_utc').reset_index(drop=True)

    def get_coordinates(self, raw_id: str) -> Optional[Dict[str, float]]:
        from data.utils.get_coordinates import get_dwr_coordinates
        return get_dwr_coordinates(raw_id)


def _normalize_chile_code(raw_id: str) -> str:
    s = str(raw_id).strip()
    if s.lower().startswith('camelscl_'):
        s = s.split('_', 1)[1]
    return s.zfill(8) if s.isdigit() and len(s) < 8 else s


def parse_dga_daily_payload(payload, units: str = 'm3s') -> pd.DataFrame:
    """
    Parse a DGA Chile / CR2 daily streamflow JSON payload or list of records
    into OpenFlow's canonical `['Date', 'Min Flow', 'Max Flow']` (cfs).

    Supports both list-of-dicts (`[{'fecha': '2024-01-01', 'caudal': 120.5}, ...]`)
    and dict-wrapped responses (`{'data': [...]}`, `{'registros': [...]}`,
    `{'dates': [...], 'values': [...]}`).
    """
    if payload is None:
        return _empty_daily()
    mult = M3S_TO_CFS if str(units).lower() in ('m3s', 'm3/s', 'cms', 'cumecs') else 1.0
    rows: List[Tuple[str, float]] = []

    if isinstance(payload, dict) and 'dates' in payload and 'values' in payload:
        for d, v in zip(payload['dates'], payload['values']):
            if d is None or v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv) and fv >= 0.0:
                rows.append((str(d)[:10], fv * mult))
    else:
        records = payload
        if isinstance(payload, dict):
            records = (
                payload.get('data')
                or payload.get('registros')
                or payload.get('results')
                or payload.get('items')
                or []
            )
        if not isinstance(records, list):
            return _empty_daily()
        for rec in records:
            if not isinstance(rec, dict):
                continue
            d = rec.get('fecha') or rec.get('date') or rec.get('Date') or rec.get('timestamp')
            v = (
                rec.get('caudal')
                if rec.get('caudal') is not None
                else rec.get('caudal_m3s')
                if rec.get('caudal_m3s') is not None
                else rec.get('valor')
                if rec.get('valor') is not None
                else rec.get('value')
                if rec.get('value') is not None
                else rec.get('flow_m3s')
            )
            if d is None or v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv) and fv >= 0.0:
                rows.append((str(d)[:10], fv * mult))

    if not rows:
        return _empty_daily()
    df = pd.DataFrame(rows, columns=['Date', 'flow'])
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']).groupby('Date', as_index=False)['flow'].mean()
    df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')
    return pd.DataFrame({
        'Date': df['Date'],
        'Min Flow': df['flow'].astype(float),
        'Max Flow': df['flow'].astype(float),
    }).sort_values('Date').reset_index(drop=True)


def parse_dga_hourly_payload(payload, units: str = 'm3s',
                             local_tz: str = 'America/Santiago') -> pd.DataFrame:
    """Parse a DGA Chile hourly telemetry JSON payload into UTC hourly cfs."""
    if payload is None:
        return _empty_hourly()
    mult = M3S_TO_CFS if str(units).lower() in ('m3s', 'm3/s', 'cms', 'cumecs') else 1.0
    records = payload
    if isinstance(payload, dict):
        records = (
            payload.get('data')
            or payload.get('registros')
            or payload.get('results')
            or []
        )
    if not isinstance(records, list):
        return _empty_hourly()
    rows = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        t = rec.get('fecha_hora') or rec.get('timestamp') or rec.get('datetime') or rec.get('time')
        v = (
            rec.get('caudal')
            if rec.get('caudal') is not None
            else rec.get('valor')
            if rec.get('valor') is not None
            else rec.get('value')
        )
        if t is None or v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fv) and fv >= 0.0:
            rows.append((t, fv * mult))
    if not rows:
        return _empty_hourly()
    df = pd.DataFrame(rows, columns=['time_utc', 'flow_cfs'])
    ts = pd.to_datetime(df['time_utc'], errors='coerce')
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(local_tz, ambiguous='NaT', nonexistent='shift_forward')
    df['time_utc'] = ts.dt.tz_convert('UTC').dt.floor('h')
    df = df.dropna(subset=['time_utc'])
    return df.groupby('time_utc', as_index=False)['flow_cfs'].mean().sort_values('time_utc').reset_index(drop=True)


class DGAChileProvider(GaugeProvider):
    """
    Chile Direccion General de Aguas (DGA) & CAMELS-CL gauge provider.

    Checks in order:
      1. Local Caravan CAMELS-CL time series (`OPENFLOW_CARAVAN_DIR`) when present
         for multi-decade historical training (zero network calls)
      2. Live DGA REST API (`OPENFLOW_DGA_API_URL` or `DGA_DAILY_API_URL`) for
         recent/live Chilean river observations (converts m³/s -> cfs).
    """

    prefixes = ('DGA', 'CL')

    def _caravan_fallback(self, code: str, start_date, end_date) -> pd.DataFrame:
        caravan_dir = os.getenv('OPENFLOW_CARAVAN_DIR', '').strip()
        if not caravan_dir:
            return _empty_daily()
        cprov = CaravanProvider(caravan_dir=caravan_dir)
        for cand in (f"camelscl_{code}", f"camelscl_{code.lstrip('0')}"):
            df = cprov.fetch_daily(cand, start_date, end_date)
            if not df.empty:
                return df
        return _empty_daily()

    def fetch_daily(self, raw_id: str, start_date, end_date) -> pd.DataFrame:
        code = _normalize_chile_code(raw_id)
        parts = []
        hist = self._caravan_fallback(code, start_date, end_date)
        if not hist.empty:
            parts.append(hist)

        url_tmpl = os.getenv('OPENFLOW_DGA_API_URL', '').strip() or DGA_DAILY_API_URL
        params = {
            'fecha_inicio': pd.to_datetime(start_date).strftime('%Y-%m-%d'),
            'fecha_fin': pd.to_datetime(end_date).strftime('%Y-%m-%d'),
        }
        # Only hit live API if no full Caravan coverage or live endpoint explicitly enabled
        need_live = hist.empty or (
            pd.to_datetime(hist['Date']).max() < pd.to_datetime(end_date) - pd.Timedelta(days=2)
        )
        if need_live:
            resp = data_utils.request_with_retry(
                url_tmpl.format(station_id=code), params=params, timeout=30,
            )
            if resp is not None:
                try:
                    live_df = parse_dga_daily_payload(resp.json())
                    if not live_df.empty:
                        parts.append(live_df)
                except ValueError:
                    pass

        if not parts:
            return _empty_daily()
        combined = pd.concat(parts, ignore_index=True)
        combined = combined.drop_duplicates(subset=['Date'], keep='last')
        s_str = pd.to_datetime(start_date).strftime('%Y-%m-%d')
        e_str = pd.to_datetime(end_date).strftime('%Y-%m-%d')
        combined = combined[(combined['Date'] >= s_str) & (combined['Date'] <= e_str)]
        return combined.sort_values('Date').reset_index(drop=True)

    def fetch_hourly(self, raw_id: str, start_date, end_date) -> pd.DataFrame:
        code = _normalize_chile_code(raw_id)
        url_tmpl = os.getenv('OPENFLOW_DGA_HOURLY_API_URL', '').strip() or DGA_HOURLY_API_URL
        params = {
            'fecha_inicio': pd.to_datetime(start_date).strftime('%Y-%m-%d'),
            'fecha_fin': pd.to_datetime(end_date).strftime('%Y-%m-%d'),
        }
        resp = data_utils.request_with_retry(
            url_tmpl.format(station_id=code), params=params, timeout=30,
        )
        if resp is None:
            return _empty_hourly()
        try:
            return parse_dga_hourly_payload(resp.json())
        except ValueError:
            return _empty_hourly()

    def get_coordinates(self, raw_id: str) -> Optional[Dict[str, float]]:
        code = _normalize_chile_code(raw_id)
        meta = CHILE_FLAGSHIP_STATIONS.get(code)
        if meta:
            return {'lat': float(meta['lat']), 'lon': float(meta['lon'])}
        caravan_dir = os.getenv('OPENFLOW_CARAVAN_DIR', '').strip()
        if caravan_dir:
            return CaravanProvider(caravan_dir=caravan_dir).get_coordinates(f"camelscl_{code}")
        return None

    def get_metadata(self, raw_id: str) -> Dict[str, object]:
        code = _normalize_chile_code(raw_id)
        meta = CHILE_FLAGSHIP_STATIONS.get(code)
        if meta:
            return dict(meta)
        return {'site_id': f'DGA:{code}', 'country': 'CL', 'tz': 'America/Santiago'}


# ---------------------------------------------------------------------------
# Caravan Global Large-Sample Hydrology Provider (CAMELS-CL, CAMELS, GB, etc.)
# ---------------------------------------------------------------------------

def _split_caravan_id(raw_id: str) -> Tuple[str, str]:
    """Split `'camelscl_10704002'` -> `('camelscl', 'camelscl_10704002')`."""
    s = str(raw_id).strip()
    if '_' not in s:
        return 'camels', s
    sub = s.split('_', 1)[0].lower()
    return sub, s


class CaravanProvider(GaugeProvider):
    """
    Local Caravan dataset provider (Kratzert et al. 2023 + community extensions:
    `camelscl`, `camels`, `camelsgb`, `camelsaus`, `camelsbr`, `lamah`, `hysets`).

    Expected standard Caravan directory layout under `OPENFLOW_CARAVAN_DIR`:
      <caravan_dir>/
        attributes/<subdataset>/attributes_other_<subdataset>.csv
        attributes/<subdataset>/attributes_hydroatlas_<subdataset>.csv
        attributes/<subdataset>/attributes_caravan_<subdataset>.csv
        timeseries/csv/<subdataset>/<gauge_id>.csv   (or .parquet / netcdf/*.nc)
    """

    prefixes = ('CARAVAN',)

    def __init__(self, caravan_dir: Optional[str] = None):
        self._caravan_dir = caravan_dir
        self._other_attrs_cache: Dict[str, pd.DataFrame] = {}

    @property
    def root_dir(self) -> str:
        return (self._caravan_dir or os.getenv('OPENFLOW_CARAVAN_DIR', '')).strip()

    def _load_other_attrs(self, subdataset: str) -> pd.DataFrame:
        if subdataset in self._other_attrs_cache:
            return self._other_attrs_cache[subdataset]
        root = self.root_dir
        if not root:
            return pd.DataFrame()
        candidates = [
            os.path.join(root, 'attributes', subdataset, f'attributes_other_{subdataset}.csv'),
            os.path.join(root, 'attributes', f'attributes_other_{subdataset}.csv'),
        ]
        for path in candidates:
            if os.path.exists(path):
                df = pd.read_csv(path, dtype={'gauge_id': str})
                if 'gauge_id' in df.columns:
                    df = df.set_index('gauge_id')
                self._other_attrs_cache[subdataset] = df
                return df
        self._other_attrs_cache[subdataset] = pd.DataFrame()
        return self._other_attrs_cache[subdataset]

    def _find_timeseries_path(self, subdataset: str, gauge_id: str) -> Optional[str]:
        root = self.root_dir
        if not root:
            return None
        candidates = [
            os.path.join(root, 'timeseries', 'parquet', subdataset, f'{gauge_id}.parquet'),
            os.path.join(root, 'timeseries', 'csv', subdataset, f'{gauge_id}.csv'),
            os.path.join(root, 'timeseries', 'netcdf', subdataset, f'{gauge_id}.nc'),
            os.path.join(root, 'timeseries', subdataset, f'{gauge_id}.parquet'),
            os.path.join(root, 'timeseries', subdataset, f'{gauge_id}.csv'),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    def load_raw_timeseries(self, raw_id: str) -> pd.DataFrame:
        """Load the full Caravan daily DataFrame for `raw_id` (native Caravan columns)."""
        sub, gid = _split_caravan_id(raw_id)
        path = self._find_timeseries_path(sub, gid)
        if path is None:
            return pd.DataFrame()
        if path.endswith('.parquet'):
            df = pd.read_parquet(path)
        elif path.endswith('.csv'):
            df = pd.read_csv(path)
        elif path.endswith('.nc'):
            import xarray as xr
            with xr.open_dataset(path) as ds:
                df = ds.to_dataframe().reset_index()
        else:
            return pd.DataFrame()
        if 'date' in df.columns and 'Date' not in df.columns:
            df = df.rename(columns={'date': 'Date'})
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
        return df

    def get_metadata(self, raw_id: str) -> Dict[str, object]:
        sub, gid = _split_caravan_id(raw_id)
        other = self._load_other_attrs(sub)
        meta: Dict[str, object] = {
            'site_id': f'CARAVAN:{gid}',
            'subdataset': sub,
            'gauge_id': gid,
        }
        if not other.empty and gid in other.index:
            row = other.loc[gid]
            for src, dst in (
                ('gauge_lat', 'lat'), ('lat', 'lat'),
                ('gauge_lon', 'lon'), ('lon', 'lon'),
                ('area', 'area_km2'), ('area_km2', 'area_km2'),
                ('gauge_name', 'name'), ('country', 'country'),
            ):
                if src in row and pd.notna(row[src]):
                    val = row[src]
                    meta[dst] = float(val) if dst in ('lat', 'lon', 'area_km2') else str(val)
        elif sub == 'camelscl':
            code = _normalize_chile_code(gid.split('_', 1)[1])
            if code in CHILE_FLAGSHIP_STATIONS:
                meta.update(CHILE_FLAGSHIP_STATIONS[code])
                meta['site_id'] = f'CARAVAN:{gid}'
        if 'lat' in meta and 'lon' in meta:
            meta.setdefault('tz', resolve_timezone(meta['lat'], meta['lon']))
        return meta

    def get_coordinates(self, raw_id: str) -> Optional[Dict[str, float]]:
        meta = self.get_metadata(raw_id)
        if 'lat' in meta and 'lon' in meta:
            return {'lat': float(meta['lat']), 'lon': float(meta['lon'])}
        return None

    def fetch_daily(self, raw_id: str, start_date, end_date) -> pd.DataFrame:
        raw_df = self.load_raw_timeseries(raw_id)
        if raw_df.empty or 'streamflow' not in raw_df.columns:
            return _empty_daily()
        meta = self.get_metadata(raw_id)
        area_km2 = float(meta.get('area_km2') or 100.0)
        q_mm = pd.to_numeric(raw_df['streamflow'], errors='coerce')
        # Convert Caravan mm/day -> volumetric cfs (exact inverse of normalize_data.cfs_to_specific)
        q_cfs = q_mm * (area_km2 / CFS_TO_MM_DAY_PER_KM2)
        out = pd.DataFrame({
            'Date': raw_df['Date'],
            'Min Flow': q_cfs,
            'Max Flow': q_cfs,
        }).dropna(subset=['Min Flow'])
        out = out[out['Min Flow'] >= 0.0]
        s_ts = pd.to_datetime(start_date).normalize()
        e_ts = pd.to_datetime(end_date).normalize()
        out = out[(out['Date'] >= s_ts) & (out['Date'] <= e_ts)]
        out['Date'] = out['Date'].dt.strftime('%Y-%m-%d')
        return out.sort_values('Date').reset_index(drop=True)

    def build_openflow_station_frame(
        self, raw_id: str, start_date=None, end_date=None,
    ) -> pd.DataFrame:
        """
        Convert a single Caravan catchment directly into OpenFlow's canonical
        merged station DataFrame (flow + ERA5-Land weather + energy + soil moisture
        + SWE + physics-distilled hydro state) with ZERO external API calls.
        """
        from data import hydro_state
        raw_df = self.load_raw_timeseries(raw_id)
        if raw_df.empty or 'streamflow' not in raw_df.columns:
            return pd.DataFrame()
        meta = self.get_metadata(raw_id)
        area_km2 = float(meta.get('area_km2') or 100.0)
        site_id = f"CARAVAN:{_split_caravan_id(raw_id)[1]}"

        df = raw_df.copy()
        if start_date is not None:
            df = df[df['Date'] >= pd.to_datetime(start_date).normalize()]
        if end_date is not None:
            df = df[df['Date'] <= pd.to_datetime(end_date).normalize()]
        if df.empty:
            return pd.DataFrame()

        def _col(names: Sequence[str], default: float = np.nan) -> np.ndarray:
            for nm in names:
                if nm in df.columns:
                    return pd.to_numeric(df[nm], errors='coerce').to_numpy(dtype=float)
            return np.full(len(df), default, dtype=float)

        q_mm = _col(['streamflow'])
        q_cfs = np.where(np.isfinite(q_mm) & (q_mm >= 0.0), q_mm * (area_km2 / CFS_TO_MM_DAY_PER_KM2), np.nan)

        # Caravan temperatures are deg C -> OpenFlow GHCND convention uses tenths of deg C
        tmin_c = _col(['temperature_2m_min', 'tmin'])
        tmax_c = _col(['temperature_2m_max', 'tmax'])
        tmean_c = _col(['temperature_2m_mean', 'tmean'])
        if not np.isfinite(tmin_c).any() and np.isfinite(tmean_c).any():
            tmin_c = tmean_c - 4.0
        if not np.isfinite(tmax_c).any() and np.isfinite(tmean_c).any():
            tmax_c = tmean_c + 4.0

        precip = np.maximum(_col(['total_precipitation_sum', 'precipitation'], 0.0), 0.0)
        srad = _col(['surface_net_solar_radiation_mean', 'shortwave_radiation', 'srad'])
        pet = np.maximum(_col(['potential_evaporation_sum', 'pet']), 0.0)
        swe = np.maximum(_col(['snow_depth_water_equivalent_mean', 'swe'], 0.0), 0.0)
        sm_surf = _col(['volumetric_soil_water_layer_1', 'sm_surface'])
        sm_l2 = _col(['volumetric_soil_water_layer_2'])
        sm_l3 = _col(['volumetric_soil_water_layer_3'])
        sm_root = _col(['sm_rootzone'])
        if not np.isfinite(sm_root).any():
            if np.isfinite(sm_l2).any() and np.isfinite(sm_l3).any():
                sm_root = 0.25 * sm_l2 + 0.75 * sm_l3
            elif np.isfinite(sm_l2).any():
                sm_root = sm_l2
        sm_deep = _col(['volumetric_soil_water_layer_4', 'sm_deep'])
        soil_t = _col(['soil_temperature_level_1', 'soil_temp_surf'])
        lai_h = _col(['leaf_area_index_high_vegetation', 'lai_high'], np.nan)
        lai_l = _col(['leaf_area_index_low_vegetation', 'lai_low'], np.nan)

        # Partition basin precip into rain vs snow using daily mean temp
        t_mid = np.where(np.isfinite(tmean_c), tmean_c, 0.5 * (tmin_c + tmax_c))
        is_snow = np.isfinite(t_mid) & (t_mid <= 0.5)
        rain_tot = np.where(is_snow, 0.0, precip)
        snow_tot = np.where(is_snow, precip, 0.0)

        out = pd.DataFrame({
            'Date': pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d'),
            'site_id': site_id,
            'huc8': str(meta.get('basin_id') or meta.get('subdataset') or ''),
            'latitude': float(meta.get('lat', np.nan)) if meta.get('lat') is not None else np.nan,
            'longitude': float(meta.get('lon', np.nan)) if meta.get('lon') is not None else np.nan,
            'Min Flow': q_cfs,
            'Max Flow': q_cfs,
            'TMIN': tmin_c * 10.0,
            'TMAX': tmax_c * 10.0,
            'precipitation': precip,
            'SWE': swe,
            'rain_local': 0.5 * rain_tot,
            'rain_mid': 0.5 * rain_tot,
            'rain_far': 0.0,
            'snow_local': 0.5 * snow_tot,
            'snow_mid': 0.5 * snow_tot,
            'snow_far': 0.0,
            'basin_precip_observed': 1,
            'srad': np.where(np.isfinite(srad), srad, 0.0),
            'pet': np.where(np.isfinite(pet), pet, 0.0),
            'vpd': 0.0,
            'energy_observed': np.where(np.isfinite(srad) | np.isfinite(pet), 1, 0),
            'sm_surface': np.where(np.isfinite(sm_surf), sm_surf, 0.0),
            'sm_rootzone': np.where(np.isfinite(sm_root), sm_root, 0.0),
            'sm_deep': np.where(np.isfinite(sm_deep), sm_deep, 0.0),
            'soil_temp_surf': np.where(np.isfinite(soil_t), soil_t, np.where(np.isfinite(t_mid), t_mid, 5.0)),
            'soil_frozen_frac': np.where(np.isfinite(soil_t) & (soil_t <= 0.0), 1.0, 0.0),
            'hydro_sm_observed': np.where(np.isfinite(sm_root), 1, 0),
            'deep_soil_observed': np.where(np.isfinite(sm_deep), 1, 0),
            'swe_low': swe,
            'swe_mid': swe,
            'swe_high': swe,
            'delta_swe_mid': pd.Series(swe).diff().fillna(0.0).to_numpy(),
            'delta_swe_high': pd.Series(swe).diff().fillna(0.0).to_numpy(),
            'gridded_swe_observed': 1,
            'upstream_flow': 0.0,
            'upstream_observed': 0,
            'upstream_known_days': 0,
            'gw_storage_index': 0.0,
            'gw_observed': 0,
            'prior_flow': 0.0,
            'prior_observed': 0,
        })
        if np.isfinite(lai_h).any() or np.isfinite(lai_l).any():
            lai_tot = np.nan_to_num(lai_h, nan=0.0) + np.nan_to_num(lai_l, nan=0.0)
            out['lai'] = lai_tot

        out = out.dropna(subset=['Min Flow', 'Max Flow', 'TMIN', 'TMAX']).reset_index(drop=True)
        if out.empty:
            return out
        hs = hydro_state.compute_hydro_state(out, site_id=site_id)
        for col in hs.columns:
            out[col] = hs[col].to_numpy()
        pi = hydro_state.compute_physics_interactions(out, site_id=site_id)
        for col in pi.columns:
            out[col] = pi[col].to_numpy()
        return out

    def list_basins(self, subdatasets: Optional[Sequence[str]] = None) -> List[str]:
        """Discover available `CARAVAN:<gauge_id>` site IDs under `root_dir`."""
        root = self.root_dir
        if not root:
            return []
        subs = list(subdatasets) if subdatasets else sorted(
            d for d in (
                os.listdir(os.path.join(root, 'timeseries', 'csv'))
                if os.path.isdir(os.path.join(root, 'timeseries', 'csv'))
                else os.listdir(os.path.join(root, 'timeseries', 'parquet'))
                if os.path.isdir(os.path.join(root, 'timeseries', 'parquet'))
                else []
            )
            if not d.startswith('.')
        )
        found: List[str] = []
        for sub in subs:
            for kind, ext in (('parquet', '*.parquet'), ('csv', '*.csv'), ('netcdf', '*.nc')):
                d = os.path.join(root, 'timeseries', kind, sub)
                if not os.path.isdir(d):
                    continue
                for path in sorted(glob.glob(os.path.join(d, ext))):
                    gid = os.path.splitext(os.path.basename(path))[0]
                    sid = f"CARAVAN:{gid}"
                    if sid not in found:
                        found.append(sid)
        return sorted(set(found))


# ---------------------------------------------------------------------------
# Global Provider Registry
# ---------------------------------------------------------------------------

_REGISTRY: Dict[str, GaugeProvider] = {}


def register_provider(provider: GaugeProvider) -> None:
    for prefix in provider.prefixes:
        _REGISTRY[prefix.upper()] = provider


def _ensure_defaults() -> None:
    if not _REGISTRY:
        register_provider(USGSProvider())
        register_provider(DWRProvider())
        register_provider(DGAChileProvider())
        register_provider(CaravanProvider())


def get_provider(site_id: str) -> Optional[GaugeProvider]:
    _ensure_defaults()
    try:
        prefix, _ = split_site_id(site_id)
    except ValueError:
        return None
    return _REGISTRY.get(prefix)


def fetch_daily_flow(site_id: str, start_date, end_date) -> pd.DataFrame:
    """Fetch daily flow (cfs) for any supported global `site_id`."""
    prov = get_provider(site_id)
    if prov is None:
        logger.warning("No gauge provider registered for site_id=%s", site_id)
        return _empty_daily()
    _, raw_id = split_site_id(site_id)
    return prov.fetch_daily(raw_id, start_date, end_date)


def fetch_hourly_flow(site_id: str, start_date, end_date) -> pd.DataFrame:
    """Fetch UTC hourly flow (cfs) for any supported global `site_id`."""
    prov = get_provider(site_id)
    if prov is None:
        return _empty_hourly()
    _, raw_id = split_site_id(site_id)
    return prov.fetch_hourly(raw_id, start_date, end_date)


def get_coordinates(site_id: str) -> Optional[Dict[str, float]]:
    """Resolve `{'lat': ..., 'lon': ...}` for any registered provider."""
    prov = get_provider(site_id)
    if prov is None:
        return None
    _, raw_id = split_site_id(site_id)
    return prov.get_coordinates(raw_id)


def get_metadata(site_id: str) -> Dict[str, object]:
    """Return station metadata (country, area_km2, tz, name, basin_id)."""
    prov = get_provider(site_id)
    if prov is None:
        return {}
    _, raw_id = split_site_id(site_id)
    return prov.get_metadata(raw_id)
