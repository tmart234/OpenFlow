"""
Static physical catchment attributes from USGS NLDI + EPA StreamCat (Phase 5).

Queries EPA's zero-auth StreamCat REST API (`https://api.epa.gov/StreamCat/streams/metrics`)
using each station's NHDPlus COMID / NWM reachId (resolved via `get_nwm_prior.resolve_reach_id`)
and persists a compact, checked-in `station_attributes.json` lookup table.

Shipping `station_attributes.json` inside model releases means:
  - ZERO runtime API calls during training or mobile inference
  - Unseen rivers (e.g. Clear Creek or newly added WY/NM/UT/ID/MT gauges) receive
    rich physical conditioning (watershed area, elevation, relief, climate normals,
    aridity/water balance, base-flow index, soil permeability/texture, bedrock depth,
    forest/shrub cover, wetness index, dam storage regulation, ungauged fraction)
    instead of an empty `station_idx = 0` vector
  - Exact watershed area (`area_km2`) supports optional specific discharge (`mm/day`)
    normalization across rivers spanning 3+ orders of magnitude in drainage area.

CLI usage:
    python openFlowML/data/build_station_attributes.py
    python openFlowML/data/build_station_attributes.py --site-ids .github/site_ids_regional.txt
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

# Support both `from data import build_station_attributes` and direct script execution.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(_HERE)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from data import basin_zones, get_nwm_prior, get_upstream
from data.utils import data_utils

logger = logging.getLogger(__name__)

ATTRIBUTES_PATH = os.path.join(_HERE, 'station_attributes.json')
STREAMCAT_METRICS_URL = "https://api.epa.gov/StreamCat/streams/metrics"
STREAMCAT_BATCH_SIZE = 40

# StreamCat metric names requested from the API (`aoi=cat,ws`, `showareasqkm=true`).
STREAMCAT_METRIC_NAMES = (
    'elev',
    'precip9120',
    'precip8110',
    'tmean9120',
    'tmean8110',
    'precip_minus_evt',
    'runoff',
    'bfi',
    'perm',
    'clay',
    'sand',
    'rckdep',
    'wtdep',
    'om',
    'pctconif2019',
    'pctdecid2019',
    'pctmxfst2019',
    'pctshrb2019',
    'pctgrs2019',
    'pctbl2019',
    'pctwdwet2019',
    'pcthbwet2019',
    'pctow2019',
    'pctice2019',
    'pctimp2019',
    'wetindex',
    'damdens',
    'damnidstor',
    'canaldens',
)

# Optional lithology / hydraulic conductivity metrics fetched when available
# from live EPA StreamCat API (stored under rec['geology'] when present).
STREAMCAT_GEOLOGY_METRICS = (
    'hydrlcond',
    'kffact',
    'pctcarbresid',
    'pctsilicic',
    'pctextruvol',
    'pctglactilclay',
    'pctglactilloam',
    'pctglactilcrs',
    'pctglaclakecrs',
)

# Fixed-order 28-feature static attribute vector fed to `static_input`.
# Original 18 Phase 5 features are preserved first, followed by 10 Phase 7
# hydrogeology, soil-hydraulics, storage, land-cover, and diversion metrics.
STATIC_FEATURE_NAMES: List[str] = [
    'log_area_km2',
    'elev_mean_m',
    'elev_cat_m',
    'elev_relief_m',
    'precip_mean_mm',
    'tmean_c',
    'water_balance',
    'runoff_mean_mm',
    'bfi_pct',
    'soil_perm',
    'clay_pct',
    'sand_pct',
    'rock_depth_cm',
    'forest_pct',
    'shrub_pct',
    'wetness_index',
    'log_dam_storage',
    'ungauged_frac',
    # Phase 7 hydrogeology, soil hydraulics, storage & human diversion metrics
    'water_table_depth_cm',
    'soil_organic_matter_pct',
    'soil_porosity',
    'soil_awc',
    'bare_rock_pct',
    'grassland_pct',
    'wetland_water_pct',
    'glacier_ice_pct',
    'impervious_pct',
    'canal_density',
]

# Default loam soil hydraulic parameters (m^3/m^3) when station soil texture is unavailable.
DEFAULT_SOIL_HYDRAULICS: Dict[str, float] = {
    'theta_wp': 0.10,
    'theta_fc': 0.27,
    'theta_sat': 0.44,
    'awc': 0.17,
}


def _safe_float(val, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if np.isfinite(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def compute_soil_hydraulics(sand_pct: float, clay_pct: float, om_pct: float = 1.0) -> Dict[str, float]:
    """
    Saxton & Rawls (2006) soil water characteristic pedotransfer equations.

    Converts watershed STATSGO soil texture (`sand_pct`, `clay_pct`, `om_pct`)
    into volumetric water contents (m^3/m^3):
      - `theta_wp`  : permanent wilting point (-1500 kPa)
      - `theta_fc`  : field capacity (-33 kPa)
      - `theta_sat` : total porosity / saturation (0 kPa)
      - `awc`       : plant-available water capacity (`theta_fc - theta_wp`)
    """
    s = float(np.clip(_safe_float(sand_pct, 45.0), 1.0, 95.0)) / 100.0
    c = float(np.clip(_safe_float(clay_pct, 18.0), 1.0, 75.0)) / 100.0
    om = float(np.clip(_safe_float(om_pct, 1.0), 0.1, 8.0))

    # Wilting point (-1500 kPa)
    t1500t = (-0.024 * s + 0.487 * c + 0.006 * om
              + 0.005 * (s * om) - 0.013 * (c * om) + 0.068 * (s * c) + 0.031)
    theta_wp = float(np.clip(t1500t + (0.14 * t1500t - 0.02), 0.03, 0.35))

    # Field capacity (-33 kPa)
    t33t = (-0.251 * s + 0.195 * c + 0.011 * om
            + 0.006 * (s * om) - 0.027 * (c * om) + 0.452 * (s * c) + 0.299)
    theta_fc = float(np.clip(t33t + (1.283 * t33t ** 2 - 0.374 * t33t - 0.015),
                             theta_wp + 0.04, 0.50))

    # Saturation - field capacity (0 to -33 kPa)
    ts33t = (0.278 * s + 0.034 * c + 0.022 * om
             - 0.018 * (s * om) - 0.027 * (c * om) - 0.584 * (s * c) + 0.078)
    ts33 = max(ts33t + (0.636 * ts33t - 0.107), 0.04)
    theta_sat = float(np.clip(theta_fc + ts33 - 0.097 * s + 0.043,
                              theta_fc + 0.04, 0.62))
    awc = max(theta_fc - theta_wp, 0.03)
    return {
        'theta_wp': round(theta_wp, 4),
        'theta_fc': round(theta_fc, 4),
        'theta_sat': round(theta_sat, 4),
        'awc': round(awc, 4),
    }


def station_soil_hydraulics(site_id: str, attrs: Optional[dict]) -> Dict[str, float]:
    """Return soil hydraulic params {theta_wp, theta_fc, theta_sat, awc} for `site_id`."""
    entry = (attrs or {}).get(site_id)
    if isinstance(entry, dict):
        sh = entry.get('soil_hydraulics')
        if isinstance(sh, dict) and all(k in sh for k in ('theta_wp', 'theta_fc', 'theta_sat')):
            return {
                'theta_wp': _safe_float(sh['theta_wp'], DEFAULT_SOIL_HYDRAULICS['theta_wp']),
                'theta_fc': _safe_float(sh['theta_fc'], DEFAULT_SOIL_HYDRAULICS['theta_fc']),
                'theta_sat': _safe_float(sh['theta_sat'], DEFAULT_SOIL_HYDRAULICS['theta_sat']),
                'awc': _safe_float(sh.get('awc'), DEFAULT_SOIL_HYDRAULICS['awc']),
            }
        feats = entry.get('features')
        if isinstance(feats, dict) and ('sand_pct' in feats or 'clay_pct' in feats):
            return compute_soil_hydraulics(
                feats.get('sand_pct', 45.0),
                feats.get('clay_pct', 18.0),
                feats.get('soil_organic_matter_pct', 1.0),
            )
    return dict(DEFAULT_SOIL_HYDRAULICS)


def effective_saturation(theta, theta_wp: float = 0.10, theta_sat: float = 0.44):
    """
    Texture-normalized effective soil saturation S_e in [0, 1]:
        S_e = clip((theta - theta_wp) / (theta_sat - theta_wp), 0, 1).
    Makes soil moisture physically comparable across sandy granite vs claystone basins.
    """
    denom = max(float(theta_sat) - float(theta_wp), 0.05)
    arr = np.asarray(theta, dtype='float64')
    res = np.clip((arr - float(theta_wp)) / denom, 0.0, 1.0)
    return float(res) if np.ndim(theta) == 0 else res


def saturation_deficit_mm(theta, theta_sat: float = 0.44, depth_mm: float = 1000.0):
    """
    Available storage deficit in the top `depth_mm` soil profile (mm):
        D_sat = max(theta_sat - theta, 0) * depth_mm.
    """
    arr = np.asarray(theta, dtype='float64')
    res = np.maximum(float(theta_sat) - arr, 0.0) * float(depth_mm)
    return float(res) if np.ndim(theta) == 0 else res


def fetch_streamcat_metrics(comids: Sequence[int], timeout: int = 45,
                            include_geology: bool = True) -> Dict[int, dict]:
    """
    Batch-query EPA StreamCat watershed metrics for a sequence of NHDPlus COMIDs.
    Returns {comid: raw_item_dict}. Zero auth required.
    """
    unique = sorted({int(c) for c in comids if c is not None and int(c) > 0})
    out: Dict[int, dict] = {}
    if not unique:
        return out
    metric_names = (STREAMCAT_METRIC_NAMES + STREAMCAT_GEOLOGY_METRICS
                    if include_geology else STREAMCAT_METRIC_NAMES)
    metric_param = ','.join(metric_names)
    for i in range(0, len(unique), STREAMCAT_BATCH_SIZE):
        chunk = unique[i:i + STREAMCAT_BATCH_SIZE]
        params = {
            'comid': ','.join(str(c) for c in chunk),
            'aoi': 'cat,ws',
            'showareasqkm': 'true',
            'name': metric_param,
        }
        resp = data_utils.request_with_retry(STREAMCAT_METRICS_URL, params=params, timeout=timeout)
        if resp is None:
            logger.warning("EPA StreamCat request failed for batch of %d COMIDs", len(chunk))
            continue
        try:
            payload = resp.json()
        except ValueError:
            logger.warning("EPA StreamCat returned invalid JSON for batch of %d COMIDs", len(chunk))
            continue
        items = payload.get('items') if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict) or item.get('comid') is None:
                continue
            try:
                cid = int(item['comid'])
            except (TypeError, ValueError):
                continue
            # Normalize keys to lowercase for resilient parsing across API revisions.
            out[cid] = {str(k).lower(): v for k, v in item.items()}
    return out


def load_streamcat_parquet(parquet_path: str, comids: Sequence[int]) -> Dict[int, dict]:
    """
    Read EPA StreamCat metrics for `comids` from a local StreamCat Parquet mirror
    (e.g. Fire-to-Faucet `site_watershed_attrs.parquet`). Returns {comid: row_dict}.
    """
    import pandas as pd
    unique = {int(c) for c in comids if c is not None and int(c) > 0}
    if not unique or not parquet_path or not os.path.exists(parquet_path):
        return {}
    df = pd.read_parquet(parquet_path)
    if 'comid' not in df.columns:
        return {}
    df = df.dropna(subset=['comid']).copy()
    df['_cid'] = df['comid'].astype(int)
    sub = df[df['_cid'].isin(unique)].drop_duplicates('_cid')
    out: Dict[int, dict] = {}
    for _, r in sub.iterrows():
        cid = int(r['_cid'])
        out[cid] = {str(k).lower(): v for k, v in r.items() if k != '_cid'}
    return out


def compute_ungauged_frac(site_id: str, zones: Optional[dict] = None,
                          registry: Optional[dict] = None) -> float:
    """
    Fraction of contributing area NOT upstream of registered upstream gauges.
    Reads `basin_zones.json` when available; defaults to 1.0 when a station has
    no registered upstream gauges, or 0.5 when upstream gauges exist without a
    delineated ungauged polygon.
    """
    z_entry = (zones or {}).get(site_id)
    if isinstance(z_entry, dict):
        total = _safe_float(z_entry.get('contributing_area_km2'), 0.0)
        ungauged = z_entry.get('ungauged')
        if total > 0.0 and isinstance(ungauged, dict) and ungauged.get('area_km2') is not None:
            return float(np.clip(_safe_float(ungauged.get('area_km2'), total) / total, 0.0, 1.0))
    reg_entry = (registry or {}).get(site_id)
    if isinstance(reg_entry, dict) and reg_entry.get('upstream'):
        return 0.5
    return 1.0


def extract_station_record(site_id: str, comid: int, sc_row: dict, *,
                           ungauged_frac: float = 1.0,
                           area_override_km2: Optional[float] = None,
                           huc8: Optional[str] = None,
                           name: Optional[str] = None,
                           existing_record: Optional[dict] = None) -> dict:
    """Parse one StreamCat row into OpenFlow's canonical station attribute record."""
    row = {str(k).lower(): v for k, v in (sc_row or {}).items()}
    prev_feats = (existing_record or {}).get('features') or {}
    area_km2 = _safe_float(row.get('wsareasqkm'), 0.0)
    if area_km2 <= 0.0 and area_override_km2:
        area_km2 = max(float(area_override_km2), 0.0)
    if area_km2 <= 0.0 and existing_record:
        area_km2 = max(_safe_float(existing_record.get('area_km2'), 0.0), 0.0)
    elev_ws = _safe_float(row.get('elevws'), _safe_float(prev_feats.get('elev_mean_m'), 0.0))
    elev_cat = _safe_float(row.get('elevcat'), _safe_float(prev_feats.get('elev_cat_m'), elev_ws))
    elev_relief = max(elev_ws - elev_cat, 0.0)
    precip = _safe_float(row.get('precip9120ws'), np.nan)
    if not np.isfinite(precip) or precip <= 0.0:
        precip = _safe_float(row.get('precip8110ws'), _safe_float(prev_feats.get('precip_mean_mm'), 0.0))
    tmean = _safe_float(row.get('tmean9120ws'), np.nan)
    if not np.isfinite(tmean):
        tmean = _safe_float(row.get('tmean8110ws'), _safe_float(prev_feats.get('tmean_c'), 0.0))
    forest = (
        _safe_float(row.get('pctconif2019ws'), 0.0)
        + _safe_float(row.get('pctdecid2019ws'), 0.0)
        + _safe_float(row.get('pctmxfst2019ws'), 0.0)
    )
    if forest <= 0.0 and 'pctconif2019ws' not in row and 'forest_pct' in prev_feats:
        forest = _safe_float(prev_feats.get('forest_pct'), 0.0)
    dam_stor = max(_safe_float(row.get('damnidstorws'), 0.0), 0.0)
    dam_dens = max(_safe_float(row.get('damdensws'), 0.0), 0.0)
    runoff_mm = _safe_float(row.get('runoffws'), _safe_float(prev_feats.get('runoff_mean_mm'), 0.0))
    # Water balance: StreamCat precip_minus_evtws when present, else preserve existing or runoff ratio proxy.
    wb_raw = _safe_float(row.get('precip_minus_evtws'), np.nan)
    if not np.isfinite(wb_raw):
        if 'water_balance' in prev_feats:
            wb_raw = _safe_float(prev_feats.get('water_balance'), 0.0)
        else:
            # Estimate annual surplus/deficit from PRISM P - Turc PET approximation (mm/yr -> monthly scale ~ /12)
            pet_approx = max(300.0 + 25.0 * max(tmean, -5.0) + 0.05 * max(tmean, 0.0) ** 3, 200.0)
            wb_raw = (precip - pet_approx) / 12.0
    wet_idx = _safe_float(row.get('wetindexws'), _safe_float(prev_feats.get('wetness_index'), 600.0))
    clay_pct = _safe_float(row.get('clayws'), _safe_float(prev_feats.get('clay_pct'), 15.0))
    sand_pct = _safe_float(row.get('sandws'), _safe_float(prev_feats.get('sand_pct'), 45.0))
    om_pct = _safe_float(row.get('omws'), 1.0)
    soil_hyd = compute_soil_hydraulics(sand_pct, clay_pct, om_pct)

    wetland_water = (
        _safe_float(row.get('pctwdwet2019ws'), 0.0)
        + _safe_float(row.get('pcthbwet2019ws'), 0.0)
        + _safe_float(row.get('pctow2019ws'), 0.0)
    )

    features = {
        'log_area_km2': round(float(np.log1p(max(area_km2, 0.0))), 6),
        'elev_mean_m': round(elev_ws, 3),
        'elev_cat_m': round(elev_cat, 3),
        'elev_relief_m': round(elev_relief, 3),
        'precip_mean_mm': round(precip, 3),
        'tmean_c': round(tmean, 4),
        'water_balance': round(wb_raw, 4),
        'runoff_mean_mm': round(runoff_mm, 3),
        'bfi_pct': round(_safe_float(row.get('bfiws'), _safe_float(prev_feats.get('bfi_pct'), 60.0)), 3),
        'soil_perm': round(_safe_float(row.get('permws'), _safe_float(prev_feats.get('soil_perm'), 5.0)), 4),
        'clay_pct': round(clay_pct, 3),
        'sand_pct': round(sand_pct, 3),
        'rock_depth_cm': round(_safe_float(row.get('rckdepws'), _safe_float(prev_feats.get('rock_depth_cm'), 100.0)), 3),
        'forest_pct': round(float(np.clip(forest, 0.0, 100.0)), 3),
        'shrub_pct': round(float(np.clip(_safe_float(row.get('pctshrb2019ws'), _safe_float(prev_feats.get('shrub_pct'), 0.0)), 0.0, 100.0)), 3),
        'wetness_index': round(wet_idx, 3),
        'log_dam_storage': round(float(np.log1p(dam_stor)), 6),
        'ungauged_frac': round(float(np.clip(ungauged_frac, 0.0, 1.0)), 4),
        # Phase 7 additions
        'water_table_depth_cm': round(_safe_float(row.get('wtdepws'), 175.0), 3),
        'soil_organic_matter_pct': round(max(om_pct, 0.0), 4),
        'soil_porosity': soil_hyd['theta_sat'],
        'soil_awc': soil_hyd['awc'],
        'bare_rock_pct': round(float(np.clip(_safe_float(row.get('pctbl2019ws'), 0.0), 0.0, 100.0)), 3),
        'grassland_pct': round(float(np.clip(_safe_float(row.get('pctgrs2019ws'), 0.0), 0.0, 100.0)), 3),
        'wetland_water_pct': round(float(np.clip(wetland_water, 0.0, 100.0)), 3),
        'glacier_ice_pct': round(float(np.clip(_safe_float(row.get('pctice2019ws'), 0.0), 0.0, 100.0)), 3),
        'impervious_pct': round(float(np.clip(_safe_float(row.get('pctimp2019ws'), 0.0), 0.0, 100.0)), 3),
        'canal_density': round(max(_safe_float(row.get('canaldensws'), 0.0), 0.0), 5),
    }

    geology = {}
    if any(f'{m}ws' in row for m in STREAMCAT_GEOLOGY_METRICS):
        glacial_till = (
            _safe_float(row.get('pctglactilclayws'), 0.0)
            + _safe_float(row.get('pctglactilloamws'), 0.0)
            + _safe_float(row.get('pctglactilcrsws'), 0.0)
            + _safe_float(row.get('pctglaclakecrsws'), 0.0)
        )
        geology = {
            'bedrock_hydrl_cond': round(_safe_float(row.get('hydrlcondws'), 0.0), 4),
            'soil_erodibility_kf': round(_safe_float(row.get('kffactws'), 0.0), 4),
            'carbonate_karst_pct': round(_safe_float(row.get('pctcarbresidws'), 0.0), 3),
            'silicic_crystalline_pct': round(_safe_float(row.get('pctsilicicws'), 0.0), 3),
            'volcanic_pct': round(_safe_float(row.get('pctextruvolws'), 0.0), 3),
            'glacial_till_pct': round(glacial_till, 3),
        }

    rec = {
        'site_id': site_id,
        'comid': int(comid),
        'area_km2': round(area_km2, 3),
        'dam_density': round(dam_dens, 6),
        'dam_storage_m3_per_km2': round(dam_stor, 3),
        'regulated': bool(dam_stor >= 10000.0),
        'soil_hydraulics': soil_hyd,
        'features': features,
        'source': 'EPA StreamCat (NHDPlusV2)',
        'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d'),
    }
    if geology:
        rec['geology'] = geology
    if huc8:
        rec['huc8'] = str(huc8)
    elif existing_record and existing_record.get('huc8'):
        rec['huc8'] = str(existing_record['huc8'])
    if name:
        rec['name'] = str(name)
    elif existing_record and existing_record.get('name'):
        rec['name'] = str(existing_record['name'])
    return rec


def build_for_sites(site_ids: Iterable[str], *,
                    registry: Optional[dict] = None,
                    zones: Optional[dict] = None,
                    existing: Optional[dict] = None,
                    force: bool = False,
                    comid_overrides: Optional[Dict[str, int]] = None,
                    area_overrides: Optional[Dict[str, float]] = None,
                    huc8_map: Optional[Dict[str, str]] = None,
                    name_map: Optional[Dict[str, str]] = None,
                    streamcat_parquet: Optional[str] = None) -> dict:
    """
    Build or update the station attributes catalog for `site_ids`.
    Preserves existing entries unless `force=True` or a site is missing.
    """
    registry = registry if registry is not None else get_upstream.load_registry()
    if zones is None and os.path.exists(basin_zones.ZONES_PATH):
        with open(basin_zones.ZONES_PATH) as f:
            zones = json.load(f)
    zones = zones or {}
    comid_overrides = comid_overrides or {}
    area_overrides = area_overrides or {}
    huc8_map = huc8_map or {}
    name_map = name_map or {}

    catalog = {
        '_doc': [
            "Static physical catchment attributes built by openFlowML/data/build_station_attributes.py.",
            "Source: USGS NLDI (NHDPlusV2 COMID) + EPA StreamCat watershed metrics (zero runtime auth).",
            "Consumed by Phase 5 static_input MLP, attribute-gated upstream skip, and specific discharge (mm/day).",
        ],
        '_feature_names': list(STATIC_FEATURE_NAMES),
    }
    if existing:
        for k, v in existing.items():
            if not k.startswith('_') and isinstance(v, dict):
                catalog[k] = v

    to_fetch: Dict[str, int] = {}
    for sid in site_ids:
        sid = sid.strip()
        if not sid or sid.startswith('#'):
            continue
        if not force and sid in catalog and isinstance(catalog[sid].get('features'), dict):
            if all(f in catalog[sid]['features'] for f in STATIC_FEATURE_NAMES):
                continue
        cid = comid_overrides.get(sid)
        if cid is None:
            reg_entry = registry.get(sid) if isinstance(registry, dict) else None
            cid = get_nwm_prior.resolve_reach_id(
                sid,
                nws_lid=(reg_entry or {}).get('nws_lid'),
                usgs_id=(reg_entry or {}).get('usgs_id'),
            )
        if cid is None:
            logger.warning("Could not resolve COMID for %s; skipping static attributes", sid)
            continue
        to_fetch[sid] = int(cid)

    if to_fetch:
        sc_rows: Dict[int, dict] = {}
        if streamcat_parquet:
            sc_rows.update(load_streamcat_parquet(streamcat_parquet, list(to_fetch.values())))
        missing_cids = [cid for cid in to_fetch.values() if cid not in sc_rows]
        if missing_cids:
            sc_rows.update(fetch_streamcat_metrics(missing_cids))
        for sid, cid in to_fetch.items():
            row = sc_rows.get(cid)
            if not row:
                logger.warning("No EPA StreamCat row returned for %s (comid=%d)", sid, cid)
                continue
            reg_entry = registry.get(sid) if isinstance(registry, dict) else None
            uf = compute_ungauged_frac(sid, zones=zones, registry=registry)
            area_fb = area_overrides.get(sid)
            if area_fb is None and isinstance(zones.get(sid), dict):
                area_fb = zones[sid].get('contributing_area_km2')
            catalog[sid] = extract_station_record(
                sid, cid, row,
                ungauged_frac=uf,
                area_override_km2=area_fb,
                huc8=huc8_map.get(sid),
                name=name_map.get(sid) or (reg_entry or {}).get('short_name') or (reg_entry or {}).get('name'),
                existing_record=catalog.get(sid),
            )
            logger.info("Built attributes for %s (comid=%d, area=%.1f km^2, elev=%.0f m)",
                        sid, cid, catalog[sid]['area_km2'], catalog[sid]['features']['elev_mean_m'])

    return catalog


def load_station_attributes(path: Optional[str] = None) -> dict:
    """Load `station_attributes.json` (returning `{}` if absent)."""
    target = path or ATTRIBUTES_PATH
    if not os.path.exists(target):
        return {}
    with open(target) as f:
        return json.load(f)


def station_area_km2(site_id: str, attrs: Optional[dict]) -> Optional[float]:
    """Watershed drainage area in km^2 for `site_id`, or None if unavailable."""
    entry = (attrs or {}).get(site_id)
    if not isinstance(entry, dict):
        return None
    area = _safe_float(entry.get('area_km2'), 0.0)
    return area if area > 0.0 else None


def station_areas_map(site_ids: Iterable[str], attrs: Optional[dict]) -> Dict[str, float]:
    """Map of {site_id: area_km2} for every site with positive known drainage area."""
    out: Dict[str, float] = {}
    for sid in site_ids:
        area = station_area_km2(sid, attrs)
        if area is not None:
            out[sid] = area
    return out


def fit_static_scalers(attrs: dict, site_ids: Sequence[str],
                       feature_names: Sequence[str] = STATIC_FEATURE_NAMES) -> Dict[str, dict]:
    """
    Fit z-score scalers ({feature: {'mean': float, 'scale': float}}) strictly on
    `site_ids` present in `attrs`. Constant features keep `scale = 1.0`.
    """
    rows = []
    for sid in sorted(set(site_ids)):
        entry = (attrs or {}).get(sid)
        if not isinstance(entry, dict) or not isinstance(entry.get('features'), dict):
            continue
        feats = entry['features']
        rows.append([_safe_float(feats.get(f), np.nan) for f in feature_names])
    if not rows:
        return {f: {'mean': 0.0, 'scale': 1.0} for f in feature_names}
    mat = np.asarray(rows, dtype='float64')
    scalers: Dict[str, dict] = {}
    for j, name in enumerate(feature_names):
        col = mat[:, j]
        valid = col[np.isfinite(col)]
        if len(valid) == 0:
            scalers[name] = {'mean': 0.0, 'scale': 1.0}
        else:
            mu = float(np.mean(valid))
            sd = float(np.std(valid))
            scalers[name] = {'mean': mu, 'scale': sd if sd > 1e-8 else 1.0}
    return scalers


def station_static_vector(site_id: str, attrs: Optional[dict],
                          static_scalers: Optional[dict],
                          feature_names: Sequence[str] = STATIC_FEATURE_NAMES) -> np.ndarray:
    """
    Build the scaled float32 `(S,)` static attribute vector for `site_id`.
    Sites present in `attrs` get their exact scaled physical vector even when
    unseen in training (`station_idx = 0`). Unknown sites fall back cleanly to
    zeros (the training-set mean in scaled space).
    """
    out = np.zeros((len(feature_names),), dtype='float32')
    entry = (attrs or {}).get(site_id)
    if not isinstance(entry, dict) or not isinstance(entry.get('features'), dict):
        return out
    feats = entry['features']
    sc = static_scalers or {}
    for j, name in enumerate(feature_names):
        raw = _safe_float(feats.get(name), np.nan)
        if not np.isfinite(raw):
            out[j] = 0.0
            continue
        p = sc.get(name) or {'mean': 0.0, 'scale': 1.0}
        scale = float(p.get('scale', 1.0))
        if not np.isfinite(scale) or scale <= 1e-8:
            scale = 1.0
        mean = float(p.get('mean', 0.0))
        out[j] = np.float32((raw - mean) / scale)
    return out


def build_static_vectors(site_ids: Iterable[str], attrs: Optional[dict],
                         static_scalers: Optional[dict],
                         feature_names: Sequence[str] = STATIC_FEATURE_NAMES) -> Dict[str, np.ndarray]:
    """Return `{site_id: float32 (S,)}` for every site in `site_ids`."""
    return {
        sid: station_static_vector(sid, attrs, static_scalers, feature_names)
        for sid in sorted(set(site_ids))
    }


def _read_site_list(path: str) -> List[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--site-ids', default=None,
                        help='Path to site_ids file (defaults to .github/site_ids.txt)')
    parser.add_argument('--out', default=ATTRIBUTES_PATH,
                        help='Output JSON path (default: openFlowML/data/station_attributes.json)')
    parser.add_argument('--streamcat-parquet', default=None,
                        help='Optional local EPA StreamCat Parquet mirror (fallback/offline acceleration)')
    parser.add_argument('--force', action='store_true',
                        help='Re-fetch StreamCat metrics even for sites already cached')
    args = parser.parse_args(argv)

    repo_root = os.path.dirname(_PKG_ROOT)
    site_file = args.site_ids or os.path.join(repo_root, '.github', 'site_ids.txt')
    sites = _read_site_list(site_file)
    existing = load_station_attributes(args.out) if os.path.exists(args.out) else None
    catalog = build_for_sites(
        sites, existing=existing, force=args.force,
        streamcat_parquet=args.streamcat_parquet,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(catalog, f, indent=2, sort_keys=False)
    n_sites = sum(1 for k in catalog if not k.startswith('_'))
    logger.info("Wrote %d station attribute records -> %s", n_sites, args.out)
    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    raise SystemExit(main())
