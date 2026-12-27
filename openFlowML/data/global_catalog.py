"""
Global Static Basin Catalog (Phase C — HydroATLAS + SoilGrids + GLHYMPS + GRanD).

Unifies physical catchment attributes across US (EPA StreamCat) and worldwide
basins (Caravan / HydroATLAS / CAMELS-CL Chile) into the **14 orthogonal Global
HydroATLAS static features** defined in the architecture plan:

  1.  log_area_km2           log10(max(area_km2, 0.1))
  2.  elev_mean_m            mean catchment elevation (m)
  3.  slope_mean             mean catchment terrain slope / relief proxy (deg)
  4.  aridity_idx            PET / P aridity ratio (dimensionless)
  5.  precip_mean_mm         mean annual precipitation (mm/yr)
  6.  snow_frac_precip       fraction of precipitation falling as snow [0, 1]
  7.  tmean_c                mean annual air temperature (deg C)
  8.  soil_sand_pct          watershed sand fraction (%)
  9.  soil_clay_pct          watershed clay fraction (%)
  10. soil_depth_cm          mean depth to bedrock / soil thickness (cm)
  11. karst_perm_idx         hydrogeologic permeability / karst index
  12. forest_pct             forest cover (%)
  13. glacier_pct            glacier & perennial snow cover (%)
  14. degree_of_regulation   dimensionless DOR = reservoir_storage / annual_runoff [0, 100+]

Also exports a compact JSON or SQLite basin catalog for zero-server-cost
on-device inference (Phase E mobile contract).
"""

import json
import logging
import math
import os
import sqlite3
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from data import build_station_attributes as bsa
from data import gauge_providers

logger = logging.getLogger(__name__)

GLOBAL_STATIC_FEATURE_NAMES: List[str] = [
    'log_area_km2',
    'elev_mean_m',
    'slope_mean',
    'aridity_idx',
    'precip_mean_mm',
    'snow_frac_precip',
    'tmean_c',
    'soil_sand_pct',
    'soil_clay_pct',
    'soil_depth_cm',
    'karst_perm_idx',
    'forest_pct',
    'glacier_pct',
    'degree_of_regulation',
]

# Curated HydroATLAS / CAMELS-CL static records for flagship Chilean rivers so
# zero-shot & Chile training/inference work offline with zero API calls.
CHILE_FLAGSHIP_GLOBAL_ATTRIBUTES: Dict[str, Dict[str, float]] = {
    'DGA:10704002': {  # Rio Futaleufu (Patagonia, wet glaciated lakes)
        'area_km2': 4460.0, 'elev_mean_m': 1120.0, 'slope_mean': 18.5,
        'aridity_idx': 0.32, 'precip_mean_mm': 2450.0, 'snow_frac_precip': 0.42,
        'tmean_c': 6.4, 'soil_sand_pct': 46.0, 'soil_clay_pct': 18.0,
        'soil_depth_cm': 125.0, 'karst_perm_idx': 2.1, 'forest_pct': 58.0,
        'glacier_pct': 4.8, 'degree_of_regulation': 12.0,
    },
    'DGA:11536004': {  # Rio Baker (Patagonia, Northern Patagonian Ice Field)
        'area_km2': 20930.0, 'elev_mean_m': 1080.0, 'slope_mean': 17.2,
        'aridity_idx': 0.45, 'precip_mean_mm': 1680.0, 'snow_frac_precip': 0.54,
        'tmean_c': 4.8, 'soil_sand_pct': 48.0, 'soil_clay_pct': 16.0,
        'soil_depth_cm': 105.0, 'karst_perm_idx': 1.8, 'forest_pct': 34.0,
        'glacier_pct': 14.5, 'degree_of_regulation': 0.0,
    },
    'DGA:05704002': {  # Rio Maipo en El Manzano (High Central Andes, semi-arid glacial/snow)
        'area_km2': 4840.0, 'elev_mean_m': 3120.0, 'slope_mean': 24.0,
        'aridity_idx': 1.85, 'precip_mean_mm': 540.0, 'snow_frac_precip': 0.72,
        'tmean_c': 3.2, 'soil_sand_pct': 52.0, 'soil_clay_pct': 15.0,
        'soil_depth_cm': 85.0, 'karst_perm_idx': 2.4, 'forest_pct': 3.0,
        'glacier_pct': 7.2, 'degree_of_regulation': 4.5,
    },
    'DGA:07321002': {  # Rio Maule en Armerillo (Central-South Andes, volcanic + hydro)
        'area_km2': 5465.0, 'elev_mean_m': 1890.0, 'slope_mean': 19.5,
        'aridity_idx': 0.78, 'precip_mean_mm': 1420.0, 'snow_frac_precip': 0.48,
        'tmean_c': 8.5, 'soil_sand_pct': 49.0, 'soil_clay_pct': 17.0,
        'soil_depth_cm': 115.0, 'karst_perm_idx': 3.2, 'forest_pct': 26.0,
        'glacier_pct': 1.2, 'degree_of_regulation': 28.0,
    },
    'DGA:08317001': {  # Rio Biobio en Rucalhue (Volcanic Andes + hydro)
        'area_km2': 7280.0, 'elev_mean_m': 1210.0, 'slope_mean': 15.8,
        'aridity_idx': 0.56, 'precip_mean_mm': 1950.0, 'snow_frac_precip': 0.30,
        'tmean_c': 9.6, 'soil_sand_pct': 47.0, 'soil_clay_pct': 20.0,
        'soil_depth_cm': 140.0, 'karst_perm_idx': 3.0, 'forest_pct': 52.0,
        'glacier_pct': 0.6, 'degree_of_regulation': 18.0,
    },
    'DGA:09437002': {  # Rio Trancura / Pucon (Volcanic rain + snow, natural)
        'area_km2': 1380.0, 'elev_mean_m': 1040.0, 'slope_mean': 16.5,
        'aridity_idx': 0.38, 'precip_mean_mm': 2650.0, 'snow_frac_precip': 0.32,
        'tmean_c': 8.9, 'soil_sand_pct': 54.0, 'soil_clay_pct': 14.0,
        'soil_depth_cm': 135.0, 'karst_perm_idx': 3.8, 'forest_pct': 68.0,
        'glacier_pct': 1.9, 'degree_of_regulation': 0.0,
    },
    'DGA:10414001': {  # Rio Petrohue (Lake-buffered rainforest + Osorno glacier)
        'area_km2': 2635.0, 'elev_mean_m': 890.0, 'slope_mean': 18.0,
        'aridity_idx': 0.28, 'precip_mean_mm': 3150.0, 'snow_frac_precip': 0.25,
        'tmean_c': 8.4, 'soil_sand_pct': 52.0, 'soil_clay_pct': 15.0,
        'soil_depth_cm': 145.0, 'karst_perm_idx': 3.5, 'forest_pct': 74.0,
        'glacier_pct': 3.4, 'degree_of_regulation': 0.0,
    },
    'DGA:08135002': {  # Rio Nuble en San Fabian (Natural snowmelt/rain)
        'area_km2': 1660.0, 'elev_mean_m': 1640.0, 'slope_mean': 20.2,
        'aridity_idx': 0.68, 'precip_mean_mm': 1680.0, 'snow_frac_precip': 0.44,
        'tmean_c': 8.8, 'soil_sand_pct': 48.0, 'soil_clay_pct': 18.0,
        'soil_depth_cm': 120.0, 'karst_perm_idx': 2.7, 'forest_pct': 42.0,
        'glacier_pct': 0.8, 'degree_of_regulation': 0.0,
    },
    'DGA:11310001': {  # Rio Simpson / Aysen (Patagonia)
        'area_km2': 3680.0, 'elev_mean_m': 820.0, 'slope_mean': 14.5,
        'aridity_idx': 0.48, 'precip_mean_mm': 1520.0, 'snow_frac_precip': 0.36,
        'tmean_c': 6.6, 'soil_sand_pct': 45.0, 'soil_clay_pct': 19.0,
        'soil_depth_cm': 120.0, 'karst_perm_idx': 2.0, 'forest_pct': 49.0,
        'glacier_pct': 1.5, 'degree_of_regulation': 0.0,
    },
}


_sf = bsa._safe_float


def _estimate_snow_frac(tmean_c: float, elev_mean_m: float) -> float:
    """Smooth physical fallback for snow fraction of annual precipitation."""
    # Logistic blend in mean temperature (~0.5 at 2 C, ~0.85 at -2 C, ~0.05 at 10 C)
    z = (2.5 - float(tmean_c)) / 2.6 + max(float(elev_mean_m) - 1800.0, 0.0) / 3500.0
    return float(np.clip(1.0 / (1.0 + math.exp(-np.clip(z, -20.0, 20.0))), 0.0, 1.0))


def streamcat_record_to_global(record: dict) -> Dict[str, float]:
    """
    Harmonize an existing EPA StreamCat entry from `station_attributes.json`
    into the 14 orthogonal `GLOBAL_STATIC_FEATURE_NAMES`.
    """
    feats = record.get('features') or {}
    area_km2 = max(_sf(record.get('area_km2'), 10.0 ** _sf(feats.get('log_area_km2'), 2.0)), 0.1)
    log_area = math.log10(area_km2)
    elev_mean = _sf(feats.get('elev_mean_m'), 1500.0)
    relief = max(_sf(feats.get('elev_relief_m'), 400.0), 0.0)
    # Approximate terrain slope (deg) from basin relief and characteristic radius sqrt(A/pi)
    radius_m = max(math.sqrt(area_km2 / math.pi) * 1000.0, 500.0)
    slope_mean = float(np.clip(math.degrees(math.atan2(relief, radius_m)) * 2.5, 0.2, 45.0))

    precip_mm = max(_sf(feats.get('precip_mean_mm'), 600.0), 10.0)
    tmean_c = _sf(feats.get('tmean_c'), 5.0)
    # StreamCat water_balance = precip - PET (mm) -> PET = precip - wb
    wb = _sf(feats.get('water_balance'), 0.0)
    pet_est = max(precip_mm - wb, 50.0)
    aridity_idx = float(np.clip(pet_est / precip_mm, 0.05, 10.0))
    snow_frac = _estimate_snow_frac(tmean_c, elev_mean)

    sand_pct = float(np.clip(_sf(feats.get('sand_pct'), 45.0), 0.0, 100.0))
    clay_pct = float(np.clip(_sf(feats.get('clay_pct'), 18.0), 0.0, 100.0))
    soil_depth = max(_sf(feats.get('rock_depth_cm'), 120.0), 5.0)

    # Combine permeability + carbonate/karst geology when populated
    geol = record.get('geology') or {}
    perm = _sf(feats.get('soil_perm'), 2.5)
    carb = _sf(geol.get('carbonate_karst_pct', geol.get('pctcarbresid')), 0.0)
    karst_perm = float(np.clip(perm + 0.05 * carb, 0.0, 20.0))

    forest_pct = float(np.clip(_sf(feats.get('forest_pct'), 40.0), 0.0, 100.0))
    glacier_pct = float(np.clip(_sf(feats.get('glacier_ice_pct'), 0.0), 0.0, 100.0))

    # Degree of Regulation (DOR %): dam storage per km2 (m^3/km^2) / annual runoff volume (m^3/km^2).
    # 1 mm/yr runoff = 1,000 m^3/km^2. Note: build_station_attributes stores log_dam_storage = ln(1 + m3/km^2).
    if record.get('dam_storage_m3_per_km2') is not None and np.isfinite(_sf(record.get('dam_storage_m3_per_km2'), np.nan)):
        dam_m3_km2 = max(_sf(record.get('dam_storage_m3_per_km2'), 0.0), 0.0)
    else:
        log_dam = max(_sf(feats.get('log_dam_storage'), 0.0), 0.0)
        dam_m3_km2 = max(math.expm1(min(log_dam, 25.0)), 0.0)
    runoff_mm = max(_sf(feats.get('runoff_mean_mm'), max(precip_mm * 0.3, 50.0)), 10.0)
    annual_runoff_m3_km2 = runoff_mm * 1000.0
    dor_pct = float(np.clip(100.0 * dam_m3_km2 / annual_runoff_m3_km2, 0.0, 200.0))

    return {
        'log_area_km2': round(log_area, 5),
        'elev_mean_m': round(elev_mean, 2),
        'slope_mean': round(slope_mean, 3),
        'aridity_idx': round(aridity_idx, 4),
        'precip_mean_mm': round(precip_mm, 2),
        'snow_frac_precip': round(snow_frac, 4),
        'tmean_c': round(tmean_c, 3),
        'soil_sand_pct': round(sand_pct, 2),
        'soil_clay_pct': round(clay_pct, 2),
        'soil_depth_cm': round(soil_depth, 2),
        'karst_perm_idx': round(karst_perm, 4),
        'forest_pct': round(forest_pct, 2),
        'glacier_pct': round(glacier_pct, 3),
        'degree_of_regulation': round(dor_pct, 3),
    }


def hydroatlas_row_to_global(row: dict) -> Dict[str, float]:
    """
    Map a Caravan / HydroATLAS / BasinATLAS attribute row into the 14
    `GLOBAL_STATIC_FEATURE_NAMES`.
    """
    area_km2 = max(_sf(row.get('area', row.get('area_km2')), 100.0), 0.1)
    elev = _sf(row.get('ele_mt_sav', row.get('elev_mean_m')), 1000.0)
    # HydroATLAS slp_dg_sav is in tenths of a degree (0..900 -> 0..90 deg)
    raw_slp = row.get('slp_dg_sav')
    if raw_slp is not None and np.isfinite(_sf(raw_slp, np.nan)):
        slp_val = float(raw_slp)
        slope_mean = slp_val / 10.0 if slp_val > 45.0 else slp_val
    else:
        slope_mean = _sf(row.get('slope_mean'), 10.0)

    # HydroATLAS ari_ix_sav is Global Aridity Index * 100 (P/PET * 100) or Caravan aridity (PET/P)
    if 'aridity' in row and pd.notna(row['aridity']):
        aridity_idx = float(np.clip(_sf(row['aridity'], 1.0), 0.05, 10.0))
    elif 'ari_ix_sav' in row and pd.notna(row['ari_ix_sav']):
        ai_raw = max(_sf(row['ari_ix_sav'], 100.0), 1.0)
        # HydroATLAS convention: smaller ari_ix_sav = drier (100 * P/PET) -> PET/P = 100 / ari_ix_sav
        aridity_idx = float(np.clip(100.0 / ai_raw, 0.05, 10.0))
    else:
        aridity_idx = float(np.clip(_sf(row.get('aridity_idx'), 1.0), 0.05, 10.0))

    # Caravan p_mean is mm/day -> annual mm/yr; HydroATLAS pre_mm_syr is mm/yr
    if 'pre_mm_syr' in row and pd.notna(row['pre_mm_syr']):
        precip_mm = max(_sf(row['pre_mm_syr'], 800.0), 10.0)
    elif 'p_mean' in row and pd.notna(row['p_mean']):
        precip_mm = max(_sf(row['p_mean'], 2.2) * 365.25, 10.0)
    else:
        precip_mm = max(_sf(row.get('precip_mean_mm'), 800.0), 10.0)

    # HydroATLAS tmp_dc_syr is tenths of deg C
    if 'tmp_dc_syr' in row and pd.notna(row['tmp_dc_syr']):
        tmean_c = _sf(row['tmp_dc_syr'], 80.0) / 10.0
    else:
        tmean_c = _sf(row.get('tmean_c', row.get('t_mean')), 8.0)

    if 'frac_snow' in row and pd.notna(row['frac_snow']):
        snow_frac = float(np.clip(_sf(row['frac_snow'], 0.2), 0.0, 1.0))
    elif 'snow_frac_precip' in row and pd.notna(row['snow_frac_precip']):
        snow_frac = float(np.clip(_sf(row['snow_frac_precip'], 0.2), 0.0, 1.0))
    else:
        snow_frac = _estimate_snow_frac(tmean_c, elev)

    sand_pct = float(np.clip(_sf(row.get('snd_pc_sav', row.get('soil_sand_pct')), 45.0), 0.0, 100.0))
    clay_pct = float(np.clip(_sf(row.get('cly_pc_sav', row.get('soil_clay_pct')), 18.0), 0.0, 100.0))
    soil_depth = max(_sf(row.get('soil_depth_cm', row.get('soil_depth')), 120.0), 5.0)
    karst = _sf(row.get('kar_pc_sse', row.get('karst_perm_idx')), 2.0)
    forest = float(np.clip(_sf(row.get('for_pc_sse', row.get('forest_pct')), 40.0), 0.0, 100.0))
    glacier = float(np.clip(_sf(row.get('gla_pc_sse', row.get('glacier_pct')), 0.0), 0.0, 100.0))
    # HydroATLAS dor_pc_pva is stored as percentage * 10 (0..1000 -> 0..100%)
    if 'dor_pc_pva' in row and pd.notna(row['dor_pc_pva']):
        dor_raw = max(_sf(row['dor_pc_pva'], 0.0), 0.0)
        dor = dor_raw / 10.0 if dor_raw > 100.0 else dor_raw
    else:
        dor = max(_sf(row.get('degree_of_regulation'), 0.0), 0.0)

    return {
        'log_area_km2': round(math.log10(area_km2), 5),
        'elev_mean_m': round(elev, 2),
        'slope_mean': round(float(np.clip(slope_mean, 0.1, 45.0)), 3),
        'aridity_idx': round(aridity_idx, 4),
        'precip_mean_mm': round(precip_mm, 2),
        'snow_frac_precip': round(snow_frac, 4),
        'tmean_c': round(tmean_c, 3),
        'soil_sand_pct': round(sand_pct, 2),
        'soil_clay_pct': round(clay_pct, 2),
        'soil_depth_cm': round(soil_depth, 2),
        'karst_perm_idx': round(float(np.clip(karst, 0.0, 100.0)), 4),
        'forest_pct': round(forest, 2),
        'glacier_pct': round(glacier, 3),
        'degree_of_regulation': round(float(np.clip(dor, 0.0, 200.0)), 3),
    }


def load_caravan_attributes(caravan_dir: str,
                            subdatasets: Optional[Sequence[str]] = None) -> Dict[str, dict]:
    """
    Read Caravan HydroATLAS + Caravan + Other attribute CSVs from `caravan_dir`
    and return `{ 'CARAVAN:<gauge_id>': catalog_entry }` records.
    """
    attr_root = os.path.join(caravan_dir, 'attributes')
    if not os.path.isdir(attr_root):
        return {}
    subs = list(subdatasets) if subdatasets else sorted(
        d for d in os.listdir(attr_root)
        if os.path.isdir(os.path.join(attr_root, d)) and not d.startswith('.')
    )
    catalog: Dict[str, dict] = {}
    for sub in subs:
        sub_dir = os.path.join(attr_root, sub)
        frames = []
        for kind in ('other', 'caravan', 'hydroatlas'):
            p = os.path.join(sub_dir, f'attributes_{kind}_{sub}.csv')
            if os.path.exists(p):
                df = pd.read_csv(p, dtype={'gauge_id': str})
                if 'gauge_id' in df.columns:
                    frames.append(df.set_index('gauge_id'))
        if not frames:
            continue
        merged = frames[0]
        for f in frames[1:]:
            new_cols = [c for c in f.columns if c not in merged.columns]
            if new_cols:
                merged = merged.join(f[new_cols], how='outer')
        for gid, row in merged.iterrows():
            rd = row.to_dict()
            gfeats = hydroatlas_row_to_global(rd)
            area_km2 = max(_sf(rd.get('area', rd.get('area_km2')), 10.0 ** gfeats['log_area_km2']), 0.1)
            lat = _sf(rd.get('gauge_lat', rd.get('lat')), np.nan)
            lon = _sf(rd.get('gauge_lon', rd.get('lon')), np.nan)
            sh = bsa.compute_soil_hydraulics(gfeats['soil_sand_pct'], gfeats['soil_clay_pct'])
            entry = {
                'site_id': f'CARAVAN:{gid}',
                'source': f'caravan:{sub}',
                'name': str(rd.get('gauge_name') or gid),
                'country': str(rd.get('country') or ('CL' if sub == 'camelscl' else '')),
                'lat': round(lat, 5) if np.isfinite(lat) else None,
                'lon': round(lon, 5) if np.isfinite(lon) else None,
                'tz': gauge_providers.resolve_timezone(lat, lon) if np.isfinite(lat) and np.isfinite(lon) else 'UTC',
                'area_km2': round(area_km2, 3),
                'soil_hydraulics': sh,
                'global_features': gfeats,
                'features': _global_to_legacy_features(gfeats, sh),
            }
            catalog[f'CARAVAN:{gid}'] = entry
            # Also alias CAMELS-CL entries under DGA:<code8> so live DGA lookup gets full HydroATLAS!
            if sub == 'camelscl' and '_' in str(gid):
                code = gauge_providers._normalize_chile_code(str(gid).split('_', 1)[1])
                dga_key = f'DGA:{code}'
                if dga_key not in catalog:
                    alias = dict(entry)
                    alias['site_id'] = dga_key
                    catalog[dga_key] = alias
    return catalog


def _global_to_legacy_features(gfeats: Dict[str, float],
                               sh: Dict[str, float]) -> Dict[str, float]:
    """Provide backward-compatible 28-feature dict keys from 14 global features."""
    precip = gfeats['precip_mean_mm']
    aridity = max(gfeats['aridity_idx'], 0.05)
    pet = precip * aridity
    return {
        'log_area_km2': gfeats['log_area_km2'],
        'elev_mean_m': gfeats['elev_mean_m'],
        'elev_cat_m': gfeats['elev_mean_m'],
        'elev_relief_m': gfeats['slope_mean'] * 40.0,
        'precip_mean_mm': precip,
        'tmean_c': gfeats['tmean_c'],
        'water_balance': round(precip - pet, 2),
        'runoff_mean_mm': round(max(precip * (1.0 - min(aridity, 0.85)), 20.0), 2),
        'bfi_pct': 55.0,
        'soil_perm': gfeats['karst_perm_idx'],
        'clay_pct': gfeats['soil_clay_pct'],
        'sand_pct': gfeats['soil_sand_pct'],
        'rock_depth_cm': gfeats['soil_depth_cm'],
        'forest_pct': gfeats['forest_pct'],
        'shrub_pct': max(0.0, 100.0 - gfeats['forest_pct'] - gfeats['glacier_pct']) * 0.4,
        'wetness_index': round(max(12.0 - gfeats['slope_mean'] * 0.25, 2.0), 2),
        'log_dam_storage': round(math.log10(1.0 + gfeats['degree_of_regulation'] * 1000.0), 4),
        'ungauged_frac': 1.0,
        'water_table_depth_cm': 150.0,
        'soil_organic_matter_pct': 1.5,
        'soil_porosity': sh['theta_sat'],
        'soil_awc': sh['awc'],
        'bare_rock_pct': round(max(0.0, gfeats['slope_mean'] - 15.0) * 1.2, 2),
        'grassland_pct': max(0.0, 100.0 - gfeats['forest_pct'] - gfeats['glacier_pct']) * 0.3,
        'wetland_water_pct': 1.0,
        'glacier_ice_pct': gfeats['glacier_pct'],
        'impervious_pct': 0.5,
        'canal_density': 0.0,
    }


def build_chile_flagship_catalog() -> Dict[str, dict]:
    """Build catalog entries for all curated flagship Chilean Andes & Patagonia basins."""
    out: Dict[str, dict] = {}
    for code, meta in gauge_providers.CHILE_FLAGSHIP_STATIONS.items():
        sid = meta['site_id']
        raw = CHILE_FLAGSHIP_GLOBAL_ATTRIBUTES.get(sid, {})
        gfeats = hydroatlas_row_to_global({**meta, **raw})
        area_km2 = float(meta['area_km2'])
        sh = bsa.compute_soil_hydraulics(gfeats['soil_sand_pct'], gfeats['soil_clay_pct'])
        entry = {
            'site_id': sid,
            'source': 'chile_flagship_hydroatlas',
            'name': meta['name'],
            'region': meta['region'],
            'country': 'CL',
            'lat': float(meta['lat']),
            'lon': float(meta['lon']),
            'tz': meta['tz'],
            'basin_id': meta['basin_id'],
            'area_km2': area_km2,
            'soil_hydraulics': sh,
            'global_features': gfeats,
            'features': _global_to_legacy_features(gfeats, sh),
        }
        out[sid] = entry
        out[f"CARAVAN:camelscl_{code}"] = {**entry, 'site_id': f"CARAVAN:camelscl_{code}"}
    return out


def build_global_catalog(
    streamcat_path: Optional[str] = None,
    caravan_dir: Optional[str] = None,
    include_chile_flagships: bool = True,
) -> Dict[str, dict]:
    """
    Build a unified global static basin catalog merging:
      1. Existing US EPA StreamCat records (harmonized to 14 Global HydroATLAS features)
      2. Curated Chile / Patagonia flagship basins
      3. Optional local Caravan HydroATLAS CSVs (CAMELS-CL + Global)
    """
    catalog: Dict[str, dict] = {}
    sc = bsa.load_station_attributes(streamcat_path)
    for sid, rec in sc.items():
        if sid.startswith('_') or not isinstance(rec, dict):
            continue
        gfeats = streamcat_record_to_global(rec)
        entry = dict(rec)
        entry['global_features'] = gfeats
        entry.setdefault('country', 'US')
        catalog[sid] = entry

    if include_chile_flagships:
        for sid, entry in build_chile_flagship_catalog().items():
            catalog.setdefault(sid, entry)

    cdir = (caravan_dir or os.getenv('OPENFLOW_CARAVAN_DIR', '')).strip()
    if cdir and os.path.isdir(cdir):
        for sid, entry in load_caravan_attributes(cdir).items():
            catalog[sid] = entry

    return catalog


def extract_global_features(entry: Optional[dict]) -> Optional[Dict[str, float]]:
    """Extract the 14-feature global dict from any catalog entry (StreamCat or HydroATLAS)."""
    if not isinstance(entry, dict):
        return None
    gf = entry.get('global_features')
    if isinstance(gf, dict) and all(k in gf for k in GLOBAL_STATIC_FEATURE_NAMES):
        return gf
    if isinstance(entry.get('features'), dict):
        return streamcat_record_to_global(entry)
    return None


def fit_global_static_scalers(
    catalog: dict,
    site_ids: Sequence[str],
    feature_names: Sequence[str] = GLOBAL_STATIC_FEATURE_NAMES,
) -> Dict[str, dict]:
    """Fit z-score scalers strictly over `site_ids` on the 14 Global HydroATLAS features."""
    rows = []
    for sid in sorted(set(site_ids)):
        gf = extract_global_features((catalog or {}).get(sid))
        if gf is None:
            continue
        rows.append([_sf(gf.get(f), np.nan) for f in feature_names])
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


def station_global_static_vector(
    site_id: str,
    catalog: Optional[dict],
    static_scalers: Optional[dict],
    feature_names: Sequence[str] = GLOBAL_STATIC_FEATURE_NAMES,
) -> np.ndarray:
    """Return scaled float32 `(14,)` Global HydroATLAS vector for `site_id`."""
    out = np.zeros((len(feature_names),), dtype='float32')
    gf = extract_global_features((catalog or {}).get(site_id))
    if gf is None:
        return out
    sc = static_scalers or {}
    for j, name in enumerate(feature_names):
        raw = _sf(gf.get(name), np.nan)
        if not np.isfinite(raw):
            continue
        p = sc.get(name) or {'mean': 0.0, 'scale': 1.0}
        scale = float(p.get('scale', 1.0))
        if not np.isfinite(scale) or scale <= 1e-8:
            scale = 1.0
        mean = float(p.get('mean', 0.0))
        out[j] = np.float32((raw - mean) / scale)
    return out


def build_global_static_vectors(
    site_ids: Iterable[str],
    catalog: Optional[dict],
    static_scalers: Optional[dict],
    feature_names: Sequence[str] = GLOBAL_STATIC_FEATURE_NAMES,
) -> Dict[str, np.ndarray]:
    return {
        sid: station_global_static_vector(sid, catalog, static_scalers, feature_names)
        for sid in sorted(set(site_ids))
    }


def export_compact_sqlite(catalog: dict, sqlite_path: str) -> int:
    """
    Export the unified global basin catalog into a compact SQLite file
    (`basins.sqlite`) ready to bundle inside iOS / on-device apps.
    """
    os.makedirs(os.path.dirname(os.path.abspath(sqlite_path)), exist_ok=True)
    if os.path.exists(sqlite_path):
        os.unlink(sqlite_path)
    conn = sqlite3.connect(sqlite_path)
    try:
        conn.execute(
            """
            CREATE TABLE basins (
                site_id TEXT PRIMARY KEY,
                name TEXT,
                country TEXT,
                lat REAL,
                lon REAL,
                tz TEXT,
                area_km2 REAL,
                global_features_json TEXT NOT NULL,
                soil_hydraulics_json TEXT
            )
            """
        )
        rows = []
        for sid, rec in sorted(catalog.items()):
            if sid.startswith('_') or not isinstance(rec, dict):
                continue
            gf = extract_global_features(rec)
            if gf is None:
                continue
            rows.append((
                sid,
                str(rec.get('name') or ''),
                str(rec.get('country') or ''),
                rec.get('lat'),
                rec.get('lon'),
                str(rec.get('tz') or ''),
                rec.get('area_km2'),
                json.dumps(gf, separators=(',', ':')),
                json.dumps(rec.get('soil_hydraulics') or {}, separators=(',', ':')),
            ))
        conn.executemany(
            "INSERT INTO basins VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows,
        )
        conn.commit()
        return len(rows)
    finally:
        conn.close()
