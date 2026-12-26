"""
Pure, zero-auth hydrological state features derived from daily flow, forcing,
catchment soil hydraulics, and wildfire burn histories (Phase 7).

Every function here is strictly causal (uses only history up to day t) and
runs identically inside `combine_data.merge_dataframes()` (training) and
`ml_inference.prepare_inputs()` (live inference) with zero external API calls:

  1. Groundwater / Baseflow Separation (Eckhardt 2005 recursive digital filter):
       baseflow_q      -- separated slow groundwater discharge (cfs; converted to
                          mm/day alongside streamflow under specific discharge)
       quickflow_frac  -- quickflow / total flow in [0, 1] (0 = pure baseflow,
                          1 = storm / active melt surface runoff)
  2. Multi-Timescale Recession Dynamics:
       recession_7d    -- 7-day log-flow slope (d ln(Q+1) / dt, 1/day)
       recession_30d   -- 30-day log-flow slope (seasonal baseflow decline)
  3. Antecedent Water Balance & Storage Carryover:
       api_30          -- 30-day exponentially decayed antecedent precip (mm)
       wb_90d          -- 90-day cumulative water balance (P - PET, mm)
       wb_365d         -- 365-day cumulative water balance (P - PET, mm)
  4. Texture-Normalized Soil Saturation (Saxton & Rawls 2006 pedotransfer):
       sm_effective_sat  -- S_e = clip((theta - theta_wp)/(theta_sat - theta_wp), 0, 1)
       sm_sat_deficit_mm -- available 1 m storage deficit (theta_sat - theta) * 1000
  5. Dynamic Post-Wildfire Hydrological Recovery (MTBS burn registry):
       burn_severity_index -- time-varying effective burned fraction decaying
                              exponentially with tau = 4.0 years post-ignition.
"""

import json
import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from data import build_station_attributes as bsa

logger = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
WILDFIRE_BURNS_PATH = os.path.join(_HERE, 'wildfire_burns.json')

HYDRO_STATE_FEATURES = [
    'baseflow_q',
    'quickflow_frac',
    'recession_7d',
    'recession_30d',
    'api_30',
    'wb_90d',
    'wb_365d',
    'sm_effective_sat',
    'sm_sat_deficit_mm',
    'burn_severity_index',
]

DEFAULT_ECKHARDT_ALPHA = 0.98
DEFAULT_BFI_MAX = 0.65
DEFAULT_BURN_TAU_YEARS = 4.0

_BURNS_CACHE: Optional[dict] = None


def load_wildfire_burns(path: Optional[str] = None) -> dict:
    """Load checked-in MTBS watershed wildfire registry (`wildfire_burns.json`)."""
    global _BURNS_CACHE
    if path is None and _BURNS_CACHE is not None:
        return _BURNS_CACHE
    target = path or WILDFIRE_BURNS_PATH
    if not os.path.exists(target):
        return {}
    try:
        with open(target) as f:
            raw = json.load(f)
        out = {k: v for k, v in raw.items() if not k.startswith('_')}
        if path is None:
            _BURNS_CACHE = out
        return out
    except (OSError, ValueError) as e:
        logger.warning("Could not load wildfire burns registry %s: %s", target, e)
        return {}


def bfi_max_from_attributes(site_id: Optional[str], attrs: Optional[dict]) -> float:
    """
    Estimate Eckhardt BFI_max from a station's EPA StreamCat baseflow index
    (`bfi_pct`), clamped to [0.25, 0.90] for numerical stability.
    """
    entry = (attrs or {}).get(site_id) if site_id else None
    if isinstance(entry, dict):
        feats = entry.get('features') or {}
        bfi_pct = feats.get('bfi_pct')
        if bfi_pct is not None and np.isfinite(bfi_pct) and float(bfi_pct) > 0.0:
            return float(np.clip(float(bfi_pct) / 100.0, 0.25, 0.90))
    return DEFAULT_BFI_MAX


def eckhardt_baseflow(flow, alpha: float = DEFAULT_ECKHARDT_ALPHA,
                      bfi_max: float = DEFAULT_BFI_MAX) -> Tuple[np.ndarray, np.ndarray]:
    """
    Causal Eckhardt (2005) two-parameter recursive digital baseflow filter:
        b_t = ((1 - BFI_max) * alpha * b_{t-1} + (1 - alpha) * BFI_max * Q_t)
              / (1 - alpha * BFI_max)
    constrained to 0 <= b_t <= Q_t.

    Returns `(baseflow_q, quickflow_frac)` where `quickflow_frac = (Q - b) / max(Q, eps)`
    lies in [0, 1]. Non-finite gap days decay exponentially by `alpha` so outage
    spans follow true calendar recession.
    """
    raw = np.asarray(flow, dtype='float64')
    finite = np.isfinite(raw)
    q = np.where(finite, np.maximum(raw, 0.0), np.nan)
    n = len(q)
    if n == 0:
        return np.zeros(0, dtype='float64'), np.zeros(0, dtype='float64')
    a = float(np.clip(alpha, 0.80, 0.995))
    bmax = float(np.clip(bfi_max, 0.15, 0.95))
    denom = max(1.0 - a * bmax, 1e-6)
    c1 = (1.0 - bmax) * a / denom
    c2 = (1.0 - a) * bmax / denom

    bf = np.empty(n, dtype='float64')
    # Initialize at min(Q_0, bmax * Q_0) so day 0 starts cleanly on baseflow scale.
    q0 = q[0] if np.isfinite(q[0]) else 0.0
    bf[0] = min(q0, bmax * q0)
    for t in range(1, n):
        qt = q[t]
        if not np.isfinite(qt):
            bf[t] = a * bf[t - 1]
            continue
        bt = c1 * bf[t - 1] + c2 * qt
        bf[t] = min(max(bt, 0.0), qt)

    q_safe = np.where(np.isfinite(q), q, 0.0)
    qf_frac = np.where(q_safe > 1e-6, np.clip((q_safe - bf) / np.maximum(q_safe, 1e-6), 0.0, 1.0), 0.0)
    return bf, qf_frac


def recession_slopes(flow) -> Tuple[np.ndarray, np.ndarray]:
    """
    Causal 7-day and 30-day log-flow slopes (1/day):
        slope_k(t) = (log1p(Q_t) - log1p(Q_{t-k})) / k.
    Positive during rising limbs / spring melt; negative during recession.
    Missing (NaN) gap days are skipped rather than treated as zero flow.
    """
    raw = np.asarray(flow, dtype='float64')
    n = len(raw)
    if n == 0:
        return np.zeros(0, dtype='float64'), np.zeros(0, dtype='float64')
    finite = np.isfinite(raw)
    log_q = np.where(finite, np.log1p(np.maximum(raw, 0.0)), np.nan)

    def _slope(lag: int) -> np.ndarray:
        out = np.zeros(n, dtype='float64')
        for t in range(1, n):
            if not finite[t]:
                continue
            k = min(t, lag)
            if finite[t - k]:
                out[t] = (log_q[t] - log_q[t - k]) / float(k)
            else:
                # Look for the furthest valid day inside [t - lag, t - 1] so
                # outages never synthesize a false jump from 0 cfs.
                lo = max(0, t - lag)
                prev = np.flatnonzero(finite[lo:t])
                if len(prev):
                    j = lo + int(prev[0])
                    out[t] = (log_q[t] - log_q[j]) / float(t - j)
        return out

    return _slope(7), _slope(30)


def antecedent_precip_index(precip_mm, decay: float = 0.90) -> np.ndarray:
    """
    Causal exponentially decayed Antecedent Precipitation Index (mm):
        API_t = decay * API_{t-1} + P_t.
    At decay = 0.90, the e-folding memory is ~9.5 days (30-day effective tail).
    """
    p = np.maximum(np.asarray(precip_mm, dtype='float64'), 0.0)
    p = np.where(np.isfinite(p), p, 0.0)
    n = len(p)
    out = np.zeros(n, dtype='float64')
    k = float(np.clip(decay, 0.5, 0.99))
    acc = 0.0
    for t in range(n):
        acc = k * acc + p[t]
        out[t] = acc
    return out


def rolling_water_balance(precip_mm, pet_mm, window: int) -> np.ndarray:
    """
    Causal cumulative water balance sum_{i=t-window+1..t} (P_i - PET_i) in mm.
    Captures autumn soil-moisture deficits (90 d) and multi-season recharge/drought
    carryover (365 d).
    """
    p = pd.Series(np.where(np.isfinite(precip_mm), np.maximum(precip_mm, 0.0), 0.0), dtype='float64')
    e = pd.Series(np.where(np.isfinite(pet_mm), np.maximum(pet_mm, 0.0), 0.0), dtype='float64')
    net = p - e
    return net.rolling(int(max(window, 1)), min_periods=1).sum().to_numpy(dtype='float64')


def basin_precip_weights(site_id: Optional[str],
                         zones: Optional[dict] = None) -> Optional[Dict[str, float]]:
    """
    Area-normalized zone weights `{local, mid, far}` from `basin_zones.json`.
    Returns None when the station is unmapped or has zero zone area.
    """
    if not site_id:
        return None
    try:
        from data import basin_zones
        cfg = basin_zones.station_zones(site_id, zones)
        if not cfg:
            return None
        zmap = cfg.get('zones') or {}
        areas = {z: max(float((zmap.get(z) or {}).get('area_km2') or 0.0), 0.0)
                 for z in ('local', 'mid', 'far')}
        tot = sum(areas.values())
        if tot <= 0.0:
            return None
        return {z: areas[z] / tot for z in ('local', 'mid', 'far')}
    except Exception:
        return None


def burn_severity_index(dates, site_id: Optional[str],
                        burns: Optional[dict] = None,
                        tau_years: float = DEFAULT_BURN_TAU_YEARS) -> np.ndarray:
    """
    Dynamic post-wildfire hydrological disturbance index in [0, 1] for `dates`:
        B(t) = clip(sum_{f: t >= t_f} burned_frac_f * exp(-(t - t_f) / tau), 0, 1).

    Strictly causal (zero before fire ignition) with exponential recovery over
    `tau_years` (default 4.0 years, reflecting post-fire soil hydrophobicity
    breakdown and canopy/litter regrowth).
    """
    idx = pd.to_datetime(dates)
    n = len(idx)
    if n == 0 or not site_id:
        return np.zeros(n, dtype='float64')
    reg = burns if burns is not None else load_wildfire_burns()
    events = (reg or {}).get(site_id)
    if not events:
        return np.zeros(n, dtype='float64')

    tau_days = max(float(tau_years) * 365.25, 30.0)
    day_ns = idx.to_numpy(dtype='datetime64[D]')
    total = np.zeros(n, dtype='float64')
    for ev in events:
        if not isinstance(ev, dict):
            continue
        frac = float(ev.get('burned_frac') or 0.0)
        if not np.isfinite(frac) or frac <= 0.0:
            continue
        ev_date = ev.get('date')
        if not ev_date:
            yr = ev.get('year')
            mo = ev.get('month', 7)
            if not yr:
                continue
            ev_date = f"{int(yr):04d}-{int(mo):02d}-01"
        t0 = np.datetime64(pd.Timestamp(ev_date).strftime('%Y-%m-%d'), 'D')
        dt = (day_ns - t0).astype('timedelta64[D]').astype('float64')
        active = dt >= 0.0
        if active.any():
            total[active] += frac * np.exp(-dt[active] / tau_days)
    return np.clip(total, 0.0, 1.0)


def latest_burn_severity(site_id: Optional[str], as_of=None,
                         burns: Optional[dict] = None) -> float:
    """Scalar current post-wildfire hydrological burn index for routing abstraction."""
    day = pd.Timestamp.now().normalize() if as_of is None else pd.Timestamp(as_of).normalize()
    arr = burn_severity_index([day], site_id, burns=burns)
    return float(arr[0]) if len(arr) else 0.0


def compute_hydro_state(df: pd.DataFrame, site_id: Optional[str],
                        attrs: Optional[dict] = None,
                        burns: Optional[dict] = None,
                        zones: Optional[dict] = None) -> pd.DataFrame:
    """
    Compute all 10 Phase 7 causal hydrological state columns onto a copy of `df`
    (expected daily frame with Date, Min Flow, Max Flow, precipitation, and
    optional pet, sm_rootzone, soil_moisture).

    Stateful temporal filters (Eckhardt baseflow, 7/30d recession slopes,
    API-30, and 90/365d rolling water balance) automatically reindex onto a
    contiguous daily calendar grid when `Date` contains multi-day outages so
    recession and rolling sums reflect true calendar days rather than row
    counts. Basin zone precipitation is area-weighted using `basin_zones.json`
    (or averaged across active non-empty zones when unmapped) rather than
    dividing by a hardcoded 3.0.
    """
    out = pd.DataFrame(index=df.index)
    if df.empty:
        for c in HYDRO_STATE_FEATURES:
            out[c] = np.zeros(0, dtype='float64')
        return out

    if attrs is None:
        attrs = bsa.load_station_attributes()

    q_min = pd.to_numeric(df['Min Flow'], errors='coerce').to_numpy(dtype='float64')
    q_max = pd.to_numeric(df['Max Flow'], errors='coerce').to_numpy(dtype='float64')
    q_mid = np.where(np.isfinite(q_min) & np.isfinite(q_max), 0.5 * (q_min + q_max),
                     np.where(np.isfinite(q_max), q_max, q_min))

    bfi_max = bfi_max_from_attributes(site_id, attrs)

    # Prefer area-weighted basin-mean total precip (rain + snow across local/mid/far)
    # when observed, falling back cleanly to point precipitation.
    precip = pd.to_numeric(df.get('precipitation', 0.0), errors='coerce').fillna(0.0).to_numpy(dtype='float64')
    if ('basin_precip_observed' in df.columns
            and all(c in df.columns for c in ('rain_local', 'rain_mid', 'rain_far',
                                              'snow_local', 'snow_mid', 'snow_far'))):
        bp_obs = pd.to_numeric(df['basin_precip_observed'], errors='coerce').fillna(0.0).to_numpy() > 0.5
        zone_tot = {
            z: (pd.to_numeric(df[f'rain_{z}'], errors='coerce').fillna(0.0)
                + pd.to_numeric(df[f'snow_{z}'], errors='coerce').fillna(0.0)).to_numpy(dtype='float64')
            for z in ('local', 'mid', 'far')
        }
        w_map = basin_precip_weights(site_id, zones=zones)
        if w_map is not None:
            bp_tot = (w_map['local'] * zone_tot['local']
                      + w_map['mid'] * zone_tot['mid']
                      + w_map['far'] * zone_tot['far'])
        else:
            active_zones = [z for z in ('local', 'mid', 'far')
                            if bp_obs.any() and (zone_tot[z][bp_obs] > 0.0).any()]
            denom = float(max(len(active_zones), 1))
            bp_tot = (zone_tot['local'] + zone_tot['mid'] + zone_tot['far']) / denom
        precip = np.where(bp_obs, bp_tot, precip)

    if 'pet' in df.columns and 'energy_observed' in df.columns:
        en_obs = pd.to_numeric(df['energy_observed'], errors='coerce').fillna(0.0).to_numpy() > 0.5
        pet_raw = pd.to_numeric(df['pet'], errors='coerce').fillna(0.0).to_numpy(dtype='float64')
        pet = np.where(en_obs, pet_raw, 0.0)
    elif 'pet' in df.columns:
        pet = pd.to_numeric(df['pet'], errors='coerce').fillna(0.0).to_numpy(dtype='float64')
    else:
        pet = np.zeros(len(df), dtype='float64')

    # Reindex temporal stateful series onto a contiguous daily calendar grid
    # when Date has gaps (e.g. winter ice outages dropped before hydro_state).
    dates_raw = pd.to_datetime(df['Date'], errors='coerce').dt.normalize() if 'Date' in df.columns else None
    use_cal_grid = False
    if dates_raw is not None and dates_raw.notna().all() and len(dates_raw) > 1:
        d_min, d_max = dates_raw.min(), dates_raw.max()
        cal_len = int((d_max - d_min).days) + 1
        is_contig = (cal_len == len(dates_raw)
                     and dates_raw.is_monotonic_increasing
                     and dates_raw.is_unique)
        if not is_contig and 1 < cal_len <= 50000:
            use_cal_grid = True

    if use_cal_grid:
        full_dates = pd.date_range(d_min, d_max, freq='D')
        tmp_in = pd.DataFrame({'_q': q_mid, '_p': precip, '_e': pet}, index=dates_raw)
        tmp_in = tmp_in.groupby(level=0).mean().reindex(full_dates)
        bf_c, qf_c = eckhardt_baseflow(tmp_in['_q'].to_numpy(dtype='float64'), bfi_max=bfi_max)
        rec7_c, rec30_c = recession_slopes(tmp_in['_q'].to_numpy(dtype='float64'))
        p_c = tmp_in['_p'].fillna(0.0).to_numpy(dtype='float64')
        e_c = tmp_in['_e'].fillna(0.0).to_numpy(dtype='float64')
        api30_c = antecedent_precip_index(p_c)
        wb90_c = rolling_water_balance(p_c, e_c, 90)
        wb365_c = rolling_water_balance(p_c, e_c, 365)
        res_cal = pd.DataFrame({
            'baseflow_q': bf_c,
            'quickflow_frac': qf_c,
            'recession_7d': rec7_c,
            'recession_30d': rec30_c,
            'api_30': api30_c,
            'wb_90d': wb90_c,
            'wb_365d': wb365_c,
        }, index=full_dates).reindex(dates_raw)
        bf = res_cal['baseflow_q'].to_numpy(dtype='float64')
        qf_frac = res_cal['quickflow_frac'].to_numpy(dtype='float64')
        rec7 = res_cal['recession_7d'].to_numpy(dtype='float64')
        rec30 = res_cal['recession_30d'].to_numpy(dtype='float64')
        api30 = res_cal['api_30'].to_numpy(dtype='float64')
        wb90 = res_cal['wb_90d'].to_numpy(dtype='float64')
        wb365 = res_cal['wb_365d'].to_numpy(dtype='float64')
    else:
        bf, qf_frac = eckhardt_baseflow(q_mid, bfi_max=bfi_max)
        rec7, rec30 = recession_slopes(q_mid)
        api30 = antecedent_precip_index(precip)
        wb90 = rolling_water_balance(precip, pet, 90)
        wb365 = rolling_water_balance(precip, pet, 365)

    # Soil saturation & storage deficit from observed root-zone SM (or observed SMAP fallback).
    # Masking by *_observed row-by-row ensures unobserved/imputed rows never leak into saturation.
    hyd = bsa.station_soil_hydraulics(site_id or '', attrs)
    theta = np.full(len(df), np.nan, dtype='float64')
    if 'sm_rootzone' in df.columns:
        rz = pd.to_numeric(df['sm_rootzone'], errors='coerce').to_numpy(dtype='float64')
        if 'hydro_sm_observed' in df.columns:
            h_obs = pd.to_numeric(df['hydro_sm_observed'], errors='coerce').fillna(0.0).to_numpy() > 0.5
            theta = np.where(h_obs, rz, theta)
        else:
            theta = rz
    if 'soil_moisture' in df.columns:
        sm = pd.to_numeric(df['soil_moisture'], errors='coerce').to_numpy(dtype='float64')
        if 'sm_observed' in df.columns:
            s_obs = pd.to_numeric(df['sm_observed'], errors='coerce').fillna(0.0).to_numpy() > 0.5
            theta = np.where(~np.isfinite(theta) & s_obs, sm, theta)
        else:
            theta = np.where(~np.isfinite(theta), sm, theta)
    theta_valid = np.isfinite(theta) & (theta > 0.0)
    theta_clean = np.where(theta_valid, theta, hyd['theta_fc'])
    eff_sat = bsa.effective_saturation(theta_clean, hyd['theta_wp'], hyd['theta_sat'])
    sat_def = bsa.saturation_deficit_mm(theta_clean, hyd['theta_sat'], depth_mm=1000.0)
    eff_sat = np.where(theta_valid, eff_sat, 0.5)
    sat_def = np.where(theta_valid, sat_def, (hyd['theta_sat'] - hyd['theta_fc']) * 1000.0)

    dates = df['Date'] if 'Date' in df.columns else df.index
    burn_idx = burn_severity_index(dates, site_id, burns=burns)

    out['baseflow_q'] = bf
    out['quickflow_frac'] = qf_frac
    out['recession_7d'] = rec7
    out['recession_30d'] = rec30
    out['api_30'] = api30
    out['wb_90d'] = wb90
    out['wb_365d'] = wb365
    out['sm_effective_sat'] = eff_sat
    out['sm_sat_deficit_mm'] = sat_def
    out['burn_severity_index'] = burn_idx
    return out


PHYSICS_DISTILLED_FEATURES = [
    'temp_mean',
    'temp_range',
    'rain_near',
    'rain_far',
    'snow_basin',
    'swe_basin',
    'melt_potential_idx',
    'rain_on_snow_idx',
    'sm_deep_anom',
]


def _liquid_fraction_c(temp_c: np.ndarray) -> np.ndarray:
    """Smooth rain/snow phase ramp matching `basin_zones.liquid_fraction` (0 C..2 C)."""
    return np.clip((np.asarray(temp_c, dtype='float64') - 0.0) / 2.0, 0.0, 1.0)


def compute_physics_interactions(df: pd.DataFrame,
                                 site_id: Optional[str] = None,
                                 zones: Optional[dict] = None) -> pd.DataFrame:
    """
    Phase B distilled global physics features derived strictly causally from
    daily forcing & state columns (zero US-only dependencies):
      - `temp_mean`, `temp_range` (deg C from GHCND/Open-Meteo tenths deg C)
      - `rain_near`, `rain_far`, `snow_basin` (relative travel-time basin precip,
        never all-zero on small headwaters; falls back smoothly to point precip
        partitioned by `temp_mean` when basin zones are unobserved)
      - `swe_basin` (gridded mid/high SWE mean when observed, else SNOTEL `SWE`)
      - `melt_potential_idx` = max(T_mean, 0) * max(srad, 0) * I(swe_basin > 0)
      - `rain_on_snow_idx`   = rain_basin * max(T_mean, 0) * I(swe_basin > 10 mm)
      - `sm_deep_anom`       = causal expanding standardized deep soil moisture
                               anomaly in [-4, 4] (global deep-storage carryover)
    """
    out = pd.DataFrame(index=df.index)
    n = len(df)
    if n == 0:
        for c in PHYSICS_DISTILLED_FEATURES:
            out[c] = np.zeros(0, dtype='float64')
        return out

    def _col_arr(name: str, default: float = 0.0) -> np.ndarray:
        if name not in df.columns:
            return np.full(n, default, dtype='float64')
        return pd.to_numeric(df[name], errors='coerce').fillna(default).to_numpy(dtype='float64')

    tmin_c = _col_arr('TMIN', 0.0) / 10.0
    tmax_c = _col_arr('TMAX', 0.0) / 10.0
    tmean = 0.5 * (tmin_c + tmax_c)
    trange = np.maximum(tmax_c - tmin_c, 0.0)

    p_pt = np.maximum(_col_arr('precipitation', 0.0), 0.0)
    liq = _liquid_fraction_c(tmean)
    pt_rain = p_pt * liq
    pt_snow = p_pt * (1.0 - liq)

    rain_near = pt_rain.copy()
    rain_far = pt_rain.copy()
    snow_basin = pt_snow.copy()

    if ('basin_precip_observed' in df.columns
            and all(c in df.columns for c in ('rain_local', 'rain_mid', 'rain_far',
                                              'snow_local', 'snow_mid', 'snow_far'))):
        bp_obs = _col_arr('basin_precip_observed', 0.0) > 0.5
        rl = np.maximum(_col_arr('rain_local', 0.0), 0.0)
        rm = np.maximum(_col_arr('rain_mid', 0.0), 0.0)
        rf = np.maximum(_col_arr('rain_far', 0.0), 0.0)
        sl = np.maximum(_col_arr('snow_local', 0.0), 0.0)
        sm_z = np.maximum(_col_arr('snow_mid', 0.0), 0.0)
        sf = np.maximum(_col_arr('snow_far', 0.0), 0.0)

        w_map = basin_precip_weights(site_id, zones=zones)
        if w_map is not None:
            far_w = w_map['mid'] + w_map['far']
            z_near = rl
            z_far = ((w_map['mid'] * rm + w_map['far'] * rf) / far_w) if far_w > 1e-6 else rl
            z_snow = w_map['local'] * sl + w_map['mid'] * sm_z + w_map['far'] * sf
        else:
            has_mid = bp_obs.any() and ((rm[bp_obs] > 0).any() or (sm_z[bp_obs] > 0).any())
            has_far = bp_obs.any() and ((rf[bp_obs] > 0).any() or (sf[bp_obs] > 0).any())
            z_near = rl
            if has_mid and has_far:
                z_far = 0.5 * (rm + rf)
                z_snow = (sl + sm_z + sf) / 3.0
            elif has_mid:
                z_far = rm
                z_snow = 0.5 * (sl + sm_z)
            elif has_far:
                z_far = rf
                z_snow = 0.5 * (sl + sf)
            else:
                z_far = rl
                z_snow = sl
        rain_near = np.where(bp_obs, z_near, rain_near)
        rain_far = np.where(bp_obs, z_far, rain_far)
        snow_basin = np.where(bp_obs, z_snow, snow_basin)

    swe_basin = np.maximum(_col_arr('SWE', 0.0), 0.0)
    if 'swe_mid' in df.columns and 'swe_high' in df.columns:
        smid = np.maximum(_col_arr('swe_mid', 0.0), 0.0)
        shigh = np.maximum(_col_arr('swe_high', 0.0), 0.0)
        g_swe = 0.5 * (smid + shigh)
        if 'gridded_swe_observed' in df.columns:
            gs_obs = _col_arr('gridded_swe_observed', 0.0) > 0.5
            swe_basin = np.where(gs_obs, g_swe, swe_basin)
        else:
            swe_basin = g_swe

    srad = np.maximum(_col_arr('srad', 0.0), 0.0)
    if 'energy_observed' in df.columns:
        en_obs = _col_arr('energy_observed', 0.0) > 0.5
        srad = np.where(en_obs, srad, 0.0)

    warm_c = np.maximum(tmean, 0.0)
    melt_pot = warm_c * srad * (swe_basin > 0.0).astype('float64')
    rain_mean = 0.5 * (rain_near + rain_far)
    ros_idx = rain_mean * warm_c * (swe_basin > 10.0).astype('float64')

    # Strictly causal expanding standardized anomaly of deep soil moisture (100-255 cm)
    sm_deep_anom = np.zeros(n, dtype='float64')
    if 'sm_deep' in df.columns:
        smd = pd.to_numeric(df['sm_deep'], errors='coerce').to_numpy(dtype='float64')
        if 'deep_soil_observed' in df.columns:
            d_obs = pd.to_numeric(df['deep_soil_observed'], errors='coerce').fillna(0.0).to_numpy() > 0.5
            smd = np.where(d_obs, smd, np.nan)
        s = pd.Series(smd, dtype='float64')
        exp_mean = s.expanding(min_periods=14).mean().to_numpy(dtype='float64')
        exp_std = s.expanding(min_periods=14).std().to_numpy(dtype='float64')
        valid = np.isfinite(smd) & np.isfinite(exp_mean)
        denom = np.where(np.isfinite(exp_std), np.maximum(exp_std, 0.02), 0.02)
        sm_deep_anom = np.where(valid, np.clip((smd - exp_mean) / denom, -4.0, 4.0), 0.0)

    out['temp_mean'] = tmean
    out['temp_range'] = trange
    out['rain_near'] = rain_near
    out['rain_far'] = rain_far
    out['snow_basin'] = snow_basin
    out['swe_basin'] = swe_basin
    out['melt_potential_idx'] = melt_pot
    out['rain_on_snow_idx'] = ros_idx
    out['sm_deep_anom'] = sm_deep_anom
    return out


def compute_glacier_melt_index(
    temp_mean_c,
    srad_wm2,
    glacier_pct: float = 0.0,
) -> np.ndarray:
    """
    Causal thermal-radiative glacial ablation proxy (Phase C — Chile/Patagonia):
        G_melt = max(T_mean, 0) * (1 + max(srad, 0) / 250) * (glacier_pct / 100)

    Unlike snowmelt (`melt_potential_idx`), glacial ablation persists through
    late austral summer even after seasonal `swe_basin` hits zero.
    """
    gfrac = float(np.clip(glacier_pct, 0.0, 100.0)) / 100.0
    t_pos = np.maximum(np.nan_to_num(np.asarray(temp_mean_c, dtype='float64'), nan=0.0), 0.0)
    sr_pos = np.maximum(np.nan_to_num(np.asarray(srad_wm2, dtype='float64'), nan=0.0), 0.0)
    return t_pos * (1.0 + sr_pos / 250.0) * gfrac


def compute_spei_proxy(
    precip_mm,
    pet_mm,
    window: int = 90,
    min_baseline_days: int = 60,
) -> np.ndarray:
    """
    Strictly causal Standardized Precipitation-Evapotranspiration Index (SPEI)
    proxy replacing US-only USDM drought severity globally.
    """
    wb = rolling_water_balance(precip_mm, pet_mm, window=int(window))
    n = len(wb)
    if n == 0:
        return np.zeros(0, dtype='float64')
    csum = np.cumsum(wb)
    csum2 = np.cumsum(wb * wb)
    counts = np.arange(1, n + 1, dtype='float64')
    means = csum / counts
    stds = np.sqrt(np.maximum(csum2 / counts - means * means, 0.0))
    valid = (counts >= float(min_baseline_days)) & (stds > 1e-6)
    return np.where(valid, np.clip((wb - means) / np.where(stds > 1e-6, stds, 1.0), -4.0, 4.0), 0.0)


# ---------------------------------------------------------------------------
# Smart Zero-Auth Reservoir Operations Physics
# ---------------------------------------------------------------------------

RESERVOIR_PHYSICS_FEATURES = [
    'reservoir_fill_frac',
    'reservoir_headroom_mm',
    'reservoir_fill_change_7d',
    'reservoir_spill_risk',
    'reservoir_release_mm',
]

# 1 acre-foot = 1233.48183754752 m^3 -> divided by (area_km2 * 1e6 m^2) * 1000 mm/m
AF_TO_MM_PER_KM2 = 1.23348183754752
CFS_TO_MM_DAY_PER_KM2 = 2.446575545


def compute_reservoir_physics(
    df: pd.DataFrame,
    site_id: Optional[str] = None,
    *,
    capacity_af: Optional[float] = None,
    area_km2: Optional[float] = None,
    attrs: Optional[dict] = None,
    mapping_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Strictly causal, scale-invariant reservoir operational state features
    (100% zero-auth, strictly `0.0` on all unregulated basins):

      - `reservoir_fill_frac`      : storage_af / capacity_af in [0, 1.2]
                                     (uses configured capacity from `.github/reservoir_mapping.txt`,
                                     falling back to strictly causal expanding max storage)
      - `reservoir_headroom_mm`    : empty flood pool `max(capacity - storage, 0)` in watershed
                                     runoff depth (mm) — directly comparable to SWE & rain
      - `reservoir_fill_change_7d` : causal 7-day fill slope `d(fill_frac)/dt` (filling vs drawdown)
      - `reservoir_spill_risk`     : `clip(fill_frac - 0.70, 0, 0.5) * (melt_potential_idx + 2 * rain)`
                                     — physics trigger for flood-control spill releases
      - `reservoir_release_mm`     : dam release converted to basin specific discharge (mm/day),
                                     putting releases in exact 1:1 physical units with target streamflow.
    """
    out = pd.DataFrame(index=df.index)
    n = len(df)
    if n == 0:
        for c in RESERVOIR_PHYSICS_FEATURES:
            out[c] = np.zeros(0, dtype='float64')
        return out

    obs = (
        pd.to_numeric(df['reservoir_observed'], errors='coerce').fillna(0.0).to_numpy(dtype='float64') > 0.5
        if 'reservoir_observed' in df.columns else np.zeros(n, dtype=bool)
    )
    has_storage_col = 'reservoir_storage' in df.columns
    has_release_col = 'reservoir_release' in df.columns
    if not obs.any() or (not has_storage_col and not has_release_col):
        for c in RESERVOIR_PHYSICS_FEATURES:
            out[c] = np.zeros(n, dtype='float64')
        return out

    storage = (
        np.maximum(pd.to_numeric(df['reservoir_storage'], errors='coerce').to_numpy(dtype='float64'), 0.0)
        if has_storage_col else np.full(n, np.nan, dtype='float64')
    )
    release = (
        np.maximum(pd.to_numeric(df['reservoir_release'], errors='coerce').to_numpy(dtype='float64'), 0.0)
        if has_release_col else np.full(n, np.nan, dtype='float64')
    )

    cap = capacity_af
    if cap is None and site_id:
        try:
            from data import get_reservoir
            cap = get_reservoir.site_capacity_af(site_id, mapping_path=mapping_path)
        except Exception:
            cap = None

    area = area_km2
    if area is None and site_id:
        try:
            a_map = attrs if attrs is not None else bsa.load_station_attributes()
            area = bsa.station_area_km2(site_id, a_map)
        except Exception:
            area = None

    # Resolve capacity vector (fixed configured capacity, or strictly causal expanding max)
    s_obs_only = np.where(obs & np.isfinite(storage) & (storage > 0.0), storage, np.nan)
    if cap is not None and np.isfinite(cap) and float(cap) > 0.0:
        cap_vec = np.full(n, float(cap), dtype='float64')
    else:
        exp_max = pd.Series(s_obs_only, dtype='float64').expanding(min_periods=1).max().to_numpy(dtype='float64')
        cap_vec = np.where(np.isfinite(exp_max) & (exp_max > 0.0), exp_max, np.nan)

    s_valid = obs & np.isfinite(storage) & np.isfinite(cap_vec) & (cap_vec > 0.0)
    fill_frac = np.where(s_valid, np.clip(storage / np.where(s_valid, cap_vec, 1.0), 0.0, 1.2), 0.0)

    headroom_af = np.where(s_valid, np.maximum(cap_vec - storage, 0.0), 0.0)
    if area is not None and np.isfinite(area) and float(area) > 0.0:
        headroom_mm = headroom_af * (AF_TO_MM_PER_KM2 / float(area))
    else:
        headroom_mm = np.where(s_valid, np.maximum(1.0 - np.minimum(fill_frac, 1.0), 0.0) * 100.0, 0.0)

    # Strictly causal 7-day fill fraction slope (1/day) on observed reservoir days
    fill_chg = np.zeros(n, dtype='float64')
    for t in range(1, n):
        if not s_valid[t]:
            continue
        k = min(t, 7)
        if s_valid[t - k]:
            fill_chg[t] = (fill_frac[t] - fill_frac[t - k]) / float(k)
        else:
            lo = max(0, t - 7)
            prev = np.flatnonzero(s_valid[lo:t])
            if len(prev):
                j = lo + int(prev[0])
                fill_chg[t] = (fill_frac[t] - fill_frac[j]) / float(t - j)
    fill_chg = np.clip(fill_chg, -0.25, 0.25)

    # Spill risk: full reservoir (>70%) interacting with active snowmelt or rain
    if 'melt_potential_idx' in df.columns:
        melt = np.maximum(pd.to_numeric(df['melt_potential_idx'], errors='coerce').fillna(0.0).to_numpy(dtype='float64'), 0.0)
    elif 'TMAX' in df.columns:
        melt = np.maximum(pd.to_numeric(df['TMAX'], errors='coerce').fillna(0.0).to_numpy(dtype='float64') / 10.0, 0.0)
    else:
        melt = np.zeros(n, dtype='float64')
    if 'rain_near' in df.columns:
        rain = np.maximum(pd.to_numeric(df['rain_near'], errors='coerce').fillna(0.0).to_numpy(dtype='float64'), 0.0)
    elif 'precipitation' in df.columns:
        rain = np.maximum(pd.to_numeric(df['precipitation'], errors='coerce').fillna(0.0).to_numpy(dtype='float64'), 0.0)
    else:
        rain = np.zeros(n, dtype='float64')
    spill_risk = np.where(s_valid, np.clip(fill_frac - 0.70, 0.0, 0.50) * (melt + 2.0 * rain), 0.0)

    # Scale-invariant specific release (mm/day when area known, else dimensionless Q ratio)
    r_valid = obs & np.isfinite(release)
    if area is not None and np.isfinite(area) and float(area) > 0.0:
        rel_mm = np.where(r_valid, release * (CFS_TO_MM_DAY_PER_KM2 / float(area)), 0.0)
    else:
        q_ref = np.ones(n, dtype='float64')
        if 'Max Flow' in df.columns:
            qm = pd.to_numeric(df['Max Flow'], errors='coerce').fillna(1.0).to_numpy(dtype='float64')
            q_ref = np.maximum(qm, 1.0)
        rel_mm = np.where(r_valid, np.clip(release / q_ref, 0.0, 5.0), 0.0)

    out['reservoir_fill_frac'] = fill_frac
    out['reservoir_headroom_mm'] = headroom_mm
    out['reservoir_fill_change_7d'] = fill_chg
    out['reservoir_spill_risk'] = spill_risk
    out['reservoir_release_mm'] = rel_mm
    return out


