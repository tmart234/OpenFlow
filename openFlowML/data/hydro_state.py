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
    lies in [0, 1].
    """
    q = np.maximum(np.asarray(flow, dtype='float64'), 0.0)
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
            bf[t] = bf[t - 1]
            continue
        bt = c1 * bf[t - 1] + c2 * qt
        bf[t] = min(max(bt, 0.0), qt)

    qf_frac = np.where(q > 1e-6, np.clip((q - bf) / np.maximum(q, 1e-6), 0.0, 1.0), 0.0)
    return bf, qf_frac


def recession_slopes(flow) -> Tuple[np.ndarray, np.ndarray]:
    """
    Causal 7-day and 30-day log-flow slopes (1/day):
        slope_k(t) = (log1p(Q_t) - log1p(Q_{t-k})) / k.
    Positive during rising limbs / spring melt; negative during recession.
    """
    q = np.maximum(np.asarray(flow, dtype='float64'), 0.0)
    n = len(q)
    if n == 0:
        return np.zeros(0, dtype='float64'), np.zeros(0, dtype='float64')
    log_q = np.log1p(np.where(np.isfinite(q), q, 0.0))

    def _slope(lag: int) -> np.ndarray:
        out = np.zeros(n, dtype='float64')
        for t in range(1, n):
            k = min(t, lag)
            out[t] = (log_q[t] - log_q[t - k]) / float(k)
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
                        burns: Optional[dict] = None) -> pd.DataFrame:
    """
    Compute all 10 Phase 7 causal hydrological state columns onto a copy of `df`
    (expected sorted daily frame with Date, Min Flow, Max Flow, precipitation,
    and optional pet, sm_rootzone, soil_moisture).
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
    bf, qf_frac = eckhardt_baseflow(q_mid, bfi_max=bfi_max)
    rec7, rec30 = recession_slopes(q_mid)

    # Prefer basin-mean total precip (rain + snow across local/mid/far) when observed,
    # falling back cleanly to point precipitation.
    precip = pd.to_numeric(df.get('precipitation', 0.0), errors='coerce').fillna(0.0).to_numpy(dtype='float64')
    if ('basin_precip_observed' in df.columns
            and all(c in df.columns for c in ('rain_local', 'rain_mid', 'rain_far',
                                              'snow_local', 'snow_mid', 'snow_far'))):
        bp_obs = pd.to_numeric(df['basin_precip_observed'], errors='coerce').fillna(0.0).to_numpy() > 0.5
        bp_tot = (
            pd.to_numeric(df['rain_local'], errors='coerce').fillna(0.0)
            + pd.to_numeric(df['rain_mid'], errors='coerce').fillna(0.0)
            + pd.to_numeric(df['rain_far'], errors='coerce').fillna(0.0)
            + pd.to_numeric(df['snow_local'], errors='coerce').fillna(0.0)
            + pd.to_numeric(df['snow_mid'], errors='coerce').fillna(0.0)
            + pd.to_numeric(df['snow_far'], errors='coerce').fillna(0.0)
        ).to_numpy(dtype='float64') / 3.0
        precip = np.where(bp_obs, bp_tot, precip)

    if 'pet' in df.columns and 'energy_observed' in df.columns:
        en_obs = pd.to_numeric(df['energy_observed'], errors='coerce').fillna(0.0).to_numpy() > 0.5
        pet_raw = pd.to_numeric(df['pet'], errors='coerce').fillna(0.0).to_numpy(dtype='float64')
        pet = np.where(en_obs, pet_raw, 0.0)
    elif 'pet' in df.columns:
        pet = pd.to_numeric(df['pet'], errors='coerce').fillna(0.0).to_numpy(dtype='float64')
    else:
        pet = np.zeros(len(df), dtype='float64')

    api30 = antecedent_precip_index(precip)
    wb90 = rolling_water_balance(precip, pet, 90)
    wb365 = rolling_water_balance(precip, pet, 365)

    # Soil saturation & storage deficit from continuous root-zone SM (or SMAP fallback).
    hyd = bsa.station_soil_hydraulics(site_id or '', attrs)
    if 'sm_rootzone' in df.columns and ('hydro_sm_observed' not in df.columns
                                        or (pd.to_numeric(df['hydro_sm_observed'], errors='coerce').fillna(0) > 0.5).any()):
        theta = pd.to_numeric(df['sm_rootzone'], errors='coerce').to_numpy(dtype='float64')
    elif 'soil_moisture' in df.columns:
        theta = pd.to_numeric(df['soil_moisture'], errors='coerce').to_numpy(dtype='float64')
    else:
        theta = np.full(len(df), hyd['theta_fc'], dtype='float64')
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
