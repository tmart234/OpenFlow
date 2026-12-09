"""
Station-aware window construction for sequence-to-sequence streamflow forecasting.

The single most important invariant this module enforces is the one that broke
the old pipeline: **flow values never appear in the decoder window**. The
encoder sees the full history (flow + temperature + SWE + calendar); the
decoder sees only features available at forecast time (forecast temperature
and the calendar). The target is the flow during the decoder days.

Other invariants this module is responsible for:
  - windows are built PER STATION; a sample never spans two stations
  - rows must be on a regular daily index; a window with any internal NaN
    in any of its features or targets is dropped (gap-aware)
  - each sample carries its anchor date so the chronological train/val/test
    split (with an embargo gap >= horizon) can be done correctly
"""

import logging
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Encoder window: everything we know up to the prediction time.
#   flow (observations); SWE -- snowpack drives snowmelt-fed runoff in CO;
#   precipitation -- recent rainfall on the basin, the second-most-important
#   short-horizon driver of stream rise after temperature-driven snowmelt;
#   soil_moisture (SMAP L3 enhanced) -- antecedent wetness gates infiltration
#   vs runoff; sm_observed -- 1 = real / short-gap-interpolated SMAP, 0 =
#   imputed via combine_data's median fallback; drought_index (USDM) -- HUC8
#   drought intensity 0..500; reservoir_storage / reservoir_release (USBR
#   RISE) -- upstream regulation state for regulated rivers, defaults to 0
#   for unmapped (unregulated) stations; reservoir_observed -- 1 when the
#   station actually has reservoir data, 0 when it's the unregulated default.
#   upstream_flow -- routed daily inflow from the station's upstream gauges
#   (data/get_upstream.py: sum_i weight_i * Q_i(d - lag_i)); this is how the
#   model sees a flood wave that is still upstream, which local weather and
#   the station's own history cannot show; upstream_observed -- 1 when the
#   station has upstream gauges and that day's routed value is real, 0 for
#   the placeholder (stations without upstream gauges, data gaps).
#   rain_/snow_{local,mid,far} -- basin-mean daily rain and snowfall (water
#   equivalent) over the station's contributing area, split into river-
#   distance zones (data/basin_zones.py): rain near the gauge arrives within a
#   day, rain on the headwaters days later, and snow is stored rather than
#   run off. The point `precipitation` (nearest rain gauge) stays as a
#   fallback; basin_precip_observed -- 1 when the zone values are real.
BASIN_PRECIP_FEATURES = ['rain_local', 'rain_mid', 'rain_far',
                         'snow_local', 'snow_mid', 'snow_far']
ENERGY_FEATURES = ['srad', 'pet', 'vpd']
INTENSITY_FEATURES = ['precip_max1h', 'precip_max3h', 'precip_wet_hours']
HYDRO_SM_FEATURES = ['sm_surface', 'sm_rootzone']
DEEP_SOIL_FEATURES = ['sm_deep', 'soil_temp_surf', 'soil_frozen_frac']
GRIDDED_SWE_FEATURES = ['swe_low', 'swe_mid', 'swe_high',
                        'delta_swe_mid', 'delta_swe_high']
HYDRO_STATE_FEATURES = [
    'baseflow_q', 'quickflow_frac', 'recession_7d', 'recession_30d',
    'api_30', 'wb_90d', 'wb_365d', 'sm_effective_sat', 'sm_sat_deficit_mm',
    'burn_severity_index',
]
GROUNDWATER_FEATURES = ['gw_storage_index']
ENSEMBLE_SPREAD_FEATURES = ['precip_ens_std', 'precip_ens_p90', 'temp_ens_std']

# Phase 8 Dual-Clock Seasonal Encoder: 36 x 10-day causal block means (~360 days)
# giving the encoder full water-year snowpack, aquifer, and soil carryover context.
SEASONAL_STEPS = 36
SEASONAL_BLOCK_DAYS = 10
SEASONAL_FEATURES = [
    'Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'precipitation',
    'SWE', 'sm_rootzone', 'sm_deep', 'baseflow_q', 'wb_90d',
]

ENCODER_FEATURES = ['Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'precipitation',
                    'SWE', 'soil_moisture', 'sm_observed',
                    'drought_index',
                    'reservoir_storage', 'reservoir_release', 'reservoir_observed',
                    'upstream_flow', 'upstream_observed',
                    *BASIN_PRECIP_FEATURES, 'basin_precip_observed',
                    *ENERGY_FEATURES, 'energy_observed',
                    *INTENSITY_FEATURES, 'precip_intensity_observed',
                    *HYDRO_SM_FEATURES, 'hydro_sm_observed',
                    *DEEP_SOIL_FEATURES, 'deep_soil_observed',
                    *GRIDDED_SWE_FEATURES, 'gridded_swe_observed',
                    *HYDRO_STATE_FEATURES,
                    *GROUNDWATER_FEATURES, 'gw_observed',
                    'prior_flow', 'prior_observed',
                    'doy_sin', 'doy_cos']
# Decoder window: ONLY features available at forecast time. No flow (that's
# what we're predicting), no SWE / no soil_moisture / no drought / no
# reservoir state (none of these have a skillful 14-day forecast available).
# Precipitation IS forecast-available -- Open-Meteo (and the NWS/NOAA QPF
# layer behind it) ships a 14-day daily precipitation_sum that get_forecast.py
# fetches at inference time, so it goes in the decoder window.
#
# Upstream flow is also forecast-available: routed with a travel-time lag, the
# first min(lag_days) decoder days are ALREADY OBSERVED upstream, and the NWS
# River Forecast Center publishes ~5-day flow forecasts at the upstream gauges
# after that. So decoder day d carries the routed upstream value for d <=
# upstream_known_days (per station, see get_upstream.known_days) and HOLDS the
# last known value after that; `upstream_known` (0/1, built per window here,
# not a dataset column) tells the model which days are real vs held.
#
# Basin zone rain/snow are forecast-available too, from NWS gridpoint QPF,
# which reaches ~7 days: decoder days d < BASIN_PRECIP_KNOWN_DAYS carry the
# value, later days are 0.0 (the scaled mean) with basin_precip_known = 0.
#
# Phase 1-3 forecast-available decoder additions:
#   - srad / pet / vpd + energy_known: radiation & evaporative melt energy
#   - precip_max1h / precip_max3h / precip_wet_hours + precip_intensity_known:
#     convective vs stratiform storm intensity (critical for Aug-Oct monsoons)
#   - precip_ens_std / precip_ens_p90 / temp_ens_std + ens_spread_known:
#     weather forecast uncertainty from GEFS reforecasts / Open-Meteo ensemble
#   - forcing_is_forecast (0 = observed weather, 1 = real archived/live forecast)
#     and lead_day_norm ((d + 1) / decoder_days) so the decoder discounts noisy
#     long-lead QPF appropriately
#   - prior_flow / prior_known / prior_change: NWS RFC + NOAA NWM v3 forecast
#     prior capturing dam releases and physical snowmelt/routing guidance
DECODER_FEATURES = ['TMIN', 'TMAX', 'precipitation',
                    'upstream_flow', 'upstream_known', 'upstream_change',
                    *BASIN_PRECIP_FEATURES, 'basin_precip_known',
                    *ENERGY_FEATURES, 'energy_known',
                    *INTENSITY_FEATURES, 'precip_intensity_known',
                    *ENSEMBLE_SPREAD_FEATURES, 'ens_spread_known',
                    'forcing_is_forecast', 'lead_day_norm',
                    'prior_flow', 'prior_known', 'prior_change',
                    'doy_sin', 'doy_cos']
# Decoder features built per window rather than read from a dataset column.
WINDOW_BUILT_DECODER_FEATURES = [
    'upstream_known', 'upstream_change', 'basin_precip_known',
    'energy_known', 'precip_intensity_known',
    *ENSEMBLE_SPREAD_FEATURES, 'ens_spread_known',
    'forcing_is_forecast', 'lead_day_norm',
    'prior_known', 'prior_change',
]
# Phase 1-7 auxiliary dataset columns that default cleanly to 0.0 when absent
# from legacy datasets or minimal synthetic fixtures (Phase 0 columns remain
# strictly required).
OPTIONAL_DATASET_FEATURES = [
    *ENERGY_FEATURES, 'energy_observed',
    *INTENSITY_FEATURES, 'precip_intensity_observed',
    *HYDRO_SM_FEATURES, 'hydro_sm_observed',
    *DEEP_SOIL_FEATURES, 'deep_soil_observed',
    *GRIDDED_SWE_FEATURES, 'gridded_swe_observed',
    *HYDRO_STATE_FEATURES,
    *GROUNDWATER_FEATURES, 'gw_observed',
    'prior_flow', 'prior_observed',
]
BASIN_PRECIP_KNOWN_DAYS = 7
ENERGY_KNOWN_DAYS = 14
PRECIP_INTENSITY_KNOWN_DAYS = 7
PRIOR_KNOWN_DAYS = 10
# Per-station column (unscaled int) giving how many leading decoder days have
# a known upstream value. Missing column == 0 (no upstream gauges).
UPSTREAM_KNOWN_DAYS_COLUMN = 'upstream_known_days'
# Target: log-z-scored flow during the decoder days. Both columns are already
# log1p-transformed and z-scored by normalize_data, so MSE/Huber here behaves.
TARGET_FEATURES = ['Min Flow', 'Max Flow']

ENCODER_DAYS = 60
DECODER_DAYS = 14


@dataclass
class WindowedSample:
    encoder_X: np.ndarray           # (encoder_days, |encoder_features|)
    decoder_X: np.ndarray           # (decoder_days, |decoder_features|)
    target_Y: np.ndarray            # (decoder_days, |target_features|)
    # The last encoder-day flow values, in the same log-z-scored space as the
    # target. The Phase 3 model is wired as a residual forecaster -- it
    # predicts `delta = target - persistence_anchor` and reconstructs
    # `prediction = persistence_anchor + delta` internally, so its worst case
    # is the persistence baseline.
    persistence_anchor: np.ndarray  # (|target_features|,)
    station_idx: int
    basin_idx: int
    site_id: str
    anchor_date: pd.Timestamp       # first day of the encoder window
    static_X: Optional[np.ndarray] = None    # optional (|static_features|,) Phase 5 attributes
    seasonal_X: Optional[np.ndarray] = None  # optional (seasonal_steps, |seasonal_features|) Phase 8 Dual-Clock


def upstream_decoder_window(future_values: np.ndarray,
                            future_observed: np.ndarray,
                            known_days: int,
                            last_value: float,
                            last_observed: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decoder-window upstream inputs for one forecast.

    future_values / future_observed: the routed upstream_flow (scaled) and its
    upstream_observed indicator for each decoder day. For day d (0-based):
      - d < known_days and observed  -> use the value, upstream_known = 1
      - otherwise                    -> hold the last known value (starting
                                        from the last encoder day), known = 0
    This is THE rule inference must reproduce (docs/INFERENCE.md); keep it the
    single implementation both training and flow_forecast.py call.
    """
    n = len(future_values)
    values = np.empty(n, dtype=float)
    known = np.zeros(n, dtype=float)
    hold = float(last_value) if last_observed else 0.0
    for d in range(n):
        if d < known_days and future_observed[d] >= 0.5 and np.isfinite(future_values[d]):
            values[d] = future_values[d]
            known[d] = 1.0
            hold = values[d]
        else:
            values[d] = hold
    return values, known


def _inv_scaled(z, params: dict) -> np.ndarray:
    """Invert a single column's scaler params back to non-negative raw units."""
    x = np.asarray(z, dtype=float) * float(params['scale']) + float(params['mean'])
    if params.get('transform') == 'log1p':
        return np.maximum(np.expm1(np.clip(x, -10.0, 20.0)), 0.0)
    return np.maximum(x, 0.0)


def _scale_value(raw: float, params: dict) -> float:
    """Scale a single raw value with persisted scaler params."""
    x = float(raw)
    if params.get('transform') == 'log1p':
        x = float(np.log1p(max(x, 0.0)))
    return (x - float(params['mean'])) / max(float(params['scale']), 1e-8)


def upstream_change(values: np.ndarray, known: np.ndarray, last_value: float,
                    last_observed: float = 1.0, *,
                    hold_beyond_known: bool = True,
                    scalers: Optional[dict] = None,
                    anchor_flow_scaled: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Decoder `upstream_change`: expected log-flow change from routed upstream
    inflow relative to the last encoder day.

    When `scalers` (with 'Min Flow', 'Max Flow', 'upstream_flow') and
    `anchor_flow_scaled` (the last encoder day's scaled [Min Flow, Max Flow])
    are provided, computes the physically consistent additive mass-balance
    change in scaled log-flow units:
        (log1p(max(q0 + u_dec - u0, 0)) - log1p(max(q0, 0))) / flow_scale
    Otherwise falls back to `values - last_value` in scaled space.

    By default (`hold_beyond_known=True`) the last known change is held past
    `known_days` (matching `upstream_decoder_window` and removing the Day K+1
    zero-cliff). Pass `hold_beyond_known=False` only for legacy releases
    trained before this fix.
    """
    values = np.asarray(values, dtype=float)
    known = np.asarray(known, dtype=float) >= 0.5
    if not last_observed or not np.isfinite(last_value):
        return np.zeros_like(values)
    if (scalers and anchor_flow_scaled is not None
            and all(k in scalers for k in ('Min Flow', 'Max Flow', 'upstream_flow'))):
        anchor = np.asarray(anchor_flow_scaled, dtype=float)
        if anchor.size >= 2 and np.isfinite(anchor[:2]).all():
            u_dec = _inv_scaled(values, scalers['upstream_flow'])
            u0 = float(_inv_scaled(float(last_value), scalers['upstream_flow']))
            q0_min = float(_inv_scaled(anchor[0], scalers['Min Flow']))
            q0_max = float(_inv_scaled(anchor[1], scalers['Max Flow']))
            q0_mid = 0.5 * (q0_min + q0_max)
            flow_scale = 0.5 * (float(scalers['Min Flow']['scale'])
                                + float(scalers['Max Flow']['scale']))
            delta = (np.log1p(np.maximum(q0_mid + (u_dec - u0), 0.0))
                     - np.log1p(max(q0_mid, 0.0))) / max(flow_scale, 1e-8)
            return delta if hold_beyond_known else np.where(known, delta, 0.0)
    diff = values - float(last_value)
    return diff if hold_beyond_known else np.where(known, diff, 0.0)


def masked_decoder_window(values: np.ndarray, observed: np.ndarray,
                          known_days: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generic forecast-horizon mask for multi-column decoder feature blocks
    (basin precip, radiation/PET/VPD energy, sub-daily rainfall intensity).
    Day d keeps its values (known = 1) when d < known_days and observed;
    otherwise values become 0.0 (scaled mean) and known = 0.
    """
    values = np.asarray(values, dtype=float)
    observed = np.asarray(observed, dtype=float)
    finite_rows = np.isfinite(values).all(axis=1) if values.ndim == 2 else np.isfinite(values)
    known = (np.arange(len(values)) < known_days) & (observed >= 0.5) & finite_rows
    if values.ndim == 2:
        return np.where(known[:, None], values, 0.0), known.astype(float)
    return np.where(known, values, 0.0), known.astype(float)


def basin_precip_decoder_window(values: np.ndarray, observed: np.ndarray,
                                known_days: int = BASIN_PRECIP_KNOWN_DAYS) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decoder-window basin precip inputs for one forecast. values[H, 6] are
    the scaled zone rain/snow per decoder day, observed[H] their indicator.
    Day d keeps its values (known = 1) when d < known_days and observed;
    otherwise the values become 0.0 (scaled mean) and known = 0. The single
    implementation shared by training and inference (docs/INFERENCE.md).
    """
    return masked_decoder_window(values, observed, known_days)


def prior_decoder_window(future_values: np.ndarray,
                         future_observed: np.ndarray,
                         last_value: float,
                         last_observed: float = 0.0,
                         known_days: int = PRIOR_KNOWN_DAYS) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decoder-window physics/operator prior (NWS RFC / NOAA NWM v3) inputs:
    returns (prior_flow, prior_known, prior_change). Holds the last known prior
    past `known_days`; `prior_change` is relative to the anchor day's prior
    (or day 0 prior when the anchor day had no prior observation).
    """
    vals, known = upstream_decoder_window(
        future_values, future_observed, known_days, last_value, last_observed)
    if last_observed >= 0.5 and np.isfinite(last_value):
        ref = float(last_value)
        chg = vals - ref
    elif (known >= 0.5).any():
        first_idx = int(np.argmax(known >= 0.5))
        ref = float(vals[first_idx])
        chg = np.where(np.arange(len(vals)) >= first_idx, vals - ref, 0.0)
    else:
        vals = np.zeros_like(vals)
        chg = np.zeros_like(vals)
    return vals, known, chg


def scale_ensemble_spread(precip_ens_std: float, precip_ens_p90: float,
                          temp_ens_std: float, scalers: Optional[dict]) -> Tuple[float, float, float]:
    """
    Scale weather ensemble uncertainty features onto the model's normalized
    coordinate system using the existing precipitation and TMAX scalers.
    Shared by windowing.py (training) and ml_inference.py (live inference).
    """
    p_sc = (scalers or {}).get('precipitation') or {'mean': 0.0, 'scale': 1.0, 'transform': 'log1p'}
    t_sc = (scalers or {}).get('TMAX') or {'mean': 0.0, 'scale': 100.0, 'transform': 'identity'}
    p_scale = max(float(p_sc.get('scale', 1.0)), 1e-6)
    p_mean = float(p_sc.get('mean', 0.0))
    t_scale = max(float(t_sc.get('scale', 100.0)), 1e-6)
    p_std_s = float(np.log1p(max(float(precip_ens_std), 0.0))) / p_scale
    p_p90_s = (float(np.log1p(max(float(precip_ens_p90), 0.0))) - p_mean) / p_scale
    t_std_s = max(float(temp_ens_std), 0.0) / t_scale
    return p_std_s, p_p90_s, t_std_s


def _index_reforecast_for_site(forecast_table: Optional[pd.DataFrame], site_id: str) -> dict:
    """Index a station's archived weather forecasts by (issue_date, lead_day)."""
    if forecast_table is None or forecast_table.empty:
        return {}
    sub = forecast_table[forecast_table['site_id'] == site_id]
    if sub.empty:
        return {}
    out = {}
    for row in sub.to_dict('records'):
        key = (pd.Timestamp(row['issue_date']).normalize(), int(row['lead_day']))
        out[key] = row
    return out


def apply_reforecast_to_window(dec: np.ndarray, issue_date: pd.Timestamp,
                               site_lookup: dict, scalers: Optional[dict],
                               dec_features: List[str] = DECODER_FEATURES) -> np.ndarray:
    """
    Replace decoder weather features on days where an archived real forecast
    exists for `(issue_date, lead_day)` and populate ensemble spread +
    `forcing_is_forecast = 1.0`. Pure helper shared with tests.
    """
    if not site_lookup or not scalers:
        return dec
    issue = pd.Timestamp(issue_date).normalize()
    f_idx = {name: i for i, name in enumerate(dec_features)}
    for d in range(len(dec)):
        row = site_lookup.get((issue, d + 1))
        if row is None:
            continue
        replaced_any = False
        for fc_col, dec_col in (('fc_TMIN', 'TMIN'), ('fc_TMAX', 'TMAX'),
                                ('fc_precipitation', 'precipitation'), ('fc_srad', 'srad')):
            val = row.get(fc_col)
            if (dec_col in f_idx and dec_col in scalers
                    and val is not None and np.isfinite(val)):
                dec[d, f_idx[dec_col]] = _scale_value(float(val), scalers[dec_col])
                replaced_any = True
        if replaced_any and 'forcing_is_forecast' in f_idx:
            dec[d, f_idx['forcing_is_forecast']] = 1.0
        p_std = row.get('precip_ens_std')
        p_p90 = row.get('precip_ens_p90')
        t_std = row.get('temp_ens_std')
        if (all(c in f_idx for c in ENSEMBLE_SPREAD_FEATURES)
                and p_std is not None and p_p90 is not None and t_std is not None
                and np.isfinite(p_std) and np.isfinite(p_p90) and np.isfinite(t_std)):
            s_pstd, s_pp90, s_tstd = scale_ensemble_spread(p_std, p_p90, t_std, scalers)
            dec[d, f_idx['precip_ens_std']] = s_pstd
            dec[d, f_idx['precip_ens_p90']] = s_pp90
            dec[d, f_idx['temp_ens_std']] = s_tstd
            if 'ens_spread_known' in f_idx:
                dec[d, f_idx['ens_spread_known']] = 1.0
    return dec


# Core columns that dead-channel pruning never removes.
_PRUNE_PROTECTED = {
    'Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'precipitation',
    'doy_sin', 'doy_cos', 'lead_day_norm',
}

# Mapping from OPENFLOW_DISABLE_<SOURCE> tokens to the columns owned by that source.
_SOURCE_COLUMN_GROUPS = {
    'SMAP': ('soil_moisture', 'sm_observed'),
    'DROUGHT': ('drought_index',),
    'RESERVOIR': ('reservoir_storage', 'reservoir_release', 'reservoir_observed'),
    'UPSTREAM': ('upstream_flow', 'upstream_observed', 'upstream_known', 'upstream_change'),
    'BASIN_PRECIP': (*BASIN_PRECIP_FEATURES, 'basin_precip_observed', 'basin_precip_known'),
    'ENERGY': (*ENERGY_FEATURES, 'energy_observed', 'energy_known'),
    'HYDRO_FORCING': (*INTENSITY_FEATURES, 'precip_intensity_observed', 'precip_intensity_known',
                      *HYDRO_SM_FEATURES, 'hydro_sm_observed',
                      *DEEP_SOIL_FEATURES, 'deep_soil_observed'),
    'GRIDDED_SWE': (*GRIDDED_SWE_FEATURES, 'gridded_swe_observed'),
    'GROUNDWATER': (*GROUNDWATER_FEATURES, 'gw_observed'),
    'PRIOR': ('prior_flow', 'prior_observed', 'prior_known', 'prior_change'),
}

# Paired indicators/window flags dropped whenever ALL numeric columns in a group are dead.
_NUMERIC_GROUP_AUX = (
    (('soil_moisture',), ('sm_observed',)),
    (('reservoir_storage', 'reservoir_release'), ('reservoir_observed',)),
    (('upstream_flow',), ('upstream_observed', 'upstream_known', 'upstream_change')),
    (tuple(BASIN_PRECIP_FEATURES), ('basin_precip_observed', 'basin_precip_known')),
    (tuple(ENERGY_FEATURES), ('energy_observed', 'energy_known')),
    (tuple(INTENSITY_FEATURES), ('precip_intensity_observed', 'precip_intensity_known')),
    (tuple(HYDRO_SM_FEATURES), ('hydro_sm_observed',)),
    (tuple(DEEP_SOIL_FEATURES), ('deep_soil_observed',)),
    (tuple(GRIDDED_SWE_FEATURES), ('gridded_swe_observed',)),
    (tuple(GROUNDWATER_FEATURES), ('gw_observed',)),
    (('prior_flow',), ('prior_observed', 'prior_known', 'prior_change')),
)


def prune_dead_features(encoder_features: List[str],
                        decoder_features: List[str],
                        scalers: Optional[dict] = None,
                        disabled_sources: Optional[List[str]] = None,
                        real_forecast_training: bool = True) -> Tuple[List[str], List[str], List[str]]:
    """
    Phase 6 dead-channel pruning: remove constant-zero (mean == 0.0, scale == 1.0)
    or explicitly disabled feature groups from encoder & decoder feature lists
    before building windows / compiling the model so LSTMs never waste weights
    or risk train/inference drift on dead channels.

    Returns `(pruned_encoder_features, pruned_decoder_features, dropped_features)`.
    """
    drop = set()
    for src in (disabled_sources or ()):
        drop.update(_SOURCE_COLUMN_GROUPS.get(str(src).upper(), ()))

    if not real_forecast_training:
        drop.update(ENSEMBLE_SPREAD_FEATURES)
        drop.update(('ens_spread_known', 'forcing_is_forecast'))

    if scalers:
        def _dead(col: str) -> bool:
            if col in _PRUNE_PROTECTED:
                return False
            p = scalers.get(col)
            if not isinstance(p, dict):
                return False
            return float(p.get('mean', 1.0)) == 0.0 and float(p.get('scale', 0.0)) == 1.0

        for col in set(encoder_features) | set(decoder_features):
            if _dead(col):
                drop.add(col)

        for num_cols, aux_cols in _NUMERIC_GROUP_AUX:
            if all(c in drop for c in num_cols):
                drop.update(aux_cols)

    drop -= _PRUNE_PROTECTED
    pruned_enc = [c for c in encoder_features if c not in drop]
    pruned_dec = [c for c in decoder_features if c not in drop]
    dropped = sorted((set(encoder_features) | set(decoder_features)) - (set(pruned_enc) | set(pruned_dec)))
    return pruned_enc, pruned_dec, dropped


def build_seasonal_blocks(mat: np.ndarray, end_idx: int,
                          steps: int = SEASONAL_STEPS,
                          block_days: int = SEASONAL_BLOCK_DAYS) -> np.ndarray:
    """
    Phase 8 Dual-Clock causal seasonal summary: pool `mat` `(N_days, F_s)` into
    `steps` contiguous `block_days`-day mean blocks ending at `end_idx`
    (inclusive, covering `steps * block_days` days = ~1 water year).

    Early windows near the start of a station's record are causally edge-padded
    from available leading rows (zero future leakage, zero dropped windows).
    """
    n_cols = mat.shape[1]
    out = np.empty((steps, n_cols), dtype='float32')
    for b in range(steps):
        hi = end_idx - (steps - 1 - b) * block_days
        lo = hi - block_days + 1
        if hi < 0:
            out[b] = mat[0]
        else:
            seg = mat[max(0, lo):hi + 1]
            out[b] = np.nanmean(seg, axis=0)
    return out


@dataclass
class SplitWindows:
    train: List[WindowedSample]
    val: List[WindowedSample]
    test: List[WindowedSample]


def _build_windows_for_station(station_df: pd.DataFrame,
                               encoder_days: int,
                               decoder_days: int,
                               scalers: Optional[dict] = None,
                               hold_upstream_beyond_known: bool = True,
                               forecast_table: Optional[pd.DataFrame] = None,
                               static_vector: Optional[np.ndarray] = None,
                               encoder_features: Optional[List[str]] = None,
                               decoder_features: Optional[List[str]] = None,
                               seasonal_features: Optional[List[str]] = None,
                               seasonal_steps: int = SEASONAL_STEPS,
                               seasonal_block_days: int = SEASONAL_BLOCK_DAYS) -> List[WindowedSample]:
    """
    Slide windows over a single station's contiguous daily series.

    The caller is responsible for passing one station's data at a time so this
    function never produces a sample spanning two stations.
    """
    df = station_df.sort_values('Date').reset_index(drop=True)
    total = encoder_days + decoder_days
    samples: List[WindowedSample] = []
    if len(df) < total:
        return samples

    enc_features = list(encoder_features) if encoder_features is not None else list(ENCODER_FEATURES)
    dec_features = list(decoder_features) if decoder_features is not None else list(DECODER_FEATURES)
    seas_features = list(seasonal_features) if seasonal_features else None

    # Default absent Phase 1-7 optional dataset columns to 0.0 (unobserved).
    for col in OPTIONAL_DATASET_FEATURES:
        if col not in df.columns:
            df[col] = 0.0

    dates = pd.to_datetime(df['Date']).to_numpy()
    # If two consecutive rows are not exactly one day apart the station has a
    # hole; we use this to reject any window straddling that hole.
    day_gaps = np.diff(dates).astype('timedelta64[D]').astype(int)

    enc_matrix = df[enc_features].to_numpy(dtype=float)
    dec_frame = df.reindex(columns=dec_features)
    for col in WINDOW_BUILT_DECODER_FEATURES:
        if col in dec_frame.columns:
            dec_frame[col] = 0.0
    dec_matrix = dec_frame.to_numpy(dtype=float)

    seas_matrix = None
    if seas_features:
        seas_frame = df.reindex(columns=seas_features, fill_value=0.0)
        seas_matrix = seas_frame.to_numpy(dtype=float)

    has_up = ('upstream_flow' in dec_features and 'upstream_known' in dec_features)
    if has_up:
        up_values = df['upstream_flow'].to_numpy(dtype=float)
        up_observed = df['upstream_observed'].to_numpy(dtype=float)
        known_days = (int(df[UPSTREAM_KNOWN_DAYS_COLUMN].iloc[0])
                      if UPSTREAM_KNOWN_DAYS_COLUMN in df.columns else 0)
        dec_up_col = dec_features.index('upstream_flow')
        dec_known_col = dec_features.index('upstream_known')
        dec_change_col = dec_features.index('upstream_change') if 'upstream_change' in dec_features else None

    has_bp = (all(c in dec_features for c in BASIN_PRECIP_FEATURES)
              and 'basin_precip_known' in dec_features)
    if has_bp:
        bp_cols = [dec_features.index(c) for c in BASIN_PRECIP_FEATURES]
        bp_known_col = dec_features.index('basin_precip_known')
        bp_observed = df['basin_precip_observed'].to_numpy(dtype=float)

    has_en = (all(c in dec_features for c in ENERGY_FEATURES)
              and 'energy_known' in dec_features)
    if has_en:
        en_cols = [dec_features.index(c) for c in ENERGY_FEATURES]
        en_known_col = dec_features.index('energy_known')
        en_observed = df['energy_observed'].to_numpy(dtype=float)

    has_int = (all(c in dec_features for c in INTENSITY_FEATURES)
               and 'precip_intensity_known' in dec_features)
    if has_int:
        int_cols = [dec_features.index(c) for c in INTENSITY_FEATURES]
        int_known_col = dec_features.index('precip_intensity_known')
        int_observed = df['precip_intensity_observed'].to_numpy(dtype=float)

    has_pr = all(c in dec_features for c in ('prior_flow', 'prior_known', 'prior_change'))
    if has_pr:
        pr_col = dec_features.index('prior_flow')
        pr_known_col = dec_features.index('prior_known')
        pr_change_col = dec_features.index('prior_change')
        pr_values = df['prior_flow'].to_numpy(dtype=float)
        pr_observed = df['prior_observed'].to_numpy(dtype=float)

    lead_col = dec_features.index('lead_day_norm') if 'lead_day_norm' in dec_features else None
    lead_norm = np.arange(1, decoder_days + 1, dtype=float) / float(decoder_days)

    tgt_matrix = df[TARGET_FEATURES].to_numpy(dtype=float)
    # Indices within enc_features of the columns that match TARGET_FEATURES,
    # so we can lift the persistence anchor straight from the encoder slice.
    target_indices_in_encoder = [enc_features.index(c) for c in TARGET_FEATURES]

    station_idx = int(df['station_idx'].iloc[0])
    basin_idx = int(df['basin_idx'].iloc[0]) if 'basin_idx' in df.columns else 0
    site_id = str(df['site_id'].iloc[0])
    site_fc_lookup = _index_reforecast_for_site(forecast_table, site_id)
    static_arr = np.asarray(static_vector, dtype='float32') if static_vector is not None else None

    for start in range(len(df) - total + 1):
        # The window spans [start, start + total). All internal day-to-day
        # gaps must be exactly 1 day or the window straddles a missing period.
        if day_gaps[start:start + total - 1].max() != 1:
            continue
        enc = enc_matrix[start:start + encoder_days]
        dec = dec_matrix[start + encoder_days:start + total].copy()
        tgt = tgt_matrix[start + encoder_days:start + total]
        last = start + encoder_days - 1
        persistence_anchor = enc[-1, target_indices_in_encoder].astype(float)
        if has_up:
            dec[:, dec_up_col], dec[:, dec_known_col] = upstream_decoder_window(
                up_values[start + encoder_days:start + total],
                up_observed[start + encoder_days:start + total],
                known_days, up_values[last], up_observed[last])
            if dec_change_col is not None:
                dec[:, dec_change_col] = upstream_change(
                    dec[:, dec_up_col], dec[:, dec_known_col], up_values[last], up_observed[last],
                    hold_beyond_known=hold_upstream_beyond_known,
                    scalers=scalers, anchor_flow_scaled=persistence_anchor)
        if has_bp:
            dec[:, bp_cols], dec[:, bp_known_col] = basin_precip_decoder_window(
                dec[:, bp_cols], bp_observed[start + encoder_days:start + total])
        if has_en:
            dec[:, en_cols], dec[:, en_known_col] = masked_decoder_window(
                dec[:, en_cols], en_observed[start + encoder_days:start + total], ENERGY_KNOWN_DAYS)
        if has_int:
            dec[:, int_cols], dec[:, int_known_col] = masked_decoder_window(
                dec[:, int_cols], int_observed[start + encoder_days:start + total], PRECIP_INTENSITY_KNOWN_DAYS)
        if has_pr:
            dec[:, pr_col], dec[:, pr_known_col], dec[:, pr_change_col] = prior_decoder_window(
                pr_values[start + encoder_days:start + total],
                pr_observed[start + encoder_days:start + total],
                pr_values[last], pr_observed[last], known_days=PRIOR_KNOWN_DAYS)
        if lead_col is not None:
            dec[:, lead_col] = lead_norm
        if site_fc_lookup:
            dec = apply_reforecast_to_window(
                dec, pd.Timestamp(dates[last]), site_fc_lookup, scalers, dec_features=dec_features)
        seas_arr = None
        if seas_matrix is not None:
            seas_arr = build_seasonal_blocks(
                seas_matrix, last, steps=int(seasonal_steps), block_days=int(seasonal_block_days))
            if not np.isfinite(seas_arr).all():
                continue
        if not (np.isfinite(enc).all() and np.isfinite(dec).all() and np.isfinite(tgt).all()):
            continue
        samples.append(WindowedSample(
            encoder_X=enc,
            decoder_X=dec,
            target_Y=tgt,
            persistence_anchor=persistence_anchor,
            station_idx=station_idx,
            basin_idx=basin_idx,
            site_id=site_id,
            anchor_date=pd.Timestamp(dates[start]),
            static_X=static_arr,
            seasonal_X=seas_arr,
        ))
    return samples


def build_windows(df: pd.DataFrame,
                  encoder_days: int = ENCODER_DAYS,
                  decoder_days: int = DECODER_DAYS,
                  scalers: Optional[dict] = None,
                  hold_upstream_beyond_known: bool = True,
                  forecast_table: Optional[pd.DataFrame] = None,
                  static_vectors: Optional[Dict[str, np.ndarray]] = None,
                  encoder_features: Optional[List[str]] = None,
                  decoder_features: Optional[List[str]] = None,
                  seasonal_features: Optional[List[str]] = None,
                  seasonal_steps: int = SEASONAL_STEPS,
                  seasonal_block_days: int = SEASONAL_BLOCK_DAYS) -> List[WindowedSample]:
    """
    Build station-aware (encoder, decoder, target) windows from the normalized
    dataset. The caller is expected to pass the output of normalize_data
    (one row per (station, date), with feature columns scaled and station_idx
    and basin_idx assigned). Passing `scalers` enables physically consistent
    mass-balance `upstream_change` in scaled log-flow space; passing
    `forecast_table` (GEFS / Open-Meteo archived forecasts) injects real
    weather forecasts + ensemble spread into the decoder window; passing
    `static_vectors` ({site_id: float32 (S,)}) attaches Phase 5 static
    catchment attributes to each sample; passing `seasonal_features` builds
    Phase 8 Dual-Clock 10-day seasonal water-year blocks.
    """
    enc_features = list(encoder_features) if encoder_features is not None else list(ENCODER_FEATURES)
    dec_features = list(decoder_features) if decoder_features is not None else list(DECODER_FEATURES)
    required = ((set(enc_features) | set(dec_features) | set(TARGET_FEATURES) | {
        'Date', 'site_id', 'station_idx'})
        - set(WINDOW_BUILT_DECODER_FEATURES)
        - set(OPTIONAL_DATASET_FEATURES))
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns for windowing: {missing}")

    static_dim = None
    if static_vectors:
        first_vec = next(iter(static_vectors.values()), None)
        if first_vec is not None:
            static_dim = int(np.asarray(first_vec).shape[0])

    samples: List[WindowedSample] = []
    for site_id, station_df in df.groupby('site_id'):
        svec = None
        if static_vectors is not None:
            svec = static_vectors.get(site_id)
            if svec is None and static_dim is not None:
                svec = np.zeros((static_dim,), dtype='float32')
        station_samples = _build_windows_for_station(
            station_df, encoder_days, decoder_days,
            scalers=scalers, hold_upstream_beyond_known=hold_upstream_beyond_known,
            forecast_table=forecast_table, static_vector=svec,
            encoder_features=enc_features, decoder_features=dec_features,
            seasonal_features=seasonal_features,
            seasonal_steps=seasonal_steps, seasonal_block_days=seasonal_block_days)
        logger.info("Site %s: %d windows", site_id, len(station_samples))
        samples.extend(station_samples)
    return samples


def build_windows_for_config(df: pd.DataFrame,
                             config: Optional[dict] = None,
                             scalers: Optional[dict] = None,
                             forecast_table: Optional[pd.DataFrame] = None,
                             static_vectors: Optional[Dict[str, np.ndarray]] = None) -> List[WindowedSample]:
    """Build windows matching a saved training_config.json (including legacy releases)."""
    cfg = config or {}
    enc_days = int(cfg.get('encoder_days', ENCODER_DAYS))
    dec_days = int(cfg.get('decoder_days', DECODER_DAYS))
    enc_feats = cfg.get('encoder_features')
    dec_feats = cfg.get('decoder_features')
    seas_feats = cfg.get('seasonal_features')
    seas_steps = int(cfg.get('seasonal_steps', SEASONAL_STEPS))
    seas_block = int(cfg.get('seasonal_block_days', SEASONAL_BLOCK_DAYS))
    mode = cfg.get('upstream_change_mode', 'legacy')
    if mode == 'mass_balance_hold':
        return build_windows(df, enc_days, dec_days, scalers=scalers,
                             hold_upstream_beyond_known=True, forecast_table=forecast_table,
                             static_vectors=static_vectors,
                             encoder_features=enc_feats, decoder_features=dec_feats,
                             seasonal_features=seas_feats,
                             seasonal_steps=seas_steps, seasonal_block_days=seas_block)
    if mode == 'scaled_hold':
        return build_windows(df, enc_days, dec_days, scalers=None,
                             hold_upstream_beyond_known=True, forecast_table=forecast_table,
                             static_vectors=static_vectors,
                             encoder_features=enc_feats, decoder_features=dec_feats,
                             seasonal_features=seas_feats,
                             seasonal_steps=seas_steps, seasonal_block_days=seas_block)
    return build_windows(df, enc_days, dec_days, scalers=None,
                         hold_upstream_beyond_known=False, forecast_table=forecast_table,
                         static_vectors=static_vectors,
                         encoder_features=enc_feats, decoder_features=dec_feats,
                         seasonal_features=seas_feats,
                         seasonal_steps=seas_steps, seasonal_block_days=seas_block)


def chronological_split(samples: List[WindowedSample],
                        val_frac: float = 0.15,
                        test_frac: float = 0.15,
                        embargo_days: int = DECODER_DAYS) -> SplitWindows:
    """
    Global chronological split across all stations with an embargo gap between
    segments.

    Cutoffs are computed once from the global [min, max] anchor dates across
    all stations so a station with a shorter record cannot leak future years
    into training while longer-record stations are in validation or test.
    The embargo defaults to the forecast horizon, guaranteeing that adjacent
    splits' target windows never overlap.
    """
    if val_frac + test_frac >= 1.0:
        raise ValueError("val_frac + test_frac must be < 1")
    train_frac = 1.0 - val_frac - test_frac

    train: List[WindowedSample] = []
    val: List[WindowedSample] = []
    test: List[WindowedSample] = []

    if not samples:
        return SplitWindows(train=train, val=val, test=test)

    all_anchors = [s.anchor_date for s in samples]
    first_date = min(all_anchors)
    last_date = max(all_anchors)
    span = (last_date - first_date).days
    train_end = first_date + pd.Timedelta(days=int(span * train_frac))
    val_start = train_end + pd.Timedelta(days=embargo_days)
    val_end = val_start + pd.Timedelta(days=int(span * val_frac))
    test_start = val_end + pd.Timedelta(days=embargo_days)

    by_station = {}
    for s in samples:
        by_station.setdefault(s.site_id, []).append(s)

    for site_id, station_samples in by_station.items():
        station_samples.sort(key=lambda s: s.anchor_date)
        n_tr = n_va = n_te = 0
        for s in station_samples:
            if s.anchor_date <= train_end:
                train.append(s)
                n_tr += 1
            elif val_start <= s.anchor_date <= val_end:
                val.append(s)
                n_va += 1
            elif s.anchor_date >= test_start:
                test.append(s)
                n_te += 1
            # samples falling into an embargo gap are intentionally dropped
        logger.info("Site %s split: train=%d val=%d test=%d", site_id, n_tr, n_va, n_te)
    return SplitWindows(train=train, val=val, test=test)


def water_year(date) -> int:
    """US water year: Oct 1 of year Y-1 through Sep 30 of year Y is water year Y."""
    date = pd.Timestamp(date)
    return date.year + (date.month >= 10)


def water_year_folds(samples: List[WindowedSample],
                     n_folds: int = 5,
                     encoder_days: int = ENCODER_DAYS,
                     decoder_days: int = DECODER_DAYS) -> List[SplitWindows]:
    """
    Leave-years-out cross-validation splits.

    The water years the samples' issue dates cover are cut into `n_folds`
    contiguous blocks. Fold k tests on block k and validates (early stopping,
    band calibration) on the water year just before it -- just after it for
    the first block. A window goes to test or val when its issue date and
    its last forecast day both fall in those years; it goes to train only
    when no day of it, from the first encoder day to the last forecast day,
    touches them. So every water year is tested exactly once, no window
    shares a day with the years it is scored on, and each fold scores
    several snow seasons instead of the ~2 the chronological split holds.
    """
    def span(s):
        issue = s.anchor_date + pd.Timedelta(days=encoder_days - 1)
        return s.anchor_date, issue, issue + pd.Timedelta(days=decoder_days)

    years = sorted({water_year(span(s)[1]) for s in samples})
    if len(years) < n_folds + 1:
        raise ValueError(f"{len(years)} water years cannot make {n_folds} folds plus a validation year")
    blocks = [list(map(int, b)) for b in np.array_split(years, n_folds)]
    folds = []
    for k, block in enumerate(blocks):
        test_years = set(block)
        val_years = {min(block) - 1} if k > 0 else {max(block) + 1}
        held = test_years | val_years
        train, val, test = [], [], []
        for s in samples:
            start, issue, end = span(s)
            wy_issue, wy_end = water_year(issue), water_year(end)
            if wy_issue in test_years and wy_end in test_years:
                test.append(s)
            elif wy_issue in val_years and wy_end in val_years:
                val.append(s)
            elif water_year(start) not in held and wy_issue not in held and wy_end not in held:
                train.append(s)
        folds.append(SplitWindows(train=train, val=val, test=test))
    return folds


def leave_basin_out_folds(samples: List[WindowedSample],
                          n_folds: Optional[int] = None,
                          val_frac: float = 0.15,
                          embargo_days: int = DECODER_DAYS) -> List[SplitWindows]:
    """
    Leave-basin-out (LBO) cross-validation splits for zero-shot river transfer.

    Stations are grouped by `basin_idx` (HUC8) when at least two distinct
    non-zero basins exist, otherwise by `site_id`. Groups are partitioned into
    `n_folds` folds (default: `min(len(groups), 5)`). For each fold:
      - Every station in the held-out group goes exclusively to `test`, with
        `station_idx` zeroed to `0` (and `basin_idx` zeroed to `0` when that
        basin has no stations remaining in training) so scoring mirrors true
        unseen-river inference.
      - The remaining stations' windows are split chronologically into `train`
        and `val` (with `embargo_days` gap) for early stopping & band calibration.
    """
    if not samples:
        return []
    distinct_basins = sorted({s.basin_idx for s in samples if s.basin_idx > 0})
    group_by_basin = len(distinct_basins) >= 2
    groups: Dict[object, List[str]] = {}
    for s in samples:
        key = s.basin_idx if (group_by_basin and s.basin_idx > 0) else s.site_id
        groups.setdefault(key, [])
        if s.site_id not in groups[key]:
            groups[key].append(s.site_id)

    group_keys = sorted(groups.keys(), key=lambda x: str(x))
    if len(group_keys) < 2:
        raise ValueError(f"Need at least 2 distinct stations/basins for leave-basin-out CV, got {len(group_keys)}")

    k_folds = min(len(group_keys), 5) if n_folds is None else int(n_folds)
    if k_folds < 2 or k_folds > len(group_keys):
        raise ValueError(f"n_folds={k_folds} invalid for {len(group_keys)} basin/station groups")

    # Round-robin pack sorted groups into k_folds balanced test buckets.
    buckets: List[List[object]] = [[] for _ in range(k_folds)]
    for idx, gkey in enumerate(group_keys):
        buckets[idx % k_folds].append(gkey)

    folds: List[SplitWindows] = []
    for bucket in buckets:
        test_sites = {sid for gk in bucket for sid in groups[gk]}
        kept = [s for s in samples if s.site_id not in test_sites]
        train_basins = {s.basin_idx for s in kept if s.basin_idx > 0}
        held_test = [
            replace(
                s,
                station_idx=0,
                basin_idx=(s.basin_idx if s.basin_idx in train_basins else 0),
            )
            for s in samples if s.site_id in test_sites
        ]
        # Chronologically split kept stations into train + val (no test slice).
        tr_va = chronological_split(kept, val_frac=val_frac, test_frac=0.0, embargo_days=embargo_days)
        folds.append(SplitWindows(train=tr_va.train, val=tr_va.val, test=held_test))
    return folds


def stack(samples: List[WindowedSample]) -> Tuple[dict, np.ndarray]:
    """
    Stack a list of samples into the model-input dict + target tensor expected
    by the encoder-decoder Keras model. Includes `static_input` when samples
    carry Phase 5 static catchment attributes (`static_X`).
    """
    if not samples:
        empty = np.zeros((0,))
        return ({'encoder_input': empty, 'decoder_input': empty,
                 'persistence_input': empty,
                 'station_input': empty, 'basin_input': empty}, empty)
    inputs = {
        'encoder_input': np.stack([s.encoder_X for s in samples]).astype('float32'),
        'decoder_input': np.stack([s.decoder_X for s in samples]).astype('float32'),
        'persistence_input': np.stack([s.persistence_anchor for s in samples]).astype('float32'),
        'station_input': np.array([s.station_idx for s in samples], dtype='int32'),
        'basin_input': np.array([s.basin_idx for s in samples], dtype='int32'),
    }
    if samples[0].static_X is not None:
        inputs['static_input'] = np.stack([s.static_X for s in samples]).astype('float32')
    if samples[0].seasonal_X is not None:
        inputs['seasonal_input'] = np.stack([s.seasonal_X for s in samples]).astype('float32')
    targets = np.stack([s.target_Y for s in samples]).astype('float32')
    return inputs, targets
