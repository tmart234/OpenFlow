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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data.hydro_state import (
    HYDRO_STATE_FEATURES,
    PHYSICS_DISTILLED_FEATURES,
    RESERVOIR_PHYSICS_FEATURES,
)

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
GROUNDWATER_FEATURES = ['gw_storage_index']
TEACHER_PRIVILEGED_EXTRA_FEATURES = [
    'snodas_swe', 'snodas_observed',
    'grace_tws_anom', 'grace_observed',
    'mrms_precip_max1h', 'mrms_observed',
]
ENSEMBLE_SPREAD_FEATURES = ['precip_ens_std', 'precip_ens_p90', 'temp_ens_std']
INTERMODEL_SPREAD_FEATURES = ['precip_spread_intermodel', 'temp_spread_intermodel']

# Phase 8 Dual-Clock Seasonal Encoder: 36 x 10-day causal block means (~360 days)
# giving the encoder full water-year snowpack, aquifer, and soil carryover context.
SEASONAL_STEPS = 36
SEASONAL_BLOCK_DAYS = 10
SEASONAL_FEATURES = [
    'Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'precipitation',
    'SWE', 'sm_rootzone', 'sm_deep', 'baseflow_q', 'wb_90d',
]

DISTILLED_RESERVOIR_FEATURES = [
    'reservoir_fill_frac', 'reservoir_fill_change_7d',
    'reservoir_spill_risk', 'reservoir_release_mm',
]
RESERVOIR_DECODER_FEATURES = ['reservoir_release_fc', 'reservoir_release_known']
RESERVOIR_KNOWN_DAYS_COLUMN = 'reservoir_known_days'
DEFAULT_RESERVOIR_KNOWN_DAYS = 5

# Phase B Distilled Global Core Feature Set (~50% fewer channels, zero US-only
# SNOTEL / SMAP / USDM / MTBS / USGS-72019 / NWM-prior lock-ins, adding
# explicit multiplicative melt_potential_idx & rain_on_snow_idx physics terms,
# rain/flash-flood saturation deficit (`api_30`, `sm_sat_deficit_mm`, `precip_max1h`),
# plus scale-invariant reservoir fill/spill/planned-release channels).
DISTILLED_ENCODER_FEATURES = [
    'Min Flow', 'Max Flow', 'baseflow_q', 'quickflow_frac', 'recession_7d', 'recession_30d',
    'rain_near', 'rain_far', 'snow_basin', 'precip_max1h', 'precip_max3h', 'precip_wet_hours', 'api_30',
    'temp_mean', 'temp_range', 'pet', 'srad',
    'swe_basin', 'swe_high', 'delta_swe_mid', 'delta_swe_high',
    'melt_potential_idx', 'rain_on_snow_idx',
    'sm_effective_sat', 'sm_sat_deficit_mm', 'sm_deep_anom', 'soil_frozen_frac', 'wb_90d', 'wb_365d',
    *DISTILLED_RESERVOIR_FEATURES,
    'upstream_flow', 'upstream_observed',
    'doy_sin', 'doy_cos',
]
DISTILLED_DECODER_FEATURES = [
    'temp_mean', 'temp_range', 'rain_near', 'rain_far', 'snow_basin',
    'pet', 'srad', 'precip_max1h', 'precip_max3h', 'precip_wet_hours',
    'upstream_flow', 'upstream_known', 'upstream_change',
    *RESERVOIR_DECODER_FEATURES,
    'precip_spread_intermodel', 'temp_spread_intermodel',
    'forcing_is_forecast', 'lead_day_norm',
    'doy_sin', 'doy_cos',
]
DISTILLED_SEASONAL_FEATURES = [
    'Min Flow', 'Max Flow', 'temp_mean', 'rain_near', 'snow_basin',
    'swe_basin', 'sm_effective_sat', 'baseflow_q',
]

ENCODER_FEATURES = ['Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'precipitation',
                    'SWE', 'soil_moisture', 'sm_observed',
                    'drought_index',
                    'reservoir_storage', 'reservoir_release', 'reservoir_observed',
                    *RESERVOIR_PHYSICS_FEATURES,
                    'upstream_flow', 'upstream_observed',
                    *BASIN_PRECIP_FEATURES, 'basin_precip_observed',
                    *ENERGY_FEATURES, 'energy_observed',
                    *INTENSITY_FEATURES, 'precip_intensity_observed',
                    *HYDRO_SM_FEATURES, 'hydro_sm_observed',
                    *DEEP_SOIL_FEATURES, 'deep_soil_observed',
                    *GRIDDED_SWE_FEATURES, 'gridded_swe_observed',
                    *HYDRO_STATE_FEATURES,
                    *GROUNDWATER_FEATURES, 'gw_observed',
                    *TEACHER_PRIVILEGED_EXTRA_FEATURES,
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
                    *RESERVOIR_DECODER_FEATURES,
                    *BASIN_PRECIP_FEATURES, 'basin_precip_known',
                    *ENERGY_FEATURES, 'energy_known',
                    *INTENSITY_FEATURES, 'precip_intensity_known',
                    *ENSEMBLE_SPREAD_FEATURES, 'ens_spread_known',
                    'forcing_is_forecast', 'lead_day_norm',
                    'prior_flow', 'prior_known', 'prior_change',
                    'doy_sin', 'doy_cos']
# Decoder features built per window rather than read from a dataset column.
WINDOW_BUILT_DECODER_FEATURES = [
    'upstream_known', 'upstream_change', *RESERVOIR_DECODER_FEATURES,
    'basin_precip_known',
    'energy_known', 'precip_intensity_known',
    *ENSEMBLE_SPREAD_FEATURES, 'ens_spread_known',
    'forcing_is_forecast', 'lead_day_norm',
    'prior_known', 'prior_change',
]
# Superset including Phase B distilled-schema window-built decoder features.
ALL_WINDOW_BUILT_DECODER_FEATURES = [
    *WINDOW_BUILT_DECODER_FEATURES,
    *INTERMODEL_SPREAD_FEATURES,
]
# Phase 1-7 auxiliary dataset columns that default cleanly to 0.0 when absent
# from legacy datasets or minimal synthetic fixtures (Phase 0 columns remain
# strictly required).
OPTIONAL_DATASET_FEATURES = [
    *RESERVOIR_PHYSICS_FEATURES,
    *ENERGY_FEATURES, 'energy_observed',
    *INTENSITY_FEATURES, 'precip_intensity_observed',
    *INTERMODEL_SPREAD_FEATURES,
    *HYDRO_SM_FEATURES, 'hydro_sm_observed',
    *DEEP_SOIL_FEATURES, 'deep_soil_observed',
    *GRIDDED_SWE_FEATURES, 'gridded_swe_observed',
    *HYDRO_STATE_FEATURES,
    *PHYSICS_DISTILLED_FEATURES,
    *GROUNDWATER_FEATURES, 'gw_observed',
    *TEACHER_PRIVILEGED_EXTRA_FEATURES,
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


def resolve_feature_set(
    feature_set: str = 'full',
    use_seasonal_encoder: bool = False,
) -> Tuple[List[str], List[str], Optional[List[str]]]:
    """
    Resolve `(encoder_features, decoder_features, seasonal_features)` for
    `'full'` (legacy 58/32 schema) or `'distilled'` (Phase B 28/18 global core).
    """
    fs = (feature_set or 'full').strip().lower()
    if fs == 'distilled':
        return (
            list(DISTILLED_ENCODER_FEATURES),
            list(DISTILLED_DECODER_FEATURES),
            list(DISTILLED_SEASONAL_FEATURES) if use_seasonal_encoder else None,
        )
    if fs == 'full':
        return (
            list(ENCODER_FEATURES),
            list(DECODER_FEATURES),
            list(SEASONAL_FEATURES) if use_seasonal_encoder else None,
        )
    raise ValueError(f"Unknown feature_set {feature_set!r}; expected 'full' or 'distilled'")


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


def reservoir_release_decoder_window(
    future_release: np.ndarray,
    future_observed: np.ndarray,
    known_days: int,
    last_release: float,
    last_observed: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decoder-window planned/held reservoir release inputs (`reservoir_release_fc`,
    `reservoir_release_known`).

    - Unregulated basin (`last_observed == 0` and `known_days == 0`): zeros.
    - Regulated basin without an NWS RFC outflow schedule (`known_days == 0`,
      `last_observed == 1`): strictly causal held current set-point release
      `last_release` across all decoder days with `known = 0`.
    - Regulated basin with an NWS RFC outflow schedule (`known_days > 0`):
      carries planned release for `d < known_days` (`known = 1`) and holds the
      final planned release thereafter (`known = 0`).
    """
    return upstream_decoder_window(
        future_release, future_observed, int(known_days), last_release, last_observed)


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
                               dec_features: List[str] = DECODER_FEATURES,
                               mask_unreplaced_observed: bool = True) -> np.ndarray:
    """
    Replace decoder weather features on days where an archived real forecast
    exists for `(issue_date, lead_day)` and populate ensemble spread +
    `forcing_is_forecast = 1.0`.

    When `mask_unreplaced_observed=True` (default), any observed future
    precipitation/intensity/energy decoder channel (`rain/snow_*`,
    `precip_max*`, `pet`, `vpd`) NOT backed by a corresponding `fc_*` column
    in the reforecast row is masked to 0.0 (with its `*_known` flag set to 0)
    so the decoder cannot cheat by reading perfect future observations
    alongside `forcing_is_forecast = 1.0`. Pure helper shared with tests.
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
        replaced_cols = set()
        for fc_col, dec_col in (('fc_TMIN', 'TMIN'), ('fc_TMAX', 'TMAX'),
                                ('fc_precipitation', 'precipitation'), ('fc_srad', 'srad')):
            val = row.get(fc_col)
            if (dec_col in f_idx and dec_col in scalers
                    and val is not None and np.isfinite(val)):
                dec[d, f_idx[dec_col]] = _scale_value(float(val), scalers[dec_col])
                replaced_any = True
                replaced_cols.add(dec_col)
        # Populate distilled temperature & rain/snow channels consistently from
        # the same forecast run when using OPENFLOW_FEATURE_SET=distilled.
        fc_tmin = row.get('fc_TMIN')
        fc_tmax = row.get('fc_TMAX')
        if (fc_tmin is not None and fc_tmax is not None
                and np.isfinite(fc_tmin) and np.isfinite(fc_tmax)):
            tmean_c = 0.5 * (float(fc_tmin) + float(fc_tmax)) / 10.0
            trange_c = max(float(fc_tmax) - float(fc_tmin), 0.0) / 10.0
            if 'temp_mean' in f_idx and 'temp_mean' in scalers:
                dec[d, f_idx['temp_mean']] = _scale_value(tmean_c, scalers['temp_mean'])
                replaced_any = True
                replaced_cols.add('temp_mean')
            if 'temp_range' in f_idx and 'temp_range' in scalers:
                dec[d, f_idx['temp_range']] = _scale_value(trange_c, scalers['temp_range'])
                replaced_any = True
                replaced_cols.add('temp_range')
            fc_p = row.get('fc_precipitation')
            if fc_p is not None and np.isfinite(fc_p):
                liq = float(np.clip(tmean_c / 2.0, 0.0, 1.0))
                p_pos = max(float(fc_p), 0.0)
                for col, raw_v in (
                    ('rain_near', row.get('fc_rain_near', p_pos * liq)),
                    ('rain_far', row.get('fc_rain_far', p_pos * liq)),
                    ('snow_basin', row.get('fc_snow_basin', p_pos * (1.0 - liq))),
                ):
                    if col in f_idx and col in scalers and raw_v is not None and np.isfinite(raw_v):
                        dec[d, f_idx[col]] = _scale_value(float(raw_v), scalers[col])
                        replaced_any = True
                        replaced_cols.add(col)
        if replaced_any:

            if 'forcing_is_forecast' in f_idx:
                dec[d, f_idx['forcing_is_forecast']] = 1.0
            if mask_unreplaced_observed:
                # Replace zone precip / sub-daily intensity / energy (including
                # srad when fc_srad is absent) if forecast fields are provided;
                # otherwise mask perfect observed future values.
                for group, known_flag in (
                    (BASIN_PRECIP_FEATURES, 'basin_precip_known'),
                    (INTENSITY_FEATURES, 'precip_intensity_known'),
                    (ENERGY_FEATURES, 'energy_known'),
                ):
                    present = [c for c in group if c in f_idx]
                    if not present:
                        continue
                    all_fc = all(
                        c in replaced_cols or (
                            row.get(f'fc_{c}') is not None
                            and np.isfinite(row.get(f'fc_{c}'))
                            and c in scalers
                        )
                        for c in present
                    )
                    if all_fc:
                        for c in present:
                            if c not in replaced_cols:
                                dec[d, f_idx[c]] = _scale_value(float(row[f'fc_{c}']), scalers[c])
                    else:
                        for c in present:
                            if c not in replaced_cols:
                                dec[d, f_idx[c]] = 0.0
                        if known_flag in f_idx:
                            dec[d, f_idx[known_flag]] = 0.0
                # Mask historical NWM reanalysis prior_flow unless genuine forecast
                # prior values are provided in the reforecast row.
                prior_present = [c for c in ('prior_flow', 'prior_known', 'prior_change') if c in f_idx]
                if prior_present:
                    fc_pr = row.get('fc_prior_flow')
                    if (fc_pr is not None and np.isfinite(fc_pr)
                            and 'prior_flow' in f_idx and 'prior_flow' in scalers):
                        dec[d, f_idx['prior_flow']] = _scale_value(float(fc_pr), scalers['prior_flow'])
                        fc_pc = row.get('fc_prior_change')
                        if 'prior_change' in f_idx:
                            if fc_pc is not None and np.isfinite(fc_pc):
                                dec[d, f_idx['prior_change']] = float(fc_pc)
                            else:
                                dec[d, f_idx['prior_change']] = 0.0
                    else:
                        for c in prior_present:
                            dec[d, f_idx[c]] = 0.0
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
        ip_std = row.get('precip_spread_intermodel')
        if ip_std is None or not np.isfinite(ip_std):
            ip_std = p_std
        it_std = row.get('temp_spread_intermodel')
        if it_std is None or not np.isfinite(it_std):
            it_std = t_std
        if ('precip_spread_intermodel' in f_idx and ip_std is not None and np.isfinite(ip_std)):
            s_p, _, _ = scale_ensemble_spread(ip_std, ip_std, 0.0, scalers)
            dec[d, f_idx['precip_spread_intermodel']] = s_p
        if ('temp_spread_intermodel' in f_idx and it_std is not None and np.isfinite(it_std)):
            _, _, s_t = scale_ensemble_spread(0.0, 0.0, it_std, scalers)
            dec[d, f_idx['temp_spread_intermodel']] = s_t
    return dec


# Core columns that dead-channel pruning never removes.
_PRUNE_PROTECTED = {
    'Min Flow', 'Max Flow', 'TMIN', 'TMAX', 'precipitation',
    'temp_mean', 'temp_range', 'rain_near', 'rain_far', 'snow_basin',
    'doy_sin', 'doy_cos', 'lead_day_norm',
}

# Mapping from OPENFLOW_DISABLE_<SOURCE> tokens to the columns owned by that source.
# Privileged (training-only) encoder features stripped from zero-auth Students
# during Asymmetric Knowledge Distillation (SMAP soil moisture, 1-km SNODAS SWE,
# NASA GRACE-FO deep groundwater anomaly, and 1-km MRMS radar storm intensity).
PRIVILEGED_TEACHER_FEATURES: Tuple[str, ...] = (
    'soil_moisture', 'sm_observed',
    'snodas_swe', 'snodas_observed',
    'grace_tws_anom', 'grace_observed',
    'mrms_precip_max1h', 'mrms_observed',
)


def append_privileged_encoder_features(
    encoder_features: Sequence[str],
    privileged: Sequence[str] = PRIVILEGED_TEACHER_FEATURES,
) -> List[str]:
    """Return `encoder_features` with any missing privileged teacher features appended."""
    out = list(encoder_features)
    seen = set(out)
    for col in privileged:
        if col not in seen:
            out.append(col)
            seen.add(col)
    return out


def split_privileged_encoder_features(
    encoder_features: Sequence[str],
    privileged: Sequence[str] = PRIVILEGED_TEACHER_FEATURES,
) -> Tuple[List[str], List[int]]:
    """
    Split `encoder_features` into zero-auth Student features and their index
    positions in `encoder_features`, excluding `privileged` teacher-only columns.
    """
    priv_set = set(privileged)
    student_features: List[str] = []
    student_indices: List[int] = []
    for idx, col in enumerate(encoder_features):
        if col not in priv_set:
            student_features.append(col)
            student_indices.append(idx)
    return student_features, student_indices


_SOURCE_COLUMN_GROUPS = {
    'SMAP': ('soil_moisture', 'sm_observed'),
    'SNODAS': ('snodas_swe', 'snodas_observed'),
    'GRACE': ('grace_tws_anom', 'grace_observed'),
    'MRMS': ('mrms_precip_max1h', 'mrms_observed'),
    'DROUGHT': ('drought_index',),
    'RESERVOIR': ('reservoir_storage', 'reservoir_release', 'reservoir_observed',
                  *RESERVOIR_PHYSICS_FEATURES, *RESERVOIR_DECODER_FEATURES),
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
    (('snodas_swe',), ('snodas_observed',)),
    (('grace_tws_anom',), ('grace_observed',)),
    (('mrms_precip_max1h',), ('mrms_observed',)),
    (('reservoir_storage', 'reservoir_release', *RESERVOIR_PHYSICS_FEATURES),
     ('reservoir_observed', *RESERVOIR_DECODER_FEATURES)),
    (('reservoir_release_mm', 'reservoir_release'), tuple(RESERVOIR_DECODER_FEATURES)),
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
                        real_forecast_training: bool = True,
                        forecast_table: Optional[pd.DataFrame] = None,
                        min_forecast_coverage: float = 0.15) -> Tuple[List[str], List[str], List[str]]:
    """
    Phase 6 dead-channel pruning: remove constant-zero (mean == 0.0, scale == 1.0),
    explicitly disabled feature groups, or unpopulated forecast-only spread
    decoder columns from encoder & decoder feature lists before building windows
    / compiling the model so LSTMs never waste weights or risk train/inference
    drift on dead channels.

    Returns `(pruned_encoder_features, pruned_decoder_features, dropped_features)`.
    """
    drop = set()
    for src in (disabled_sources or ()):
        drop.update(_SOURCE_COLUMN_GROUPS.get(str(src).upper(), ()))

    if not real_forecast_training:
        drop.update(ENSEMBLE_SPREAD_FEATURES)
        drop.update(INTERMODEL_SPREAD_FEATURES)
        drop.update(('ens_spread_known', 'forcing_is_forecast'))
    elif forecast_table is not None:
        if forecast_table.empty:
            drop.update(ENSEMBLE_SPREAD_FEATURES)
            drop.update(INTERMODEL_SPREAD_FEATURES)
            drop.update(('ens_spread_known', 'forcing_is_forecast'))
        else:
            n_rows = len(forecast_table)
            min_cov = float(min_forecast_coverage)

            def _fc_populated(source_cols: Sequence[str]) -> bool:
                """True if the union of finite values across `source_cols` meets coverage & variance."""
                valid_mask = np.zeros(n_rows, dtype=bool)
                merged_vals = np.full(n_rows, np.nan, dtype=np.float64)
                for sc in source_cols:
                    if sc not in forecast_table.columns:
                        continue
                    arr = pd.to_numeric(forecast_table[sc], errors='coerce').to_numpy(dtype=np.float64)
                    fin = np.isfinite(arr)
                    fill = (~valid_mask) & fin
                    merged_vals[fill] = arr[fill]
                    valid_mask |= fin
                cov = float(valid_mask.mean()) if n_rows > 0 else 0.0
                if cov < min_cov:
                    return False
                vals = merged_vals[valid_mask]
                return len(vals) >= 2 and float(np.std(vals)) > 1e-8

            fc_spread_backing = {
                'precip_spread_intermodel': ('precip_spread_intermodel', 'precip_ens_std'),
                'temp_spread_intermodel': ('temp_spread_intermodel', 'temp_ens_std'),
                'precip_ens_std': ('precip_ens_std',),
                'precip_ens_p90': ('precip_ens_p90',),
                'temp_ens_std': ('temp_ens_std',),
            }
            for dec_col, src_cols in fc_spread_backing.items():
                if dec_col in decoder_features and not _fc_populated(src_cols):
                    drop.add(dec_col)
            if all(c in drop for c in ENSEMBLE_SPREAD_FEATURES if c in decoder_features):
                if any(c in decoder_features for c in ENSEMBLE_SPREAD_FEATURES):
                    drop.add('ens_spread_known')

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
            present_num = [c for c in num_cols if c in scalers or c in encoder_features or c in decoder_features]
            if present_num and all(c in drop or _dead(c) for c in present_num):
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
    All-NaN outage blocks causally carry forward the previous valid block (or
    0.0 before the first valid observation) so winter gauge outages never make
    seasonal inputs non-finite.
    """
    n_cols = mat.shape[1]
    out = np.empty((steps, n_cols), dtype='float32')
    first_valid = mat[0]
    if not np.isfinite(first_valid).all():
        finite_rows = np.flatnonzero(np.isfinite(mat[:max(end_idx + 1, 1)]).all(axis=1))
        first_valid = mat[int(finite_rows[0])] if len(finite_rows) else np.zeros(n_cols, dtype='float32')
    prev = np.where(np.isfinite(first_valid), first_valid, 0.0).astype('float32')
    for b in range(steps):
        hi = end_idx - (steps - 1 - b) * block_days
        lo = hi - block_days + 1
        if hi < 0:
            out[b] = prev
        else:
            seg = mat[max(0, lo):hi + 1]
            valid = np.isfinite(seg)
            counts = valid.sum(axis=0)
            sums = np.where(valid, seg, 0.0).sum(axis=0)
            blk = np.where(counts > 0, sums / np.maximum(counts, 1), prev)
            out[b] = blk.astype('float32')
            prev = out[b]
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
    for col in ALL_WINDOW_BUILT_DECODER_FEATURES:
        if col in dec_frame.columns:
            dec_frame[col] = 0.0
    dec_matrix = dec_frame.to_numpy(dtype=float)

    seas_matrix = None
    seas_cal_offsets = None
    if seas_features:
        seas_frame = df.reindex(columns=seas_features, fill_value=0.0)
        raw_seas = seas_frame.to_numpy(dtype=float)
        # Reindex onto a contiguous calendar grid whenever outages dropped rows
        # so 36x10-day seasonal blocks align to true calendar days rather than
        # row counts.
        if len(day_gaps) and (day_gaps != 1).any():
            d_ts = pd.to_datetime(dates)
            offsets = ((d_ts - d_ts[0]).days).to_numpy(dtype=int)
            cal_len = int(offsets[-1]) + 1
            if cal_len <= 50000:
                cal_mat = np.full((cal_len, raw_seas.shape[1]), np.nan, dtype=float)
                cal_mat[offsets] = raw_seas
                seas_matrix = cal_mat
                seas_cal_offsets = offsets
            else:
                seas_matrix = raw_seas
        else:
            seas_matrix = raw_seas

    has_up = ('upstream_flow' in dec_features and 'upstream_known' in dec_features)
    if has_up:
        up_values = df['upstream_flow'].to_numpy(dtype=float)
        up_observed = df['upstream_observed'].to_numpy(dtype=float)
        known_days = (int(df[UPSTREAM_KNOWN_DAYS_COLUMN].iloc[0])
                      if UPSTREAM_KNOWN_DAYS_COLUMN in df.columns else 0)
        dec_up_col = dec_features.index('upstream_flow')
        dec_known_col = dec_features.index('upstream_known')
        dec_change_col = dec_features.index('upstream_change') if 'upstream_change' in dec_features else None

    has_res = all(c in dec_features for c in RESERVOIR_DECODER_FEATURES)
    if has_res:
        res_src_col = (
            'reservoir_release_mm'
            if ('reservoir_release_mm' in df.columns
                and ((scalers and 'reservoir_release_mm' in scalers)
                     or (df['reservoir_release_mm'].abs() > 0).any()))
            else ('reservoir_release' if 'reservoir_release' in df.columns else None)
        )
        res_values = df[res_src_col].to_numpy(dtype=float) if res_src_col else np.zeros(len(df), dtype=float)
        res_observed = (df['reservoir_observed'].to_numpy(dtype=float)
                        if 'reservoir_observed' in df.columns else np.zeros(len(df), dtype=float))
        res_known_days = (int(df[RESERVOIR_KNOWN_DAYS_COLUMN].iloc[0])
                          if RESERVOIR_KNOWN_DAYS_COLUMN in df.columns else 0)
        dec_res_col = dec_features.index('reservoir_release_fc')
        dec_res_known_col = dec_features.index('reservoir_release_known')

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
        if has_res:
            dec[:, dec_res_col], dec[:, dec_res_known_col] = reservoir_release_decoder_window(
                res_values[start + encoder_days:start + total],
                res_observed[start + encoder_days:start + total],
                res_known_days, res_values[last], res_observed[last])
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
            seas_end = int(seas_cal_offsets[last]) if seas_cal_offsets is not None else last
            seas_arr = build_seasonal_blocks(
                seas_matrix, seas_end, steps=int(seasonal_steps), block_days=int(seasonal_block_days))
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
        - set(ALL_WINDOW_BUILT_DECODER_FEATURES)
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
                     decoder_days: int = DECODER_DAYS,
                     seasonal_days: Optional[int] = None) -> List[SplitWindows]:
    """
    Leave-years-out cross-validation splits.

    The water years the samples' issue dates cover are cut into `n_folds`
    contiguous blocks. Fold k tests on block k and validates (early stopping,
    band calibration) on the water year just before it -- just after it for
    the first block. A window goes to test or val when its issue date and
    its last forecast day both fall in those years; it goes to train only
    when no day of it, from its earliest history lookback day (including
    Dual-Clock `seasonal_days` when present) to its last forecast day, touches
    them. So every water year is tested exactly once, no window shares a day
    with the years it is scored on, and each fold scores several snow seasons
    instead of the ~2 the chronological split holds.
    """
    if seasonal_days is None:
        has_seas = bool(samples and samples[0].seasonal_X is not None)
        seas_days = (int(samples[0].seasonal_X.shape[0]) * SEASONAL_BLOCK_DAYS) if has_seas else 0
    else:
        seas_days = max(int(seasonal_days), 0)
    lookback_days = max(int(encoder_days), seas_days)

    def span(s):
        issue = s.anchor_date + pd.Timedelta(days=encoder_days - 1)
        hist_start = issue - pd.Timedelta(days=lookback_days - 1)
        return hist_start, issue, issue + pd.Timedelta(days=decoder_days)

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
            hist_start, issue, end = span(s)
            wy_start, wy_issue, wy_end = water_year(hist_start), water_year(issue), water_year(end)
            if wy_issue in test_years and wy_end in test_years:
                test.append(s)
            elif wy_issue in val_years and wy_end in val_years:
                val.append(s)
            elif not (held & set(range(wy_start, wy_end + 1))):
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


# ==========================================================================
# Zero-copy indexed window store (B5: prevents 20-65 GB OOM & 2 GB TF proto crash)
# ==========================================================================

@dataclass
class _StationBlock:
    site_id: str
    station_idx: int
    basin_idx: int
    dates: np.ndarray
    enc_matrix: np.ndarray            # (N_days, F_enc) float32
    dec_base: np.ndarray              # (N_days, F_dec) float32
    tgt_matrix: np.ndarray            # (N_days, T) float32
    target_indices_in_encoder: List[int]
    enc_features: List[str]
    dec_features: List[str]
    seas_matrix: Optional[np.ndarray] = None
    seas_cal_offsets: Optional[np.ndarray] = None
    static_arr: Optional[np.ndarray] = None
    up_values: Optional[np.ndarray] = None
    up_observed: Optional[np.ndarray] = None
    known_days: int = 0
    dec_up_col: Optional[int] = None
    dec_known_col: Optional[int] = None
    dec_change_col: Optional[int] = None
    res_values: Optional[np.ndarray] = None
    res_observed: Optional[np.ndarray] = None
    res_known_days: int = 0
    dec_res_col: Optional[int] = None
    dec_res_known_col: Optional[int] = None
    bp_cols: Optional[List[int]] = None
    bp_known_col: Optional[int] = None
    bp_observed: Optional[np.ndarray] = None
    en_cols: Optional[List[int]] = None
    en_known_col: Optional[int] = None
    en_observed: Optional[np.ndarray] = None
    int_cols: Optional[List[int]] = None
    int_known_col: Optional[int] = None
    int_observed: Optional[np.ndarray] = None
    pr_col: Optional[int] = None
    pr_known_col: Optional[int] = None
    pr_change_col: Optional[int] = None
    pr_values: Optional[np.ndarray] = None
    pr_observed: Optional[np.ndarray] = None
    lead_col: Optional[int] = None
    site_fc_lookup: Optional[dict] = None


class IndexedWindowDataset:
    """
    Zero-copy window store backed by compact per-station float32 matrices plus
    an `(station_pos, start_row)` index array.

    On 150 sites x 25 years (~1.37M windows), `windowing.stack()` allocates
    ~19.7 GB for dense `(N, 60, F)` arrays and crashes `tf.data.from_tensor_slices`
    at TensorFlow's 2 GB protobuf limit. `IndexedWindowDataset` keeps memory
    under ~350 MB while materializing batches bit-for-bit identical to
    `build_windows()` + `stack()`.
    """

    def __init__(
        self,
        stations: List[_StationBlock],
        station_pos: np.ndarray,
        start_rows: np.ndarray,
        anchor_ns: np.ndarray,
        *,
        encoder_days: int = ENCODER_DAYS,
        decoder_days: int = DECODER_DAYS,
        scalers: Optional[dict] = None,
        hold_upstream_beyond_known: bool = True,
        seasonal_steps: int = SEASONAL_STEPS,
        seasonal_block_days: int = SEASONAL_BLOCK_DAYS,
        station_idx_override: Optional[np.ndarray] = None,
        basin_idx_override: Optional[np.ndarray] = None,
    ):
        self.stations = stations
        self.station_pos = np.asarray(station_pos, dtype=np.int32)
        self.start_rows = np.asarray(start_rows, dtype=np.int32)
        self.anchor_ns = np.asarray(anchor_ns, dtype='datetime64[ns]')
        self.encoder_days = int(encoder_days)
        self.decoder_days = int(decoder_days)
        self.scalers = scalers
        self.hold_upstream_beyond_known = bool(hold_upstream_beyond_known)
        self.seasonal_steps = int(seasonal_steps)
        self.seasonal_block_days = int(seasonal_block_days)
        self.station_idx_override = (
            None if station_idx_override is None else np.asarray(station_idx_override, dtype=np.int32)
        )
        self.basin_idx_override = (
            None if basin_idx_override is None else np.asarray(basin_idx_override, dtype=np.int32)
        )
        self._lead_norm = np.arange(1, self.decoder_days + 1, dtype=float) / float(self.decoder_days)
        first = stations[0] if stations else None
        self.enc_dim = int(first.enc_matrix.shape[1]) if first is not None else len(ENCODER_FEATURES)
        self.dec_dim = int(first.dec_base.shape[1]) if first is not None else len(DECODER_FEATURES)
        self.tgt_dim = int(first.tgt_matrix.shape[1]) if first is not None else len(TARGET_FEATURES)
        self.has_static = bool(first is not None and first.static_arr is not None)
        self.static_dim = int(first.static_arr.shape[0]) if self.has_static else 0
        self.has_seasonal = bool(first is not None and first.seas_matrix is not None)
        self.seas_dim = int(first.seas_matrix.shape[1]) if self.has_seasonal else 0

    def __len__(self) -> int:
        return int(len(self.station_pos))

    def subset(self, mask_or_indices,
               station_idx_override: Optional[np.ndarray] = None,
               basin_idx_override: Optional[np.ndarray] = None) -> 'IndexedWindowDataset':
        idx = np.asarray(mask_or_indices)
        st_ov = station_idx_override
        if st_ov is None and self.station_idx_override is not None:
            st_ov = self.station_idx_override[idx]
        ba_ov = basin_idx_override
        if ba_ov is None and self.basin_idx_override is not None:
            ba_ov = self.basin_idx_override[idx]
        return IndexedWindowDataset(
            self.stations,
            self.station_pos[idx],
            self.start_rows[idx],
            self.anchor_ns[idx],
            encoder_days=self.encoder_days,
            decoder_days=self.decoder_days,
            scalers=self.scalers,
            hold_upstream_beyond_known=self.hold_upstream_beyond_known,
            seasonal_steps=self.seasonal_steps,
            seasonal_block_days=self.seasonal_block_days,
            station_idx_override=st_ov,
            basin_idx_override=ba_ov,
        )

    @classmethod
    def concat(cls, parts: List['IndexedWindowDataset']) -> 'IndexedWindowDataset':
        non_empty = [p for p in parts if len(p) > 0]
        if not non_empty:
            return parts[0]
        ref = non_empty[0]
        has_st_ov = any(p.station_idx_override is not None for p in non_empty)
        has_ba_ov = any(p.basin_idx_override is not None for p in non_empty)
        st_ov = (np.concatenate([
            p.station_idx_override if p.station_idx_override is not None else p.station_indices()
            for p in non_empty
        ]) if has_st_ov else None)
        ba_ov = (np.concatenate([
            p.basin_idx_override if p.basin_idx_override is not None else p.basin_indices()
            for p in non_empty
        ]) if has_ba_ov else None)
        return cls(
            ref.stations,
            np.concatenate([p.station_pos for p in non_empty]),
            np.concatenate([p.start_rows for p in non_empty]),
            np.concatenate([p.anchor_ns for p in non_empty]),
            encoder_days=ref.encoder_days,
            decoder_days=ref.decoder_days,
            scalers=ref.scalers,
            hold_upstream_beyond_known=ref.hold_upstream_beyond_known,
            seasonal_steps=ref.seasonal_steps,
            seasonal_block_days=ref.seasonal_block_days,
            station_idx_override=st_ov,
            basin_idx_override=ba_ov,
        )

    def station_indices(self) -> np.ndarray:
        if self.station_idx_override is not None:
            return self.station_idx_override.copy()
        lut = np.array([st.station_idx for st in self.stations], dtype=np.int32)
        return lut[self.station_pos] if len(self.station_pos) else np.zeros(0, dtype=np.int32)

    def basin_indices(self) -> np.ndarray:
        if self.basin_idx_override is not None:
            return self.basin_idx_override.copy()
        lut = np.array([st.basin_idx for st in self.stations], dtype=np.int32)
        return lut[self.station_pos] if len(self.station_pos) else np.zeros(0, dtype=np.int32)

    def site_ids(self) -> List[str]:
        return [self.stations[int(p)].site_id for p in self.station_pos]

    def _build_one(self, idx: int):
        sp = int(self.station_pos[idx])
        start = int(self.start_rows[idx])
        st = self.stations[sp]
        enc_days = self.encoder_days
        total = enc_days + self.decoder_days
        enc = st.enc_matrix[start:start + enc_days]
        dec = st.dec_base[start + enc_days:start + total].astype(float, copy=True)
        tgt = st.tgt_matrix[start + enc_days:start + total]
        last = start + enc_days - 1
        pers = enc[-1, st.target_indices_in_encoder].astype(float)
        if st.dec_up_col is not None:
            dec[:, st.dec_up_col], dec[:, st.dec_known_col] = upstream_decoder_window(
                st.up_values[start + enc_days:start + total],
                st.up_observed[start + enc_days:start + total],
                st.known_days, st.up_values[last], st.up_observed[last])
            if st.dec_change_col is not None:
                dec[:, st.dec_change_col] = upstream_change(
                    dec[:, st.dec_up_col], dec[:, st.dec_known_col],
                    st.up_values[last], st.up_observed[last],
                    hold_beyond_known=self.hold_upstream_beyond_known,
                    scalers=self.scalers, anchor_flow_scaled=pers)
        if st.dec_res_col is not None:
            dec[:, st.dec_res_col], dec[:, st.dec_res_known_col] = reservoir_release_decoder_window(
                st.res_values[start + enc_days:start + total],
                st.res_observed[start + enc_days:start + total],
                st.res_known_days, st.res_values[last], st.res_observed[last])
        if st.bp_cols is not None:
            dec[:, st.bp_cols], dec[:, st.bp_known_col] = basin_precip_decoder_window(
                dec[:, st.bp_cols], st.bp_observed[start + enc_days:start + total])
        if st.en_cols is not None:
            dec[:, st.en_cols], dec[:, st.en_known_col] = masked_decoder_window(
                dec[:, st.en_cols], st.en_observed[start + enc_days:start + total], ENERGY_KNOWN_DAYS)
        if st.int_cols is not None:
            dec[:, st.int_cols], dec[:, st.int_known_col] = masked_decoder_window(
                dec[:, st.int_cols], st.int_observed[start + enc_days:start + total], PRECIP_INTENSITY_KNOWN_DAYS)
        if st.pr_col is not None:
            dec[:, st.pr_col], dec[:, st.pr_known_col], dec[:, st.pr_change_col] = prior_decoder_window(
                st.pr_values[start + enc_days:start + total],
                st.pr_observed[start + enc_days:start + total],
                st.pr_values[last], st.pr_observed[last], known_days=PRIOR_KNOWN_DAYS)
        if st.lead_col is not None:
            dec[:, st.lead_col] = self._lead_norm
        if st.site_fc_lookup:
            dec = apply_reforecast_to_window(
                dec, pd.Timestamp(st.dates[last]), st.site_fc_lookup, self.scalers,
                dec_features=st.dec_features)
        seas = None
        if st.seas_matrix is not None:
            seas_end = int(st.seas_cal_offsets[last]) if st.seas_cal_offsets is not None else last
            seas = build_seasonal_blocks(
                st.seas_matrix, seas_end, steps=self.seasonal_steps, block_days=self.seasonal_block_days)
        st_idx = int(self.station_idx_override[idx]) if self.station_idx_override is not None else st.station_idx
        ba_idx = int(self.basin_idx_override[idx]) if self.basin_idx_override is not None else st.basin_idx
        return enc, dec.astype('float32'), tgt, pers.astype('float32'), st_idx, ba_idx, st.static_arr, seas, st

    def get_batch(self, indices) -> Tuple[dict, np.ndarray]:
        idxs = np.asarray(indices, dtype=np.int64)
        b = len(idxs)
        enc_b = np.empty((b, self.encoder_days, self.enc_dim), dtype='float32')
        dec_b = np.empty((b, self.decoder_days, self.dec_dim), dtype='float32')
        tgt_b = np.empty((b, self.decoder_days, self.tgt_dim), dtype='float32')
        pers_b = np.empty((b, self.tgt_dim), dtype='float32')
        st_b = np.empty((b,), dtype='int32')
        ba_b = np.empty((b,), dtype='int32')
        stat_b = np.empty((b, self.static_dim), dtype='float32') if self.has_static else None
        seas_b = np.empty((b, self.seasonal_steps, self.seas_dim), dtype='float32') if self.has_seasonal else None
        for j, i in enumerate(idxs):
            enc, dec, tgt, pers, si, bi, svec, seas, _ = self._build_one(int(i))
            enc_b[j] = enc
            dec_b[j] = dec
            tgt_b[j] = tgt
            pers_b[j] = pers
            st_b[j] = si
            ba_b[j] = bi
            if stat_b is not None:
                stat_b[j] = svec
            if seas_b is not None:
                seas_b[j] = seas
        inputs = {
            'encoder_input': enc_b,
            'decoder_input': dec_b,
            'persistence_input': pers_b,
            'station_input': st_b,
            'basin_input': ba_b,
        }
        if stat_b is not None:
            inputs['static_input'] = stat_b
        if seas_b is not None:
            inputs['seasonal_input'] = seas_b
        return inputs, tgt_b

    def targets_and_persistence(self) -> Tuple[np.ndarray, np.ndarray]:
        """Lightweight extraction of (targets (N, H, T), persistence (N, T)) without stacking encoders."""
        n = len(self)
        tgt_all = np.empty((n, self.decoder_days, self.tgt_dim), dtype='float32')
        pers_all = np.empty((n, self.tgt_dim), dtype='float32')
        enc_days = self.encoder_days
        total = enc_days + self.decoder_days
        for i in range(n):
            st = self.stations[int(self.station_pos[i])]
            s = int(self.start_rows[i])
            tgt_all[i] = st.tgt_matrix[s + enc_days:s + total]
            pers_all[i] = st.enc_matrix[s + enc_days - 1, st.target_indices_in_encoder]
        return tgt_all, pers_all

    def to_samples(self) -> List[WindowedSample]:
        """Materialize WindowedSample objects (for evaluation, hindcast charts, or small splits)."""
        out: List[WindowedSample] = []
        for i in range(len(self)):
            enc, dec, tgt, pers, si, bi, svec, seas, st = self._build_one(i)
            out.append(WindowedSample(
                encoder_X=enc.astype(float, copy=True),
                decoder_X=dec.astype(float, copy=True),
                target_Y=tgt.astype(float, copy=True),
                persistence_anchor=pers.astype(float, copy=True),
                station_idx=si,
                basin_idx=bi,
                site_id=st.site_id,
                anchor_date=pd.Timestamp(self.anchor_ns[i]),
                static_X=svec,
                seasonal_X=seas,
            ))
        return out

    def chronological_split(self, val_frac: float = 0.15, test_frac: float = 0.15,
                            embargo_days: int = DECODER_DAYS) -> Tuple['IndexedWindowDataset', 'IndexedWindowDataset', 'IndexedWindowDataset']:
        """Global chronological split matching `windowing.chronological_split` with zero array copies."""
        if val_frac + test_frac >= 1.0:
            raise ValueError("val_frac + test_frac must be < 1")
        if len(self) == 0:
            empty = np.zeros(0, dtype=np.int64)
            return self.subset(empty), self.subset(empty), self.subset(empty)
        train_frac = 1.0 - val_frac - test_frac
        first_date = pd.Timestamp(self.anchor_ns.min())
        last_date = pd.Timestamp(self.anchor_ns.max())
        span = (last_date - first_date).days
        train_end = np.datetime64(first_date + pd.Timedelta(days=int(span * train_frac)))
        val_start = np.datetime64(first_date + pd.Timedelta(days=int(span * train_frac) + embargo_days))
        val_end = np.datetime64(pd.Timestamp(val_start) + pd.Timedelta(days=int(span * val_frac)))
        test_start = np.datetime64(pd.Timestamp(val_end) + pd.Timedelta(days=embargo_days))
        is_tr = self.anchor_ns <= train_end
        is_va = (~is_tr) & (self.anchor_ns >= val_start) & (self.anchor_ns <= val_end)
        is_te = (~is_tr) & (~is_va) & (self.anchor_ns >= test_start)
        return (
            self.subset(np.flatnonzero(is_tr)),
            self.subset(np.flatnonzero(is_va)),
            self.subset(np.flatnonzero(is_te)),
        )

    def water_year_folds(
        self,
        n_folds: int = 5,
        seasonal_days: Optional[int] = None,
    ) -> List[Tuple['IndexedWindowDataset', 'IndexedWindowDataset', 'IndexedWindowDataset']]:
        """
        Leave-water-years-out folds matching `windowing.water_year_folds` bit-for-bit
        without materializing dense window tensors.
        """
        if seasonal_days is None:
            seas_days = (self.seasonal_steps * self.seasonal_block_days) if self.has_seasonal else 0
        else:
            seas_days = max(int(seasonal_days), 0)
        lookback_days = max(int(self.encoder_days), seas_days)

        anchors = pd.DatetimeIndex(self.anchor_ns)
        issues = anchors + pd.Timedelta(days=self.encoder_days - 1)
        hist_starts = issues - pd.Timedelta(days=lookback_days - 1)
        ends = issues + pd.Timedelta(days=self.decoder_days)

        wy_start = (hist_starts.year + (hist_starts.month >= 10).astype(int)).to_numpy(dtype=np.int32)
        wy_issue = (issues.year + (issues.month >= 10).astype(int)).to_numpy(dtype=np.int32)
        wy_end = (ends.year + (ends.month >= 10).astype(int)).to_numpy(dtype=np.int32)

        years = sorted(int(y) for y in np.unique(wy_issue))
        if len(years) < n_folds + 1:
            raise ValueError(f"{len(years)} water years cannot make {n_folds} folds plus a validation year")
        blocks = [list(map(int, b)) for b in np.array_split(years, n_folds)]
        folds = []
        for k, block in enumerate(blocks):
            test_years = np.array(block, dtype=np.int32)
            val_year = (min(block) - 1) if k > 0 else (max(block) + 1)
            val_years = np.array([val_year], dtype=np.int32)
            held = sorted(set(block) | {val_year})

            is_test = np.isin(wy_issue, test_years) & np.isin(wy_end, test_years)
            is_val = (~is_test) & np.isin(wy_issue, val_years) & np.isin(wy_end, val_years)
            touches_held = np.zeros(len(self), dtype=bool)
            for h in held:
                touches_held |= (wy_start <= h) & (wy_end >= h)
            is_train = (~is_test) & (~is_val) & (~touches_held)
            folds.append((
                self.subset(np.flatnonzero(is_train)),
                self.subset(np.flatnonzero(is_val)),
                self.subset(np.flatnonzero(is_test)),
            ))
        return folds

    def leave_basin_out_folds(
        self,
        n_folds: Optional[int] = None,
        val_frac: float = 0.15,
        embargo_days: int = DECODER_DAYS,
    ) -> List[Tuple['IndexedWindowDataset', 'IndexedWindowDataset', 'IndexedWindowDataset']]:
        """
        Leave-basin-out (LBO) folds matching `windowing.leave_basin_out_folds`
        bit-for-bit without materializing dense window tensors.
        """
        if len(self) == 0:
            return []
        ba_all = self.basin_indices()
        sids_all = self.site_ids()
        distinct_basins = sorted({int(b) for b in np.unique(ba_all) if int(b) > 0})
        group_by_basin = len(distinct_basins) >= 2
        groups: Dict[object, List[str]] = {}
        for sid, b in zip(sids_all, ba_all):
            b_int = int(b)
            key = b_int if (group_by_basin and b_int > 0) else sid
            groups.setdefault(key, [])
            if sid not in groups[key]:
                groups[key].append(sid)

        group_keys = sorted(groups.keys(), key=lambda x: str(x))
        if len(group_keys) < 2:
            raise ValueError(f"Need at least 2 distinct stations/basins for leave-basin-out CV, got {len(group_keys)}")

        k_folds = min(len(group_keys), 5) if n_folds is None else int(n_folds)
        if k_folds < 2 or k_folds > len(group_keys):
            raise ValueError(f"n_folds={k_folds} invalid for {len(group_keys)} basin/station groups")

        buckets: List[List[object]] = [[] for _ in range(k_folds)]
        for idx, gkey in enumerate(group_keys):
            buckets[idx % k_folds].append(gkey)

        folds = []
        for bucket in buckets:
            test_sites = {sid for gk in bucket for sid in groups[gk]}
            is_test = np.array([sid in test_sites for sid in sids_all], dtype=bool)
            kept_idx = np.flatnonzero(~is_test)
            test_idx = np.flatnonzero(is_test)

            kept_ds = self.subset(kept_idx)
            train_basins = {int(b) for b in np.unique(kept_ds.basin_indices()) if int(b) > 0}
            tr_ds, va_ds, _ = kept_ds.chronological_split(
                val_frac=val_frac, test_frac=0.0, embargo_days=embargo_days)

            held_ba = ba_all[test_idx]
            st_ov = np.zeros(len(test_idx), dtype=np.int32)
            ba_ov = np.where(np.isin(held_ba, list(train_basins)), held_ba, 0).astype(np.int32)
            held_ds = self.subset(test_idx, station_idx_override=st_ov, basin_idx_override=ba_ov)
            folds.append((tr_ds, va_ds, held_ds))
        return folds


def build_indexed_windows(
    df: pd.DataFrame,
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
    seasonal_block_days: int = SEASONAL_BLOCK_DAYS,
) -> IndexedWindowDataset:
    """
    Build a zero-copy `IndexedWindowDataset` producing bit-for-bit identical
    windows to `build_windows()` using ~50x less host RAM.
    """
    enc_features = list(encoder_features) if encoder_features is not None else list(ENCODER_FEATURES)
    dec_features = list(decoder_features) if decoder_features is not None else list(DECODER_FEATURES)
    seas_features = list(seasonal_features) if seasonal_features else None
    required = ((set(enc_features) | set(dec_features) | set(TARGET_FEATURES) | {
        'Date', 'site_id', 'station_idx'})
        - set(ALL_WINDOW_BUILT_DECODER_FEATURES)
        - set(OPTIONAL_DATASET_FEATURES))
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns for windowing: {missing}")

    static_dim = None
    if static_vectors:
        first_vec = next(iter(static_vectors.values()), None)
        if first_vec is not None:
            static_dim = int(np.asarray(first_vec).shape[0])

    stations: List[_StationBlock] = []
    pos_parts: List[np.ndarray] = []
    start_parts: List[np.ndarray] = []
    anchor_parts: List[np.ndarray] = []
    total = encoder_days + decoder_days
    target_indices_in_encoder = [enc_features.index(c) for c in TARGET_FEATURES]

    for site_id, station_df in df.groupby('site_id'):
        sdf = station_df.sort_values('Date').reset_index(drop=True)
        if len(sdf) < total:
            continue
        for col in OPTIONAL_DATASET_FEATURES:
            if col not in sdf.columns:
                sdf[col] = 0.0
        dates = pd.to_datetime(sdf['Date']).to_numpy()
        day_gaps = np.diff(dates).astype('timedelta64[D]').astype(int)
        enc_matrix = sdf[enc_features].to_numpy(dtype='float32')
        dec_frame = sdf.reindex(columns=dec_features)
        for col in ALL_WINDOW_BUILT_DECODER_FEATURES:
            if col in dec_frame.columns:
                dec_frame[col] = 0.0
        dec_base = dec_frame.to_numpy(dtype='float32')
        tgt_matrix = sdf[TARGET_FEATURES].to_numpy(dtype='float32')

        seas_matrix = None
        seas_cal_offsets = None
        if seas_features:
            raw_seas = sdf.reindex(columns=seas_features, fill_value=0.0).to_numpy(dtype='float32')
            if len(day_gaps) and (day_gaps != 1).any():
                d_ts = pd.to_datetime(dates)
                offsets = ((d_ts - d_ts[0]).days).to_numpy(dtype=int)
                cal_len = int(offsets[-1]) + 1
                if cal_len <= 50000:
                    cal_mat = np.full((cal_len, raw_seas.shape[1]), np.nan, dtype='float32')
                    cal_mat[offsets] = raw_seas
                    seas_matrix = cal_mat
                    seas_cal_offsets = offsets
                else:
                    seas_matrix = raw_seas
            else:
                seas_matrix = raw_seas

        svec = None
        if static_vectors is not None:
            svec = static_vectors.get(site_id)
            if svec is None and static_dim is not None:
                svec = np.zeros((static_dim,), dtype='float32')
            elif svec is not None:
                svec = np.asarray(svec, dtype='float32')

        has_up = ('upstream_flow' in dec_features and 'upstream_known' in dec_features)
        has_res = all(c in dec_features for c in RESERVOIR_DECODER_FEATURES)
        res_src_col = None
        if has_res:
            res_src_col = (
                'reservoir_release_mm'
                if ('reservoir_release_mm' in sdf.columns
                    and ((scalers and 'reservoir_release_mm' in scalers)
                         or (sdf['reservoir_release_mm'].abs() > 0).any()))
                else ('reservoir_release' if 'reservoir_release' in sdf.columns else None)
            )
        has_bp = (all(c in dec_features for c in BASIN_PRECIP_FEATURES)
                  and 'basin_precip_known' in dec_features)
        has_en = (all(c in dec_features for c in ENERGY_FEATURES)
                  and 'energy_known' in dec_features)
        has_int = (all(c in dec_features for c in INTENSITY_FEATURES)
                   and 'precip_intensity_known' in dec_features)
        has_pr = all(c in dec_features for c in ('prior_flow', 'prior_known', 'prior_change'))

        block = _StationBlock(
            site_id=str(site_id),
            station_idx=int(sdf['station_idx'].iloc[0]),
            basin_idx=int(sdf['basin_idx'].iloc[0]) if 'basin_idx' in sdf.columns else 0,
            dates=dates,
            enc_matrix=enc_matrix,
            dec_base=dec_base,
            tgt_matrix=tgt_matrix,
            target_indices_in_encoder=target_indices_in_encoder,
            enc_features=enc_features,
            dec_features=dec_features,
            seas_matrix=seas_matrix,
            seas_cal_offsets=seas_cal_offsets,
            static_arr=svec,
            up_values=sdf['upstream_flow'].to_numpy(dtype=float) if has_up else None,
            up_observed=sdf['upstream_observed'].to_numpy(dtype=float) if has_up else None,
            known_days=(int(sdf[UPSTREAM_KNOWN_DAYS_COLUMN].iloc[0])
                        if (has_up and UPSTREAM_KNOWN_DAYS_COLUMN in sdf.columns) else 0),
            dec_up_col=dec_features.index('upstream_flow') if has_up else None,
            dec_known_col=dec_features.index('upstream_known') if has_up else None,
            dec_change_col=(dec_features.index('upstream_change')
                            if (has_up and 'upstream_change' in dec_features) else None),
            res_values=(sdf[res_src_col].to_numpy(dtype=float) if (has_res and res_src_col)
                        else (np.zeros(len(sdf), dtype=float) if has_res else None)),
            res_observed=(sdf['reservoir_observed'].to_numpy(dtype=float)
                          if (has_res and 'reservoir_observed' in sdf.columns)
                          else (np.zeros(len(sdf), dtype=float) if has_res else None)),
            res_known_days=(int(sdf[RESERVOIR_KNOWN_DAYS_COLUMN].iloc[0])
                            if (has_res and RESERVOIR_KNOWN_DAYS_COLUMN in sdf.columns) else 0),
            dec_res_col=dec_features.index('reservoir_release_fc') if has_res else None,
            dec_res_known_col=dec_features.index('reservoir_release_known') if has_res else None,
            bp_cols=[dec_features.index(c) for c in BASIN_PRECIP_FEATURES] if has_bp else None,
            bp_known_col=dec_features.index('basin_precip_known') if has_bp else None,
            bp_observed=sdf['basin_precip_observed'].to_numpy(dtype=float) if has_bp else None,
            en_cols=[dec_features.index(c) for c in ENERGY_FEATURES] if has_en else None,
            en_known_col=dec_features.index('energy_known') if has_en else None,
            en_observed=sdf['energy_observed'].to_numpy(dtype=float) if has_en else None,
            int_cols=[dec_features.index(c) for c in INTENSITY_FEATURES] if has_int else None,
            int_known_col=dec_features.index('precip_intensity_known') if has_int else None,
            int_observed=sdf['precip_intensity_observed'].to_numpy(dtype=float) if has_int else None,
            pr_col=dec_features.index('prior_flow') if has_pr else None,
            pr_known_col=dec_features.index('prior_known') if has_pr else None,
            pr_change_col=dec_features.index('prior_change') if has_pr else None,
            pr_values=sdf['prior_flow'].to_numpy(dtype=float) if has_pr else None,
            pr_observed=sdf['prior_observed'].to_numpy(dtype=float) if has_pr else None,
            lead_col=dec_features.index('lead_day_norm') if 'lead_day_norm' in dec_features else None,
            site_fc_lookup=_index_reforecast_for_site(forecast_table, str(site_id)) or None,
        )

        # Vectorized contiguity + finiteness check across candidate start indices.
        n_cand = len(sdf) - total + 1
        bad_gap = (day_gaps != 1).astype(np.int32)
        gap_cs = np.concatenate(([0], np.cumsum(bad_gap)))
        contig_ok = (gap_cs[total - 1:] - gap_cs[:n_cand]) == 0

        enc_bad = (~np.isfinite(enc_matrix).all(axis=1)).astype(np.int32)
        enc_cs = np.concatenate(([0], np.cumsum(enc_bad)))
        enc_ok = (enc_cs[encoder_days:encoder_days + n_cand] - enc_cs[:n_cand]) == 0

        tgt_bad = (~np.isfinite(tgt_matrix).all(axis=1)).astype(np.int32)
        tgt_cs = np.concatenate(([0], np.cumsum(tgt_bad)))
        tgt_ok = (tgt_cs[total:] - tgt_cs[encoder_days:encoder_days + n_cand]) == 0

        # Non-window-built decoder columns that stay unmasked must also be finite.
        masked_dec_cols = set(ALL_WINDOW_BUILT_DECODER_FEATURES)
        if has_up:
            masked_dec_cols.add('upstream_flow')
        if has_bp:
            masked_dec_cols.update(BASIN_PRECIP_FEATURES)
        if has_en:
            masked_dec_cols.update(ENERGY_FEATURES)
        if has_int:
            masked_dec_cols.update(INTENSITY_FEATURES)
        if has_pr:
            masked_dec_cols.add('prior_flow')
        unmasked_dec_idx = [i for i, c in enumerate(dec_features) if c not in masked_dec_cols]
        if unmasked_dec_idx:
            dec_bad = (~np.isfinite(dec_base[:, unmasked_dec_idx]).all(axis=1)).astype(np.int32)
            dec_cs = np.concatenate(([0], np.cumsum(dec_bad)))
            dec_ok = (dec_cs[total:] - dec_cs[encoder_days:encoder_days + n_cand]) == 0
        else:
            dec_ok = np.ones(n_cand, dtype=bool)

        valid_starts = np.flatnonzero(contig_ok & enc_ok & tgt_ok & dec_ok).astype(np.int32)
        if len(valid_starts):
            s_pos = len(stations)
            stations.append(block)
            pos_parts.append(np.full(len(valid_starts), s_pos, dtype=np.int32))
            start_parts.append(valid_starts)
            anchor_parts.append(dates[valid_starts].astype('datetime64[ns]'))

    if not pos_parts:
        return IndexedWindowDataset(
            stations, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype='datetime64[ns]'),
            encoder_days=encoder_days, decoder_days=decoder_days,
            scalers=scalers, hold_upstream_beyond_known=hold_upstream_beyond_known,
            seasonal_steps=seasonal_steps, seasonal_block_days=seasonal_block_days,
        )
    return IndexedWindowDataset(
        stations,
        np.concatenate(pos_parts),
        np.concatenate(start_parts),
        np.concatenate(anchor_parts),
        encoder_days=encoder_days,
        decoder_days=decoder_days,
        scalers=scalers,
        hold_upstream_beyond_known=hold_upstream_beyond_known,
        seasonal_steps=seasonal_steps,
        seasonal_block_days=seasonal_block_days,
    )
