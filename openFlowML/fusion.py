"""
Lead-weighted hourly fusion of OpenFlow upstream routing and daily ML forecasts.

The two forecasters have complementary skill profiles (docs/VERIFICATION.md):
  - Hourly routing (`routing.py`): excels over hours 0-36 because it tracks
    waves already observed at upstream gauges with kinematic travel times,
    but reverts to simple exponential recession past the upstream/RFC window.
  - Daily ML (`ml_inference.py`): excels over days 2-7+ because it uses basin
    weather forecasts, radiation/PET snowmelt energy, soil moisture, and
    calibrated forecast quantiles, but is daily-resolution only.

This module blends them in log1p-flow space with a smooth exponential lead
weight `w(h) = exp(-h / tau_hours)` (anchored at `now` with `w(0) = 1`),
and computes the fused predictive band using the mixture law of total
variance in log space so disagreement between routing and ML naturally
widens the uncertainty interval.
"""

from typing import Optional

import numpy as np
import pandas as pd

import charts
import routing

DEFAULT_TAU_ROUTING_H = 24.0
DEFAULT_TAU_RFC_BONUS_H = 18.0
DEFAULT_TAU_NWS_H = 48.0
DEFAULT_TAU_RECESSION_H = 12.0


def choose_tau_hours(mode: str, min_lag_hours: Optional[float] = None,
                     has_rfc: bool = False) -> float:
    """Adaptive e-folding transition timescale (hours) from routing/NWS to ML."""
    if mode == 'nws':
        return DEFAULT_TAU_NWS_H
    if mode == 'recession':
        return DEFAULT_TAU_RECESSION_H
    base = max(18.0, float(min_lag_hours or 12.0) + 12.0)
    return base + (DEFAULT_TAU_RFC_BONUS_H if has_rfc else 0.0)


def _ml_hourly_on_grid(ml_daily: pd.DataFrame, grid: pd.DatetimeIndex,
                       inow: int, obs_now: float, tz: str):
    """Interpolate daily ML midpoint + 90% range (or daily min/max) onto UTC `grid[inow:]`."""
    if ml_daily is None or ml_daily.empty:
        return None
    df = ml_daily.copy()
    dates = pd.DatetimeIndex(pd.to_datetime(df['Date'])).normalize()
    mid = 0.5 * (df['min_cfs'].to_numpy(dtype=float) + df['max_cfs'].to_numpy(dtype=float))
    has_q = all(k in df.columns for k in ('min_q05_cfs', 'max_q05_cfs', 'min_q95_cfs', 'max_q95_cfs'))
    if has_q:
        lo = 0.5 * (df['min_q05_cfs'].to_numpy(dtype=float) + df['max_q05_cfs'].to_numpy(dtype=float))
        hi = 0.5 * (df['min_q95_cfs'].to_numpy(dtype=float) + df['max_q95_cfs'].to_numpy(dtype=float))
    else:
        lo = df['min_cfs'].to_numpy(dtype=float)
        hi = df['max_cfs'].to_numpy(dtype=float)
    lo = np.maximum(lo, 0.0)
    hi = np.maximum(hi, lo)

    now_local = grid[inow].tz_convert(tz).tz_localize(None)
    bt_mid, m_mid, _ = charts.ml_band(dates, mid, mid, now_local, obs_now)
    bt_rng, m_lo, m_hi = charts.ml_band(dates, lo, hi, now_local, obs_now)
    idx_utc = bt_mid.tz_localize(tz, ambiguous='NaT', nonexistent='shift_forward').tz_convert('UTC')
    valid = idx_utc.notna()
    s_mid = pd.Series(m_mid[valid], index=idx_utc[valid]).groupby(level=0).mean()
    s_lo = pd.Series(m_lo[valid], index=idx_utc[valid]).groupby(level=0).mean()
    s_hi = pd.Series(m_hi[valid], index=idx_utc[valid]).groupby(level=0).mean()

    fc_grid = grid[inow:]
    out_mid = s_mid.reindex(fc_grid).ffill().bfill().to_numpy(dtype=float)
    out_lo = s_lo.reindex(fc_grid).ffill().bfill().to_numpy(dtype=float)
    out_hi = s_hi.reindex(fc_grid).ffill().bfill().to_numpy(dtype=float)
    return out_mid, np.minimum(out_lo, out_mid), np.maximum(out_hi, out_mid)


def _overlay_native_hourly(ml_mid: np.ndarray, ml_lo: np.ndarray, ml_hi: np.ndarray,
                           ml_hourly: Optional[pd.DataFrame],
                           fc_grid: pd.DatetimeIndex, obs_now: float):
    """Replace daily-interpolated ML values on hours covered by native Clock 3 hourly output."""
    if ml_hourly is None or ml_hourly.empty or 'time_utc' not in ml_hourly.columns:
        return ml_mid, ml_lo, ml_hi
    hdf = ml_hourly.copy()
    hdf['time_utc'] = pd.to_datetime(hdf['time_utc'], utc=True, errors='coerce')
    hdf = hdf.dropna(subset=['time_utc', 'flow_cfs']).sort_values('time_utc').set_index('time_utc')
    if hdf.empty:
        return ml_mid, ml_lo, ml_hi
    s_mid = hdf['flow_cfs'].groupby(level=0).mean().reindex(fc_grid)
    ok = s_mid.notna().to_numpy()
    if not ok.any():
        return ml_mid, ml_lo, ml_hi
    out_mid = np.where(ok, np.maximum(s_mid.to_numpy(dtype=float), 0.0), ml_mid)
    out_mid[0] = obs_now
    if 'q05_cfs' in hdf.columns and 'q95_cfs' in hdf.columns:
        s_lo = hdf['q05_cfs'].groupby(level=0).mean().reindex(fc_grid).to_numpy(dtype=float)
        s_hi = hdf['q95_cfs'].groupby(level=0).mean().reindex(fc_grid).to_numpy(dtype=float)
        ok_q = ok & np.isfinite(s_lo) & np.isfinite(s_hi)
        out_lo = np.where(ok_q, np.maximum(s_lo, 0.0), ml_lo)
        out_hi = np.where(ok_q, np.maximum(s_hi, out_mid), ml_hi)
    else:
        ratio_lo = np.where(ml_mid > 1e-6, ml_lo / np.maximum(ml_mid, 1e-6), 0.85)
        ratio_hi = np.where(ml_mid > 1e-6, ml_hi / np.maximum(ml_mid, 1e-6), 1.15)
        out_lo = np.where(ok, out_mid * np.clip(ratio_lo, 0.0, 1.0), ml_lo)
        out_hi = np.where(ok, out_mid * np.maximum(ratio_hi, 1.0), ml_hi)
    return out_mid, np.minimum(out_lo, out_mid), np.maximum(out_hi, out_mid)


def blend_forecasts(grid: pd.DatetimeIndex,
                    inow: int,
                    routing_ef: routing.EnsembleForecast,
                    ml_daily: pd.DataFrame,
                    tz: str,
                    *,
                    mode: str = 'routing',
                    min_lag_hours: Optional[float] = None,
                    has_rfc: bool = False,
                    tau_hours: Optional[float] = None,
                    has_routing_band: bool = True,
                    ml_hourly: Optional[pd.DataFrame] = None,
                    meta_stacker=None,
                    gbdt_hourly: Optional[np.ndarray] = None,
                    prior_hourly: Optional[np.ndarray] = None,
                    dor: float = 0.0,
                    meta_flow_scaler: Optional[dict] = None,
                    meta_area_km2: Optional[float] = None,
                    meta_flow_units: str = 'cfs') -> Optional[dict]:
    """
    Blend hourly `routing_ef` and daily/hourly ML (`ml_daily`, optional
    Triple-Clock `ml_hourly`) on `grid[inow:]`.

    When `meta_stacker` (a trained Phase D `MetaStackerNet` or ONNX runner) is
    supplied, uses learned regime- and lead-aware convex weights +
    split-conformal bands over all available Level-1 specialists
    `[neural, routing, gbdt, prior]`. Otherwise uses the classic exponential
    e-folding blend `w(h) = exp(-h/tau)`.

    Returns None when `ml_daily` is empty; otherwise returns:
      {
        'central': ndarray[len(grid)],
        'low':     ndarray[len(grid)],
        'high':    ndarray[len(grid)],
        'tau_hours': float,
        'weights': ndarray[len(grid) - inow],   # routing weight per forecast hour
        'fusion_method': 'meta_stacker' | 'exponential',
        'daily':   DataFrame[min_cfs, mean_cfs, max_cfs, band_low_cfs, band_high_cfs],
        'peak':    {'time_utc', 'time_local', 'cfs', 'ahead', 'end_cfs',
                    'band_low_cfs', 'band_high_cfs'},
      }
    """
    if ml_daily is None or ml_daily.empty:
        return None
    obs_now = float(routing_ef.central[inow])
    if not np.isfinite(obs_now):
        return None
    ml_interp = _ml_hourly_on_grid(ml_daily, grid, inow, obs_now, tz)
    if ml_interp is None:
        return None
    ml_mid, ml_lo, ml_hi = _overlay_native_hourly(*ml_interp, ml_hourly, grid[inow:], obs_now)

    tau = float(tau_hours) if tau_hours is not None else choose_tau_hours(mode, min_lag_hours, has_rfc)
    tau = max(tau, 1.0)
    n_fc = len(grid) - inow
    lead_h = np.arange(n_fc, dtype=float)

    r_mid = np.maximum(np.asarray(routing_ef.central[inow:], dtype=float), 0.0)
    r_lo = np.maximum(np.asarray(routing_ef.low[inow:], dtype=float), 0.0)
    r_hi = np.maximum(np.asarray(routing_ef.high[inow:], dtype=float), r_mid)

    lr = np.log1p(r_mid)
    lm = np.log1p(np.maximum(ml_mid, 0.0))

    if meta_stacker is not None:
        import meta_stacker as ms_mod

        def _to_meta(q_cfs: np.ndarray) -> np.ndarray:
            arr = np.maximum(np.asarray(q_cfs, dtype=float), 0.0)
            if meta_flow_scaler is not None:
                if meta_flow_units == 'mm_day' and meta_area_km2 and float(meta_area_km2) > 0.0:
                    import normalize_data
                    arr = normalize_data.cfs_to_specific(arr, float(meta_area_km2))
                x = np.log1p(arr) if meta_flow_scaler.get('transform', 'log1p') == 'log1p' else arr
                mu = float(meta_flow_scaler.get('mean', 0.0))
                sd = max(float(meta_flow_scaler.get('scale', 1.0)), 1e-8)
                return ((x - mu) / sd).astype('float32')
            return np.log1p(arr).astype('float32')

        def _from_meta(z: np.ndarray) -> np.ndarray:
            arr = np.asarray(z, dtype=float)
            if meta_flow_scaler is not None:
                mu = float(meta_flow_scaler.get('mean', 0.0))
                sd = float(meta_flow_scaler.get('scale', 1.0))
                x = arr * sd + mu
                val = np.expm1(x) if meta_flow_scaler.get('transform', 'log1p') == 'log1p' else x
                if meta_flow_units == 'mm_day' and meta_area_km2 and float(meta_area_km2) > 0.0:
                    import normalize_data
                    val = normalize_data.specific_to_cfs(val, float(meta_area_km2))
                return np.maximum(val, 0.0)
            return np.maximum(np.expm1(arr), 0.0)

        l1_p = np.zeros((1, n_fc, 4), dtype='float32')
        l1_m = np.zeros((1, n_fc, 4), dtype='float32')
        l1_p[0, :, 0] = _to_meta(ml_mid)
        l1_m[0, :, 0] = 1.0
        l1_p[0, :, 1] = _to_meta(r_mid)
        l1_m[0, :, 1] = 1.0 if mode != 'recession' else 0.0
        if gbdt_hourly is not None and len(gbdt_hourly) >= n_fc:
            g_arr = np.asarray(gbdt_hourly[:n_fc], dtype=float)
            ok_g = np.isfinite(g_arr) & (g_arr >= 0.0)
            l1_p[0, ok_g, 2] = _to_meta(g_arr[ok_g])
            l1_m[0, ok_g, 2] = 1.0
        if prior_hourly is not None and len(prior_hourly) >= n_fc:
            p_arr = np.asarray(prior_hourly[:n_fc], dtype=float)
            ok_p = np.isfinite(p_arr) & (p_arr >= 0.0)
            l1_p[0, ok_p, 3] = _to_meta(p_arr[ok_p])
            l1_m[0, ok_p, 3] = 1.0
        ml_w = np.maximum(_to_meta(ml_hi) - _to_meta(ml_lo), 0.0).astype('float32')
        ctx = ms_mod.build_meta_context(
            l1_p, l1_m,
            neural_width=ml_w[None, :],
            dor=np.array([float(dor)], dtype='float32'),
            upstream_known=np.array([1.0 if mode == 'routing' else 0.0], dtype='float32'),
        )
        ms_out = ms_mod.predict_meta_stacker(meta_stacker, l1_p, l1_m, ctx)
        lf = ms_out['fused_pred'][0].astype(float)
        lq = ms_out['fused_quantiles'][0].astype(float)
        w = ms_out['fused_weights'][0, :, 1].astype(float)
        fc_central = _from_meta(lf)
        fc_low = np.minimum(_from_meta(lq[:, 0]), fc_central)
        fc_high = np.maximum(_from_meta(lq[:, 2]), fc_central)
    else:
        w = np.exp(-lead_h / tau)
        lf = w * lr + (1.0 - w) * lm

        # Mixture-variance half-widths in log1p space (asymmetric lower/upper).
        dr_lo = np.maximum(lr - np.log1p(r_lo), 0.0) if has_routing_band else np.zeros_like(lr)
        dr_hi = np.maximum(np.log1p(r_hi) - lr, 0.0) if has_routing_band else np.zeros_like(lr)
        dm_lo = np.maximum(lm - np.log1p(np.maximum(ml_lo, 0.0)), 0.0)
        dm_hi = np.maximum(np.log1p(np.maximum(ml_hi, 0.0)) - lm, 0.0)
        disagree_sq = w * (1.0 - w) * (lr - lm) ** 2
        df_lo = np.sqrt(w * dr_lo ** 2 + (1.0 - w) * dm_lo ** 2 + disagree_sq)
        df_hi = np.sqrt(w * dr_hi ** 2 + (1.0 - w) * dm_hi ** 2 + disagree_sq)

        fc_central = np.maximum(np.expm1(lf), 0.0)
        fc_low = np.maximum(np.expm1(lf - df_lo), 0.0)
        fc_high = np.maximum(np.expm1(lf + df_hi), fc_central)

    central = np.asarray(routing_ef.central, dtype=float).copy()
    low = np.asarray(routing_ef.low, dtype=float).copy()
    high = np.asarray(routing_ef.high, dtype=float).copy()
    central[inow:] = fc_central
    low[inow:] = fc_low
    high[inow:] = fc_high

    peak_t, peak_v, peak_i = routing.peak(grid, central, min(inow + 1, len(grid) - 1))
    daily = routing.daily_summary(grid[inow:], central[inow:], low[inow:], high[inow:], tz)
    peak = {
        'time_utc': peak_t.isoformat(),
        'time_local': peak_t.tz_convert(tz).isoformat(),
        'cfs': round(float(peak_v)),
        'ahead': bool(peak_v > 1.02 * obs_now),
        'end_cfs': round(float(central[-1])),
        'band_low_cfs': round(float(low[peak_i])),
        'band_high_cfs': round(float(high[inow:].max())),
    }
    return {
        'central': central,
        'low': low,
        'high': high,
        'tau_hours': round(tau, 1),
        'weights': w,
        'fusion_method': 'meta_stacker' if meta_stacker is not None else 'exponential',
        'daily': daily,
        'peak': peak,
    }
