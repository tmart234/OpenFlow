"""
Hourly windowing & daily-to-hourly anchor alignment for Triple-Clock MTS-LSTM (Phase D).

Clock 3 (Fast Native Hourly) reads `HOURLY_ENCODER_HOURS` (default 72h, up to 168h)
of recent hourly streamflow + hourly forcing and predicts `HOURLY_DECODER_HOURS`
(default 96h = Days 1–4) of native hourly streamflow, while the Tail Diurnal Head
extends Days 5–14 (Hours 96–336) with exact daily mass conservation.

Daily-only basins (e.g. Caravan, CAMELS-CL daily, CO DWR) receive zero-filled
hourly placeholders with `has_hourly = 0.0`, allowing masked multi-task training
across 100% of global daily basins + all hourly USGS IV / DGA gauges together.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HOURLY_ENCODER_HOURS = 72
HOURLY_DECODER_HOURS = 96   # Days 1-4 native hourly (4 * 24)
TAIL_DAYS = 10              # Days 5-14 diurnal envelope (10 * 24 = 240h -> total 336h)

HOURLY_ENCODER_FEATURES: List[str] = [
    'q_hourly',
    'precip_h',
    'temp_h',
    'srad_h',
    'upstream_h',
    'upstream_h_known',
    'hour_sin',
    'hour_cos',
]

HOURLY_DECODER_FEATURES: List[str] = [
    'precip_h',
    'temp_h',
    'srad_h',
    'upstream_h',
    'upstream_h_known',
    'lead_hour_norm',
    'hour_sin',
    'hour_cos',
]


def add_hourly_cyclical_features(timestamps: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
    """Continuous 24-hour cyclical `(hour_sin, hour_cos)` from hourly timestamps."""
    hours = pd.DatetimeIndex(timestamps).hour.to_numpy(dtype='float32')
    ang = 2.0 * np.pi * hours / 24.0
    return np.sin(ang).astype('float32'), np.cos(ang).astype('float32')


def build_station_hourly_index(
    hourly_df: pd.DataFrame,
    flow_scaler: Optional[dict] = None,
    *,
    area_km2: Optional[float] = None,
    specific_discharge: bool = False,
) -> pd.DataFrame:
    """
    Standardize a station's hourly DataFrame (`time_utc`, `flow_cfs`, optional
    `precip_h`, `temp_h`, `srad_h`, `upstream_h`) onto a contiguous UTC hourly
    index in the same log1p-z-scored flow space as Clock 2 daily flow.
    """
    if hourly_df is None or hourly_df.empty or 'time_utc' not in hourly_df.columns:
        return pd.DataFrame(columns=['q_hourly', 'precip_h', 'temp_h', 'srad_h', 'upstream_h', 'upstream_h_known'])
    df = hourly_df.copy()
    df['time_utc'] = pd.to_datetime(df['time_utc'], utc=True, errors='coerce').dt.floor('h')
    df = df.dropna(subset=['time_utc']).sort_values('time_utc')
    df = df.groupby('time_utc', as_index=True).mean(numeric_only=True)
    if df.empty:
        return pd.DataFrame(columns=['q_hourly', 'precip_h', 'temp_h', 'srad_h', 'upstream_h', 'upstream_h_known'])

    full_idx = pd.date_range(df.index.min(), df.index.max(), freq='h', tz='UTC')
    df = df.reindex(full_idx)

    q_raw = pd.to_numeric(df.get('flow_cfs', np.nan), errors='coerce').to_numpy(dtype='float64')
    if specific_discharge and area_km2 and area_km2 > 0.0:
        import normalize_data
        q_raw = normalize_data.cfs_to_specific(q_raw, area_km2)
    q_log = np.where(np.isfinite(q_raw) & (q_raw >= 0.0), np.log1p(np.maximum(q_raw, 0.0)), np.nan)
    if flow_scaler:
        mu = float(flow_scaler.get('mean', 0.0))
        sd = max(float(flow_scaler.get('scale', 1.0)), 1e-8)
        q_scaled = (q_log - mu) / sd
    else:
        q_scaled = q_log

    out = pd.DataFrame(index=full_idx)
    out['q_hourly'] = q_scaled.astype('float32')
    out['precip_h'] = np.log1p(np.maximum(pd.to_numeric(df.get('precip_h', 0.0), errors='coerce').fillna(0.0).to_numpy(dtype='float64'), 0.0)).astype('float32')
    out['temp_h'] = (pd.to_numeric(df.get('temp_h', 10.0), errors='coerce').ffill().bfill().fillna(10.0).to_numpy(dtype='float64') / 20.0).astype('float32')
    out['srad_h'] = (np.maximum(pd.to_numeric(df.get('srad_h', 0.0), errors='coerce').fillna(0.0).to_numpy(dtype='float64'), 0.0) / 400.0).astype('float32')

    if 'upstream_h' in df.columns:
        up_raw = pd.to_numeric(df['upstream_h'], errors='coerce').to_numpy(dtype='float64')
        up_ok = np.isfinite(up_raw) & (up_raw >= 0.0)
        up_log = np.where(up_ok, np.log1p(np.maximum(up_raw, 0.0)), 0.0)
        if flow_scaler:
            mu = float(flow_scaler.get('mean', 0.0))
            sd = max(float(flow_scaler.get('scale', 1.0)), 1e-8)
            up_log = np.where(up_ok, (up_log - mu) / sd, 0.0)
        out['upstream_h'] = up_log.astype('float32')
        out['upstream_h_known'] = up_ok.astype('float32')
    else:
        out['upstream_h'] = np.zeros(len(full_idx), dtype='float32')
        out['upstream_h_known'] = np.zeros(len(full_idx), dtype='float32')

    h_sin, h_cos = add_hourly_cyclical_features(full_idx)
    out['hour_sin'] = h_sin
    out['hour_cos'] = h_cos
    return out


def align_hourly_to_daily_anchors(
    site_ids: List[str],
    anchor_dates: List[pd.Timestamp],
    hourly_by_site: Dict[str, pd.DataFrame],
    *,
    encoder_hours: int = HOURLY_ENCODER_HOURS,
    decoder_hours: int = HOURLY_DECODER_HOURS,
    tail_days: int = TAIL_DAYS,
    max_gap_hours: int = 3,
) -> Dict[str, np.ndarray]:
    """
    Align native hourly windows to a list of daily training sample `(site_id, anchor_date)` pairs.

    For each anchor date `D` (anchor timestamp = end of day `D` at 23:00 UTC):
      - Hourly encoder covers `(D 23:00 - encoder_hours + 1h) .. (D 23:00)` (`encoder_hours` steps)
      - Hourly decoder covers `(D+1 00:00) .. (D+1 00:00 + decoder_hours - 1h)` (`decoder_hours` steps)
      - Hourly persistence anchor is `q_hourly` at `D 23:00`
      - Optional diurnal tail target (`(N, tail_days, 3)`) estimates empirical
        `(rel_amp, peak_sin, peak_cos)` over Days 5..14 when hourly obs exist.

    Samples whose station lacks contiguous hourly observations receive finite
    zeros and `hourly_mask[i] = 0.0` so masked multi-task training never skips
    daily-only Caravan / CAMELS-CL basins.
    """
    n = len(site_ids)
    n_enc_f = len(HOURLY_ENCODER_FEATURES)
    n_dec_f = len(HOURLY_DECODER_FEATURES)

    h_enc = np.zeros((n, encoder_hours, n_enc_f), dtype='float32')
    h_dec = np.zeros((n, decoder_hours, n_dec_f), dtype='float32')
    h_pers = np.zeros((n, 1), dtype='float32')
    h_tgt = np.zeros((n, decoder_hours, 1), dtype='float32')
    h_mask = np.zeros((n,), dtype='float32')
    tail_tgt = np.zeros((n, tail_days, 3), dtype='float32')
    tail_mask = np.zeros((n, tail_days), dtype='float32')

    lead_norm = (np.arange(1, decoder_hours + 1, dtype='float32') / float(decoder_hours))

    # Pre-extract fast numpy arrays per hourly station
    cache: Dict[str, Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]] = {}
    for sid, hdf in (hourly_by_site or {}).items():
        if hdf is None or hdf.empty:
            continue
        q_s = hdf['q_hourly'].interpolate(limit=max_gap_hours)
        enc_mat = hdf.reindex(columns=HOURLY_ENCODER_FEATURES, fill_value=0.0).copy()
        enc_mat['q_hourly'] = q_s
        dec_cols_present = [c for c in HOURLY_DECODER_FEATURES if c != 'lead_hour_norm']
        dec_mat = hdf.reindex(columns=dec_cols_present, fill_value=0.0).to_numpy(dtype='float32')
        cache[sid] = (
            hdf.index,
            enc_mat.to_numpy(dtype='float32'),
            dec_mat,
            q_s.to_numpy(dtype='float32'),
        )

    for i, (sid, adate) in enumerate(zip(site_ids, anchor_dates)):
        if sid not in cache:
            continue
        idx, enc_arr, dec_arr, q_arr = cache[sid]
        anchor_ts = pd.Timestamp(adate).normalize()
        if anchor_ts.tzinfo is None:
            anchor_ts = anchor_ts.tz_localize('UTC')
        else:
            anchor_ts = anchor_ts.tz_convert('UTC')
        anchor_hr = anchor_ts + pd.Timedelta(hours=23)
        pos = idx.get_indexer([anchor_hr])[0]
        if pos < 0:
            continue
        e0 = pos - encoder_hours + 1
        d0 = pos + 1
        d1 = d0 + decoder_hours
        if e0 < 0 or d1 > len(idx):
            continue

        e_slice = enc_arr[e0:pos + 1]
        y_slice = q_arr[d0:d1]
        if not (np.isfinite(e_slice).all() and np.isfinite(y_slice).all()):
            continue

        h_enc[i] = e_slice
        # Build decoder slice inserting lead_hour_norm at its canonical index
        d_sub = dec_arr[d0:d1]
        lead_pos = HOURLY_DECODER_FEATURES.index('lead_hour_norm')
        h_dec[i, :, :lead_pos] = d_sub[:, :lead_pos]
        h_dec[i, :, lead_pos] = lead_norm
        h_dec[i, :, lead_pos + 1:] = d_sub[:, lead_pos:]
        h_pers[i, 0] = q_arr[pos]
        h_tgt[i, :, 0] = y_slice
        h_mask[i] = 1.0

        # Extract diurnal envelope targets for Days 5..(4 + tail_days) if available
        for td in range(tail_days):
            t0 = d1 + td * 24
            t1 = t0 + 24
            if t1 > len(idx):
                break
            day_q = q_arr[t0:t1]
            if not np.isfinite(day_q).all():
                continue
            day_mean = float(np.mean(day_q))
            amp = float(0.5 * (np.max(day_q) - np.min(day_q)))
            peak_h = int(np.argmax(day_q))
            ang = 2.0 * np.pi * peak_h / 24.0
            tail_tgt[i, td, 0] = np.clip(amp, 0.0, 2.0)
            tail_tgt[i, td, 1] = np.sin(ang)
            tail_tgt[i, td, 2] = np.cos(ang)
            tail_mask[i, td] = 1.0

    return {
        'hourly_encoder_input': h_enc,
        'hourly_decoder_input': h_dec,
        'hourly_persistence_input': h_pers,
        'hourly_target': h_tgt,
        'hourly_mask': h_mask,
        'tail_diurnal_target': tail_tgt,
        'tail_diurnal_mask': tail_mask,
    }
