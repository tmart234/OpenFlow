"""
Phase 3 training driver.

Reads the normalized per-station daily-indexed dataset produced by
combine_data + normalize_data, builds station-aware encoder-decoder windows
with the no-flow-leakage invariant, splits chronologically with an embargo
gap, fits the seq2seq model, and persists everything inference needs
(model + scalers + station_index + basin_index + training_config).

Also logs the persistence baseline MAE on the test set so we can immediately
tell whether the model is doing anything useful (i.e. better than "tomorrow
== today").
"""

import json
import logging
import os
import shutil

import numpy as np
import pandas as pd
import tensorflow as tf

import combine_data
import normalize_data
import baselines
import windowing
import model as model_mod
from data import basin_zones, get_upstream

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

ENCODER_DAYS = windowing.ENCODER_DAYS
DECODER_DAYS = windowing.DECODER_DAYS

EPOCHS = 50               # early stopping decides the actual count
# Sample weight = 1 + EVENT_WEIGHT * mean |target - persistence| (scaled log
# flow), renormalised to mean 1. Most windows are steady, so an unweighted
# loss rewards near-flat forecasts; this puts the rises and recessions --
# the windows a forecast exists for -- back in charge.
EVENT_WEIGHT = 2.0
BATCH_SIZE = 64
LEARNING_RATE = float(os.getenv('OPENFLOW_LEARNING_RATE', '') or 1e-3)
PATIENCE = 6              # epochs without val improvement before stopping
LR_PATIENCE = 3           # epochs before ReduceLROnPlateau halves LR
# Per-lead loss weight (1 / persistence MAE on that lead) ** LEAD_WEIGHT_POWER,
# mean 1. Day-1 errors are small next to day-14 errors, so an unweighted loss
# barely cares about tomorrow; 0 switches this off.
LEAD_WEIGHT_POWER = 1.0
# Huber loss threshold (scaled log flow). Day-to-day changes are mostly well
# under 0.05, so 0.05 makes the loss absolute-error-like (median-seeking):
# far fewer spurious wiggles on ordinary days than a squared-error loss, which
# chases the rare big changes. Verified with evaluate.py on held-out years.
HUBER_DELTA = 0.05
# Members of the averaged ensemble (model.average_ensemble), each from its own
# random seed. Averaging removes much of one network's day-to-day noise.
ENSEMBLE_SIZE = int(os.getenv('OPENFLOW_ENSEMBLE_SIZE', '') or 3)
SEED = 20261103
# Probabilistic band (model.QuantileBand): forecast quantiles of daily min /
# max flow around the point forecast, trained with the pinball loss behind a
# stop-gradient (the point forecast is unchanged) and calibrated per lead day
# on the validation split. OPENFLOW_BAND=0 trains the point model only.
QUANTILES = (model_mod.DEFAULT_QUANTILES
             if os.getenv('OPENFLOW_BAND', '1').strip() not in ('0', 'false', 'False') else ())
# Per-river gain on the decoder's upstream_change (model.StationUpstreamGain),
# on top of the shared linear skip. Rivers whose upstream gauges carry almost
# all of their flow and rivers where they carry a fraction otherwise fight
# over one coefficient. Leave-years-out CV with upstream gauges on three more
# rivers (docs/MODEL_DESIGN.md): day-1 error better in every fold, 14-day
# mean unchanged. OPENFLOW_RIVER_SKIP=0 switches it off.
RIVER_SKIP = os.getenv('OPENFLOW_RIVER_SKIP', '1').strip() not in ('0', 'false', 'False')
# Also score the held-out ensemble with the weather forecasts actually issued
# (live_forcing.py; Open-Meteo archive, 2024 on) instead of the observed
# weather, and add that to quality_report. Off by default: it downloads the
# archive (~70 requests) and the free API can rate-limit.
LIVE_FORCING = os.getenv('OPENFLOW_LIVE_FORCING', '').strip() in ('1', 'true', 'True')
# Inject archived real weather forecasts (Open-Meteo Previous Runs 2024+ /
# NOAA GEFS v12 reforecasts 2000-2019) from the feature-store cache into the
# decoder window during training when available, closing the observed-vs-live
# forcing gap. OPENFLOW_TRAIN_REAL_FORECASTS=0 reverts to observed-only decoder.
TRAIN_REAL_FORECASTS = os.getenv('OPENFLOW_TRAIN_REAL_FORECASTS', '1').strip() not in ('0', 'false', 'False')
# After the held-out evaluation, retrain every member on ALL windows (train +
# val + test) for the epochs and learning-rate schedule early stopping chose,
# so the published model has also learned from the most recent years (the
# test split is the newest ~2 years, floods included). quality_report.* still
# describes the held-out run of the same recipe. OPENFLOW_FINAL_REFIT=0 ships
# the evaluated ensemble instead.
FINAL_REFIT = os.getenv('OPENFLOW_FINAL_REFIT', '1').strip() not in ('0', 'false', 'False')
# Phase 5 regional scaling & zero-shot transfer levers:
#   - OPENFLOW_LSTM_UNITS (default 64; recommend 128-256 for 50-100+ river runs)
#   - OPENFLOW_STATION_DROPOUT (default 0.1; recommend 0.3 for regional transfer)
#   - OPENFLOW_STATIC_ATTRIBUTES=1 adds 6th `static_input` (18 EPA StreamCat
#     physical attributes + attribute-gated upstream skip); opt-in while mobile
#     apps migrate to the Phase 4 Feature Feed / 6-input schema.
#   - OPENFLOW_SPECIFIC_DISCHARGE=1 normalizes flow to mm/day (area-normalized)
#     before log1p + z-score and inverts back to cfs for evaluation & inference.
LSTM_UNITS = int(os.getenv('OPENFLOW_LSTM_UNITS', '') or 64)
STATION_DROPOUT = float(os.getenv('OPENFLOW_STATION_DROPOUT', '') or 0.1)
USE_STATIC_ATTRIBUTES = os.getenv('OPENFLOW_STATIC_ATTRIBUTES', '0').strip() in ('1', 'true', 'True')
SPECIFIC_DISCHARGE = os.getenv('OPENFLOW_SPECIFIC_DISCHARGE', '0').strip() in ('1', 'true', 'True')
# Phase 6-8 scaling & modeling levers:
#   - OPENFLOW_PRUNE_DEAD_FEATURES=1 drops constant-zero/disabled feature groups
#     before building windows & compiling LSTMs (keeps active feature dims lean).
#   - OPENFLOW_SEASONAL_ENCODER=1 enables the Phase 8 Dual-Clock 36x10-day
#     seasonal water-year encoder feeding encoder_lstm's initial state.
#   - OPENFLOW_FORGET_GATE_BIAS sets explicit LSTM forget-gate bias (e.g. 3.0).
#   - OPENFLOW_LOSS selects point loss: 'huber' (default), 'asymmetric_huber', 'nse'.
PRUNE_DEAD_FEATURES = os.getenv('OPENFLOW_PRUNE_DEAD_FEATURES', '0').strip() in ('1', 'true', 'True')
USE_SEASONAL_ENCODER = os.getenv('OPENFLOW_SEASONAL_ENCODER', '0').strip() in ('1', 'true', 'True')
SEASONAL_UNITS = int(os.getenv('OPENFLOW_SEASONAL_UNITS', '') or 32)
FORGET_GATE_BIAS = float(os.getenv('OPENFLOW_FORGET_GATE_BIAS', '') or 0.0)
LOSS_TYPE = os.getenv('OPENFLOW_LOSS', 'huber').strip().lower() or 'huber'
UNDERPREDICT_WEIGHT = float(os.getenv('OPENFLOW_UNDERPREDICT_WEIGHT', '') or 1.5)
GPU_DEFAULT_BATCH_SIZE = 256


def _has_active_gpu() -> bool:
    if os.getenv('OPENFLOW_USE_GPU', '1').strip() in ('0', 'false', 'False'):
        return False
    try:
        return bool(tf.config.list_logical_devices('GPU'))
    except Exception:
        return False


def effective_batch_size(has_gpu: bool = None) -> int:
    """
    Resolve training batch size from `OPENFLOW_BATCH_SIZE`:
      - explicit positive integer -> use it directly
      - unset / 'auto' -> 256 when a GPU is active (keeps RTX 6000 cuDNN
        LSTMs saturated), or `BATCH_SIZE` (64) on CPU runners.
    """
    raw = os.getenv('OPENFLOW_BATCH_SIZE', '').strip().lower()
    if raw and raw != 'auto':
        val = int(raw)
        if val > 0:
            return val
    gpu = _has_active_gpu() if has_gpu is None else bool(has_gpu)
    return GPU_DEFAULT_BATCH_SIZE if gpu else BATCH_SIZE


def configure_compute() -> dict:
    """
    Configure TensorFlow for either GitHub Actions CPU or local/self-hosted
    NVIDIA GPU (e.g. RTX 6000):
      - Respects `OPENFLOW_USE_GPU=0` to force CPU.
      - Enables dynamic GPU VRAM growth (`set_memory_growth`) so TF doesn't
        reserve 100% of VRAM up front.
      - Enables TF32 matmuls on Ampere/Ada/Blackwell GPUs (`OPENFLOW_TF32=1`
        default) for ~2x speedup with float32 dynamic range and identical .h5 /
        CoreML / TFLite compatibility.
      - Supports optional XLA JIT (`OPENFLOW_XLA=1`).
    """
    use_gpu = os.getenv('OPENFLOW_USE_GPU', '1').strip() not in ('0', 'false', 'False')
    gpus = tf.config.list_physical_devices('GPU')
    active_gpus = []
    if not use_gpu and gpus:
        try:
            tf.config.set_visible_devices([], 'GPU')
        except RuntimeError:
            # Physical devices already initialized; fall through cleanly.
            pass
    elif use_gpu and gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
            active_gpus.append(gpu.name)

    has_gpu = bool(active_gpus) and _has_active_gpu()
    tf32 = False
    if has_gpu and os.getenv('OPENFLOW_TF32', '1').strip() not in ('0', 'false', 'False'):
        try:
            tf.config.experimental.enable_tensor_float_32_execution(True)
            tf32 = True
        except Exception:
            tf32 = False

    xla = os.getenv('OPENFLOW_XLA', '0').strip() in ('1', 'true', 'True')
    if xla:
        try:
            tf.config.optimizer.set_jit(True)
        except Exception:
            xla = False

    bs = effective_batch_size(has_gpu=has_gpu)
    info = {
        'device': 'gpu' if has_gpu else 'cpu',
        'gpus': active_gpus if has_gpu else [],
        'batch_size': bs,
        'learning_rate': LEARNING_RATE,
        'tf32': tf32,
        'xla': xla,
    }
    logger.info(
        "Compute configured: device=%s gpus=%s batch_size=%d lr=%g tf32=%s xla=%s",
        info['device'], info['gpus'] or ['CPU'], bs, LEARNING_RATE, tf32, xla,
    )
    return info


_PROTO_SAFE_MAX_BYTES = 256 * 1024 * 1024  # keep well below TF's 2 GB GraphDef Const limit


def _total_nbytes(obj) -> int:
    if isinstance(obj, dict):
        return sum(_total_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_total_nbytes(v) for v in obj)
    return int(getattr(obj, 'nbytes', 0))


def _make_fit_dataset(x, y, w, batch_size: int, shuffle: bool = False, seed: int = None):
    """
    Build an asynchronously prefetched tf.data.Dataset for GPU/large training.

    Automatically switches from `from_tensor_slices` to a pre-batched
    `from_generator` stream whenever the payload exceeds 256 MB so large
    regional datasets never hit TensorFlow's 2 GB tensor-constant protobuf crash.
    """
    n = len(next(iter(x.values()))) if isinstance(x, dict) else len(x)
    if _total_nbytes((x, y, w)) < _PROTO_SAFE_MAX_BYTES:
        ds = tf.data.Dataset.from_tensor_slices((x, y, w))
        if shuffle:
            ds = ds.shuffle(buffer_size=min(max(n, 1), 65536), seed=seed, reshuffle_each_iteration=True)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    def _spec(arr):
        if isinstance(arr, dict):
            return {k: tf.TensorSpec(shape=(None,) + tuple(v.shape[1:]), dtype=tf.as_dtype(v.dtype))
                    for k, v in arr.items()}
        return tf.TensorSpec(shape=(None,) + tuple(arr.shape[1:]), dtype=tf.as_dtype(arr.dtype))

    def _slice(arr, idx):
        return {k: v[idx] for k, v in arr.items()} if isinstance(arr, dict) else arr[idx]

    epoch_counter = [0]

    def _gen():
        order = np.arange(n, dtype=np.int64)
        if shuffle:
            rng_seed = None if seed is None else int(seed) + epoch_counter[0]
            epoch_counter[0] += 1
            np.random.default_rng(rng_seed).shuffle(order)
        for start in range(0, n, batch_size):
            b_idx = order[start:start + batch_size]
            yield _slice(x, b_idx), _slice(y, b_idx), _slice(w, b_idx)

    return tf.data.Dataset.from_generator(
        _gen, output_signature=(_spec(x), _spec(y), _spec(w)),
    ).prefetch(tf.data.AUTOTUNE)


def _save_keras_model(model_obj, base_path):
    """
    Save the trained model.

    Keras 2.13's preferred format is still .h5; the .h5 is the canonical
    training output and the source of truth for Phase 6 mobile conversion
    (CoreML + TFLite). See docs/INFERENCE.md.
    """
    h5_path = os.path.join(base_path, 'lstm_model.h5')
    model_obj.save(h5_path)
    return h5_path


def _summarize_per_horizon(y_true, y_pred):
    """Per-horizon (day 1..14) MAE on the scaled target; both arrays (N, H, 2)."""
    err = np.abs(y_true - y_pred)
    return err.mean(axis=(0, 2)).tolist()


def _persistence_pred_for_samples(test_samples):
    """
    Persistence prediction for the test set, in the scaled target space:
    every forecast day's flow equals the last encoder-day flow, broadcast
    across the horizon. windowing.WindowedSample already stores this value
    as `persistence_anchor` so it's a straight lift.
    """
    horizon = test_samples[0].target_Y.shape[0]
    preds = [np.tile(s.persistence_anchor, (horizon, 1)) for s in test_samples]
    return np.stack(preds).astype('float32')


def event_weights(inputs, targets, event_weight: float = EVENT_WEIGHT) -> np.ndarray:
    """Per-window weights emphasising change from persistence (mean 1)."""
    change = np.abs(targets - inputs['persistence_input'][:, None, :]).mean(axis=(1, 2))
    w = 1.0 + event_weight * change
    return (w / w.mean()).astype('float32')


def lead_weights(inputs, targets, power: float = LEAD_WEIGHT_POWER) -> np.ndarray:
    """Per-lead-day weights (1 / persistence MAE) ** power, mean 1; shape (H,)."""
    mae = np.abs(targets - inputs['persistence_input'][:, None, :]).mean(axis=(0, 2))
    w = (1.0 / np.maximum(mae, 1e-6)) ** power
    return (w / w.mean()).astype('float32')


def station_nse_weights(station_ids, targets, eps: float = 0.1) -> np.ndarray:
    """
    Kratzert et al. (2019) per-basin NSE* inverse-variance weights:
        w_s = 1 / (var(y_s) + eps^2), renormalized to mean 1 across windows.
    """
    st = np.asarray(station_ids).reshape(-1)
    y = np.asarray(targets, dtype='float64')
    w = np.ones(len(st), dtype='float64')
    eps_sq = float(eps) * float(eps)
    for sid in np.unique(st):
        m = st == sid
        if m.any():
            var_s = float(np.var(y[m]))
            w[m] = 1.0 / (var_s + eps_sq)
    return (w / max(float(w.mean()), 1e-8)).astype('float32')


def sample_weights(inputs, targets, lead_power: float = None,
                   loss_type: str = None) -> np.ndarray:
    """Event weights per window, times lead weights per day (and per-station NSE* weights when loss_type=='nse')."""
    w = event_weights(inputs, targets)
    lt = (LOSS_TYPE if loss_type is None else str(loss_type).strip().lower())
    if lt == 'nse' and isinstance(inputs, dict) and 'station_input' in inputs:
        w = w * station_nse_weights(inputs['station_input'], targets)
        w = (w / max(float(w.mean()), 1e-8)).astype('float32')
    power = LEAD_WEIGHT_POWER if lead_power is None else lead_power
    if not power:
        return w
    return (w[:, None] * lead_weights(inputs, targets, power)[None, :]).astype('float32')


def _build_member(num_stations, num_basins, static_features: int = 0,
                  encoder_features=None, decoder_features=None,
                  seasonal_steps: int = 0, seasonal_features: int = 0):
    enc_feats = list(encoder_features) if encoder_features is not None else list(windowing.ENCODER_FEATURES)
    dec_feats = list(decoder_features) if decoder_features is not None else list(windowing.DECODER_FEATURES)
    up_idx = (dec_feats.index('upstream_change')
              if (RIVER_SKIP and 'upstream_change' in dec_feats) else None)
    return model_mod.build_encoder_decoder(
        num_stations=num_stations,
        num_basins=num_basins,
        encoder_features=len(enc_feats),
        decoder_features=len(dec_feats),
        target_features=len(windowing.TARGET_FEATURES),
        encoder_days=ENCODER_DAYS,
        decoder_days=DECODER_DAYS,
        lstm_units=LSTM_UNITS,
        station_dropout=STATION_DROPOUT,
        learning_rate=LEARNING_RATE,
        huber_delta=HUBER_DELTA,
        quantiles=QUANTILES or None,
        upstream_change_index=up_idx,
        static_features=static_features,
        seasonal_steps=seasonal_steps,
        seasonal_features=seasonal_features,
        seasonal_units=SEASONAL_UNITS,
        forget_gate_bias=FORGET_GATE_BIAS,
        loss_type=LOSS_TYPE,
        underpredict_weight=UNDERPREDICT_WEIGHT,
        nse_per_station_weighted=(LOSS_TYPE == 'nse'),
    )


def _monitor(net):
    """Early stopping / LR schedule follow the point forecast's validation loss."""
    return f'val_{model_mod.POINT_OUTPUT}_loss' if model_mod.has_band(net) else 'val_loss'


def _is_indexed_dataset(obj) -> bool:
    return hasattr(obj, 'to_tf_dataset') and hasattr(obj, 'targets_and_persistence')


def _scale_lr_schedule(lrs, step_ratio: float):
    """
    Resample an early-stopped per-epoch LR schedule when refitting on a larger
    dataset (e.g. 100% vs 70% windows) so total optimizer gradient steps match
    instead of over-stepping by ~43%.
    """
    if not lrs:
        return [LEARNING_RATE]
    if step_ratio is None or step_ratio >= 0.999 or step_ratio <= 0.0:
        return list(lrs)
    n_target = max(1, int(round(len(lrs) * float(step_ratio))))
    if n_target == len(lrs):
        return list(lrs)
    idx = np.linspace(0, len(lrs) - 1, n_target).round().astype(int)
    return [float(lrs[i]) for i in idx]


def fit_members(num_stations, num_basins, train_data, val_data, size=None, seed=SEED,
                static_features: int = 0, encoder_features=None, decoder_features=None,
                seasonal_steps: int = 0, seasonal_features: int = 0):
    """
    Fit `size` members with early stopping on val. Returns (members, schedules):
    schedules[i] is the per-epoch learning rate member i used up to its best
    epoch, which a refit replays. Accepts either stacked `(x_dict, y, w)` or
    zero-copy `(IndexedWindowDataset, None, w)`.
    """
    size = ENSEMBLE_SIZE if size is None else size
    tr_indexed = _is_indexed_dataset(train_data[0])
    va_indexed = _is_indexed_dataset(val_data[0])
    if tr_indexed:
        if not static_features and train_data[0].has_static:
            static_features = train_data[0].static_dim
        if (not seasonal_steps or not seasonal_features) and train_data[0].has_seasonal:
            seasonal_steps = train_data[0].seasonal_steps
            seasonal_features = train_data[0].seas_dim
    else:
        if not static_features and isinstance(train_data[0], dict) and 'static_input' in train_data[0]:
            static_features = int(train_data[0]['static_input'].shape[-1])
        if (not seasonal_steps or not seasonal_features) and isinstance(train_data[0], dict) and 'seasonal_input' in train_data[0]:
            seasonal_steps = int(train_data[0]['seasonal_input'].shape[1])
            seasonal_features = int(train_data[0]['seasonal_input'].shape[2])
    on_gpu = _has_active_gpu()
    bs = effective_batch_size(has_gpu=on_gpu)
    members, schedules = [], []
    for i in range(size):
        tf.keras.utils.set_random_seed(seed + i)
        net = _build_member(
            num_stations, num_basins, static_features=static_features,
            encoder_features=encoder_features, decoder_features=decoder_features,
            seasonal_steps=seasonal_steps, seasonal_features=seasonal_features)
        if i == 0:
            net.summary(print_fn=logger.info)
        monitor = _monitor(net)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor, patience=PATIENCE,
                restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor, factor=0.5, patience=LR_PATIENCE,
                min_lr=1e-5, verbose=1),
        ]
        if tr_indexed or va_indexed:
            has_b = model_mod.has_band(net)
            train_ds = (train_data[0].to_tf_dataset(
                bs, sample_weights=train_data[2], has_band=has_b, shuffle=True, seed=seed + i)
                if tr_indexed else _make_fit_dataset(
                    train_data[0], *model_mod.fit_targets(net, train_data[1], train_data[2]),
                    bs, shuffle=True, seed=seed + i))
            val_ds = (val_data[0].to_tf_dataset(
                bs, sample_weights=val_data[2], has_band=has_b, shuffle=False)
                if va_indexed else _make_fit_dataset(
                    val_data[0], *model_mod.fit_targets(net, *val_data[1:]), bs, shuffle=False))
            hist = net.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
                           callbacks=callbacks, verbose=2)
        else:
            y, w = model_mod.fit_targets(net, train_data[1], train_data[2])
            vy, vw = model_mod.fit_targets(net, *val_data[1:])
            if on_gpu or _total_nbytes((train_data[0], y, w)) >= _PROTO_SAFE_MAX_BYTES:
                train_ds = _make_fit_dataset(train_data[0], y, w, bs, shuffle=True, seed=seed + i)
                val_ds = _make_fit_dataset(val_data[0], vy, vw, bs, shuffle=False)
                hist = net.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
                               callbacks=callbacks, verbose=2)
            else:
                hist = net.fit(train_data[0], y, sample_weight=w,
                               validation_data=(val_data[0], vy, vw), epochs=EPOCHS, batch_size=bs,
                               callbacks=callbacks, verbose=2)
        best = int(np.argmin(hist.history[monitor])) + 1
        lrs = [float(v) for v in hist.history.get('lr', [])][:best] or [LEARNING_RATE] * best
        logger.info("Member %d/%d: best epoch %d of %d", i + 1, size, best, len(hist.history[monitor]))
        members.append(net)
        schedules.append(lrs)
    return members, schedules


def refit_members(num_stations, num_basins, all_data, schedules, seed=SEED,
                  static_features: int = 0, encoder_features=None, decoder_features=None,
                  seasonal_steps: int = 0, seasonal_features: int = 0,
                  step_ratio: float = 1.0):
    """
    Retrain each member from scratch on all windows, replaying its LR schedule.
    When `step_ratio < 1.0` (e.g. `N_train / N_all`), scales the epoch count and
    resamples the LR schedule so total gradient steps match the early-stopped run.
    """
    all_indexed = _is_indexed_dataset(all_data[0])
    if all_indexed:
        if not static_features and all_data[0].has_static:
            static_features = all_data[0].static_dim
        if (not seasonal_steps or not seasonal_features) and all_data[0].has_seasonal:
            seasonal_steps = all_data[0].seasonal_steps
            seasonal_features = all_data[0].seas_dim
    else:
        if not static_features and isinstance(all_data[0], dict) and 'static_input' in all_data[0]:
            static_features = int(all_data[0]['static_input'].shape[-1])
        if (not seasonal_steps or not seasonal_features) and isinstance(all_data[0], dict) and 'seasonal_input' in all_data[0]:
            seasonal_steps = int(all_data[0]['seasonal_input'].shape[1])
            seasonal_features = int(all_data[0]['seasonal_input'].shape[2])
    on_gpu = _has_active_gpu()
    bs = effective_batch_size(has_gpu=on_gpu)
    members = []
    for i, raw_lrs in enumerate(schedules):
        lrs = _scale_lr_schedule(raw_lrs, step_ratio)
        tf.keras.utils.set_random_seed(seed + 1000 + i)
        net = _build_member(
            num_stations, num_basins, static_features=static_features,
            encoder_features=encoder_features, decoder_features=decoder_features,
            seasonal_steps=seasonal_steps, seasonal_features=seasonal_features)
        sched = tf.keras.callbacks.LearningRateScheduler(lambda epoch, lr, lrs=lrs: lrs[min(epoch, len(lrs) - 1)])
        if all_indexed:
            all_ds = all_data[0].to_tf_dataset(
                bs, sample_weights=all_data[2], has_band=model_mod.has_band(net),
                shuffle=True, seed=seed + 1000 + i)
            net.fit(all_ds, epochs=len(lrs), callbacks=[sched], verbose=2)
        else:
            y, w = model_mod.fit_targets(net, all_data[1], all_data[2])
            if on_gpu or _total_nbytes((all_data[0], y, w)) >= _PROTO_SAFE_MAX_BYTES:
                all_ds = _make_fit_dataset(all_data[0], y, w, bs, shuffle=True, seed=seed + 1000 + i)
                net.fit(all_ds, epochs=len(lrs), callbacks=[sched], verbose=2)
            else:
                net.fit(all_data[0], y, sample_weight=w, epochs=len(lrs),
                        batch_size=bs, callbacks=[sched], verbose=2)
        logger.info("Refit member %d/%d on all windows for %d epochs (scaled from %d, step_ratio=%.2f)",
                    i + 1, len(schedules), len(lrs), len(raw_lrs), float(step_ratio))
        members.append(net)
    return members


def _concat_inputs(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _train_fit_mask(raw: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15) -> np.ndarray:
    """Boolean row mask covering only dates <= last target day of the training split."""
    dates = pd.to_datetime(raw['Date'])
    first = dates.min()
    last_anchor = dates.max() - pd.Timedelta(days=ENCODER_DAYS + DECODER_DAYS - 1)
    if pd.isna(first) or pd.isna(last_anchor) or last_anchor <= first:
        return np.ones(len(raw), dtype=bool)
    train_frac = 1.0 - val_frac - test_frac
    train_anchor_end = first + pd.Timedelta(days=int((last_anchor - first).days * train_frac))
    # Any validation window starts >= train_anchor_end + DECODER_DAYS, so its
    # first target day is >= train_anchor_end + ENCODER_DAYS + DECODER_DAYS.
    cutoff = train_anchor_end + pd.Timedelta(days=ENCODER_DAYS + DECODER_DAYS - 1)
    return (dates <= cutoff).to_numpy()


def _reload_env_settings():
    """Refresh module-level training toggles from current OPENFLOW_* env vars."""
    global LEARNING_RATE, ENSEMBLE_SIZE, QUANTILES, RIVER_SKIP, LIVE_FORCING
    global TRAIN_REAL_FORECASTS, FINAL_REFIT, LSTM_UNITS, STATION_DROPOUT
    global USE_STATIC_ATTRIBUTES, SPECIFIC_DISCHARGE, PRUNE_DEAD_FEATURES
    global USE_SEASONAL_ENCODER, SEASONAL_UNITS, FORGET_GATE_BIAS, LOSS_TYPE
    global UNDERPREDICT_WEIGHT

    LEARNING_RATE = float(os.getenv('OPENFLOW_LEARNING_RATE', '') or 1e-3)
    ENSEMBLE_SIZE = int(os.getenv('OPENFLOW_ENSEMBLE_SIZE', '') or 3)
    QUANTILES = (model_mod.DEFAULT_QUANTILES
                 if os.getenv('OPENFLOW_BAND', '1').strip() not in ('0', 'false', 'False') else ())
    RIVER_SKIP = os.getenv('OPENFLOW_RIVER_SKIP', '1').strip() not in ('0', 'false', 'False')
    LIVE_FORCING = os.getenv('OPENFLOW_LIVE_FORCING', '').strip() in ('1', 'true', 'True')
    TRAIN_REAL_FORECASTS = os.getenv('OPENFLOW_TRAIN_REAL_FORECASTS', '1').strip() not in ('0', 'false', 'False')
    FINAL_REFIT = os.getenv('OPENFLOW_FINAL_REFIT', '1').strip() not in ('0', 'false', 'False')
    LSTM_UNITS = int(os.getenv('OPENFLOW_LSTM_UNITS', '') or 64)
    STATION_DROPOUT = float(os.getenv('OPENFLOW_STATION_DROPOUT', '') or 0.1)
    USE_STATIC_ATTRIBUTES = os.getenv('OPENFLOW_STATIC_ATTRIBUTES', '0').strip() in ('1', 'true', 'True')
    SPECIFIC_DISCHARGE = os.getenv('OPENFLOW_SPECIFIC_DISCHARGE', '0').strip() in ('1', 'true', 'True')
    PRUNE_DEAD_FEATURES = os.getenv('OPENFLOW_PRUNE_DEAD_FEATURES', '0').strip() in ('1', 'true', 'True')
    USE_SEASONAL_ENCODER = os.getenv('OPENFLOW_SEASONAL_ENCODER', '0').strip() in ('1', 'true', 'True')
    SEASONAL_UNITS = int(os.getenv('OPENFLOW_SEASONAL_UNITS', '') or 32)
    FORGET_GATE_BIAS = float(os.getenv('OPENFLOW_FORGET_GATE_BIAS', '') or 0.0)
    LOSS_TYPE = os.getenv('OPENFLOW_LOSS', 'huber').strip().lower() or 'huber'
    UNDERPREDICT_WEIGHT = float(os.getenv('OPENFLOW_UNDERPREDICT_WEIGHT', '') or 1.5)


def main():
    _cache_dir = os.getenv('OPENFLOW_CACHE_DIR', '').strip() or os.path.expanduser('~/.cache/openflow_dataset_cache')
    _pause_flag = os.path.join(_cache_dir, '.pause_before_train')
    if os.path.exists(_pause_flag):
        import time as _time
        logger.info("==> PAUSED BEFORE STAGE 6 (RTX 6000 Ada Training): waiting until %s is removed", _pause_flag)
        while os.path.exists(_pause_flag):
            _time.sleep(5)
        logger.info("==> Pause flag removed; resuming Stage 6 (RTX 6000 Ada Training)")
    compute_info = configure_compute()
    base_path = combine_data.get_base_path()
    from data import build_station_attributes as bsa
    station_attrs = bsa.load_station_attributes()

    # 1. Pull and normalize the data spine. (Combine_data is responsible for
    #    fetch + daily indexing + gap handling + SWE wiring + HUC8 tagging;
    #    save_combined_data inside combine_data writes the raw combined CSV plus
    #    normalized CSV and scalers/station_index/basin_index JSON.)
    # OPENFLOW_REUSE_COMBINED=1 re-normalizes the combined CSV a previous run
    # wrote instead of re-fetching every source (model iteration; not for CI).
    cached = os.path.join(base_path, 'openFlowML', 'combined_data_all_sites.csv')
    flow_units = 'cfs'
    station_areas_km2 = None

    def _resolve_areas(raw_df):
        if not SPECIFIC_DISCHARGE or raw_df is None or 'site_id' not in raw_df.columns:
            return 'cfs', None
        sites = sorted(raw_df['site_id'].dropna().unique())
        areas = bsa.station_areas_map(sites, station_attrs)
        missing_a = [s for s in sites if s not in areas]
        if missing_a:
            logger.warning("OPENFLOW_SPECIFIC_DISCHARGE requested but missing area_km2 for %s; falling back to cfs",
                           missing_a[:5])
            return 'cfs', None
        logger.info("Using area-normalized specific discharge (mm/day) across %d sites", len(areas))
        return 'mm_day', areas

    if os.getenv('OPENFLOW_REUSE_COMBINED', '').strip() in ('1', 'true', 'True') and os.path.exists(cached):
        logger.info("Reusing %s (OPENFLOW_REUSE_COMBINED)", cached)
        raw = pd.read_csv(cached)
        flow_units, station_areas_km2 = _resolve_areas(raw)
        data = normalize_data.normalize_data(
            raw, artifacts_dir=base_path, fit_mask=_train_fit_mask(raw),
            station_areas_km2=station_areas_km2)
        if data is not None:
            data.to_csv(os.path.join(base_path, 'openFlowML', 'normalized_data.csv'), index=False)
    else:
        prev_skip = os.environ.get('OPENFLOW_SKIP_COMBINE_NORMALIZE')
        os.environ['OPENFLOW_SKIP_COMBINE_NORMALIZE'] = '1'
        try:
            data = combine_data.main()
        finally:
            if prev_skip is None:
                os.environ.pop('OPENFLOW_SKIP_COMBINE_NORMALIZE', None)
            else:
                os.environ['OPENFLOW_SKIP_COMBINE_NORMALIZE'] = prev_skip
        if os.path.exists(cached):
            # Fit scalers strictly on training-split dates so validation and
            # test statistics cannot leak into normalization or quality_report.
            raw = (data if (data is not None and not data.empty and 'station_idx' not in data.columns)
                   else pd.read_csv(cached))
            flow_units, station_areas_km2 = _resolve_areas(raw)
            refit_norm = normalize_data.normalize_data(
                raw, artifacts_dir=base_path, fit_mask=_train_fit_mask(raw),
                station_areas_km2=station_areas_km2)
            if refit_norm is not None and not refit_norm.empty:
                data = refit_norm
                data.to_csv(os.path.join(base_path, 'openFlowML', 'normalized_data.csv'), index=False)
    if data is None or data.empty:
        raise ValueError("combine_data returned no usable data")

    # 2. Sanity-check spine outputs the rest of training relies on.
    required = {'station_idx', 'basin_idx', 'site_id', 'Date',
                'Min Flow', 'Max Flow', 'TMIN', 'TMAX',
                'precipitation',
                'SWE', 'soil_moisture', 'sm_observed',
                'drought_index',
                'reservoir_storage', 'reservoir_release', 'reservoir_observed',
                'upstream_flow', 'upstream_observed',
                *windowing.BASIN_PRECIP_FEATURES, 'basin_precip_observed',
                'doy_sin', 'doy_cos'}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Normalized dataset is missing expected columns: {sorted(missing)}")

    with open(os.path.join(base_path, 'scalers.json')) as f:
        scalers = json.load(f)
    with open(os.path.join(base_path, 'station_index.json')) as f:
        station_index = json.load(f)
    with open(os.path.join(base_path, 'basin_index.json')) as f:
        basin_index = json.load(f)

    # Optional Phase 5 static catchment attributes (`static_input`).
    static_features = None
    static_scalers = None
    static_vectors = None
    if USE_STATIC_ATTRIBUTES:
        train_sites = sorted(station_index.keys())
        covered = [s for s in train_sites if isinstance(station_attrs.get(s), dict)]
        if covered:
            static_features = list(bsa.STATIC_FEATURE_NAMES)
            static_scalers = bsa.fit_static_scalers(station_attrs, train_sites, static_features)
            static_vectors = bsa.build_static_vectors(train_sites, station_attrs, static_scalers, static_features)
            logger.info("Enabled Phase 5 static catchment attributes (%d features across %d/%d sites)",
                        len(static_features), len(covered), len(train_sites))
        else:
            logger.warning("OPENFLOW_STATIC_ATTRIBUTES=1 set but no sites found in station_attributes.json")

    # 3. Build station-aware windows with no flow leakage in the decoder,
    #    using scalers for physically consistent mass-balance upstream_change.
    #    When cached archived weather forecasts (Open-Meteo Previous Runs /
    #    GEFS v12) are available and TRAIN_REAL_FORECASTS is enabled, inject
    #    real forecasts + ensemble spread into the decoder.
    forecast_table = None
    if TRAIN_REAL_FORECASTS:
        fc_dir = os.getenv('OPENFLOW_REFORECAST_DIR', '').strip() or combine_data._resolve_cache_dir()
        if fc_dir:
            try:
                from data import get_gefs_reforecast
                ft = get_gefs_reforecast.load_reforecast_table(fc_dir)
                if ft is not None and not ft.empty:
                    dates_s = pd.to_datetime(data['Date'])
                    first_d = dates_s.min()
                    last_a = dates_s.max() - pd.Timedelta(days=ENCODER_DAYS + DECODER_DAYS - 1)
                    train_span = max(int((last_a - first_d).days * 0.70), 0) if pd.notna(first_d) and pd.notna(last_a) else 0
                    train_issue_end = first_d + pd.Timedelta(days=train_span + ENCODER_DAYS - 1)
                    train_fc_rows = int((pd.to_datetime(ft['issue_date']) <= train_issue_end).sum())
                    if train_fc_rows > 0:
                        forecast_table = ft
                        logger.info(
                            "Loaded %d archived weather forecast rows (%d in train split) from %s for real-forecast decoder training",
                            len(forecast_table), train_fc_rows, fc_dir,
                        )
                    else:
                        logger.info(
                            "Archived forecasts in %s start at %s (after train split end %s); "
                            "skipping decoder injection so held-out evaluation matches training distribution",
                            fc_dir, pd.to_datetime(ft['issue_date']).min().date(), train_issue_end.date(),
                        )
            except Exception as e:
                logger.warning("Archived forecast table skipped: %s", e)

    disabled_sources = sorted(
        name for name in ('SMAP', 'DROUGHT', 'RESERVOIR', 'UPSTREAM', 'BASIN_PRECIP',
                          'ENERGY', 'HYDRO_FORCING', 'GRIDDED_SWE', 'GROUNDWATER', 'PRIOR')
        if os.getenv(f'OPENFLOW_DISABLE_{name}', '').strip() in ('1', 'true', 'True'))
    has_real_fc = bool(forecast_table is not None and not forecast_table.empty)

    active_enc_features = list(windowing.ENCODER_FEATURES)
    active_dec_features = list(windowing.DECODER_FEATURES)
    pruned_features = []
    if PRUNE_DEAD_FEATURES:
        active_enc_features, active_dec_features, pruned_features = windowing.prune_dead_features(
            active_enc_features, active_dec_features,
            scalers=scalers, disabled_sources=disabled_sources,
            real_forecast_training=has_real_fc,
        )
        if pruned_features:
            logger.info("Pruned %d dead/disabled features (enc=%d, dec=%d): %s",
                        len(pruned_features), len(active_enc_features),
                        len(active_dec_features), pruned_features)

    seasonal_features = list(windowing.SEASONAL_FEATURES) if USE_SEASONAL_ENCODER else None
    n_seas_steps = windowing.SEASONAL_STEPS if seasonal_features else 0
    n_seas_feats = len(seasonal_features) if seasonal_features else 0
    if seasonal_features:
        logger.info("Enabled Phase 8 Dual-Clock seasonal encoder (%d x %d-day blocks, %d features)",
                    n_seas_steps, windowing.SEASONAL_BLOCK_DAYS, n_seas_feats)

    idx_env = os.getenv('OPENFLOW_INDEXED_LOADER', '').strip().lower()
    use_indexed = (idx_env in ('1', 'true', 'yes')) or (
        idx_env not in ('0', 'false', 'no') and len(data) >= 150_000
    )

    if use_indexed:
        idx_all = windowing.build_indexed_windows(
            data, ENCODER_DAYS, DECODER_DAYS, scalers=scalers,
            forecast_table=forecast_table, static_vectors=static_vectors,
            encoder_features=active_enc_features, decoder_features=active_dec_features,
            seasonal_features=seasonal_features,
            seasonal_steps=windowing.SEASONAL_STEPS,
            seasonal_block_days=windowing.SEASONAL_BLOCK_DAYS)
        if len(idx_all) == 0:
            raise ValueError("No usable training windows were produced from the dataset")
        logger.info("Built %d total windows across %d sites (zero-copy indexed loader)",
                    len(idx_all), len(idx_all.stations))

        # 4. Chronological split with an embargo gap == forecast horizon.
        tr_ds, va_ds, te_ds = idx_all.chronological_split(
            val_frac=0.15, test_frac=0.15, embargo_days=DECODER_DAYS)
        if len(tr_ds) == 0 or len(va_ds) == 0:
            raise ValueError("Chronological split left train or val empty -- not enough history")
        logger.info("Split sizes: train=%d  val=%d  test=%d",
                    len(tr_ds), len(va_ds), len(te_ds))

        tr_tgt, tr_pers = tr_ds.targets_and_persistence()
        va_tgt, va_pers = va_ds.targets_and_persistence()
        train_w = sample_weights(
            {'persistence_input': tr_pers, 'station_input': tr_ds.station_indices()}, tr_tgt)
        val_w = sample_weights(
            {'persistence_input': va_pers, 'station_input': va_ds.station_indices()}, va_tgt)
        train_fit_arg = (tr_ds, None, train_w)
        val_fit_arg = (va_ds, None, val_w)
        cal_val_x, cal_val_y = va_ds, va_tgt
        has_test = len(te_ds) > 0
        test_samples = te_ds.to_samples() if has_test else []
        test_targets = te_ds.targets_and_persistence()[0] if has_test else None
        train_inputs = train_targets = val_inputs = val_targets = test_inputs = None
    else:
        samples = windowing.build_windows(
            data, ENCODER_DAYS, DECODER_DAYS, scalers=scalers,
            forecast_table=forecast_table, static_vectors=static_vectors,
            encoder_features=active_enc_features, decoder_features=active_dec_features,
            seasonal_features=seasonal_features,
            seasonal_steps=windowing.SEASONAL_STEPS,
            seasonal_block_days=windowing.SEASONAL_BLOCK_DAYS)
        if not samples:
            raise ValueError("No usable training windows were produced from the dataset")
        logger.info("Built %d total windows across %d sites",
                    len(samples), len({s.site_id for s in samples}))

        # 4. Chronological split with an embargo gap == forecast horizon.
        splits = windowing.chronological_split(
            samples, val_frac=0.15, test_frac=0.15, embargo_days=DECODER_DAYS)
        if not splits.train or not splits.val:
            raise ValueError("Chronological split left train or val empty -- not enough history")
        logger.info("Split sizes: train=%d  val=%d  test=%d",
                    len(splits.train), len(splits.val), len(splits.test))

        train_inputs, train_targets = windowing.stack(splits.train)
        val_inputs, val_targets = windowing.stack(splits.val)
        test_inputs, test_targets = windowing.stack(splits.test) if splits.test else (None, None)

        train_w = sample_weights(train_inputs, train_targets)
        val_w = sample_weights(val_inputs, val_targets)
        train_fit_arg = (train_inputs, train_targets, train_w)
        val_fit_arg = (val_inputs, val_targets, val_w)
        cal_val_x, cal_val_y = val_inputs, val_targets
        has_test = test_inputs is not None and len(splits.test) > 0
        test_samples = splits.test
        tr_ds = va_ds = te_ds = None

    # 6. Fit an averaged ensemble of members (each early-stopped on val).
    n_static = len(static_features) if static_features else 0
    members, schedules = fit_members(
        len(station_index), len(basin_index),
        train_fit_arg, val_fit_arg,
        static_features=n_static,
        encoder_features=active_enc_features, decoder_features=active_dec_features,
        seasonal_steps=n_seas_steps, seasonal_features=n_seas_feats)
    net = model_mod.average_ensemble(members)
    logger.info("Ensemble of %d member(s)", len(members))
    # Calibrate the band's spread per lead day, per station, and on rising
    # limbs on the validation windows (split-conformal; model.calibrate_band).
    band_scale = None
    band_station_scale = None
    band_rise_scale = None
    if model_mod.has_band(net):
        band_scale = model_mod.calibrate_band(net, cal_val_x, cal_val_y, QUANTILES)
        band_station_scale = model_mod.get_band_station_scale(net)
        band_rise_scale = model_mod.get_rise_upper_scale(net)
        logger.info("Band calibration (daily max, lower / upper factor by lead day):\n%s",
                    np.round(band_scale[:, windowing.TARGET_FEATURES.index('Max Flow')], 2).T)

    # 7. Evaluate against persistence + any external operational baselines
    #    on the held-out test set. External baselines (CBRFC, S2F) return
    #    None when their archive integration isn't wired in yet, in which
    #    case they're silently skipped.
    if has_test:
        test_pred = (
            net.predict(te_ds.to_tf_dataset(batch_size=512, include_targets=False), verbose=0)
            if use_indexed else net.predict(test_inputs, verbose=0)
        )
        model_pred = model_mod.point_forecast(test_pred)
        band_pred = model_mod.band_forecast(test_pred)
        model_mae_per_h = _summarize_per_horizon(test_targets, model_pred)
        persistence_pred = _persistence_pred_for_samples(test_samples)
        persistence_mae_per_h = _summarize_per_horizon(test_targets, persistence_pred)

        external_mae_per_h = {}
        try:
            from data import get_cbrfc
            cbrfc_pred = get_cbrfc.baseline_predictions(test_samples)
            if cbrfc_pred is not None:
                external_mae_per_h['cbrfc'] = _summarize_per_horizon(
                    test_targets, cbrfc_pred)
        except Exception as e:
            logger.warning("CBRFC baseline skipped: %s", e)
        try:
            from data import get_s2f
            s2f_pred = get_s2f.baseline_predictions(test_samples)
            if s2f_pred is not None:
                external_mae_per_h['s2f'] = _summarize_per_horizon(
                    test_targets, s2f_pred)
        except Exception as e:
            logger.warning("S2F baseline skipped: %s", e)

        logger.info("Test MAE (scaled space) per horizon day:")
        for k in range(len(model_mae_per_h)):
            m = model_mae_per_h[k]
            p = persistence_mae_per_h[k]
            verdict = "BEATS" if m < p else "LOSES_TO"
            extras = "".join(
                f"  {name}={vals[k]:.4f}"
                for name, vals in external_mae_per_h.items())
            logger.info("  day %2d: model=%.4f  persistence=%.4f  (%s persistence)%s",
                        k + 1, m, p, verdict, extras)
        for name in external_mae_per_h:
            logger.info("External baseline available: %s", name)

        names = {sid: cfg.get('short_name') or cfg.get('name', sid)
                 for sid, cfg in get_upstream.load_registry().items()}

        # Verification in real units (cfs) per station and lead day, against
        # persistence and the upstream-change reference, plus the quality
        # gate CI checks before publishing (evaluate.py). Written before the
        # charts so a plotting problem cannot lose it.
        try:
            import evaluate
            report = evaluate.build_report(
                evaluate.forecasts(test_samples, model_pred, scalers,
                                   band=band_pred, quantiles=QUANTILES,
                                   station_areas_km2=station_areas_km2,
                                   encoder_features=active_enc_features,
                                   decoder_features=active_dec_features),
                os.environ.get('OPENFLOW_MODEL_VERSION'))
            if LIVE_FORCING:
                try:
                    import live_forcing
                    lf_samples = test_samples
                    if has_real_fc:
                        # Build observed-weather test windows so 'perfect' in live_forcing
                        # truly compares observed forcing vs archived forecasts rather than
                        # comparing reforecast-injected windows against archived forecasts.
                        if use_indexed:
                            obs_idx = windowing.build_indexed_windows(
                                data, ENCODER_DAYS, DECODER_DAYS, scalers=scalers,
                                forecast_table=None, static_vectors=static_vectors,
                                encoder_features=active_enc_features,
                                decoder_features=active_dec_features,
                                seasonal_features=seasonal_features,
                                seasonal_steps=windowing.SEASONAL_STEPS,
                                seasonal_block_days=windowing.SEASONAL_BLOCK_DAYS)
                            _, _, obs_te = obs_idx.chronological_split(
                                val_frac=0.15, test_frac=0.15, embargo_days=DECODER_DAYS)
                            lf_samples = obs_te.to_samples()
                        else:
                            obs_all = windowing.build_windows(
                                data, ENCODER_DAYS, DECODER_DAYS, scalers=scalers,
                                forecast_table=None, static_vectors=static_vectors,
                                encoder_features=active_enc_features,
                                decoder_features=active_dec_features,
                                seasonal_features=seasonal_features,
                                seasonal_steps=windowing.SEASONAL_STEPS,
                                seasonal_block_days=windowing.SEASONAL_BLOCK_DAYS)
                            lf_samples = windowing.chronological_split(
                                obs_all, val_frac=0.15, test_frac=0.15, embargo_days=DECODER_DAYS).test
                    issue = [s.anchor_date + pd.Timedelta(days=ENCODER_DAYS - 1) for s in lf_samples]
                    table = live_forcing.fetch_table(
                        sorted({s.site_id for s in lf_samples}), min(issue) + pd.Timedelta(days=1),
                        max(issue) + pd.Timedelta(days=7), os.path.join(base_path, 'live_forcing_cache'))
                    report['live_forcing'] = live_forcing.score(
                        net, lf_samples, scalers, table,
                        encoder_features=active_enc_features,
                        decoder_features=active_dec_features,
                        station_areas_km2=station_areas_km2)
                except Exception as e:
                    logger.warning("Live-forcing score skipped: %s", e)
            evaluate.write_report(report, base_path, names)
            logger.info("Forecast quality (test split):\n%s", evaluate.to_markdown(report, names))
        except Exception as e:
            logger.warning("Quality report skipped: %s", e)

        # Visual QA: one hindcast chart per station (its highest-flow test
        # window), uploaded as a CI artifact. Best-effort -- a plotting
        # problem must never lose a trained model.
        try:
            import hindcast
            hindcast.write_hindcast_charts(
                test_samples, model_pred, scalers, os.path.join(base_path, 'charts'),
                names=names, model_version=os.environ.get('OPENFLOW_MODEL_VERSION'),
                band=band_pred, quantiles=QUANTILES,
                station_areas_km2=station_areas_km2,
                encoder_features=active_enc_features)
        except Exception as e:
            logger.warning("Hindcast charts skipped: %s", e)

    # 7b. Final refit on every window (see FINAL_REFIT). Sanity check: the
    #     refit must fit the (now in-sample) test windows at least as well as
    #     the held-out ensemble did; otherwise keep the evaluated model.
    refit_done = False
    if FINAL_REFIT and has_test:
        if use_indexed:
            all_ds = windowing.IndexedWindowDataset.concat([tr_ds, va_ds, te_ds])
            all_tgt, all_pers = all_ds.targets_and_persistence()
            all_w = sample_weights(
                {'persistence_input': all_pers, 'station_input': all_ds.station_indices()}, all_tgt)
            step_ratio = len(tr_ds) / max(len(all_ds), 1)
            refit = model_mod.average_ensemble(refit_members(
                len(station_index), len(basin_index),
                (all_ds, None, all_w),
                schedules, static_features=n_static,
                encoder_features=active_enc_features, decoder_features=active_dec_features,
                seasonal_steps=n_seas_steps, seasonal_features=n_seas_feats,
                step_ratio=step_ratio))
            refit_pred = refit.predict(
                te_ds.to_tf_dataset(batch_size=512, include_targets=False), verbose=0)
        else:
            all_inputs = _concat_inputs([train_inputs, val_inputs, test_inputs])
            all_targets = np.concatenate([train_targets, val_targets, test_targets])
            step_ratio = len(train_targets) / max(len(all_targets), 1)
            refit = model_mod.average_ensemble(refit_members(
                len(station_index), len(basin_index),
                (all_inputs, all_targets, sample_weights(all_inputs, all_targets)),
                schedules, static_features=n_static,
                encoder_features=active_enc_features, decoder_features=active_dec_features,
                seasonal_steps=n_seas_steps, seasonal_features=n_seas_feats,
                step_ratio=step_ratio))
            refit_pred = refit.predict(test_inputs, verbose=0)
        if band_scale is not None:
            # No held-out windows remain to calibrate on; the refit is the
            # same recipe, so it keeps the held-out run's calibration.
            model_mod.set_band_scale(refit, band_scale)
            if band_station_scale is not None:
                model_mod.set_band_station_scale(refit, band_station_scale)
            if band_rise_scale is not None:
                model_mod.set_rise_upper_scale(refit, band_rise_scale)
        held_out = float(np.mean(_summarize_per_horizon(test_targets, model_pred)))
        in_sample = float(np.mean(_summarize_per_horizon(
            test_targets, model_mod.point_forecast(refit_pred))))
        logger.info("Refit check: test MAE held-out %.4f, refit (in-sample) %.4f", held_out, in_sample)
        if in_sample <= held_out:
            net, refit_done = refit, True
        else:
            logger.warning("Refit fits the test windows worse than the held-out model; keeping the evaluated model")

    # 8. Persist the model + training config alongside the scaler/index JSON
    #    that combine_data already wrote. These five artifacts together are
    #    everything an inference pipeline needs.
    h5_path = _save_keras_model(net, base_path)
    # The upstream registry travels with the model: inference needs each
    # station's upstream gauges, lags and weights to rebuild upstream_flow.
    shutil.copyfile(get_upstream.REGISTRY_PATH, os.path.join(base_path, 'upstream_gauges.json'))
    # Same for the basin zones: inference needs each station's zone sample
    # points (and their NWS gridpoints) to build the rain/snow inputs.
    shutil.copyfile(basin_zones.ZONES_PATH, os.path.join(base_path, 'basin_zones.json'))
    # Ship static catchment attributes (EPA StreamCat) when present so inference
    # and unseen-river evaluation need zero runtime API calls.
    if os.path.exists(bsa.ATTRIBUTES_PATH):
        shutil.copyfile(bsa.ATTRIBUTES_PATH, os.path.join(base_path, 'station_attributes.json'))
    from data import hydro_state
    if os.path.exists(hydro_state.WILDFIRE_BURNS_PATH):
        shutil.copyfile(hydro_state.WILDFIRE_BURNS_PATH, os.path.join(base_path, 'wildfire_burns.json'))
    known = (data.groupby('site_id')[windowing.UPSTREAM_KNOWN_DAYS_COLUMN].first()
             .astype(int).to_dict()
             if windowing.UPSTREAM_KNOWN_DAYS_COLUMN in data.columns else {})
    from data import get_gridded_swe, get_groundwater, get_hydro_forcing
    hydro_multicoord = os.getenv('OPENFLOW_HYDRO_MULTICOORD', '1').strip() not in ('0', 'false', 'False')
    seasonal_snow_density = get_gridded_swe._seasonal_density_enabled()
    gw_baselines = {}
    cache_dir_for_gw = combine_data._resolve_cache_dir()
    if cache_dir_for_gw:
        gw_baselines.update(get_groundwater.load_baselines(os.path.join(cache_dir_for_gw, 'gw_baselines.json')))
    gw_baselines.update(get_groundwater.get_cached_baselines())
    active_window_built = [c for c in windowing.WINDOW_BUILT_DECODER_FEATURES if c in active_dec_features]
    config = {
        'encoder_days': ENCODER_DAYS,
        'decoder_days': DECODER_DAYS,
        'encoder_features': active_enc_features,
        'decoder_features': active_dec_features,
        'target_features': windowing.TARGET_FEATURES,
        'num_stations': len(station_index),
        'num_basins': len(basin_index),
        'lstm_units': LSTM_UNITS,
        'station_dropout': STATION_DROPOUT,
        # Decoder columns built per forecast (not read from data) and the
        # per-station known-days horizon for the upstream hold rule; see
        # windowing.upstream_decoder_window and docs/INFERENCE.md.
        'window_built_decoder_features': active_window_built,
        'upstream_known_days': {k: int(v) for k, v in known.items()},
        'upstream_change_mode': 'mass_balance_hold',
        'upstream_registry': 'upstream_gauges.json',
        'weather_source': combine_data.weather_source(),
        'hydro_source': get_hydro_forcing.hydro_source(),
        'hydro_multicoord': hydro_multicoord,
        'seasonal_snow_density': seasonal_snow_density,
        'gw_baselines': gw_baselines or None,
        'real_forecast_training': has_real_fc,
        'pruned_features': pruned_features,
        'basin_precip_known_days': windowing.BASIN_PRECIP_KNOWN_DAYS,
        'energy_known_days': windowing.ENERGY_KNOWN_DAYS,
        'precip_intensity_known_days': windowing.PRECIP_INTENSITY_KNOWN_DAYS,
        'prior_known_days': windowing.PRIOR_KNOWN_DAYS,
        'basin_zones': 'basin_zones.json',
        'station_attributes': 'station_attributes.json' if os.path.exists(bsa.ATTRIBUTES_PATH) else None,
        'wildfire_burns': 'wildfire_burns.json' if os.path.exists(hydro_state.WILDFIRE_BURNS_PATH) else None,
        'static_features': static_features,
        'static_scalers': static_scalers,
        'seasonal_features': seasonal_features,
        'seasonal_steps': n_seas_steps if seasonal_features else None,
        'seasonal_block_days': windowing.SEASONAL_BLOCK_DAYS if seasonal_features else None,
        'seasonal_units': SEASONAL_UNITS if seasonal_features else None,
        'forget_gate_bias': FORGET_GATE_BIAS,
        'loss_type': LOSS_TYPE,
        'flow_units': flow_units,
        'station_areas_km2': station_areas_km2,
        'event_weight': EVENT_WEIGHT,
        'lead_weight_power': LEAD_WEIGHT_POWER,
        'huber_delta': HUBER_DELTA,
        'linear_skip': True,
        'river_upstream_gain': RIVER_SKIP,
        # Model outputs: the point forecast and, with the band, the forecast
        # quantiles at these levels (last axis of flow_quantiles) and the
        # per-lead calibration factors applied to the band (H, T, [low, high]).
        'outputs': [model_mod.POINT_OUTPUT] + ([model_mod.QUANTILE_OUTPUT] if band_scale is not None else []),
        'quantiles': list(QUANTILES) if band_scale is not None else None,
        'band_calibration': band_scale.round(4).tolist() if band_scale is not None else None,
        'band_station_calibration': band_station_scale is not None,
        'band_rise_calibration': band_rise_scale.round(4).tolist() if band_rise_scale is not None else None,
        'ensemble_size': len(members),
        'final_refit': refit_done,
        'training_years': int(os.getenv('OPENFLOW_TRAINING_YEARS', '') or combine_data.TRAINING_YEARS),
        'compute': compute_info,
        # Sources switched off for this run (ablation levers / missing
        # credentials). Inference must switch off the same ones so it sees
        # the placeholders the model was trained on.
        'disabled_sources': disabled_sources,
    }
    with open(os.path.join(base_path, 'training_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    logger.info("Saved model -> %s, training_config.json alongside scalers/index JSON",
                h5_path)
    # Phase 6 mobile conversion (CoreML + TFLite + manifest) is run as a
    # separate workflow step against this same .h5 so that a conversion
    # regression cannot lose the trained model. See export_mobile.py and
    # the "Export mobile artifacts" step in ml_training.yml.


if __name__ == '__main__':
    try:
        import config as openflow_config
        _prof = openflow_config.apply_profile_defaults()
        if _prof:
            logger.info("Loaded OpenFlow config profile '%s' (openflow_config.json)", _prof.get('profile'))
    except Exception as _e:
        logger.debug("Config profile defaults skipped: %s", _e)
    _reload_env_settings()
    main()
