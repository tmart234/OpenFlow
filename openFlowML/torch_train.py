"""
PyTorch 2.x training pipeline for OpenFlow (Phase B, NVIDIA RTX 6000 Ada 48 GB).

Runs with ZERO TensorFlow dependency using:
  - Zero-copy `IndexedTorchDataset` over `windowing.IndexedWindowDataset`
    (< 1.5 GB host RAM even for 150 sites x 25 years)
  - Optional adaptive event-aware striding (`OPENFLOW_STEADY_STRIDE`) so steady
    winter baseflow windows don't drown storm/snowmelt gradients
  - CUDA 12.x TF32 + `bf16` AMP + optional `torch.compile` on RTX 6000 Ada
  - Multi-seed ensemble averaging (`TorchEnsemble`) + 3-stage split-conformal
    quantile calibration (`torch_model.calibrate_band`)
  - Step-matched final refit across train + val + test
  - Full artifact parity (`lstm_model.pt`, `training_config.json`,
    `scalers.json`, `station_index.json`, `basin_index.json`,
    `quality_report.json`/`.md`, plus ONNX & CoreML 8+ export via `export_torch.py`)
"""

import argparse
import copy
import gc
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import combine_data  # noqa: E402
import config as openflow_config  # noqa: E402
import evaluate  # noqa: E402
import normalize_data  # noqa: E402
import torch_model  # noqa: E402
import training_utils  # noqa: E402
import windowing  # noqa: E402

logger = logging.getLogger(__name__)
if not logging.getLogger().hasHandlers():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

ENCODER_DAYS = windowing.ENCODER_DAYS
DECODER_DAYS = windowing.DECODER_DAYS
DEFAULT_EPOCHS = 50
DEFAULT_PATIENCE = 8
DEFAULT_LR = 1e-3
DEFAULT_HUBER_DELTA = 0.12
DEFAULT_UNDERPREDICT_WEIGHT = 1.05
DEFAULT_PEAK_LOSS_WEIGHT = 0.06
DEFAULT_EVENT_WEIGHT = 1.5
DEFAULT_LEAD_WEIGHT_POWER = 1.5
DEFAULT_SEED = 20261103


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, '').strip()
    if not raw:
        return default
    return raw.lower() in ('1', 'true', 'yes', 'on')


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, '').strip()
    return int(raw) if raw else int(default)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, '').strip()
    return float(raw) if raw else float(default)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch_compute(force_cpu: bool = False) -> dict:
    """
    Configure PyTorch for either NVIDIA RTX 6000 Ada (CUDA 12.x, TF32, bf16 AMP,
    optional torch.compile) or modern multi-core CPU.
    """
    use_gpu = (not force_cpu) and _env_bool('OPENFLOW_USE_GPU', True) and torch.cuda.is_available()
    device = torch.device('cuda' if use_gpu else 'cpu')

    tf32 = False
    use_bf16 = False
    gpu_name = None
    if use_gpu:
        gpu_name = torch.cuda.get_device_name(0)
        if _env_bool('OPENFLOW_TF32', True):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch.set_float32_matmul_precision('high')
            except Exception:
                pass
            tf32 = True
        bf16_req = _env_bool('OPENFLOW_BF16', True)
        if bf16_req and hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
            use_bf16 = True

    raw_bs = os.getenv('OPENFLOW_BATCH_SIZE', '').strip().lower()
    if raw_bs and raw_bs != 'auto':
        batch_size = max(1, int(raw_bs))
    else:
        batch_size = 512 if use_gpu else 64

    compile_flag = _env_bool('OPENFLOW_TORCH_COMPILE', False) and use_gpu
    # scripts/status.py uses this line to tell that training has started.
    logger.info("PyTorch compute: %s bf16=%s compile=%s batch=%d",
                gpu_name or 'CPU', use_bf16, compile_flag, batch_size)
    return {
        'backend': 'torch',
        'torch_version': torch.__version__,
        'device': str(device),
        'gpu_name': gpu_name,
        'tf32': tf32,
        'bf16': use_bf16,
        'torch_compile': compile_flag,
        'batch_size': batch_size,
    }


# --------------------------------------------------------------------------
# Pure-NumPy sample weights & adaptive event-aware striding
# --------------------------------------------------------------------------

def event_weights(persistence: np.ndarray, targets: np.ndarray,
                  event_weight: float = DEFAULT_EVENT_WEIGHT) -> np.ndarray:
    return training_utils.event_weights_arrays(persistence, targets, event_weight=event_weight)


def lead_weights(persistence: np.ndarray, targets: np.ndarray,
                 power: float = DEFAULT_LEAD_WEIGHT_POWER) -> np.ndarray:
    return training_utils.lead_weights_arrays(persistence, targets, power=power)


def station_nse_weights(station_ids: np.ndarray, targets: np.ndarray, eps: float = 0.1) -> np.ndarray:
    return training_utils.station_nse_weights_arrays(station_ids, targets, eps=eps)


def compute_sample_weights(
    persistence: np.ndarray,
    station_ids: np.ndarray,
    targets: np.ndarray,
    *,
    event_weight: float = DEFAULT_EVENT_WEIGHT,
    lead_power: float = DEFAULT_LEAD_WEIGHT_POWER,
    loss_type: str = 'huber',
) -> np.ndarray:
    """Combined `(N, H)` weights matching `train.sample_weights`."""
    ew = event_weights(persistence, targets, event_weight=event_weight)
    lw = lead_weights(persistence, targets, power=lead_power)
    w = ew[:, None] * lw[None, :]
    if (loss_type or '').strip().lower() == 'nse':
        sw = station_nse_weights(station_ids, targets)
        w = w * sw[:, None]
    return (w / max(float(w.mean()), 1e-8)).astype('float32')


def adaptive_event_indices(
    dataset: windowing.IndexedWindowDataset,
    steady_stride: int = 1,
    change_threshold: float = 0.15,
) -> np.ndarray:
    """
    Adaptive event-aware striding (Phase B / Section 4):
      - Windows with significant flow change (`max |Y - persistence| >= change_threshold`)
        are ALWAYS retained at stride = 1 so storms, rises, and snowmelt peaks are
        never thinned.
      - Steady baseflow windows below `change_threshold` are thinned by `steady_stride`
        (e.g. stride = 3 drops ~67% of redundant steady winter baseflow overlap).
    """
    n = len(dataset)
    if steady_stride <= 1 or n == 0:
        return np.arange(n, dtype=np.int64)
    tgt, pers = dataset.targets_and_persistence()
    max_delta = np.max(np.abs(tgt - pers[:, None, :]), axis=(1, 2))
    is_event = max_delta >= float(change_threshold)
    stride_keep = (np.arange(n, dtype=np.int64) % int(steady_stride)) == 0
    return np.flatnonzero(is_event | stride_keep).astype(np.int64)


class IndexedTorchDataset(Dataset):
    """
    Zero-copy PyTorch `Dataset` backed by `windowing.IndexedWindowDataset`.
    Materializes one window on the fly per `__getitem__`, keeping host RAM
    at O(station tables) rather than O(N_windows * encoder_days * F).
    """

    def __init__(self, idx_ds: windowing.IndexedWindowDataset,
                 sample_weights: Optional[np.ndarray] = None):
        self.ds = idx_ds
        self.weights = (None if sample_weights is None
                        else np.asarray(sample_weights, dtype='float32'))

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        enc, dec, tgt, pers, si, bi, svec, seas, _ = self.ds._build_one(int(idx))
        item = {
            'encoder_input': torch.from_numpy(enc.astype('float32', copy=False)),
            'decoder_input': torch.from_numpy(dec.astype('float32', copy=False)),
            'persistence_input': torch.from_numpy(pers.astype('float32', copy=False)),
            'station_input': torch.tensor(si, dtype=torch.int64),
            'basin_input': torch.tensor(bi, dtype=torch.int64),
        }
        if svec is not None:
            item['static_input'] = torch.from_numpy(svec.astype('float32', copy=False))
        if seas is not None:
            item['seasonal_input'] = torch.from_numpy(seas.astype('float32', copy=False))
        y = torch.from_numpy(tgt.astype('float32', copy=False))
        if self.weights is not None:
            w = torch.from_numpy(self.weights[int(idx)])
        else:
            w = torch.ones((self.ds.decoder_days,), dtype=torch.float32)
        return item, y, w

    def __getitems__(self, indices):
        """Batch-level fetch: calls `ds.get_batch(indices)` once per batch (no per-sample collate overhead)."""
        idxs = np.asarray(indices, dtype=np.int64)
        x_np, y_np = self.ds.get_batch(idxs)
        item = {}
        for k, v in x_np.items():
            if k in ('station_input', 'basin_input'):
                item[k] = torch.from_numpy(np.asarray(v, dtype=np.int64))
            else:
                item[k] = torch.from_numpy(np.asarray(v, dtype=np.float32))
        y = torch.from_numpy(np.asarray(y_np, dtype=np.float32))
        if self.weights is not None:
            w = torch.from_numpy(np.asarray(self.weights[idxs], dtype=np.float32))
        else:
            w = torch.ones((len(idxs), self.ds.decoder_days), dtype=torch.float32)
        return item, y, w


def _passthrough_collate(batch):
    """When Dataset defines `__getitems__`, DataLoader passes the already-batched tuple straight here."""
    return batch


def _train_fit_mask(raw_df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15) -> np.ndarray:
    """Boolean mask selecting strictly training-period rows for scaler fitting."""
    dates = pd.to_datetime(raw_df['Date']).dt.normalize()
    first, last = dates.min(), dates.max()
    last_anchor = last - pd.Timedelta(days=ENCODER_DAYS + DECODER_DAYS - 1)
    if last_anchor <= first:
        return np.ones(len(raw_df), dtype=bool)
    train_frac = 1.0 - val_frac - test_frac
    train_anchor_end = first + pd.Timedelta(days=int((last_anchor - first).days * train_frac))
    cutoff = train_anchor_end + pd.Timedelta(days=ENCODER_DAYS + DECODER_DAYS - 1)
    return (dates <= cutoff).to_numpy()


# --------------------------------------------------------------------------
# Training Loop (Single Member, Multi-Seed Ensemble, Final Refit)
# --------------------------------------------------------------------------

def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    use_bf16: bool = False,
    loss_type: str = 'huber',
    huber_delta: float = DEFAULT_HUBER_DELTA,
    underpredict_weight: float = DEFAULT_UNDERPREDICT_WEIGHT,
    peak_loss_weight: float = DEFAULT_PEAK_LOSS_WEIGHT,
    quantiles: Sequence[float] = (),
    clip_norm: float = 1.0,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_n = 0
    amp_enabled = bool(use_bf16 and device.type == 'cuda')
    nse_weighted = (loss_type or '').strip().lower() == 'nse'

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for batch_x, batch_y, batch_w in loader:
            bx = {k: v.to(device, non_blocking=True) for k, v in batch_x.items()}
            by = batch_y.to(device, non_blocking=True)
            bw = batch_w.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(bx)
                pt_pred = out[torch_model.POINT_OUTPUT] if isinstance(out, dict) else out
                p_loss = torch_model.compute_point_loss(
                    by, pt_pred, sample_weights=bw,
                    loss_type=loss_type, huber_delta=huber_delta,
                    underpredict_weight=underpredict_weight,
                    nse_per_station_weighted=nse_weighted,
                )
                if peak_loss_weight and float(peak_loss_weight) > 0.0:
                    pk_loss = torch_model.compute_peak_loss(
                        by, pt_pred,
                        persistence=bx.get('persistence_input'),
                        sample_weights=bw,
                        huber_delta=huber_delta,
                        underpredict_weight=float(underpredict_weight),
                    )
                    p_loss = p_loss + float(peak_loss_weight) * pk_loss
                if isinstance(out, dict):
                    q_loss = torch_model.compute_pinball_loss(
                        by, out[torch_model.QUANTILE_OUTPUT], quantiles, sample_weights=bw,
                    )
                    loss = p_loss + q_loss
                else:
                    loss = p_loss
            if training:
                loss.backward()
                if clip_norm and clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_norm))
                optimizer.step()
            bsz = int(by.shape[0])
            total_loss += float(loss.detach().item()) * bsz
            total_n += bsz
    return total_loss / max(total_n, 1)


def fit_member(
    model_kwargs: dict,
    train_ds: windowing.IndexedWindowDataset,
    train_w: np.ndarray,
    val_ds: Optional[windowing.IndexedWindowDataset] = None,
    val_w: Optional[np.ndarray] = None,
    *,
    seed: int = DEFAULT_SEED,
    epochs: int = DEFAULT_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    batch_size: int = 64,
    learning_rate: float = DEFAULT_LR,
    loss_type: str = 'huber',
    huber_delta: float = DEFAULT_HUBER_DELTA,
    underpredict_weight: float = DEFAULT_UNDERPREDICT_WEIGHT,
    peak_loss_weight: float = DEFAULT_PEAK_LOSS_WEIGHT,
    compute_info: Optional[dict] = None,
    num_workers: Optional[int] = None,
    lr_schedule: Optional[List[float]] = None,
) -> Tuple[torch_model.FlowSeq2SeqModel, dict]:
    """Train one `FlowSeq2SeqModel` member with early stopping and LR scheduling."""
    set_global_seed(seed)
    cinfo = compute_info or configure_torch_compute()
    device = torch.device(cinfo['device'])
    use_bf16 = bool(cinfo.get('bf16', False))
    pin_mem = (device.type == 'cuda')

    net = torch_model.FlowSeq2SeqModel(**model_kwargs).to(device)
    run_net: torch.nn.Module = net
    if cinfo.get('torch_compile') and hasattr(torch, 'compile'):
        try:
            run_net = torch.compile(net)
        except Exception as e:
            logger.warning("torch.compile unavailable (%s); continuing eager", e)
            run_net = net

    if num_workers is None:
        env_nw = os.getenv('OPENFLOW_DATALOADER_WORKERS', '').strip()
        if env_nw:
            nw = int(env_nw)
        elif device.type == 'cuda' and len(train_ds) >= 4096:
            nw = min(3, max(2, (os.cpu_count() or 4) // 2))
        else:
            nw = 0
    else:
        nw = int(num_workers)
    nw = max(0, nw)
    tr_extra = {'persistent_workers': True, 'prefetch_factor': 2} if nw > 0 else {}
    va_nw = min(2, nw)
    va_extra = {'persistent_workers': False, 'prefetch_factor': 2} if va_nw > 0 else {}

    g = torch.Generator()
    g.manual_seed(int(seed))
    tr_loader = DataLoader(
        IndexedTorchDataset(train_ds, train_w),
        batch_size=int(batch_size), shuffle=True,
        collate_fn=_passthrough_collate,
        num_workers=nw, pin_memory=pin_mem, generator=g, **tr_extra,
    )
    va_loader = (
        DataLoader(
            IndexedTorchDataset(val_ds, val_w),
            batch_size=max(int(batch_size), 256), shuffle=False,
            collate_fn=_passthrough_collate,
            num_workers=va_nw, pin_memory=pin_mem, **va_extra,
        )
        if val_ds is not None and len(val_ds) > 0 else None
    )

    optimizer = torch.optim.AdamW(net.parameters(), lr=float(learning_rate), weight_decay=1e-4)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-5)
        if (va_loader is not None and lr_schedule is None) else None
    )

    quantiles = model_kwargs.get('quantiles') or ()
    hist: Dict[str, List[float]] = {'loss': [], 'val_loss': [], 'lr': []}
    best_val = math.inf
    best_state = None
    best_epoch = 0
    bad_epochs = 0

    n_epochs = len(lr_schedule) if lr_schedule is not None else int(epochs)
    for ep in range(n_epochs):
        if lr_schedule is not None:
            for pg in optimizer.param_groups:
                pg['lr'] = float(lr_schedule[ep])
        cur_lr = float(optimizer.param_groups[0]['lr'])
        hist['lr'].append(cur_lr)
        tr_loss = _run_epoch(
            run_net, tr_loader, device, optimizer=optimizer, use_bf16=use_bf16,
            loss_type=loss_type, huber_delta=huber_delta,
            underpredict_weight=underpredict_weight,
            peak_loss_weight=peak_loss_weight, quantiles=quantiles,
        )
        hist['loss'].append(tr_loss)
        va_loss = None

        if va_loader is not None:
            va_loss = _run_epoch(
                run_net, va_loader, device, optimizer=None, use_bf16=use_bf16,
                loss_type=loss_type, huber_delta=huber_delta,
                underpredict_weight=underpredict_weight,
                peak_loss_weight=peak_loss_weight, quantiles=quantiles,
            )
            hist['val_loss'].append(va_loss)
        logger.info("Epoch %d/%d loss=%.5f%s lr=%.2e", ep + 1, n_epochs, tr_loss,
                    '' if va_loss is None else f' val_loss={va_loss:.5f}', cur_lr)
        if va_loader is not None:
            if scheduler is not None:
                scheduler.step(va_loss)
            if va_loss < best_val - 1e-6:
                best_val = va_loss
                best_epoch = ep + 1
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
                bad_epochs = 0
            else:
                bad_epochs += 1
                if patience and bad_epochs >= int(patience):
                    break

    if best_state is not None:
        net.load_state_dict(best_state)
        hist['best_epoch'] = best_epoch
        hist['best_val_loss'] = best_val
    else:
        hist['best_epoch'] = n_epochs
    del tr_loader, va_loader, optimizer, scheduler
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    net.eval()
    return net, hist


def fit_members(
    model_kwargs: dict,
    train_ds: windowing.IndexedWindowDataset,
    train_w: np.ndarray,
    val_ds: Optional[windowing.IndexedWindowDataset],
    val_w: Optional[np.ndarray],
    *,
    size: int = 3,
    seed: int = DEFAULT_SEED,
    epochs: int = DEFAULT_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    batch_size: int = 64,
    learning_rate: float = DEFAULT_LR,
    loss_type: str = 'huber',
    huber_delta: float = DEFAULT_HUBER_DELTA,
    underpredict_weight: float = DEFAULT_UNDERPREDICT_WEIGHT,
    peak_loss_weight: float = DEFAULT_PEAK_LOSS_WEIGHT,
    compute_info: Optional[dict] = None,
    num_workers: Optional[int] = None,
    lr_schedules: Optional[List[List[float]]] = None,
) -> Tuple[List[torch_model.FlowSeq2SeqModel], List[dict]]:
    members = []
    histories = []
    for i in range(int(size)):
        sched = lr_schedules[i] if lr_schedules is not None else None
        logger.info("%s member %d/%d", 'Training' if sched is None else 'Refit', i + 1, int(size))
        net, h = fit_member(
            model_kwargs, train_ds, train_w, val_ds=val_ds, val_w=val_w,
            seed=int(seed) + i, epochs=epochs, patience=patience,
            batch_size=batch_size, learning_rate=learning_rate,
            loss_type=loss_type, huber_delta=huber_delta,
            underpredict_weight=underpredict_weight,
            peak_loss_weight=peak_loss_weight,
            compute_info=compute_info, num_workers=num_workers,
            lr_schedule=sched,
        )
        members.append(net)
        histories.append(h)
    return members, histories


def _copy_release_metadata(base_path: str) -> None:
    """
    Copy inference & release-gate metadata JSON files (`upstream_gauges.json`,
    `basin_zones.json`, `station_attributes.json`, `wildfire_burns.json`) into
    `base_path` so `release_check.py` and inference pipelines have full parity
    with TensorFlow `train.py`.
    """
    from data import basin_zones, build_station_attributes as bsa, get_upstream, hydro_state
    for src, dst_name in (
        (get_upstream.REGISTRY_PATH, 'upstream_gauges.json'),
        (basin_zones.ZONES_PATH, 'basin_zones.json'),
        (bsa.ATTRIBUTES_PATH, 'station_attributes.json'),
        (hydro_state.WILDFIRE_BURNS_PATH, 'wildfire_burns.json'),
    ):
        if src and os.path.exists(src):
            dst = os.path.join(base_path, dst_name)
            if os.path.abspath(src) != os.path.abspath(dst):
                shutil.copyfile(src, dst)


def _prepare_training_windows(
    data: pd.DataFrame,
    scalers: dict,
    *,
    station_attrs: Optional[dict],
    forecast_table: Optional[pd.DataFrame],
    feature_set: str,
    static_schema: str,
    disabled_sources: Sequence[str],
    prune_dead_features: bool,
    use_static_attributes: bool,
    use_seasonal_encoder: bool,
    steady_stride: int,
    caravan_dir: Optional[str] = None,
    asymmetric_smap_distill: bool = False,
) -> dict:
    """Shared feature resolution, static schema scaling, windowing, and chronological split."""
    from data import build_station_attributes as bsa
    from data import global_catalog

    schema_key = (static_schema or 'streamcat').strip().lower()
    if station_attrs is not None:
        attrs = station_attrs
    elif schema_key == 'global':
        attrs = global_catalog.build_global_catalog(caravan_dir=caravan_dir, include_chile_flagships=True)
    else:
        attrs = bsa.load_station_attributes()
    all_sites = sorted(data['site_id'].dropna().unique())

    enc_feats, dec_feats, seas_feats = windowing.resolve_feature_set(
        feature_set=feature_set,
        use_seasonal_encoder=use_seasonal_encoder,
    )
    if asymmetric_smap_distill:
        dis_u = {str(s).upper() for s in disabled_sources}
        priv_to_add = []
        for src_name, pair in (
            ('SMAP', ('soil_moisture', 'sm_observed')),
            ('SNODAS', ('snodas_swe', 'snodas_observed')),
            ('GRACE', ('grace_tws_anom', 'grace_observed')),
            ('MRMS', ('mrms_precip_max1h', 'mrms_observed')),
        ):
            if src_name not in dis_u and pair[0] in data.columns:
                priv_to_add.extend(pair)
        if priv_to_add:
            enc_feats = windowing.append_privileged_encoder_features(enc_feats, privileged=priv_to_add)
    has_real_fc = bool(forecast_table is not None and not forecast_table.empty)
    pruned: List[str] = []
    if prune_dead_features:
        enc_feats, dec_feats, pruned = windowing.prune_dead_features(
            enc_feats, dec_feats, scalers=scalers,
            disabled_sources=disabled_sources,
            real_forecast_training=has_real_fc,
            forecast_table=forecast_table,
        )

    use_static = bool(use_static_attributes and any(isinstance(attrs.get(s), dict) for s in all_sites))
    static_scalers = None
    static_vectors = None
    if use_static and schema_key == 'global':
        static_feature_names = list(global_catalog.GLOBAL_STATIC_FEATURE_NAMES)
        static_scalers = global_catalog.fit_global_static_scalers(attrs, all_sites, static_feature_names)
        static_vectors = global_catalog.build_global_static_vectors(all_sites, attrs, static_scalers, static_feature_names)
    elif use_static:
        static_feature_names = list(bsa.STATIC_FEATURE_NAMES)
        static_scalers = bsa.fit_static_scalers(attrs, all_sites, static_feature_names)
        static_vectors = bsa.build_static_vectors(all_sites, attrs, static_scalers, static_feature_names)
    else:
        static_feature_names = []

    idx_all = windowing.build_indexed_windows(
        data, ENCODER_DAYS, DECODER_DAYS, scalers=scalers,
        forecast_table=forecast_table, static_vectors=static_vectors,
        encoder_features=enc_feats, decoder_features=dec_feats,
        seasonal_features=seas_feats,
        seasonal_steps=windowing.SEASONAL_STEPS,
        seasonal_block_days=windowing.SEASONAL_BLOCK_DAYS,
    )
    if len(idx_all) == 0:
        raise ValueError("No usable training windows were produced from the dataset")

    tr_ds_raw, va_ds, te_ds = idx_all.chronological_split(
        val_frac=0.15, test_frac=0.15, embargo_days=DECODER_DAYS)
    if len(tr_ds_raw) == 0 or len(va_ds) == 0:
        raise ValueError("Chronological split left train or val empty")

    # Adaptive event-aware striding on training split only (val & test stay stride=1)
    tr_keep = adaptive_event_indices(tr_ds_raw, steady_stride=steady_stride)
    tr_ds = tr_ds_raw.subset(tr_keep)

    student_enc_feats, student_enc_idx = windowing.split_privileged_encoder_features(enc_feats)
    return {
        'schema_key': schema_key,
        'enc_feats': enc_feats,
        'student_enc_feats': student_enc_feats,
        'student_enc_idx': student_enc_idx,
        'dec_feats': dec_feats,
        'seas_feats': seas_feats,
        'has_real_fc': has_real_fc,
        'pruned': pruned,
        'static_feature_names': static_feature_names,
        'static_scalers': static_scalers,
        'idx_all': idx_all,
        'tr_ds': tr_ds,
        'va_ds': va_ds,
        'te_ds': te_ds,
    }


def _station_display_names() -> Dict[str, str]:
    try:
        from data import get_upstream
        reg = get_upstream.load_registry() or {}
        return {sid: str(meta.get('name') or sid) for sid, meta in reg.items() if isinstance(meta, dict)}
    except Exception:
        return {}


def _core_site_ids() -> set:
    try:
        from data import build_station_attributes as bsa
        core_path = os.path.join(openflow_config.REPO_ROOT, '.github', 'site_ids.txt')
        if os.path.exists(core_path):
            return set(bsa._read_site_list(core_path))
    except Exception:
        pass
    return set()


def _write_post_training_charts(
    te_samples: list,
    point: np.ndarray,
    band: Optional[np.ndarray],
    scalers: dict,
    base_path: str,
    *,
    quantiles: Optional[Sequence[float]] = None,
    station_areas_km2: Optional[dict] = None,
    encoder_features: Optional[Sequence[str]] = None,
    model_version: Optional[str] = None,
    max_charts: Optional[int] = None,
) -> List[str]:
    """
    Generate per-station peak-window hindcast PNGs in `<base_path>/charts/`
    using `hindcast.write_hindcast_charts`. Enabled by default
    (`OPENFLOW_HINDCAST_CHARTS=1`); prioritizes core stations first when
    capped (`OPENFLOW_HINDCAST_MAX_CHARTS`, default 40, 0 = all).
    """
    if not te_samples or not _env_bool('OPENFLOW_HINDCAST_CHARTS', True):
        return []
    try:
        import hindcast
        peaks = hindcast.pick_peak_windows(te_samples)
        if not peaks:
            return []
        cap = _env_int('OPENFLOW_HINDCAST_MAX_CHARTS', 40) if max_charts is None else int(max_charts)
        sites = sorted(peaks.keys())
        if cap > 0 and len(sites) > cap:
            core = _core_site_ids()
            prioritized = [s for s in sites if s in core] + [s for s in sites if s not in core]
            keep_sites = set(prioritized[:cap])
            sel_idx = [peaks[s] for s in sorted(keep_sites)]
        else:
            sel_idx = [peaks[s] for s in sites]
        sub_samples = [te_samples[i] for i in sel_idx]
        sub_point = np.asarray(point)[sel_idx]
        sub_band = None if band is None else np.asarray(band)[sel_idx]
        charts_dir = os.path.join(base_path, 'charts')
        ver = model_version or os.getenv('OPENFLOW_MODEL_VERSION') or None
        paths = hindcast.write_hindcast_charts(
            sub_samples,
            sub_point,
            scalers,
            charts_dir,
            names=_station_display_names(),
            model_version=ver,
            band=sub_band,
            quantiles=quantiles,
            station_areas_km2=station_areas_km2,
            encoder_features=encoder_features,
        )
        logger.info("Wrote %d post-training hindcast chart(s) -> %s", len(paths), charts_dir)
        return paths
    except Exception as e:
        logger.warning("Post-training hindcast charts skipped: %s", e)
        return []


def _score_live_forcing_if_enabled(
    eval_net: torch.nn.Module,
    te_samples: list,
    scalers: dict,
    device: str,
    *,
    encoder_features: Sequence[str],
    decoder_features: Sequence[str],
    station_areas_km2: Optional[dict] = None,
) -> Optional[dict]:
    """Run optional `live_forcing.score()` on held-out windows when `OPENFLOW_LIVE_FORCING=1`."""
    if not te_samples or not _env_bool('OPENFLOW_LIVE_FORCING', False):
        return None
    try:
        import live_forcing

        class _PredictAdapter:
            def predict(self, x, verbose=0, batch_size=512):
                return torch_model.predict_numpy(eval_net, x, batch_size=int(batch_size), device=device)

        first = min(s.anchor_date for s in te_samples) + pd.Timedelta(days=ENCODER_DAYS)
        last = max(s.anchor_date for s in te_samples) + pd.Timedelta(days=ENCODER_DAYS + 7)
        cache_dir = os.getenv('OPENFLOW_LIVE_FORCING_CACHE', '').strip() or None
        sites = sorted({s.site_id for s in te_samples})
        table = live_forcing.fetch_table(sites, first, last, cache=cache_dir)
        return live_forcing.score(
            _PredictAdapter(),
            te_samples,
            scalers,
            table,
            encoder_features=encoder_features,
            decoder_features=decoder_features,
            station_areas_km2=station_areas_km2,
        )
    except Exception as e:
        logger.warning("Live-forcing scoring skipped: %s", e)
        return None


def _write_common_artifacts(
    base_path: str,
    training_config: dict,
    scalers: dict,
    station_index: dict,
    basin_index: dict,
    quality_report: Optional[dict],
) -> None:
    """Persist training_config, scalers, index maps, quality report, and release metadata JSONs."""
    os.makedirs(base_path, exist_ok=True)
    for fname, obj in (
        ('training_config.json', training_config),
        ('scalers.json', scalers),
        ('station_index.json', station_index),
        ('basin_index.json', basin_index),
    ):
        with open(os.path.join(base_path, fname), 'w') as f:
            json.dump(obj, f, indent=2)
    _copy_release_metadata(base_path)

    if quality_report is not None:
        with open(os.path.join(base_path, 'quality_report.json'), 'w') as f:
            json.dump(quality_report, f, indent=2)
        try:
            with open(os.path.join(base_path, 'quality_report.md'), 'w') as f:
                f.write(evaluate.to_markdown(quality_report))
        except Exception:
            pass


def train_pipeline(
    data: pd.DataFrame,
    scalers: dict,
    station_index: dict,
    basin_index: dict,
    *,
    base_path: str,
    station_attrs: Optional[dict] = None,
    station_areas_km2: Optional[dict] = None,
    forecast_table: Optional[pd.DataFrame] = None,
    feature_set: str = 'full',
    static_schema: str = 'streamcat',
    disabled_sources: Sequence[str] = (),
    prune_dead_features: bool = True,
    use_static_attributes: bool = True,
    use_seasonal_encoder: bool = False,
    lstm_units: int = 64,
    seasonal_units: int = 32,
    station_dropout: float = 0.1,
    forget_gate_bias: float = 3.0,
    loss_type: str = 'huber',
    huber_delta: float = DEFAULT_HUBER_DELTA,
    underpredict_weight: float = DEFAULT_UNDERPREDICT_WEIGHT,
    peak_loss_weight: float = DEFAULT_PEAK_LOSS_WEIGHT,
    event_weight: float = DEFAULT_EVENT_WEIGHT,
    lead_weight_power: float = DEFAULT_LEAD_WEIGHT_POWER,
    quantiles: Sequence[float] = torch_model.DEFAULT_QUANTILES,
    ensemble_size: int = 3,
    epochs: int = DEFAULT_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    batch_size: Optional[int] = None,
    learning_rate: float = DEFAULT_LR,
    steady_stride: int = 1,
    final_refit: bool = True,
    seed: int = DEFAULT_SEED,
    force_cpu: bool = False,
    export_artifacts: bool = False,
    asymmetric_smap_distill: bool = False,
    student_lstm_units: Optional[int] = None,
    student_epochs: Optional[int] = None,
    precomputed_prep: Optional[dict] = None,
    num_stations_override: Optional[int] = None,
    num_basins_override: Optional[int] = None,
) -> dict:
    """
    End-to-end PyTorch 2.x training, held-out evaluation, conformal band
    calibration, step-matched final refit, and artifact persistence.
    """
    cinfo = configure_torch_compute(force_cpu=force_cpu)
    bs = int(batch_size or cinfo['batch_size'])
    prep = precomputed_prep if precomputed_prep is not None else _prepare_training_windows(
        data, scalers,
        station_attrs=station_attrs, forecast_table=forecast_table,
        feature_set=feature_set, static_schema=static_schema,
        disabled_sources=disabled_sources, prune_dead_features=prune_dead_features,
        use_static_attributes=use_static_attributes,
        use_seasonal_encoder=use_seasonal_encoder, steady_stride=steady_stride,
        asymmetric_smap_distill=asymmetric_smap_distill,
    )
    schema_key = prep['schema_key']
    student_enc_feats = prep['student_enc_feats']
    student_enc_idx = prep['student_enc_idx']
    enc_feats, dec_feats, seas_feats = prep['enc_feats'], prep['dec_feats'], prep['seas_feats']
    has_real_fc, pruned = prep['has_real_fc'], prep['pruned']
    static_feature_names, static_scalers = prep['static_feature_names'], prep['static_scalers']
    idx_all, tr_ds, va_ds, te_ds = prep['idx_all'], prep['tr_ds'], prep['va_ds'], prep['te_ds']

    tr_y, tr_p = tr_ds.targets_and_persistence()
    va_y, va_p = va_ds.targets_and_persistence()
    tr_w = compute_sample_weights(
        tr_p, tr_ds.station_indices(), tr_y,
        event_weight=event_weight, lead_power=lead_weight_power, loss_type=loss_type,
    )
    va_w = compute_sample_weights(
        va_p, va_ds.station_indices(), va_y,
        event_weight=event_weight, lead_power=lead_weight_power, loss_type=loss_type,
    )

    up_idx = dec_feats.index('upstream_change') if 'upstream_change' in dec_feats else None
    if num_stations_override is not None:
        num_stations = int(num_stations_override)
    else:
        num_stations = max(len(station_index), int(data['station_idx'].max())) if (data is not None and 'station_idx' in data) else len(station_index)
    if num_basins_override is not None:
        num_basins = int(num_basins_override)
    else:
        num_basins = max(len(basin_index), int(data['basin_idx'].max())) if (data is not None and 'basin_idx' in data) else len(basin_index)

    model_kwargs = {
        'num_stations': num_stations,
        'num_basins': num_basins,
        'encoder_features': len(enc_feats),
        'decoder_features': len(dec_feats),
        'target_features': len(windowing.TARGET_FEATURES),
        'encoder_days': ENCODER_DAYS,
        'decoder_days': DECODER_DAYS,
        'lstm_units': int(lstm_units),
        'station_dropout': float(station_dropout),
        'basin_dropout': float(station_dropout),
        'upstream_change_index': up_idx,
        'quantiles': tuple(quantiles or ()),
        'static_features': len(static_feature_names),
        'seasonal_steps': windowing.SEASONAL_STEPS if seas_feats else 0,
        'seasonal_features': len(seas_feats) if seas_feats else 0,
        'seasonal_units': int(seasonal_units),
        'forget_gate_bias': float(forget_gate_bias),
    }

    members, histories = fit_members(
        model_kwargs, tr_ds, tr_w, va_ds, va_w,
        size=ensemble_size, seed=seed, epochs=epochs, patience=patience,
        batch_size=bs, learning_rate=learning_rate,
        loss_type=loss_type, huber_delta=huber_delta,
        underpredict_weight=underpredict_weight,
        peak_loss_weight=peak_loss_weight, compute_info=cinfo,
    )
    eval_net: torch.nn.Module = torch_model.TorchEnsemble(members) if len(members) > 1 else members[0]
    if quantiles:
        torch_model.calibrate_band(eval_net, va_ds, va_y, quantiles, device=cinfo['device'])

    quality_report = None
    chart_paths: List[str] = []
    if len(te_ds) > 0:
        pred = torch_model.predict_numpy(eval_net, te_ds, batch_size=max(bs, 256), device=cinfo['device'])
        point = pred[torch_model.POINT_OUTPUT] if isinstance(pred, dict) else pred
        band = pred.get(torch_model.QUANTILE_OUTPUT) if isinstance(pred, dict) else None
        te_samples = te_ds.to_samples()
        fc = evaluate.forecasts(
            te_samples, point, scalers, band=band, quantiles=quantiles,
            station_areas_km2=station_areas_km2,
            encoder_features=enc_feats, decoder_features=dec_feats,
        )
        quality_report = evaluate.build_report(fc)
        lf_res = _score_live_forcing_if_enabled(
            eval_net, te_samples, scalers, cinfo['device'],
            encoder_features=enc_feats, decoder_features=dec_feats,
            station_areas_km2=station_areas_km2,
        )
        if lf_res is not None:
            quality_report['live_forcing'] = lf_res
        chart_paths = _write_post_training_charts(
            te_samples, point, band, scalers, base_path,
            quantiles=quantiles,
            station_areas_km2=station_areas_km2,
            encoder_features=enc_feats,
        )
        del pred, point, band, fc, te_samples
    os.makedirs(base_path, exist_ok=True)
    # Early checkpoint before final refit & Student distillation so completed work is never lost
    torch_model.save_checkpoint(eval_net, os.path.join(base_path, 'lstm_model.pt'), extra_meta={'compute': cinfo, 'stage': 'pre_refit'})
    if quality_report is not None:
        with open(os.path.join(base_path, 'quality_report.json'), 'w') as f:
            json.dump(quality_report, f, indent=2)
        with open(os.path.join(base_path, 'quality_report.md'), 'w') as f:
            f.write(evaluate.to_markdown(quality_report))
        logger.info("Saved pre-refit checkpoint & held-out quality report (gate_passed=%s)",
                    (quality_report.get('gate') or {}).get('passed'))
    gc.collect()
    if cinfo['device'] == 'cuda':
        torch.cuda.empty_cache()

    final_net = eval_net
    if final_refit:
        all_keep = adaptive_event_indices(idx_all, steady_stride=steady_stride)
        all_ds = idx_all.subset(all_keep)
        all_y, all_p = all_ds.targets_and_persistence()
        all_w = compute_sample_weights(
            all_p, all_ds.station_indices(), all_y,
            event_weight=event_weight, lead_power=lead_weight_power, loss_type=loss_type,
        )
        # Step-matched epoch scaling (B18): keep total optimizer steps equivalent to train split
        scale_ratio = float(len(tr_ds)) / float(max(len(all_ds), 1))
        schedules = []
        for h in histories:
            ep_best = max(1, int(h.get('best_epoch', len(h['lr']))))
            lrs = h['lr'][:ep_best]
            target_ep = max(1, int(round(ep_best * scale_ratio)))
            if target_ep < len(lrs):
                idxs = np.linspace(0, len(lrs) - 1, target_ep).round().astype(int)
                lrs = [lrs[j] for j in idxs]
            schedules.append(lrs)
        refit_members, _ = fit_members(
            model_kwargs, all_ds, all_w, None, None,
            size=ensemble_size, seed=seed, batch_size=bs,
            loss_type=loss_type, huber_delta=huber_delta,
            underpredict_weight=underpredict_weight,
            peak_loss_weight=peak_loss_weight, compute_info=cinfo,
            lr_schedules=schedules,
        )
        final_net = torch_model.TorchEnsemble(refit_members) if len(refit_members) > 1 else refit_members[0]
        if quantiles:
            # Copy conformal calibration scales learned on held-out val split
            eval_bm = torch_model.band_modules(eval_net)[0]
            torch_model.set_band_scale(final_net, eval_bm.gap_scale.detach().cpu().numpy())
            torch_model.set_band_station_scale(final_net, eval_bm.station_scale.weight.detach().cpu().numpy())
            torch_model.set_rise_upper_scale(final_net, eval_bm.rise_upper_scale.detach().cpu().numpy())

    os.makedirs(base_path, exist_ok=True)
    pt_path = os.path.join(base_path, 'lstm_model.pt')
    torch_model.save_checkpoint(final_net, pt_path, extra_meta={'compute': cinfo})

    did_asymmetric = bool(asymmetric_smap_distill and len(student_enc_idx) < len(enc_feats))
    teacher_path = None
    student_path = None
    kd_stats: Dict[str, float] = {}
    if did_asymmetric:
        import distill
        teacher_path = os.path.join(base_path, 'OpenFlowTeacher.pt')
        torch_model.save_checkpoint(final_net, teacher_path, extra_meta={'compute': cinfo})
        distill_ds = idx_all.subset(adaptive_event_indices(idx_all, steady_stride=steady_stride)) if final_refit else tr_ds
        s_ep = int(student_epochs if student_epochs is not None else min(max(int(epochs), 1), 15))
        student_net, kd_stats = distill.distill_dual_clock_teacher_to_student(
            final_net, distill_ds,
            val_ds=va_ds,
            student_encoder_indices=student_enc_idx,
            student_lstm_units=student_lstm_units,
            epochs=s_ep,
            batch_size=bs,
            lr=min(float(learning_rate) * 1.5, 3e-3),
            seed=int(seed) + 1001,
            device=cinfo['device'],
            bf16=bool(cinfo.get('bf16', False)),
            loss_type=loss_type,
            huber_delta=huber_delta,
            underpredict_weight=underpredict_weight,
            peak_loss_weight=peak_loss_weight,
            lead_weight_power=lead_weight_power,
        )
        student_path = os.path.join(base_path, 'OpenFlowStudent.pt')
        torch_model.save_checkpoint(student_net, student_path, extra_meta={'compute': cinfo, 'kd_stats': kd_stats})
        if len(te_ds) > 0:
            te_student_ds = distill.SlicedEncoderDataset(te_ds, student_enc_idx)
            s_pred = torch_model.predict_numpy(student_net, te_student_ds, batch_size=max(bs, 256), device=cinfo['device'])
            s_pt = s_pred[torch_model.POINT_OUTPUT] if isinstance(s_pred, dict) else s_pred
            s_band = s_pred.get(torch_model.QUANTILE_OUTPUT) if isinstance(s_pred, dict) else None
            s_fc = evaluate.forecasts(
                te_ds.to_samples(), s_pt, scalers, band=s_band, quantiles=quantiles,
                station_areas_km2=station_areas_km2,
                encoder_features=enc_feats, decoder_features=dec_feats,
            )
            s_rep = evaluate.build_report(s_fc)
            s_all = s_rep.get('all') or {}
            s_rises = (s_all.get('rises') or {}).get('model') or {}
            kd_stats['student_gate_passed'] = bool((s_rep.get('gate') or {}).get('passed'))
            if 'error_pct' in s_all:
                kd_stats['student_day1_error_pct'] = s_all['error_pct']['model'][0]
                kd_stats['student_day3_error_pct'] = s_all['error_pct']['model'][min(2, len(s_all['error_pct']['model']) - 1)]
            if 'peak_ratio' in s_rises:
                kd_stats['student_peak_ratio'] = s_rises['peak_ratio']
            if quality_report is not None:
                quality_report['student'] = {
                    'all': s_all,
                    'gate': s_rep.get('gate'),
                    'note': 'Held-out evaluation of zero-auth distilled OpenFlowStudent (trained on final_refit)' if final_refit else 'Strict held-out evaluation of zero-auth distilled OpenFlowStudent',
                }
            if not final_refit:
                chart_paths = _write_post_training_charts(
                    te_ds.to_samples(), s_pt, s_band, scalers, base_path,
                    quantiles=quantiles,
                    station_areas_km2=station_areas_km2,
                    encoder_features=enc_feats,
                    model_version=(os.getenv('OPENFLOW_MODEL_VERSION') or 'OpenFlowStudent'),
                )
            del s_pred, s_pt, s_band, s_fc, s_rep
        logger.info("Asymmetric SMAP Student distilled -> %s (stats=%s)", student_path, kd_stats)
    del te_ds

    training_config = {
        'backend': 'torch',
        'torch_version': torch.__version__,
        'feature_set': feature_set,
        'encoder_days': ENCODER_DAYS,
        'decoder_days': DECODER_DAYS,
        'encoder_features': enc_feats,
        'teacher_encoder_features': list(enc_feats),
        'student_encoder_features': list(student_enc_feats) if did_asymmetric else list(enc_feats),
        'privileged_teacher_features': [c for c in windowing.PRIVILEGED_TEACHER_FEATURES if c in enc_feats],
        'asymmetric_smap_distill': did_asymmetric,
        'kd_stats': kd_stats,
        'decoder_features': dec_feats,
        'window_built_decoder_features': [
            c for c in windowing.ALL_WINDOW_BUILT_DECODER_FEATURES if c in dec_feats
        ],
        'target_features': list(windowing.TARGET_FEATURES),
        'num_stations': len(station_index),
        'num_basins': len(basin_index),
        'static_schema': schema_key,
        'static_features': static_feature_names,
        'static_scalers': static_scalers,
        'seasonal_features': list(seas_feats) if seas_feats else [],
        'seasonal_steps': windowing.SEASONAL_STEPS if seas_feats else 0,
        'seasonal_block_days': windowing.SEASONAL_BLOCK_DAYS if seas_feats else 0,
        'quantiles': [float(q) for q in (quantiles or ())],
        'lstm_units': int(lstm_units),
        'ensemble_size': int(ensemble_size),
        'final_refit': bool(final_refit),
        'flow_units': 'mm_day' if station_areas_km2 else 'cfs',
        'station_areas_km2': station_areas_km2,
        'disabled_sources': list(disabled_sources),
        'pruned_features': pruned,
        'real_forecast_training': has_real_fc,
        'seasonal_snow_density': _env_bool('OPENFLOW_SEASONAL_SNOW_DENSITY', True),
        'hydro_multicoord': _env_bool('OPENFLOW_HYDRO_MULTICOORD', True),
        'multimodel_forecast': _env_bool('OPENFLOW_MULTIMODEL_FORECAST', False),
        'upstream_change_mode': 'mass_balance_hold',
        'upstream_registry': 'upstream_gauges.json',
        'basin_zones': 'basin_zones.json',
        'training_years': int(os.getenv('OPENFLOW_TRAINING_YEARS', '') or combine_data.TRAINING_YEARS),
        'steady_stride': int(steady_stride),
        'station_dropout': float(station_dropout),
        'loss_type': str(loss_type),
        'huber_delta': float(huber_delta),
        'underpredict_weight': float(underpredict_weight),
        'peak_loss_weight': float(peak_loss_weight),
        'event_weight': float(event_weight),
        'lead_weight_power': float(lead_weight_power),
        'trained_at': datetime.now(timezone.utc).isoformat(),
    }
    _write_common_artifacts(base_path, training_config, scalers, station_index, basin_index, quality_report)

    exported = None
    if export_artifacts:
        import export_torch
        exported = export_torch.export_all(base_path)

    return {
        'model_path': pt_path,
        'teacher_path': teacher_path,
        'student_path': student_path,
        'kd_stats': kd_stats,
        'training_config': training_config,
        'quality_report': quality_report,
        'hindcast_charts': chart_paths,
        'compute': cinfo,
        'exported': exported,
    }


def _wait_if_paused() -> None:
    """Honor the `.pause_before_train` hold flag used by RTX 6000 runs and `scripts/status.py`."""
    cache_dir = os.getenv('OPENFLOW_CACHE_DIR', '').strip() or os.path.expanduser('~/.cache/openflow_dataset_cache')
    pause_flag = os.path.join(cache_dir, '.pause_before_train')
    if os.path.exists(pause_flag):
        logger.info("==> PAUSED BEFORE STAGE 6 (RTX 6000 Ada Training): waiting until %s is removed", pause_flag)
        while os.path.exists(pause_flag):
            time.sleep(5)
        logger.info("==> Pause flag removed; resuming Stage 6 (RTX 6000 Ada Training)")


def _build_triple_clock_split_dicts(
    ds: windowing.IndexedWindowDataset,
    hourly_by_site: Optional[Dict[str, pd.DataFrame]] = None,
    *,
    encoder_hours: int = 72,
    decoder_hours: int = 96,
    tail_days: int = 10,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Materialize Triple-Clock `(inputs, targets)` dicts from an `IndexedWindowDataset`
    aligned to each window's **forecast origin date** (`start + encoder_days - 1`).
    """
    import hourly_windowing

    daily_in, daily_tgt = ds.get_batch(np.arange(len(ds), dtype=np.int64))
    site_ids = ds.site_ids()
    origin_dates = [
        pd.Timestamp(ds.stations[int(sp)].dates[int(sr) + ds.encoder_days - 1])
        for sp, sr in zip(ds.station_pos, ds.start_rows)
    ]
    h_aligned = hourly_windowing.align_hourly_to_daily_anchors(
        site_ids,
        origin_dates,
        hourly_by_site or {},
        encoder_hours=encoder_hours,
        decoder_hours=decoder_hours,
        tail_days=tail_days,
    )
    inputs: Dict[str, np.ndarray] = {
        'encoder_input': daily_in['encoder_input'],
        'decoder_input': daily_in['decoder_input'],
        'persistence_input': daily_in['persistence_input'],
        'hourly_encoder_input': h_aligned['hourly_encoder_input'],
        'hourly_decoder_input': h_aligned['hourly_decoder_input'],
        'hourly_persistence_input': h_aligned['hourly_persistence_input'],
    }
    if 'static_input' in daily_in:
        inputs['static_input'] = daily_in['static_input']
    if 'seasonal_input' in daily_in:
        inputs['seasonal_input'] = daily_in['seasonal_input']

    targets: Dict[str, np.ndarray] = {
        'daily_target': daily_tgt,
        'hourly_target': h_aligned['hourly_target'],
        'hourly_mask': h_aligned['hourly_mask'],
        'tail_diurnal_target': h_aligned['tail_diurnal_target'],
        'tail_diurnal_mask': h_aligned['tail_diurnal_mask'],
    }
    return inputs, targets


def _predict_triple_clock_numpy(
    net: torch.nn.Module,
    inputs: Dict[str, np.ndarray],
    *,
    batch_size: int = 128,
    device: str = 'cpu',
) -> Dict[str, np.ndarray]:
    """Run batched CPU/GPU inference on `TripleClockHydroModel` / `TripleClockEnsemble`."""
    dev = torch.device(device)
    net = net.to(dev)
    net.eval()
    n = len(inputs['encoder_input'])
    parts: Dict[str, List[np.ndarray]] = {}
    with torch.no_grad():
        for s0 in range(0, n, int(batch_size)):
            s1 = min(s0 + int(batch_size), n)
            feed = {k: torch.from_numpy(np.asarray(v[s0:s1], dtype=np.float32)).to(dev) for k, v in inputs.items()}
            out = net(feed)
            for k, t in out.items():
                parts.setdefault(k, []).append(t.detach().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in parts.items()}


def train_triple_clock_pipeline(
    data: Optional[pd.DataFrame],
    scalers: dict,
    station_index: dict,
    basin_index: dict,
    *,
    base_path: str,
    hourly_by_site: Optional[Dict[str, pd.DataFrame]] = None,
    station_attrs: Optional[dict] = None,
    station_areas_km2: Optional[dict] = None,
    forecast_table: Optional[pd.DataFrame] = None,
    feature_set: str = 'distilled',
    static_schema: str = 'global',
    disabled_sources: Sequence[str] = (),
    prune_dead_features: bool = True,
    use_static_attributes: bool = True,
    use_seasonal_encoder: bool = True,
    lstm_units: int = 256,
    seasonal_units: int = 64,
    hourly_units: int = 96,
    student_lstm_units: int = 128,
    student_seasonal_units: int = 32,
    student_hourly_units: int = 64,
    use_hydro_moe: bool = True,
    distill_student: bool = True,
    asymmetric_smap_distill: bool = False,
    quantiles: Optional[Sequence[float]] = torch_model.DEFAULT_QUANTILES,
    ensemble_size: int = 3,
    epochs: int = DEFAULT_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    student_epochs: Optional[int] = None,
    meta_epochs: int = 60,
    batch_size: Optional[int] = None,
    learning_rate: float = DEFAULT_LR,
    steady_stride: int = 1,
    huber_delta: float = 0.12,
    underpredict_weight: float = 1.05,
    peak_loss_weight: float = 0.06,
    event_weight: float = 1.5,
    lead_weight_power: float = 1.5,
    seed: int = DEFAULT_SEED,
    force_cpu: bool = False,
    export_artifacts: bool = False,
    export_coreml: bool = True,
    caravan_dir: Optional[str] = None,
    prepared: Optional[dict] = None,
) -> dict:
    """
    End-to-end zero-copy `bf16` Triple-Clock + 4-Expert Soft Hydro-MoE pipeline:
      1. Stream daily + aligned native hourly windows via `IndexedTripleClockDataset` (< 1 GB RAM at 250+ rivers)
      2. Train Teacher `TripleClockEnsemble` (4-Expert Soft Hydro-MoE + rising-limb peak loss)
      3. Asymmetric Knowledge-Distill Teacher (SMAP/SNODAS/GRACE/MRMS) -> ONE compact zero-auth `OpenFlowStudent`
      4. Train Level-1C `TabularGBDTSpecialist` and Level-2 `MetaStackerNet` (subsampled safely at scale)
      5. Evaluate on chronological held-out test split, write `quality_report.json`/`.md` + `./charts/*.png`
      6. Export Phase E mobile bundle (`OpenFlowStudent`, `OpenFlowMeta`, `basins.sqlite`, `manifest.json`).
    """
    import distill
    import hourly_windowing
    import meta_stacker
    import tabular_specialist
    import triple_clock_model as tcm

    cinfo = configure_torch_compute(force_cpu=force_cpu)
    bs = int(batch_size or cinfo['batch_size'])
    use_bf16 = bool(cinfo.get('bf16', False))
    prep = prepared if prepared is not None else _prepare_training_windows(
        data, scalers,
        station_attrs=station_attrs, forecast_table=forecast_table,
        feature_set=feature_set, static_schema=static_schema or 'global',
        disabled_sources=disabled_sources, prune_dead_features=prune_dead_features,
        use_static_attributes=use_static_attributes,
        use_seasonal_encoder=use_seasonal_encoder, steady_stride=steady_stride,
        caravan_dir=caravan_dir,
        asymmetric_smap_distill=asymmetric_smap_distill,
    )
    schema_key = prep['schema_key']
    student_enc_feats = prep['student_enc_feats']
    student_enc_idx = prep['student_enc_idx']
    enc_feats, dec_feats, seas_feats = prep['enc_feats'], prep['dec_feats'], prep['seas_feats']
    has_real_fc, pruned = prep['has_real_fc'], prep['pruned']
    static_feature_names, static_scalers = prep['static_feature_names'], prep['static_scalers']
    tr_ds, va_ds, te_ds = prep['tr_ds'], prep['va_ds'], prep['te_ds']

    enc_h = hourly_windowing.HOURLY_ENCODER_HOURS
    dec_h = hourly_windowing.HOURLY_DECODER_HOURS
    tail_d = max(DECODER_DAYS - dec_h // 24, 1)

    tr_y_np, tr_p_np = tr_ds.targets_and_persistence()
    va_y_np, va_p_np = va_ds.targets_and_persistence()
    tr_w = compute_sample_weights(
        tr_p_np, tr_ds.station_indices(), tr_y_np,
        event_weight=event_weight, lead_power=lead_weight_power, loss_type='huber',
    ) if len(tr_ds) > 0 else None
    va_w = compute_sample_weights(
        va_p_np, va_ds.station_indices(), va_y_np,
        event_weight=event_weight, lead_power=lead_weight_power, loss_type='huber',
    ) if len(va_ds) > 0 else None
    del tr_y_np, tr_p_np, va_y_np, va_p_np

    tr_tc_ds = distill.IndexedTripleClockDataset(
        tr_ds, hourly_by_site, sample_weights=tr_w,
        encoder_hours=enc_h, decoder_hours=dec_h, tail_days=tail_d,
    )
    va_tc_ds = distill.IndexedTripleClockDataset(
        va_ds, hourly_by_site, sample_weights=va_w,
        encoder_hours=enc_h, decoder_hours=dec_h, tail_days=tail_d,
    )

    tc_kwargs = {
        'encoder_features': len(enc_feats),
        'decoder_features': len(dec_feats),
        'target_features': len(windowing.TARGET_FEATURES),
        'encoder_days': ENCODER_DAYS,
        'decoder_days': DECODER_DAYS,
        'static_features': len(static_feature_names),
        'seasonal_features': len(seas_feats) if seas_feats else 0,
        'seasonal_steps': windowing.SEASONAL_STEPS if seas_feats else 0,
        'hourly_encoder_features': len(hourly_windowing.HOURLY_ENCODER_FEATURES),
        'hourly_decoder_features': len(hourly_windowing.HOURLY_DECODER_FEATURES),
        'hourly_encoder_hours': enc_h,
        'hourly_decoder_hours': dec_h,
        'tail_days': tail_d,
        'lstm_units': int(lstm_units),
        'seasonal_units': int(seasonal_units),
        'hourly_units': int(hourly_units),
        'use_hydro_moe': bool(use_hydro_moe),
        'quantiles': tuple(quantiles) if quantiles else None,
        'forget_gate_bias': float(_env_float('OPENFLOW_FORGET_GATE_BIAS', 3.0)),
    }

    n_ens = max(int(ensemble_size), 1)
    members = []
    for m_idx in range(n_ens):
        m_net, _ = distill.fit_triple_clock_member_indexed(
            tr_tc_ds, tc_kwargs,
            val_ds=va_tc_ds,
            epochs=int(epochs), patience=int(patience),
            batch_size=bs, lr=learning_rate,
            seed=int(seed) + m_idx * 97,
            device=cinfo['device'], bf16=use_bf16,
            huber_delta=huber_delta,
            underpredict_weight=underpredict_weight,
            peak_loss_weight=peak_loss_weight,
            member_label=f"{m_idx + 1}/{n_ens}",
        )
        members.append(m_net)
    teacher: torch.nn.Module = tcm.TripleClockEnsemble(members) if len(members) > 1 else members[0]

    os.makedirs(base_path, exist_ok=True)
    teacher_path = os.path.join(base_path, 'OpenFlowTeacher.pt')
    tcm.save_triple_clock_checkpoint(teacher, teacher_path, extra_meta={'compute': cinfo})

    did_asymmetric = bool(distill_student and asymmetric_smap_distill and len(student_enc_idx) < len(enc_feats))
    s_enc_idx = student_enc_idx if did_asymmetric else None
    s_enc_feats = list(student_enc_feats) if did_asymmetric else list(enc_feats)

    kd_stats: Dict[str, float] = {}
    if distill_student:
        s_ep = int(student_epochs if student_epochs is not None else min(max(int(epochs), 1), 15))
        student, kd_stats = distill.distill_triple_clock_indexed(
            teacher, tr_tc_ds,
            val_ds=va_tc_ds,
            student_encoder_indices=s_enc_idx,
            student_lstm_units=int(student_lstm_units),
            student_seasonal_units=int(student_seasonal_units),
            student_hourly_units=int(student_hourly_units),
            huber_delta=huber_delta,
            underpredict_weight=underpredict_weight,
            peak_loss_weight=peak_loss_weight,
            epochs=s_ep,
            batch_size=bs, lr=min(learning_rate * 1.5, 3e-3),
            seed=int(seed) + 1001, device=cinfo['device'], bf16=use_bf16,
        )
    else:
        student = members[0]
        if quantiles:
            kd_stats.update(distill.calibrate_student_bands_indexed(
                student, va_tc_ds.with_encoder_indices(s_enc_idx),
                batch_size=max(bs, 256), device=cinfo['device'], bf16=use_bf16,
            ))
    student_path = os.path.join(base_path, 'OpenFlowStudent.pt')
    tcm.save_triple_clock_checkpoint(student, student_path, extra_meta={'kd_stats': kd_stats})

    # Level-1C Tabular GBDT Specialist (subsampled safely at 200+ river scale)
    rng_sub = np.random.default_rng(int(seed) + 77)
    max_gbdt = int(_env_int('OPENFLOW_GBDT_MAX_WINDOWS', 120000))
    tr_sub_idx = (np.sort(rng_sub.choice(len(tr_ds), size=max_gbdt, replace=False))
                  if len(tr_ds) > max_gbdt else np.arange(len(tr_ds), dtype=np.int64))
    tr_s_in, tr_s_tgt = tr_ds.get_batch(tr_sub_idx)
    if s_enc_idx is not None:
        tr_s_in = dict(tr_s_in)
        tr_s_in['encoder_input'] = tr_s_in['encoder_input'][..., s_enc_idx]
    gbdt = tabular_specialist.TabularGBDTSpecialist(random_state=int(seed))
    gbdt.fit(
        tr_s_in['encoder_input'], tr_s_in['decoder_input'],
        tr_s_in['persistence_input'], tr_s_tgt,
        static_X=tr_s_in.get('static_input'),
        enc_features=s_enc_feats, dec_features=dec_feats,
    )
    del tr_s_in, tr_s_tgt
    gbdt_path = os.path.join(base_path, 'tabular_gbdt.pkl')
    gbdt.save(gbdt_path)

    # Level-2 Meta-Stacker trained + split-conformal calibrated on held-out val split
    max_meta = int(_env_int('OPENFLOW_META_MAX_WINDOWS', 60000))
    va_sub_idx = (np.linspace(0, len(va_ds) - 1, max_meta).round().astype(np.int64)
                  if len(va_ds) > max_meta else np.arange(len(va_ds), dtype=np.int64))
    va_sub_ds = va_ds.subset(va_sub_idx)
    va_sub_tc = distill.IndexedTripleClockDataset(
        va_sub_ds, hourly_by_site,
        encoder_hours=enc_h, decoder_hours=dec_h, tail_days=tail_d,
        encoder_indices=s_enc_idx,
    )
    va_neural_out = distill.predict_triple_clock_indexed(
        student, va_sub_tc, batch_size=max(bs, 256), device=cinfo['device'], bf16=use_bf16,
        keys=('daily_flow', 'daily_quantiles'),
    )
    va_q_neural = va_neural_out['daily_flow'].mean(axis=-1)
    va_d_in, va_d_tgt = va_sub_ds.get_batch(np.arange(len(va_sub_ds), dtype=np.int64))
    va_enc_s = va_d_in['encoder_input'][..., s_enc_idx] if s_enc_idx is not None else va_d_in['encoder_input']
    va_q_gbdt = gbdt.predict(
        va_enc_s, va_d_in['decoder_input'],
        va_d_in['persistence_input'], static_X=va_d_in.get('static_input'),
    )
    n_va, n_dec = va_q_neural.shape
    l1_preds = np.zeros((n_va, n_dec, meta_stacker.NUM_SPECIALISTS), dtype='float32')
    l1_mask = np.zeros((n_va, n_dec, meta_stacker.NUM_SPECIALISTS), dtype='float32')
    l1_preds[:, :, 0] = va_q_neural
    l1_mask[:, :, 0] = 1.0
    l1_preds[:, :, 2] = va_q_gbdt
    l1_mask[:, :, 2] = 1.0
    if 'prior_flow' in dec_feats and 'prior_known' in dec_feats:
        p_idx = dec_feats.index('prior_flow')
        pk_idx = dec_feats.index('prior_known')
        l1_preds[:, :, 3] = va_d_in['decoder_input'][:, :, p_idx]
        l1_mask[:, :, 3] = (va_d_in['decoder_input'][:, :, pk_idx] > 0.5).astype('float32')

    neural_width = None
    if 'daily_quantiles' in va_neural_out:
        dq = va_neural_out['daily_quantiles'].mean(axis=2)  # (N_va, D, Q)
        neural_width = np.maximum(dq[:, :, -1] - dq[:, :, 0], 0.0)
    va_ctx = meta_stacker.build_meta_context(l1_preds, l1_mask, neural_width=neural_width)
    meta_net, meta_stats = meta_stacker.fit_meta_stacker(
        l1_preds, l1_mask, va_d_tgt, context=va_ctx,
        epochs=int(meta_epochs), seed=int(seed),
    )
    del va_d_in, va_d_tgt, va_enc_s, va_neural_out
    meta_path = os.path.join(base_path, 'OpenFlowMeta.pt')
    meta_stacker.save_meta_stacker(meta_net, meta_path)

    # Evaluate distilled Student on chronological held-out test split (batched, zero OOM)
    quality_report = None
    chart_paths: List[str] = []
    if len(te_ds) > 0:
        te_tc_ds = distill.IndexedTripleClockDataset(
            te_ds, hourly_by_site,
            encoder_hours=enc_h, decoder_hours=dec_h, tail_days=tail_d,
            encoder_indices=s_enc_idx,
        )
        te_out = distill.predict_triple_clock_indexed(
            student, te_tc_ds, batch_size=max(bs, 256), device=cinfo['device'], bf16=use_bf16,
            keys=('daily_flow', 'daily_quantiles'),
        )
        te_samples = te_ds.to_samples()
        fc = evaluate.forecasts(
            te_samples,
            te_out['daily_flow'],
            scalers,
            band=te_out.get('daily_quantiles'),
            quantiles=quantiles,
            station_areas_km2=station_areas_km2,
            encoder_features=enc_feats,
            decoder_features=dec_feats,
        )
        quality_report = evaluate.build_report(fc)
        chart_paths = _write_post_training_charts(
            te_samples,
            te_out['daily_flow'],
            te_out.get('daily_quantiles'),
            scalers,
            base_path,
            quantiles=quantiles,
            station_areas_km2=station_areas_km2,
            encoder_features=enc_feats,
            model_version=(os.getenv('OPENFLOW_MODEL_VERSION') or 'OpenFlowStudent-TripleClock'),
        )
        del te_samples, te_out, fc
    gc.collect()
    if cinfo['device'] == 'cuda':
        torch.cuda.empty_cache()

    training_config = {
        'backend': 'torch',
        'architecture': 'triple_clock_mts_lstm',
        'meta_space': 'scaled_log1p',
        'torch_version': torch.__version__,
        'feature_set': feature_set,
        'encoder_days': ENCODER_DAYS,
        'decoder_days': DECODER_DAYS,
        'hourly_encoder_hours': enc_h,
        'hourly_decoder_hours': dec_h,
        'tail_days': tail_d,
        'encoder_features': s_enc_feats,
        'teacher_encoder_features': list(enc_feats),
        'student_encoder_features': s_enc_feats,
        'privileged_teacher_features': [c for c in windowing.PRIVILEGED_TEACHER_FEATURES if c in enc_feats],
        'asymmetric_smap_distill': did_asymmetric,
        'decoder_features': dec_feats,
        'window_built_decoder_features': [
            c for c in windowing.ALL_WINDOW_BUILT_DECODER_FEATURES if c in dec_feats
        ],
        'target_features': list(windowing.TARGET_FEATURES),
        'num_stations': len(station_index),
        'num_basins': len(basin_index),
        'static_schema': schema_key,
        'static_features': static_feature_names,
        'static_scalers': static_scalers,
        'seasonal_features': list(seas_feats) if seas_feats else [],
        'seasonal_steps': windowing.SEASONAL_STEPS if seas_feats else 0,
        'seasonal_block_days': windowing.SEASONAL_BLOCK_DAYS if seas_feats else 0,
        'quantiles': [float(q) for q in (quantiles or ())],
        'lstm_units': int(lstm_units),
        'student_lstm_units': int(student_lstm_units),
        'student_hourly_units': int(student_hourly_units),
        'ensemble_size': int(ensemble_size),
        'use_hydro_moe': bool(use_hydro_moe),
        'distill_student': bool(distill_student),
        'kd_stats': kd_stats,
        'meta_stats': meta_stats,
        'huber_delta': float(huber_delta),
        'underpredict_weight': float(underpredict_weight),
        'peak_loss_weight': float(peak_loss_weight),
        'event_weight': float(event_weight),
        'lead_weight_power': float(lead_weight_power),
        'flow_units': 'mm_day' if station_areas_km2 else 'cfs',
        'station_areas_km2': station_areas_km2,
        'disabled_sources': list(disabled_sources),
        'pruned_features': pruned,
        'real_forecast_training': has_real_fc,
        'seasonal_snow_density': _env_bool('OPENFLOW_SEASONAL_SNOW_DENSITY', True),
        'hydro_multicoord': _env_bool('OPENFLOW_HYDRO_MULTICOORD', True),
        'multimodel_forecast': _env_bool('OPENFLOW_MULTIMODEL_FORECAST', False),
        'upstream_change_mode': 'mass_balance_hold',
        'upstream_registry': 'upstream_gauges.json',
        'basin_zones': 'basin_zones.json',
        'training_years': int(os.getenv('OPENFLOW_TRAINING_YEARS', '') or combine_data.TRAINING_YEARS),
        'trained_at': datetime.now(timezone.utc).isoformat(),
    }
    _write_common_artifacts(base_path, training_config, scalers, station_index, basin_index, quality_report)

    exported = None
    if export_artifacts:
        import export_mobile_bundle
        exported = export_mobile_bundle.build_mobile_bundle(
            base_path,
            student,
            meta_net,
            export_coreml=export_coreml,
            caravan_dir=caravan_dir,
            scalers=scalers,
            static_scalers=static_scalers if schema_key == 'global' else None,
            encoder_features=s_enc_feats,
            teacher_encoder_features=list(enc_feats),
            decoder_features=dec_feats,
            seasonal_features=list(seas_feats) if seas_feats else None,
        )
        exported['verification'] = export_mobile_bundle.verify_mobile_bundle(base_path)

    return {
        'model_path': student_path,
        'teacher_path': teacher_path,
        'meta_path': meta_path,
        'gbdt_path': gbdt_path,
        'training_config': training_config,
        'quality_report': quality_report,
        'hindcast_charts': chart_paths,
        'kd_stats': kd_stats,
        'meta_stats': meta_stats,
        'compute': cinfo,
        'exported': exported,
    }


def main(argv=None) -> int:
    openflow_config.apply_profile_defaults()
    parser = argparse.ArgumentParser(description='Train OpenFlow Seq2Seq / Triple-Clock model with PyTorch 2.x (RTX 6000 Ada)')
    parser.add_argument('--base-path', default=combine_data.get_base_path())
    parser.add_argument('--feature-set', default=os.getenv('OPENFLOW_FEATURE_SET', 'full'))
    parser.add_argument('--static-schema', default=os.getenv('OPENFLOW_STATIC_SCHEMA', 'streamcat'))
    parser.add_argument('--epochs', type=int, default=_env_int('OPENFLOW_EPOCHS', DEFAULT_EPOCHS))
    parser.add_argument('--steady-stride', type=int, default=_env_int('OPENFLOW_STEADY_STRIDE', 1))
    parser.add_argument('--triple-clock', action='store_true', default=_env_bool('OPENFLOW_TRIPLE_CLOCK', False),
                        help='Run Phase C+D+E Triple-Clock Teacher->Student KD + Meta-Stacker pipeline')
    parser.add_argument('--export', action='store_true', help='Run ONNX + CoreML 8+ export after saving')
    parser.add_argument('--cpu', action='store_true', help='Force CPU training')
    args = parser.parse_args(argv)

    _wait_if_paused()

    base_path = os.path.abspath(args.base_path)
    from data import build_station_attributes as bsa
    from data import global_catalog
    if args.static_schema.strip().lower() == 'global':
        station_attrs = global_catalog.build_global_catalog(include_chile_flagships=True)
    else:
        station_attrs = bsa.load_station_attributes()

    cached = os.path.join(base_path, 'openFlowML', 'combined_data_all_sites.csv')
    if _env_bool('OPENFLOW_REUSE_COMBINED', False) and os.path.exists(cached):
        raw = pd.read_csv(cached)
        site_file = os.getenv('OPENFLOW_SITE_IDS_FILE', '').strip()
        if site_file and 'site_id' in raw.columns:
            resolved_sf = site_file if os.path.isabs(site_file) else os.path.join(openflow_config.REPO_ROOT, site_file)
            if os.path.exists(resolved_sf):
                allowed_sites = set(bsa._read_site_list(resolved_sf))
                if allowed_sites:
                    before_n = int(raw['site_id'].nunique())
                    raw = raw[raw['site_id'].isin(allowed_sites)].copy()
                    after_n = int(raw['site_id'].nunique())
                    if after_n != before_n:
                        logger.info("Filtered cached combined_data to %s: %d -> %d stations",
                                    site_file, before_n, after_n)
    else:
        os.environ['OPENFLOW_SKIP_COMBINE_NORMALIZE'] = '1'
        raw = combine_data.main()

    station_areas_km2 = None
    if _env_bool('OPENFLOW_SPECIFIC_DISCHARGE', True) and 'site_id' in raw.columns:
        sites = sorted(raw['site_id'].dropna().unique())
        areas = bsa.station_areas_map(sites, station_attrs)
        if len(areas) == len(sites) and areas:
            station_areas_km2 = areas

    fit_mask = _train_fit_mask(raw)
    data = normalize_data.normalize_data(
        raw, artifacts_dir=base_path, fit_mask=fit_mask,
        station_areas_km2=station_areas_km2,
    )
    del raw, fit_mask
    gc.collect()
    with open(os.path.join(base_path, 'scalers.json')) as f:
        scalers = json.load(f)
    with open(os.path.join(base_path, 'station_index.json')) as f:
        station_index = json.load(f)
    with open(os.path.join(base_path, 'basin_index.json')) as f:
        basin_index = json.load(f)

    forecast_table = None
    if _env_bool('OPENFLOW_TRAIN_REAL_FORECASTS', True):
        fc_dir = os.getenv('OPENFLOW_REFORECAST_DIR', '').strip() or combine_data._resolve_cache_dir()
        if fc_dir:
            try:
                from data import get_gefs_reforecast
                ft = get_gefs_reforecast.load_reforecast_table(fc_dir)
                if ft is not None and not ft.empty:
                    forecast_table = ft
            except Exception as e:
                logger.warning("Reforecast table skipped: %s", e)

    disabled = sorted(
        name for name in ('SMAP', 'SNODAS', 'GRACE', 'MRMS', 'DROUGHT', 'RESERVOIR', 'UPSTREAM',
                          'BASIN_PRECIP', 'ENERGY', 'HYDRO_FORCING', 'GRIDDED_SWE', 'GROUNDWATER', 'PRIOR')
        if _env_bool(f'OPENFLOW_DISABLE_{name}', False)
    )
    quantiles = (torch_model.DEFAULT_QUANTILES if _env_bool('OPENFLOW_BAND', True) else ())

    if args.triple_clock:
        asym_flag = _env_bool('OPENFLOW_ASYMMETRIC_SMAP_DISTILL', False)
        prune_flag = _env_bool('OPENFLOW_PRUNE_DEAD_FEATURES', True)
        static_flag = _env_bool('OPENFLOW_STATIC_ATTRIBUTES', True)
        seas_flag = _env_bool('OPENFLOW_SEASONAL_ENCODER', True)
        prep = _prepare_training_windows(
            data, scalers,
            station_attrs=station_attrs, forecast_table=forecast_table,
            feature_set=args.feature_set, static_schema=args.static_schema or 'global',
            disabled_sources=disabled, prune_dead_features=prune_flag,
            use_static_attributes=static_flag, use_seasonal_encoder=seas_flag,
            steady_stride=args.steady_stride, asymmetric_smap_distill=asym_flag,
        )
        del data, forecast_table
        gc.collect()
        res = train_triple_clock_pipeline(
            None, scalers, station_index, basin_index,
            base_path=base_path,
            station_attrs=station_attrs,
            station_areas_km2=station_areas_km2,
            forecast_table=None,
            feature_set=args.feature_set,
            static_schema=args.static_schema,
            disabled_sources=disabled,
            prune_dead_features=prune_flag,
            use_static_attributes=static_flag,
            use_seasonal_encoder=seas_flag,
            lstm_units=_env_int('OPENFLOW_LSTM_UNITS', 256),
            seasonal_units=_env_int('OPENFLOW_SEASONAL_UNITS', 64),
            hourly_units=_env_int('OPENFLOW_HOURLY_UNITS', 96),
            student_lstm_units=_env_int('OPENFLOW_STUDENT_LSTM_UNITS', 128),
            student_hourly_units=_env_int('OPENFLOW_STUDENT_HOURLY_UNITS', 64),
            use_hydro_moe=_env_bool('OPENFLOW_HYDRO_MOE', True),
            distill_student=_env_bool('OPENFLOW_DISTILL_STUDENT', True),
            asymmetric_smap_distill=asym_flag,
            quantiles=quantiles,
            ensemble_size=_env_int('OPENFLOW_ENSEMBLE_SIZE', 3),
            epochs=args.epochs,
            patience=_env_int('OPENFLOW_PATIENCE', DEFAULT_PATIENCE),
            learning_rate=_env_float('OPENFLOW_LEARNING_RATE', DEFAULT_LR),
            steady_stride=args.steady_stride,
            huber_delta=_env_float('OPENFLOW_HUBER_DELTA', 0.12),
            underpredict_weight=_env_float('OPENFLOW_UNDERPREDICT_WEIGHT', 1.05),
            peak_loss_weight=_env_float('OPENFLOW_PEAK_LOSS_WEIGHT', 0.06),
            event_weight=_env_float('OPENFLOW_EVENT_WEIGHT', 1.5),
            lead_weight_power=_env_float('OPENFLOW_LEAD_WEIGHT_POWER', 1.5),
            force_cpu=args.cpu,
            export_artifacts=args.export,
            prepared=prep,
        )
    else:
        asym_flag = _env_bool('OPENFLOW_ASYMMETRIC_SMAP_DISTILL', False)
        prune_flag = _env_bool('OPENFLOW_PRUNE_DEAD_FEATURES', True)
        static_flag = _env_bool('OPENFLOW_STATIC_ATTRIBUTES', True)
        seas_flag = _env_bool('OPENFLOW_SEASONAL_ENCODER', False)
        num_st = max(len(station_index), int(data['station_idx'].max())) if 'station_idx' in data else len(station_index)
        num_ba = max(len(basin_index), int(data['basin_idx'].max())) if 'basin_idx' in data else len(basin_index)
        prep = _prepare_training_windows(
            data, scalers,
            station_attrs=station_attrs, forecast_table=forecast_table,
            feature_set=args.feature_set, static_schema=args.static_schema,
            disabled_sources=disabled, prune_dead_features=prune_flag,
            use_static_attributes=static_flag, use_seasonal_encoder=seas_flag,
            steady_stride=args.steady_stride, asymmetric_smap_distill=asym_flag,
        )
        # Release multi-GB DataFrames BEFORE spawning forked DataLoader workers
        del data, forecast_table
        gc.collect()
        res = train_pipeline(
            None, scalers, station_index, basin_index,
            base_path=base_path,
            station_attrs=station_attrs,
            station_areas_km2=station_areas_km2,
            forecast_table=None,
            feature_set=args.feature_set,
            static_schema=args.static_schema,
            disabled_sources=disabled,
            prune_dead_features=prune_flag,
            use_static_attributes=static_flag,
            use_seasonal_encoder=seas_flag,
            lstm_units=_env_int('OPENFLOW_LSTM_UNITS', 64),
            seasonal_units=_env_int('OPENFLOW_SEASONAL_UNITS', 32),
            station_dropout=_env_float('OPENFLOW_STATION_DROPOUT', 0.1),
            forget_gate_bias=_env_float('OPENFLOW_FORGET_GATE_BIAS', 3.0),
            loss_type=os.getenv('OPENFLOW_LOSS', 'huber'),
            huber_delta=_env_float('OPENFLOW_HUBER_DELTA', DEFAULT_HUBER_DELTA),
            underpredict_weight=_env_float('OPENFLOW_UNDERPREDICT_WEIGHT', DEFAULT_UNDERPREDICT_WEIGHT),
            peak_loss_weight=_env_float('OPENFLOW_PEAK_LOSS_WEIGHT', DEFAULT_PEAK_LOSS_WEIGHT),
            event_weight=_env_float('OPENFLOW_EVENT_WEIGHT', DEFAULT_EVENT_WEIGHT),
            lead_weight_power=_env_float('OPENFLOW_LEAD_WEIGHT_POWER', DEFAULT_LEAD_WEIGHT_POWER),
            quantiles=quantiles,
            ensemble_size=_env_int('OPENFLOW_ENSEMBLE_SIZE', 3),
            epochs=args.epochs,
            learning_rate=_env_float('OPENFLOW_LEARNING_RATE', DEFAULT_LR),
            steady_stride=args.steady_stride,
            final_refit=_env_bool('OPENFLOW_FINAL_REFIT', True),
            force_cpu=args.cpu,
            export_artifacts=args.export,
            asymmetric_smap_distill=asym_flag,
            precomputed_prep=prep,
            num_stations_override=num_st,
            num_basins_override=num_ba,
        )
    logger.info("PyTorch training complete: %s", res['model_path'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
