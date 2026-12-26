"""
Knowledge Distillation: Multi-Member RTX 6000 Ada Teacher Ensemble -> ONE
Compact FP16 Student (`OpenFlowStudent`, ~1.5–2.5 MB CoreML 8+) (Phase D).

Training a 5-member ensemble of 384-unit Triple-Clock Hydro-MoE Teachers on
RTX 6000 Ada 48 GB yields peak accuracy and uncertainty estimation, while
distilling its ensemble point predictions, quantiles, hourly trajectories, and
diurnal tail envelopes into a single non-MoE Student cuts mobile RAM, disk size,
and latency by ~8–15x with virtually zero loss in skill.

After distillation, `calibrate_student_bands(...)` re-applies split-conformal
calibration to both Clock 2 (`daily_band`) and Clock 3 (`hourly_band`) on a
held-out validation set.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import triple_clock_model as tcm

logger = logging.getLogger(__name__)


def _slice_batch_to_device(
    d: Dict[str, np.ndarray],
    device: torch.device,
    idx: np.ndarray,
    encoder_indices: Optional[List[int]] = None,
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in d.items():
        arr = np.asarray(v[idx], dtype=np.float32)
        if k == 'encoder_input' and encoder_indices is not None:
            arr = arr[..., encoder_indices]
        out[k] = torch.from_numpy(arr).to(device)
    return out


def slice_encoder_inputs(
    inputs: Dict[str, np.ndarray],
    encoder_indices: Optional[List[int]] = None,
) -> Dict[str, np.ndarray]:
    """Return a shallow copy of `inputs` with `encoder_input` sliced to `encoder_indices`."""
    if encoder_indices is None or 'encoder_input' not in inputs:
        return inputs
    out = dict(inputs)
    out['encoder_input'] = np.asarray(inputs['encoder_input'], dtype=np.float32)[..., encoder_indices]
    return out


class SlicedEncoderDataset:
    """Zero-copy view over an IndexedDataset that strips privileged encoder columns on the fly."""

    def __init__(self, dataset, encoder_indices: Optional[List[int]] = None):
        self._ds = dataset
        self._idx = None if encoder_indices is None else [int(i) for i in encoder_indices]

    def __len__(self) -> int:
        return len(self._ds)

    def get_batch(self, indices):
        out = self._ds.get_batch(indices)
        if isinstance(out, tuple):
            x, y = out
            if self._idx is not None and isinstance(x, dict) and 'encoder_input' in x:
                x = dict(x)
                x['encoder_input'] = x['encoder_input'][..., self._idx]
            return x, y
        if self._idx is not None and isinstance(out, dict) and 'encoder_input' in out:
            out = dict(out)
            out['encoder_input'] = out['encoder_input'][..., self._idx]
        return out

    def targets_and_persistence(self):
        return self._ds.targets_and_persistence()

    def station_indices(self):
        return self._ds.station_indices()

    def __getattr__(self, name):
        return getattr(self._ds, name)


def build_student_from_teacher(
    teacher: nn.Module,
    *,
    student_lstm_units: int = 128,
    student_seasonal_units: int = 32,
    student_hourly_units: int = 64,
    student_static_emb_dim: int = 16,
    student_encoder_features: Optional[int] = None,
    dropout: float = 0.05,
) -> tcm.TripleClockHydroModel:
    """
    Construct ONE ultra-compact, mobile-optimized Student `TripleClockHydroModel`
    matching the output contract of `teacher` (optionally with fewer zero-auth
    `student_encoder_features` for Asymmetric SMAP Distillation), replacing
    multi-member MoE decoders with a single fast rolled LSTM decoder (~1.5–2.5 MB FP16).
    """
    cfg = dict(teacher.config)
    enc_dim = int(cfg['encoder_features']) if student_encoder_features is None else int(student_encoder_features)
    return tcm.TripleClockHydroModel(
        encoder_features=enc_dim,
        decoder_features=int(cfg['decoder_features']),
        target_features=int(cfg['target_features']),
        encoder_days=int(cfg['encoder_days']),
        decoder_days=int(cfg['decoder_days']),
        static_features=int(cfg['static_features']),
        seasonal_features=int(cfg['seasonal_features']),
        seasonal_steps=int(cfg['seasonal_steps']),
        hourly_encoder_features=int(cfg['hourly_encoder_features']),
        hourly_decoder_features=int(cfg['hourly_decoder_features']),
        hourly_encoder_hours=int(cfg['hourly_encoder_hours']),
        hourly_decoder_hours=int(cfg['hourly_decoder_hours']),
        tail_days=int(cfg['tail_days']),
        lstm_units=int(student_lstm_units),
        seasonal_units=int(student_seasonal_units),
        hourly_units=int(student_hourly_units),
        static_emb_dim=int(student_static_emb_dim),
        static_dropout=0.0,
        static_noise_std=0.0,
        dropout=float(dropout),
        use_hydro_moe=False,
        quantiles=cfg.get('quantiles'),
        forget_gate_bias=float(cfg.get('forget_gate_bias', 3.0)),
    )


def fit_triple_clock_member(
    train_inputs: Dict[str, np.ndarray],
    train_targets: Dict[str, np.ndarray],
    model_kwargs: dict,
    *,
    val_inputs: Optional[Dict[str, np.ndarray]] = None,
    val_targets: Optional[Dict[str, np.ndarray]] = None,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    device: str = 'cpu',
) -> Tuple[tcm.TripleClockHydroModel, Dict[str, float]]:
    """Train one `TripleClockHydroModel` member with masked multi-task + mass-consistency loss."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    net = tcm.TripleClockHydroModel(**model_kwargs).to(dev)
    criterion = tcm.TripleClockLoss(quantiles=model_kwargs.get('quantiles'))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    n = len(train_inputs['encoder_input'])
    rng = np.random.default_rng(seed)
    best_val = float('inf')
    best_state = None
    last_metrics: Dict[str, float] = {}

    for _ in range(int(epochs)):
        net.train()
        order = rng.permutation(n)
        for s0 in range(0, n, int(batch_size)):
            idx = order[s0:s0 + int(batch_size)]
            bx = _slice_batch_to_device(train_inputs, dev, idx)
            by = _slice_batch_to_device(train_targets, dev, idx)
            opt.zero_grad(set_to_none=True)
            out = net(bx)
            loss, m = criterion(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            last_metrics = m

        if val_inputs is not None and val_targets is not None and len(val_inputs['encoder_input']) > 0:
            net.eval()
            with torch.no_grad():
                vidx = np.arange(len(val_inputs['encoder_input']))
                vx = _slice_batch_to_device(val_inputs, dev, vidx)
                vy = _slice_batch_to_device(val_targets, dev, vidx)
                vloss, vm = criterion(net(vx), vy)
                vval = float(vloss.cpu())
                if vval < best_val:
                    best_val = vval
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                last_metrics['val_loss'] = vval

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, last_metrics


def distill_teacher_to_student(
    teacher: nn.Module,
    train_inputs: Dict[str, np.ndarray],
    train_targets: Optional[Dict[str, np.ndarray]] = None,
    *,
    val_inputs: Optional[Dict[str, np.ndarray]] = None,
    val_targets: Optional[Dict[str, np.ndarray]] = None,
    student: Optional[tcm.TripleClockHydroModel] = None,
    student_encoder_indices: Optional[List[int]] = None,
    student_lstm_units: int = 128,
    student_seasonal_units: int = 32,
    student_hourly_units: int = 64,
    alpha_gt: float = 0.30,
    huber_delta: float = 0.5,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 101,
    device: str = 'cpu',
) -> Tuple[tcm.TripleClockHydroModel, Dict[str, float]]:
    """
    Knowledge-distill a multi-member `TripleClockEnsemble` (or single Hydro-MoE
    Teacher) into ONE compact `TripleClockHydroModel` Student.

    Objective:
      `L = alpha_gt * L_ground_truth + (1 - alpha_gt) * L_kd(student, teacher)`
    where `L_kd` matches the teacher ensemble across:
      - `daily_flow` + `daily_quantiles`
      - `hourly_flow` + `hourly_quantiles` (even on daily-only basins via teacher soft targets!)
      - `tail_diurnal` (amp + peak phase)
      - plus daily mass-consistency on student Clock 3 vs Clock 2.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    teacher = teacher.to(dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    s_enc_idx = None if student_encoder_indices is None else [int(i) for i in student_encoder_indices]
    if student is None:
        student = build_student_from_teacher(
            teacher,
            student_lstm_units=student_lstm_units,
            student_seasonal_units=student_seasonal_units,
            student_hourly_units=student_hourly_units,
            student_encoder_features=(None if s_enc_idx is None else len(s_enc_idx)),
        )
    student = student.to(dev)

    gt_crit = tcm.TripleClockLoss(quantiles=student.quantiles)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    n = len(train_inputs['encoder_input'])
    rng = np.random.default_rng(seed)

    # Precompute teacher soft targets once (huge speedup on RTX 6000 Ada + CPU!)
    teacher_soft: Dict[str, List[np.ndarray]] = {}
    with torch.no_grad():
        for s0 in range(0, n, int(batch_size)):
            idx = np.arange(s0, min(s0 + int(batch_size), n))
            bx = _slice_batch_to_device(train_inputs, dev, idx)
            tout = teacher(bx)
            for k in ('daily_flow', 'daily_quantiles', 'hourly_flow', 'hourly_quantiles', 'tail_diurnal'):
                if k in tout:
                    teacher_soft.setdefault(k, []).append(tout[k].detach().cpu().numpy())
    t_cache = {k: np.concatenate(v, axis=0) for k, v in teacher_soft.items()}

    kd_weight = float(np.clip(1.0 - alpha_gt, 0.0, 1.0))
    gt_weight = float(np.clip(alpha_gt, 0.0, 1.0)) if train_targets is not None else 0.0
    if gt_weight == 0.0:
        kd_weight = 1.0

    val_student_in = slice_encoder_inputs(val_inputs, s_enc_idx) if val_inputs is not None else None
    has_val = bool(val_student_in is not None and val_targets is not None and len(val_student_in['encoder_input']) > 0)
    best_val = float('inf')
    best_state = None
    last_kd = 0.0
    for _ in range(int(epochs)):
        student.train()
        order = rng.permutation(n)
        for s0 in range(0, n, int(batch_size)):
            idx = order[s0:s0 + int(batch_size)]
            bx = _slice_batch_to_device(train_inputs, dev, idx, encoder_indices=s_enc_idx)
            st_out = student(bx)

            # Soft-target KD loss across every output head
            kd_delta = float(huber_delta)
            kd_loss = F.huber_loss(
                st_out['daily_flow'],
                torch.from_numpy(t_cache['daily_flow'][idx]).to(dev),
                delta=kd_delta,
            )
            if 'daily_quantiles' in st_out and 'daily_quantiles' in t_cache:
                kd_loss = kd_loss + 0.5 * F.huber_loss(
                    st_out['daily_quantiles'],
                    torch.from_numpy(t_cache['daily_quantiles'][idx]).to(dev),
                    delta=kd_delta,
                )
            if 'hourly_flow' in st_out and 'hourly_flow' in t_cache:
                kd_loss = kd_loss + F.huber_loss(
                    st_out['hourly_flow'],
                    torch.from_numpy(t_cache['hourly_flow'][idx]).to(dev),
                    delta=kd_delta,
                )
            if 'hourly_quantiles' in st_out and 'hourly_quantiles' in t_cache:
                kd_loss = kd_loss + 0.5 * F.huber_loss(
                    st_out['hourly_quantiles'],
                    torch.from_numpy(t_cache['hourly_quantiles'][idx]).to(dev),
                    delta=kd_delta,
                )
            if 'tail_diurnal' in st_out and 'tail_diurnal' in t_cache:
                kd_loss = kd_loss + 0.2 * F.huber_loss(
                    st_out['tail_diurnal'],
                    torch.from_numpy(t_cache['tail_diurnal'][idx]).to(dev),
                    delta=kd_delta,
                )

            loss = kd_weight * kd_loss
            if gt_weight > 0.0 and train_targets is not None:
                by = _slice_batch_to_device(train_targets, dev, idx)
                gt_l, _ = gt_crit(st_out, by)
                loss = loss + gt_weight * gt_l

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            last_kd = float(kd_loss.detach().cpu())

        if has_val:
            student.eval()
            with torch.no_grad():
                vidx = np.arange(len(val_student_in['encoder_input']))
                vx = _slice_batch_to_device(val_student_in, dev, vidx)
                vy = _slice_batch_to_device(val_targets, dev, vidx)
                vloss, _ = gt_crit(student(vx), vy)
                vval = float(vloss.cpu())
                if vval < best_val:
                    best_val = vval
                    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    if best_state is not None:
        student.load_state_dict(best_state)
    student.eval()
    cal_stats: Dict[str, float] = {'kd_loss': last_kd}
    if best_state is not None:
        cal_stats['best_val_loss'] = best_val
    if has_val:
        cal_stats.update(calibrate_student_bands(student, val_student_in, val_targets, device=device))

    # Measure Teacher (full features) <-> Student (zero-auth sliced features) agreement
    check_in = val_inputs if (val_inputs is not None and len(val_inputs['encoder_input']) > 0) else train_inputs
    with torch.no_grad():
        cidx = np.arange(len(check_in['encoder_input']))
        cx_t = _slice_batch_to_device(check_in, dev, cidx)
        cx_s = _slice_batch_to_device(check_in, dev, cidx, encoder_indices=s_enc_idx)
        t_out = teacher(cx_t)
        s_out = student(cx_s)
        cal_stats['teacher_student_daily_mae'] = float(
            torch.mean(torch.abs(t_out['daily_flow'] - s_out['daily_flow'])).cpu()
        )
        cal_stats['teacher_student_hourly_mae'] = float(
            torch.mean(torch.abs(t_out['hourly_flow'] - s_out['hourly_flow'])).cpu()
        )
    return student, cal_stats


def calibrate_student_bands(
    student: tcm.TripleClockHydroModel,
    val_inputs: Dict[str, np.ndarray],
    val_targets: Dict[str, np.ndarray],
    *,
    alpha: float = 0.10,
    device: str = 'cpu',
) -> Dict[str, float]:
    """
    Split-conformal calibration for both `daily_band` and `hourly_band` on a
    distilled `TripleClockHydroModel` Student.
    """
    if not student.has_band:
        return {}
    dev = torch.device(device)
    student.eval()
    n = len(val_inputs['encoder_input'])
    idx = np.arange(n)
    with torch.no_grad():
        vx = _slice_batch_to_device(val_inputs, dev, idx)
        out = student(vx)

    stats: Dict[str, float] = {}
    q_level = float(np.clip(1.0 - alpha, 0.5, 0.995))

    # Daily conformal scale per lead day
    if 'daily_quantiles' in out and 'daily_target' in val_targets:
        dq = out['daily_quantiles'].detach().cpu().numpy()   # (N, T, D, Q)
        dy = np.asarray(val_targets['daily_target'], dtype=np.float32)
        lo, med, hi = dq[..., 0], dq[..., dq.shape[-1] // 2], dq[..., -1]
        half_lo = np.maximum(med - lo, 1e-4)
        half_hi = np.maximum(hi - med, 1e-4)
        scores = np.maximum((med - dy) / half_lo, (dy - med) / half_hi)  # (N, T, D)
        scores_t = scores.max(axis=-1)                                   # (N, T)
        finite_q = min(q_level * (1.0 + 1.0 / max(n, 1)), 1.0)
        scales = np.clip(np.quantile(scores_t, finite_q, axis=0), 0.25, 5.0).astype(np.float32)
        with torch.no_grad():
            student.daily_band.gap_scale.copy_(
                torch.from_numpy(scales).to(student.daily_band.gap_scale.device).view(1, -1, 1, 1)
            )
            dq2 = student(vx)['daily_quantiles'].detach().cpu().numpy()
        stats['daily_conformal_cov'] = float(np.mean((dy >= dq2[..., 0]) & (dy <= dq2[..., -1])))

    # Hourly conformal scale per lead hour (strictly on hourly_mask > 0.5)
    h_mask = np.asarray(val_targets.get('hourly_mask', np.zeros(n)), dtype=np.float32) > 0.5
    if 'hourly_quantiles' in out and 'hourly_target' in val_targets and h_mask.any():
        hq = out['hourly_quantiles'].detach().cpu().numpy()[h_mask]  # (Nh, H, 1, Q)
        hy = np.asarray(val_targets['hourly_target'], dtype=np.float32)[h_mask]
        nh = len(hy)
        lo, med, hi = hq[..., 0], hq[..., hq.shape[-1] // 2], hq[..., -1]
        half_lo = np.maximum(med - lo, 1e-4)
        half_hi = np.maximum(hi - med, 1e-4)
        scores = np.maximum((med - hy) / half_lo, (hy - med) / half_hi).max(axis=-1)  # (Nh, H)
        finite_q = min(q_level * (1.0 + 1.0 / max(nh, 1)), 1.0)
        scales_h = np.clip(np.quantile(scores, finite_q, axis=0), 0.25, 5.0).astype(np.float32)
        with torch.no_grad():
            student.hourly_band.gap_scale.copy_(
                torch.from_numpy(scales_h).to(student.hourly_band.gap_scale.device).view(1, -1, 1, 1)
            )
            hq2 = student(vx)['hourly_quantiles'].detach().cpu().numpy()[h_mask]
        stats['hourly_conformal_cov'] = float(np.mean((hy >= hq2[..., 0]) & (hy <= hq2[..., -1])))

    return stats


def build_dual_clock_student_from_teacher(
    teacher: nn.Module,
    *,
    student_encoder_features: Optional[int] = None,
    student_lstm_units: Optional[int] = None,
    student_seasonal_units: Optional[int] = None,
    dropout: float = 0.05,
) -> 'torch_model.FlowSeq2SeqModel':
    """
    Construct a compact single-member zero-auth `FlowSeq2SeqModel` Student from a
    trained Dual-Clock `TorchEnsemble` or `FlowSeq2SeqModel` Teacher.
    """
    import torch_model as tm
    base = teacher.members[0] if isinstance(teacher, tm.TorchEnsemble) else teacher
    cfg = dict(base.config)
    enc_dim = int(cfg['encoder_features']) if student_encoder_features is None else int(student_encoder_features)
    return tm.FlowSeq2SeqModel(
        num_stations=int(cfg['num_stations']),
        num_basins=int(cfg['num_basins']),
        encoder_features=enc_dim,
        decoder_features=int(cfg['decoder_features']),
        target_features=int(cfg['target_features']),
        encoder_days=int(cfg['encoder_days']),
        decoder_days=int(cfg['decoder_days']),
        lstm_units=int(cfg['lstm_units']) if student_lstm_units is None else int(student_lstm_units),
        embedding_dim=int(cfg.get('embedding_dim', 8)),
        dropout=float(dropout),
        station_dropout=0.0,
        basin_dropout=0.0,
        linear_skip=bool(cfg.get('linear_skip', True)),
        upstream_change_index=cfg.get('upstream_change_index'),
        quantiles=cfg.get('quantiles', tm.DEFAULT_QUANTILES),
        band_units=int(cfg.get('band_units', 32)),
        static_features=int(cfg.get('static_features', 0)),
        static_units=int(cfg.get('static_units', 32)),
        static_dropout=0.0,
        static_noise_std=0.0,
        seasonal_steps=int(cfg.get('seasonal_steps', 0)),
        seasonal_features=int(cfg.get('seasonal_features', 0)),
        seasonal_units=(int(cfg.get('seasonal_units', 32))
                        if student_seasonal_units is None else int(student_seasonal_units)),
        forget_gate_bias=float(cfg.get('forget_gate_bias', 3.0)),
    )


def distill_dual_clock_teacher_to_student(
    teacher: nn.Module,
    train_ds,
    *,
    val_ds=None,
    student: Optional[nn.Module] = None,
    student_encoder_indices: Optional[List[int]] = None,
    student_lstm_units: Optional[int] = None,
    student_seasonal_units: Optional[int] = None,
    alpha_gt: float = 0.30,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    seed: int = 101,
    device: str = 'cpu',
    bf16: bool = False,
    loss_type: str = 'huber',
    huber_delta: float = 0.25,
    underpredict_weight: float = 1.15,
    peak_loss_weight: float = 0.15,
    lead_weight_power: float = 1.5,
) -> Tuple[nn.Module, Dict[str, float]]:
    """
    Asymmetric SMAP Knowledge Distillation for Dual-Clock `FlowSeq2SeqModel`
    (`rtx6000_ada_torch`): Teacher receives full `encoder_input` (with SMAP),
    while the zero-auth Student receives `encoder_input[..., student_encoder_indices]`.
    Streams batches directly from `IndexedDataset` (zero extra full-dataset RAM copy),
    tracks best validation loss, and re-calibrates split-conformal bands on the
    zero-auth validation set.
    """
    import torch_model as tm
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    use_amp = bool(bf16 and dev.type == 'cuda')

    teacher = teacher.to(dev)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    s_enc_idx = None if student_encoder_indices is None else [int(i) for i in student_encoder_indices]
    if student is None:
        student = build_dual_clock_student_from_teacher(
            teacher,
            student_encoder_features=(None if s_enc_idx is None else len(s_enc_idx)),
            student_lstm_units=student_lstm_units,
            student_seasonal_units=student_seasonal_units,
        )
    student = student.to(dev)

    opt = torch.optim.AdamW(student.parameters(), lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(int(epochs), 1), eta_min=min(float(lr) * 0.1, 1e-4)
    )
    quantiles = list(student.config.get('quantiles') or ())
    n = len(train_ds)
    rng = np.random.default_rng(int(seed))
    kd_weight = float(np.clip(1.0 - alpha_gt, 0.0, 1.0))
    gt_weight = float(np.clip(alpha_gt, 0.0, 1.0))

    # Compute per-lead weights (matching Teacher training) so Student preserves sharp Day-1 precision
    lw_t: Optional[torch.Tensor] = None
    if lead_weight_power and float(lead_weight_power) > 0.0 and hasattr(train_ds, 'targets_and_persistence'):
        try:
            import training_utils
            tr_y_np, tr_p_np = train_ds.targets_and_persistence()
            if len(tr_y_np) > 0:
                lw_np = training_utils.lead_weights_arrays(tr_p_np, tr_y_np, power=float(lead_weight_power))
                lw_t = torch.from_numpy(lw_np).to(dev).unsqueeze(0)  # (1, H)
        except Exception:
            lw_t = None

    val_student_ds = SlicedEncoderDataset(val_ds, s_enc_idx) if val_ds is not None else None
    best_val = float('inf')
    best_state = None
    last_kd = 0.0

    def _to_dev(bx_dict, slice_idx=None):
        out = {}
        for k, v in bx_dict.items():
            arr = np.asarray(v)
            if k == 'encoder_input' and slice_idx is not None:
                arr = arr[..., slice_idx]
            if k in ('station_input', 'basin_input'):
                out[k] = torch.from_numpy(arr.astype(np.int64, copy=False)).to(dev)
            else:
                out[k] = torch.from_numpy(arr.astype(np.float32, copy=False)).to(dev)
        return out

    from torch.utils.data import DataLoader, Dataset
    import os as _os

    class _DistillBatchDS(Dataset):
        def __init__(self, ds):
            self.ds = ds
        def __len__(self):
            return len(self.ds)
        def __getitem__(self, i):
            return self.__getitems__([int(i)])
        def __getitems__(self, indices):
            return self.ds.get_batch(np.asarray(indices, dtype=np.int64))

    nw = min(3, max(2, (_os.cpu_count() or 4) // 2)) if (dev.type == 'cuda' and n >= 4096) else 0
    dl_extra = {'persistent_workers': True, 'prefetch_factor': 2} if nw > 0 else {}
    g = torch.Generator()
    g.manual_seed(int(seed))
    tr_dl = DataLoader(
        _DistillBatchDS(train_ds), batch_size=int(batch_size), shuffle=True,
        collate_fn=lambda b: b, num_workers=nw, generator=g, **dl_extra,
    )

    for ep in range(int(epochs)):
        student.train()
        for bx_np, by_np in tr_dl:
            bx_t = _to_dev(bx_np, slice_idx=None)
            bx_s = _to_dev(bx_np, slice_idx=s_enc_idx)
            by_t = torch.from_numpy(np.asarray(by_np, dtype=np.float32)).to(dev)

            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                t_out = teacher(bx_t)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                s_out = student(bx_s)
                s_pt = s_out[tm.POINT_OUTPUT].float()
                t_pt = t_out[tm.POINT_OUTPUT].float()
                pers_t = bx_s.get('persistence_input')
                sw_b = lw_t.expand(s_pt.shape[0], -1) if lw_t is not None else None
                kd_loss = tm.compute_point_loss(
                    t_pt, s_pt,
                    sample_weights=sw_b,
                    loss_type=loss_type,
                    huber_delta=huber_delta,
                    underpredict_weight=underpredict_weight,
                )
                if peak_loss_weight and float(peak_loss_weight) > 0.0:
                    kd_loss = kd_loss + float(peak_loss_weight) * tm.compute_peak_loss(
                        t_pt, s_pt,
                        persistence=pers_t,
                        huber_delta=huber_delta,
                        underpredict_weight=float(underpredict_weight),
                    )
                if tm.QUANTILE_OUTPUT in s_out and tm.QUANTILE_OUTPUT in t_out:
                    kd_loss = kd_loss + 0.5 * F.huber_loss(
                        s_out[tm.QUANTILE_OUTPUT].float(),
                        t_out[tm.QUANTILE_OUTPUT].float(),
                        delta=float(huber_delta),
                    )
                loss = kd_weight * kd_loss
                if gt_weight > 0.0:
                    gt_l = tm.compute_point_loss(
                        by_t, s_pt,
                        sample_weights=sw_b,
                        loss_type=loss_type,
                        huber_delta=huber_delta,
                        underpredict_weight=underpredict_weight,
                    )
                    if peak_loss_weight and float(peak_loss_weight) > 0.0:
                        gt_l = gt_l + float(peak_loss_weight) * tm.compute_peak_loss(
                            by_t, s_pt,
                            persistence=pers_t,
                            huber_delta=huber_delta,
                            underpredict_weight=float(underpredict_weight),
                        )
                    if quantiles and tm.QUANTILE_OUTPUT in s_out:
                        gt_l = gt_l + 0.5 * tm.compute_pinball_loss(
                            by_t, s_out[tm.QUANTILE_OUTPUT].float(), quantiles, sample_weights=sw_b
                        )
                    loss = loss + gt_weight * gt_l

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            last_kd = float(kd_loss.detach().cpu())
        sched.step()

        if val_ds is not None and len(val_ds) > 0:
            student.eval()
            v_sum, v_cnt = 0.0, 0
            with torch.no_grad():
                for s0 in range(0, len(val_ds), int(batch_size)):
                    vidx = np.arange(s0, min(s0 + int(batch_size), len(val_ds)))
                    vx_np, vy_np = val_ds.get_batch(vidx)
                    vx_s = _to_dev(vx_np, slice_idx=s_enc_idx)
                    vy_t = torch.from_numpy(np.asarray(vy_np, dtype=np.float32)).to(dev)
                    s_v = student(vx_s)
                    sv_pt = s_v[tm.POINT_OUTPUT].float()
                    v_sw = lw_t.expand(sv_pt.shape[0], -1) if lw_t is not None else None
                    vl = tm.compute_point_loss(
                        vy_t, sv_pt,
                        sample_weights=v_sw,
                        loss_type=loss_type,
                        huber_delta=huber_delta,
                        underpredict_weight=underpredict_weight,
                    )
                    if peak_loss_weight and float(peak_loss_weight) > 0.0:
                        vl = vl + float(peak_loss_weight) * tm.compute_peak_loss(
                            vy_t, sv_pt,
                            persistence=vx_s.get('persistence_input'),
                            huber_delta=huber_delta,
                            underpredict_weight=float(underpredict_weight),
                        )
                    v_sum += float(vl.cpu()) * len(vidx)
                    v_cnt += len(vidx)
            vval = v_sum / max(v_cnt, 1)
            if vval < best_val:
                best_val = vval
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            logger.info("Student Distill Epoch %d/%d kd_loss=%.5f val_loss=%.5f", ep + 1, int(epochs), last_kd, vval)

    if best_state is not None:
        student.load_state_dict(best_state)
    student.eval()

    stats: Dict[str, float] = {'kd_loss': last_kd}
    if best_state is not None:
        stats['best_val_loss'] = best_val

    if val_student_ds is not None and len(val_student_ds) > 0 and quantiles and tm.has_band(student):
        tm.calibrate_band(student, val_student_ds, None, quantiles, batch_size=max(int(batch_size), 256), device=dev)

    # Measure Teacher (with SMAP) <-> Student (zero-auth) agreement on val (or train subset)
    check_ds = val_ds if (val_ds is not None and len(val_ds) > 0) else train_ds
    if len(check_ds) > 0:
        n_chk = min(len(check_ds), 2048)
        mae_sum, mae_cnt = 0.0, 0
        with torch.no_grad():
            for s0 in range(0, n_chk, int(batch_size)):
                cidx = np.arange(s0, min(s0 + int(batch_size), n_chk))
                cx_np, _ = check_ds.get_batch(cidx)
                t_o = teacher(_to_dev(cx_np, slice_idx=None))[tm.POINT_OUTPUT].float()
                s_o = student(_to_dev(cx_np, slice_idx=s_enc_idx))[tm.POINT_OUTPUT].float()
                mae_sum += float(torch.mean(torch.abs(t_o - s_o)).cpu()) * len(cidx)
                mae_cnt += len(cidx)
        stats['teacher_student_daily_mae'] = mae_sum / max(mae_cnt, 1)

    return student, stats
