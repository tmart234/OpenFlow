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
    huber_delta: float = 0.12,
    underpredict_weight: float = 1.05,
    peak_loss_weight: float = 0.06,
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


# ---------------------------------------------------------------------------
# Zero-Copy Indexed Triple-Clock Dataset, bf16 Trainer & Streaming Distiller
# (scales safely to 200+ rivers x 25 years = 1.5M+ windows in < 1 GB host RAM)
# ---------------------------------------------------------------------------

class IndexedTripleClockDataset:
    """
    Zero-copy Triple-Clock view over `windowing.IndexedWindowDataset` + optional
    per-station hourly DataFrames (`hourly_by_site`).

    Materializes only one mini-batch at a time (`get_batch(indices)`), keeping
    host RAM under ~500 MB even on 250-river / 25-year datasets while aligning
    Clock 3 native hourly windows identically to `hourly_windowing.align_hourly_to_daily_anchors`.
    """

    def __init__(
        self,
        daily_ds,
        hourly_by_site: Optional[Dict[str, object]] = None,
        sample_weights: Optional[np.ndarray] = None,
        *,
        encoder_hours: int = 72,
        decoder_hours: int = 96,
        tail_days: int = 10,
        encoder_indices: Optional[List[int]] = None,
    ):
        self.daily_ds = daily_ds
        self.hourly_by_site = hourly_by_site or {}
        self.sample_weights = (
            None if sample_weights is None else np.asarray(sample_weights, dtype=np.float32)
        )
        self.encoder_hours = int(encoder_hours)
        self.decoder_hours = int(decoder_hours)
        self.tail_days = int(tail_days)
        self.encoder_indices = None if encoder_indices is None else [int(i) for i in encoder_indices]

    def __len__(self) -> int:
        return len(self.daily_ds)

    def with_encoder_indices(self, encoder_indices: Optional[List[int]]) -> 'IndexedTripleClockDataset':
        return IndexedTripleClockDataset(
            self.daily_ds,
            self.hourly_by_site,
            self.sample_weights,
            encoder_hours=self.encoder_hours,
            decoder_hours=self.decoder_hours,
            tail_days=self.tail_days,
            encoder_indices=encoder_indices,
        )

    def get_batch(self, indices) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Optional[np.ndarray]]:
        import hourly_windowing as hw
        import pandas as pd

        idxs = np.asarray(indices, dtype=np.int64)
        b = len(idxs)
        daily_in, daily_tgt = self.daily_ds.get_batch(idxs)

        if self.hourly_by_site:
            site_ids = [self.daily_ds.stations[int(self.daily_ds.station_pos[i])].site_id for i in idxs]
            origin_dates = [
                pd.Timestamp(
                    self.daily_ds.stations[int(self.daily_ds.station_pos[i])].dates[
                        int(self.daily_ds.start_rows[i]) + self.daily_ds.encoder_days - 1
                    ]
                )
                for i in idxs
            ]
            h_al = hw.align_hourly_to_daily_anchors(
                site_ids,
                origin_dates,
                self.hourly_by_site,
                encoder_hours=self.encoder_hours,
                decoder_hours=self.decoder_hours,
                tail_days=self.tail_days,
            )
        else:
            n_he = len(hw.HOURLY_ENCODER_FEATURES)
            n_hd = len(hw.HOURLY_DECODER_FEATURES)
            pers_mean = daily_in['persistence_input'].mean(axis=-1, keepdims=True).astype(np.float32)
            h_al = {
                'hourly_encoder_input': np.zeros((b, self.encoder_hours, n_he), dtype=np.float32),
                'hourly_decoder_input': np.zeros((b, self.decoder_hours, n_hd), dtype=np.float32),
                'hourly_persistence_input': pers_mean,
                'hourly_target': np.zeros((b, self.decoder_hours, 1), dtype=np.float32),
                'hourly_mask': np.zeros((b,), dtype=np.float32),
                'tail_diurnal_target': np.zeros((b, self.tail_days, 3), dtype=np.float32),
                'tail_diurnal_mask': np.zeros((b, self.tail_days), dtype=np.float32),
            }

        enc_x = daily_in['encoder_input']
        if self.encoder_indices is not None:
            enc_x = enc_x[..., self.encoder_indices]

        inputs: Dict[str, np.ndarray] = {
            'encoder_input': enc_x,
            'decoder_input': daily_in['decoder_input'],
            'persistence_input': daily_in['persistence_input'],
            'hourly_encoder_input': h_al['hourly_encoder_input'],
            'hourly_decoder_input': h_al['hourly_decoder_input'],
            'hourly_persistence_input': h_al['hourly_persistence_input'],
        }
        if 'static_input' in daily_in:
            inputs['static_input'] = daily_in['static_input']
        if 'seasonal_input' in daily_in:
            inputs['seasonal_input'] = daily_in['seasonal_input']

        targets: Dict[str, np.ndarray] = {
            'daily_target': daily_tgt,
            'hourly_target': h_al['hourly_target'],
            'hourly_mask': h_al['hourly_mask'],
            'tail_diurnal_target': h_al['tail_diurnal_target'],
            'tail_diurnal_mask': h_al['tail_diurnal_mask'],
        }
        sw = None if self.sample_weights is None else self.sample_weights[idxs]
        return inputs, targets, sw


def _make_tc_dataloader(tc_ds: IndexedTripleClockDataset, batch_size: int, shuffle: bool, seed: int, dev: torch.device):
    import os as _os
    from torch.utils.data import DataLoader, Dataset

    class _BatchDS(Dataset):
        def __init__(self, ds):
            self.ds = ds
        def __len__(self):
            return len(self.ds)
        def __getitem__(self, i):
            return self.__getitems__([int(i)])
        def __getitems__(self, indices):
            return self.ds.get_batch(np.asarray(indices, dtype=np.int64))

    nw = min(3, max(2, (_os.cpu_count() or 4) // 2)) if (dev.type == 'cuda' and len(tc_ds) >= 4096) else 0
    extra = {'persistent_workers': True, 'prefetch_factor': 2} if nw > 0 else {}
    g = torch.Generator()
    g.manual_seed(int(seed))
    return DataLoader(
        _BatchDS(tc_ds),
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        collate_fn=lambda b: b,
        num_workers=nw,
        generator=g if shuffle else None,
        **extra,
    )


def _dict_to_dev(d: Dict[str, np.ndarray], dev: torch.device, encoder_indices: Optional[List[int]] = None) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in d.items():
        arr = np.asarray(v, dtype=np.float32)
        if k == 'encoder_input' and encoder_indices is not None:
            arr = arr[..., encoder_indices]
        out[k] = torch.from_numpy(arr).to(dev)
    return out


def predict_triple_clock_indexed(
    net: nn.Module,
    tc_ds: IndexedTripleClockDataset,
    *,
    batch_size: int = 256,
    device: str = 'cpu',
    bf16: bool = False,
    keys: Optional[Tuple[str, ...]] = None,
) -> Dict[str, np.ndarray]:
    """Batched zero-copy CPU/GPU inference on `IndexedTripleClockDataset`."""
    dev = torch.device(device)
    use_amp = bool(bf16 and dev.type == 'cuda')
    net = net.to(dev)
    net.eval()
    parts: Dict[str, List[np.ndarray]] = {}
    n = len(tc_ds)
    with torch.no_grad():
        for s0 in range(0, n, int(batch_size)):
            idxs = np.arange(s0, min(s0 + int(batch_size), n), dtype=np.int64)
            bx_np, _, _ = tc_ds.get_batch(idxs)
            bx = _dict_to_dev(bx_np, dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                out = net(bx)
            for k, t in out.items():
                if keys is not None and k not in keys:
                    continue
                parts.setdefault(k, []).append(t.float().detach().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in parts.items()}


def fit_triple_clock_member_indexed(
    train_ds: IndexedTripleClockDataset,
    model_kwargs: dict,
    *,
    val_ds: Optional[IndexedTripleClockDataset] = None,
    epochs: int = 15,
    patience: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
    device: str = 'cpu',
    bf16: bool = False,
    huber_delta: float = 0.12,
    underpredict_weight: float = 1.05,
    peak_loss_weight: float = 0.06,
    member_label: str = '1/1',
) -> Tuple[tcm.TripleClockHydroModel, Dict[str, float]]:
    """Zero-copy `bf16` + peak-preserving trainer for one `TripleClockHydroModel` member."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    use_amp = bool(bf16 and dev.type == 'cuda')
    net = tcm.TripleClockHydroModel(**model_kwargs).to(dev)
    criterion = tcm.TripleClockLoss(
        quantiles=model_kwargs.get('quantiles'),
        huber_delta=huber_delta,
        underpredict_weight=underpredict_weight,
        peak_loss_weight=peak_loss_weight,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(int(epochs), 1), eta_min=min(float(lr) * 0.05, 5e-5),
    )

    tr_dl = _make_tc_dataloader(train_ds, batch_size, shuffle=True, seed=seed, dev=dev)
    va_dl = (_make_tc_dataloader(val_ds, max(batch_size, 256), shuffle=False, seed=seed, dev=dev)
             if (val_ds is not None and len(val_ds) > 0) else None)

    best_val = float('inf')
    best_state = None
    wait = 0
    last_metrics: Dict[str, float] = {}

    for ep in range(int(epochs)):
        net.train()
        tr_sum, tr_cnt = 0.0, 0
        for bx_np, by_np, sw_np in tr_dl:
            bx = _dict_to_dev(bx_np, dev)
            by = _dict_to_dev(by_np, dev)
            sw = torch.from_numpy(sw_np).to(dev) if sw_np is not None else None
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                out = net(bx)
                loss, m = criterion(out, by, sample_weight=sw, persistence=bx.get('persistence_input'))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            bsz = int(bx['encoder_input'].size(0))
            tr_sum += float(loss.detach().cpu()) * bsz
            tr_cnt += bsz
            last_metrics = m
        sched.step()
        tr_loss = tr_sum / max(tr_cnt, 1)
        last_metrics['train_loss'] = tr_loss

        if va_dl is not None:
            net.eval()
            va_sum, va_cnt = 0.0, 0
            with torch.no_grad():
                for vx_np, vy_np, vsw_np in va_dl:
                    vx = _dict_to_dev(vx_np, dev)
                    vy = _dict_to_dev(vy_np, dev)
                    vsw = torch.from_numpy(vsw_np).to(dev) if vsw_np is not None else None
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                        vout = net(vx)
                        vl, _ = criterion(vout, vy, sample_weight=vsw, persistence=vx.get('persistence_input'))
                    bsz = int(vx['encoder_input'].size(0))
                    va_sum += float(vl.detach().cpu()) * bsz
                    va_cnt += bsz
            vval = va_sum / max(va_cnt, 1)
            last_metrics['val_loss'] = vval
            logger.info("Training member %s — Epoch %d/%d train_loss=%.5f val_loss=%.5f",
                        member_label, ep + 1, int(epochs), tr_loss, vval)
            if vval < best_val - 1e-5:
                best_val = vval
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if patience and wait >= int(patience):
                    logger.info("Early stopping member %s at epoch %d (best val_loss=%.5f)",
                                member_label, ep + 1, best_val)
                    break
        else:
            logger.info("Training member %s — Epoch %d/%d train_loss=%.5f",
                        member_label, ep + 1, int(epochs), tr_loss)

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, last_metrics


def calibrate_student_bands_indexed(
    student: tcm.TripleClockHydroModel,
    val_ds: IndexedTripleClockDataset,
    *,
    alpha: float = 0.10,
    batch_size: int = 256,
    device: str = 'cpu',
    bf16: bool = False,
) -> Dict[str, float]:
    """Batched split-conformal calibration for `daily_band` and `hourly_band` (zero OOM)."""
    if not student.has_band or len(val_ds) == 0:
        return {}
    dev = torch.device(device)
    use_amp = bool(bf16 and dev.type == 'cuda')
    student = student.to(dev)
    student.eval()

    d_scores: List[np.ndarray] = []
    h_scores: List[np.ndarray] = []
    with torch.no_grad():
        for s0 in range(0, len(val_ds), int(batch_size)):
            idxs = np.arange(s0, min(s0 + int(batch_size), len(val_ds)), dtype=np.int64)
            vx_np, vy_np, _ = val_ds.get_batch(idxs)
            vx = _dict_to_dev(vx_np, dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                out = student(vx)
            if 'daily_quantiles' in out:
                dq = out['daily_quantiles'].float().cpu().numpy()
                dy = np.asarray(vy_np['daily_target'], dtype=np.float32)
                lo, med, hi = dq[..., 0], dq[..., dq.shape[-1] // 2], dq[..., -1]
                sc = np.maximum((med - dy) / np.maximum(med - lo, 1e-4),
                                (dy - med) / np.maximum(hi - med, 1e-4)).max(axis=-1)
                d_scores.append(sc)
            hm = np.asarray(vy_np['hourly_mask'], dtype=np.float32) > 0.5
            if 'hourly_quantiles' in out and hm.any():
                hq = out['hourly_quantiles'].float().cpu().numpy()[hm]
                hy = np.asarray(vy_np['hourly_target'], dtype=np.float32)[hm]
                lo, med, hi = hq[..., 0], hq[..., hq.shape[-1] // 2], hq[..., -1]
                sc = np.maximum((med - hy) / np.maximum(med - lo, 1e-4),
                                (hy - med) / np.maximum(hi - med, 1e-4)).max(axis=-1)
                h_scores.append(sc)

    stats: Dict[str, float] = {}
    q_level = float(np.clip(1.0 - alpha, 0.5, 0.995))
    if d_scores:
        all_d = np.concatenate(d_scores, axis=0)
        finite_q = min(q_level * (1.0 + 1.0 / max(len(all_d), 1)), 1.0)
        scales = np.clip(np.quantile(all_d, finite_q, axis=0), 0.25, 5.0).astype(np.float32)
        with torch.no_grad():
            student.daily_band.gap_scale.copy_(
                torch.from_numpy(scales).to(student.daily_band.gap_scale.device).view(1, -1, 1, 1)
            )
        stats['daily_conformal_scale_mean'] = float(np.mean(scales))
    if h_scores:
        all_h = np.concatenate(h_scores, axis=0)
        finite_q = min(q_level * (1.0 + 1.0 / max(len(all_h), 1)), 1.0)
        scales_h = np.clip(np.quantile(all_h, finite_q, axis=0), 0.25, 5.0).astype(np.float32)
        with torch.no_grad():
            student.hourly_band.gap_scale.copy_(
                torch.from_numpy(scales_h).to(student.hourly_band.gap_scale.device).view(1, -1, 1, 1)
            )
        stats['hourly_conformal_scale_mean'] = float(np.mean(scales_h))
    return stats


def distill_triple_clock_indexed(
    teacher: nn.Module,
    train_ds: IndexedTripleClockDataset,
    *,
    val_ds: Optional[IndexedTripleClockDataset] = None,
    student: Optional[tcm.TripleClockHydroModel] = None,
    student_encoder_indices: Optional[List[int]] = None,
    student_lstm_units: int = 128,
    student_seasonal_units: int = 32,
    student_hourly_units: int = 64,
    alpha_gt: float = 0.30,
    huber_delta: float = 0.12,
    underpredict_weight: float = 1.05,
    peak_loss_weight: float = 0.06,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 101,
    device: str = 'cpu',
    bf16: bool = False,
) -> Tuple[tcm.TripleClockHydroModel, Dict[str, float]]:
    """
    Zero-copy streaming Asymmetric Knowledge Distillation for Triple-Clock:
    Teacher sees full privileged features (SMAP + SNODAS + GRACE-FO + MRMS) +
    4-Expert Soft Hydro-MoE; Student sees ONLY zero-auth features (`student_encoder_indices`)
    in a single fast rolled LSTM graph (~1.5–2.5 MB CoreML 8+ FP16).
    """
    import torch_model as tm

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    use_amp = bool(bf16 and dev.type == 'cuda')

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

    gt_crit = tcm.TripleClockLoss(
        quantiles=student.quantiles,
        huber_delta=huber_delta,
        underpredict_weight=underpredict_weight,
        peak_loss_weight=peak_loss_weight,
    )
    opt = torch.optim.AdamW(student.parameters(), lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(int(epochs), 1), eta_min=min(float(lr) * 0.1, 1e-4),
    )

    tr_dl = _make_tc_dataloader(train_ds, batch_size, shuffle=True, seed=seed, dev=dev)
    val_student_ds = val_ds.with_encoder_indices(s_enc_idx) if (val_ds is not None and len(val_ds) > 0) else None
    va_dl = (_make_tc_dataloader(val_student_ds, max(batch_size, 256), shuffle=False, seed=seed, dev=dev)
             if val_student_ds is not None else None)

    kd_weight = float(np.clip(1.0 - alpha_gt, 0.0, 1.0))
    gt_weight = float(np.clip(alpha_gt, 0.0, 1.0))
    best_val = float('inf')
    best_state = None
    last_kd = 0.0

    for ep in range(int(epochs)):
        student.train()
        for bx_np, by_np, sw_np in tr_dl:
            bx_t = _dict_to_dev(bx_np, dev, encoder_indices=None)
            bx_s = _dict_to_dev(bx_np, dev, encoder_indices=s_enc_idx)
            by_t = _dict_to_dev(by_np, dev)
            sw = torch.from_numpy(sw_np).to(dev) if sw_np is not None else None

            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                t_out = teacher(bx_t)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                s_out = student(bx_s)
                s_d = s_out['daily_flow'].float()
                t_d = t_out['daily_flow'].float()
                sw_2d = sw if (sw is not None and sw.ndim == 2) else None
                kd_loss = tm.compute_point_loss(
                    t_d, s_d, sample_weights=sw_2d,
                    loss_type='huber', huber_delta=huber_delta,
                    underpredict_weight=underpredict_weight,
                )
                if peak_loss_weight > 0.0:
                    kd_loss = kd_loss + float(peak_loss_weight) * tm.compute_peak_loss(
                        t_d, s_d, persistence=bx_s.get('persistence_input'),
                        huber_delta=huber_delta, underpredict_weight=underpredict_weight,
                    )
                if 'daily_quantiles' in s_out and 'daily_quantiles' in t_out:
                    kd_loss = kd_loss + 0.5 * F.huber_loss(
                        s_out['daily_quantiles'].float(), t_out['daily_quantiles'].float(), delta=float(huber_delta)
                    )
                if 'hourly_flow' in s_out and 'hourly_flow' in t_out:
                    kd_loss = kd_loss + F.huber_loss(
                        s_out['hourly_flow'].float(), t_out['hourly_flow'].float(), delta=float(huber_delta)
                    )
                if 'hourly_quantiles' in s_out and 'hourly_quantiles' in t_out:
                    kd_loss = kd_loss + 0.5 * F.huber_loss(
                        s_out['hourly_quantiles'].float(), t_out['hourly_quantiles'].float(), delta=float(huber_delta)
                    )
                if 'tail_diurnal' in s_out and 'tail_diurnal' in t_out:
                    kd_loss = kd_loss + 0.2 * F.huber_loss(
                        s_out['tail_diurnal'].float(), t_out['tail_diurnal'].float(), delta=float(huber_delta)
                    )
                loss = kd_weight * kd_loss
                if gt_weight > 0.0:
                    gt_l, _ = gt_crit(s_out, by_t, sample_weight=sw, persistence=bx_s.get('persistence_input'))
                    loss = loss + gt_weight * gt_l

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            last_kd = float(kd_loss.detach().cpu())
        sched.step()

        if va_dl is not None:
            student.eval()
            va_sum, va_cnt = 0.0, 0
            with torch.no_grad():
                for vx_np, vy_np, vsw_np in va_dl:
                    vx = _dict_to_dev(vx_np, dev)
                    vy = _dict_to_dev(vy_np, dev)
                    vsw = torch.from_numpy(vsw_np).to(dev) if vsw_np is not None else None
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                        vl, _ = gt_crit(student(vx), vy, sample_weight=vsw, persistence=vx.get('persistence_input'))
                    bsz = int(vx['encoder_input'].size(0))
                    va_sum += float(vl.detach().cpu()) * bsz
                    va_cnt += bsz
            vval = va_sum / max(va_cnt, 1)
            logger.info("Student Distill Epoch %d/%d kd_loss=%.5f val_loss=%.5f", ep + 1, int(epochs), last_kd, vval)
            if vval < best_val:
                best_val = vval
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    if best_state is not None:
        student.load_state_dict(best_state)
    student.eval()

    stats: Dict[str, float] = {'kd_loss': last_kd}
    if best_state is not None:
        stats['best_val_loss'] = best_val
    if val_student_ds is not None:
        stats.update(calibrate_student_bands_indexed(
            student, val_student_ds, batch_size=max(batch_size, 256), device=device, bf16=bf16,
        ))

    check_ds = val_ds if (val_ds is not None and len(val_ds) > 0) else train_ds
    if len(check_ds) > 0:
        n_chk = min(len(check_ds), 2048)
        d_mae, h_mae, cnt = 0.0, 0.0, 0
        with torch.no_grad():
            for s0 in range(0, n_chk, int(batch_size)):
                idxs = np.arange(s0, min(s0 + int(batch_size), n_chk), dtype=np.int64)
                cx_np, _, _ = check_ds.get_batch(idxs)
                t_o = teacher(_dict_to_dev(cx_np, dev, encoder_indices=None))
                s_o = student(_dict_to_dev(cx_np, dev, encoder_indices=s_enc_idx))
                d_mae += float(torch.mean(torch.abs(t_o['daily_flow'].float() - s_o['daily_flow'].float())).cpu()) * len(idxs)
                h_mae += float(torch.mean(torch.abs(t_o['hourly_flow'].float() - s_o['hourly_flow'].float())).cpu()) * len(idxs)
                cnt += len(idxs)
        stats['teacher_student_daily_mae'] = d_mae / max(cnt, 1)
        stats['teacher_student_hourly_mae'] = h_mae / max(cnt, 1)
    return student, stats
