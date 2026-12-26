"""
Level-2 Learned Regime- & Lead-Aware Meta-Stacker + Split-Conformal Calibrator (Phase D).

Replaces `fusion.py`'s hand-tuned exponential weights (`tau_hours = 18..48`)
with a tiny (< 30 KB), 100% CoreML/ONNX-exportable learned meta-combiner that
fuses all available Level-1 specialists in log1p-flow space:
  - `L1A`: Neural Hydro-MoE / Triple-Clock (`q_neural`)
  - `L1B`: Kinematic Hourly Router (`q_routing`)
  - `L1C`: Tabular GBDT Specialist (`q_gbdt`)
  - `L1D`: External Hydrological Prior (RFC/NWM in USA, GloFAS v4 globally)

Key guarantees:
  1. **Graceful Specialist Dropout (Zero Retraining Globally):** Unavailable
     specialists (`l1_mask == 0`, e.g. no upstream router on headwaters or no
     NWM outside the US) are masked with `-1e4` before softmax so the remaining
     active specialists receive exact convex weights summing to `1.0`.
  2. **Disagreement-Aware Split-Conformal Intervals:** Empirical 90% coverage
     (`q05`, `q50`, `q95`) calibrated on held-out out-of-fold residuals,
     naturally widening whenever Level-1 specialists disagree.
  3. **Ultra-Compact Mobile Footprint:** < 30 KB weights, < 0.5 ms on CPU / ANE.
"""

import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

SPECIALIST_NAMES = ('neural', 'routing', 'gbdt', 'prior')
NUM_SPECIALISTS = len(SPECIALIST_NAMES)
CONTEXT_DIM = 5   # [lead_norm, neural_width, l1_disagreement, dor_norm, upstream_known]


class MetaStackerNet(nn.Module):
    """
    Masked Convex-Weight + Small Residual Bias Meta-Stacker.

    Inputs:
      - `l1_preds`: `(B, T, 4)` log1p-flow predictions `[neural, routing, gbdt, prior]`
      - `l1_mask`:  `(B, T, 4)` binary availability mask in `{0.0, 1.0}`
      - `context`:  `(B, T, 5)` `[lead_norm, neural_width, l1_disagreement, dor_norm, upstream_known]`

    Outputs:
      - `fused_pred`:    `(B, T)` fused log1p-flow median
      - `fused_weights`: `(B, T, 4)` convex blending weights (exact 0 where `l1_mask == 0`)
      - `fused_quantiles`: `(B, T, 3)` calibrated `(q05, q50, q95)` in log1p-flow space
    """

    def __init__(
        self,
        num_specialists: int = NUM_SPECIALISTS,
        context_dim: int = CONTEXT_DIM,
        hidden_dim: int = 32,
        max_bias_corr: float = 0.20,
        max_steps: int = 14,
    ):
        super().__init__()
        self.num_specialists = int(num_specialists)
        self.context_dim = int(context_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_bias_corr = float(max_bias_corr)
        self.max_steps = int(max_steps)

        in_dim = self.num_specialists * 2 + self.context_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.weight_head = nn.Linear(hidden_dim, self.num_specialists)
        self.bias_head = nn.Linear(hidden_dim, 1)
        # Learnable conformal interval scale parameters (set by calibrate_conformal)
        self.register_buffer('q_lo_scale', torch.full((1, max_steps), 0.15, dtype=torch.float32))
        self.register_buffer('q_hi_scale', torch.full((1, max_steps), 0.15, dtype=torch.float32))
        self.register_buffer('disagree_mult', torch.tensor(1.0, dtype=torch.float32))

    def forward(
        self,
        l1_preds: torch.Tensor,
        l1_mask: torch.Tensor,
        context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = (l1_mask > 0.5).to(l1_preds.dtype)
        # Center predictions relative to masked mean so MLP features are scale-invariant
        m_sum = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_pred = (l1_preds * mask).sum(dim=-1, keepdim=True) / m_sum
        rel_preds = (l1_preds - mean_pred) * mask

        h = self.mlp(torch.cat([rel_preds, mask, context], dim=-1))
        raw_logits = self.weight_head(h)
        # Strictly zero out unavailable specialists prior to softmax
        masked_logits = raw_logits + (1.0 - mask) * (-1e4)
        weights = F.softmax(masked_logits, dim=-1) * mask
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        blended = (l1_preds * weights).sum(dim=-1)
        bias_corr = torch.tanh(self.bias_head(h).squeeze(-1)) * self.max_bias_corr
        fused = blended + bias_corr

        # Disagreement + base conformal band in log1p-flow space
        t_steps = int(fused.shape[1])
        if t_steps == self.max_steps:
            lo_base = self.q_lo_scale
            hi_base = self.q_hi_scale
        elif t_steps < self.max_steps:
            lo_base = self.q_lo_scale[:, :t_steps]
            hi_base = self.q_hi_scale[:, :t_steps]
        else:
            lo_base = F.interpolate(
                self.q_lo_scale.unsqueeze(1), size=t_steps, mode='linear', align_corners=True
            ).squeeze(1)
            hi_base = F.interpolate(
                self.q_hi_scale.unsqueeze(1), size=t_steps, mode='linear', align_corners=True
            ).squeeze(1)
        neural_w = torch.clamp(context[:, :, 1], min=0.0)
        disagree = torch.clamp(context[:, :, 2], min=0.0)
        spread_lo = torch.sqrt(lo_base * lo_base + 0.25 * neural_w * neural_w + (self.disagree_mult * disagree) ** 2 + 1e-8)
        spread_hi = torch.sqrt(hi_base * hi_base + 0.25 * neural_w * neural_w + (self.disagree_mult * disagree) ** 2 + 1e-8)
        quantiles = torch.stack([fused - spread_lo, fused, fused + spread_hi], dim=-1)
        return fused, weights, quantiles


def build_meta_context(
    l1_preds: np.ndarray,
    l1_mask: np.ndarray,
    *,
    neural_width: Optional[np.ndarray] = None,
    dor: Optional[np.ndarray] = None,
    upstream_known: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Assemble `(N, T, 5)` meta-stacker context tensor:
      `[lead_norm, neural_width, l1_disagreement, dor_norm, upstream_known]`.
    """
    preds = np.asarray(l1_preds, dtype='float32')
    mask = (np.asarray(l1_mask, dtype='float32') > 0.5).astype('float32')
    n, t, _ = preds.shape

    lead_norm = np.broadcast_to((np.arange(1, t + 1, dtype='float32') / float(max(t, 1)))[None, :], (n, t))
    nw = np.zeros((n, t), dtype='float32') if neural_width is None else np.asarray(neural_width, dtype='float32')
    if nw.ndim == 1:
        nw = np.broadcast_to(nw[:, None], (n, t))

    m_sum = np.maximum(mask.sum(axis=-1, keepdims=True), 1.0)
    mean_p = (preds * mask).sum(axis=-1, keepdims=True) / m_sum
    var_p = (((preds - mean_p) ** 2) * mask).sum(axis=-1) / np.maximum(mask.sum(axis=-1), 1.0)
    disagree = np.sqrt(np.maximum(var_p, 0.0)).astype('float32')

    if dor is None:
        dor_n = np.zeros((n, t), dtype='float32')
    else:
        d_arr = np.asarray(dor, dtype='float32')
        d_norm = np.clip(d_arr / 100.0, 0.0, 2.0)
        dor_n = np.broadcast_to(d_norm[:, None], (n, t)) if d_norm.ndim == 1 else d_norm

    if upstream_known is None:
        up_k = mask[:, :, 1]  # fallback: routing availability implies upstream known
    else:
        u_arr = np.asarray(upstream_known, dtype='float32')
        up_k = np.broadcast_to(u_arr[:, None], (n, t)) if u_arr.ndim == 1 else u_arr

    return np.stack([lead_norm, nw, disagree, dor_n, up_k], axis=-1).astype('float32')


def fit_meta_stacker(
    l1_preds: np.ndarray,
    l1_mask: np.ndarray,
    y_true: np.ndarray,
    context: Optional[np.ndarray] = None,
    *,
    val_fraction: float = 0.25,
    epochs: int = 80,
    lr: float = 3e-3,
    hidden_dim: int = 32,
    alpha: float = 0.10,
    seed: int = 42,
) -> Tuple[MetaStackerNet, Dict[str, float]]:
    """
    Train `MetaStackerNet` on out-of-fold Level-1 predictions and calibrate
    asymmetric split-conformal 90% coverage (`1 - alpha`) on a chronological
    held-out calibration split.
    """
    torch.manual_seed(int(seed))
    preds = np.asarray(l1_preds, dtype='float32')
    mask = (np.asarray(l1_mask, dtype='float32') > 0.5).astype('float32')
    y = np.asarray(y_true, dtype='float32')
    if y.ndim == 3:
        y = y.mean(axis=-1)
    ctx = build_meta_context(preds, mask) if context is None else np.asarray(context, dtype='float32')

    n, t, s = preds.shape
    split = max(int(round(n * (1.0 - val_fraction))), 1)
    split = min(split, n - 1) if n >= 2 else n

    tr_p, tr_m, tr_c, tr_y = (
        torch.from_numpy(preds[:split]),
        torch.from_numpy(mask[:split]),
        torch.from_numpy(ctx[:split]),
        torch.from_numpy(y[:split]),
    )
    cal_p, cal_m, cal_c, cal_y = (
        torch.from_numpy(preds[split:] if split < n else preds),
        torch.from_numpy(mask[split:] if split < n else mask),
        torch.from_numpy(ctx[split:] if split < n else ctx),
        torch.from_numpy(y[split:] if split < n else y),
    )

    net = MetaStackerNet(num_specialists=s, context_dim=ctx.shape[-1], hidden_dim=hidden_dim, max_steps=t)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)

    net.train()
    for _ in range(int(epochs)):
        opt.zero_grad(set_to_none=True)
        fused, _, _ = net(tr_p, tr_m, tr_c)
        loss = F.huber_loss(fused, tr_y, delta=0.25)
        loss.backward()
        opt.step()

    # Split-conformal calibration on held-out residuals
    net.eval()
    with torch.no_grad():
        cal_fused, cal_w, _ = net(cal_p, cal_m, cal_c)
        resid = (cal_y - cal_fused).cpu().numpy()   # (N_cal, T)
        lo_res = np.maximum(-resid, 0.0)
        hi_res = np.maximum(resid, 0.0)
        q_level = float(np.clip(1.0 - alpha / 2.0, 0.5, 0.995))
        n_cal = max(len(resid), 1)
        finite_q = min(q_level * (1.0 + 1.0 / n_cal), 1.0)
        q_lo = np.quantile(lo_res, finite_q, axis=0).astype('float32')
        q_hi = np.quantile(hi_res, finite_q, axis=0).astype('float32')
        net.q_lo_scale.copy_(torch.from_numpy(np.maximum(q_lo, 0.02))[None, :])
        net.q_hi_scale.copy_(torch.from_numpy(np.maximum(q_hi, 0.02))[None, :])

        _, _, cal_q = net(cal_p, cal_m, cal_c)
        cal_q_np = cal_q.cpu().numpy()
        cal_y_np = cal_y.cpu().numpy()
        cov = float(np.mean((cal_y_np >= cal_q_np[:, :, 0]) & (cal_y_np <= cal_q_np[:, :, 2])))
        mae = float(np.mean(np.abs(cal_y_np - cal_q_np[:, :, 1])))

    return net, {'cal_mae': mae, 'cal_coverage': cov}


def _predict_meta_onnx(
    runner,
    preds: np.ndarray,
    mask: np.ndarray,
    ctx: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Run ONNX Runtime inference on an exported `OpenFlowMeta.onnx` runner.

    Handles both exact `T == T_onnx` (single call) and arbitrary horizons (e.g.
    `T = 168` hourly steps evaluated against a `T_onnx = 14` daily-calibrated
    ONNX graph) by grouping steps into their matching lead bins, running one
    vectorized ONNX batch call, and scattering results back to every step.
    """
    n, t_in, n_spec = preds.shape
    ctx_dim = ctx.shape[-1]
    t_onnx = None
    sess = getattr(runner, 'session', None)
    if sess is not None:
        shape0 = sess.get_inputs()[0].shape
        if len(shape0) >= 2 and isinstance(shape0[1], int) and shape0[1] > 0:
            t_onnx = int(shape0[1])

    if t_onnx is None or t_in == t_onnx:
        out = runner.predict({'l1_preds': preds, 'l1_mask': mask, 'context': ctx})
        return {
            'fused_pred': np.asarray(out['fused_pred'], dtype='float32'),
            'fused_weights': np.asarray(out['fused_weights'], dtype='float32'),
            'fused_quantiles': np.asarray(out['fused_quantiles'], dtype='float32'),
        }

    # Map each step h in 0..t_in-1 to its matching lead-day slot in 0..t_onnx-1.
    if t_in > t_onnx:
        step_size = 24 if t_in >= 24 else max(t_in // t_onnx, 1)
        bins = [min(h // step_size, t_onnx - 1) for h in range(t_in)]
    else:
        bins = [min(int(round(h * (t_onnx - 1) / max(t_in - 1, 1))), t_onnx - 1) for h in range(t_in)]

    by_bin = [[] for _ in range(t_onnx)]
    for h, b in enumerate(bins):
        by_bin[b].append(h)
    max_per_bin = max(len(v) for v in by_bin)

    pack_p = np.zeros((n * max_per_bin, t_onnx, n_spec), dtype='float32')
    pack_m = np.ones((n * max_per_bin, t_onnx, n_spec), dtype='float32')
    pack_c = np.zeros((n * max_per_bin, t_onnx, ctx_dim), dtype='float32')

    for b in range(t_onnx):
        idxs = by_bin[b]
        if not idxs:
            # Unused lead bin: copy last valid hour so ONNX stays finite
            fallback_h = t_in - 1
            for m_i in range(max_per_bin):
                pack_p[m_i * n:(m_i + 1) * n, b, :] = preds[:, fallback_h, :]
                pack_m[m_i * n:(m_i + 1) * n, b, :] = mask[:, fallback_h, :]
                pack_c[m_i * n:(m_i + 1) * n, b, :] = ctx[:, fallback_h, :]
            continue
        for m_i in range(max_per_bin):
            h = idxs[m_i] if m_i < len(idxs) else idxs[-1]
            pack_p[m_i * n:(m_i + 1) * n, b, :] = preds[:, h, :]
            pack_m[m_i * n:(m_i + 1) * n, b, :] = mask[:, h, :]
            pack_c[m_i * n:(m_i + 1) * n, b, :] = ctx[:, h, :]

    out = runner.predict({'l1_preds': pack_p, 'l1_mask': pack_m, 'context': pack_c})
    op = np.asarray(out['fused_pred'], dtype='float32')
    ow = np.asarray(out['fused_weights'], dtype='float32')
    oq = np.asarray(out['fused_quantiles'], dtype='float32')

    fused_pred = np.empty((n, t_in), dtype='float32')
    fused_weights = np.empty((n, t_in, n_spec), dtype='float32')
    fused_quantiles = np.empty((n, t_in, oq.shape[-1]), dtype='float32')
    for b, idxs in enumerate(by_bin):
        for m_i, h in enumerate(idxs):
            fused_pred[:, h] = op[m_i * n:(m_i + 1) * n, b]
            fused_weights[:, h, :] = ow[m_i * n:(m_i + 1) * n, b, :]
            fused_quantiles[:, h, :] = oq[m_i * n:(m_i + 1) * n, b, :]
    return {
        'fused_pred': fused_pred,
        'fused_weights': fused_weights,
        'fused_quantiles': fused_quantiles,
    }


def predict_meta_stacker(
    net,
    l1_preds: np.ndarray,
    l1_mask: np.ndarray,
    context: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Run CPU inference on a PyTorch `MetaStackerNet` or ONNX `OpenFlowMeta` runner."""
    preds = np.asarray(l1_preds, dtype='float32')
    mask = (np.asarray(l1_mask, dtype='float32') > 0.5).astype('float32')
    ctx = build_meta_context(preds, mask) if context is None else np.asarray(context, dtype='float32')
    if hasattr(net, 'predict') and not isinstance(net, nn.Module):
        return _predict_meta_onnx(net, preds, mask, ctx)
    net.eval()
    with torch.no_grad():
        fused, weights, quantiles = net(
            torch.from_numpy(preds),
            torch.from_numpy(mask),
            torch.from_numpy(ctx),
        )
    return {
        'fused_pred': fused.cpu().numpy(),
        'fused_weights': weights.cpu().numpy(),
        'fused_quantiles': quantiles.cpu().numpy(),
    }


def save_meta_stacker(net: MetaStackerNet, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({
        'config': {
            'num_specialists': net.num_specialists,
            'context_dim': net.context_dim,
            'hidden_dim': net.hidden_dim,
            'max_bias_corr': net.max_bias_corr,
            'max_steps': net.max_steps,
        },
        'state_dict': net.state_dict(),
    }, path)


def load_meta_stacker(path: str, map_location: str = 'cpu') -> MetaStackerNet:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    net = MetaStackerNet(**payload['config'])
    net.load_state_dict(payload['state_dict'])
    net.eval()
    return net
