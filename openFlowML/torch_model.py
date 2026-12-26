"""
PyTorch 2.x Seq2Seq Residual Encoder-Decoder for OpenFlow (Phase B).

Designed for NVIDIA RTX 6000 Ada 48 GB (CUDA 12.x, bf16 AMP, torch.compile)
and clean zero-unroll export to:
  - CoreML 8+ MLProgram (iOS 18+, native rolled `mil.lstm` ops, FP16)
  - ONNX + ONNX Runtime (modern CPU inference without TensorFlow or PyTorch)

Preserves 100% input/output tensor contract compatibility with the legacy
Keras model (`model.py`), `ml_inference.py`, `evaluate.py`, and mobile apps:
  Inputs:
    encoder_input     (B, encoder_days, encoder_features)    float32
    decoder_input     (B, decoder_days, decoder_features)    float32
    persistence_input (B, target_features)                   float32
    station_input     (B,)                                   int32 / int64
    basin_input       (B,)                                   int32 / int64
    static_input      (B, static_features)        [optional] float32
    seasonal_input    (B, seas_steps, seas_feats) [optional] float32
  Outputs:
    persistence_plus_delta (B, decoder_days, target_features)
    flow_quantiles         (B, decoder_days, target_features, Q) [if quantiles]
"""

import logging
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import training_utils

logger = logging.getLogger(__name__)

POINT_OUTPUT = 'persistence_plus_delta'
QUANTILE_OUTPUT = 'flow_quantiles'
DEFAULT_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def _init_lstm_forget_bias(lstm: nn.LSTM, forget_gate_bias: float) -> None:
    """
    Initialize LSTM weights with Xavier-uniform (matching Keras glorot_uniform)
    and Jozefowicz et al. (2015) forget-gate bias `+forget_gate_bias`.
    PyTorch LSTM gate order is [input, forget, cell, output], each of length `units`.
    """
    units = lstm.hidden_size
    for name, param in lstm.named_parameters():
        if 'weight_ih' in name:
            nn.init.xavier_uniform_(param)
        elif 'weight_hh' in name:
            nn.init.orthogonal_(param)
        elif 'bias_ih' in name:
            nn.init.zeros_(param)
            if forget_gate_bias and float(forget_gate_bias) > 0.0:
                with torch.no_grad():
                    param[units:2 * units].fill_(float(forget_gate_bias))
            else:
                # Match Keras default unit_forget_bias=True (+1.0)
                with torch.no_grad():
                    param[units:2 * units].fill_(1.0)
        elif 'bias_hh' in name:
            nn.init.zeros_(param)


class StationDropout(nn.Module):
    """Randomly zero integer station or basin IDs to index 0 ('unseen') during training."""

    def __init__(self, rate: float = 0.1):
        super().__init__()
        if not 0.0 <= rate < 1.0:
            raise ValueError(f"rate must be in [0, 1), got {rate}")
        self.rate = float(rate)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if not self.training or self.rate == 0.0:
            return idx
        keep = (torch.rand(idx.shape, device=idx.device) > self.rate).to(idx.dtype)
        return idx * keep


class StaticAttributesEncoder(nn.Module):
    """
    Compact 2-layer tanh MLP over static catchment attributes with training-time
    Gaussian feature noise & dropout so small-N fine-tuning cannot memorize
    station identities and defeat StationDropout / BasinDropout.
    """

    def __init__(self, static_features: int, static_units: int = 32,
                 out_dim: int = 16, static_dropout: float = 0.10,
                 static_noise_std: float = 0.05):
        super().__init__()
        self.static_dropout = float(static_dropout)
        self.static_noise_std = float(static_noise_std)
        self.fc1 = nn.Linear(int(static_features), int(static_units))
        self.fc2 = nn.Linear(int(static_units), int(out_dim))
        self.drop = nn.Dropout(self.static_dropout) if self.static_dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            if self.static_noise_std > 0.0:
                x = x + torch.randn_like(x) * self.static_noise_std
            x = self.drop(x)
        h = torch.tanh(self.fc1(x))
        return torch.tanh(self.fc2(h))


class QuantileBand(nn.Module):
    """
    Non-crossing forecast quantiles around the stop-gradiented point forecast.

    Uses only elementwise operations (`relu`, `clamp`, `add`, `mul`, `stack`)
    so CoreML 8+ MLProgram and ONNX Runtime convert cleanly without custom ops.
    """

    def __init__(self, num_stations: int, horizon: int, targets: int,
                 quantiles: Sequence[float] = DEFAULT_QUANTILES,
                 rise_threshold: float = 0.15):
        super().__init__()
        self.quantiles = [float(q) for q in quantiles]
        if 0.5 not in self.quantiles or sorted(self.quantiles) != self.quantiles:
            raise ValueError("quantiles must be ascending and include 0.5")
        self.mid = self.quantiles.index(0.5)
        self.horizon = int(horizon)
        self.targets = int(targets)
        self.rise_threshold = float(rise_threshold)

        self.register_buffer('gap_scale', torch.ones(self.horizon, self.targets, 2, dtype=torch.float32))
        self.register_buffer('rise_upper_scale', torch.ones(self.horizon, self.targets, dtype=torch.float32))
        self.station_scale = nn.Embedding(int(num_stations) + 1, self.horizon * self.targets * 2)
        nn.init.ones_(self.station_scale.weight)
        self.station_scale.weight.requires_grad_(False)

    def forward(self, point: torch.Tensor, gaps: torch.Tensor,
                station_idx: torch.Tensor, persistence_broadcast: torch.Tensor) -> torch.Tensor:
        st_flat = self.station_scale(station_idx.long())
        st_scale = st_flat.view(-1, self.horizon, self.targets, 2)
        p_det = point.detach()
        lower = self.gap_scale[..., 0].unsqueeze(0) * st_scale[..., 0]
        rise_w = torch.clamp(F.relu(p_det - persistence_broadcast) / self.rise_threshold, max=1.0)
        rise_mult = 1.0 + rise_w * (self.rise_upper_scale.unsqueeze(0) - 1.0)
        upper = self.gap_scale[..., 1].unsqueeze(0) * st_scale[..., 1] * rise_mult

        out: Dict[int, torch.Tensor] = {self.mid: p_det}
        for k in range(self.mid - 1, -1, -1):
            out[k] = out[k + 1] - gaps[..., k] * lower
        for k in range(self.mid, len(self.quantiles) - 1):
            out[k + 1] = out[k] + gaps[..., k] * upper
        return torch.stack([out[k] for k in range(len(self.quantiles))], dim=-1)


class FlowSeq2SeqModel(nn.Module):
    """
    PyTorch 2.x Dual-Clock / Residual Seq2Seq LSTM with StationDropout,
    BasinDropout, optional StaticAttributesEncoder, linear + per-station
    upstream skips, and non-crossing calibrated QuantileBand.
    """

    def __init__(
        self,
        *,
        num_stations: int,
        num_basins: int,
        encoder_features: int,
        decoder_features: int,
        target_features: int,
        encoder_days: int,
        decoder_days: int,
        lstm_units: int = 64,
        embedding_dim: int = 8,
        dropout: float = 0.2,
        station_dropout: float = 0.1,
        basin_dropout: Optional[float] = None,
        linear_skip: bool = True,
        upstream_change_index: Optional[int] = None,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        band_units: int = 32,
        static_features: int = 0,
        static_units: int = 32,
        static_dropout: float = 0.10,
        static_noise_std: float = 0.05,
        seasonal_steps: int = 0,
        seasonal_features: int = 0,
        seasonal_units: int = 32,
        forget_gate_bias: float = 3.0,
    ):
        super().__init__()
        self.config = {
            'num_stations': int(num_stations),
            'num_basins': int(num_basins),
            'encoder_features': int(encoder_features),
            'decoder_features': int(decoder_features),
            'target_features': int(target_features),
            'encoder_days': int(encoder_days),
            'decoder_days': int(decoder_days),
            'lstm_units': int(lstm_units),
            'embedding_dim': int(embedding_dim),
            'dropout': float(dropout),
            'station_dropout': float(station_dropout),
            'basin_dropout': float(station_dropout) if basin_dropout is None else float(basin_dropout),
            'linear_skip': bool(linear_skip),
            'upstream_change_index': None if upstream_change_index is None else int(upstream_change_index),
            'quantiles': [float(q) for q in (quantiles or ())],
            'band_units': int(band_units),
            'static_features': int(static_features or 0),
            'static_units': int(static_units),
            'static_dropout': float(static_dropout),
            'static_noise_std': float(static_noise_std),
            'seasonal_steps': int(seasonal_steps or 0),
            'seasonal_features': int(seasonal_features or 0),
            'seasonal_units': int(seasonal_units),
            'forget_gate_bias': float(forget_gate_bias),
        }

        self.encoder_days = int(encoder_days)
        self.decoder_days = int(decoder_days)
        self.target_features = int(target_features)
        self.has_static = bool(self.config['static_features'] > 0)
        self.has_seasonal = bool(self.config['seasonal_steps'] > 0 and self.config['seasonal_features'] > 0)
        self.has_band = bool(len(self.config['quantiles']) > 0)
        self.upstream_change_index = self.config['upstream_change_index']

        self.station_drop = StationDropout(self.config['station_dropout'])
        self.basin_drop = StationDropout(self.config['basin_dropout'])
        self.station_embedding = nn.Embedding(int(num_stations) + 1, int(embedding_dim))
        self.basin_embedding = nn.Embedding(int(num_basins) + 1, int(embedding_dim))

        ctx_dim = 2 * int(embedding_dim)
        if self.has_static:
            self.static_encoder = StaticAttributesEncoder(
                self.config['static_features'],
                static_units=int(static_units),
                out_dim=int(embedding_dim) * 2,
                static_dropout=float(static_dropout),
                static_noise_std=float(static_noise_std),
            )
            ctx_dim += int(embedding_dim) * 2
        else:
            self.static_encoder = None

        self.input_drop = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()

        if self.has_seasonal:
            self.seasonal_lstm = nn.LSTM(
                input_size=self.config['seasonal_features'] + ctx_dim,
                hidden_size=int(seasonal_units),
                batch_first=True,
            )
            _init_lstm_forget_bias(self.seasonal_lstm, float(forget_gate_bias))
            self.seasonal_to_enc_h = nn.Linear(int(seasonal_units), int(lstm_units))
            self.seasonal_to_enc_c = nn.Linear(int(seasonal_units), int(lstm_units))
        else:
            self.seasonal_lstm = None
            self.seasonal_to_enc_h = None
            self.seasonal_to_enc_c = None

        self.encoder_lstm = nn.LSTM(
            input_size=int(encoder_features) + ctx_dim,
            hidden_size=int(lstm_units),
            batch_first=True,
        )
        _init_lstm_forget_bias(self.encoder_lstm, float(forget_gate_bias))

        self.decoder_lstm = nn.LSTM(
            input_size=int(decoder_features) + int(target_features) + ctx_dim,
            hidden_size=int(lstm_units),
            batch_first=True,
        )
        _init_lstm_forget_bias(self.decoder_lstm, float(forget_gate_bias))

        self.delta_head = nn.Linear(int(lstm_units), int(target_features))

        if linear_skip:
            self.linear_skip = nn.Linear(int(decoder_features), int(target_features), bias=False)
            nn.init.zeros_(self.linear_skip.weight)
        else:
            self.linear_skip = None

        if self.upstream_change_index is not None:
            self.station_upstream_gain_table = nn.Embedding(int(num_stations) + 1, int(target_features))
            nn.init.zeros_(self.station_upstream_gain_table.weight)
            if self.has_static:
                self.static_upstream_gain = nn.Linear(int(embedding_dim) * 2, int(target_features))
                nn.init.zeros_(self.static_upstream_gain.weight)
                nn.init.zeros_(self.static_upstream_gain.bias)
            else:
                self.static_upstream_gain = None
        else:
            self.station_upstream_gain_table = None
            self.static_upstream_gain = None

        if self.has_band:
            n_gaps = len(self.config['quantiles']) - 1
            self.band_hidden = nn.Linear(int(lstm_units), int(band_units))
            self.band_gaps = nn.Linear(int(band_units), int(target_features) * n_gaps)
            nn.init.constant_(self.band_gaps.bias, -2.0)
            self.quantile_band = QuantileBand(
                num_stations=int(num_stations),
                horizon=int(decoder_days),
                targets=int(target_features),
                quantiles=self.config['quantiles'],
            )
        else:
            self.band_hidden = None
            self.band_gaps = None
            self.quantile_band = None

    def forward_tensors(
        self,
        encoder_input: torch.Tensor,
        decoder_input: torch.Tensor,
        persistence_input: torch.Tensor,
        station_input: torch.Tensor,
        basin_input: torch.Tensor,
        static_input: Optional[torch.Tensor] = None,
        seasonal_input: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        st_idx = self.station_drop(station_input.long().view(-1))
        ba_idx = self.basin_drop(basin_input.long().view(-1))
        st_emb = self.station_embedding(st_idx)
        ba_emb = self.basin_embedding(ba_idx)

        static_emb = None
        if self.static_encoder is not None:
            if static_input is None:
                raise ValueError("Model requires `static_input`")
            static_emb = self.static_encoder(static_input)
            context = torch.cat([st_emb, ba_emb, static_emb], dim=-1)
        else:
            context = torch.cat([st_emb, ba_emb], dim=-1)

        enc_ctx = context.unsqueeze(1).repeat(1, self.encoder_days, 1)
        dec_ctx = context.unsqueeze(1).repeat(1, self.decoder_days, 1)
        pers_b = persistence_input.unsqueeze(1).repeat(1, self.decoder_days, 1)

        enc_init = None
        if self.seasonal_lstm is not None:
            if seasonal_input is None:
                raise ValueError("Model requires `seasonal_input`")
            seas_steps = self.config['seasonal_steps']
            seas_ctx = context.unsqueeze(1).repeat(1, seas_steps, 1)
            seas_in = self.input_drop(torch.cat([seasonal_input, seas_ctx], dim=-1))
            _, (seas_h, seas_c) = self.seasonal_lstm(seas_in)
            init_h = torch.tanh(self.seasonal_to_enc_h(seas_h[0])).unsqueeze(0)
            init_c = self.seasonal_to_enc_c(seas_c[0]).unsqueeze(0)
            enc_init = (init_h, init_c)

        enc_in = self.input_drop(torch.cat([encoder_input, enc_ctx], dim=-1))
        if enc_init is not None:
            _, (enc_h, enc_c) = self.encoder_lstm(enc_in, enc_init)
        else:
            _, (enc_h, enc_c) = self.encoder_lstm(enc_in)

        dec_in = self.input_drop(torch.cat([decoder_input, pers_b, dec_ctx], dim=-1))
        dec_seq, _ = self.decoder_lstm(dec_in, (enc_h, enc_c))

        delta = self.delta_head(dec_seq)
        if self.linear_skip is not None:
            delta = delta + self.linear_skip(decoder_input)
        if self.station_upstream_gain_table is not None:
            gain = self.station_upstream_gain_table(st_idx)
            if self.static_upstream_gain is not None and static_emb is not None:
                gain = gain + self.static_upstream_gain(static_emb)
            col = int(self.upstream_change_index)
            delta = delta + decoder_input[..., col:col + 1] * gain.unsqueeze(1)

        point = delta + pers_b
        if self.quantile_band is None:
            return point, None

        bh = torch.tanh(self.band_hidden(dec_seq.detach()))
        n_gaps = len(self.config['quantiles']) - 1
        gaps = F.softplus(self.band_gaps(bh)).view(-1, self.decoder_days, self.target_features, n_gaps)
        band = self.quantile_band(point, gaps, station_input.long().view(-1), pers_b)
        return point, band

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        point, band = self.forward_tensors(
            inputs['encoder_input'],
            inputs['decoder_input'],
            inputs['persistence_input'],
            inputs['station_input'],
            inputs['basin_input'],
            static_input=inputs.get('static_input'),
            seasonal_input=inputs.get('seasonal_input'),
        )
        if band is None:
            return point
        return {POINT_OUTPUT: point, QUANTILE_OUTPUT: band}


class TorchEnsemble(nn.Module):
    """
    Averages multiple `FlowSeq2SeqModel` members in scaled log space, preserving
    the exact single-model dict/tensor input & output contract for both inference
    and CoreML/ONNX export.
    """

    def __init__(self, members: Sequence[FlowSeq2SeqModel]):
        super().__init__()
        members = list(members)
        if not members:
            raise ValueError("TorchEnsemble requires at least one member")
        self.members = nn.ModuleList(members)
        self.config = dict(members[0].config)
        self.has_static = members[0].has_static
        self.has_seasonal = members[0].has_seasonal
        self.has_band = members[0].has_band

    def forward_tensors(
        self,
        encoder_input: torch.Tensor,
        decoder_input: torch.Tensor,
        persistence_input: torch.Tensor,
        station_input: torch.Tensor,
        basin_input: torch.Tensor,
        static_input: Optional[torch.Tensor] = None,
        seasonal_input: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        pts = []
        bands = []
        for m in self.members:
            p, b = m.forward_tensors(
                encoder_input, decoder_input, persistence_input,
                station_input, basin_input,
                static_input=static_input, seasonal_input=seasonal_input,
            )
            pts.append(p)
            if b is not None:
                bands.append(b)
        point = torch.stack(pts, dim=0).mean(dim=0) if len(pts) > 1 else pts[0]
        if not bands:
            return point, None
        band = torch.stack(bands, dim=0).mean(dim=0) if len(bands) > 1 else bands[0]
        return point, band

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        point, band = self.forward_tensors(
            inputs['encoder_input'],
            inputs['decoder_input'],
            inputs['persistence_input'],
            inputs['station_input'],
            inputs['basin_input'],
            static_input=inputs.get('static_input'),
            seasonal_input=inputs.get('seasonal_input'),
        )
        if band is None:
            return point
        return {POINT_OUTPUT: point, QUANTILE_OUTPUT: band}


# --------------------------------------------------------------------------
# Losses (matching Phase A symmetric Huber, AsymmetricHuber, BasinNSE, Pinball)
# --------------------------------------------------------------------------

def compute_point_loss(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
    loss_type: str = 'huber',
    huber_delta: float = 0.12,
    underpredict_weight: float = 1.05,
    nse_per_station_weighted: bool = False,
    nse_eps: float = 0.1,
) -> torch.Tensor:
    """
    Compute per-sample weighted point loss over `(B, H, T)` targets.
    `sample_weights` may have shape `(B,)` or `(B, H)` (broadcast across T).
    """
    lt = (loss_type or 'huber').strip().lower()
    y_true = y_true.to(y_pred.dtype)
    err = y_true - y_pred
    if lt == 'asymmetric_huber':
        abs_err = torch.abs(err)
        quad = torch.clamp(abs_err, max=float(huber_delta))
        lin = abs_err - quad
        huber = 0.5 * quad * quad + float(huber_delta) * lin
        w_asym = torch.where(err > 0.0, torch.full_like(err, float(underpredict_weight)), torch.ones_like(err))
        per_step = (w_asym * huber).mean(dim=-1)  # (B, H)
    elif lt == 'nse':
        sq = err * err
        if nse_per_station_weighted:
            per_step = sq.mean(dim=-1)
        else:
            var_y = y_true.var(dim=1, unbiased=False, keepdim=True)
            per_step = (sq / (var_y + float(nse_eps) ** 2)).mean(dim=-1)
    else:
        abs_err = torch.abs(err)
        quad = torch.clamp(abs_err, max=float(huber_delta))
        lin = abs_err - quad
        per_step = (0.5 * quad * quad + float(huber_delta) * lin).mean(dim=-1)  # (B, H)

    if sample_weights is not None:
        sw = sample_weights.to(per_step.dtype)
        if sw.ndim == 1:
            sw = sw.unsqueeze(1)
        return (per_step * sw).mean()
    return per_step.mean()


def compute_peak_loss(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    persistence: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
    huber_delta: float = 0.5,
    underpredict_weight: float = 1.8,
    horizons: Sequence[int] = (7, 14),
    rise_threshold: float = 0.08,
) -> torch.Tensor:
    """
    Spike-preserving multi-horizon peak-magnitude loss over `(B, H, T)` targets.

    Combines two complementary asymmetric Huber peak terms for each horizon `h`:
      1. Global window peak (`max_t y_pred[:, :h]` vs `max_t y_true[:, :h]`):
         directly targets the held-out `peak_ratio` metric.
      2. Timing-aligned local peak (`max` of `y_pred` within `+-1` day of the
         true peak day `argmax_t y_true[:, :h]`): directs gradient to the true
         crest window rather than inflating Day 1 when a flood peaks later.

    When `persistence` `(B, T)` is supplied, gates and weights each window by
    observed rise above persistence (`relu(true_peak - persistence - rise_threshold)`)
    so steady/receding baseflow days receive zero upward bias while rising storm
    and snowmelt crests get strong peak-matching gradients.
    """
    yt = y_true.float()
    yp = y_pred.float()
    H = int(yt.shape[1])
    active_h = [int(h) for h in horizons if 0 < int(h) <= H]
    if not active_h:
        active_h = [H]

    d = float(huber_delta)
    uw = float(underpredict_weight)
    pers = persistence.float() if persistence is not None else None

    sw_b = None
    if sample_weights is not None:
        sw_t = sample_weights.float()
        sw_b = sw_t.mean(dim=-1) if sw_t.ndim > 1 else sw_t  # (B,)

    def _asym_huber(target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        err = target - pred
        abs_err = torch.abs(err)
        quad = torch.clamp(abs_err, max=d)
        lin = abs_err - quad
        hub = 0.5 * quad * quad + d * lin
        w_a = torch.where(err > 0.0, torch.full_like(err, uw), torch.ones_like(err))
        return w_a * hub

    total = yp.new_zeros(())
    for h in active_h:
        yt_h = yt[:, :h, :]
        yp_h = yp[:, :h, :]
        true_peak, t_star = yt_h.max(dim=1)        # (B, T), (B, T)
        pred_peak = yp_h.max(dim=1).values         # (B, T)

        t_idx = t_star.unsqueeze(1)                # (B, 1, T)
        t_prev = torch.clamp(t_idx - 1, 0, h - 1)
        t_next = torch.clamp(t_idx + 1, 0, h - 1)
        p_prev = torch.gather(yp_h, 1, t_prev).squeeze(1)
        p_mid = torch.gather(yp_h, 1, t_idx).squeeze(1)
        p_next = torch.gather(yp_h, 1, t_next).squeeze(1)
        pred_near = torch.maximum(torch.maximum(p_prev, p_mid), p_next)

        per_bt = 0.5 * _asym_huber(true_peak, pred_peak) + 0.5 * _asym_huber(true_peak, pred_near)
        if pers is not None:
            rise_mag = F.relu(true_peak - pers - float(rise_threshold))
            rise_w = torch.clamp(rise_mag / 0.25, 0.0, 2.0)  # (B, T)
            if sw_b is not None:
                rise_w = rise_w * sw_b.unsqueeze(-1)
            denom = rise_w.mean().clamp(min=0.10)
            h_loss = (per_bt * rise_w).mean() / denom
        else:
            if sw_b is not None:
                h_loss = (per_bt.mean(dim=-1) * sw_b).mean()
            else:
                h_loss = per_bt.mean()
        total = total + h_loss
    return total / float(len(active_h))


def compute_pinball_loss(
    y_true: torch.Tensor,
    q_pred: torch.Tensor,
    quantiles: Sequence[float],
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pinball loss over `(B, H, T, Q)` quantile predictions."""
    q = torch.tensor(quantiles, dtype=q_pred.dtype, device=q_pred.device)
    err = y_true.to(q_pred.dtype).unsqueeze(-1) - q_pred
    per_step = torch.maximum(q * err, (q - 1.0) * err).mean(dim=(-2, -1))  # (B, H)
    if sample_weights is not None:
        sw = sample_weights.to(per_step.dtype)
        if sw.ndim == 1:
            sw = sw.unsqueeze(1)
        return (per_step * sw).mean()
    return per_step.mean()


# --------------------------------------------------------------------------
# Prediction, Split-Conformal Calibration & Checkpoint Save/Load
# --------------------------------------------------------------------------

def has_band(net: nn.Module) -> bool:
    return bool(getattr(net, 'has_band', False))


def band_modules(net: nn.Module) -> List[QuantileBand]:
    return [m for m in net.modules() if isinstance(m, QuantileBand)]


def band_calibration(quantiles_pred, point_pred, y, quantiles, lo: float = 0.25, hi: float = 4.0) -> np.ndarray:
    """Normalised split-conformal per-lead, per-target, per-side scale factors (H, T, 2)."""
    return training_utils.band_calibration_numpy(quantiles_pred, point_pred, y, quantiles, lo=lo, hi=hi)


def _to_device_dict(batch: Dict[str, Union[np.ndarray, torch.Tensor]], device: torch.device) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            t = v
        else:
            arr = np.asarray(v)
            dtype = torch.int64 if k in ('station_input', 'basin_input') else torch.float32
            t = torch.from_numpy(arr).to(dtype=dtype)
        out[k] = t.to(device, non_blocking=True)
    return out


@torch.no_grad()
def predict_numpy(
    net: nn.Module,
    inputs,
    batch_size: int = 512,
    device: Optional[Union[str, torch.device]] = None,
) -> Union[np.ndarray, Dict[str, np.ndarray]]:
    """
    Run inference on a dict of numpy arrays OR an `IndexedWindowDataset` and
    return numpy arrays matching Keras `model.predict()` (`(N, H, T)` or
    `{POINT_OUTPUT: ..., QUANTILE_OUTPUT: ...}`).
    """
    dev = torch.device(device) if device is not None else next(net.parameters()).device
    was_training = net.training
    net.eval()
    pts_list = []
    band_list = []
    try:
        is_indexed = hasattr(inputs, 'get_batch') and hasattr(inputs, 'targets_and_persistence')
        if is_indexed:
            n = len(inputs)
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                x_b, _ = inputs.get_batch(np.arange(start, end, dtype=np.int64))
                out = net(_to_device_dict(x_b, dev))
                if isinstance(out, dict):
                    pts_list.append(out[POINT_OUTPUT].detach().cpu().numpy())
                    band_list.append(out[QUANTILE_OUTPUT].detach().cpu().numpy())
                else:
                    pts_list.append(out.detach().cpu().numpy())
        else:
            n = len(next(iter(inputs.values())))
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                x_b = {k: v[start:end] for k, v in inputs.items()}
                out = net(_to_device_dict(x_b, dev))
                if isinstance(out, dict):
                    pts_list.append(out[POINT_OUTPUT].detach().cpu().numpy())
                    band_list.append(out[QUANTILE_OUTPUT].detach().cpu().numpy())
                else:
                    pts_list.append(out.detach().cpu().numpy())
    finally:
        if was_training:
            net.train()
    point = np.concatenate(pts_list, axis=0) if pts_list else np.zeros((0,), dtype='float32')
    if band_list:
        return {POINT_OUTPUT: point, QUANTILE_OUTPUT: np.concatenate(band_list, axis=0)}
    return point


def set_band_scale(net: nn.Module, scale: np.ndarray) -> None:
    arr = torch.as_tensor(np.asarray(scale, dtype='float32'))
    for bm in band_modules(net):
        bm.gap_scale.copy_(arr.to(bm.gap_scale.device))


def set_band_station_scale(net: nn.Module, rel_scale: np.ndarray) -> None:
    arr = np.asarray(rel_scale, dtype='float32')
    for bm in band_modules(net):
        w = torch.as_tensor(
            arr.reshape(bm.station_scale.num_embeddings, bm.station_scale.embedding_dim),
            dtype=bm.station_scale.weight.dtype,
            device=bm.station_scale.weight.device,
        )
        with torch.no_grad():
            bm.station_scale.weight.copy_(w)


def set_rise_upper_scale(net: nn.Module, scale: np.ndarray) -> None:
    arr = torch.as_tensor(np.asarray(scale, dtype='float32'))
    for bm in band_modules(net):
        bm.rise_upper_scale.copy_(arr.to(bm.rise_upper_scale.device))


def calibrate_band(
    net: nn.Module,
    inputs,
    y: Optional[np.ndarray],
    quantiles: Sequence[float],
    min_station_windows: int = 50,
    min_rise_windows: int = 25,
    rise_upper_max: float = 2.5,
    batch_size: int = 512,
    device: Optional[Union[str, torch.device]] = None,
) -> np.ndarray:
    """
    3-stage split-conformal calibration matching `model.calibrate_band`:
      1. Global per-lead, per-target, per-side `gap_scale`.
      2. Per-station residual multiplier (`station_scale`) for stations with
         `>= min_station_windows` validation windows (index 0 stays 1.0).
      3. Rising-limb upper-tail multiplier (`rise_upper_scale >= 1.0`) when
         predicted rising limbs exceed `rise_threshold`.
    """
    bmods = band_modules(net)
    if not bmods:
        raise ValueError("Model has no QuantileBand modules to calibrate")
    h, t = bmods[0].horizon, bmods[0].targets
    vocab = bmods[0].station_scale.num_embeddings
    set_band_scale(net, np.ones((h, t, 2), dtype='float32'))
    set_band_station_scale(net, np.ones((vocab, h * t * 2), dtype='float32'))
    set_rise_upper_scale(net, np.ones((h, t), dtype='float32'))

    is_indexed = hasattr(inputs, 'get_batch') and hasattr(inputs, 'targets_and_persistence')
    if is_indexed:
        y_arr, pers_arr = inputs.targets_and_persistence()
        if y is None:
            y = y_arr
        st_ids = inputs.station_indices()
    else:
        pers_arr = inputs.get('persistence_input') if isinstance(inputs, dict) else None
        st_ids = (np.asarray(inputs['station_input']).reshape(-1)
                  if (isinstance(inputs, dict) and 'station_input' in inputs) else None)

    pred = predict_numpy(net, inputs, batch_size=batch_size, device=device)
    q_pred, p_pred = pred[QUANTILE_OUTPUT], pred[POINT_OUTPUT]
    scale = band_calibration(q_pred, p_pred, y, quantiles)
    set_band_scale(net, scale)

    if st_ids is not None:
        rel = np.ones((vocab,) + scale.shape, dtype='float32')
        for sid in range(1, vocab):
            m = st_ids == sid
            if int(m.sum()) >= min_station_windows:
                st_scale = band_calibration(q_pred[m], p_pred[m], y[m], quantiles)
                rel[sid] = st_scale / np.maximum(scale, 1e-6)
        set_band_station_scale(net, rel)

    if pers_arr is not None:
        pred2 = predict_numpy(net, inputs, batch_size=batch_size, device=device)
        q2, p2 = pred2[QUANTILE_OUTPUT], pred2[POINT_OUTPUT]
        pers = np.asarray(pers_arr, dtype='float64')[:, None, :]
        thresh = max(float(bmods[0].rise_threshold), 1e-6)
        rise_w = np.clip((np.asarray(p2, dtype='float64') - pers) / thresh, 0.0, 1.0)
        y_np = np.asarray(y, dtype='float64')
        r_hi = (y_np - p2) / np.maximum(q2[..., -1] - p2, 1e-6)
        rise_scale = np.ones((h, t), dtype='float32')
        for hi in range(h):
            for ti in range(t):
                active = rise_w[:, hi, ti] >= 0.3
                if int(active.sum()) >= min_rise_windows:
                    needed = float(np.quantile(r_hi[active, hi, ti], quantiles[-1]))
                    med_w = float(np.median(rise_w[active, hi, ti]))
                    mult = 1.0 + (needed - 1.0) / max(med_w, 0.5)
                    rise_scale[hi, ti] = float(np.clip(mult, 1.0, rise_upper_max))
        set_rise_upper_scale(net, rise_scale)
    return scale


def save_checkpoint(net: nn.Module, path: str, extra_meta: Optional[dict] = None) -> str:
    """Persist a `FlowSeq2SeqModel` or `TorchEnsemble` cleanly to `lstm_model.pt`."""
    is_ens = isinstance(net, TorchEnsemble)
    payload = {
        'format': 'openflow_torch_v1',
        'is_ensemble': is_ens,
        'member_configs': ([m.config for m in net.members] if is_ens else [net.config]),
        'state_dict': {k: v.detach().cpu() for k, v in net.state_dict().items()},
        'meta': dict(extra_meta or {}),
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path: str, map_location: Union[str, torch.device] = 'cpu') -> nn.Module:
    """Load an `openflow_torch_v1` checkpoint (single model or ensemble) onto `map_location`."""
    try:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=map_location)
    cfgs = ckpt['member_configs']
    members = [FlowSeq2SeqModel(**cfg) for cfg in cfgs]
    net: nn.Module = TorchEnsemble(members) if ckpt.get('is_ensemble', len(members) > 1) else members[0]
    net.load_state_dict(ckpt['state_dict'])
    net.eval()
    return net
