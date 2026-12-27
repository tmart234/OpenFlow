"""
Triple-Clock Multi-Timescale Hydro-MoE Architecture (Phase D — PyTorch 2.x).

Implements the approved Level-1A neural forecaster from the architecture plan:
  - **Clock 1 (Slow Seasonal):** `36 x 10-day` seasonal LSTM capturing full
    water-year snowpack, glacier, and aquifer carryover -> seeds Clock 2 `(h0, c0)`.
  - **Clock 2 (Medium Daily, Days 1–14):** Entity-Aware (`EA-LSTM` static-gated)
    60-day encoder -> 14-day decoder (**standard LSTM** or **4-expert Soft Hydro-MoE**:
    *Snowmelt*, *Storm/Flash-Flood*, *Baseflow/Recession*, *Routed/Regulated*)
    -> Daily flow (`daily_flow`) + calibrated non-crossing quantiles (`daily_quantiles`).
    Trained on **100% of global basins** (Caravan + CAMELS-CL Chile + US).
  - **Clock 3 (Fast Native Hourly, Hours 0–96):** Seeded by Clock 2 hidden state
    (`MTS-LSTM` state transfer, Gauch et al. 2021), encodes past 72–168h hourly
    observations + decodes Hours 0–96 native hourly flow (`hourly_flow`) +
    calibrated hourly quantiles (`hourly_quantiles`). Trained via **masked
    multi-task loss + daily mass-consistency penalty** on hourly USGS IV / DGA
    gauges without dropping daily-only global basins!
  - **Tail Diurnal Envelope Head (Hours 96–336, Days 5–14):** Predicts per-day
    `(diurnal_amp, peak_sin, peak_cos)` (`tail_diurnal`) and synthesizes a
    strictly **mass-conserving** hourly extension (`mean_24h(Q_h) == Q_daily`
    to machine precision).

100% exportable as ONE pure PyTorch graph -> **ONNX** + **CoreML 8+ `iOS18`
`MLProgram` FP16** with native rolled `mil.lstm` ops (zero unrolling bloat).
"""

import logging
import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_model

logger = logging.getLogger(__name__)

HYDRO_MOE_EXPERT_NAMES = ('snowmelt', 'storm_flash', 'baseflow_recession', 'routed_regulated')


class GlobalQuantileBand(nn.Module):
    """
    Station-ID-free non-crossing quantile band around a point forecast `(B, H, D)`.
    Uses pure elementwise ops (`softplus`, `mul`, `add`, `sub`, `stack`) for
    clean ONNX Runtime and CoreML 8+ MLProgram conversion, plus a conformal
    `gap_scale` buffer `(1, H, 1, 1)` calibrated on held-out validation windows.
    """

    def __init__(
        self,
        hidden_dim: int,
        target_dim: int,
        quantiles: Sequence[float] = (0.05, 0.25, 0.50, 0.75, 0.95),
        horizon: int = 14,
    ):
        super().__init__()
        self.quantiles = [float(q) for q in quantiles]
        if 0.5 not in self.quantiles or sorted(self.quantiles) != self.quantiles:
            raise ValueError("quantiles must be ascending and include 0.5")
        self.mid = self.quantiles.index(0.5)
        self.target_dim = int(target_dim)
        self.horizon = int(horizon)
        self.n_gaps = len(self.quantiles) - 1
        self.gap_proj = nn.Linear(int(hidden_dim), int(target_dim) * self.n_gaps)
        self.register_buffer('gap_scale', torch.ones(1, self.horizon, 1, 1, dtype=torch.float32))

    def forward(self, dec_feat: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
        bsz, steps, _ = point.shape
        raw = self.gap_proj(dec_feat).view(bsz, steps, self.target_dim, self.n_gaps)
        gaps = F.softplus(raw) * self.gap_scale[:, :steps, :, :]
        p_det = point.detach()
        out: Dict[int, torch.Tensor] = {self.mid: p_det}
        for k in range(self.mid - 1, -1, -1):
            out[k] = out[k + 1] - gaps[..., k]
        for k in range(self.mid, len(self.quantiles) - 1):
            out[k + 1] = out[k] + gaps[..., k]
        return torch.stack([out[k] for k in range(len(self.quantiles))], dim=-1)


class EntityAwareGate(nn.Module):
    """
    Kratzert et al. (2019) Entity-Aware static modulation: maps catchment static
    attributes into a smooth sigmoid gate in `(0, 2)` that modulates dynamic
    encoder features according to basin physics (area, elevation, glacier %, DOR).
    """

    def __init__(self, static_dim: int, dynamic_dim: int):
        super().__init__()
        self.proj = nn.Linear(static_dim, dynamic_dim)

    def forward(self, x_seq: torch.Tensor, static_emb: torch.Tensor) -> torch.Tensor:
        # Center around 1.0 (2 * sigmoid(z)) so neutral static_emb=0 is identity-like
        gate = 2.0 * torch.sigmoid(self.proj(static_emb)).unsqueeze(1)
        return x_seq * gate


class SoftHydroMoEDecoder(nn.Module):
    """
    4-Expert Soft Mixture-of-Experts Decoder for Hydrological Regimes:
      0: Snowmelt / Glacial Melt
      1: Convective Storm / Flash-Flood
      2: Groundwater Baseflow / Recession
      3: Routed / Regulated Reach

    All experts run in parallel and blend softly via a regime-aware softmax gate
    conditioned on `[static_emb, encoder_summary, decoder_summary]`, so mixed
    events (e.g. rain-on-snow) activate Snow + Storm smoothly and the entire MoE
    exports as a single static ONNX / CoreML graph with zero dynamic control flow.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        out_dim: int,
        gate_in_dim: int,
        num_experts: int = 4,
        expert_units: Optional[int] = None,
        forget_gate_bias: float = 3.0,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        e_units = int(expert_units or max(hidden_dim // 2, 32))
        self.expert_units = e_units

        self.init_h_projs = nn.ModuleList([nn.Linear(hidden_dim, e_units) for _ in range(self.num_experts)])
        self.init_c_projs = nn.ModuleList([nn.Linear(hidden_dim, e_units) for _ in range(self.num_experts)])
        self.experts = nn.ModuleList([
            nn.LSTM(input_dim, e_units, batch_first=True) for _ in range(self.num_experts)
        ])
        for lstm in self.experts:
            torch_model._init_lstm_forget_bias(lstm, forget_gate_bias)
        self.expert_heads = nn.ModuleList([nn.Linear(e_units, out_dim) for _ in range(self.num_experts)])
        self.expert_feat_projs = nn.ModuleList([nn.Linear(e_units, hidden_dim) for _ in range(self.num_experts)])

        self.gate_net = nn.Sequential(
            nn.Linear(gate_in_dim, max(e_units, 32)),
            nn.SiLU(),
            nn.Linear(max(e_units, 32), self.num_experts),
        )

    def forward(
        self,
        dec_in: torch.Tensor,
        enc_h: torch.Tensor,
        enc_c: torch.Tensor,
        gate_context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          - `blended_delta`: `(B, T, out_dim)`
          - `blended_feat`:  `(B, T, hidden_dim)` (for QuantileBand + Tail Diurnal Head)
          - `gate_weights`:  `(B, num_experts)` softmax regime probabilities
        """
        gate_logits = self.gate_net(gate_context)
        gate_weights = F.softmax(gate_logits, dim=-1)  # (B, E)

        deltas = []
        feats = []
        for k in range(self.num_experts):
            h0 = torch.tanh(self.init_h_projs[k](enc_h)).unsqueeze(0)
            c0 = self.init_c_projs[k](enc_c).unsqueeze(0)
            out_k, _ = self.experts[k](dec_in, (h0, c0))
            deltas.append(self.expert_heads[k](out_k))          # (B, T, out_dim)
            feats.append(self.expert_feat_projs[k](out_k))      # (B, T, hidden_dim)

        # Stack over expert axis (dim=1): (B, E, T, D)
        delta_stack = torch.stack(deltas, dim=1)
        feat_stack = torch.stack(feats, dim=1)
        w = gate_weights.unsqueeze(-1).unsqueeze(-1)            # (B, E, 1, 1)
        blended_delta = (delta_stack * w).sum(dim=1)
        blended_feat = (feat_stack * w).sum(dim=1)
        return blended_delta, blended_feat, gate_weights


class TripleClockHydroModel(nn.Module):
    """
    Phase D Triple-Clock Multi-Timescale `MTS-LSTM` (+ optional Soft Hydro-MoE).

    Inputs (dict):
      - `encoder_input`:            `(B, 60, F_enc)`   Clock 2 daily history
      - `decoder_input`:            `(B, 14, F_dec)`   Clock 2 daily forecast forcing
      - `persistence_input`:        `(B, D_tgt)`       Clock 2 last daily flow
      - `static_input`:             `(B, F_static)`    14 Global HydroATLAS features
      - `seasonal_input`:           `(B, 36, F_seas)`  Clock 1 water-year 10-day blocks (optional)
      - `hourly_encoder_input`:     `(B, 72, F_henc)`  Clock 3 past hourly obs
      - `hourly_decoder_input`:     `(B, 96, F_hdec)`  Clock 3 future 0-96h forcing
      - `hourly_persistence_input`: `(B, 1)`           Clock 3 anchor hour flow

    Outputs (dict):
      - `daily_flow`:      `(B, 14, D_tgt)`
      - `daily_quantiles`: `(B, 14, D_tgt, Q)` (when quantiles enabled)
      - `hourly_flow`:     `(B, 96, 1)`
      - `hourly_quantiles`:`(B, 96, 1, Q)` (when quantiles enabled)
      - `tail_diurnal`:    `(B, 10, 3)` -> `(amp_positive, peak_sin, peak_cos)` for Days 5–14
      - `moe_weights`:     `(B, E)` (when `use_hydro_moe=True`)
    """

    def __init__(
        self,
        encoder_features: int,
        decoder_features: int,
        target_features: int = 2,
        *,
        encoder_days: int = 60,
        decoder_days: int = 14,
        static_features: int = 14,
        seasonal_features: int = 8,
        seasonal_steps: int = 36,
        hourly_encoder_features: int = 8,
        hourly_decoder_features: int = 8,
        hourly_encoder_hours: int = 72,
        hourly_decoder_hours: int = 96,
        tail_days: int = 10,
        lstm_units: int = 128,
        seasonal_units: int = 32,
        hourly_units: int = 64,
        static_emb_dim: int = 24,
        static_dropout: float = 0.10,
        static_noise_std: float = 0.05,
        dropout: float = 0.15,
        use_hydro_moe: bool = True,
        num_experts: int = 4,
        expert_units: Optional[int] = None,
        quantiles: Optional[Sequence[float]] = (0.05, 0.25, 0.50, 0.75, 0.95),
        forget_gate_bias: float = 3.0,
    ):
        super().__init__()
        self.config = {
            'model_type': 'triple_clock',
            'encoder_features': int(encoder_features),
            'decoder_features': int(decoder_features),
            'target_features': int(target_features),
            'encoder_days': int(encoder_days),
            'decoder_days': int(decoder_days),
            'static_features': int(static_features),
            'seasonal_features': int(seasonal_features),
            'seasonal_steps': int(seasonal_steps),
            'hourly_encoder_features': int(hourly_encoder_features),
            'hourly_decoder_features': int(hourly_decoder_features),
            'hourly_encoder_hours': int(hourly_encoder_hours),
            'hourly_decoder_hours': int(hourly_decoder_hours),
            'tail_days': int(tail_days),
            'lstm_units': int(lstm_units),
            'seasonal_units': int(seasonal_units),
            'hourly_units': int(hourly_units),
            'static_emb_dim': int(static_emb_dim),
            'static_dropout': float(static_dropout),
            'static_noise_std': float(static_noise_std),
            'dropout': float(dropout),
            'use_hydro_moe': bool(use_hydro_moe),
            'num_experts': int(num_experts),
            'expert_units': int(expert_units) if expert_units is not None else None,
            'quantiles': [float(q) for q in quantiles] if quantiles else None,
            'forget_gate_bias': float(forget_gate_bias),
        }

        self.has_static = static_features > 0
        self.has_seasonal = seasonal_features > 0
        self.use_hydro_moe = bool(use_hydro_moe)
        self.has_band = bool(quantiles)
        self.quantiles = tuple(float(q) for q in quantiles) if quantiles else None
        self.tail_days = int(tail_days)
        self.decoder_days = int(decoder_days)

        # Static catchment encoder (pure physical attributes -> zero station ID lock-in!)
        stat_out = 0
        if self.has_static:
            self.static_encoder = torch_model.StaticAttributesEncoder(
                static_features,
                static_units=max(static_emb_dim * 2, 32),
                out_dim=static_emb_dim,
                static_dropout=static_dropout,
                static_noise_std=static_noise_std,
            )
            self.ea_gate = EntityAwareGate(static_emb_dim, encoder_features)
            stat_out = static_emb_dim

        # Clock 1: Slow Seasonal LSTM (36 x 10-day water-year blocks)
        if self.has_seasonal:
            self.seasonal_lstm = nn.LSTM(
                seasonal_features + stat_out,
                seasonal_units,
                batch_first=True,
            )
            torch_model._init_lstm_forget_bias(self.seasonal_lstm, forget_gate_bias)
            self.seasonal_to_enc_h = nn.Linear(seasonal_units, lstm_units)
            self.seasonal_to_enc_c = nn.Linear(seasonal_units, lstm_units)

        # Clock 2: Medium Daily Encoder + Decoder (or 4-expert Soft Hydro-MoE)
        self.daily_encoder = nn.LSTM(
            encoder_features + stat_out,
            lstm_units,
            batch_first=True,
        )
        torch_model._init_lstm_forget_bias(self.daily_encoder, forget_gate_bias)
        self.drop = nn.Dropout(dropout)

        dec_in_dim = decoder_features + stat_out
        if self.use_hydro_moe:
            gate_in_dim = lstm_units + decoder_features + stat_out
            self.daily_moe = SoftHydroMoEDecoder(
                input_dim=dec_in_dim,
                hidden_dim=lstm_units,
                out_dim=target_features,
                gate_in_dim=gate_in_dim,
                num_experts=num_experts,
                expert_units=expert_units,
                forget_gate_bias=forget_gate_bias,
            )
        else:
            self.daily_decoder = nn.LSTM(dec_in_dim, lstm_units, batch_first=True)
            torch_model._init_lstm_forget_bias(self.daily_decoder, forget_gate_bias)
            self.daily_head = nn.Linear(lstm_units, target_features)

        if self.has_band:
            self.daily_band = GlobalQuantileBand(
                hidden_dim=lstm_units,
                target_dim=target_features,
                quantiles=self.quantiles,
                horizon=decoder_days,
            )

        # Clock 3: Fast Native Hourly MTS-LSTM (Hours 0-96, seeded by Clock 2 state!)
        self.daily_to_hourly_h = nn.Linear(lstm_units, hourly_units)
        self.daily_to_hourly_c = nn.Linear(lstm_units, hourly_units)
        self.hourly_encoder = nn.LSTM(
            hourly_encoder_features + stat_out,
            hourly_units,
            batch_first=True,
        )
        torch_model._init_lstm_forget_bias(self.hourly_encoder, forget_gate_bias)
        self.hourly_decoder = nn.LSTM(
            hourly_decoder_features + stat_out + target_features,
            hourly_units,
            batch_first=True,
        )
        torch_model._init_lstm_forget_bias(self.hourly_decoder, forget_gate_bias)
        self.hourly_head = nn.Linear(hourly_units, 1)
        if self.has_band:
            self.hourly_band = GlobalQuantileBand(
                hidden_dim=hourly_units,
                target_dim=1,
                quantiles=self.quantiles,
                horizon=hourly_decoder_hours,
            )

        # Tail Diurnal Envelope Head for Days 5..14 (predicts amp, sin(peak_h), cos(peak_h))
        self.tail_head = nn.Sequential(
            nn.Linear(lstm_units, max(lstm_units // 2, 32)),
            nn.SiLU(),
            nn.Linear(max(lstm_units // 2, 32), 3),
        )

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        enc_x = inputs['encoder_input']                # (B, 60, F_enc)
        dec_x = inputs['decoder_input']                # (B, 14, F_dec)
        pers = inputs['persistence_input']             # (B, D_tgt)
        h_enc_x = inputs['hourly_encoder_input']       # (B, 72, F_henc)
        h_dec_x = inputs['hourly_decoder_input']       # (B, 96, F_hdec)
        h_pers = inputs['hourly_persistence_input']    # (B, 1)

        if self.has_static:
            s_emb = self.static_encoder(inputs['static_input'])
            enc_mod = self.ea_gate(enc_x, s_emb)
            s_enc = s_emb.unsqueeze(1).expand(-1, enc_x.size(1), -1)
            s_dec = s_emb.unsqueeze(1).expand(-1, dec_x.size(1), -1)
            enc_in = torch.cat([enc_mod, s_enc], dim=-1)
            dec_in = torch.cat([dec_x, s_dec], dim=-1)
        else:
            s_emb = None
            enc_in = enc_x
            dec_in = dec_x

        # Clock 1: Seasonal Water-Year Encoder -> seeds Clock 2 initial state
        init_daily = None
        if self.has_seasonal:
            seas_x = inputs['seasonal_input']
            if s_emb is not None:
                s_seas = s_emb.unsqueeze(1).expand(-1, seas_x.size(1), -1)
                seas_in = torch.cat([seas_x, s_seas], dim=-1)
            else:
                seas_in = seas_x
            _, (sh, sc) = self.seasonal_lstm(seas_in)
            init_daily = (
                torch.tanh(self.seasonal_to_enc_h(sh)),
                self.seasonal_to_enc_c(sc),
            )

        # Clock 2: Daily Encoder -> Decoder / Hydro-MoE
        _, (enc_h, enc_c) = self.daily_encoder(enc_in, init_daily)
        enc_h_2d = self.drop(enc_h.squeeze(0))
        enc_c_2d = enc_c.squeeze(0)

        moe_weights = None
        if self.use_hydro_moe:
            dec_mean = dec_x.mean(dim=1)
            g_parts = [enc_h_2d, dec_mean]
            if s_emb is not None:
                g_parts.append(s_emb)
            gate_ctx = torch.cat(g_parts, dim=-1)
            delta_d, dec_feat, moe_weights = self.daily_moe(dec_in, enc_h_2d, enc_c_2d, gate_ctx)
        else:
            dec_feat, _ = self.daily_decoder(dec_in, (enc_h_2d.unsqueeze(0), enc_c_2d.unsqueeze(0)))
            delta_d = self.daily_head(self.drop(dec_feat))

        daily_flow = pers.unsqueeze(1) + delta_d  # (B, 14, D_tgt)

        # Tail Diurnal Envelope for Days (decoder_days - tail_days)..decoder_days (e.g. Days 5..14)
        tail_start = max(self.decoder_days - self.tail_days, 0)
        tail_raw = self.tail_head(dec_feat[:, tail_start:tail_start + self.tail_days, :])
        tail_amp = F.softplus(tail_raw[:, :, 0:1]) * 0.5   # non-negative amplitude in log-z space
        tail_vec = tail_raw[:, :, 1:3]
        tail_norm = torch.sqrt((tail_vec * tail_vec).sum(dim=-1, keepdim=True) + 1e-6)
        tail_unit = tail_vec / tail_norm                   # unit (sin, cos) peak-hour phase
        tail_diurnal = torch.cat([tail_amp, tail_unit], dim=-1)  # (B, tail_days, 3)

        # Clock 3: Native Hourly MTS-LSTM (Hours 0..96) seeded by Clock 2 (enc_h, enc_c)
        h_init_h = torch.tanh(self.daily_to_hourly_h(enc_h_2d)).unsqueeze(0)
        h_init_c = self.daily_to_hourly_c(enc_c_2d).unsqueeze(0)

        if s_emb is not None:
            s_henc = s_emb.unsqueeze(1).expand(-1, h_enc_x.size(1), -1)
            h_enc_in = torch.cat([h_enc_x, s_henc], dim=-1)
        else:
            h_enc_in = h_enc_x

        _, (hh, hc) = self.hourly_encoder(h_enc_in, (h_init_h, h_init_c))
        hh = self.drop(hh)

        # Condition hourly decoder on Clock 2's corresponding day prediction (Days 1..4 repeated 24x)
        n_h_dec = int(h_dec_x.shape[1])
        n_lead_days = max((n_h_dec + 23) // 24, 1)
        daily_guide = daily_flow[:, :n_lead_days, :].repeat_interleave(24, dim=1)[:, :n_h_dec, :]

        h_dec_parts = [h_dec_x, daily_guide]
        if s_emb is not None:
            h_dec_parts.append(s_emb.unsqueeze(1).expand(-1, n_h_dec, -1))
        h_dec_in = torch.cat(h_dec_parts, dim=-1)

        h_dec_feat, _ = self.hourly_decoder(h_dec_in, (hh, hc))
        delta_h = self.hourly_head(self.drop(h_dec_feat))
        hourly_flow = h_pers.unsqueeze(1) + delta_h  # (B, 96, 1)

        out: Dict[str, torch.Tensor] = {
            'daily_flow': daily_flow,
            'hourly_flow': hourly_flow,
            'tail_diurnal': tail_diurnal,
        }
        if self.has_band:
            out['daily_quantiles'] = self.daily_band(dec_feat, daily_flow)
            out['hourly_quantiles'] = self.hourly_band(h_dec_feat, hourly_flow)
        if moe_weights is not None:
            out['moe_weights'] = moe_weights
        return out


class TripleClockEnsemble(nn.Module):
    """Multi-member Teacher Ensemble averaging `TripleClockHydroModel` outputs."""

    def __init__(self, members: Sequence[TripleClockHydroModel]):
        super().__init__()
        if not members:
            raise ValueError("TripleClockEnsemble requires at least one member")
        self.members = nn.ModuleList(list(members))
        self.config = dict(self.members[0].config)
        self.config['ensemble_size'] = len(self.members)
        self.has_static = self.members[0].has_static
        self.has_seasonal = self.members[0].has_seasonal
        self.has_band = self.members[0].has_band
        self.use_hydro_moe = self.members[0].use_hydro_moe

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        outs = [m(inputs) for m in self.members]
        keys = outs[0].keys()
        merged: Dict[str, torch.Tensor] = {}
        for k in keys:
            merged[k] = torch.stack([o[k] for o in outs], dim=0).mean(dim=0)
        return merged


def synthesize_tail_hourly(
    daily_tail_cfs: np.ndarray,
    tail_diurnal: np.ndarray,
) -> np.ndarray:
    """
    Deterministic, strictly **mass-conserving** hourly extension for Days 5–14
    (Hours 96–336).

    Given:
      - `daily_tail_cfs`: `(..., T_tail)` positive daily mean flows in cfs
      - `tail_diurnal`:   `(..., T_tail, 3)` `(amp, peak_sin, peak_cos)`

    Constructs 24 hourly values per day via a zero-mean cosine diurnal wave
    bounded strictly inside `(-0.85, +0.85)` relative amplitude so:
      1. `Q_hourly >= 0` everywhere, AND
      2. `mean_{h=0..23} Q_hourly[d, h] == daily_tail_cfs[d]` **identically**
         (exact volume conservation, error `< 1e-6`).
    """
    daily = np.maximum(np.asarray(daily_tail_cfs, dtype='float64'), 0.0)
    diur = np.asarray(tail_diurnal, dtype='float64')
    amp = np.clip(diur[..., 0], 0.0, 0.85)       # relative half-amplitude capped < 1
    p_sin = diur[..., 1]
    p_cos = diur[..., 2]

    hours = np.arange(24, dtype='float64')
    ang = 2.0 * np.pi * hours / 24.0             # (24,)
    h_cos = np.cos(ang)
    h_sin = np.sin(ang)

    # cos(ang - peak_ang) = cos(ang)*cos(peak) + sin(ang)*sin(peak), exact zero mean over 0..23
    wave = (
        p_cos[..., None] * h_cos
        + p_sin[..., None] * h_sin
    )                                            # (..., T_tail, 24)
    # Remove any floating-point residual mean for machine-precision conservation
    wave = wave - np.mean(wave, axis=-1, keepdims=True)
    hourly = daily[..., None] * (1.0 + amp[..., None] * wave)
    hourly = np.maximum(hourly, 0.0)
    # Re-normalize strictly to preserve daily mean after non-negativity clip
    mean_h = np.mean(hourly, axis=-1, keepdims=True)
    hourly = np.where(mean_h > 1e-12, hourly * (daily[..., None] / np.where(mean_h > 1e-12, mean_h, 1.0)), 0.0)
    return hourly.reshape(*daily.shape[:-1], daily.shape[-1] * 24)


class TripleClockLoss(nn.Module):
    """
    Masked Multi-Task + Daily Mass-Consistency + Peak-Preserving + MoE Load-Balance Loss:
      - Daily point (Huber + optional rising-limb peak loss & lead weights) + daily quantile pinball on **100%** of basins
      - Hourly point (Huber) + hourly quantile pinball strictly masked by `hourly_mask`
      - Daily mass-consistency penalty aligning 24-hour means of Clock 3 (`hours 0..95`)
        with Clock 2 (`days 0..3`) on hourly-supervised samples
      - Tail diurnal regression loss masked by `tail_diurnal_mask`
      - Optional MoE load-balance entropy penalty preventing expert collapse.
    """

    def __init__(
        self,
        quantiles: Optional[Sequence[float]] = (0.05, 0.25, 0.50, 0.75, 0.95),
        *,
        huber_delta: float = 0.5,
        underpredict_weight: float = 1.0,
        peak_loss_weight: float = 0.0,
        hourly_weight: float = 1.0,
        mass_consistency_weight: float = 0.25,
        tail_weight: float = 0.10,
        quantile_weight: float = 0.5,
        moe_balance_weight: float = 0.02,
    ):
        super().__init__()
        self.huber_delta = float(huber_delta)
        self.underpredict_weight = float(underpredict_weight)
        self.peak_loss_weight = float(peak_loss_weight)
        self.quantiles = (
            torch.tensor([float(q) for q in quantiles], dtype=torch.float32)
            if quantiles else None
        )
        self.hourly_weight = float(hourly_weight)
        self.mass_consistency_weight = float(mass_consistency_weight)
        self.tail_weight = float(tail_weight)
        self.quantile_weight = float(quantile_weight)
        self.moe_balance_weight = float(moe_balance_weight)

    def _weighted_mean(self, per_sample: torch.Tensor, sample_weight: Optional[torch.Tensor]) -> torch.Tensor:
        if sample_weight is None:
            return per_sample.mean()
        sw = sample_weight.to(per_sample.dtype)
        if sw.ndim == 2:
            sw = sw.mean(dim=-1)
        return (per_sample * sw).sum() / (sw.sum() + 1e-8)

    def forward(
        self,
        out: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        sample_weight: Optional[torch.Tensor] = None,
        persistence: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        y_daily = targets['daily_target'].float()
        pred_daily = out['daily_flow'].float()
        if sample_weight is not None and sample_weight.ndim == 2:
            loss_d = torch_model.compute_point_loss(
                y_daily, pred_daily,
                sample_weights=sample_weight.float(),
                loss_type='huber',
                huber_delta=self.huber_delta,
                underpredict_weight=self.underpredict_weight,
            )
        elif self.underpredict_weight != 1.0:
            sw_2d = (sample_weight.float().unsqueeze(1).expand(-1, pred_daily.size(1))
                     if sample_weight is not None else None)
            loss_d = torch_model.compute_point_loss(
                y_daily, pred_daily,
                sample_weights=sw_2d,
                loss_type='huber',
                huber_delta=self.huber_delta,
                underpredict_weight=self.underpredict_weight,
            )
        else:
            per_d = F.huber_loss(pred_daily, y_daily, reduction='none', delta=self.huber_delta).mean(dim=(1, 2))
            loss_d = self._weighted_mean(per_d, sample_weight)
        total = loss_d
        metrics = {'daily_loss': float(loss_d.detach().cpu())}

        if self.peak_loss_weight > 0.0:
            loss_pk = torch_model.compute_peak_loss(
                y_daily, pred_daily,
                persistence=(persistence.float() if persistence is not None else None),
                huber_delta=self.huber_delta,
                underpredict_weight=self.underpredict_weight,
            )
            total = total + self.peak_loss_weight * loss_pk
            metrics['peak_loss'] = float(loss_pk.detach().cpu())

        if self.quantiles is not None and 'daily_quantiles' in out:
            q_t = self.quantiles.to(pred_daily.device, pred_daily.dtype)
            err_d = y_daily.unsqueeze(-1) - out['daily_quantiles'].float()
            per_qd = torch.maximum(q_t * err_d, (q_t - 1.0) * err_d).mean(dim=(1, 2, 3))
            lq_d = self._weighted_mean(per_qd, sample_weight)
            total = total + self.quantile_weight * lq_d
            metrics['daily_pinball'] = float(lq_d.detach().cpu())

        # Masked Clock 3 Hourly Loss (strictly zero gradient when hourly_mask == 0!)
        h_mask = targets.get('hourly_mask')
        if h_mask is not None and 'hourly_target' in targets:
            h_w = h_mask.to(pred_daily.dtype)
            if sample_weight is not None:
                sw1 = sample_weight.mean(dim=-1) if sample_weight.ndim == 2 else sample_weight
                h_w = h_w * sw1.to(pred_daily.dtype)
            denom = h_w.sum()
            if float(denom.detach().cpu()) > 0.0:
                y_h = targets['hourly_target'].float()
                p_h = out['hourly_flow'].float()
                per_h = F.huber_loss(p_h, y_h, reduction='none', delta=self.huber_delta).mean(dim=(1, 2))
                loss_h = (per_h * h_w).sum() / (denom + 1e-8)
                total = total + self.hourly_weight * loss_h
                metrics['hourly_loss'] = float(loss_h.detach().cpu())

                if self.quantiles is not None and 'hourly_quantiles' in out:
                    q_t = self.quantiles.to(p_h.device, p_h.dtype)
                    err = y_h.unsqueeze(-1) - out['hourly_quantiles'].float()
                    pin = torch.maximum(q_t * err, (q_t - 1.0) * err).mean(dim=(1, 2, 3))
                    lq_h = (pin * h_w).sum() / (denom + 1e-8)
                    total = total + self.hourly_weight * self.quantile_weight * lq_h
                    metrics['hourly_pinball'] = float(lq_h.detach().cpu())

                # Daily mass-consistency penalty over Days 1..4 (hours 0..95)
                n_days_h = p_h.size(1) // 24
                if n_days_h > 0 and self.mass_consistency_weight > 0.0:
                    h_day_mean = p_h[:, :n_days_h * 24, 0].view(p_h.size(0), n_days_h, 24).mean(dim=-1)
                    d_ref = pred_daily[:, :n_days_h, :].mean(dim=-1)
                    per_mc = F.huber_loss(h_day_mean, d_ref, reduction='none', delta=0.25).mean(dim=1)
                    loss_mc = (per_mc * h_w).sum() / (denom + 1e-8)
                    total = total + self.mass_consistency_weight * loss_mc
                    metrics['mass_consistency_loss'] = float(loss_mc.detach().cpu())

        # Masked Tail Diurnal Envelope Loss
        t_mask = targets.get('tail_diurnal_mask')
        if t_mask is not None and 'tail_diurnal_target' in targets and 'tail_diurnal' in out:
            tm = t_mask.to(pred_daily.dtype)
            t_den = tm.sum()
            if float(t_den.detach().cpu()) > 0.0:
                per_t = F.huber_loss(
                    out['tail_diurnal'].float(), targets['tail_diurnal_target'].float(),
                    reduction='none', delta=0.25,
                ).mean(dim=-1)  # (B, tail_days)
                loss_t = (per_t * tm).sum() / (t_den + 1e-8)
                total = total + self.tail_weight * loss_t
                metrics['tail_diurnal_loss'] = float(loss_t.detach().cpu())

        # Soft Hydro-MoE load-balance penalty (KL from uniform expert usage across batch)
        if 'moe_weights' in out and self.moe_balance_weight > 0.0:
            avg_w = out['moe_weights'].float().mean(dim=0).clamp_min(1e-6)
            uniform = 1.0 / float(avg_w.numel())
            lb_loss = (avg_w * torch.log(avg_w / uniform)).sum()
            total = total + self.moe_balance_weight * lb_loss
            metrics['moe_balance_loss'] = float(lb_loss.detach().cpu())

        metrics['total_loss'] = float(total.detach().cpu())
        return total, metrics


def save_triple_clock_checkpoint(
    net: nn.Module,
    path: str,
    extra_meta: Optional[dict] = None,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if isinstance(net, TripleClockEnsemble):
        payload = {
            'is_ensemble': True,
            'config': net.config,
            'member_configs': [m.config for m in net.members],
            'member_states': [m.state_dict() for m in net.members],
            'meta': extra_meta or {},
        }
    else:
        payload = {
            'is_ensemble': False,
            'config': net.config,
            'state_dict': net.state_dict(),
            'meta': extra_meta or {},
        }
    torch.save(payload, path)


def load_triple_clock_checkpoint(path: str, map_location: str = 'cpu') -> nn.Module:
    payload = torch.load(path, map_location=map_location, weights_only=False)

    def _build(cfg: dict) -> TripleClockHydroModel:
        c = dict(cfg)
        c.pop('model_type', None)
        c.pop('ensemble_size', None)
        return TripleClockHydroModel(**c)

    if payload.get('is_ensemble'):
        members = []
        for cfg, sd in zip(payload['member_configs'], payload['member_states']):
            m = _build(cfg)
            m.load_state_dict(sd)
            m.eval()
            members.append(m)
        ens = TripleClockEnsemble(members)
        ens.eval()
        return ens
    net = _build(payload['config'])
    net.load_state_dict(payload['state_dict'])
    net.eval()
    return net
