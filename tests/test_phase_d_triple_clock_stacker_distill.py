"""
Phase D verification suite:
  1. Hourly windowing & mixed hourly + daily-only anchor alignment
  2. Triple-Clock MTS-LSTM + 4-expert Soft Hydro-MoE + masked multi-task &
     mass-consistency loss + exact mass-conserving diurnal tail synthesizer
  3. Level-1C Tabular GBDT Specialist + leak-free out-of-fold CV predictions
  4. Level-2 Meta-Stacker (masked convex specialist dropout, conformal bands,
     and fusion.blend_forecasts integration)
  5. Teacher Ensemble -> Compact Student Knowledge Distillation + ONNX Runtime
     (< 1e-4 parity) & CoreML 8+ iOS18 FP16 native rolled `mil.lstm` export
  6. `rtx6000_global_triple_clock` config profile resolution
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_ROOT = os.path.join(REPO_ROOT, 'openFlowML')
if ML_ROOT not in sys.path:
    sys.path.insert(0, ML_ROOT)


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _has_coreml() -> bool:
    try:
        import coremltools  # noqa: F401
        return True
    except ImportError:
        return False


def _has_ort() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _synthetic_triple_clock_batch(n: int = 24, seed: int = 0):
    """Build deterministic synthetic Triple-Clock inputs + targets (50% hourly, 50% daily-only)."""
    rng = np.random.default_rng(seed)
    enc = rng.normal(0.0, 0.6, size=(n, 60, 12)).astype('float32')
    dec = rng.normal(0.0, 0.6, size=(n, 14, 8)).astype('float32')
    pers = rng.normal(0.2, 0.4, size=(n, 2)).astype('float32')
    stat = rng.normal(0.0, 1.0, size=(n, 14)).astype('float32')
    seas = rng.normal(0.0, 0.5, size=(n, 36, 6)).astype('float32')

    h_enc = rng.normal(0.0, 0.5, size=(n, 72, 8)).astype('float32')
    h_dec = rng.normal(0.0, 0.5, size=(n, 96, 8)).astype('float32')
    h_pers = pers[:, :1].copy()

    # Smooth physically plausible targets linked to persistence + decoder forcing
    trend = 0.15 * np.cumsum(dec[:, :, 0], axis=1) / 14.0
    y_daily = np.stack([pers[:, 0:1] + trend, pers[:, 1:2] + trend + 0.05], axis=-1).astype('float32')

    h_trend = np.repeat(trend[:, :4], 24, axis=1)
    diur_wave = 0.08 * np.sin(2.0 * np.pi * np.arange(96, dtype='float32') / 24.0)[None, :]
    y_hourly = (h_pers + h_trend + diur_wave)[:, :, None].astype('float32')

    h_mask = np.zeros((n,), dtype='float32')
    h_mask[: n // 2] = 1.0
    # Daily-only half gets zero hourly inputs/targets
    h_enc[n // 2 :] = 0.0
    h_dec[n // 2 :] = 0.0
    h_pers[n // 2 :] = 0.0
    y_hourly[n // 2 :] = 0.0

    tail_tgt = np.zeros((n, 10, 3), dtype='float32')
    tail_tgt[:, :, 0] = 0.12
    tail_tgt[:, :, 1] = 0.866
    tail_tgt[:, :, 2] = 0.5
    tail_mask = np.broadcast_to(h_mask[:, None], (n, 10)).copy()

    inputs = {
        'encoder_input': enc,
        'decoder_input': dec,
        'persistence_input': pers,
        'static_input': stat,
        'seasonal_input': seas,
        'hourly_encoder_input': h_enc,
        'hourly_decoder_input': h_dec,
        'hourly_persistence_input': h_pers,
    }
    targets = {
        'daily_target': y_daily,
        'hourly_target': y_hourly,
        'hourly_mask': h_mask,
        'tail_diurnal_target': tail_tgt,
        'tail_diurnal_mask': tail_mask,
    }
    return inputs, targets


def test_phase_d_hourly_windowing_mixed_hourly_and_daily_only():
    import hourly_windowing as hw

    # Station A has 25 days of contiguous UTC hourly flow + weather
    times = pd.date_range('2025-05-01 00:00', periods=25 * 24, freq='h', tz='UTC')
    hrs = np.arange(len(times), dtype=float)
    flow = 500.0 + 80.0 * np.sin(2.0 * np.pi * hrs / 24.0) + 0.5 * hrs
    raw_h = pd.DataFrame({
        'time_utc': times,
        'flow_cfs': flow,
        'precip_h': np.where(hrs % 12 == 0, 2.0, 0.0),
        'temp_h': 10.0 + 6.0 * np.sin(2.0 * np.pi * (hrs - 6.0) / 24.0),
        'srad_h': np.maximum(0.0, 600.0 * np.sin(2.0 * np.pi * (hrs - 6.0) / 24.0)),
    })
    idx_a = hw.build_station_hourly_index(raw_h, flow_scaler={'mean': 6.0, 'scale': 1.0})
    assert len(idx_a) == 25 * 24
    assert list(idx_a.columns[:6]) == ['q_hourly', 'precip_h', 'temp_h', 'srad_h', 'upstream_h', 'upstream_h_known']

    # Align 2 anchors: Station A (hourly) + Station B (daily-only Caravan basin, absent from hourly_by_site)
    aligned = hw.align_hourly_to_daily_anchors(
        site_ids=['USGS:09070500', 'CARAVAN:camelscl_10704002'],
        anchor_dates=[pd.Timestamp('2025-05-08'), pd.Timestamp('2025-05-08')],
        hourly_by_site={'USGS:09070500': idx_a},
        encoder_hours=72,
        decoder_hours=96,
        tail_days=10,
    )
    assert aligned['hourly_encoder_input'].shape == (2, 72, 8)
    assert aligned['hourly_decoder_input'].shape == (2, 96, 8)
    assert aligned['hourly_target'].shape == (2, 96, 1)
    assert aligned['hourly_mask'].tolist() == [1.0, 0.0]
    assert np.all(aligned['hourly_encoder_input'][1] == 0.0)
    # Tail diurnal targets populated for hourly station A over Days 5..14
    assert aligned['tail_diurnal_mask'][0].sum() >= 8.0
    assert aligned['tail_diurnal_mask'][1].sum() == 0.0
    assert np.isfinite(aligned['hourly_persistence_input'][0, 0])


@pytest.mark.skipif(not _has_torch(), reason='PyTorch not installed')
def test_phase_d_triple_clock_hydro_moe_masked_gradients_and_mass_conservation():
    import torch
    import triple_clock_model as tcm

    inputs, targets = _synthetic_triple_clock_batch(n=8, seed=1)
    net = tcm.TripleClockHydroModel(
        encoder_features=12,
        decoder_features=8,
        target_features=2,
        static_features=14,
        seasonal_features=6,
        seasonal_steps=36,
        hourly_encoder_features=8,
        hourly_decoder_features=8,
        lstm_units=32,
        seasonal_units=16,
        hourly_units=24,
        use_hydro_moe=True,
        num_experts=4,
    )
    crit = tcm.TripleClockLoss(quantiles=net.quantiles)

    # 1) Pure daily-only batch (hourly_mask == 0 everywhere) -> EXACT ZERO grad on hourly_head!
    t_in = {k: torch.from_numpy(v) for k, v in inputs.items()}
    t_tgt_daily_only = {k: torch.from_numpy(v.copy()) for k, v in targets.items()}
    t_tgt_daily_only['hourly_mask'].zero_()
    t_tgt_daily_only['tail_diurnal_mask'].zero_()

    net.zero_grad()
    out = net(t_in)
    assert out['daily_flow'].shape == (8, 14, 2)
    assert out['daily_quantiles'].shape == (8, 14, 2, 5)
    assert out['hourly_flow'].shape == (8, 96, 1)
    assert out['hourly_quantiles'].shape == (8, 96, 1, 5)
    assert out['tail_diurnal'].shape == (8, 10, 3)
    assert out['moe_weights'].shape == (8, 4)

    # Non-crossing quantiles & convex MoE weights
    dq = out['daily_quantiles'].detach().numpy()
    hq = out['hourly_quantiles'].detach().numpy()
    assert (np.diff(dq, axis=-1) >= -1e-6).all()
    assert (np.diff(hq, axis=-1) >= -1e-6).all()
    np.testing.assert_allclose(out['moe_weights'].sum(dim=-1).detach().numpy(), 1.0, atol=1e-5)

    loss_daily_only, m0 = crit(out, t_tgt_daily_only)
    loss_daily_only.backward()
    assert net.hourly_head.weight.grad is None or float(net.hourly_head.weight.grad.abs().max()) == 0.0
    assert float(net.daily_encoder.weight_ih_l0.grad.abs().max()) > 0.0

    # 2) Mixed batch with hourly_mask == 1 on half -> non-zero Clock 3 + mass-consistency grad!
    net.zero_grad()
    t_tgt_mixed = {k: torch.from_numpy(v) for k, v in targets.items()}
    out2 = net(t_in)
    loss_mixed, m1 = crit(out2, t_tgt_mixed)
    loss_mixed.backward()
    assert 'hourly_loss' in m1 and 'mass_consistency_loss' in m1
    assert float(net.hourly_head.weight.grad.abs().max()) > 0.0

    # 3) Exact daily mass conservation of tail diurnal synthesizer (Hours 96..336)
    daily_tail = np.array([[250.0, 400.0, 1200.0, 80.0, 15.0, 500.0, 620.0, 310.0, 290.0, 280.0]])
    diur = out2['tail_diurnal'][:1].detach().numpy()
    h_tail = tcm.synthesize_tail_hourly(daily_tail, diur)
    assert h_tail.shape == (1, 240)
    assert (h_tail >= 0.0).all()
    recomputed_daily = h_tail.reshape(1, 10, 24).mean(axis=-1)
    np.testing.assert_allclose(recomputed_daily, daily_tail, rtol=1e-5, atol=1e-5)


def test_phase_d_level1c_tabular_gbdt_specialist_oof_and_roundtrip(tmp_path):
    import tabular_specialist as ts

    inputs, targets = _synthetic_triple_clock_batch(n=60, seed=5)
    oof, model = ts.fit_oof_gbdt_predictions(
        inputs['encoder_input'],
        inputs['decoder_input'],
        inputs['persistence_input'],
        targets['daily_target'],
        inputs['static_input'],
        n_folds=3,
        max_iter=40,
    )
    assert oof.shape == (60, 14)
    assert np.isfinite(oof).all()
    assert model.backend in ('lightgbm', 'sklearn_hgb')

    # Save & reload exact parity
    p = str(tmp_path / 'gbdt.pkl')
    model.save(p)
    reloaded = ts.TabularGBDTSpecialist.load(p)
    pred1 = model.predict(inputs['encoder_input'][:5], inputs['decoder_input'][:5],
                          inputs['persistence_input'][:5], inputs['static_input'][:5])
    pred2 = reloaded.predict(inputs['encoder_input'][:5], inputs['decoder_input'][:5],
                             inputs['persistence_input'][:5], inputs['static_input'][:5])
    np.testing.assert_allclose(pred1, pred2, atol=1e-6)


@pytest.mark.skipif(not _has_torch(), reason='PyTorch not installed')
def test_phase_d_level2_meta_stacker_masked_dropout_and_fusion_integration(tmp_path):
    import fusion
    import meta_stacker as ms
    import routing

    rng = np.random.default_rng(19)
    n, t = 120, 14
    y_true = rng.normal(5.0, 0.8, size=(n, t)).astype('float32')
    # L1A Neural is strong everywhere; L1B Routing is sharp on leads 0..2 then drifts;
    # L1C GBDT has small bias; L1D Prior is noisy on half of samples
    l1_preds = np.zeros((n, t, 4), dtype='float32')
    lead_frac = np.linspace(0.0, 1.0, t, dtype='float32')[None, :]
    l1_preds[:, :, 0] = y_true + rng.normal(0.0, 0.08, size=(n, t))
    l1_preds[:, :, 1] = y_true + rng.normal(0.0, 0.03 + 0.40 * lead_frac, size=(n, t))
    l1_preds[:, :, 2] = y_true + rng.normal(0.0, 0.12, size=(n, t))
    l1_preds[:, :, 3] = y_true + rng.normal(0.15, 0.25, size=(n, t))

    l1_mask = np.ones((n, t, 4), dtype='float32')
    l1_mask[::2, :, 1] = 0.0   # headwater / Chile rivers with no upstream router
    l1_mask[::3, :, 3] = 0.0   # missing external prior

    net, stats = ms.fit_meta_stacker(l1_preds, l1_mask, y_true, epochs=80, seed=42)
    assert stats['cal_coverage'] >= 0.70
    assert stats['cal_mae'] < 0.20

    # Verify masked specialist gets EXACT 0.0 weight and active weights sum to 1.0
    test_p = l1_preds[:4].copy()
    test_p[:, :, 1] = 999.0   # poison unavailable routing channel to prove zero leakage!
    test_m = np.array([[[1.0, 0.0, 1.0, 0.0]] * t] * 4, dtype='float32')
    out = ms.predict_meta_stacker(net, test_p, test_m)
    assert np.all(out['fused_weights'][:, :, 1] == 0.0)
    assert np.all(out['fused_weights'][:, :, 3] == 0.0)
    np.testing.assert_allclose(out['fused_weights'].sum(axis=-1), 1.0, atol=1e-5)
    assert np.isfinite(out['fused_pred']).all()
    assert (out['fused_pred'] < 20.0).all()  # 999.0 poisoned channel completely ignored
    assert (out['fused_quantiles'][:, :, 0] <= out['fused_quantiles'][:, :, 1]).all()
    assert (out['fused_quantiles'][:, :, 1] <= out['fused_quantiles'][:, :, 2]).all()

    # Save/load roundtrip
    mp = str(tmp_path / 'meta.pt')
    ms.save_meta_stacker(net, mp)
    net2 = ms.load_meta_stacker(mp)
    out2 = ms.predict_meta_stacker(net2, test_p, test_m)
    np.testing.assert_allclose(out['fused_pred'], out2['fused_pred'], atol=1e-6)

    # Wire into fusion.blend_forecasts cleanly
    grid = pd.date_range('2025-06-01 00:00', periods=48 + 72, freq='h', tz='UTC')
    inow = 48
    base = np.full(len(grid), 400.0)
    ef = routing.EnsembleForecast(central=base, low=base * 0.85, high=base * 1.15, members=base[None, :])
    ml_dates = pd.date_range('2025-06-03', periods=5, freq='D')
    ml_df = pd.DataFrame({
        'Date': ml_dates,
        'min_cfs': [410.0, 450.0, 500.0, 480.0, 440.0],
        'max_cfs': [430.0, 470.0, 520.0, 500.0, 460.0],
        'min_q05_cfs': [350.0, 380.0, 420.0, 400.0, 370.0],
        'max_q05_cfs': [360.0, 390.0, 430.0, 410.0, 380.0],
        'min_q95_cfs': [490.0, 540.0, 610.0, 580.0, 530.0],
        'max_q95_cfs': [510.0, 560.0, 630.0, 600.0, 550.0],
    })
    blended = fusion.blend_forecasts(grid, inow, ef, ml_df, 'America/Denver', meta_stacker=net)
    assert blended is not None
    assert blended['central'].shape == (len(grid),)
    assert (blended['low'][inow:] <= blended['central'][inow:] + 1e-6).all()
    assert (blended['central'][inow:] <= blended['high'][inow:] + 1e-6).all()


@pytest.mark.skipif(not _has_torch(), reason='PyTorch not installed')
def test_phase_d_teacher_student_distillation_and_onnx_coreml_export(tmp_path):
    import distill
    import export_torch
    import meta_stacker as ms
    import triple_clock_model as tcm

    tr_in, tr_tgt = _synthetic_triple_clock_batch(n=20, seed=11)
    va_in, va_tgt = _synthetic_triple_clock_batch(n=8, seed=12)

    teacher_kwargs = dict(
        encoder_features=12,
        decoder_features=8,
        target_features=2,
        static_features=14,
        seasonal_features=6,
        seasonal_steps=36,
        hourly_encoder_features=8,
        hourly_decoder_features=8,
        lstm_units=48,
        seasonal_units=16,
        hourly_units=32,
        use_hydro_moe=True,
        num_experts=4,
    )
    m1, _ = distill.fit_triple_clock_member(tr_in, tr_tgt, teacher_kwargs, epochs=2, batch_size=10, seed=1)
    m2, _ = distill.fit_triple_clock_member(tr_in, tr_tgt, teacher_kwargs, epochs=2, batch_size=10, seed=2)
    teacher = tcm.TripleClockEnsemble([m1, m2])

    # Save & reload teacher ensemble checkpoint
    t_path = str(tmp_path / 'teacher.pt')
    tcm.save_triple_clock_checkpoint(teacher, t_path)
    teacher_loaded = tcm.load_triple_clock_checkpoint(t_path)
    assert isinstance(teacher_loaded, tcm.TripleClockEnsemble)

    # Knowledge-distill Teacher Ensemble -> ONE compact non-MoE Student
    student, kd_stats = distill.distill_teacher_to_student(
        teacher_loaded,
        tr_in,
        tr_tgt,
        val_inputs=va_in,
        val_targets=va_tgt,
        student_lstm_units=32,
        student_seasonal_units=16,
        student_hourly_units=24,
        epochs=4,
        batch_size=10,
    )
    assert not student.use_hydro_moe
    assert np.isfinite(kd_stats['teacher_student_daily_mae'])
    assert np.isfinite(kd_stats['teacher_student_hourly_mae'])
    assert kd_stats.get('daily_conformal_cov', 0.0) >= 0.70
    assert kd_stats.get('hourly_conformal_cov', 0.0) >= 0.70

    s_path = str(tmp_path / 'OpenFlowStudent.pt')
    tcm.save_triple_clock_checkpoint(student, s_path)

    # Export Triple-Clock Student -> ONNX + verify < 1e-4 ORT parity on ALL 5 outputs
    if _has_ort():
        onnx_info = export_torch.export_triple_clock_onnx(s_path, str(tmp_path), verify_parity=True)
        assert os.path.exists(onnx_info['onnx_path'])
        assert onnx_info['parity_max_abs_diff'] < 1e-4
        assert set(onnx_info['output_names']) == {
            'daily_flow', 'hourly_flow', 'tail_diurnal', 'daily_quantiles', 'hourly_quantiles',
        }

    # Export Triple-Clock Student -> CoreML 8+ iOS18 FP16 with native rolled `mil.lstm` ops
    if _has_coreml():
        cm_info = export_torch.export_triple_clock_coreml(s_path, str(tmp_path), ios_target='iOS18', fp16=True)
        assert os.path.exists(cm_info['zip_path'])
        # 5 native rolled LSTMs: seasonal + daily_enc + daily_dec + hourly_enc + hourly_dec
        assert cm_info['rolled_lstm_ops'] == 5
        assert cm_info['zip_size_bytes'] < 3 * 1024 * 1024  # compact < 3 MB FP16!

    # Export Level-2 MetaStackerNet -> ONNX + CoreML 8+ iOS18 FP16 (< 100 KB)
    meta_net = ms.MetaStackerNet(num_specialists=4, context_dim=5, hidden_dim=32, max_steps=14)
    if _has_ort():
        m_onnx = export_torch.export_meta_onnx(meta_net, str(tmp_path), verify_parity=True)
        assert m_onnx['parity_max_abs_diff'] < 1e-4
        assert m_onnx['size_bytes'] < 100 * 1024
    if _has_coreml():
        m_cm = export_torch.export_meta_coreml(meta_net, str(tmp_path), ios_target='iOS18', fp16=True)
        assert os.path.exists(m_cm['zip_path'])
        assert m_cm['zip_size_bytes'] < 100 * 1024


def test_phase_c_d_global_triple_clock_profile_resolution():
    import config as openflow_config

    prof = openflow_config.resolve_profile('rtx6000_global_triple_clock')
    assert prof['backend'] == 'torch'
    assert prof['feature_set'] == 'distilled'
    assert prof['static_schema'] == 'global'
    assert prof['prior_source'] == 'glofas'
    assert prof['triple_clock'] is True
    assert prof['hydro_moe'] is True
    assert prof['distill_student'] is True
    assert prof['lstm_units'] == 384
    assert prof['student_lstm_units'] == 128

    env = openflow_config.profile_to_env(prof)
    assert env['OPENFLOW_STATIC_SCHEMA'] == 'global'
    assert env['OPENFLOW_PRIOR_SOURCE'] == 'glofas'
    assert env['OPENFLOW_TRIPLE_CLOCK'] == '1'
    assert env['OPENFLOW_HYDRO_MOE'] == '1'
    assert env['OPENFLOW_DISTILL_STUDENT'] == '1'
