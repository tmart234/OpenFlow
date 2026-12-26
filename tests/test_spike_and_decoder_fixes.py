import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "openFlowML"))

import config as of_config
import distill
import torch_model
import windowing
from data import curate_regional_sites as crs


def test_compute_peak_loss_asymmetry_steady_gating_and_timing_gradient():
    # Window peaks strongly on day 6 (index 5), persistence = 0.0
    y_true = torch.zeros((2, 14, 2), dtype=torch.float32)
    y_true[0, 5, :] = 1.5  # rising storm/snowmelt window
    y_true[1, :, :] = -0.1  # receding/steady baseflow window
    pers = torch.zeros((2, 2), dtype=torch.float32)

    # Under-predicting the peak must cost strictly more than over-predicting by the same amount
    y_under = y_true.clone()
    y_under[0, 5, :] = 1.0
    y_over = y_true.clone()
    y_over[0, 5, :] = 2.0

    l_under = torch_model.compute_peak_loss(
        y_true, y_under, persistence=pers, huber_delta=0.5, underpredict_weight=1.8
    )
    l_over = torch_model.compute_peak_loss(
        y_true, y_over, persistence=pers, huber_delta=0.5, underpredict_weight=1.8
    )
    assert l_under.item() > l_over.item() * 1.5

    # Purely steady/receding batch must have zero peak loss & zero upward gradient
    y_steady = torch.full((4, 14, 2), -0.05, dtype=torch.float32)
    y_pred_steady = torch.zeros((4, 14, 2), dtype=torch.float32, requires_grad=True)
    l_steady = torch_model.compute_peak_loss(y_steady, y_pred_steady, persistence=torch.zeros((4, 2)))
    assert l_steady.item() == pytest.approx(0.0, abs=1e-7)
    l_steady.backward()
    assert torch.all(y_pred_steady.grad == 0.0)

    # Timing-aligned local peak term must send gradient to day 5 (true peak), not only day 0
    y_flat = torch.zeros((1, 14, 2), dtype=torch.float32)
    y_flat[0, 0, :] = 0.02  # slightly higher on day 0 than day 5
    y_flat.requires_grad_(True)
    l_rise = torch_model.compute_peak_loss(
        y_true[:1], y_flat, persistence=pers[:1], sample_weights=torch.ones((1, 14))
    )
    l_rise.backward()
    # Gradient at the true peak day (index 5) must be strictly negative (pushing pred UP)
    assert float(y_flat.grad[0, 5, 0].item()) < -0.05


def test_point_loss_default_delta_not_l1_saturated():
    # At err = 0.25 (inside delta=0.5 quadratic zone), doubling error from 0.2 to 0.4
    # should increase loss by ~4x (quadratic), not ~2x (L1 saturation at old delta=0.05).
    y0 = torch.zeros((1, 1, 1))
    l_small = torch_model.compute_point_loss(y0 + 0.2, y0, loss_type="huber")
    l_big = torch_model.compute_point_loss(y0 + 0.4, y0, loss_type="huber")
    assert l_big.item() / l_small.item() == pytest.approx(4.0, rel=1e-4)

    # Asymmetric Huber penalizes under-prediction strictly more than over-prediction
    la_under = torch_model.compute_point_loss(y0 + 0.5, y0, loss_type="asymmetric_huber", underpredict_weight=1.6)
    la_over = torch_model.compute_point_loss(y0 - 0.5, y0, loss_type="asymmetric_huber", underpredict_weight=1.6)
    assert la_under.item() == pytest.approx(1.6 * la_over.item(), rel=1e-4)


def test_prune_dead_features_checks_forecast_table_coverage_and_nan_fallback():
    enc = list(windowing.DISTILLED_ENCODER_FEATURES)
    dec = list(windowing.DISTILLED_DECODER_FEATURES)
    assert "delta_swe_mid" in enc and "delta_swe_high" in enc

    # Sparse / all-NaN forecast_table drops intermodel spread columns automatically
    sparse_fc = pd.DataFrame({
        "site_id": ["USGS:1"] * 20,
        "issue_date": pd.date_range("2024-01-01", periods=20),
        "lead_day": np.ones(20, dtype=int),
        "fc_TMIN": np.linspace(0, 100, 20),
        "fc_TMAX": np.linspace(50, 150, 20),
        "fc_precipitation": np.linspace(0, 5, 20),
        "precip_spread_intermodel": [np.nan] * 19 + [1.2],  # only 5% populated (< 15%)
        "temp_spread_intermodel": [np.nan] * 20,
    })
    _, dec_pruned, dropped = windowing.prune_dead_features(
        enc, dec, scalers=None, real_forecast_training=True,
        forecast_table=sparse_fc, min_forecast_coverage=0.15,
    )
    assert "precip_spread_intermodel" not in dec_pruned
    assert "temp_spread_intermodel" not in dec_pruned
    assert "precip_spread_intermodel" in dropped
    assert "temp_spread_intermodel" in dropped

    # When backed by populated GEFS ensemble spread, intermodel columns are retained
    backed_fc = sparse_fc.copy()
    backed_fc["precip_ens_std"] = np.linspace(0.2, 3.0, 20)
    backed_fc["temp_ens_std"] = np.linspace(5.0, 25.0, 20)
    _, dec_kept, _ = windowing.prune_dead_features(
        enc, dec, scalers=None, real_forecast_training=True,
        forecast_table=backed_fc, min_forecast_coverage=0.15,
    )
    assert "precip_spread_intermodel" in dec_kept
    assert "temp_spread_intermodel" in dec_kept

    # apply_reforecast_to_window falls back from NaN precip_spread_intermodel to finite precip_ens_std
    dec_arr = np.zeros((3, len(dec)), dtype=float)
    issue = pd.Timestamp("2020-05-01")
    lookup = {
        (issue, 1): {
            "fc_TMIN": 20.0,
            "fc_TMAX": 140.0,
            "fc_precipitation": 5.0,
            "precip_ens_std": 2.5,
            "temp_ens_std": 15.0,
            "precip_spread_intermodel": float("nan"),
            "temp_spread_intermodel": float("nan"),
        }
    }
    scalers = {
        "temp_mean": {"mean": 5.0, "scale": 10.0, "transform": "identity"},
        "temp_range": {"mean": 10.0, "scale": 5.0, "transform": "identity"},
        "rain_near": {"mean": 0.3, "scale": 0.7, "transform": "log1p"},
        "rain_far": {"mean": 0.3, "scale": 0.7, "transform": "log1p"},
        "snow_basin": {"mean": 0.1, "scale": 0.4, "transform": "log1p"},
        "precipitation": {"mean": 0.3, "scale": 0.7, "transform": "log1p"},
        "TMAX": {"mean": 100.0, "scale": 100.0, "transform": "identity"},
    }
    out_dec = windowing.apply_reforecast_to_window(
        dec_arr, issue, lookup, scalers, dec_features=dec, mask_unreplaced_observed=False
    )
    assert out_dec[0, dec.index("precip_spread_intermodel")] > 0.0
    assert out_dec[0, dec.index("temp_spread_intermodel")] > 0.0


def test_rtx6000_ada_profile_spike_loss_and_curate_dry_filter():
    prof = of_config.resolve_profile("rtx6000_ada_torch")
    env = of_config.profile_to_env(prof)
    assert env["OPENFLOW_LOSS"] == "asymmetric_huber"
    assert float(env["OPENFLOW_HUBER_DELTA"]) == pytest.approx(0.5)
    assert float(env["OPENFLOW_UNDERPREDICT_WEIGHT"]) == pytest.approx(1.6)
    assert float(env["OPENFLOW_PEAK_LOSS_WEIGHT"]) == pytest.approx(0.4)
    assert float(env["OPENFLOW_EVENT_WEIGHT"]) == pytest.approx(2.0)
    assert float(env["OPENFLOW_LEAD_WEIGHT_POWER"]) == pytest.approx(1.25)
    assert float(env["OPENFLOW_STATION_DROPOUT"]) == pytest.approx(0.15)
    assert int(env["OPENFLOW_STEADY_STRIDE"]) == 1

    # curate_regional_sites rejects ephemeral dry washes via max_dry_frac & name filter
    cands = [
        {"site_id": "USGS:11070500", "state": "CA", "name": "San Jacinto River near Elsinore",
         "huc8": "18070202", "area_km2": 1800.0, "begin_date": "1995-01-01",
         "end_date": "2026-10-01", "count_nu": 11500, "dry_frac": 0.70},
        {"site_id": "USGS:09070500", "state": "CO", "name": "Colorado River near Dotsero, CO",
         "huc8": "14010001", "area_km2": 11300.0, "begin_date": "1995-01-01",
         "end_date": "2026-10-01", "count_nu": 11500, "dry_frac": 0.0},
    ]
    sel = crs.filter_candidates(cands, as_of=pd.Timestamp("2026-10-15"), state_quotas={"CA": 5, "CO": 5})
    assert [r["site_id"] for r in sel] == ["USGS:09070500"]


def test_dual_clock_distillation_with_peak_loss():
    teacher_feats = windowing.append_privileged_encoder_features(list(windowing.DISTILLED_ENCODER_FEATURES))
    student_feats, student_idx = windowing.split_privileged_encoder_features(teacher_feats)
    t_dim, s_dim, d_dim = len(teacher_feats), len(student_feats), 6
    n, enc_d, dec_d = 12, 10, 7
    teacher = torch_model.FlowSeq2SeqModel(
        num_stations=3, num_basins=2,
        encoder_features=t_dim, decoder_features=d_dim, target_features=2,
        encoder_days=enc_d, decoder_days=dec_d, lstm_units=16,
        quantiles=(0.05, 0.5, 0.95),
    )
    rng = np.random.default_rng(19)
    x_all = {
        "encoder_input": rng.normal(size=(n, enc_d, t_dim)).astype(np.float32),
        "decoder_input": rng.normal(size=(n, dec_d, d_dim)).astype(np.float32),
        "persistence_input": np.zeros((n, 2), dtype=np.float32),
        "station_input": rng.integers(1, 3, size=(n,)).astype(np.int64),
        "basin_input": rng.integers(1, 2, size=(n,)).astype(np.int64),
    }
    y_all = rng.normal(0.3, 0.5, size=(n, dec_d, 2)).astype(np.float32)

    class _DS:
        def __len__(self): return n
        def get_batch(self, idxs): return ({k: v[idxs] for k, v in x_all.items()}, y_all[idxs])
        def targets_and_persistence(self): return y_all, x_all["persistence_input"]
        def station_indices(self): return x_all["station_input"]

    ds = _DS()
    student, stats = distill.distill_dual_clock_teacher_to_student(
        teacher, ds, val_ds=ds,
        student_encoder_indices=student_idx,
        student_lstm_units=12,
        epochs=2, batch_size=6, device="cpu",
        loss_type="asymmetric_huber", huber_delta=0.5,
        underpredict_weight=1.6, peak_loss_weight=0.4,
    )
    assert student.config["encoder_features"] == s_dim
    assert np.isfinite(stats["best_val_loss"])
    assert np.isfinite(stats["teacher_student_daily_mae"])


def test_export_torch_manifest_includes_zero_auth_student_and_release_check(tmp_path):
    import json
    import export_torch
    import release_check

    teacher_feats = windowing.append_privileged_encoder_features(list(windowing.DISTILLED_ENCODER_FEATURES))
    student_feats, _ = windowing.split_privileged_encoder_features(teacher_feats)

    (tmp_path / "OpenFlowStudent.onnx").write_bytes(b"fake-student-onnx")
    (tmp_path / "OpenFlowStudent.mlpackage.zip").write_bytes(b"fake-student-coreml")
    (tmp_path / "lstm_model.pt").write_bytes(b"fake-teacher-pt")
    (tmp_path / "scalers.json").write_text("{}")
    (tmp_path / "station_index.json").write_text("{}")
    (tmp_path / "basin_index.json").write_text("{}")
    (tmp_path / "upstream_gauges.json").write_text("{}")
    (tmp_path / "basin_zones.json").write_text("{}")
    (tmp_path / "quality_report.json").write_text(json.dumps({"gate": {"passed": True, "checks": []}}))
    (tmp_path / "training_config.json").write_text(json.dumps({
        "backend": "torch",
        "encoder_days": 60,
        "decoder_days": 14,
        "encoder_features": teacher_feats,
        "teacher_encoder_features": teacher_feats,
        "student_encoder_features": student_feats,
        "decoder_features": list(windowing.DISTILLED_DECODER_FEATURES),
        "target_features": ["Min Flow", "Max Flow"],
        "asymmetric_smap_distill": True,
    }))

    mpath = export_torch.write_manifest(str(tmp_path))
    m = json.loads(open(mpath).read())
    assert m["zero_auth"] is True
    assert m["asymmetric_smap_distill"] is True
    assert "OpenFlowStudent.onnx" in m["files"]
    assert "OpenFlowStudent.mlpackage.zip" in m["files"]
    assert "soil_moisture" not in m["schema"]["encoder_features"]
    assert release_check.problems(str(tmp_path)) == []


def test_archive_forecasts_passes_valid_multimodel_kwargs(tmp_path, monkeypatch):
    from data import archive_forecasts, get_forecast, get_glofas_prior

    seen = {}
    def _fake_mm(lat, lon, days=14, timezone="America/Denver", **kw):
        seen["days"] = days
        seen["timezone"] = timezone
        return pd.DataFrame({
            "Date": ["2026-12-27", "2026-12-28"],
            "TMIN": [0.0, 1.0],
            "TMAX": [10.0, 12.0],
            "precipitation": [2.0, 0.0],
        })
    monkeypatch.setattr(get_forecast, "get_open_meteo_multimodel_forecast", _fake_mm)
    monkeypatch.setattr(get_glofas_prior, "fetch_glofas_live", lambda *a, **k: pd.DataFrame())

    counts = archive_forecasts.archive_live_for_site(
        "DGA:10704002", str(tmp_path), lat=-43.18, lon=-71.87, issue_date="2026-12-26", forecast_days=7,
    )
    assert seen["days"] == 7
    assert counts["multimodel_nwp"] == 2

