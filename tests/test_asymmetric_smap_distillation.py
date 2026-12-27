import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "openFlowML"))

import config as of_config
import distill
import export_torch
import ml_inference
import torch_model
import triple_clock_model as tcm
import windowing


def test_privileged_feature_helpers_with_distilled_set():
    base = list(windowing.DISTILLED_ENCODER_FEATURES)
    assert "soil_moisture" not in base
    assert "sm_observed" not in base

    teacher_feats = windowing.append_privileged_encoder_features(base)
    assert teacher_feats[-len(windowing.PRIVILEGED_TEACHER_FEATURES):] == list(
        windowing.PRIVILEGED_TEACHER_FEATURES
    )
    assert "soil_moisture" in teacher_feats and "sm_observed" in teacher_feats
    # Idempotent
    assert windowing.append_privileged_encoder_features(teacher_feats) == teacher_feats

    student_feats, student_idx = windowing.split_privileged_encoder_features(teacher_feats)
    assert student_feats == base
    assert len(student_idx) == len(base)
    assert [teacher_feats[i] for i in student_idx] == base


def test_triple_clock_asymmetric_smap_distillation():
    teacher_feats = windowing.append_privileged_encoder_features(
        list(windowing.DISTILLED_ENCODER_FEATURES)
    )
    student_feats, student_idx = windowing.split_privileged_encoder_features(teacher_feats)

    n, enc_d, dec_d, s_steps, s_dim, h_in, h_out, tail_d = 12, 10, 7, 4, 8, 24, 12, 5
    t_dim = len(teacher_feats)
    d_dim = 6
    h_enc_dim, h_dec_dim = 5, 4

    teacher = tcm.TripleClockHydroModel(
        encoder_features=t_dim,
        decoder_features=d_dim,
        target_features=2,
        encoder_days=enc_d,
        decoder_days=dec_d,
        static_features=4,
        seasonal_features=s_dim,
        seasonal_steps=s_steps,
        hourly_encoder_features=h_enc_dim,
        hourly_decoder_features=h_dec_dim,
        hourly_encoder_hours=h_in,
        hourly_decoder_hours=h_out,
        tail_days=tail_d,
        lstm_units=16,
        seasonal_units=8,
        hourly_units=8,
        use_hydro_moe=False,
        quantiles=(0.05, 0.5, 0.95),
    )

    rng = np.random.default_rng(7)
    inputs = {
        "encoder_input": rng.normal(size=(n, enc_d, t_dim)).astype(np.float32),
        "decoder_input": rng.normal(size=(n, dec_d, d_dim)).astype(np.float32),
        "persistence_input": rng.normal(size=(n, 2)).astype(np.float32),
        "static_input": rng.normal(size=(n, 4)).astype(np.float32),
        "seasonal_input": rng.normal(size=(n, s_steps, s_dim)).astype(np.float32),
        "hourly_encoder_input": rng.normal(size=(n, h_in, h_enc_dim)).astype(np.float32),
        "hourly_decoder_input": rng.normal(size=(n, h_out, h_dec_dim)).astype(np.float32),
        "hourly_persistence_input": rng.normal(size=(n, 1)).astype(np.float32),
    }
    targets = {
        "daily_target": rng.normal(size=(n, dec_d, 2)).astype(np.float32),
        "hourly_target": rng.normal(size=(n, h_out, 1)).astype(np.float32),
        "hourly_mask": np.ones(n, dtype=np.float32),
        "tail_target": rng.normal(size=(n, tail_d, 2)).astype(np.float32),
    }

    student, stats = distill.distill_teacher_to_student(
        teacher,
        inputs,
        targets,
        val_inputs=inputs,
        val_targets=targets,
        student_encoder_indices=student_idx,
        student_lstm_units=12,
        student_seasonal_units=8,
        student_hourly_units=8,
        epochs=2,
        batch_size=6,
        device="cpu",
    )

    assert student.config["encoder_features"] == len(student_feats)
    assert (
        student.config["encoder_features"]
        == teacher.config["encoder_features"] - len(windowing.PRIVILEGED_TEACHER_FEATURES)
    )
    assert "best_val_loss" in stats
    assert np.isfinite(stats["teacher_student_daily_mae"])


def test_dual_clock_asymmetric_smap_distillation_and_zero_auth_routing(tmp_path, monkeypatch):
    teacher_feats = windowing.append_privileged_encoder_features(
        list(windowing.DISTILLED_ENCODER_FEATURES)
    )
    student_feats, student_idx = windowing.split_privileged_encoder_features(teacher_feats)
    t_dim, s_dim, d_dim = len(teacher_feats), len(student_feats), 6
    n, enc_d, dec_d = 16, 10, 7

    teacher = torch_model.FlowSeq2SeqModel(
        num_stations=3,
        num_basins=2,
        encoder_features=t_dim,
        decoder_features=d_dim,
        target_features=2,
        encoder_days=enc_d,
        decoder_days=dec_d,
        lstm_units=16,
        quantiles=(0.05, 0.5, 0.95),
    )

    rng = np.random.default_rng(11)
    x_all = {
        "encoder_input": rng.normal(size=(n, enc_d, t_dim)).astype(np.float32),
        "decoder_input": rng.normal(size=(n, dec_d, d_dim)).astype(np.float32),
        "persistence_input": rng.normal(size=(n, 2)).astype(np.float32),
        "station_input": rng.integers(1, 3, size=(n, 1)).astype(np.int64),
        "basin_input": rng.integers(1, 2, size=(n, 1)).astype(np.int64),
    }
    y_all = rng.normal(size=(n, dec_d, 2)).astype(np.float32)

    class _DummyDS:
        def __len__(self):
            return n
        def get_batch(self, indices):
            return ({k: v[indices] for k, v in x_all.items()}, y_all[indices])
        def targets_and_persistence(self):
            return y_all, x_all["persistence_input"]
        def station_indices(self):
            return x_all["station_input"].reshape(-1)

    ds = _DummyDS()
    student, stats = distill.distill_dual_clock_teacher_to_student(
        teacher,
        ds,
        val_ds=ds,
        student_encoder_indices=student_idx,
        student_lstm_units=12,
        epochs=2,
        batch_size=8,
        device="cpu",
    )
    assert student.config["encoder_features"] == s_dim
    assert np.isfinite(stats["teacher_student_daily_mae"])

    # Persist Teacher + Student checkpoints & verify ONNX export + zero-auth routing
    torch_model.save_checkpoint(teacher, str(tmp_path / "lstm_model.pt"))
    torch_model.save_checkpoint(teacher, str(tmp_path / "OpenFlowTeacher.pt"))
    torch_model.save_checkpoint(student, str(tmp_path / "OpenFlowStudent.pt"))

    onnx_info = export_torch.export_onnx(
        str(tmp_path / "OpenFlowStudent.pt"),
        str(tmp_path),
        onnx_name=export_torch.STUDENT_ONNX_NAME,
        verify_parity=True,
    )
    assert (tmp_path / export_torch.STUDENT_ONNX_NAME).exists()

    # Write minimal inference JSONs
    (tmp_path / "scalers.json").write_text(json.dumps({"soil_moisture": {"mean": 0.25, "scale": 0.1}}))
    (tmp_path / "station_index.json").write_text(json.dumps({"USGS:09070500": 1}))
    (tmp_path / "basin_index.json").write_text(json.dumps({"14010001": 1}))
    (tmp_path / "training_config.json").write_text(json.dumps({
        "backend": "torch",
        "encoder_features": teacher_feats,
        "teacher_encoder_features": teacher_feats,
        "student_encoder_features": student_feats,
        "decoder_features": ["fc_TMIN", "fc_TMAX"],
        "disabled_sources": [],
    }))

    # Default (zero-auth): loads Student and disables SMAP
    art_s = ml_inference.load_artifacts(str(tmp_path), with_model=True, use_teacher=False)
    assert art_s["model_role"] == "student"
    assert "soil_moisture" not in art_s["training_config"]["encoder_features"]
    for src in ("SMAP", "ENERGY", "HYDRO_FORCING", "GRIDDED_SWE", "GROUNDWATER", "PRIOR"):
        monkeypatch.setenv(f"OPENFLOW_DISABLE_{src}", "")
    ml_inference._mirror_disabled_sources(art_s["training_config"], art_s["scalers"])
    assert os.environ.get("OPENFLOW_DISABLE_SMAP") == "1"

    # Explicit --use-teacher: loads Teacher with SMAP features intact
    art_t = ml_inference.load_artifacts(str(tmp_path), with_model=True, use_teacher=True)
    assert art_t["model_role"] == "teacher"
    assert "soil_moisture" in art_t["training_config"]["encoder_features"]


def test_ada_profile_enables_asymmetric_smap_distill():
    env = of_config.profile_to_env(of_config.resolve_profile("rtx6000_ada_torch"))
    assert env["OPENFLOW_ASYMMETRIC_SMAP_DISTILL"] == "1"
    assert env["OPENFLOW_DISABLE_SMAP"] == ""
