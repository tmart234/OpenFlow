# Asymmetric SMAP Distillation (Privileged-Information Teacher → Zero-Auth Student)

## Goal

Allow OpenFlow to train with **NASA SMAP L3 Enhanced soil moisture** (`soil_moisture`, `sm_observed`) on the training workstation while shipping **zero-auth inference** (no NASA Earthdata login required) to both:

1. **Mobile (iPhone 12+ / iOS 18+ minimum spec):** CoreML 8+ FP16 `OpenFlowStudent.mlpackage`
2. **Traditional Computers (strong CPU + GPU minimum spec):**
   - **Zero-auth path (default for end users):** `OpenFlowStudent.onnx` (ONNX Runtime CPU/CUDA/DirectML/CoreML) or PyTorch Student — no NASA credentials required.
   - **Power-user / batch path (optional):** Full `TripleClockEnsemble` Teacher on GPU when NASA Earthdata credentials or a local SMAP cache (`OPENFLOW_SMAP_SERIES_DIR`) are available.

---

## Architecture Overview

```
                    TRAINING (RTX 6000 / Workstation with NASA Earthdata)
                    ───────────────────────────────────────────────────────
   [Zero-Auth Features + SMAP (soil_moisture, sm_observed)]
                               │
                               ▼
              ┌─────────────────────────────────┐
              │  Teacher Ensemble (Hydro-MoE)   │  <── Sees SMAP + Open-Meteo + Gauge
              └────────────────┬────────────────┘
                               │ Soft targets: daily_flow, daily_quantiles,
                               │ hourly_flow, hourly_quantiles, tail_diurnal
                               ▼
              ┌─────────────────────────────────┐
              │   Distillation Loss (L_gt + KD) │
              └────────────────▲────────────────┘
                               │
   [Zero-Auth Features ONLY] ──┘  (SMAP columns stripped from encoder_input)
              │
              ▼
   ┌─────────────────────────────────┐
   │  OpenFlowStudent (MTS-LSTM)     │  <── Zero-auth: Open-Meteo 4-layer soil moisture
   └──────────┬──────────────┬───────┘
              │              │
              ▼              ▼
   iPhone 12+ (iOS 18+)   Desktop (CPU/GPU)
   CoreML FP16            ONNX Runtime / PyTorch
```

---

## Implementation Plan

### 1. Feature Contract Separation (`openFlowML/windowing.py`, `openFlowML/distill.py`)

- Define a canonical list of privileged (training-only) encoder features:
  ```python
  PRIVILEGED_TEACHER_FEATURES = ('soil_moisture', 'sm_observed')
  ```
- Compute `student_encoder_indices`: the index mask of `encoder_features` excluding `PRIVILEGED_TEACHER_FEATURES`.
- Persist both `teacher_encoder_features` and `student_encoder_features` in `training_config.json` and `mobile_contract.json` so inference clients (iOS Swift + Desktop Python/ONNX) always build the exact zero-auth tensor.

### 2. Asymmetric Student Construction (`openFlowML/distill.py`)

- Update `build_student_from_teacher(...)` to accept an optional `student_encoder_features: Optional[int] = None` (defaulting to `cfg['encoder_features']` for backwards compatibility).
- Update `distill_teacher_to_student(...)` to accept `student_encoder_indices: Optional[List[int]] = None`:
  - **Teacher forward pass:** receives full `train_inputs['encoder_input']` (including SMAP) to precompute `teacher_soft`.
  - **Student forward pass:** receives `encoder_input[..., student_encoder_indices]` (SMAP columns sliced out).
  - **Validation & conformal calibration:** run `calibrate_student_bands(...)` on the sliced zero-auth validation inputs so prediction intervals reflect real zero-auth inference uncertainty.

### 3. Dual-Target Export (`openFlowML/export_torch.py`, `openFlowML/export_mobile_bundle.py`)

- **Mobile (`OpenFlowStudent.mlpackage.zip`):**
  - Exported with `student_encoder_features` (no SMAP).
  - CoreML 8+ `mlprogram`, `iOS18`, FP16.
  - Minimum device spec: **iPhone 12 (A14, 4 GB RAM, iOS 18+)**.
- **Desktop (`OpenFlowStudent.onnx` + optional `OpenFlowTeacher` checkpoint):**
  - `OpenFlowStudent.onnx` exported with dynamic batch axis (`batch`), matching PyTorch within `< 1e-4` max abs diff.
  - Supports ONNX Runtime `CUDAExecutionProvider` / `CoreMLExecutionProvider` / `CPUExecutionProvider` for fast single-river or multi-basin batch inference on strong desktop hardware without NASA auth.
  - Keep `teacher_ensemble.pt` available for desktop/server users who *do* configure NASA Earthdata (`earthaccess`) and want live SMAP inference.

### 4. Desktop Inference Routing (`openFlowML/ml_inference.py`, `openFlowML/flow_forecast.py`)

- Auto-select runtime based on available credentials and hardware:
  - If `OpenFlowStudent.onnx` (or student `.pt`) is selected (default for zero-auth desktop): skip `nasa_moisture` entirely, use Open-Meteo 4-layer soil moisture, run on GPU if available (`CUDAExecutionProvider` / `MPS`) else CPU.
  - If `--use-teacher` is passed and NASA Earthdata auth / `OPENFLOW_SMAP_SERIES_DIR` is present: run full `TripleClockEnsemble` with live SMAP.

### 5. Validation & Ablation Gate

Before making asymmetric distillation the default release path, run a 3-way validation benchmark on held-out basins:

1. **Baseline (No SMAP):** `OPENFLOW_DISABLE_SMAP=1` Teacher → Student.
2. **SMAP Teacher:** Full SMAP-enabled Teacher (upper bound, requires NASA auth).
3. **Asymmetric Student:** SMAP Teacher → Zero-Auth Student (no SMAP at inference).

**Ship criterion:** Asymmetric Student matches or beats Baseline (No SMAP) on NSE / KGE / 90% band coverage while preserving 100% zero-auth inference on iPhone 12+ and desktop.
