# Compute Config (`openflow_config.json`) & NVIDIA RTX 6000 Guide

OpenFlow stores all training and dataset-sync sizing in a single file at the
repository root: **[openflow_config.json](../openflow_config.json)**.

Switching between GitHub Actions' **4-hour (`240 min`) hosted CPU runner** and
your **NVIDIA RTX 6000** is a **one-line change** to `"active_profile"` in
`openflow_config.json`:

```json
{
  "active_profile": "github_cpu"
}
```

Change `"github_cpu"` → `"rtx6000_core"` (19 rivers) or `"rtx6000_regional"`
(150 rivers), and every workflow (`sync_dataset.yml`, `ml_training.yml`,
`crossval.yml`) plus local CLI runs (`train.py`, `crossval.py`,
`feature_store.py`, `get_gefs_reforecast.py`, `scripts/train_rtx6000.sh`)
switches automatically.

## Built-In Profiles & Measured Timing Budgets

Measured against historical `ubuntu-latest` runs on `tmart234/OpenFlow`
(8 rivers × 25 yrs = 200 river-years took 106 min cold sync / 17.5 min warm
training):

| Profile | Runner | Rivers | Years | River-Years | Reforecast Start | Hydro Coords | LSTM Width / Batch | Dual-Clock | Expected Runtime |
|---|---|---:|---:|---:|---|---|---|---|---|
| **`github_cpu`** *(active default)* | `ubuntu-latest` (4-core CPU) | **12** ([site_ids_cpu.txt](../.github/site_ids_cpu.txt)) | `15` | `180` | `2024-01-01` | 1 pt/river | `64` / `64` | `false` | **~75–95 min cold**, **~25 min warm** (≤ 4h cap) |
| **`rtx6000_core`** | `self-hosted-gpu` (RTX 6000) | **19** ([site_ids.txt](../.github/site_ids.txt)) | `25` | `475` | `2018-01-01` | 3 elev. bands | `128` / `256` | `true` | **~2–4 min** training on RTX 6000 |
| **`rtx6000_regional`** | `self-hosted-gpu` (RTX 6000) | **150** ([site_ids_regional.txt](../.github/site_ids_regional.txt)) | `25` | `3,750` | `2018-01-01` | 3 elev. bands | `256` / `512` | `true` | **~10–20 min** training on RTX 6000 |

- **`github_cpu` river roster (12 rivers):** All 8 original proven gauges plus
  **Cache la Poudre** (`DWR:CLAFTCCO`), **Yampa Deerlodge** (`USGS:09260050`),
  **Green River Jensen / Lodore** (`USGS:09261000`), and **Snake Alpine WY**
  (`USGS:13022500`).
- All **19 core rivers** still receive live daily forecasts in
  `flow_forecast.yml` via hourly routing + zero-shot ML transfer (28 EPA
  StreamCat static attributes + specific discharge).
- **4-hour hosted CPU guardrail:** `sync_dataset.yml`, `ml_training.yml`, and
  `crossval.yml` automatically block `> 400` river-years (or `> 40 sites × >= 128`
  units) on hosted `ubuntu-latest` CPU so a run can never burn 4 hours hitting
  the GitHub Actions timeout.

---

## What OpenFlow Automatically Does on Your RTX 6000

- **cuDNN fused LSTMs:** All three LSTMs (`seasonal_lstm`, `encoder_lstm`,
  `decoder_lstm`) satisfy `CudnnRNNV3` requirements (`recurrent_dropout=0.0`,
  `unroll=False`) for ~30–60× faster training than CPU.
- **Dynamic VRAM + TF32 + async `tf.data` prefetching:**
  `train.configure_compute()` enables `set_memory_growth`, TensorFloat-32
  (`OPENFLOW_TF32=1`), GPU batch auto-scaling, and prefetched `tf.data.Dataset`
  batching.
- **CPU-safe mobile export:** `export_mobile.py` automatically forces CPU
  placement (`CUDA_VISIBLE_DEVICES=""` and `with tf.device('/CPU:0'):`) during
  CoreML and TFLite graph tracing so GPU-only `CudnnRNNV3` ops never break
  `TFLITE_BUILTINS` or CoreML `.mlpackage` conversion.

---

## Option A — Run Locally on Your RTX 6000

Requires Linux with an NVIDIA driver (`>= 520`, verified via `nvidia-smi`) and
Python 3.10 or 3.11. `openFlowML/requirements-gpu.txt` bundles pip CUDA 11.8 +
cuDNN 8.6 runtime wheels so no system CUDA Toolkit downgrade is needed.

```bash
# 1. One-time virtualenv + GPU wheel setup (~2 min)
./scripts/train_rtx6000.sh --setup

# 2. Train all 19 core CO/Green/WY/UT rivers (~2-4 min on RTX 6000)
./scripts/train_rtx6000.sh --profile rtx6000_core --sync-cache

# 3. Train all 150 Mountain West regional rivers (~10-20 min on RTX 6000)
./scripts/train_rtx6000.sh --profile rtx6000_regional --sync-cache

# 4. Zero-shot leave-basin-out cross-validation on GPU
./scripts/train_rtx6000.sh --profile rtx6000_regional --crossval leave-basin-out --folds 5
```

> **Note for RTX 6000 Ada (`sm_89`) / RTX PRO 6000 Blackwell (`sm_120`):**
> The first TensorFlow GPU run with CUDA 11.8 wheels compiles PTX kernels once
> (~2–4 min) and caches them permanently under `~/.cache/openflow_cuda_jit`.

---

## Option B — One-Line Switch to Your RTX 6000 Self-Hosted GitHub Runner

1. Pre-create the GPU virtualenv once on the RTX 6000 host:
   ```bash
   ./scripts/train_rtx6000.sh --setup
   ```
2. Register the machine under **Settings → Actions → Runners → New self-hosted
   runner (Linux x64)** with the `gpu` label:
   ```bash
   ./config.sh --url https://github.com/tmart234/OpenFlow \
     --token <YOUR_TOKEN> \
     --name rtx6000 \
     --labels self-hosted,linux,gpu
   sudo ./svc.sh install && sudo ./svc.sh start
   ```
3. Change **line 2** of [openflow_config.json](../openflow_config.json):
   ```json
   "active_profile": "rtx6000_core",
   ```
   (or `"rtx6000_regional"` for all 150 rivers). Every scheduled and manual run
   of `sync_dataset.yml`, `ml_training.yml`, and `crossval.yml` will now run on
   your RTX 6000 with full 25-year history, 2018+ archived forecasts, 3-band
   elevation soil moisture, and the Dual-Clock seasonal encoder.

### Security Note for Public Repositories
Never attach a self-hosted runner to workflows triggered by untrusted
`pull_request` events. `ml_training.yml`, `crossval.yml`, and `sync_dataset.yml`
only trigger on `schedule`, `workflow_dispatch`, and `push` to `train/**` (never
`pull_request`).
