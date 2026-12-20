#!/usr/bin/env bash
# Turnkey NVIDIA RTX 6000 training, cross-validation, and mobile export runner
[ -f "$HOME/.earthdata.env" ] && source "$HOME/.earthdata.env"
# for OpenFlow (Linux). Reads defaults from openflow_config.json so switching
# between profiles (github_cpu, rtx6000_core, rtx6000_regional) lives in one
# place.
#
# Examples:
#   ./scripts/train_rtx6000.sh --setup                     # one-time venv + CUDA wheels
#   ./scripts/train_rtx6000.sh                             # uses active_profile (or rtx6000_regional if active_profile is github_cpu)
#   ./scripts/train_rtx6000.sh --profile rtx6000_core      # 19 core CO/WY/UT rivers (~2-4 min)
#   ./scripts/train_rtx6000.sh --profile rtx6000_regional --sync-cache
#   ./scripts/train_rtx6000.sh --profile rtx6000_regional --crossval leave-basin-out
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${OPENFLOW_GPU_VENV:-$HOME/.venv_openflow_gpu}"
CACHE_DIR="${OPENFLOW_CACHE_DIR:-$HOME/.cache/openflow_dataset_cache}"

PROFILE=""
BACKEND=""
DO_SETUP=0
SYNC_CACHE=0
CROSSVAL_MODE=""
RUN_ABLATION=0
FOLDS=5
MEMBERS=1
SKIP_EXPORT=0

usage() {
  cat <<EOF
Usage: $0 [options]
  --setup                   Create/update GPU virtualenv at \$OPENFLOW_GPU_VENV ($VENV)
  --profile NAME            Profile from openflow_config.json (active_config, rtx6000_core, rtx6000_regional, rtx6000_ada_torch, rtx6000_global_triple_clock)
  --backend torch|tf        Force PyTorch 2.x (CUDA 12.x + CoreML 8+/ONNX) or TensorFlow 2.13 backend
  --mode core|regional|ada|global
                            Shorthand for rtx6000_core | rtx6000_regional | rtx6000_ada_torch | rtx6000_global_triple_clock
  --sync-cache              Download latest 'dataset-cache' GitHub Release via gh CLI first
  --crossval MODE           Run crossval.py instead of train.py ('water-year' or 'leave-basin-out')
  --ablation                Run Phase B Leave-One-Group-Out feature ablation (ablation.py)
  --folds N                 Number of CV / ablation folds (default: 5)
  --members N               Ensemble members per CV fold (default: 1)
  --skip-export             Skip CPU CoreML/ONNX/TFLite mobile export after training
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --setup) DO_SETUP=1; shift ;;
    --profile) PROFILE="${2:?missing value for --profile}"; shift 2 ;;
    --backend) BACKEND="${2:?missing value for --backend}"; shift 2 ;;
    --mode)
      case "${2:?missing value for --mode}" in
        core) PROFILE="rtx6000_core" ;;
        regional) PROFILE="rtx6000_regional" ;;
        ada|torch) PROFILE="rtx6000_ada_torch" ;;
        global|triple-clock) PROFILE="rtx6000_global_triple_clock" ;;
        *) echo "Invalid --mode '$2' (expected 'core', 'regional', 'ada', or 'global')" >&2; exit 2 ;;
      esac
      shift 2
      ;;
    --sync-cache) SYNC_CACHE=1; shift ;;
    --crossval) CROSSVAL_MODE="${2:?missing value for --crossval}"; shift 2 ;;
    --ablation) RUN_ABLATION=1; shift ;;
    --folds) FOLDS="${2:?missing value for --folds}"; shift 2 ;;
    --members) MEMBERS="${2:?missing value for --members}"; shift 2 ;;
    --skip-export) SKIP_EXPORT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

# Resolve target profile & backend before syncing venv dependencies.
PY_SYS="$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)"
if [[ -z "$PROFILE" ]]; then
  ACTIVE="$("$PY_SYS" -c "import json; print(json.load(open('$REPO_ROOT/openflow_config.json'))['active_profile'])")"
  if [[ "$ACTIVE" == "github_cpu" ]]; then
    PROFILE="rtx6000_regional"
  else
    PROFILE="$ACTIVE"
  fi
fi
if [[ -z "$BACKEND" ]]; then
  BACKEND="$("$PY_SYS" -c "import json; p = json.load(open('$REPO_ROOT/openflow_config.json'))['profiles'].get('$PROFILE', {}); print(p.get('backend', 'tensorflow'))")"
fi
if [[ "$RUN_ABLATION" -eq 1 && "$BACKEND" != "torch" ]]; then
  BACKEND="torch"
fi

if [[ "$BACKEND" == "torch" ]]; then
  VENV="${OPENFLOW_TORCH_VENV:-$HOME/.venv_openflow_torch_gpu}"
  REQ_HASH="$(sha256sum "$REPO_ROOT/openFlowML/requirements-torch.txt" | awk '{print $1}')"
else
  REQ_HASH="$(sha256sum "$REPO_ROOT/openFlowML/requirements-gpu.txt" "$REPO_ROOT/openFlowML/constraints-train.txt" | sha256sum | awk '{print $1}')"
fi

if [[ "$DO_SETUP" -eq 1 || ! -x "$VENV/bin/python" ]]; then
  PY_BIN="$(command -v python3.11 || command -v python3.10 || command -v python3)"
  if [[ "$BACKEND" == "torch" ]]; then
    PY_BIN="$(command -v python3.12 || command -v python3.11 || command -v python3)"
  fi
  echo "==> Setting up RTX 6000 ($BACKEND) Python environment at $VENV using $PY_BIN"
  "$PY_BIN" -m venv "$VENV"
  "$VENV/bin/pip" install --upgrade pip
fi
if [[ "$DO_SETUP" -eq 1 || ! -f "$VENV/.requirements.sha256" || "$(cat "$VENV/.requirements.sha256")" != "$REQ_HASH" ]]; then
  echo "==> Syncing RTX 6000 ($BACKEND) dependencies ($REQ_HASH)"
  if [[ "$BACKEND" == "torch" ]]; then
    "$VENV/bin/pip" install --index-url https://download.pytorch.org/whl/cu124 "torch>=2.4"
    "$VENV/bin/pip" install -r "$REPO_ROOT/openFlowML/requirements-torch.txt"
  else
    "$VENV/bin/pip" install -r "$REPO_ROOT/openFlowML/requirements-gpu.txt" \
      -c "$REPO_ROOT/openFlowML/constraints-train.txt"
  fi
  echo "$REQ_HASH" > "$VENV/.requirements.sha256"
  if [[ "$DO_SETUP" -eq 1 && -z "$CROSSVAL_MODE" && "$RUN_ABLATION" -eq 0 ]]; then
    echo "==> Setup complete. Re-run without --setup (e.g. --profile $PROFILE) to train."
  fi
fi

mkdir -p "$CACHE_DIR"

if [[ "$BACKEND" == "torch" ]]; then
  echo "==> Verifying PyTorch CUDA GPU visibility"
  "$VENV/bin/python" -c "import torch; print('PyTorch', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); assert torch.cuda.is_available(), 'No NVIDIA GPU detected by PyTorch -- check nvidia-smi and CUDA 12 driver'"
else
  # Wire pip-bundled NVIDIA CUDA 11.8 / cuDNN 8.6 libraries into LD_LIBRARY_PATH
  # and enable persistent PTX JIT caching (one-time compile on Ada / Blackwell).
  NV_LIBS="$("$VENV/bin/python" -c "import glob, os, site; dirs = []; [dirs.extend(glob.glob(os.path.join(sp, 'nvidia', '*', 'lib'))) for sp in site.getsitepackages()]; print(':'.join(sorted(set(d for d in dirs if os.path.isdir(d)))))")"
  if [[ -n "$NV_LIBS" ]]; then
    export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$HOME/.cache/openflow_cuda_jit}"
  export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-2147483648}"
  mkdir -p "$CUDA_CACHE_PATH"
  echo "==> Verifying GPU visibility"
  "$VENV/bin/python" -c "import tensorflow as tf; gpus = tf.config.list_physical_devices('GPU'); print('TensorFlow', tf.__version__, 'GPUs:', gpus); assert gpus, 'No NVIDIA GPU detected by TensorFlow -- check nvidia-smi and driver version'"
fi

if [[ "$DO_SETUP" -eq 1 && -z "$CROSSVAL_MODE" && "$RUN_ABLATION" -eq 0 ]]; then
  exit 0
fi

if [[ "$SYNC_CACHE" -eq 1 ]]; then
  echo "==> Downloading latest dataset-cache release into $CACHE_DIR"
  TMP_TAR="$(mktemp /tmp/openflow_dataset_cache.XXXXXX.tar.gz)"
  trap 'rm -f "$TMP_TAR"' EXIT
  if gh release download dataset-cache --pattern dataset_cache.tar.gz --output "$TMP_TAR" --clobber; then
    tar -xzf "$TMP_TAR" -C "$CACHE_DIR"
    echo "Restored dataset-cache into $CACHE_DIR"
  else
    echo "Warning: could not download dataset-cache release; will use local cache / fetch fresh"
  fi
fi

eval "$("$VENV/bin/python" "$REPO_ROOT/openFlowML/config.py" --profile "$PROFILE" --shell-exports)"
export OPENFLOW_CACHE_DIR="$CACHE_DIR"
export OPENFLOW_USE_CACHE="${OPENFLOW_USE_CACHE:-1}"
export OPENFLOW_SMAP_CACHE_DIR="${OPENFLOW_SMAP_CACHE_DIR:-$HOME/.cache/openflow_smap}"
mkdir -p "$OPENFLOW_SMAP_CACHE_DIR"
export OPENFLOW_TF32="${OPENFLOW_TF32:-1}"

cd "$REPO_ROOT"
echo "==> Starting RTX 6000 ($BACKEND) run: profile=$OPENFLOW_RESOLVED_PROFILE features=$OPENFLOW_FEATURE_SET sites=$OPENFLOW_SITE_IDS_FILE years=$OPENFLOW_TRAINING_YEARS units=$OPENFLOW_LSTM_UNITS batch=$OPENFLOW_BATCH_SIZE seasonal=$OPENFLOW_SEASONAL_ENCODER loss=$OPENFLOW_LOSS"

if [[ "$RUN_ABLATION" -eq 1 ]]; then
  "$VENV/bin/python" openFlowML/ablation.py --base-path "$REPO_ROOT" \
    --feature-set "$OPENFLOW_FEATURE_SET" --mode "${CROSSVAL_MODE:-water-year}" \
    --folds "$FOLDS" --members "$MEMBERS"
  exit 0
fi

if [[ -n "$CROSSVAL_MODE" ]]; then
  "$VENV/bin/python" openFlowML/crossval.py --fetch --base-path "$REPO_ROOT" \
    --mode "$CROSSVAL_MODE" --folds "$FOLDS" --members "$MEMBERS"
  exit 0
fi

export OPENFLOW_SMAP_SERIES_DIR="${OPENFLOW_SMAP_SERIES_DIR:-$HOME/.cache/openflow_smap_series}"
if [[ "${OPENFLOW_DISABLE_SMAP:-}" != "1" ]]; then
  echo "==> Pre-extracting NASA Earthdata SMAP L3 Enhanced (1-pass Western US HTTP-range)"
  "$VENV/bin/python" openFlowML/data/prefetch_smap.py --series-dir "$OPENFLOW_SMAP_SERIES_DIR" --workers "${OPENFLOW_SMAP_WORKERS:-12}"
fi
export OPENFLOW_ERA5_SERIES_DIR="${OPENFLOW_ERA5_SERIES_DIR:-$HOME/.cache/openflow_era5_series}"
export OPENFLOW_NWM_PRIOR_DIR="${OPENFLOW_NWM_PRIOR_DIR:-$HOME/.cache/openflow_nwm_prior}"
if [[ "${OPENFLOW_DISABLE_HYDRO_FORCING:-}" != "1" || "${OPENFLOW_DISABLE_GRIDDED_SWE:-}" != "1" ]]; then
  echo "==> Pre-extracting Open-Meteo S3 ERA5-Land + ERA5 daily series (zero API rate limits)"
  "$VENV/bin/python" openFlowML/data/prefetch_era5_s3.py --series-dir "$OPENFLOW_ERA5_SERIES_DIR" --workers "${OPENFLOW_ERA5_WORKERS:-32}"
fi
if [[ "${OPENFLOW_DISABLE_PRIOR:-}" != "1" ]]; then
  echo "==> Pre-extracting NOAA NWM v3.0 retrospective streamflow (chunk-batched parallel S3)"
  "$VENV/bin/python" openFlowML/data/prefetch_nwm.py --nwm-dir "$OPENFLOW_NWM_PRIOR_DIR" --workers "${OPENFLOW_NWM_WORKERS:-16}"
fi
echo "==> Syncing Feature Store & archived weather forecasts (start=$OPENFLOW_REFORECAST_START)"
"$VENV/bin/python" openFlowML/data/feature_store.py --cache-dir "$CACHE_DIR" --workers "${OPENFLOW_SYNC_WORKERS:-4}"
"$VENV/bin/python" openFlowML/data/get_gefs_reforecast.py --cache-dir "$CACHE_DIR" --start "$OPENFLOW_REFORECAST_START"

if [[ "$BACKEND" == "torch" ]]; then
  EXPORT_FLAG=""
  if [[ "$SKIP_EXPORT" -eq 0 ]]; then
    EXPORT_FLAG="--export"
  fi
  TC_FLAG=""
  if [[ "${OPENFLOW_TRIPLE_CLOCK:-0}" == "1" ]]; then
    TC_FLAG="--triple-clock"
  fi
  "$VENV/bin/python" openFlowML/torch_train.py --base-path "$REPO_ROOT" \
    --feature-set "$OPENFLOW_FEATURE_SET" --static-schema "${OPENFLOW_STATIC_SCHEMA:-streamcat}" \
    --steady-stride "$OPENFLOW_STEADY_STRIDE" $TC_FLAG $EXPORT_FLAG
  echo "==> Done! Artifacts written to $REPO_ROOT (lstm_model.pt / OpenFlowStudent, ONNX, CoreML, manifest.json, quality_report.md)"
  exit 0
fi

"$VENV/bin/python" openFlowML/train.py

echo "==> Running held-out quality gate"
(cd openFlowML && "$VENV/bin/python" evaluate.py --base-path "$REPO_ROOT" --gate)

if [[ "$SKIP_EXPORT" -eq 0 ]]; then
  echo "==> Exporting CoreML + TFLite mobile artifacts on CPU (avoids cuDNN-only RNN ops)"
  (cd openFlowML && CUDA_VISIBLE_DEVICES="" "$VENV/bin/python" -m export_mobile --base-path "$REPO_ROOT")
fi

echo "==> Done! Artifacts written to $REPO_ROOT (lstm_model.h5, lstm_model.mlpackage.zip, lstm_model.tflite, manifest.json, quality_report.md)"
