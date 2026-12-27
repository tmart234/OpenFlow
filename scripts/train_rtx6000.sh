#!/usr/bin/env bash
# Turnkey NVIDIA RTX 6000 Ada PyTorch 2.x training, cross-validation, and
# CoreML 8+ (Apple NPU FP16) / ONNX export runner for OpenFlow 1.0 (Linux).
[ -f "$HOME/.earthdata.env" ] && source "$HOME/.earthdata.env"
#
# Reads defaults from openflow_config.json so switching between profiles
# (rtx6000_core, rtx6000_ada_torch, rtx6000_global_triple_clock) lives in one place.
#
# Examples:
#   ./scripts/train_rtx6000.sh --setup                     # one-time venv + CUDA 12.4 wheels
#   ./scripts/train_rtx6000.sh                             # defaults to rtx6000_ada_torch
#   ./scripts/train_rtx6000.sh --profile rtx6000_core      # 19 core CO/WY/UT rivers
#   ./scripts/train_rtx6000.sh --profile rtx6000_ada_torch --crossval leave-basin-out
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${OPENFLOW_TORCH_VENV:-$HOME/.venv_openflow_torch_gpu}"
CACHE_DIR="${OPENFLOW_CACHE_DIR:-$HOME/.cache/openflow_dataset_cache}"

PROFILE=""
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
  --setup                   Create/update PyTorch GPU virtualenv at \$OPENFLOW_TORCH_VENV ($VENV)
  --profile NAME            Profile from openflow_config.json (rtx6000_core, rtx6000_ada_torch, rtx6000_global_triple_clock)
  --mode core|ada|global    Shorthand for rtx6000_core | rtx6000_ada_torch | rtx6000_global_triple_clock
  --sync-cache              Download latest 'dataset-cache' GitHub Release via gh CLI first
  --crossval MODE           Run crossval.py instead of torch_train.py ('water-year' or 'leave-basin-out')
  --ablation                Run Leave-One-Group-Out feature ablation (ablation.py)
  --folds N                 Number of CV / ablation folds (default: 5)
  --members N               Ensemble members per CV fold (default: 1)
  --skip-export             Skip CoreML 8+ / ONNX mobile export after training
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --setup) DO_SETUP=1; shift ;;
    --profile) PROFILE="${2:?missing value for --profile}"; shift 2 ;;
    --mode)
      case "${2:?missing value for --mode}" in
        core) PROFILE="rtx6000_core" ;;
        ada|torch|regional) PROFILE="rtx6000_ada_torch" ;;
        global|triple-clock) PROFILE="rtx6000_global_triple_clock" ;;
        *) echo "Invalid --mode '$2' (expected 'core', 'ada', or 'global')" >&2; exit 2 ;;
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

PY_SYS="$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)"
if [[ -z "$PROFILE" ]]; then
  ACTIVE="$("$PY_SYS" -c "import json; print(json.load(open('$REPO_ROOT/openflow_config.json'))['active_profile'])")"
  if [[ "$ACTIVE" == "github_cpu" ]]; then
    PROFILE="rtx6000_ada_torch"
  else
    PROFILE="$ACTIVE"
  fi
fi

REQ_HASH="$(sha256sum "$REPO_ROOT/openFlowML/requirements-torch.txt" | awk '{print $1}')"

if [[ "$DO_SETUP" -eq 1 || ! -x "$VENV/bin/python" ]]; then
  PY_BIN="$(command -v python3.12 || command -v python3.11 || command -v python3)"
  echo "==> Setting up RTX 6000 Ada PyTorch environment at $VENV using $PY_BIN"
  "$PY_BIN" -m venv "$VENV"
  "$VENV/bin/pip" install --upgrade pip
fi
if [[ "$DO_SETUP" -eq 1 || ! -f "$VENV/.requirements.sha256" || "$(cat "$VENV/.requirements.sha256")" != "$REQ_HASH" ]]; then
  echo "==> Syncing RTX 6000 Ada PyTorch dependencies ($REQ_HASH)"
  "$VENV/bin/pip" install --index-url https://download.pytorch.org/whl/cu124 "torch>=2.4"
  "$VENV/bin/pip" install -r "$REPO_ROOT/openFlowML/requirements-torch.txt"
  echo "$REQ_HASH" > "$VENV/.requirements.sha256"
  if [[ "$DO_SETUP" -eq 1 && -z "$CROSSVAL_MODE" && "$RUN_ABLATION" -eq 0 ]]; then
    echo "==> Setup complete. Re-run without --setup (e.g. --profile $PROFILE) to train."
  fi
fi

mkdir -p "$CACHE_DIR"

echo "==> Verifying PyTorch GPU training (one compiled bf16 LSTM step)"
"$VENV/bin/python" - <<'PY'
import torch
assert torch.cuda.is_available(), 'No NVIDIA GPU detected by PyTorch -- check nvidia-smi and CUDA 12 driver'
print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0))
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn, self.out = torch.nn.LSTM(3, 8, batch_first=True), torch.nn.Linear(8, 1)
    def forward(self, x):
        return self.out(self.rnn(x)[0][:, -1])
net = Net().cuda()
opt = torch.optim.AdamW(net.parameters())
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    loss = torch.compile(net)(torch.randn(16, 4, 3, device='cuda')).pow(2).mean()
loss.backward()
opt.step()
assert torch.isfinite(loss), 'GPU training step produced a non-finite loss'
print('GPU training step OK')
PY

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
echo "==> Starting RTX 6000 Ada PyTorch run: profile=$OPENFLOW_RESOLVED_PROFILE features=$OPENFLOW_FEATURE_SET sites=$OPENFLOW_SITE_IDS_FILE years=$OPENFLOW_TRAINING_YEARS units=$OPENFLOW_LSTM_UNITS batch=$OPENFLOW_BATCH_SIZE seasonal=$OPENFLOW_SEASONAL_ENCODER triple_clock=${OPENFLOW_TRIPLE_CLOCK:-0} hydro_moe=${OPENFLOW_HYDRO_MOE:-0} loss=$OPENFLOW_LOSS"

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
export OPENFLOW_ERA5_SERIES_DIR="${OPENFLOW_ERA5_SERIES_DIR:-$HOME/.cache/openflow_era5_series}"
export OPENFLOW_NWM_PRIOR_DIR="${OPENFLOW_NWM_PRIOR_DIR:-$HOME/.cache/openflow_nwm_prior}"
export OPENFLOW_GRACE_SERIES_DIR="${OPENFLOW_GRACE_SERIES_DIR:-$HOME/.cache/openflow_grace_series}"
export OPENFLOW_SNODAS_SERIES_DIR="${OPENFLOW_SNODAS_SERIES_DIR:-$HOME/.cache/openflow_snodas_series}"
export OPENFLOW_MRMS_SERIES_DIR="${OPENFLOW_MRMS_SERIES_DIR:-$HOME/.cache/openflow_mrms_series}"
if [[ "${OPENFLOW_REUSE_COMBINED:-0}" == "1" && -f "$REPO_ROOT/openFlowML/combined_data_all_sites.csv" ]]; then
  echo "==> Reusing existing combined_data_all_sites.csv (skipping stages 1-5)"
else
  if [[ "${OPENFLOW_DISABLE_SMAP:-}" != "1" ]]; then
    echo "==> Pre-extracting NASA Earthdata SMAP L3 Enhanced (1-pass HTTP-range)"
    "$VENV/bin/python" openFlowML/data/prefetch_smap.py --series-dir "$OPENFLOW_SMAP_SERIES_DIR" --workers "${OPENFLOW_SMAP_WORKERS:-12}"
  fi
  if [[ "${OPENFLOW_DISABLE_GRACE:-1}" != "1" && -n "${EARTHDATA_USERNAME:-}" ]]; then
    echo "==> Pre-extracting NASA GRACE/GRACE-FO deep groundwater anomaly (Teacher-only, 1 global NetCDF)"
    "$VENV/bin/python" openFlowML/data/get_grace.py --site-ids "$OPENFLOW_SITE_IDS_FILE" --series-dir "$OPENFLOW_GRACE_SERIES_DIR" || echo "Warning: GRACE-FO prefetch skipped (will use zero-auth fallback)"
  fi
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
fi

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
echo "==> Running held-out quality gate"
(cd openFlowML && "$VENV/bin/python" evaluate.py --base-path "$REPO_ROOT" --gate)
echo "==> Done! Artifacts written to $REPO_ROOT (OpenFlowStudent / lstm_model, ONNX, CoreML iOS18 NPU, manifest.json, quality_report.md)"
