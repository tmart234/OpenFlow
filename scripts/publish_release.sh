#!/usr/bin/env bash
# Validate trained OpenFlow model artifacts via release_check.py and publish a
# GitHub Release matching .github/workflows/release_model.yml (model-YYYY.MM.DD[-rN]).
#
# Usage:
#   ./scripts/publish_release.sh                # publish latest release
#   ./scripts/publish_release.sh --prerelease   # publish as pre-release
#   ./scripts/publish_release.sh --upload-cache # also refresh dataset-cache release
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${OPENFLOW_GPU_VENV:-$HOME/.venv_openflow_gpu}"
TORCH_VENV="${OPENFLOW_TORCH_VENV:-$HOME/.venv_openflow_torch_gpu}"
PY="${TORCH_VENV}/bin/python"
[[ -x "$PY" ]] || PY="${VENV}/bin/python"
[[ -x "$PY" ]] || PY="$(command -v python3)"
CACHE_DIR="${OPENFLOW_CACHE_DIR:-$HOME/.cache/openflow_dataset_cache}"

PRERELEASE=0
UPLOAD_CACHE=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prerelease) PRERELEASE=1; shift ;;
    --upload-cache) UPLOAD_CACHE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n "2,10p" "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

cd "$REPO_ROOT"

COMMIT="$(git rev-parse HEAD)"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
NOTES_FILE="$(mktemp /tmp/openflow_release_notes.XXXXXX.md)"
trap 'rm -f "$NOTES_FILE"' EXIT

echo "==> Running release_check.py on $REPO_ROOT"
"$PY" openFlowML/release_check.py \
  --dir "$REPO_ROOT" \
  --notes "$NOTES_FILE" \
  --commit "$COMMIT" \
  --branch "$BRANCH"

BASE_TAG="model-$(date -u +%Y.%m.%d)"
TAG="$BASE_TAG"
N=2
git fetch --tags origin 2>/dev/null || true
while git rev-parse "refs/tags/$TAG" >/dev/null 2>&1; do
  TAG="${BASE_TAG}-r${N}"
  N=$((N + 1))
done

ASSETS=()
for f in \
  lstm_model.h5 \
  lstm_model.pt \
  lstm_model.onnx \
  lstm_model.mlpackage.zip \
  lstm_model.tflite \
  lstm_model_int8.tflite \
  OpenFlowStudent.mlpackage.zip \
  OpenFlowStudent.onnx \
  OpenFlowMeta.mlpackage.zip \
  OpenFlowMeta.onnx \
  basins.sqlite \
  mobile_contract.json \
  golden_parity_vectors.json \
  scalers.json \
  station_index.json \
  basin_index.json \
  training_config.json \
  upstream_gauges.json \
  basin_zones.json \
  station_attributes.json \
  wildfire_burns.json \
  manifest.json \
  quality_report.json \
  quality_report.md; do
  [[ -f "$REPO_ROOT/$f" ]] && ASSETS+=("$REPO_ROOT/$f")
done

echo "==> Ready to publish tag=$TAG (branch=$BRANCH commit=${COMMIT:0:12}) with ${#ASSETS[@]} assets"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Assets: ${ASSETS[*]}"
  echo "[dry-run] Release notes preview:"
  head -n 30 "$NOTES_FILE"
  exit 0
fi

gh auth status >/dev/null 2>&1 || {
  echo "ERROR: gh CLI is not authenticated. Run 'gh auth login' first." >&2
  exit 1
}

EXTRA_FLAGS=()
if [[ "$PRERELEASE" -eq 1 ]]; then
  EXTRA_FLAGS+=(--prerelease)
else
  EXTRA_FLAGS+=(--latest)
fi

gh release create "$TAG" "${ASSETS[@]}" \
  --target "$COMMIT" \
  --title "Model $TAG" \
  --notes-file "$NOTES_FILE" \
  "${EXTRA_FLAGS[@]}"

echo "==> Published GitHub Release: $TAG"

if [[ "$UPLOAD_CACHE" -eq 1 && -d "$CACHE_DIR" ]]; then
  echo "==> Refreshing dataset-cache GitHub Release from $CACHE_DIR"
  TMP_TAR="$(mktemp /tmp/dataset_cache.XXXXXX.tar.gz)"
  tar -czf "$TMP_TAR" -C "$CACHE_DIR" .
  gh release upload dataset-cache "$TMP_TAR#dataset_cache.tar.gz" "$CACHE_DIR/manifest.json#manifest.json" --clobber
  rm -f "$TMP_TAR"
  echo "==> Updated dataset-cache release"
fi
