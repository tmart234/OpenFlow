"""
Central training & dataset profile configuration for OpenFlow.

Reads `openflow_config.json` at the repository root so switching between the
4-hour GitHub Actions hosted CPU budget (`github_cpu`) and an NVIDIA RTX 6000
(`rtx6000_core` or `rtx6000_regional`) is a single-line change to
`"active_profile"` in `openflow_config.json` — automatically respected by:
  - `.github/workflows/ml_training.yml`
  - `.github/workflows/sync_dataset.yml`
  - `.github/workflows/crossval.yml`
  - `openFlowML/train.py`, `openFlowML/crossval.py`,
    `openFlowML/data/feature_store.py`, `openFlowML/data/get_gefs_reforecast.py`
  - `scripts/train_rtx6000.sh`

Uses Python standard library only so GitHub Actions' lightweight `resolve-config`
job can run before any pip install.
"""

import argparse
import json
import os
import shlex
import sys
from typing import Any, Dict, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(REPO_ROOT, 'openflow_config.json')

# Keys stored as booleans in openflow_config.json
BOOL_KEYS = frozenset({
    'hydro_multicoord',
    'seasonal_snow_density',
    'use_static_attributes',
    'specific_discharge',
    'prune_dead_features',
    'use_seasonal_encoder',
    'train_real_forecasts',
    'disable_groundwater',
    'disable_prior',
    'disable_smap',
    'disable_snodas',
    'disable_grace',
    'disable_mrms',
    'bf16',
    'torch_compile',
    'multimodel_forecast',
    'triple_clock',
    'hydro_moe',
    'distill_student',
    'asymmetric_smap_distill',
})

INT_KEYS = frozenset({
    'training_years',
    'lstm_units',
    'ensemble_size',
    'seasonal_units',
    'hourly_units',
    'student_lstm_units',
    'student_hourly_units',
    'smap_cache_max_mb',
    'steady_stride',
})

FLOAT_KEYS = frozenset({
    'station_dropout',
    'forget_gate_bias',
    'huber_delta',
    'underpredict_weight',
    'peak_loss_weight',
    'event_weight',
    'lead_weight_power',
})


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ('1', 'true', 'yes', 'on')


def _coerce_value(key: str, raw: Any) -> Any:
    if key in BOOL_KEYS:
        return _parse_bool(raw)
    if key in INT_KEYS:
        return int(raw)
    if key in FLOAT_KEYS:
        return float(raw)
    if key == 'batch_size':
        s = str(raw).strip().lower()
        return 'auto' if s == 'auto' else int(raw)
    return str(raw).strip()


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load `openflow_config.json` from `path` (default repo root)."""
    cfg_path = path or os.getenv('OPENFLOW_CONFIG_PATH', '').strip() or CONFIG_PATH
    with open(cfg_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if 'active_profile' not in data or 'profiles' not in data:
        raise ValueError(f"Invalid OpenFlow config at {cfg_path}: missing active_profile/profiles")
    return data


def resolve_profile(
    profile_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve a complete profile dict from `openflow_config.json`.

    Resolution order (highest priority wins):
      1. Non-empty `overrides` (e.g. explicit `workflow_dispatch` inputs)
      2. Explicit `profile_name` (when not None / '' / 'active_config')
      3. `OPENFLOW_PROFILE` environment variable
      4. `active_profile` in `openflow_config.json`
    """
    cfg = load_config(path)
    chosen = (profile_name or '').strip()
    if not chosen or chosen == 'active_config':
        chosen = os.getenv('OPENFLOW_PROFILE', '').strip() or cfg['active_profile']
    profiles = cfg['profiles']
    if chosen not in profiles:
        raise ValueError(
            f"Unknown OpenFlow profile {chosen!r}; valid profiles: {sorted(profiles)}"
        )

    resolved = dict(profiles[chosen])
    resolved['profile'] = chosen

    for k, v in (overrides or {}).items():
        if v is None:
            continue
        if isinstance(v, str) and v.strip() in ('', 'profile_default'):
            continue
        resolved[k] = _coerce_value(k, v)

    runner = str(resolved.get('runner') or 'ubuntu-latest').strip()
    resolved['runner'] = runner
    resolved['runs_on_json'] = (
        '["self-hosted", "linux", "gpu"]'
        if runner == 'self-hosted-gpu'
        else '["ubuntu-latest"]'
    )
    return resolved


def profile_to_env(profile: Dict[str, Any]) -> Dict[str, str]:
    """Convert a resolved profile dict into `OPENFLOW_*` environment variables."""
    b = lambda k, default=False: '1' if _parse_bool(profile.get(k, default)) else '0'
    disable_flag = lambda k: '1' if _parse_bool(profile.get(k, False)) else ''
    env = {
        'OPENFLOW_PROFILE': str(profile.get('profile', '')),
        'OPENFLOW_BACKEND': str(profile.get('backend', 'torch')),
        'OPENFLOW_FEATURE_SET': str(profile.get('feature_set', 'full')),
        'OPENFLOW_STATIC_SCHEMA': str(profile.get('static_schema', 'streamcat')),
        'OPENFLOW_PRIOR_SOURCE': str(profile.get('prior_source', 'auto')),
        'OPENFLOW_SITE_IDS_FILE': str(profile.get('site_ids_file', '.github/site_ids_cpu.txt')),
        'OPENFLOW_TRAINING_YEARS': str(profile.get('training_years', 15)),
        'OPENFLOW_REFORECAST_START': str(profile.get('reforecast_start', '2024-01-01')),
        'OPENFLOW_HYDRO_SOURCE': str(profile.get('hydro_source', 'era5')),
        'OPENFLOW_HYDRO_MULTICOORD': b('hydro_multicoord', False),
        'OPENFLOW_SEASONAL_SNOW_DENSITY': b('seasonal_snow_density', True),
        'OPENFLOW_LSTM_UNITS': str(profile.get('lstm_units', 64)),
        'OPENFLOW_BATCH_SIZE': str(profile.get('batch_size', 'auto')),
        'OPENFLOW_ENSEMBLE_SIZE': str(profile.get('ensemble_size', 3)),
        'OPENFLOW_STATION_DROPOUT': str(profile.get('station_dropout', 0.1)),
        'OPENFLOW_STATIC_ATTRIBUTES': b('use_static_attributes', True),
        'OPENFLOW_SPECIFIC_DISCHARGE': b('specific_discharge', True),
        'OPENFLOW_PRUNE_DEAD_FEATURES': b('prune_dead_features', True),
        'OPENFLOW_SEASONAL_ENCODER': b('use_seasonal_encoder', False),
        'OPENFLOW_TRAIN_REAL_FORECASTS': b('train_real_forecasts', True),
        'OPENFLOW_LOSS': str(profile.get('loss_type', 'huber')),
        'OPENFLOW_HUBER_DELTA': str(profile.get('huber_delta', 0.12)),
        'OPENFLOW_UNDERPREDICT_WEIGHT': str(profile.get('underpredict_weight', 1.05)),
        'OPENFLOW_PEAK_LOSS_WEIGHT': str(profile.get('peak_loss_weight', 0.06)),
        'OPENFLOW_EVENT_WEIGHT': str(profile.get('event_weight', 1.5)),
        'OPENFLOW_LEAD_WEIGHT_POWER': str(profile.get('lead_weight_power', 1.5)),
        'OPENFLOW_FORGET_GATE_BIAS': str(profile.get('forget_gate_bias', 3.0)),
        'OPENFLOW_DISABLE_GROUNDWATER': disable_flag('disable_groundwater'),
        'OPENFLOW_DISABLE_PRIOR': disable_flag('disable_prior'),
        'OPENFLOW_DISABLE_SMAP': disable_flag('disable_smap'),
        'OPENFLOW_DISABLE_SNODAS': disable_flag('disable_snodas'),
        'OPENFLOW_DISABLE_GRACE': disable_flag('disable_grace'),
        'OPENFLOW_DISABLE_MRMS': disable_flag('disable_mrms'),
        'OPENFLOW_SEASONAL_UNITS': str(profile.get('seasonal_units', 32)),
        'OPENFLOW_HOURLY_UNITS': str(profile.get('hourly_units', 64)),
        'OPENFLOW_STUDENT_LSTM_UNITS': str(profile.get('student_lstm_units', 128)),
        'OPENFLOW_STUDENT_HOURLY_UNITS': str(profile.get('student_hourly_units', 64)),
        'OPENFLOW_SMAP_CACHE_MAX_MB': str(profile.get('smap_cache_max_mb', 1024)),
        'OPENFLOW_STEADY_STRIDE': str(profile.get('steady_stride', 1)),
        'OPENFLOW_BF16': b('bf16', True),
        'OPENFLOW_TORCH_COMPILE': b('torch_compile', False),
        'OPENFLOW_MULTIMODEL_FORECAST': b('multimodel_forecast', False),
        'OPENFLOW_TRIPLE_CLOCK': b('triple_clock', False),
        'OPENFLOW_HYDRO_MOE': b('hydro_moe', False),
        'OPENFLOW_DISTILL_STUDENT': b('distill_student', False),
        'OPENFLOW_ASYMMETRIC_SMAP_DISTILL': b('asymmetric_smap_distill', False),
    }
    return env


def apply_profile_defaults(
    profile_name: Optional[str] = None,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Populate unset `OPENFLOW_*` environment variables from `openflow_config.json`
    (any env var already set by the caller or workflow wins).
    """
    if not os.path.exists(path or os.getenv('OPENFLOW_CONFIG_PATH', '').strip() or CONFIG_PATH):
        return {}
    prof = resolve_profile(profile_name=profile_name, path=path)
    for k, v in profile_to_env(prof).items():
        os.environ.setdefault(k, v)
    return prof


def _github_output_lines(profile: Dict[str, Any]) -> list:
    out = []
    for k, v in profile.items():
        if k == 'description':
            continue
        if isinstance(v, bool):
            s = 'true' if v else 'false'
        else:
            s = str(v)
        out.append(f"{k}={s}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Resolve OpenFlow training profile from openflow_config.json')
    parser.add_argument('--config', default=None, help='Path to openflow_config.json')
    parser.add_argument('--profile', default=None, help='Profile override (or active_config)')
    parser.add_argument('--override', action='append', default=[],
                        help='Field override in key=value form (empty values ignored)')
    parser.add_argument('--github-output', default=None,
                        help='Append resolved outputs to this GitHub Actions $GITHUB_OUTPUT file')
    parser.add_argument('--shell-exports', action='store_true',
                        help='Print shell export statements for OPENFLOW_* variables')
    parser.add_argument('--print', dest='do_print', action='store_true',
                        help='Print resolved profile JSON to stdout')
    args = parser.parse_args(argv)

    overrides: Dict[str, str] = {}
    for item in args.override:
        if '=' not in item:
            continue
        k, v = item.split('=', 1)
        k = k.strip()
        if k:
            overrides[k] = v

    prof = resolve_profile(profile_name=args.profile, overrides=overrides, path=args.config)

    if args.github_output:
        lines = _github_output_lines(prof)
        with open(args.github_output, 'a', encoding='utf-8') as f:
            for ln in lines:
                f.write(ln + '\n')

    if args.shell_exports:
        for k, v in profile_to_env(prof).items():
            # Respect any caller-exported OPENFLOW_* override in shell scripts.
            print(f'if [ -z "${{{k}+x}}" ]; then export {k}={shlex.quote(v)}; fi')
        print(f'export OPENFLOW_RESOLVED_RUNNER={shlex.quote(prof["runner"])}')
        print(f'export OPENFLOW_RESOLVED_PROFILE={shlex.quote(prof["profile"])}')
        return 0

    if args.do_print or not args.github_output:
        print(json.dumps(prof, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
