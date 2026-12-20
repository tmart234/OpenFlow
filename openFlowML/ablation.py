"""
Phase B Automated Leave-One-Group-Out Feature Ablation Runner (RTX 6000 Ada).

Evaluates a baseline feature set across water-year or leave-basin-out CV folds
(using the PyTorch 2.x zero-copy indexed loader for fast GPU sweeps) and drops
one logical feature group at a time to measure exact impact on:
  - Pooled median absolute % error across lead days (`mean_error_pct`)
  - Rising-limb / flood peak ratio error (`peak_ratio_err`)

Any feature group whose removal fails to worsen CV error beyond seed-variance
tolerance (`tolerance_pct`, default `0.10%`) is automatically flagged as
`NEUTRAL` or `DROP` so the distilled feature schema stays lean and physical.

CLI:
    python openFlowML/ablation.py --base-path . --feature-set full --mode water-year --folds 5
    python openFlowML/ablation.py --base-path . --feature-set distilled --mode leave-basin-out --folds 5
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import evaluate  # noqa: E402
import windowing  # noqa: E402

logger = logging.getLogger(__name__)
if not logging.getLogger().hasHandlers():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Logical feature groups for Leave-One-Group-Out ablation.
FEATURE_GROUPS: Dict[str, List[str]] = {
    'basin_precip': [
        *windowing.BASIN_PRECIP_FEATURES, 'basin_precip_observed', 'basin_precip_known',
        'rain_near', 'rain_far', 'snow_basin',
    ],
    'energy': [*windowing.ENERGY_FEATURES, 'energy_observed', 'energy_known'],
    'intensity': [*windowing.INTENSITY_FEATURES, 'precip_intensity_observed', 'precip_intensity_known'],
    'hydro_sm': [*windowing.HYDRO_SM_FEATURES, 'hydro_sm_observed'],
    'deep_soil': [*windowing.DEEP_SOIL_FEATURES, 'deep_soil_observed', 'sm_deep_anom'],
    'gridded_swe': [*windowing.GRIDDED_SWE_FEATURES, 'gridded_swe_observed', 'swe_basin'],
    'hydro_state': list(windowing.HYDRO_STATE_FEATURES),
    'physics_interactions': ['melt_potential_idx', 'rain_on_snow_idx'],
    'groundwater': [*windowing.GROUNDWATER_FEATURES, 'gw_observed'],
    'upstream': ['upstream_flow', 'upstream_observed', 'upstream_known', 'upstream_change'],
    'ensemble_spread': [
        *windowing.ENSEMBLE_SPREAD_FEATURES,
        *windowing.INTERMODEL_SPREAD_FEATURES,
        'ens_spread_known',
    ],
    'prior': ['prior_flow', 'prior_observed', 'prior_known', 'prior_change'],
    'drought': ['drought_index'],
    'snotel_swe': ['SWE'],
}


def drop_feature_group(
    enc_features: Sequence[str],
    dec_features: Sequence[str],
    group_name: str,
    groups: Optional[Dict[str, Sequence[str]]] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """Remove all columns belonging to `group_name` from encoder & decoder feature lists."""
    gmap = groups if groups is not None else FEATURE_GROUPS
    if group_name not in gmap:
        raise ValueError(f"Unknown feature group {group_name!r}; valid: {sorted(gmap)}")
    to_drop = set(gmap[group_name])
    new_enc = [c for c in enc_features if c not in to_drop]
    new_dec = [c for c in dec_features if c not in to_drop]
    dropped = sorted((set(enc_features) | set(dec_features)) & to_drop)
    return new_enc, new_dec, dropped


def _concat_forecasts(parts: List[dict]) -> dict:
    out = {}
    for k in parts[0]:
        if isinstance(parts[0][k], dict):
            out[k] = {sk: np.concatenate([p[k][sk] for p in parts], axis=0) for sk in parts[0][k]}
        elif parts[0][k] is None:
            out[k] = None
        else:
            out[k] = np.concatenate([p[k] for p in parts], axis=0)
    return out


def score_feature_config(
    data: pd.DataFrame,
    scalers: dict,
    num_stations: int,
    num_basins: int,
    *,
    enc_features: Sequence[str],
    dec_features: Sequence[str],
    seasonal_features: Optional[Sequence[str]] = None,
    static_vectors: Optional[Dict[str, np.ndarray]] = None,
    station_areas_km2: Optional[dict] = None,
    forecast_table: Optional[pd.DataFrame] = None,
    mode: str = 'water-year',
    folds: int = 3,
    members: int = 1,
    epochs: int = 20,
    patience: int = 5,
    lstm_units: int = 64,
    batch_size: int = 128,
    steady_stride: int = 1,
    seed: int = 20261103,
    force_cpu: bool = False,
) -> dict:
    """
    Score one `(enc_features, dec_features)` configuration across CV folds using
    the PyTorch 2.x zero-copy indexed loader.
    """
    import torch_model
    import torch_train

    t0 = time.monotonic()
    cinfo = torch_train.configure_torch_compute(force_cpu=force_cpu)
    enc_list = list(enc_features)
    dec_list = list(dec_features)
    seas_list = list(seasonal_features) if seasonal_features else None
    seas_lookback = (windowing.SEASONAL_STEPS * windowing.SEASONAL_BLOCK_DAYS) if seas_list else 0

    idx_all = windowing.build_indexed_windows(
        data, windowing.ENCODER_DAYS, windowing.DECODER_DAYS,
        scalers=scalers, forecast_table=forecast_table,
        static_vectors=static_vectors,
        encoder_features=enc_list, decoder_features=dec_list,
        seasonal_features=seas_list,
        seasonal_steps=windowing.SEASONAL_STEPS,
        seasonal_block_days=windowing.SEASONAL_BLOCK_DAYS,
    )
    if mode == 'leave-basin-out':
        splits = idx_all.leave_basin_out_folds(n_folds=folds)
    else:
        splits = idx_all.water_year_folds(n_folds=folds, seasonal_days=seas_lookback)

    up_idx = dec_list.index('upstream_change') if 'upstream_change' in dec_list else None
    n_static = idx_all.static_dim
    model_kwargs = {
        'num_stations': int(num_stations),
        'num_basins': int(num_basins),
        'encoder_features': len(enc_list),
        'decoder_features': len(dec_list),
        'target_features': len(windowing.TARGET_FEATURES),
        'encoder_days': windowing.ENCODER_DAYS,
        'decoder_days': windowing.DECODER_DAYS,
        'lstm_units': int(lstm_units),
        'station_dropout': 0.15 if mode == 'leave-basin-out' else 0.1,
        'basin_dropout': 0.15 if mode == 'leave-basin-out' else 0.1,
        'upstream_change_index': up_idx,
        'quantiles': (),
        'static_features': n_static,
        'seasonal_steps': windowing.SEASONAL_STEPS if seas_list else 0,
        'seasonal_features': len(seas_list) if seas_list else 0,
    }

    fold_fcs = []
    total_windows = 0
    for k, (tr_raw, va_ds, te_ds) in enumerate(splits):
        if len(tr_raw) == 0 or len(va_ds) == 0 or len(te_ds) == 0:
            continue
        keep = torch_train.adaptive_event_indices(tr_raw, steady_stride=steady_stride)
        tr_ds = tr_raw.subset(keep)
        tr_y, tr_p = tr_ds.targets_and_persistence()
        va_y, va_p = va_ds.targets_and_persistence()
        tr_w = torch_train.compute_sample_weights(tr_p, tr_ds.station_indices(), tr_y)
        va_w = torch_train.compute_sample_weights(va_p, va_ds.station_indices(), va_y)

        nets, _ = torch_train.fit_members(
            model_kwargs, tr_ds, tr_w, va_ds, va_w,
            size=members, seed=seed + 100 * k, epochs=epochs, patience=patience,
            batch_size=batch_size, compute_info=cinfo,
        )
        net = torch_model.TorchEnsemble(nets) if len(nets) > 1 else nets[0]
        pred = torch_model.predict_numpy(net, te_ds, batch_size=max(batch_size, 256), device=cinfo['device'])
        point = pred[torch_model.POINT_OUTPUT] if isinstance(pred, dict) else pred
        fc = evaluate.forecasts(
            te_ds.to_samples(), point, scalers,
            station_areas_km2=station_areas_km2,
            encoder_features=enc_list, decoder_features=dec_list,
        )
        fold_fcs.append(fc)
        total_windows += len(te_ds)

    if not fold_fcs:
        raise ValueError("No non-empty CV folds could be scored for ablation")
    pooled = evaluate.build_report(_concat_forecasts(fold_fcs))
    err_by_lead = pooled['all']['error_pct']['model']
    mean_err = float(np.mean(err_by_lead))
    rises = pooled['all'].get('rises') or {}
    peak_ratio = rises.get('peak_ratio')
    peak_ratio_err = abs(float(peak_ratio) - 1.0) if (peak_ratio is not None and np.isfinite(peak_ratio)) else None
    return {
        'mean_error_pct': mean_err,
        'day1_error_pct': float(err_by_lead[0]),
        'day7_error_pct': float(err_by_lead[min(6, len(err_by_lead) - 1)]),
        'peak_ratio': peak_ratio,
        'peak_ratio_err': peak_ratio_err,
        'windows': total_windows,
        'n_enc_features': len(enc_list),
        'n_dec_features': len(dec_list),
        'elapsed_s': round(time.monotonic() - t0, 2),
    }


def classify_ablation_delta(delta_err_pct: float, tolerance_pct: float = 0.10) -> str:
    """
    Classify a Leave-One-Group-Out delta (`ablated_err - baseline_err`):
      - `delta > +tolerance`: removing group HURT accuracy -> KEEP
      - `delta < -tolerance`: removing group IMPROVED accuracy -> DROP
      - within `±tolerance`: indistinguishable from seed variance -> NEUTRAL
    """
    if delta_err_pct > float(tolerance_pct):
        return 'KEEP'
    if delta_err_pct < -float(tolerance_pct):
        return 'DROP'
    return 'NEUTRAL'


def run_leave_one_group_out(
    data: pd.DataFrame,
    scalers: dict,
    num_stations: int,
    num_basins: int,
    *,
    feature_set: str = 'full',
    groups: Optional[Sequence[str]] = None,
    use_seasonal_encoder: bool = False,
    static_vectors: Optional[Dict[str, np.ndarray]] = None,
    station_areas_km2: Optional[dict] = None,
    forecast_table: Optional[pd.DataFrame] = None,
    mode: str = 'water-year',
    folds: int = 3,
    members: int = 1,
    epochs: int = 20,
    patience: int = 5,
    lstm_units: int = 64,
    batch_size: int = 128,
    steady_stride: int = 1,
    tolerance_pct: float = 0.10,
    seed: int = 20261103,
    force_cpu: bool = False,
) -> dict:
    """
    Run baseline + Leave-One-Group-Out ablation across `groups` and return a
    structured JSON-serializable report with keep/drop decisions.
    """
    base_enc, base_dec, seas_feats = windowing.resolve_feature_set(
        feature_set=feature_set, use_seasonal_encoder=use_seasonal_encoder)
    logger.info("Ablation baseline (%s, mode=%s, folds=%d, enc=%d, dec=%d)",
                feature_set, mode, folds, len(base_enc), len(base_dec))
    baseline = score_feature_config(
        data, scalers, num_stations, num_basins,
        enc_features=base_enc, dec_features=base_dec,
        seasonal_features=seas_feats, static_vectors=static_vectors,
        station_areas_km2=station_areas_km2, forecast_table=forecast_table,
        mode=mode, folds=folds, members=members, epochs=epochs,
        patience=patience, lstm_units=lstm_units, batch_size=batch_size,
        steady_stride=steady_stride, seed=seed, force_cpu=force_cpu,
    )

    target_groups = list(groups) if groups is not None else list(FEATURE_GROUPS.keys())
    results = []
    for gname in target_groups:
        new_enc, new_dec, dropped = drop_feature_group(base_enc, base_dec, gname)
        if not dropped:
            continue
        if not new_enc or not new_dec:
            continue
        logger.info("Ablating group '%s' (dropping %d cols: %s)", gname, len(dropped), dropped)
        metrics = score_feature_config(
            data, scalers, num_stations, num_basins,
            enc_features=new_enc, dec_features=new_dec,
            seasonal_features=seas_feats, static_vectors=static_vectors,
            station_areas_km2=station_areas_km2, forecast_table=forecast_table,
            mode=mode, folds=folds, members=members, epochs=epochs,
            patience=patience, lstm_units=lstm_units, batch_size=batch_size,
            steady_stride=steady_stride, seed=seed, force_cpu=force_cpu,
        )
        delta_err = float(metrics['mean_error_pct'] - baseline['mean_error_pct'])
        decision = classify_ablation_delta(delta_err, tolerance_pct=tolerance_pct)
        results.append({
            'group': gname,
            'dropped_columns': dropped,
            'mean_error_pct': metrics['mean_error_pct'],
            'delta_mean_error_pct': delta_err,
            'day1_error_pct': metrics['day1_error_pct'],
            'day7_error_pct': metrics['day7_error_pct'],
            'peak_ratio': metrics['peak_ratio'],
            'decision': decision,
            'elapsed_s': metrics['elapsed_s'],
        })

    # Sort by highest positive delta first (most valuable feature groups on top)
    results.sort(key=lambda r: r['delta_mean_error_pct'], reverse=True)
    return {
        'feature_set': feature_set,
        'mode': mode,
        'folds': int(folds),
        'members': int(members),
        'tolerance_pct': float(tolerance_pct),
        'baseline': baseline,
        'ablations': results,
        'recommended_keep': [r['group'] for r in results if r['decision'] == 'KEEP'],
        'recommended_drop': [r['group'] for r in results if r['decision'] == 'DROP'],
        'neutral': [r['group'] for r in results if r['decision'] == 'NEUTRAL'],
    }


def to_markdown(report: dict) -> str:
    """Format an ablation report as a Markdown summary table."""
    base = report['baseline']
    lines = [
        f"# Leave-One-Group-Out Feature Ablation (`{report['feature_set']}`, `{report['mode']}`)",
        "",
        f"- **Baseline:** `{base['mean_error_pct']:.2f}%` mean error "
        f"(Day 1: `{base['day1_error_pct']:.2f}%`, Day 7: `{base['day7_error_pct']:.2f}%`, "
        f"enc={base['n_enc_features']}, dec={base['n_dec_features']}, windows={base['windows']})",
        f"- **Seed variance tolerance:** `±{report['tolerance_pct']:.2f}%`",
        "",
        "| Group | Dropped Cols | Ablated Err (%) | Delta vs Baseline (%) | Decision | Time (s) |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for r in report['ablations']:
        sign = '+' if r['delta_mean_error_pct'] >= 0 else ''
        lines.append(
            f"| `{r['group']}` | {len(r['dropped_columns'])} | "
            f"{r['mean_error_pct']:.2f} | {sign}{r['delta_mean_error_pct']:.2f} | "
            f"**{r['decision']}** | {r['elapsed_s']:.1f} |"
        )
    lines.append("")
    lines.append(f"- **KEEP:** {', '.join(report['recommended_keep']) or 'none'}")
    lines.append(f"- **DROP:** {', '.join(report['recommended_drop']) or 'none'}")
    lines.append(f"- **NEUTRAL:** {', '.join(report['neutral']) or 'none'}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Run RTX 6000 Ada Leave-One-Group-Out feature ablation')
    parser.add_argument('--base-path', default='.')
    parser.add_argument('--feature-set', default=os.getenv('OPENFLOW_FEATURE_SET', 'full'))
    parser.add_argument('--mode', default='water-year', choices=('water-year', 'leave-basin-out'))
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--members', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--lstm-units', type=int, default=int(os.getenv('OPENFLOW_LSTM_UNITS', '64') or 64))
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--steady-stride', type=int, default=2)
    parser.add_argument('--groups', nargs='*', default=None)
    parser.add_argument('--tolerance-pct', type=float, default=0.10)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args(argv)

    base_path = os.path.abspath(args.base_path)
    norm_path = os.path.join(base_path, 'openFlowML', 'normalized_data.csv')
    if not os.path.exists(norm_path):
        raise FileNotFoundError(f"Normalized dataset missing at {norm_path}; run combine_data/train first")
    data = pd.read_csv(norm_path)
    with open(os.path.join(base_path, 'scalers.json')) as f:
        scalers = json.load(f)
    with open(os.path.join(base_path, 'station_index.json')) as f:
        st_idx = json.load(f)
    with open(os.path.join(base_path, 'basin_index.json')) as f:
        ba_idx = json.load(f)

    report = run_leave_one_group_out(
        data, scalers, len(st_idx), len(ba_idx),
        feature_set=args.feature_set, groups=args.groups,
        mode=args.mode, folds=args.folds, members=args.members,
        epochs=args.epochs, lstm_units=args.lstm_units,
        batch_size=args.batch_size, steady_stride=args.steady_stride,
        tolerance_pct=args.tolerance_pct, force_cpu=args.cpu,
    )
    out_json = os.path.join(base_path, 'ablation_report.json')
    out_md = os.path.join(base_path, 'ablation_report.md')
    with open(out_json, 'w') as f:
        json.dump(report, f, indent=2)
    with open(out_md, 'w') as f:
        f.write(to_markdown(report))
    logger.info("Ablation complete: wrote %s and %s", out_json, out_md)
    return 0


if __name__ == '__main__':
    sys.exit(main())
