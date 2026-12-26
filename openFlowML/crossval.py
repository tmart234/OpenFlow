"""
Leave-water-years-out and leave-basin-out cross-validation for OpenFlow (PyTorch 2.x).

Scores the `torch_train.py` recipe across every water year or held-out basin:
each block is held out once, PyTorch ensembles are trained with identical loss,
event/lead weights, early stopping, and split-conformal band calibration, and
all held-out forecasts are pooled into one `evaluate.py` quality report plus a
per-fold summary.

  python openFlowML/crossval.py --base-path <dir>            # writes cv_report.{json,md}
  python openFlowML/crossval.py --compare a.json b.json      # A vs B, pooled and by fold
"""

import argparse
import json
import logging
import os
import tempfile
from typing import List, Optional

import numpy as np
import pandas as pd

import evaluate
import windowing

logger = logging.getLogger(__name__)

DEFAULT_FOLDS = 5
REPORT_NAME = 'cv_report'


def _mean_error(report: dict) -> Optional[float]:
    """Mean over lead days of the median absolute % error of the model."""
    err = report['all'].get('error_pct', {}).get('model')
    return round(float(np.mean(err)), 3) if err else None


def _concat_forecasts(parts: List[dict]) -> dict:
    """Concatenate per-fold evaluate.forecasts() dicts (already in real cfs units)."""
    out = {}
    for k in parts[0]:
        if k == 'quantiles':
            out[k] = parts[0][k]
        else:
            out[k] = np.concatenate([p[k] for p in parts], axis=0)
    return out


def cross_validate(data: pd.DataFrame, scalers: dict, num_stations: int, num_basins: int,
                   folds: int = DEFAULT_FOLDS, members: int = 1,
                   raw_data: Optional[pd.DataFrame] = None,
                   mode: str = 'water-year',
                   epochs: Optional[int] = None,
                   force_cpu: bool = False) -> dict:
    """
    Train and score one PyTorch ensemble of `members` per fold; pooled + per-fold report.

    `mode='water-year'` (default): leave-water-years-out CV across all stations.
    `mode='leave-basin-out'`: holds out entire HUC8 basins / stations with
    `station_idx=0` at test time to measure zero-shot transfer accuracy.
    """
    import combine_data
    import normalize_data
    import torch_model
    import torch_train
    from data import build_station_attributes as bsa

    if mode not in ('water-year', 'leave-basin-out'):
        raise ValueError(f"Unsupported CV mode {mode!r}; expected 'water-year' or 'leave-basin-out'")

    cinfo = torch_train.configure_torch_compute(force_cpu=force_cpu)
    use_static_flag = torch_train._env_bool('OPENFLOW_STATIC_ATTRIBUTES', True)
    specific_discharge = torch_train._env_bool('OPENFLOW_SPECIFIC_DISCHARGE', True)
    train_real_fc = torch_train._env_bool('OPENFLOW_TRAIN_REAL_FORECASTS', True)
    prune_dead = torch_train._env_bool('OPENFLOW_PRUNE_DEAD_FEATURES', True)
    use_seasonal = torch_train._env_bool('OPENFLOW_SEASONAL_ENCODER', False)
    feature_set = os.getenv('OPENFLOW_FEATURE_SET', 'distilled').strip() or 'distilled'
    lstm_units = torch_train._env_int('OPENFLOW_LSTM_UNITS', 64)
    seasonal_units = torch_train._env_int('OPENFLOW_SEASONAL_UNITS', 32)
    station_dropout = torch_train._env_float('OPENFLOW_STATION_DROPOUT', 0.15)
    forget_gate_bias = torch_train._env_float('OPENFLOW_FORGET_GATE_BIAS', 3.0)
    loss_type = os.getenv('OPENFLOW_LOSS', 'asymmetric_huber').strip() or 'asymmetric_huber'
    huber_delta = torch_train._env_float('OPENFLOW_HUBER_DELTA', torch_train.DEFAULT_HUBER_DELTA)
    underpredict_weight = torch_train._env_float('OPENFLOW_UNDERPREDICT_WEIGHT', torch_train.DEFAULT_UNDERPREDICT_WEIGHT)
    peak_loss_weight = torch_train._env_float('OPENFLOW_PEAK_LOSS_WEIGHT', torch_train.DEFAULT_PEAK_LOSS_WEIGHT)
    event_weight = torch_train._env_float('OPENFLOW_EVENT_WEIGHT', torch_train.DEFAULT_EVENT_WEIGHT)
    lead_power = torch_train._env_float('OPENFLOW_LEAD_WEIGHT_POWER', torch_train.DEFAULT_LEAD_WEIGHT_POWER)
    steady_stride = torch_train._env_int('OPENFLOW_STEADY_STRIDE', 1)
    n_epochs = int(epochs) if epochs is not None else torch_train._env_int('OPENFLOW_EPOCHS', torch_train.DEFAULT_EPOCHS)
    patience = torch_train._env_int('OPENFLOW_PATIENCE', torch_train.DEFAULT_PATIENCE)
    lr = torch_train._env_float('OPENFLOW_LEARNING_RATE', torch_train.DEFAULT_LR)
    quantiles = torch_model.DEFAULT_QUANTILES if torch_train._env_bool('OPENFLOW_BAND', True) else ()
    bs = int(cinfo['batch_size'])

    station_attrs = bsa.load_station_attributes()
    use_static = bool(use_static_flag and any(
        isinstance(station_attrs.get(s), dict) for s in data['site_id'].unique()))
    static_feature_names = list(bsa.STATIC_FEATURE_NAMES) if use_static else None

    station_areas_km2 = None
    if specific_discharge:
        all_sites = sorted(data['site_id'].dropna().unique())
        areas = bsa.station_areas_map(all_sites, station_attrs)
        if len(areas) == len(all_sites) and areas:
            station_areas_km2 = areas
            logger.info("CV using specific discharge (mm/day) across %d sites", len(areas))
        else:
            logger.warning("OPENFLOW_SPECIFIC_DISCHARGE=1 requested in CV but area_km2 missing; using cfs")

    forecast_table = None
    if train_real_fc:
        fc_dir = os.getenv('OPENFLOW_REFORECAST_DIR', '').strip() or combine_data._resolve_cache_dir()
        if fc_dir:
            try:
                from data import get_gefs_reforecast
                ft = get_gefs_reforecast.load_reforecast_table(fc_dir)
                if ft is not None and not ft.empty:
                    forecast_table = ft
            except Exception as e:
                logger.warning("Reforecast table skipped in CV: %s", e)

    disabled_sources = sorted(
        name for name in ('SMAP', 'DROUGHT', 'RESERVOIR', 'UPSTREAM', 'BASIN_PRECIP',
                          'ENERGY', 'HYDRO_FORCING', 'GRIDDED_SWE', 'GROUNDWATER', 'PRIOR')
        if torch_train._env_bool(f'OPENFLOW_DISABLE_{name}', False))
    active_enc_features, active_dec_features, seasonal_features = windowing.resolve_feature_set(
        feature_set=feature_set, use_seasonal_encoder=use_seasonal,
    )
    if prune_dead:
        active_enc_features, active_dec_features, _ = windowing.prune_dead_features(
            active_enc_features, active_dec_features,
            scalers=scalers, disabled_sources=disabled_sources,
            real_forecast_training=bool(forecast_table is not None and not forecast_table.empty),
            forecast_table=forecast_table,
        )
    n_seas_steps = windowing.SEASONAL_STEPS if seasonal_features else 0
    n_seas_feats = len(seasonal_features) if seasonal_features else 0

    all_sites = sorted(data['site_id'].dropna().unique())
    base_static = None
    if use_static:
        base_sc = bsa.fit_static_scalers(station_attrs, all_sites, static_feature_names)
        base_static = bsa.build_static_vectors(all_sites, station_attrs, base_sc, static_feature_names)

    seas_lookback = n_seas_steps * windowing.SEASONAL_BLOCK_DAYS if seasonal_features else 0
    base_samples = windowing.build_indexed_windows(
        data, windowing.ENCODER_DAYS, windowing.DECODER_DAYS,
        scalers=scalers, forecast_table=forecast_table, static_vectors=base_static,
        encoder_features=active_enc_features, decoder_features=active_dec_features,
        seasonal_features=seasonal_features,
        seasonal_steps=windowing.SEASONAL_STEPS,
        seasonal_block_days=windowing.SEASONAL_BLOCK_DAYS)
    base_splits = (
        base_samples.leave_basin_out_folds(n_folds=folds)
        if mode == 'leave-basin-out'
        else base_samples.water_year_folds(folds, seasonal_days=seas_lookback)
    )

    raw_wy = (pd.to_datetime(raw_data['Date']).map(windowing.water_year)
              if raw_data is not None and not raw_data.empty else None)
    fold_fcs: List[dict] = []
    per_fold = []
    total_windows = 0
    n_static = len(static_feature_names) if static_feature_names else 0
    up_idx = active_dec_features.index('upstream_change') if 'upstream_change' in active_dec_features else None

    model_kwargs = {
        'num_stations': int(num_stations),
        'num_basins': int(num_basins),
        'encoder_features': len(active_enc_features),
        'decoder_features': len(active_dec_features),
        'target_features': len(windowing.TARGET_FEATURES),
        'encoder_days': windowing.ENCODER_DAYS,
        'decoder_days': windowing.DECODER_DAYS,
        'lstm_units': int(lstm_units),
        'station_dropout': float(station_dropout),
        'basin_dropout': float(station_dropout),
        'upstream_change_index': up_idx,
        'quantiles': tuple(quantiles),
        'static_features': n_static,
        'seasonal_steps': n_seas_steps,
        'seasonal_features': n_seas_feats,
        'seasonal_units': int(seasonal_units),
        'forget_gate_bias': float(forget_gate_bias),
    }

    for k, split in enumerate(base_splits):
        fold_scalers = scalers
        fold_split = split
        _, va_base, te_base = split
        test_sites = sorted(set(te_base.site_ids()))
        te_issues = pd.DatetimeIndex(te_base.anchor_ns) + pd.Timedelta(days=windowing.ENCODER_DAYS - 1)
        va_issues = pd.DatetimeIndex(va_base.anchor_ns) + pd.Timedelta(days=windowing.ENCODER_DAYS - 1)
        test_years = sorted({int(y) for y in (te_issues.year + (te_issues.month >= 10).astype(int))})
        val_years = sorted({int(y) for y in (va_issues.year + (va_issues.month >= 10).astype(int))})

        fold_static = base_static
        if use_static:
            fit_sites = [s for s in all_sites if s not in set(test_sites)] if mode == 'leave-basin-out' else all_sites
            fold_st_sc = bsa.fit_static_scalers(station_attrs, fit_sites, static_feature_names)
            fold_static = bsa.build_static_vectors(all_sites, station_attrs, fold_st_sc, static_feature_names)

        if raw_data is not None and not raw_data.empty:
            if mode == 'leave-basin-out':
                fit_mask = (~raw_data['site_id'].isin(set(test_sites))).to_numpy()
            else:
                fit_mask = (~raw_wy.isin(set(test_years) | set(val_years))).to_numpy()
            with tempfile.TemporaryDirectory() as td:
                fold_df = normalize_data.normalize_data(
                    raw_data, artifacts_dir=td, fit_mask=fit_mask,
                    station_areas_km2=station_areas_km2)
                with open(os.path.join(td, 'scalers.json')) as f:
                    fold_scalers = json.load(f)
            fold_samples = windowing.build_indexed_windows(
                fold_df, windowing.ENCODER_DAYS, windowing.DECODER_DAYS,
                scalers=fold_scalers, forecast_table=forecast_table,
                static_vectors=fold_static,
                encoder_features=active_enc_features, decoder_features=active_dec_features,
                seasonal_features=seasonal_features,
                seasonal_steps=windowing.SEASONAL_STEPS,
                seasonal_block_days=windowing.SEASONAL_BLOCK_DAYS)
            fold_split = (fold_samples.leave_basin_out_folds(n_folds=folds)[k]
                          if mode == 'leave-basin-out'
                          else fold_samples.water_year_folds(folds, seasonal_days=seas_lookback)[k])
        elif mode == 'leave-basin-out' and use_static and fold_static is not None:
            fold_samples = windowing.build_indexed_windows(
                data, windowing.ENCODER_DAYS, windowing.DECODER_DAYS,
                scalers=fold_scalers, forecast_table=forecast_table,
                static_vectors=fold_static,
                encoder_features=active_enc_features, decoder_features=active_dec_features,
                seasonal_features=seasonal_features,
                seasonal_steps=windowing.SEASONAL_STEPS,
                seasonal_block_days=windowing.SEASONAL_BLOCK_DAYS)
            fold_split = fold_samples.leave_basin_out_folds(n_folds=folds)[k]

        tr_ds_raw, va_ds, te_ds = fold_split
        tr_keep = torch_train.adaptive_event_indices(tr_ds_raw, steady_stride=steady_stride)
        tr_ds = tr_ds_raw.subset(tr_keep)
        n_tr, n_va, n_te = len(tr_ds), len(va_ds), len(te_ds)

        if mode == 'leave-basin-out':
            logger.info("Fold %d/%d (LBO): test sites %s; train %d, val %d, test %d windows",
                        k + 1, len(base_splits), test_sites, n_tr, n_va, n_te)
        else:
            logger.info("Fold %d/%d: test water years %s; train %d, val %d, test %d windows",
                        k + 1, len(base_splits), test_years, n_tr, n_va, n_te)

        tr_y, tr_p = tr_ds.targets_and_persistence()
        va_y, va_p = va_ds.targets_and_persistence()
        tr_w = torch_train.compute_sample_weights(
            tr_p, tr_ds.station_indices(), tr_y,
            event_weight=event_weight, lead_power=lead_power, loss_type=loss_type,
        )
        va_w = torch_train.compute_sample_weights(
            va_p, va_ds.station_indices(), va_y,
            event_weight=event_weight, lead_power=lead_power, loss_type=loss_type,
        )
        nets, _ = torch_train.fit_members(
            model_kwargs, tr_ds, tr_w, va_ds, va_w,
            size=members, seed=torch_train.DEFAULT_SEED + 100 * k,
            epochs=n_epochs, patience=patience, batch_size=bs, learning_rate=lr,
            loss_type=loss_type, huber_delta=huber_delta,
            underpredict_weight=underpredict_weight, peak_loss_weight=peak_loss_weight,
            compute_info=cinfo,
        )
        net = torch_model.TorchEnsemble(nets) if len(nets) > 1 else nets[0]
        if quantiles and torch_model.has_band(net):
            torch_model.calibrate_band(net, va_ds, va_y, quantiles, device=cinfo['device'])
        pred = torch_model.predict_numpy(net, te_ds, batch_size=max(bs, 256), device=cinfo['device'])
        point = pred[torch_model.POINT_OUTPUT] if isinstance(pred, dict) else pred
        band = pred.get(torch_model.QUANTILE_OUTPUT) if isinstance(pred, dict) else None
        fc = evaluate.forecasts(
            te_ds.to_samples(), point, fold_scalers, band=band, quantiles=quantiles,
            station_areas_km2=station_areas_km2,
            encoder_features=active_enc_features,
            decoder_features=active_dec_features)
        fold_report = evaluate.build_report(fc)
        entry = {
            'fold': k,
            'windows': n_te,
            'mean_error_pct': _mean_error(fold_report),
            'error_pct': fold_report['all']['error_pct'],
            'band': fold_report['all'].get('band'),
        }
        if mode == 'leave-basin-out':
            entry['test_sites'] = test_sites
        else:
            entry['test_water_years'] = test_years
        per_fold.append(entry)
        logger.info("Fold %d: mean error %.2f%% (persistence %.2f%%)", k + 1,
                    per_fold[-1]['mean_error_pct'], np.mean(fold_report['all']['error_pct']['persistence']))
        fold_fcs.append(fc)
        total_windows += n_te

    pooled = evaluate.build_report(_concat_forecasts(fold_fcs))
    return {'mode': mode, 'backend': 'torch', 'folds': per_fold, 'pooled': pooled,
            'mean_error_pct': _mean_error(pooled),
            'n_folds': len(base_splits), 'members_per_fold': members, 'windows': total_windows,
            'flow_units': 'mm_day' if station_areas_km2 else 'cfs',
            'static_attributes': use_static,
            'seasonal_encoder': bool(seasonal_features),
            'settings': {k: v for k, v in sorted(os.environ.items()) if k.startswith('OPENFLOW_')}}


def _fold_label(f: dict) -> str:
    if 'test_sites' in f:
        return ', '.join(f['test_sites'])
    years = f.get('test_water_years') or []
    return f"{years[0]}–{years[-1]}" if years else '—'


def to_markdown(report: dict, names: Optional[dict] = None) -> str:
    mode = report.get('mode', 'water-year')
    if mode == 'leave-basin-out':
        title = f"# Cross-validation: {report['n_folds']} leave-basin-out folds (zero-shot transfer)"
        subtitle = (f"Every river/basin held out unseen (`station_idx=0`); {report['windows']} forecasts pooled. "
                    f"Mean over lead days of the median absolute % error of the daily maximum: "
                    f"**{report['mean_error_pct']:.2f}%**.")
        col_hdr = 'Held-out sites'
    else:
        title = f"# Cross-validation: {report['n_folds']} leave-water-years-out folds"
        subtitle = (f"Every water year held out once; {report['windows']} forecasts pooled. "
                    f"Mean over lead days of the median absolute % error of the daily maximum: "
                    f"**{report['mean_error_pct']:.2f}%**.")
        col_hdr = 'Test water years'
    lines = [title, '', subtitle, '',
             f'| Fold | {col_hdr} | Windows | Mean error % |',
             '|---|---|---|---|']
    for f in report['folds']:
        lines.append(f"| {f['fold'] + 1} | {_fold_label(f)} | {f['windows']} | {f['mean_error_pct']:.2f} |")
    if report.get('settings'):
        lines += ['', 'Settings: ' + ', '.join(f'`{k}={v}`' for k, v in report['settings'].items())]
    return '\n'.join(lines) + '\n\n' + evaluate.to_markdown(report['pooled'], names)


def compare(path_a: str, path_b: str) -> str:
    """Markdown: B minus A, pooled by lead day and fold by fold (negative = B better)."""
    a, b = (json.load(open(p)) for p in (path_a, path_b))
    ea, eb = a['pooled']['all']['error_pct']['model'], b['pooled']['all']['error_pct']['model']
    leads = [d for d in evaluate.REPORT_LEADS if d <= len(ea)]
    col_hdr = 'Held-out sites' if a.get('mode') == 'leave-basin-out' else 'Test water years'
    lines = ['# Cross-validation: B vs A', '', f'A: `{path_a}`  ', f'B: `{path_b}`', '',
             '| | ' + ' | '.join(f'Day {d}' for d in leads) + ' | Mean |', '|---|' + '---|' * (len(leads) + 1)]
    for label, e, m in (('A', ea, a['mean_error_pct']), ('B', eb, b['mean_error_pct'])):
        lines.append(f'| {label} | ' + ' | '.join(f'{e[d - 1]:.2f}' for d in leads) + f' | {m:.2f} |')
    lines.append('| B − A | ' + ' | '.join(f'{eb[d - 1] - ea[d - 1]:+.2f}' for d in leads)
                 + f" | {b['mean_error_pct'] - a['mean_error_pct']:+.2f} |")
    lines += ['', f'| Fold | {col_hdr} | A | B | B − A |', '|---|---|---|---|---|']
    better = 0
    for fa, fb in zip(a['folds'], b['folds']):
        d = fb['mean_error_pct'] - fa['mean_error_pct']
        better += d < 0
        lines.append(f"| {fa['fold'] + 1} | {_fold_label(fa)} | {fa['mean_error_pct']:.2f} | "
                     f"{fb['mean_error_pct']:.2f} | {d:+.2f} |")
    lines += ['', f"B is better in {better} of {len(a['folds'])} folds (mean error, lower is better)."]
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--base-path', help='directory with openFlowML/normalized_data.csv and the index JSONs')
    parser.add_argument('--mode', choices=('water-year', 'leave-basin-out'), default='water-year',
                        help='CV split strategy (water-year or leave-basin-out zero-shot transfer)')
    parser.add_argument('--folds', type=int, default=DEFAULT_FOLDS)
    parser.add_argument('--members', type=int, default=1, help='networks per fold (torch_train.py ships 3)')
    parser.add_argument('--epochs', type=int, default=None, help='override max epochs per fold')
    parser.add_argument('--cpu', action='store_true', help='force CPU execution')
    parser.add_argument('--fetch', action='store_true', help='run combine_data first (needs network)')
    parser.add_argument('--compare', nargs=2, metavar=('A', 'B'), help='compare two cv_report.json files')
    args = parser.parse_args(argv)
    if args.compare:
        print(compare(*args.compare))
        return 0
    if not args.base_path:
        parser.error('--base-path is required unless --compare is given')
    if args.fetch:
        import combine_data
        os.environ.setdefault('GITHUB_WORKSPACE', args.base_path)
        combine_data.main()
    with open(os.path.join(args.base_path, 'scalers.json')) as f:
        scalers = json.load(f)
    with open(os.path.join(args.base_path, 'station_index.json')) as f:
        num_stations = len(json.load(f))
    with open(os.path.join(args.base_path, 'basin_index.json')) as f:
        num_basins = len(json.load(f))
    data = pd.read_csv(os.path.join(args.base_path, 'openFlowML', 'normalized_data.csv'), parse_dates=['Date'])
    raw_path = os.path.join(args.base_path, 'openFlowML', 'combined_data_all_sites.csv')
    raw_data = pd.read_csv(raw_path, parse_dates=['Date']) if os.path.exists(raw_path) else None
    report = cross_validate(
        data, scalers, num_stations, num_basins, args.folds, args.members,
        raw_data=raw_data, mode=args.mode, epochs=args.epochs, force_cpu=args.cpu)
    names = {}
    try:
        from data import get_upstream
        names = {sid: cfg.get('short_name') or cfg.get('name', sid)
                 for sid, cfg in get_upstream.load_registry().items()}
    except Exception:
        pass
    with open(os.path.join(args.base_path, f'{REPORT_NAME}.json'), 'w') as f:
        json.dump(report, f, indent=2)
    md = to_markdown(report, names)
    with open(os.path.join(args.base_path, f'{REPORT_NAME}.md'), 'w') as f:
        f.write(md)
    print(md)
    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    try:
        import config as openflow_config
        _prof = openflow_config.apply_profile_defaults()
        if _prof:
            logger.info("Loaded OpenFlow config profile '%s' (openflow_config.json)", _prof.get('profile'))
    except Exception as _e:
        logger.debug("Config profile defaults skipped in crossval: %s", _e)
    raise SystemExit(main())
