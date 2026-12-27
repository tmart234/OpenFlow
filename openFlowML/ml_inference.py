"""
Run a trained OpenFlow model for one station, now: the Python reference
implementation of docs/INFERENCE.md, and what flow_forecast.py --model-dir
uses to put the ML forecast on the weekly chart.

Inputs are assembled with the SAME code that built the training data:
  - encoder (last 60 days): combine_data.fetch_and_process_data +
    merge_dataframes (flow, NOAA GHCND weather, SWE, soil moisture, drought,
    reservoirs, upstream gauges, basin zone rain/snow), then the persisted
    scalers.json. Recency fixes so the forecast starts from today:
      * flow archives that end yesterday (CO DWR) are topped up with the
        gauge's NWS (NWPS) observations through today;
      * NOAA daily data runs ~2-4 days behind, so the days between the last
        NOAA day and the last flow day are bridged: temperature interpolated
        toward the NWS gridpoint forecast for today, precipitation from the
        observed local-zone basin rain (gridMET / NWS Stage IV);
      * when no nearby GHCND station has enough data in the short recent
        window (e.g. Cisco, UT), gridMET at the gauge stands in (same units).
  - decoder (next 14 days): weather from Open-Meteo when it answers, else the
    NWS gridpoint forecast at the gauge (~7 days), then persistence of the
    last forecast day with no rain; routed upstream flow from upstream
    observations + their NWS RFC forecasts with windowing's hold rule;
    basin zone rain/snow from get_basin_precip.inference_daily with
    windowing's 7-day mask.

Units follow training: TMIN/TMAX in tenths of deg C (raw GHCND), precipitation
in mm, flows in cfs. Output: daily Min/Max Flow (cfs) for the decoder days.
"""

import json
import logging
import os
from typing import Optional

import numpy as np
import pandas as pd

import combine_data
import normalize_data
import windowing
from data import get_basin_precip, get_CODWR_flow, get_flow, get_upstream, nwps
from data.utils.get_coordinates import get_dwr_coordinates, get_usgs_coordinates

logger = logging.getLogger(__name__)

HISTORY_PAD_DAYS = 30
JSON_ARTIFACTS = ('scalers', 'station_index', 'basin_index', 'training_config')
NWS_POINTS_URL = "https://api.weather.gov/points/{lat:.4f},{lon:.4f}"


class InferenceError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------

class _OnnxModelRunner:
    """Keras-compatible `.predict()` wrapper around an ONNX Runtime CPU session."""

    def __init__(self, onnx_path: str):
        import onnxruntime as ort
        self.session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.input_types = {inp.name: inp.type for inp in self.session.get_inputs()}
        self.output_names = [out.name for out in self.session.get_outputs()]

    def predict(self, inputs: dict, verbose: int = 0):
        feed = {}
        for name in self.input_names:
            arr = np.asarray(inputs[name])
            want_int = 'int' in self.input_types.get(name, '').lower()
            feed[name] = arr.astype(np.int32 if want_int else np.float32, copy=False)
        outs = self.session.run(self.output_names, feed)
        if len(self.output_names) == 1:
            return outs[0]
        return dict(zip(self.output_names, outs))


class _TorchModelRunner:
    """Keras-compatible `.predict()` wrapper around a PyTorch `lstm_model.pt` checkpoint."""

    def __init__(self, pt_path: str):
        import torch_model
        self._tm = torch_model
        self.net = torch_model.load_checkpoint(pt_path, map_location='cpu')

    def predict(self, inputs: dict, verbose: int = 0):
        return self._tm.predict_numpy(self.net, inputs, device='cpu')


class _TripleClockTorchRunner:
    """`.predict()` wrapper around a PyTorch Triple-Clock `OpenFlowStudent.pt` / `OpenFlowTeacher.pt` checkpoint."""

    _ACCEPTED_KEYS = (
        'encoder_input', 'decoder_input', 'persistence_input',
        'hourly_encoder_input', 'hourly_decoder_input', 'hourly_persistence_input',
        'static_input', 'seasonal_input',
    )

    def __init__(self, pt_path: str):
        import torch
        import triple_clock_model as tcm
        self._torch = torch
        self.net = tcm.load_triple_clock_checkpoint(pt_path, map_location='cpu')
        self.net.eval()

    def predict(self, inputs: dict, verbose: int = 0):
        feed = {}
        for k in self._ACCEPTED_KEYS:
            if k in inputs and inputs[k] is not None:
                if k == 'static_input' and not getattr(self.net, 'has_static', False):
                    continue
                if k == 'seasonal_input' and not getattr(self.net, 'has_seasonal', False):
                    continue
                feed[k] = self._torch.from_numpy(np.asarray(inputs[k], dtype=np.float32))
        with self._torch.no_grad():
            out = self.net(feed)
        return {k: v.detach().cpu().numpy() for k, v in out.items()}


def load_artifacts(model_dir: str, with_model: bool = True,
                   backend: Optional[str] = None,
                   use_teacher: bool = False) -> dict:
    """
    scalers / indices / config (+ ONNX or PyTorch model, plus optional
    Triple-Clock `OpenFlowMeta` stacker & `tabular_gbdt.pkl` specialist)
    from a release or training dir.
    """
    art = {}
    for name in JSON_ARTIFACTS:
        path = os.path.join(model_dir, f'{name}.json')
        if not os.path.exists(path):
            raise InferenceError(f"{path} missing -- not a trained-model directory")
        with open(path) as f:
            art[name] = json.load(f)
    reg = os.path.join(model_dir, 'upstream_gauges.json')
    art['registry'] = get_upstream.load_registry(reg if os.path.exists(reg) else None)
    from data import build_station_attributes as bsa
    attr_path = os.path.join(model_dir, 'station_attributes.json')
    art['station_attributes'] = bsa.load_station_attributes(
        attr_path if os.path.exists(attr_path) else None)
    art['model_dir'] = model_dir
    art['version'] = None
    manifest = os.path.join(model_dir, 'manifest.json')
    if os.path.exists(manifest):
        with open(manifest) as f:
            art['version'] = json.load(f).get('model_version')
    # Held-out verification of this model's training recipe (evaluate.py).
    quality = os.path.join(model_dir, 'quality_report.json')
    art['quality'] = None
    if os.path.exists(quality):
        with open(quality) as f:
            art['quality'] = json.load(f)
    student_onnx = os.path.join(model_dir, 'OpenFlowStudent.onnx')
    student_pt = os.path.join(model_dir, 'OpenFlowStudent.pt')
    teacher_pt = os.path.join(model_dir, 'OpenFlowTeacher.pt')
    has_student_artifact = os.path.exists(student_onnx) or os.path.exists(student_pt)
    if not use_teacher and has_student_artifact:
        art['model_role'] = 'student'
        if art['training_config'].get('student_encoder_features'):
            art['training_config'] = dict(art['training_config'])
            art['training_config']['encoder_features'] = list(art['training_config']['student_encoder_features'])
    elif use_teacher:
        art['model_role'] = 'teacher'
        if art['training_config'].get('teacher_encoder_features'):
            art['training_config'] = dict(art['training_config'])
            art['training_config']['encoder_features'] = list(art['training_config']['teacher_encoder_features'])
    else:
        art['model_role'] = 'default'

    is_triple_clock = art['training_config'].get('architecture') == 'triple_clock_mts_lstm'
    art['architecture'] = 'triple_clock_mts_lstm' if is_triple_clock else 'dual_clock_seq2seq'
    art['meta_stacker'] = None
    art['tabular_gbdt'] = None

    if with_model:
        onnx_path = student_onnx if (not use_teacher and os.path.exists(student_onnx)) else os.path.join(model_dir, 'lstm_model.onnx')
        if use_teacher and os.path.exists(teacher_pt):
            pt_path = teacher_pt
        elif not use_teacher and os.path.exists(student_pt):
            pt_path = student_pt
        else:
            pt_path = os.path.join(model_dir, 'lstm_model.pt')
        req = (backend or os.getenv('OPENFLOW_INFERENCE_BACKEND', '') or 'auto').strip().lower()

        loaded = False
        if (not use_teacher) and (req == 'onnx' or (req == 'auto' and os.path.exists(onnx_path))):
            try:
                art['model'] = _OnnxModelRunner(onnx_path)
                art['backend'] = 'onnx'
                loaded = True
            except ImportError:
                if req == 'onnx':
                    raise
                logger.info("onnxruntime unavailable; falling back from %s", onnx_path)
        if not loaded and (req in ('torch', 'auto') and os.path.exists(pt_path)):
            art['model'] = _TripleClockTorchRunner(pt_path) if is_triple_clock else _TorchModelRunner(pt_path)
            art['backend'] = 'torch'
            loaded = True
        if not loaded:
            raise InferenceError(f"No PyTorch or ONNX model artifact found in {model_dir} (checked {onnx_path}, {pt_path})")

        # Optional Level-2 Meta-Stacker (`OpenFlowMeta.onnx` or `OpenFlowMeta.pt`)
        meta_onnx = os.path.join(model_dir, 'OpenFlowMeta.onnx')
        meta_pt = os.path.join(model_dir, 'OpenFlowMeta.pt')
        if req != 'torch' and os.path.exists(meta_onnx):
            try:
                art['meta_stacker'] = _OnnxModelRunner(meta_onnx)
                art['meta_backend'] = 'onnx'
            except ImportError:
                pass
        if art['meta_stacker'] is None and os.path.exists(meta_pt):
            try:
                import meta_stacker as ms_mod
                art['meta_stacker'] = ms_mod.load_meta_stacker(meta_pt, map_location='cpu')
                art['meta_backend'] = 'torch'
            except Exception as e:
                logger.warning("Could not load OpenFlowMeta.pt: %s", e)

        # Optional Level-1C Tabular GBDT Specialist (`tabular_gbdt.pkl`)
        gbdt_path = os.path.join(model_dir, 'tabular_gbdt.pkl')
        if os.path.exists(gbdt_path):
            try:
                import tabular_specialist
                art['tabular_gbdt'] = tabular_specialist.TabularGBDTSpecialist.load(gbdt_path)
            except Exception as e:
                logger.warning("Could not load tabular_gbdt.pkl: %s", e)
    return art


# --------------------------------------------------------------------------
# Data assembly helpers
# --------------------------------------------------------------------------

# Static fallback coordinates for registered stations when USGS/DWR site
# metadata APIs have a transient outage (e.g. Taos Box 2026-11-16).
FALLBACK_COORDS = {
    'USGS:08276500': {'lat': 36.3200333, 'lon': -105.7544444},
    'USGS:09070500': {'lat': 39.6446111, 'lon': -107.0780139},
    'USGS:09114500': {'lat': 38.5419357, 'lon': -106.9497661},
    'USGS:09163500': {'lat': 39.1327420, 'lon': -109.0270750},
    'USGS:09180000': {'lat': 38.7972081, 'lon': -109.1951142},
    'DWR:ARKCANCO':  {'lat': 38.4336240, 'lon': -105.2577840},
    'DWR:CONMOGCO':  {'lat': 37.0539540, 'lon': -106.1871450},
    'USGS:06719505': {'lat': 39.7530556, 'lon': -105.2347222},
    'DWR:CLAFTCCO':  {'lat': 40.6644262, 'lon': -105.2244271},
    'USGS:09260050': {'lat': 40.4516175, 'lon': -108.5251294},
    'USGS:09361500': {'lat': 37.2791670, 'lon': -107.8797220},
    'USGS:09188500': {'lat': 43.0190833, 'lon': -110.1188611},
    'USGS:09234500': {'lat': 40.9082930, 'lon': -109.4229140},
    'USGS:09261000': {'lat': 40.4087194, 'lon': -109.2352361},
    'USGS:09315000': {'lat': 38.9888694, 'lon': -110.1503556},
    'USGS:09180500': {'lat': 38.8105409, 'lon': -109.2934493},
    'USGS:13022500': {'lat': 43.1961111, 'lon': -110.8894444},
    'USGS:06627000': {'lat': 41.4549496, 'lon': -106.8050863},
    'USGS:09379500': {'lat': 37.1506780, 'lon': -109.8666890},
    # West Virginia / Appalachia
    'USGS:03054500': {'lat': 39.1503754, 'lon': -80.0386910},
    'USGS:03066000': {'lat': 39.1270524, 'lon': -79.4683852},
    'USGS:03068800': {'lat': 38.9131633, 'lon': -79.7703420},
    'USGS:03069500': {'lat': 39.1215556, 'lon': -79.6755278},
    'USGS:03070260': {'lat': 39.4948104, 'lon': -79.6444969},
    'USGS:03070500': {'lat': 39.6217500, 'lon': -79.7045556},
    'USGS:03076500': {'lat': 39.6536111, 'lon': -79.4083056},
    'USGS:03183500': {'lat': 37.7242874, 'lon': -80.6414680},
    'USGS:03184000': {'lat': 37.6401202, 'lon': -80.8050830},
    'USGS:03185400': {'lat': 37.9551128, 'lon': -81.0764884},
    'USGS:03187500': {'lat': 38.2953903, 'lon': -80.5264749},
    'USGS:03190400': {'lat': 38.1898321, 'lon': -80.9467658},
    'USGS:03192000': {'lat': 38.2334395, 'lon': -81.1809415},
}


def _coords(site_id: str) -> dict:
    prefix, sid = site_id.split(':', 1)
    if prefix == 'USGS':
        c = get_usgs_coordinates(sid)
    elif prefix == 'DWR':
        c = get_dwr_coordinates(sid)
    else:
        from data import gauge_providers
        gc = gauge_providers.get_coordinates(site_id)
        if gc:
            return {'lat': float(gc['lat']), 'lon': float(gc['lon'])}
        c = None
    if c:
        return {'lat': float(c['latitude']), 'lon': float(c['longitude'])}
    if site_id in FALLBACK_COORDS:
        logger.warning("Coordinate lookup failed for %s; using cached fallback coordinates", site_id)
        return dict(FALLBACK_COORDS[site_id])
    raise InferenceError(f"no coordinates for {site_id}")


MIN_FLOW_SPLICE_OVERLAP_DAYS = 3


def _flow(site_id: str, start, end, nws_lid: Optional[str] = None,
          tz: str = 'America/Denver') -> pd.DataFrame:
    """Daily Min/Max Flow; days after the archive's last day come from NWPS observations."""
    prefix, sid = site_id.split(':', 1)
    if prefix == 'DWR':
        df = get_CODWR_flow.get_historical_data(sid, start, end)
    elif prefix == 'USGS':
        df = get_flow.get_daily_flow_data(sid, start, end, prefer_dv=True)
    else:
        from data import gauge_providers
        df = gauge_providers.fetch_daily_flow(site_id, start, end)
    if not nws_lid:
        return df
    last = pd.to_datetime(df['Date']).max() if df is not None and len(df) else pd.Timestamp(start)
    try:
        obs = nwps.parse_series(nwps.get_stageflow(nws_lid), 'observed')
    except Exception as e:
        logger.info("NWPS top-up unavailable for %s: %s", nws_lid, e)
        return df
    obs = obs.dropna(subset=['flow_cfs'])
    if obs.empty:
        return df
    local = obs.set_index('time')['flow_cfs'].tz_convert(tz)
    daily = local.groupby(local.index.date).agg(['min', 'max', 'mean'])
    daily.index = pd.DatetimeIndex(daily.index)
    mean_only_archive = (prefix == 'DWR')
    if not mean_only_archive and df is not None and len(df):
        recent = df.tail(30)
        mean_only_archive = not bool((recent['Max Flow'] > recent['Min Flow'] + 1e-6).any())
    if mean_only_archive:
        # Mean-only archives (CO DWR or USGS 00003-only DV) have Min Flow == Max Flow;
        # top-up days must look the same so persistence_input never jumps.
        daily['min'] = daily['max'] = daily['mean']
    # Rescale NWPS top-up days onto the archive's training scale whenever
    # enough overlapping days exist to measure a rating-curve shift (e.g.
    # CO DWR CONMOGCO vs NWPS MOGC2 reading +196 cfs higher in Nov 2026).
    ratio_min = ratio_max = 1.0
    if df is not None and len(df):
        arch = df.copy()
        arch['_d'] = pd.to_datetime(arch['Date']).dt.normalize()
        arch = arch.groupby('_d')[['Min Flow', 'Max Flow']].mean()
        both = arch.join(daily[['min', 'max']], how='inner').dropna()
        both = both[(both['min'] > 0) & (both['max'] > 0)].tail(SPLICE_OVERLAP_DAYS)
        if len(both) >= MIN_FLOW_SPLICE_OVERLAP_DAYS:
            ratio_min = float(np.median(both['Min Flow'] / both['min']))
            ratio_max = float(np.median(both['Max Flow'] / both['max']))
            if mean_only_archive:
                ratio_min = ratio_max = 0.5 * (ratio_min + ratio_max)
            if abs(ratio_max - 1.0) > 0.05:
                logger.info("Rescaling %s NWPS top-up by %.3f (%.0f overlap days)",
                            site_id, ratio_max, len(both))
    daily = daily[(daily.index > last) & (daily.index <= pd.Timestamp(end).normalize())]
    if daily.empty:
        return df
    extra = pd.DataFrame({'Date': daily.index.strftime('%Y-%m-%d'),
                          'Min Flow': daily['min'].to_numpy() * ratio_min,
                          'Max Flow': daily['max'].to_numpy() * ratio_max})
    logger.info("Topped up %s flow with %d NWPS day(s)", site_id, len(extra))
    return pd.concat([df, extra], ignore_index=True)


# Kept under its old name; lives in the data layer so training can use it too.
gridmet_point_weather = get_basin_precip.gridmet_point_weather


def nws_point_daily(lat: float, lon: float, tz: str) -> pd.DataFrame:
    """Daily TMIN/TMAX (tenths deg C) + precipitation (mm) from the NWS gridpoint forecast at a point."""
    from data.utils import data_utils
    r = data_utils.request_with_retry(NWS_POINTS_URL.format(lat=lat, lon=lon),
                                      headers=get_basin_precip.NWS_HEADERS)
    if r is None:
        return pd.DataFrame(columns=['TMIN', 'TMAX', 'precipitation'])
    p = r.json()['properties']
    g = data_utils.request_with_retry(p['forecastGridData'], headers=get_basin_precip.NWS_HEADERS)
    if g is None:
        return pd.DataFrame(columns=['TMIN', 'TMAX', 'precipitation'])
    hourly = get_basin_precip.parse_nws_gridpoint(g.json()).tz_convert(tz)
    grp = hourly.groupby(hourly.index.date)
    out = pd.DataFrame({'TMIN': grp['temp_c'].min() * 10.0,
                        'TMAX': grp['temp_c'].max() * 10.0,
                        'precipitation': grp['precip_mm'].sum(min_count=1)})
    out.index = pd.DatetimeIndex(out.index, name='Date')
    return out


def forecast_weather(lat: float, lon: float, tz: str, days: int = 16,
                     site_id: Optional[str] = None) -> pd.DataFrame:
    """
    Daily forecast weather in training units; Open-Meteo extended forecast
    (TMIN/TMAX tenths deg C, precipitation mm, srad MJ/m^2/day, pet mm/day,
    vpd kPa, precip_max1h/max3h/wet_hours) + 31-member ensemble spread when
    available, falling back cleanly to basic Open-Meteo or NWS gridpoints.
    """
    try:
        from data import get_forecast, get_hydro_forcing
        want_band_energy = not combine_data._disabled('OPENFLOW_DISABLE_ENERGY')
        multicoord_int = (
            os.getenv('OPENFLOW_HYDRO_MULTICOORD', '1').strip() not in ('0', 'false', 'False')
            and not combine_data._disabled('OPENFLOW_DISABLE_HYDRO_FORCING')
        )
        extra_coords = (
            get_hydro_forcing._resolve_watershed_coords(site_id, lat, lon)
            if (site_id and (want_band_energy or multicoord_int)) else None
        )
        use_multimodel = os.getenv('OPENFLOW_MULTIMODEL_FORECAST', '0').strip().lower() in ('1', 'true', 'yes')
        om = None
        if use_multimodel:
            try:
                om = get_forecast.get_open_meteo_multimodel_forecast(
                    lat, lon, days=days, temperature_unit='celsius', timezone=tz,
                    extra_coords=extra_coords, multicoord_intensity=multicoord_int)
            except Exception as e:
                logger.debug("Multi-NWP forecast fallback (%s)", e)
                om = None
        if om is None or om.empty:
            try:
                om = get_forecast.get_open_meteo_extended_forecast(
                    lat, lon, days=days, temperature_unit='celsius', timezone=tz,
                    extra_coords=extra_coords, multicoord_intensity=multicoord_int)
            except TypeError:
                om = get_forecast.get_open_meteo_extended_forecast(
                    lat, lon, days=days, temperature_unit='celsius', timezone=tz)
        if om is None or om.empty:
            om = get_forecast.get_open_meteo_forecast(lat, lon, days=days, temperature_unit='celsius')
        if om is not None and not om.empty:
            om = om.set_index(pd.DatetimeIndex(pd.to_datetime(om['Date']), name='Date'))
            om = om.drop(columns=['Date'], errors='ignore')
            om[['TMIN', 'TMAX']] = om[['TMIN', 'TMAX']].astype(float) * 10.0
            try:
                ens = get_forecast.get_open_meteo_ensemble(lat, lon, days=days, timezone=tz)
                if ens is not None and not ens.empty:
                    ens = ens.set_index(pd.DatetimeIndex(pd.to_datetime(ens['Date']), name='Date'))
                    for c in windowing.ENSEMBLE_SPREAD_FEATURES:
                        if c in ens.columns:
                            om[c] = ens[c].reindex(om.index)
            except Exception as e:
                logger.debug("Open-Meteo ensemble spread unavailable (%s)", e)
            return om.apply(pd.to_numeric, errors='coerce')
    except Exception as e:
        logger.info("Open-Meteo forecast unavailable (%s); using NWS", e)
    return nws_point_daily(lat, lon, tz)


SPLICE_OVERLAP_DAYS = 14


def splice_on_training_scale(archive: pd.Series, nwps_daily: pd.Series) -> pd.Series:
    """
    One daily series on the training data's scale: the archive (the source
    the model trained on) wherever it has a value, then the NWPS days after
    it ends (observations, then the RFC forecast), multiplied by the median
    archive / NWPS ratio over their last SPLICE_OVERLAP_DAYS common days.
    The two can disagree: in Oct 2026 the CO DWR Lobatos record read ~0.5x
    the USGS-based NWPS series, so letting NWPS overwrite the archive fed the
    model an upstream level it never saw in training.
    """
    archive = archive.dropna() if archive is not None else pd.Series(dtype=float)
    nwps_daily = nwps_daily.dropna() if nwps_daily is not None else pd.Series(dtype=float)
    if archive.empty:
        return nwps_daily
    if nwps_daily.empty:
        return archive
    both = pd.concat([archive, nwps_daily], axis=1, keys=['a', 'n']).dropna()
    both = both[both['n'] > 0].tail(SPLICE_OVERLAP_DAYS)
    ratio = float(np.median(both['a'] / both['n'])) if len(both) else 1.0
    tail = nwps_daily[nwps_daily.index > archive.index.max()] * ratio
    return pd.concat([archive, tail]).sort_index()


def _routed_upstream(site_id: str, cfg: Optional[dict], days: pd.DatetimeIndex,
                     history_start) -> pd.DataFrame:
    """Routed upstream_flow + observed flag for `days` from observed daily means + RFC forecasts."""
    out = pd.DataFrame({'upstream_flow': np.nan}, index=days)
    if not cfg or not cfg.get('upstream'):
        return out
    series = {}
    # Upstream gauges plus the anchor gauge, if the station has one
    # (get_upstream.anchored_daily): observed history + NWPS obs/forecast.
    for g in cfg['upstream'] + ([cfg['anchor']] if cfg.get('anchor') else []):
        hist = get_upstream.fetch_daily_mean(g['site_id'], history_start, days[-1])
        payload = nwps.get_stageflow(g['nws_lid']) if g.get('nws_lid') else None
        nwps_daily = []
        for kind in ('observed', 'forecast'):
            h = nwps.hourly(nwps.parse_series(payload, kind)) if payload else pd.Series(dtype=float)
            if len(h):
                d = h.tz_convert(cfg.get('timezone', 'UTC'))
                d = d.groupby(d.index.date).mean()
                d.index = pd.DatetimeIndex(d.index)
                nwps_daily.append(d)
        nw = pd.concat(nwps_daily) if nwps_daily else pd.Series(dtype=float)
        nw = nw[~nw.index.duplicated(keep='last')].sort_index()
        series[g['site_id']] = splice_on_training_scale(hist, nw)
    routed = get_upstream.routed_daily(series, cfg)
    out['upstream_flow'] = routed.reindex(days)
    return out


# --------------------------------------------------------------------------
# Feature assembly
# --------------------------------------------------------------------------

def _mirror_disabled_sources(cfg_tc: dict, scalers: Optional[dict] = None) -> None:
    """
    Switch off the same data sources the model was trained without, so it
    sees the placeholders it learned. Older configs don't record this; SMAP
    then counts as off unless Earthdata credentials are present (it cannot be
    fetched without them). Also disables any optional source whose scaler is
    the constant-zero signature (mean == 0.0, scale == 1.0), and skips new
    Phase 1-7 fetches when loading a legacy release whose schema omits them.
    """
    disabled = cfg_tc.get('disabled_sources')
    if disabled is None:
        disabled = [] if os.getenv('EARTHDATA_USERNAME') else ['SMAP']
    disabled = set(disabled)
    if scalers:
        def _is_dead(col: str) -> bool:
            p = scalers.get(col)
            return bool(p and p.get('mean') == 0.0 and p.get('scale') == 1.0)
        if _is_dead('drought_index'):
            disabled.add('DROUGHT')
        if _is_dead('soil_moisture'):
            disabled.add('SMAP')
        if _is_dead('snodas_swe'):
            disabled.add('SNODAS')
        if _is_dead('grace_tws_anom'):
            disabled.add('GRACE')
        if _is_dead('mrms_precip_max1h'):
            disabled.add('MRMS')
        if (_is_dead('reservoir_storage') and _is_dead('reservoir_release')
                and all(_is_dead(c) for c in windowing.RESERVOIR_PHYSICS_FEATURES if c in scalers)):
            disabled.add('RESERVOIR')
        if _is_dead('srad') and _is_dead('pet'):
            disabled.add('ENERGY')
        if _is_dead('sm_surface') and _is_dead('precip_max1h'):
            disabled.add('HYDRO_FORCING')
        if _is_dead('swe_mid') and _is_dead('swe_high'):
            disabled.add('GRIDDED_SWE')
        if _is_dead('gw_storage_index'):
            disabled.add('GROUNDWATER')
        if _is_dead('prior_flow'):
            disabled.add('PRIOR')
    enc_cols = cfg_tc.get('encoder_features')
    dec_cols = cfg_tc.get('decoder_features')
    if enc_cols is not None or dec_cols is not None:
        all_cols = set(enc_cols or ()) | set(dec_cols or ())
        if not (all_cols & set(windowing.ENERGY_FEATURES)):
            disabled.add('ENERGY')
        if not (all_cols & (set(windowing.INTENSITY_FEATURES) | set(windowing.HYDRO_SM_FEATURES))):
            disabled.add('HYDRO_FORCING')
        if not (all_cols & set(windowing.GRIDDED_SWE_FEATURES)):
            disabled.add('GRIDDED_SWE')
        if 'gw_storage_index' not in all_cols:
            disabled.add('GROUNDWATER')
        if 'prior_flow' not in all_cols:
            disabled.add('PRIOR')
        if 'soil_moisture' not in all_cols:
            disabled.add('SMAP')
        if 'snodas_swe' not in all_cols:
            disabled.add('SNODAS')
        if 'grace_tws_anom' not in all_cols:
            disabled.add('GRACE')
        if 'mrms_precip_max1h' not in all_cols:
            disabled.add('MRMS')
        res_all = ({'reservoir_storage', 'reservoir_release', 'reservoir_observed'}
                   | set(windowing.RESERVOIR_PHYSICS_FEATURES)
                   | set(windowing.RESERVOIR_DECODER_FEATURES))
        if not (all_cols & res_all):
            disabled.add('RESERVOIR')
    for name in sorted(disabled):
        os.environ[f'OPENFLOW_DISABLE_{name}'] = '1'


def prepare_inputs(site_id: str, art: dict, today=None, tz: Optional[str] = None) -> dict:
    """
    Build the model inputs for `site_id` as of `today` (local date).
    Schema-driven from `art['training_config']` so legacy releases, Phase 1-5
    models, and Phase 7-8 Dual-Clock models all run seamlessly.
    Returns {'inputs', 'anchor', 'dates', 'info'}; no TensorFlow needed.
    """
    cfg_tc = art['training_config']
    scalers = art.get('scalers') or {}
    enc_cols = list(cfg_tc.get('encoder_features') or windowing.ENCODER_FEATURES)
    dec_cols = list(cfg_tc.get('decoder_features') or windowing.DECODER_FEATURES)
    target_cols = list(cfg_tc.get('target_features') or windowing.TARGET_FEATURES)
    seasonal_feats = list(cfg_tc.get('seasonal_features') or [])
    seas_steps = int(cfg_tc.get('seasonal_steps') or windowing.SEASONAL_STEPS)
    seas_block = int(cfg_tc.get('seasonal_block_days') or windowing.SEASONAL_BLOCK_DAYS)
    all_model_cols = set(enc_cols) | set(dec_cols) | set(seasonal_feats)

    # Save/restore env vars for optional sources and physics toggles so
    # alternating legacy and new models within one process never leaks flags.
    saved_env = {f'OPENFLOW_DISABLE_{k}': os.environ.get(f'OPENFLOW_DISABLE_{k}')
                 for k in ('SMAP', 'SNODAS', 'GRACE', 'MRMS', 'DROUGHT', 'RESERVOIR', 'UPSTREAM', 'BASIN_PRECIP',
                           'ENERGY', 'HYDRO_FORCING', 'GRIDDED_SWE', 'GROUNDWATER', 'PRIOR')}
    saved_env['OPENFLOW_SEASONAL_SNOW_DENSITY'] = os.environ.get('OPENFLOW_SEASONAL_SNOW_DENSITY')
    saved_env['OPENFLOW_HYDRO_MULTICOORD'] = os.environ.get('OPENFLOW_HYDRO_MULTICOORD')
    saved_env['OPENFLOW_MULTIMODEL_FORECAST'] = os.environ.get('OPENFLOW_MULTIMODEL_FORECAST')
    _mirror_disabled_sources(cfg_tc, scalers)
    if 'seasonal_snow_density' in cfg_tc:
        os.environ['OPENFLOW_SEASONAL_SNOW_DENSITY'] = '1' if cfg_tc['seasonal_snow_density'] else '0'
    if 'hydro_multicoord' in cfg_tc:
        os.environ['OPENFLOW_HYDRO_MULTICOORD'] = '1' if cfg_tc['hydro_multicoord'] else '0'
    if 'multimodel_forecast' in cfg_tc:
        os.environ['OPENFLOW_MULTIMODEL_FORECAST'] = '1' if cfg_tc['multimodel_forecast'] else '0'
    try:
        from data import gauge_providers
        enc_days, dec_days = cfg_tc['encoder_days'], cfg_tc['decoder_days']
        reg = art['registry'].get(site_id)
        prefix, sid = site_id.split(':', 1)
        coords = _coords(site_id)
        is_us = gauge_providers.is_us_site(site_id, lat=coords['lat'], lon=coords['lon'])
        tz = tz or (reg or {}).get('timezone') or (
            'America/Denver' if is_us else gauge_providers.resolve_timezone(coords['lat'], coords['lon'])
        )
        now = pd.Timestamp.now(tz=tz) if today is None else pd.Timestamp(today)
        today = (now.tz_convert(tz).tz_localize(None) if now.tzinfo else now).normalize()
        hist_days = max(enc_days, seas_steps * seas_block) if seasonal_feats else enc_days
        if 'wb_365d' in all_model_cols and 'wb_365d' in scalers:
            hist_days = max(hist_days, enc_days + 365)
        elif 'wb_90d' in all_model_cols and 'wb_90d' in scalers:
            hist_days = max(hist_days, enc_days + 90)
        start = today - pd.Timedelta(days=hist_days + HISTORY_PAD_DAYS)

        flow = _flow(site_id, start.to_pydatetime(), today.to_pydatetime(),
                     nws_lid=(reg or {}).get('nws_lid'), tz=tz)
        if flow is None or flow.empty:
            raise InferenceError(f"no recent flow for {site_id}")
        wx_source = cfg_tc.get('weather_source', 'noaa')
        hydro_source = cfg_tc.get('hydro_source')
        gw_baselines = cfg_tc.get('gw_baselines')
        want_long_gw = bool(
            'gw_storage_index' in all_model_cols
            and 'gw_storage_index' in scalers
            and not gw_baselines
        )
        fetched = combine_data.fetch_and_process_data(
            prefix, sid, start.to_pydatetime(), today.to_pydatetime(), flow,
            noaa_fallback=gridmet_point_weather if is_us else None, coords=coords,
            weather_source_override=wx_source,
            hydro_source_override=hydro_source,
            include_historical_prior=False,
            gw_baselines=gw_baselines,
            fetch_long_gw_baseline=want_long_gw)
        if not fetched or fetched.get('noaa_data') is None or fetched['noaa_data'].empty:
            raise InferenceError(f"no weather data for {site_id} (NOAA GHCND and the gridMET fallback both empty)")

        # Bridge the NOAA/gridMET reporting lag up to the last flow day.
        flow_last = pd.to_datetime(flow['Date']).max().normalize()
        noaa = fetched['noaa_data'].copy()
        noaa['Date'] = pd.to_datetime(noaa['Date'])
        noaa = noaa.groupby('Date')[['TMIN', 'TMAX', 'precipitation']].mean()
        noaa_last = noaa.dropna(subset=['TMIN', 'TMAX']).index.max()
        try:
            weather_fc = forecast_weather(coords['lat'], coords['lon'], tz, site_id=site_id)
        except TypeError:
            weather_fc = forecast_weather(coords['lat'], coords['lon'], tz)
        if (not is_us) or combine_data._disabled('OPENFLOW_DISABLE_BASIN_PRECIP'):
            _z_days = pd.date_range(today - pd.Timedelta(days=enc_days - 1),
                                    today + pd.Timedelta(days=dec_days), name='Date')
            zones_daily = pd.DataFrame(
                np.nan, index=_z_days, columns=get_basin_precip.FEATURE_COLUMNS)
            zones_daily['source'] = ''
            zones_daily[get_basin_precip.OBSERVED_COLUMN] = 0
        else:
            pre_obs = None
            pre_gm = fetched.get('basin_zone_gridmet')
            if isinstance(pre_gm, pd.DataFrame) and not pre_gm.empty:
                zone_cfg = get_basin_precip.basin_zones.station_zones(site_id)
                if zone_cfg is not None:
                    pre_obs = get_basin_precip.observed_daily(
                        zone_cfg, today - pd.Timedelta(days=enc_days - 1), today, gridmet=pre_gm)
            if pre_obs is not None:
                try:
                    zones_daily = get_basin_precip.inference_daily(
                        site_id, today=today, encoder_days=enc_days,
                        decoder_days=dec_days, tz=tz, observed=pre_obs)
                except TypeError:
                    zones_daily = get_basin_precip.inference_daily(
                        site_id, today=today, encoder_days=enc_days,
                        decoder_days=dec_days, tz=tz)
            else:
                zones_daily = get_basin_precip.inference_daily(
                    site_id, today=today, encoder_days=enc_days,
                    decoder_days=dec_days, tz=tz)
        bridged = []
        if pd.notna(noaa_last) and noaa_last < flow_last:
            gap = pd.date_range(noaa_last + pd.Timedelta(days=1), flow_last)
            target = weather_fc.reindex([today]).iloc[0] if today in weather_fc.index else noaa.loc[noaa_last]
            last = noaa.loc[noaa_last]
            for i, d in enumerate(gap, start=1):
                w = i / len(gap)
                local = zones_daily.loc[d, ['rain_local', 'snow_local']].sum() \
                    if d in zones_daily.index and zones_daily.loc[d, 'basin_precip_observed'] else 0.0
                noaa.loc[d] = [(1 - w) * last['TMIN'] + w * target['TMIN'],
                               (1 - w) * last['TMAX'] + w * target['TMAX'], float(local)]
                bridged.append(str(d.date()))
        noaa_df = noaa.reset_index()

        # Live RFC/NWM (US) or GloFAS v4 (Global) prior when the model uses prior_flow.
        prior_live = pd.DataFrame(columns=['Date', 'prior_flow'])
        want_prior = ('prior_flow' in all_model_cols and 'prior_flow' in scalers
                      and not combine_data._disabled('OPENFLOW_DISABLE_PRIOR'))
        if want_prior:
            try:
                from data import gauge_providers, get_glofas_prior, get_nwm_prior
                is_us = gauge_providers.is_us_site(site_id, lat=coords['lat'], lon=coords['lon'])
                psrc = get_glofas_prior.prior_source(cfg_tc.get('prior_source'))
                if is_us and psrc != 'glofas':
                    try:
                        prior_live = get_nwm_prior.fetch_live_prior(
                            site_id, nws_lid=(reg or {}).get('nws_lid'),
                            usgs_id=(reg or {}).get('usgs_id'), tz=tz,
                            observed_flow=flow)
                    except TypeError:
                        prior_live = get_nwm_prior.fetch_live_prior(
                            site_id, nws_lid=(reg or {}).get('nws_lid'),
                            usgs_id=(reg or {}).get('usgs_id'), tz=tz)
                else:
                    prior_live = get_glofas_prior.fetch_global_prior_live(
                        site_id, coords['lat'], coords['lon'],
                        nws_lid=(reg or {}).get('nws_lid'),
                        usgs_id=(reg or {}).get('usgs_id'), tz=tz,
                        observed_flow=flow, forecast_days=dec_days,
                        source_override=psrc)
            except Exception as e:
                logger.warning("Live hydrological prior unavailable for %s: %s", site_id, e)

        merged = combine_data.merge_dataframes(
            noaa_df, flow, site_id, start.to_pydatetime(), today.to_pydatetime(),
            swe_data=fetched['swe_data'], sm_data=fetched['sm_data'],
            drought_data=fetched['drought_data'], reservoir_data=fetched['reservoir_data'],
            huc8=fetched['huc8'], upstream_data=fetched.get('upstream_data'),
            upstream_known_days=fetched.get('upstream_known_days', 0),
            basin_precip_data=fetched.get('basin_precip_data'),
            energy_data=fetched.get('energy_data'),
            hydro_data=fetched.get('hydro_data'),
            gridded_swe_data=fetched.get('gridded_swe_data'),
            prior_data=prior_live if not prior_live.empty else fetched.get('prior_data'),
            gw_data=fetched.get('gw_data'),
            snodas_data=fetched.get('snodas_data'),
            grace_data=fetched.get('grace_data'),
            mrms_data=fetched.get('mrms_data'))
        if merged.empty:
            raise InferenceError(f"no usable merged rows for {site_id}")
        merged['Date'] = pd.to_datetime(merged['Date'])
        merged = merged.sort_values('Date').reset_index(drop=True)
        # The most recent contiguous encoder window.
        tail = merged.iloc[-enc_days:]
        if len(tail) < enc_days or (tail['Date'].diff().dropna() != pd.Timedelta(days=1)).any():
            raise InferenceError(f"{site_id}: last {enc_days} days are not contiguous after gap handling")
        anchor = tail['Date'].iloc[-1]
        # Latest basin precip (gridMET lags; Stage IV fills) for encoder rows.
        tail = tail.copy()
        zd = zones_daily.reindex(tail['Date'])
        fill = (tail['basin_precip_observed'].to_numpy() == 0) & (zd['basin_precip_observed'].to_numpy() == 1)
        for c in get_basin_precip.FEATURE_COLUMNS:
            tail.loc[fill, c] = zd[c].to_numpy()[fill]
        tail.loc[fill, 'basin_precip_observed'] = 1

        # Decoder rows.
        dates = pd.date_range(anchor + pd.Timedelta(days=1), periods=dec_days, name='Date')
        dec = pd.DataFrame({'Date': dates})
        wx = weather_fc.reindex(dates)
        known_wx = wx[['TMIN', 'TMAX']].notna().all(axis=1)
        last_known = wx[known_wx].iloc[-1] if known_wx.any() else tail.iloc[-1]
        dec['TMIN'] = wx['TMIN'].fillna(last_known['TMIN']).to_numpy()
        dec['TMAX'] = wx['TMAX'].fillna(last_known['TMAX']).to_numpy()
        dec['precipitation'] = wx['precipitation'].fillna(0.0).to_numpy()

        # Extended energy & sub-daily precip intensity from weather_fc.
        for group, obs_col in ((windowing.ENERGY_FEATURES, 'energy_observed'),
                               (windowing.INTENSITY_FEATURES, 'precip_intensity_observed')):
            if all(c in wx.columns for c in group):
                sub = wx[group].apply(pd.to_numeric, errors='coerce')
                ok_mask = sub.notna().all(axis=1)
                for c in group:
                    dec[c] = sub[c].fillna(0.0).to_numpy()
                dec[obs_col] = ok_mask.astype(int).to_numpy()
            else:
                for c in group:
                    dec[c] = 0.0
                dec[obs_col] = 0

        up_cfg = get_upstream.upstream_config(site_id, art['registry'])
        all_up_days = pd.DatetimeIndex(tail['Date']).union(dates)
        up_all = _routed_upstream(site_id, up_cfg, all_up_days, start)
        # Backfill missing recent encoder upstream days (e.g. anchor day when the
        # upstream archive lags behind target flow) from the spliced NWPS series so
        # enc['upstream_observed'][-1] stays valid and upstream_change doesn't zero out.
        up_tail = up_all['upstream_flow'].reindex(pd.DatetimeIndex(tail['Date'])).to_numpy()
        fill_up = (tail['upstream_observed'].to_numpy() == 0) & np.isfinite(up_tail)
        if fill_up.any():
            tail.loc[fill_up, 'upstream_flow'] = up_tail[fill_up]
            tail.loc[fill_up, 'upstream_observed'] = 1
        up = up_all.reindex(dates)
        dec['upstream_flow'] = up['upstream_flow'].to_numpy()
        dec['upstream_observed'] = up['upstream_flow'].notna().astype(int).to_numpy()

        zd = zones_daily.reindex(dates)
        for c in get_basin_precip.FEATURE_COLUMNS:
            dec[c] = zd[c].to_numpy()
        dec['basin_precip_observed'] = zd['basin_precip_observed'].fillna(0).astype(int).to_numpy()

        # Decoder physics/operator prior (RFC + NWM or GloFAS).
        if not prior_live.empty:
            pr_s = (prior_live.assign(Date=pd.to_datetime(prior_live['Date']).dt.normalize())
                    .groupby('Date')['prior_flow'].mean().reindex(dates))
            dec['prior_flow'] = pr_s.to_numpy(dtype=float)
            dec['prior_observed'] = pr_s.notna().astype(int).to_numpy()
        else:
            dec['prior_flow'] = np.nan
            dec['prior_observed'] = 0

        # Zero-auth planned reservoir releases (NWS NWPS / CBRFC dam-outflow forecasts)
        res_known_days = 0
        want_res_dec = (
            all(c in dec_cols for c in windowing.RESERVOIR_DECODER_FEATURES)
            and not combine_data._disabled('OPENFLOW_DISABLE_RESERVOIR')
        )
        if want_res_dec:
            try:
                from data import get_reservoir
                planned_rel = get_reservoir.fetch_live_planned_release(site_id, dates, tz=tz)
                dec['reservoir_release'] = planned_rel.to_numpy(dtype=float)
                dec['reservoir_storage'] = float(tail['reservoir_storage'].iloc[-1]) if 'reservoir_storage' in tail.columns else 0.0
                dec['reservoir_observed'] = planned_rel.notna().astype(int).to_numpy()
                res_known_map = cfg_tc.get('reservoir_known_days') or {}
                if site_id in res_known_map:
                    res_known_days = int(res_known_map[site_id])
                else:
                    res_known_days = get_reservoir.site_known_days(site_id, dec_days)
            except Exception as e:
                logger.debug("Planned reservoir release unavailable for %s: %s", site_id, e)
                dec['reservoir_release'] = np.nan
                dec['reservoir_observed'] = 0
        else:
            dec['reservoir_release'] = np.nan
            dec['reservoir_observed'] = 0

        from data import build_station_attributes as bsa
        station_attrs = art.get('station_attributes') or {}
        flow_units = cfg_tc.get('flow_units', 'cfs')
        area_km2 = None
        if isinstance(cfg_tc.get('station_areas_km2'), dict) and site_id in cfg_tc['station_areas_km2']:
            area_km2 = float(cfg_tc['station_areas_km2'][site_id])
        if not area_km2:
            area_km2 = bsa.station_area_km2(site_id, station_attrs)
        if not area_km2:
            meta_area = gauge_providers.get_metadata(site_id).get('area_km2')
            if meta_area:
                area_km2 = float(meta_area)
        if flow_units == 'mm_day' and (not area_km2 or area_km2 <= 0.0):
            raise InferenceError(f"Model expects specific discharge (mm/day) but area_km2 missing for {site_id}")

        def _scale_frame(df_in: pd.DataFrame) -> pd.DataFrame:
            f = normalize_data.add_day_of_year_features(df_in.copy(), latitudes=coords['lat'])
            for c in ('upstream_flow', 'prior_flow', *get_basin_precip.FEATURE_COLUMNS,
                      *windowing.ENERGY_FEATURES, *windowing.INTENSITY_FEATURES):
                if c in f.columns:
                    f[c] = pd.to_numeric(f[c], errors='coerce')
            if flow_units == 'mm_day':
                for col in normalize_data.SPECIFIC_DISCHARGE_COLUMNS:
                    if col in f.columns:
                        f[col] = normalize_data.cfs_to_specific(
                            pd.to_numeric(f[col], errors='coerce').to_numpy(dtype=float), area_km2)
            if any(c in all_model_cols for c in windowing.PHYSICS_DISTILLED_FEATURES):
                from data import hydro_state
                phys_f = hydro_state.compute_physics_interactions(f, site_id=site_id)
                for col in windowing.PHYSICS_DISTILLED_FEATURES:
                    f[col] = phys_f[col].to_numpy(dtype=float)
            if (any(c in all_model_cols for c in windowing.RESERVOIR_PHYSICS_FEATURES)
                    or all(c in dec_cols for c in windowing.RESERVOIR_DECODER_FEATURES)):
                from data import hydro_state
                res_f = hydro_state.compute_reservoir_physics(f, site_id=site_id, area_km2=area_km2)
                for col in windowing.RESERVOIR_PHYSICS_FEATURES:
                    f[col] = res_f[col].to_numpy(dtype=float)
            f = normalize_data.apply_scalers(f, scalers)
            # Any optional Phase 1-7 column absent from scalers stays neutral 0.0.
            for col in windowing.OPTIONAL_DATASET_FEATURES:
                if col in f.columns and col not in scalers and not col.endswith('_observed'):
                    f[col] = 0.0
                    ind = normalize_data.SCALER_FIT_MASKS.get(col)
                    if ind and ind in f.columns:
                        f[ind] = 0
            for col, ind in normalize_data.SCALER_FIT_MASKS.items():
                if col in f and ind in f:
                    f.loc[f[ind].fillna(0) == 0, col] = 0.0
            return f

        # Scale exactly like training.
        frame = _scale_frame(pd.concat([tail, dec], ignore_index=True))
        enc = frame.iloc[:enc_days]
        decf = frame.iloc[enc_days:].reset_index(drop=True)

        enc_X = enc.reindex(columns=enc_cols, fill_value=0.0).to_numpy(dtype=float)
        dec_df = decf.reindex(columns=dec_cols, fill_value=0.0).copy()
        for col in windowing.ALL_WINDOW_BUILT_DECODER_FEATURES:
            if col in dec_df.columns:
                dec_df[col] = 0.0
        dec_X = dec_df.to_numpy(dtype=float)

        t_idx = [enc_cols.index(c) for c in target_cols]
        known_map = cfg_tc.get('upstream_known_days') or {}
        if site_id in known_map:
            known_days = int(known_map[site_id])
        else:
            known_days = get_upstream.known_days(up_cfg, dec_days)
        if 'upstream_flow' in dec_cols and 'upstream_known' in dec_cols:
            up_col = dec_cols.index('upstream_flow')
            up_known_col = dec_cols.index('upstream_known')
            dec_X[:, up_col], dec_X[:, up_known_col] = windowing.upstream_decoder_window(
                decf['upstream_flow'].to_numpy(dtype=float), decf['upstream_observed'].to_numpy(dtype=float),
                known_days, enc['upstream_flow'].iloc[-1], enc['upstream_observed'].iloc[-1])
            if 'upstream_change' in dec_cols:
                uc_mode = cfg_tc.get('upstream_change_mode', 'legacy')
                if uc_mode == 'mass_balance_hold':
                    dec_X[:, dec_cols.index('upstream_change')] = windowing.upstream_change(
                        dec_X[:, up_col], dec_X[:, up_known_col], enc['upstream_flow'].iloc[-1],
                        enc['upstream_observed'].iloc[-1], hold_beyond_known=True,
                        scalers=scalers, anchor_flow_scaled=enc_X[-1, t_idx])
                elif uc_mode == 'scaled_hold':
                    dec_X[:, dec_cols.index('upstream_change')] = windowing.upstream_change(
                        dec_X[:, up_col], dec_X[:, up_known_col], enc['upstream_flow'].iloc[-1],
                        enc['upstream_observed'].iloc[-1], hold_beyond_known=True)
                else:
                    dec_X[:, dec_cols.index('upstream_change')] = windowing.upstream_change(
                        dec_X[:, up_col], dec_X[:, up_known_col], enc['upstream_flow'].iloc[-1],
                        enc['upstream_observed'].iloc[-1], hold_beyond_known=False)

        if all(c in dec_cols for c in windowing.RESERVOIR_DECODER_FEATURES):
            res_fc_col = dec_cols.index('reservoir_release_fc')
            res_k_col = dec_cols.index('reservoir_release_known')
            res_src = 'reservoir_release_mm' if ('reservoir_release_mm' in scalers and 'reservoir_release_mm' in decf.columns) else 'reservoir_release'
            if res_src in decf.columns and 'reservoir_observed' in decf.columns:
                dec_X[:, res_fc_col], dec_X[:, res_k_col] = windowing.reservoir_release_decoder_window(
                    decf[res_src].to_numpy(dtype=float),
                    decf['reservoir_observed'].to_numpy(dtype=float),
                    res_known_days,
                    float(enc[res_src].iloc[-1]) if res_src in enc.columns else 0.0,
                    float(enc['reservoir_observed'].iloc[-1]) if 'reservoir_observed' in enc.columns else 0.0,
                )

        if all(c in dec_cols for c in windowing.BASIN_PRECIP_FEATURES) and 'basin_precip_known' in dec_cols:
            bp_cols = [dec_cols.index(c) for c in windowing.BASIN_PRECIP_FEATURES]
            bp_known = dec_cols.index('basin_precip_known')
            dec_X[:, bp_cols], dec_X[:, bp_known] = windowing.basin_precip_decoder_window(
                decf[windowing.BASIN_PRECIP_FEATURES].to_numpy(dtype=float),
                decf['basin_precip_observed'].to_numpy(dtype=float),
                int(cfg_tc.get('basin_precip_known_days', windowing.BASIN_PRECIP_KNOWN_DAYS)))

        if all(c in dec_cols for c in windowing.ENERGY_FEATURES) and 'energy_known' in dec_cols:
            en_cols_idx = [dec_cols.index(c) for c in windowing.ENERGY_FEATURES]
            en_known_idx = dec_cols.index('energy_known')
            dec_X[:, en_cols_idx], dec_X[:, en_known_idx] = windowing.masked_decoder_window(
                decf[windowing.ENERGY_FEATURES].to_numpy(dtype=float),
                decf['energy_observed'].to_numpy(dtype=float),
                int(cfg_tc.get('energy_known_days', windowing.ENERGY_KNOWN_DAYS)))

        if all(c in dec_cols for c in windowing.INTENSITY_FEATURES) and 'precip_intensity_known' in dec_cols:
            int_cols_idx = [dec_cols.index(c) for c in windowing.INTENSITY_FEATURES]
            int_known_idx = dec_cols.index('precip_intensity_known')
            dec_X[:, int_cols_idx], dec_X[:, int_known_idx] = windowing.masked_decoder_window(
                decf[windowing.INTENSITY_FEATURES].to_numpy(dtype=float),
                decf['precip_intensity_observed'].to_numpy(dtype=float),
                int(cfg_tc.get('precip_intensity_known_days', windowing.PRECIP_INTENSITY_KNOWN_DAYS)))

        # Only populate real-forecast flags and weather ensemble spread when
        # the model was trained with them (or legacy configs that omit the flag);
        # otherwise those decoder columns stayed 0 during training and setting
        # them to 1 would activate untrained LSTM input weights.
        use_real_fc_feats = cfg_tc.get('real_forecast_training') is not False
        if (use_real_fc_feats
                and all(c in dec_cols for c in windowing.ENSEMBLE_SPREAD_FEATURES)
                and all(c in wx.columns for c in windowing.ENSEMBLE_SPREAD_FEATURES)):
            pstd_i = dec_cols.index('precip_ens_std')
            pp90_i = dec_cols.index('precip_ens_p90')
            tstd_i = dec_cols.index('temp_ens_std')
            ek_i = dec_cols.index('ens_spread_known') if 'ens_spread_known' in dec_cols else None
            for d_i in range(dec_days):
                v_pstd = wx['precip_ens_std'].iloc[d_i]
                v_pp90 = wx['precip_ens_p90'].iloc[d_i]
                v_tstd = wx['temp_ens_std'].iloc[d_i]
                if np.isfinite(v_pstd) and np.isfinite(v_pp90) and np.isfinite(v_tstd):
                    s1, s2, s3 = windowing.scale_ensemble_spread(v_pstd, v_pp90, v_tstd, scalers)
                    dec_X[d_i, pstd_i] = s1
                    dec_X[d_i, pp90_i] = s2
                    dec_X[d_i, tstd_i] = s3
                    if ek_i is not None:
                        dec_X[d_i, ek_i] = 1.0
        if use_real_fc_feats:
            if 'precip_spread_intermodel' in dec_cols:
                ip_col = ('precip_spread_intermodel' if 'precip_spread_intermodel' in wx.columns
                          else ('precip_ens_std' if 'precip_ens_std' in wx.columns else None))
                if ip_col is not None:
                    pi = dec_cols.index('precip_spread_intermodel')
                    for d_i in range(dec_days):
                        val = wx[ip_col].iloc[d_i]
                        if np.isfinite(val):
                            s1, _, _ = windowing.scale_ensemble_spread(val, val, 0.0, scalers)
                            dec_X[d_i, pi] = s1
            if 'temp_spread_intermodel' in dec_cols:
                it_col = ('temp_spread_intermodel' if 'temp_spread_intermodel' in wx.columns
                          else ('temp_ens_std' if 'temp_ens_std' in wx.columns else None))
                if it_col is not None:
                    ti = dec_cols.index('temp_spread_intermodel')
                    for d_i in range(dec_days):
                        val = wx[it_col].iloc[d_i]
                        if np.isfinite(val):
                            _, _, s3 = windowing.scale_ensemble_spread(0.0, 0.0, val, scalers)
                            dec_X[d_i, ti] = s3

        if use_real_fc_feats and 'forcing_is_forecast' in dec_cols:
            dec_X[:, dec_cols.index('forcing_is_forecast')] = 1.0
        if 'lead_day_norm' in dec_cols:
            dec_X[:, dec_cols.index('lead_day_norm')] = np.arange(1, dec_days + 1, dtype=float) / float(dec_days)

        if all(c in dec_cols for c in ('prior_flow', 'prior_known', 'prior_change')):
            pr_col = dec_cols.index('prior_flow')
            pr_known = dec_cols.index('prior_known')
            pr_chg = dec_cols.index('prior_change')
            dec_X[:, pr_col], dec_X[:, pr_known], dec_X[:, pr_chg] = windowing.prior_decoder_window(
                decf['prior_flow'].to_numpy(dtype=float),
                decf['prior_observed'].to_numpy(dtype=float),
                float(enc['prior_flow'].iloc[-1]) if 'prior_flow' in enc.columns else 0.0,
                float(enc['prior_observed'].iloc[-1]) if 'prior_observed' in enc.columns else 0.0,
                known_days=int(cfg_tc.get('prior_known_days', windowing.PRIOR_KNOWN_DAYS)))

        if not (np.isfinite(enc_X).all() and np.isfinite(dec_X).all()):
            bad = [c for c in enc_cols if c in enc.columns and not np.isfinite(enc[c].to_numpy(dtype=float)).all()]
            raise InferenceError(f"non-finite model inputs for {site_id}: {bad}")
        station_idx = int(art['station_index'].get(site_id, 0))
        basin_idx = int(art['basin_index'].get(str(fetched.get('huc8') or ''), 0))
        inputs = {
            'encoder_input': enc_X[None].astype('float32'),
            'decoder_input': dec_X[None].astype('float32'),
            'persistence_input': enc_X[-1, t_idx][None].astype('float32'),
            'station_input': np.array([station_idx], dtype='int32'),
            'basin_input': np.array([basin_idx], dtype='int32'),
        }
        static_feats = cfg_tc.get('static_features') or []
        if static_feats:
            from data import global_catalog
            if (cfg_tc.get('static_schema') == 'global'
                    or list(static_feats) == list(global_catalog.GLOBAL_STATIC_FEATURE_NAMES)):
                cat = dict(global_catalog.build_chile_flagship_catalog())
                cat.update(station_attrs)
                svec = global_catalog.station_global_static_vector(
                    site_id, cat, cfg_tc.get('static_scalers'), static_feats)
            else:
                svec = bsa.station_static_vector(
                    site_id, station_attrs, cfg_tc.get('static_scalers'), static_feats)
            inputs['static_input'] = svec[None].astype('float32')
        if seasonal_feats:
            seas_days = seas_steps * seas_block
            cal_dates = pd.date_range(
                anchor - pd.Timedelta(days=seas_days - 1), anchor, freq='D', name='Date')
            hist_full = pd.concat([merged.iloc[:-enc_days], tail], ignore_index=True)
            hist_full['Date'] = pd.to_datetime(hist_full['Date']).dt.normalize()
            hist_full = (hist_full.drop_duplicates(subset=['Date'], keep='last')
                         .set_index('Date')
                         .reindex(cal_dates)
                         .rename_axis('Date')
                         .reset_index())
            hist_scaled = _scale_frame(hist_full)
            seas_mat = (hist_scaled.reindex(columns=seasonal_feats, fill_value=0.0)
                        .fillna(0.0).to_numpy(dtype=float))
            seas_X = windowing.build_seasonal_blocks(
                seas_mat, len(seas_mat) - 1, steps=seas_steps, block_days=seas_block)
            if not np.isfinite(seas_X).all():
                raise InferenceError(f"non-finite seasonal_input for {site_id}")
            inputs['seasonal_input'] = seas_X[None].astype('float32')

        has_hourly_obs = False
        if cfg_tc.get('architecture') == 'triple_clock_mts_lstm':
            h_inputs, has_hourly_obs = _prepare_hourly_inputs(
                site_id,
                anchor=anchor,
                nws_lid=(reg or {}).get('nws_lid'),
                flow_scaler=_mean_flow_scaler(scalers),
                daily_persistence=float(np.mean(enc_X[-1, t_idx])),
                area_km2=area_km2,
                flow_units=flow_units,
                enc_hours=int(cfg_tc.get('hourly_encoder_hours', 72)),
                dec_hours=int(cfg_tc.get('hourly_decoder_hours', 96)),
            )
            inputs.update(h_inputs)

        info = {'anchor': str(anchor.date()), 'today': str(today.date()),
                'station_idx': station_idx, 'basin_idx': basin_idx,
                'trained_station': station_idx > 0, 'bridged_weather_days': bridged,
                'weather_forecast_days': int(known_wx.sum()),
                'upstream_known_days': known_days,
                'reservoir_known_days': res_known_days,
                'flow_units': flow_units,
                'area_km2': area_km2,
                'architecture': cfg_tc.get('architecture', 'dual_clock_seq2seq'),
                'has_hourly_obs': has_hourly_obs}
        return {'inputs': inputs, 'anchor': anchor, 'dates': dates, 'info': info}
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _mean_flow_scaler(scalers: dict) -> dict:
    """Average Min Flow / Max Flow scaler params for single-channel hourly & GBDT heads."""
    lo = scalers.get('Min Flow') or {'mean': 0.0, 'scale': 1.0, 'transform': 'log1p'}
    hi = scalers.get('Max Flow') or lo
    return {
        'mean': 0.5 * (float(lo.get('mean', 0.0)) + float(hi.get('mean', 0.0))),
        'scale': 0.5 * (float(lo.get('scale', 1.0)) + float(hi.get('scale', 1.0))),
        'transform': hi.get('transform', lo.get('transform', 'log1p')),
    }


def _prepare_hourly_inputs(
    site_id: str,
    anchor: pd.Timestamp,
    nws_lid: Optional[str],
    flow_scaler: dict,
    daily_persistence: float,
    *,
    area_km2: Optional[float] = None,
    flow_units: str = 'cfs',
    enc_hours: int = 72,
    dec_hours: int = 96,
) -> tuple:
    """
    Assemble Clock 3 native hourly inputs (`hourly_encoder_input`,
    `hourly_decoder_input`, `hourly_persistence_input`) for Triple-Clock live
    inference. Uses live NWPS hourly observations when available, falling back
    cleanly to cyclic time features + daily persistence anchor.
    """
    import hourly_windowing as hw

    n_enc_f = len(hw.HOURLY_ENCODER_FEATURES)
    n_dec_f = len(hw.HOURLY_DECODER_FEATURES)
    h_enc = np.zeros((1, enc_hours, n_enc_f), dtype='float32')
    h_dec = np.zeros((1, dec_hours, n_dec_f), dtype='float32')
    h_pers = np.array([[float(daily_persistence)]], dtype='float32')

    anchor_utc = pd.Timestamp(anchor).normalize().tz_localize('UTC') + pd.Timedelta(hours=23)
    enc_times = pd.date_range(anchor_utc - pd.Timedelta(hours=enc_hours - 1), periods=enc_hours, freq='h', tz='UTC')
    dec_times = pd.date_range(anchor_utc + pd.Timedelta(hours=1), periods=dec_hours, freq='h', tz='UTC')

    es, ec = hw.add_hourly_cyclical_features(enc_times)
    ds, dc = hw.add_hourly_cyclical_features(dec_times)
    h_enc[0, :, hw.HOURLY_ENCODER_FEATURES.index('hour_sin')] = es
    h_enc[0, :, hw.HOURLY_ENCODER_FEATURES.index('hour_cos')] = ec
    h_dec[0, :, hw.HOURLY_DECODER_FEATURES.index('lead_hour_norm')] = (
        np.arange(1, dec_hours + 1, dtype='float32') / float(dec_hours)
    )
    h_dec[0, :, hw.HOURLY_DECODER_FEATURES.index('hour_sin')] = ds
    h_dec[0, :, hw.HOURLY_DECODER_FEATURES.index('hour_cos')] = dc

    has_obs = False
    if nws_lid:
        try:
            obs = nwps.parse_series(nwps.get_stageflow(nws_lid), 'observed')
            obs = obs.dropna(subset=['flow_cfs']) if obs is not None and not obs.empty else pd.DataFrame()
            if not obs.empty:
                raw_h = pd.DataFrame({'time_utc': obs['time'], 'flow_cfs': obs['flow_cfs']})
                h_idx = hw.build_station_hourly_index(
                    raw_h,
                    flow_scaler=flow_scaler,
                    area_km2=area_km2,
                    specific_discharge=(flow_units == 'mm_day'),
                )
                if not h_idx.empty:
                    q_s = h_idx['q_hourly'].reindex(enc_times).interpolate(limit=6).ffill().bfill()
                    if q_s.notna().all():
                        h_enc[0, :, hw.HOURLY_ENCODER_FEATURES.index('q_hourly')] = q_s.to_numpy(dtype='float32')
                        h_pers[0, 0] = float(q_s.iloc[-1])
                        has_obs = True
        except Exception as e:
            logger.debug("Clock 3 NWPS hourly obs unavailable for %s (%s)", site_id, e)

    return {
        'hourly_encoder_input': h_enc,
        'hourly_decoder_input': h_dec,
        'hourly_persistence_input': h_pers,
    }, has_obs


def band_columns(quantiles) -> list:
    """Column names predict() adds for a model with the band, e.g. 'max_q05_cfs'."""
    return [f'{side}_q{round(q * 100):02d}_cfs' for side in ('min', 'max')
            for q in quantiles if q != 0.5]


def _inv_flow(z, params: dict, flow_units: str, area_km2: Optional[float]) -> np.ndarray:
    x = np.asarray(z, dtype=float) * float(params['scale']) + float(params['mean'])
    val = np.expm1(x) if params.get('transform') == 'log1p' else x
    if flow_units == 'mm_day' and area_km2:
        val = normalize_data.specific_to_cfs(val, area_km2)
    return np.maximum(val, 0.0)


def _decode_prediction_dict(pred, art: dict, prepared: dict) -> dict:
    """Decode Dual-Clock or Triple-Clock model outputs into daily + optional native hourly DataFrames."""
    if isinstance(pred, dict):
        if 'daily_flow' in pred:
            out = pred['daily_flow'][0]
            band = pred.get('daily_quantiles')
        else:
            out = pred['persistence_plus_delta'][0]
            band = pred.get('flow_quantiles')
    else:
        out = pred[0]
        band = None

    tf_ = windowing.TARGET_FEATURES
    sc = art['scalers']
    tc = art.get('training_config') or {}
    flow_units = tc.get('flow_units', 'cfs')
    area_km2 = (prepared.get('info') or {}).get('area_km2')

    lo = _inv_flow(out[:, tf_.index('Min Flow')], sc['Min Flow'], flow_units, area_km2)
    hi = _inv_flow(out[:, tf_.index('Max Flow')], sc['Max Flow'], flow_units, area_km2)
    swapped = lo > hi
    frame = pd.DataFrame({'Date': prepared['dates'], 'min_cfs': np.where(swapped, hi, lo),
                          'max_cfs': np.where(swapped, lo, hi)})
    quantiles = tc.get('quantiles')
    if band is not None and quantiles:
        min_v = _inv_flow(band[0][:, tf_.index('Min Flow'), :], sc['Min Flow'], flow_units, area_km2)
        max_v = _inv_flow(band[0][:, tf_.index('Max Flow'), :], sc['Max Flow'], flow_units, area_km2)
        side_values = {
            'min': np.where(swapped[:, None], max_v, min_v),
            'max': np.where(swapped[:, None], min_v, max_v),
        }
        for side in ('min', 'max'):
            values = side_values[side]
            for i, q in enumerate(quantiles):
                if q != 0.5:
                    frame[f'{side}_q{round(q * 100):02d}_cfs'] = values[:, i]

    hourly_df = None
    if isinstance(pred, dict) and 'hourly_flow' in pred:
        mean_sc = _mean_flow_scaler(sc)
        h_raw = np.asarray(pred['hourly_flow'][0, :, 0], dtype=float)
        h_cfs = _inv_flow(h_raw, mean_sc, flow_units, area_km2)
        anchor_utc = pd.Timestamp(prepared['anchor']).normalize().tz_localize('UTC') + pd.Timedelta(hours=23)
        h_times = pd.date_range(anchor_utc + pd.Timedelta(hours=1), periods=len(h_cfs), freq='h', tz='UTC')
        h_cols = {'time_utc': h_times, 'flow_cfs': h_cfs}
        hq = pred.get('hourly_quantiles')
        if hq is not None and quantiles:
            hq_vals = _inv_flow(hq[0, :, 0, :], mean_sc, flow_units, area_km2)
            h_cols['q05_cfs'] = np.minimum(hq_vals[:, 0], h_cfs)
            h_cols['q95_cfs'] = np.maximum(hq_vals[:, -1], h_cfs)
        hourly_df = pd.DataFrame(h_cols)

        # Extend Days 5..14 with mass-conserving diurnal wave when tail_diurnal is present
        if 'tail_diurnal' in pred and len(frame) > len(h_cfs) // 24:
            try:
                import triple_clock_model as tcm
                n_h_days = len(h_cfs) // 24
                tail_diur = np.asarray(pred['tail_diurnal'][0], dtype=float)
                n_tail = min(len(frame) - n_h_days, tail_diur.shape[0])
                if n_tail > 0:
                    d_mid = 0.5 * (frame['min_cfs'].to_numpy(dtype=float) + frame['max_cfs'].to_numpy(dtype=float))
                    tail_cfs = tcm.synthesize_tail_hourly(
                        d_mid[n_h_days:n_h_days + n_tail][None, :],
                        tail_diur[:n_tail][None, :, :],
                    )[0]
                    t_times = pd.date_range(h_times[-1] + pd.Timedelta(hours=1), periods=len(tail_cfs), freq='h', tz='UTC')
                    t_cols = {'time_utc': t_times, 'flow_cfs': tail_cfs}
                    if 'q05_cfs' in h_cols and 'min_q05_cfs' in frame.columns and 'max_q95_cfs' in frame.columns:
                        d_lo = 0.5 * (frame['min_q05_cfs'].to_numpy(dtype=float) + frame['max_q05_cfs'].to_numpy(dtype=float))
                        d_hi = 0.5 * (frame['min_q95_cfs'].to_numpy(dtype=float) + frame['max_q95_cfs'].to_numpy(dtype=float))
                        ratio_lo = np.repeat(np.clip(d_lo[n_h_days:n_h_days + n_tail] / np.maximum(d_mid[n_h_days:n_h_days + n_tail], 1e-6), 0.0, 1.0), 24)
                        ratio_hi = np.repeat(np.maximum(d_hi[n_h_days:n_h_days + n_tail] / np.maximum(d_mid[n_h_days:n_h_days + n_tail], 1e-6), 1.0), 24)
                        t_cols['q05_cfs'] = tail_cfs * ratio_lo
                        t_cols['q95_cfs'] = tail_cfs * ratio_hi
                    hourly_df = pd.concat([hourly_df, pd.DataFrame(t_cols)], ignore_index=True)
            except Exception as e:
                logger.debug("Tail diurnal synthesis skipped: %s", e)

    gbdt_df = None
    if art.get('tabular_gbdt') is not None:
        try:
            inp = prepared['inputs']
            g_scaled = art['tabular_gbdt'].predict(
                inp['encoder_input'], inp['decoder_input'],
                inp['persistence_input'], static_X=inp.get('static_input'),
            )[0]
            g_cfs = _inv_flow(g_scaled, _mean_flow_scaler(sc), flow_units, area_km2)
            gbdt_df = pd.DataFrame({'Date': prepared['dates'][:len(g_cfs)], 'gbdt_cfs': g_cfs})
        except Exception as e:
            logger.warning("Tabular GBDT specialist prediction skipped: %s", e)

    return {'daily': frame, 'hourly': hourly_df, 'gbdt_daily': gbdt_df}


def predict(art: dict, prepared: dict) -> pd.DataFrame:
    """
    Run the model; DataFrame[Date, min_cfs, max_cfs] for the decoder days.

    Supports both Dual-Clock (`persistence_plus_delta` / `flow_quantiles`) and
    Triple-Clock (`daily_flow` / `daily_quantiles`) models seamlessly.
    """
    pred = art['model'].predict(prepared['inputs'], verbose=0)
    return _decode_prediction_dict(pred, art, prepared)['daily']


def predict_full(art: dict, prepared: dict) -> dict:
    """
    Run the primary neural model (+ optional `tabular_gbdt` specialist) and
    return `{'daily', 'hourly', 'gbdt_daily'}`.
    """
    pred = art['model'].predict(prepared['inputs'], verbose=0)
    return _decode_prediction_dict(pred, art, prepared)


def _station_dor(site_id: str, station_attributes: Optional[dict]) -> float:
    entry = (station_attributes or {}).get(site_id)
    if not isinstance(entry, dict):
        return 0.0
    feats = entry.get('features') or {}
    if feats.get('dor') is not None and np.isfinite(feats['dor']):
        return float(feats['dor'])
    if feats.get('dam_storage_ratio') is not None and np.isfinite(feats['dam_storage_ratio']):
        return float(feats['dam_storage_ratio']) * 100.0
    return 0.0


def predict_from_feed(art: dict, payload: dict) -> pd.DataFrame:
    """Verify a Phase 4 Daily Feature Feed payload and run `predict()` on it."""
    import feature_feed
    feature_feed.verify_feed_payload(payload, training_config=art.get('training_config'))
    prepared = feature_feed.feed_to_prepared(payload)
    return predict(art, prepared)


def verified_skill(art: dict, site_id: str, leads=(1, 3, 7)) -> Optional[dict]:
    """
    The station's held-out scores from quality_report.json: test windows and
    period, and median absolute % error of the daily max flow on `leads` for
    the model and for persistence ("no change"). None without a report.
    """
    rep = (art.get('quality') or {}).get('stations', {}).get(site_id)
    if not rep or 'error_pct' not in rep:
        return None
    err = rep['error_pct']
    return {'windows': rep['windows'], 'issued': rep.get('issued'),
            'leads': list(leads),
            'model_error_pct': [err['model'][d - 1] for d in leads],
            'persistence_error_pct': [err['persistence'][d - 1] for d in leads],
            'rise_peak_ratio': (rep.get('rises') or {}).get('model', {}).get('peak_ratio')}


def forecast(site_id: str, model_dir: str, today=None, art: Optional[dict] = None,
             use_teacher: bool = False) -> dict:
    """
    End to end:
      {'daily': DataFrame, 'hourly': DataFrame|None, 'gbdt_daily': DataFrame|None,
       'meta_stacker': object|None, 'meta_flow_scaler': dict|None, 'dor': float,
       'info': {...}, 'version': str|None, 'verified': dict|None}.
    """
    art = art or load_artifacts(model_dir, use_teacher=use_teacher)
    prepared = prepare_inputs(site_id, art, today=today)
    decoded = predict_full(art, prepared)
    meta_sc = _mean_flow_scaler(art['scalers']) if art.get('meta_stacker') is not None else None
    return {
        'daily': decoded['daily'],
        'hourly': decoded['hourly'],
        'gbdt_daily': decoded['gbdt_daily'],
        'meta_stacker': art.get('meta_stacker'),
        'meta_flow_scaler': meta_sc,
        'dor': _station_dor(site_id, art.get('station_attributes')),
        'info': prepared['info'],
        'version': art.get('version'),
        'verified': verified_skill(art, site_id),
    }
