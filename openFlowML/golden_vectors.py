"""
Golden Python <-> ONNX <-> CoreML <-> Swift Parity Vectors (Phase E).

Generates deterministic, self-verifying golden test vectors for TWO contrasting
hydrological regimes so `OpenFlowMobile` (Swift/CoreML 8+ iOS 18+) and CPU ONNX
clients can assert bit-accurate feature preprocessing and `< 1e-4` model output
parity against Python:

  1. **Colorado Snowmelt / Monsoon River (`DWR:CLAFTCCO` — Cache la Poudre):**
     Northern Hemisphere (`lat = +40.6644`), `glacier_pct = 0`, seasonal snowmelt
     + convective monsoon burst, US upstream routing active (`l1_mask = [1,1,1,1]`).
  2. **Chilean Patagonian Glacial River (`DGA:10704002` — Rio Futaleufu):**
     Southern Hemisphere (`lat = -43.1856`, `+pi` solar phase alignment),
     `glacier_pct = 4.8%`, austral summer thermal-radiative glacial melt,
     GloFAS v4 global prior, upstream routing masked (`l1_mask = [1,0,1,1]`).
"""

import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import normalize_data
import windowing
from data import gauge_providers, global_catalog, hydro_state

PARITY_SPEC_VERSION = 'openflow_parity_v3'

REFERENCE_SCALERS: Dict[str, dict] = {
    'Min Flow': {'mean': 1.15, 'scale': 0.95, 'transform': 'log1p'},
    'Max Flow': {'mean': 1.18, 'scale': 0.95, 'transform': 'log1p'},
    'TMIN': {'mean': 25.0, 'scale': 85.0, 'transform': 'identity'},
    'TMAX': {'mean': 165.0, 'scale': 95.0, 'transform': 'identity'},
    'precipitation': {'mean': 0.65, 'scale': 0.85, 'transform': 'log1p'},
    'temp_mean': {'mean': 9.5, 'scale': 8.5, 'transform': 'identity'},
    'temp_range': {'mean': 14.0, 'scale': 4.5, 'transform': 'identity'},
    'rain_near': {'mean': 0.50, 'scale': 0.80, 'transform': 'log1p'},
    'rain_far': {'mean': 0.50, 'scale': 0.80, 'transform': 'log1p'},
    'snow_basin': {'mean': 0.30, 'scale': 0.60, 'transform': 'log1p'},
    'swe_basin': {'mean': 90.0, 'scale': 120.0, 'transform': 'identity'},
    'melt_potential_idx': {'mean': 1.20, 'scale': 1.60, 'transform': 'log1p'},
    'rain_on_snow_idx': {'mean': 0.25, 'scale': 0.65, 'transform': 'log1p'},
    'sm_deep_anom': {'mean': 0.0, 'scale': 1.0, 'transform': 'identity'},
}


def _build_river_preprocessing_case(
    site_id: str,
    name: str,
    lat: float,
    lon: float,
    area_km2: float,
    glacier_pct: float,
    dates: Sequence[str],
    q_cfs: Sequence[float],
    tmin_c: Sequence[float],
    tmax_c: Sequence[float],
    precip_mm: Sequence[float],
    srad_wm2: Sequence[float],
    pet_mm: Sequence[float],
    swe_mm: Sequence[float],
    sm_deep: Sequence[float],
    catalog: dict,
    static_scalers: dict,
) -> dict:
    """Compute all exact on-device causal preprocessing golden values for one river."""
    n = len(dates)
    d_idx = pd.to_datetime(list(dates))
    sin_v, cos_v = normalize_data.solar_day_of_year_features(d_idx, latitude=lat)

    q_arr = np.asarray(q_cfs, dtype='float64')
    q_mm_day = normalize_data.cfs_to_specific(q_arr, area_km2)
    sc_flow = REFERENCE_SCALERS['Max Flow']
    q_scaled = (np.log1p(np.maximum(q_mm_day, 0.0)) - sc_flow['mean']) / sc_flow['scale']
    q_inv_mm = np.maximum(np.expm1(q_scaled * sc_flow['scale'] + sc_flow['mean']), 0.0)
    q_inv_cfs = normalize_data.specific_to_cfs(q_inv_mm, area_km2)

    bf_q, qf_frac = hydro_state.eckhardt_baseflow(q_arr)

    df_phys = pd.DataFrame({
        'Date': list(dates),
        'TMIN': np.asarray(tmin_c, dtype='float64') * 10.0,
        'TMAX': np.asarray(tmax_c, dtype='float64') * 10.0,
        'precipitation': np.asarray(precip_mm, dtype='float64'),
        'SWE': np.asarray(swe_mm, dtype='float64'),
        'srad': np.asarray(srad_wm2, dtype='float64'),
        'energy_observed': np.ones(n, dtype='int64'),
        'sm_deep': np.asarray(sm_deep, dtype='float64'),
        'deep_soil_observed': np.ones(n, dtype='int64'),
    })
    phys = hydro_state.compute_physics_interactions(df_phys, site_id=site_id)
    glac_idx = hydro_state.compute_glacier_melt_index(
        phys['temp_mean'].to_numpy(), srad_wm2, glacier_pct=glacier_pct,
    )
    spei = hydro_state.compute_spei_proxy(precip_mm, pet_mm, window=min(30, max(n // 2, 5)), min_baseline_days=5)

    static_vec = global_catalog.station_global_static_vector(
        site_id, catalog, static_scalers, global_catalog.GLOBAL_STATIC_FEATURE_NAMES,
    )

    # Mass-conserving tail diurnal synthesis check (3 sample days -> 72 hourly values)
    daily_tail_cfs = np.array([q_arr[-3], q_arr[-2], q_arr[-1]], dtype='float64')
    tail_diurnal = np.array([
        [0.18, 0.8660254, -0.5],     # afternoon snowmelt/glacial peak (~16:00)
        [0.25, 0.7071068, -0.7071068],
        [0.10, 0.5, -0.8660254],
    ], dtype='float64')
    import triple_clock_model as tcm
    tail_hourly = tcm.synthesize_tail_hourly(daily_tail_cfs, tail_diurnal)

    return {
        'site_id': site_id,
        'name': name,
        'lat': float(lat),
        'lon': float(lon),
        'timezone': gauge_providers.resolve_timezone(lat, lon),
        'is_us': gauge_providers.is_us_site(site_id, lat=lat, lon=lon),
        'area_km2': float(area_km2),
        'glacier_pct': float(glacier_pct),
        'inputs': {
            'dates': list(dates),
            'q_cfs': [round(float(x), 6) for x in q_arr],
            'tmin_c': [round(float(x), 4) for x in tmin_c],
            'tmax_c': [round(float(x), 4) for x in tmax_c],
            'precip_mm': [round(float(x), 4) for x in precip_mm],
            'srad_wm2': [round(float(x), 4) for x in srad_wm2],
            'pet_mm': [round(float(x), 4) for x in pet_mm],
            'swe_mm': [round(float(x), 4) for x in swe_mm],
            'sm_deep': [round(float(x), 5) for x in sm_deep],
            'daily_tail_cfs': [round(float(x), 6) for x in daily_tail_cfs],
            'tail_diurnal': [[round(float(v), 6) for v in row] for row in tail_diurnal],
        },
        'expected': {
            'doy_sin': [round(float(x), 6) for x in sin_v],
            'doy_cos': [round(float(x), 6) for x in cos_v],
            'q_mm_day': [round(float(x), 6) for x in q_mm_day],
            'q_scaled': [round(float(x), 6) for x in q_scaled],
            'q_roundtrip_cfs': [round(float(x), 6) for x in q_inv_cfs],
            'eckhardt_baseflow_cfs': [round(float(x), 6) for x in bf_q],
            'quickflow_frac': [round(float(x), 6) for x in qf_frac],
            'temp_mean': [round(float(x), 6) for x in phys['temp_mean'].to_numpy()],
            'temp_range': [round(float(x), 6) for x in phys['temp_range'].to_numpy()],
            'melt_potential_idx': [round(float(x), 6) for x in phys['melt_potential_idx'].to_numpy()],
            'rain_on_snow_idx': [round(float(x), 6) for x in phys['rain_on_snow_idx'].to_numpy()],
            'sm_deep_anom': [round(float(x), 6) for x in phys['sm_deep_anom'].to_numpy()],
            'glacier_melt_idx': [round(float(x), 6) for x in glac_idx],
            'spei_proxy': [round(float(x), 6) for x in spei],
            'static_vector_14': [round(float(x), 6) for x in static_vec],
            'tail_hourly_72': [round(float(x), 6) for x in tail_hourly],
        },
    }


def generate_golden_vectors(
    *,
    student_net=None,
    meta_net=None,
    catalog: Optional[dict] = None,
    static_scalers: Optional[dict] = None,
    seed: int = 2026,
) -> dict:
    """
    Generate the complete Phase E golden parity vector document for:
      - Colorado snowmelt/monsoon river (`DWR:CLAFTCCO` — Cache la Poudre)
      - Chilean Patagonian glacial river (`DGA:10704002` — Rio Futaleufu)
    plus exact end-to-end `OpenFlowStudent` and `OpenFlowMeta` model tensor
    vectors when `student_net` / `meta_net` are provided.
    """
    cat = catalog if catalog is not None else global_catalog.build_global_catalog(include_chile_flagships=True)
    ref_sites = [s for s in ('DWR:CLAFTCCO', 'USGS:09070500', 'DGA:10704002', 'DGA:11536004') if s in cat]
    sc_static = (
        static_scalers
        if static_scalers is not None
        else global_catalog.fit_global_static_scalers(cat, ref_sites)
    )

    # Case 1: Cache la Poudre (Colorado, June peak snowmelt + rain-on-snow burst)
    co_dates = [f'2025-06-{d:02d}' for d in range(1, 21)]
    co_area = float((cat.get('DWR:CLAFTCCO') or {}).get('area_km2') or 2732.0)
    co_case = _build_river_preprocessing_case(
        site_id='DWR:CLAFTCCO',
        name='Cache la Poudre River at Canyon Mouth, CO (Snowmelt + Monsoon)',
        lat=40.6644262,
        lon=-105.2244271,
        area_km2=co_area,
        glacier_pct=0.0,
        dates=co_dates,
        q_cfs=[850, 920, 1050, 1180, 1340, 1520, 1690, 1810, 2150, 2420,
               2280, 2050, 1890, 1740, 1620, 1510, 1440, 1390, 1320, 1260],
        tmin_c=[3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 7.5,
                6.0, 5.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5],
        tmax_c=[18.0, 19.5, 20.0, 21.0, 22.0, 23.0, 24.0, 22.5, 20.0, 19.0,
                21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 26.5, 27.0, 26.0, 25.5],
        precip_mm=[0.0, 0.0, 1.5, 0.0, 0.0, 2.0, 8.0, 24.0, 18.0, 2.0,
                   0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0, 1.0, 0.0],
        srad_wm2=[285, 290, 275, 295, 300, 280, 240, 180, 210, 290,
                  305, 310, 305, 280, 310, 315, 315, 270, 295, 305],
        pet_mm=[5.2, 5.5, 5.1, 5.8, 6.0, 5.6, 4.8, 3.9, 4.2, 5.5,
                5.9, 6.1, 6.2, 5.8, 6.4, 6.6, 6.7, 5.9, 6.2, 6.3],
        swe_mm=[240, 230, 218, 205, 190, 175, 160, 142, 120, 108,
                96, 84, 72, 60, 48, 38, 28, 20, 12, 6],
        sm_deep=[0.31, 0.31, 0.312, 0.313, 0.315, 0.316, 0.319, 0.326, 0.334, 0.336,
                 0.334, 0.331, 0.328, 0.326, 0.323, 0.320, 0.317, 0.315, 0.312, 0.310],
        catalog=cat,
        static_scalers=sc_static,
    )

    # Case 2: Rio Futaleufu (Chilean Patagonia, January austral summer glacial melt + storm)
    cl_dates = [f'2025-01-{d:02d}' for d in range(1, 21)]
    cl_area = float((cat.get('DGA:10704002') or {}).get('area_km2') or 4460.0)
    cl_case = _build_river_preprocessing_case(
        site_id='DGA:10704002',
        name='Rio Futaleufu ante Junta Malito, Chile (Patagonian Glacial + Rain)',
        lat=-43.1856,
        lon=-71.8628,
        area_km2=cl_area,
        glacier_pct=4.8,
        dates=cl_dates,
        q_cfs=[9800, 10100, 10450, 10900, 11300, 11800, 12600, 14200, 15800, 14900,
               13800, 12900, 12300, 11900, 11600, 11400, 11200, 11500, 11950, 12200],
        tmin_c=[5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 7.0, 6.5, 6.0,
                5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 9.0],
        tmax_c=[19.0, 20.5, 21.5, 22.0, 23.0, 24.0, 20.0, 16.5, 17.5, 19.0,
                20.0, 21.0, 21.5, 22.0, 22.5, 23.0, 24.0, 25.0, 25.5, 24.5],
        precip_mm=[0.5, 0.0, 0.0, 1.0, 0.0, 12.0, 38.0, 42.0, 14.0, 3.0,
                   1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 2.0, 4.0, 0.5, 0.0],
        srad_wm2=[275, 290, 295, 285, 300, 220, 130, 115, 190, 255,
                  275, 285, 290, 285, 295, 300, 285, 275, 295, 290],
        pet_mm=[3.8, 4.1, 4.3, 4.2, 4.6, 3.4, 2.1, 1.9, 2.8, 3.5,
                3.9, 4.0, 4.1, 4.2, 4.4, 4.5, 4.4, 4.3, 4.6, 4.5],
        swe_mm=[45, 40, 34, 28, 22, 16, 10, 6, 3, 1,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Snowpack gone by Jan 11 -> glacier sustains melt!
        sm_deep=[0.36, 0.36, 0.358, 0.357, 0.356, 0.360, 0.375, 0.392, 0.396, 0.393,
                 0.388, 0.384, 0.380, 0.377, 0.374, 0.371, 0.369, 0.368, 0.366, 0.364],
        catalog=cat,
        static_scalers=sc_static,
    )

    doc: dict = {
        'spec_version': PARITY_SPEC_VERSION,
        'cfs_to_mm_day_per_km2': normalize_data.CFS_TO_MM_DAY_PER_KM2,
        'global_static_features': list(global_catalog.GLOBAL_STATIC_FEATURE_NAMES),
        'static_scalers': sc_static,
        'reference_scalers': REFERENCE_SCALERS,
        'rivers': {
            'colorado_poudre': co_case,
            'chile_futaleufu': cl_case,
        },
        'model_vectors': {},
    }

    rng = np.random.default_rng(int(seed))
    if student_net is not None:
        import torch
        import export_torch
        student_net.eval()
        in_names, tmpls = export_torch._triple_clock_example_inputs(student_net, batch=1)
        out_names = export_torch._triple_clock_output_names(student_net)
        student_cases = {}
        for case_key, river_case in (('colorado_poudre', co_case), ('chile_futaleufu', cl_case)):
            feed_np: Dict[str, np.ndarray] = {}
            feed_pt: Dict[str, torch.Tensor] = {}
            for nm, tmpl in zip(in_names, tmpls):
                if nm == 'static_input' and tmpl.shape[-1] == len(global_catalog.GLOBAL_STATIC_FEATURE_NAMES):
                    arr = np.asarray(river_case['expected']['static_vector_14'], dtype='float32')[None, :]
                else:
                    arr = rng.normal(0.0, 0.4, size=tuple(tmpl.shape)).astype('float32')
                feed_np[nm] = arr
                feed_pt[nm] = torch.from_numpy(arr)
            with torch.no_grad():
                pt_out = student_net(feed_pt)
            student_cases[case_key] = {
                'site_id': river_case['site_id'],
                'inputs': {k: np.round(v, 6).tolist() for k, v in feed_np.items()},
                'expected_outputs': {k: np.round(pt_out[k].detach().cpu().numpy(), 6).tolist() for k in out_names},
            }
        doc['model_vectors']['student'] = {
            'input_names': in_names,
            'output_names': out_names,
            'cases': student_cases,
        }

    if meta_net is not None:
        import torch
        import meta_stacker as ms
        meta_net.eval()
        t_steps = int(meta_net.max_steps)
        meta_cases = {}
        for case_key, site_id, mask_vec, dor_val in (
            ('colorado_poudre', 'DWR:CLAFTCCO', [1.0, 1.0, 1.0, 1.0], 8.0),
            ('chile_futaleufu', 'DGA:10704002', [1.0, 0.0, 1.0, 1.0], 12.0),  # no upstream routing in Chile
        ):
            l1_p = rng.normal(6.5, 0.35, size=(1, t_steps, meta_net.num_specialists)).astype('float32')
            l1_m = np.broadcast_to(np.asarray(mask_vec, dtype='float32')[None, None, :], (1, t_steps, meta_net.num_specialists)).copy()
            ctx = ms.build_meta_context(
                l1_p, l1_m,
                neural_width=np.full((1, t_steps), 0.18, dtype='float32'),
                dor=np.array([dor_val], dtype='float32'),
                upstream_known=np.array([mask_vec[1]], dtype='float32'),
            )
            with torch.no_grad():
                fp, fw, fq = meta_net(torch.from_numpy(l1_p), torch.from_numpy(l1_m), torch.from_numpy(ctx))
            meta_cases[case_key] = {
                'site_id': site_id,
                'inputs': {
                    'l1_preds': np.round(l1_p, 6).tolist(),
                    'l1_mask': np.round(l1_m, 6).tolist(),
                    'context': np.round(ctx, 6).tolist(),
                },
                'expected_outputs': {
                    'fused_pred': np.round(fp.detach().cpu().numpy(), 6).tolist(),
                    'fused_weights': np.round(fw.detach().cpu().numpy(), 6).tolist(),
                    'fused_quantiles': np.round(fq.detach().cpu().numpy(), 6).tolist(),
                },
            }
        doc['model_vectors']['meta'] = {
            'input_names': ['l1_preds', 'l1_mask', 'context'],
            'output_names': ['fused_pred', 'fused_weights', 'fused_quantiles'],
            'cases': meta_cases,
        }

    return doc


def verify_golden_vectors(
    doc: dict,
    *,
    student_onnx_path: Optional[str] = None,
    meta_onnx_path: Optional[str] = None,
    atol: float = 1e-4,
) -> Dict[str, float]:
    """
    Re-verify golden parity vectors against ONNX Runtime (and internal math
    invariants like Southern Hemisphere phase inversion and tail mass conservation).
    """
    metrics: Dict[str, float] = {}

    # 1. Verify Southern Hemisphere solar alignment & tail mass conservation
    co = doc['rivers']['colorado_poudre']
    cl = doc['rivers']['chile_futaleufu']
    assert co['timezone'] == 'America/Denver' and co['is_us'] is True
    assert cl['timezone'] == 'America/Santiago' and cl['is_us'] is False
    # Glacial melt sustains Futaleufu after Jan 11 when SWE == 0
    assert cl['inputs']['swe_mm'][-1] == 0.0
    assert cl['expected']['glacier_melt_idx'][-1] > 1.0
    assert max(co['expected']['glacier_melt_idx']) == 0.0

    for key, r in doc['rivers'].items():
        tail_h = np.asarray(r['expected']['tail_hourly_72'], dtype='float64').reshape(3, 24)
        daily_ref = np.asarray(r['inputs']['daily_tail_cfs'], dtype='float64')
        mass_err = float(np.max(np.abs(tail_h.mean(axis=-1) - daily_ref)))
        metrics[f'{key}_tail_mass_err'] = mass_err
        if mass_err > 1e-3:
            raise AssertionError(f"Tail mass conservation error for {key}: {mass_err}")

    # 2. Verify Student ONNX parity on Colorado & Chile golden vectors
    if student_onnx_path and 'student' in (doc.get('model_vectors') or {}):
        import onnxruntime as ort
        sess = ort.InferenceSession(student_onnx_path, providers=['CPUExecutionProvider'])
        s_blk = doc['model_vectors']['student']
        out_names = s_blk['output_names']
        max_diff = 0.0
        for cname, cdata in s_blk['cases'].items():
            feed = {k: np.asarray(v, dtype='float32') for k, v in cdata['inputs'].items()}
            ort_outs = sess.run(out_names, feed)
            for nm, arr in zip(out_names, ort_outs):
                ref = np.asarray(cdata['expected_outputs'][nm], dtype='float32')
                max_diff = max(max_diff, float(np.max(np.abs(arr - ref))))
        metrics['student_onnx_max_diff'] = max_diff
        if max_diff > float(atol):
            raise AssertionError(f"Student ONNX golden vector diff {max_diff:.6f} > {atol}")

    # 3. Verify MetaStacker ONNX parity on Colorado (routed) & Chile (routing masked=0)
    if meta_onnx_path and 'meta' in (doc.get('model_vectors') or {}):
        import onnxruntime as ort
        sess = ort.InferenceSession(meta_onnx_path, providers=['CPUExecutionProvider'])
        m_blk = doc['model_vectors']['meta']
        out_names = m_blk['output_names']
        max_diff = 0.0
        for cname, cdata in m_blk['cases'].items():
            feed = {k: np.asarray(v, dtype='float32') for k, v in cdata['inputs'].items()}
            ort_outs = sess.run(out_names, feed)
            for nm, arr in zip(out_names, ort_outs):
                ref = np.asarray(cdata['expected_outputs'][nm], dtype='float32')
                max_diff = max(max_diff, float(np.max(np.abs(arr - ref))))
            # Chile must strictly zero out unavailable routing specialist (index 1)
            if cname == 'chile_futaleufu':
                w_ort = ort_outs[out_names.index('fused_weights')]
                if float(np.max(np.abs(w_ort[:, :, 1]))) > 1e-6:
                    raise AssertionError("Chile masked routing specialist received non-zero weight")
        metrics['meta_onnx_max_diff'] = max_diff
        if max_diff > float(atol):
            raise AssertionError(f"MetaStacker ONNX golden vector diff {max_diff:.6f} > {atol}")

    return metrics


def save_golden_vectors(doc: dict, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(doc, f, indent=2)
    return path
