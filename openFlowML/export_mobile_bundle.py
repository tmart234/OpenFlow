"""
Zero-Cost On-Device Mobile Release Bundle Packager & Verifier (Phase E).

Packages everything `OpenFlowMobile` (iOS 18+/26/27 CoreML 8+ ANE) and modern
CPU ONNX clients need to forecast any US or Chilean/global river at **$0/mo
server cost** into a single versioned directory ready for GitHub Releases:

  - `OpenFlowStudent.mlpackage.zip`  (Triple-Clock FP16 CoreML 8+, native rolled `mil.lstm`)
  - `OpenFlowStudent.onnx`           (CPU ONNX Runtime, `< 1e-4` parity)
  - `OpenFlowMeta.mlpackage.zip`     (Level-2 Meta-Stacker FP16 CoreML 8+)
  - `OpenFlowMeta.onnx`              (Level-2 Meta-Stacker ONNX, `< 1e-4` parity)
  - `basins.sqlite`                  (Compact unified US + Chile + Caravan 14-feature catalog)
  - `mobile_contract.json`           (Exact tensor contract, scalers, API endpoints, min iOS 18)
  - `golden_parity_vectors.json`     (Colorado snowmelt + Chile Patagonia glacial parity vectors)
  - `manifest.json`                  (Unified SHA-256 digests, sizes, parity diffs & op counts)
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
import sqlite3
import sys
from typing import Dict, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import export_torch
import golden_vectors
import hourly_windowing
import meta_stacker
import triple_clock_model as tcm
import windowing
from data import global_catalog

logger = logging.getLogger(__name__)

BUNDLE_FORMAT = 'openflow_mobile_v3_triple_clock'
CONTRACT_NAME = 'mobile_contract.json'
GOLDEN_NAME = 'golden_parity_vectors.json'
CATALOG_SQLITE_NAME = 'basins.sqlite'
MANIFEST_NAME = 'manifest.json'

# Default zero-auth public API templates executed directly from the iPhone ($0 backend cost).
ON_DEVICE_API_ENDPOINTS: Dict[str, dict] = {
    'gauge_usgs_iv': {
        'url': 'https://nwis.waterservices.usgs.gov/nwis/iv/?sites={id}&parameterCd=00060&period=P92D&format=json',
        'auth': 'none',
        'region': 'US',
    },
    'gauge_dwr_co': {
        'url': 'https://dwr.state.co.us/Rest/GET/api/v2/telemetrystations/telemetrytimeserieshour/?abbrev={id}&parameter=DISCHRG',
        'auth': 'none',
        'region': 'US-CO',
    },
    'gauge_dga_chile': {
        'url': 'https://snia.mop.gob.cl/dga/api/estaciones/{id}/caudal_diario',
        'auth': 'none',
        'region': 'CL',
    },
    'weather_open_meteo_multimodel': {
        'url': (
            'https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}'
            '&models=ecmwf_ifs025,gfs_seamless,icon_seamless&past_days=92&forecast_days=14'
            '&hourly=temperature_2m,precipitation,shortwave_radiation,soil_moisture_0_to_7cm,'
            'soil_moisture_7_to_28cm,soil_moisture_28_to_100cm,soil_moisture_100_to_255cm,'
            'soil_temperature_0_to_7cm,snow_depth'
            '&daily=temperature_2m_min,temperature_2m_max,precipitation_sum,'
            'et0_fao_evapotranspiration,shortwave_radiation_sum&timezone=auto'
        ),
        'auth': 'none',
        'region': 'GLOBAL',
    },
    'prior_glofas_v4': {
        'url': (
            'https://flood-api.open-meteo.com/v1/flood?latitude={lat}&longitude={lon}'
            '&daily=river_discharge,river_discharge_mean,river_discharge_p25,river_discharge_p75'
            '&past_days=14&forecast_days=14&ensemble=true'
        ),
        'auth': 'none',
        'region': 'GLOBAL',
    },
    'prior_nwps_us': {
        'url': 'https://api.water.noaa.gov/nwps/v1/reaches/{reach_id}/streamflow?series=medium_range_blend',
        'auth': 'none',
        'region': 'US',
    },
}

_sha256 = export_torch.sha256_file


def build_mobile_bundle(
    out_dir: str,
    student_net_or_path,
    meta_net_or_path,
    *,
    model_version: str = 'v3.0.0',
    ios_target: str = 'iOS18',
    fp16: bool = True,
    export_coreml: bool = True,
    caravan_dir: Optional[str] = None,
    scalers: Optional[dict] = None,
    static_scalers: Optional[dict] = None,
    encoder_features: Optional[list] = None,
    teacher_encoder_features: Optional[list] = None,
    decoder_features: Optional[list] = None,
    seasonal_features: Optional[list] = None,
) -> Dict[str, object]:
    """
    Build a complete, self-verifying Phase E mobile + CPU release bundle under `out_dir`.
    """
    os.makedirs(out_dir, exist_ok=True)
    student = (
        tcm.load_triple_clock_checkpoint(student_net_or_path, map_location='cpu')
        if isinstance(student_net_or_path, str) else student_net_or_path
    )
    meta = (
        meta_stacker.load_meta_stacker(meta_net_or_path, map_location='cpu')
        if isinstance(meta_net_or_path, str) else meta_net_or_path
    )

    # 1. Export Student & Meta to ONNX (verified < 1e-4 parity)
    student_onnx = export_torch.export_triple_clock_onnx(student, out_dir, verify_parity=True)
    meta_onnx = export_torch.export_meta_onnx(meta, out_dir, verify_parity=True)

    # 2. Export Student & Meta to CoreML 8+ iOS18 MLProgram FP16 (native rolled mil.lstm)
    student_cm = None
    meta_cm = None
    if export_coreml:
        student_cm = export_torch.export_triple_clock_coreml(
            student, out_dir, ios_target=ios_target, fp16=fp16,
        )
        meta_cm = export_torch.export_meta_coreml(
            meta, out_dir, ios_target=ios_target, fp16=fp16,
        )

    # 3. Export compact unified Global HydroATLAS SQLite catalog (US + Chile + Caravan)
    catalog = global_catalog.build_global_catalog(
        caravan_dir=caravan_dir, include_chile_flagships=True,
    )
    sqlite_path = os.path.join(out_dir, CATALOG_SQLITE_NAME)
    n_basins = global_catalog.export_compact_sqlite(catalog, sqlite_path)

    all_sids = sorted(k for k in catalog if not k.startswith('_'))
    sc_static = (
        static_scalers
        if static_scalers is not None
        else global_catalog.fit_global_static_scalers(catalog, all_sids)
    )

    # 4. Generate & verify Golden Python <-> ONNX <-> Swift Parity Vectors
    gv_doc = golden_vectors.generate_golden_vectors(
        student_net=student,
        meta_net=meta,
        catalog=catalog,
        static_scalers=sc_static,
    )
    gv_path = golden_vectors.save_golden_vectors(gv_doc, os.path.join(out_dir, GOLDEN_NAME))
    parity_metrics = golden_vectors.verify_golden_vectors(
        gv_doc,
        student_onnx_path=student_onnx['onnx_path'],
        meta_onnx_path=meta_onnx['onnx_path'],
    )

    # 5. Write machine-readable On-Device Mobile Contract JSON
    in_names, ex_t = export_torch._triple_clock_example_inputs(student, batch=1)
    out_names = export_torch._triple_clock_output_names(student)
    contract = {
        'format': BUNDLE_FORMAT,
        'model_version': str(model_version),
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'min_ios_version': '18.0',
        'compute_precision': 'float16' if fp16 else 'float32',
        'zero_server_cost': True,
        'api_endpoints': ON_DEVICE_API_ENDPOINTS,
        'catalog': {
            'file': CATALOG_SQLITE_NAME,
            'basin_count': n_basins,
            'static_features': list(global_catalog.GLOBAL_STATIC_FEATURE_NAMES),
            'static_scalers': sc_static,
        },
        'student_model': {
            'coreml_zip': f'{export_torch.STUDENT_MLPACKAGE_NAME}.zip' if student_cm else None,
            'onnx': export_torch.STUDENT_ONNX_NAME,
            'config': student.config,
            'inputs': {nm: list(t.shape) for nm, t in zip(in_names, ex_t)},
            'outputs': out_names,
            'encoder_features': encoder_features or list(windowing.DISTILLED_ENCODER_FEATURES),
            'student_encoder_features': encoder_features or list(windowing.DISTILLED_ENCODER_FEATURES),
            'teacher_encoder_features': teacher_encoder_features or encoder_features or list(windowing.DISTILLED_ENCODER_FEATURES),
            'zero_auth': not any(c in (encoder_features or windowing.DISTILLED_ENCODER_FEATURES) for c in windowing.PRIVILEGED_TEACHER_FEATURES),
            'decoder_features': decoder_features or list(windowing.DISTILLED_DECODER_FEATURES),
            'seasonal_features': seasonal_features or list(windowing.DISTILLED_SEASONAL_FEATURES),
            'hourly_encoder_features': list(hourly_windowing.HOURLY_ENCODER_FEATURES),
            'hourly_decoder_features': list(hourly_windowing.HOURLY_DECODER_FEATURES),
            'scalers': scalers or golden_vectors.REFERENCE_SCALERS,
        },
        'meta_model': {
            'coreml_zip': f'{export_torch.META_MLPACKAGE_NAME}.zip' if meta_cm else None,
            'onnx': export_torch.META_ONNX_NAME,
            'specialists': list(meta_stacker.SPECIALIST_NAMES),
            'inputs': {
                'l1_preds': [1, meta.max_steps, meta.num_specialists],
                'l1_mask': [1, meta.max_steps, meta.num_specialists],
                'context': [1, meta.max_steps, meta.context_dim],
            },
            'outputs': ['fused_pred', 'fused_weights', 'fused_quantiles'],
        },
        'golden_parity_file': GOLDEN_NAME,
    }
    contract_path = os.path.join(out_dir, CONTRACT_NAME)
    with open(contract_path, 'w', encoding='utf-8') as f:
        json.dump(contract, f, indent=2)

    # 6. Write unified SHA-256 manifest.json
    artifact_names = [
        export_torch.STUDENT_ONNX_NAME,
        export_torch.META_ONNX_NAME,
        CATALOG_SQLITE_NAME,
        CONTRACT_NAME,
        GOLDEN_NAME,
    ]
    if student_cm:
        artifact_names.append(f'{export_torch.STUDENT_MLPACKAGE_NAME}.zip')
    if meta_cm:
        artifact_names.append(f'{export_torch.META_MLPACKAGE_NAME}.zip')

    files_meta: Dict[str, dict] = {}
    for fname in artifact_names:
        fpath = os.path.join(out_dir, fname)
        if os.path.isfile(fpath):
            files_meta[fname] = {
                'sha256': _sha256(fpath),
                'bytes': os.path.getsize(fpath),
            }

    manifest = {
        'format': BUNDLE_FORMAT,
        'model_version': str(model_version),
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'min_ios_version': '18.0',
        'student': {
            'onnx_parity_max_abs_diff': student_onnx['parity_max_abs_diff'],
            'coreml_rolled_lstm_ops': (student_cm or {}).get('rolled_lstm_ops'),
            'coreml_zip_bytes': (student_cm or {}).get('zip_size_bytes'),
        },
        'meta': {
            'onnx_parity_max_abs_diff': meta_onnx['parity_max_abs_diff'],
            'coreml_zip_bytes': (meta_cm or {}).get('zip_size_bytes'),
        },
        'golden_parity': parity_metrics,
        'basin_count': n_basins,
        'files': files_meta,
    }
    manifest_path = os.path.join(out_dir, MANIFEST_NAME)
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)

    return {
        'out_dir': out_dir,
        'manifest_path': manifest_path,
        'contract_path': contract_path,
        'golden_path': gv_path,
        'sqlite_path': sqlite_path,
        'manifest': manifest,
    }


def verify_mobile_bundle(
    bundle_dir: str,
    *,
    max_coreml_total_bytes: int = 5 * 1024 * 1024,
    atol: float = 1e-4,
) -> Dict[str, object]:
    """
    End-to-end release gate verifying an exported Phase E mobile bundle:
      1. Every file listed in `manifest.json` exists and matches its SHA-256 digest
      2. CoreML FP16 Student + Meta bundle stays under `max_coreml_total_bytes` (default 5 MB)
      3. `basins.sqlite` contains valid US + Chile/Patagonia 14-feature records
      4. `golden_parity_vectors.json` matches ONNX Runtime to `< atol` for Colorado & Chile.
    """
    m_path = os.path.join(bundle_dir, MANIFEST_NAME)
    with open(m_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    if manifest.get('format') != BUNDLE_FORMAT:
        raise ValueError(f"Unexpected bundle format: {manifest.get('format')!r}")

    for fname, meta in (manifest.get('files') or {}).items():
        fpath = os.path.join(bundle_dir, fname)
        if not os.path.isfile(fpath):
            raise FileNotFoundError(f"Missing bundle artifact: {fpath}")
        actual_sha = _sha256(fpath)
        if actual_sha != meta['sha256']:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {meta['sha256']}, got {actual_sha}")
        if os.path.getsize(fpath) != int(meta['bytes']):
            raise ValueError(f"Byte-size mismatch for {fname}")

    # Check CoreML size budget (< 5 MB total FP16)
    cm_total = 0
    for zname in (f'{export_torch.STUDENT_MLPACKAGE_NAME}.zip', f'{export_torch.META_MLPACKAGE_NAME}.zip'):
        zp = os.path.join(bundle_dir, zname)
        if os.path.isfile(zp):
            cm_total += os.path.getsize(zp)
    if cm_total > int(max_coreml_total_bytes):
        raise ValueError(f"CoreML bundle exceeds budget: {cm_total} > {max_coreml_total_bytes}")

    # Check SQLite basin catalog integrity (US + Chile present)
    db_path = os.path.join(bundle_dir, CATALOG_SQLITE_NAME)
    conn = sqlite3.connect(db_path)
    try:
        total_rows = conn.execute("SELECT COUNT(*) FROM basins").fetchone()[0]
        cl_row = conn.execute(
            "SELECT country, tz, global_features_json FROM basins WHERE site_id='DGA:10704002'"
        ).fetchone()
        us_row = conn.execute(
            "SELECT country, global_features_json FROM basins WHERE site_id='USGS:09070500'"
        ).fetchone()
    finally:
        conn.close()
    if total_rows < 10 or cl_row is None or us_row is None:
        raise ValueError("basins.sqlite missing required US or Chile Patagonia records")
    if len(json.loads(cl_row[2])) != 14 or len(json.loads(us_row[1])) != 14:
        raise ValueError("basins.sqlite static vector dimension != 14")

    # Re-verify golden parity vectors against ONNX Runtime
    with open(os.path.join(bundle_dir, GOLDEN_NAME), 'r', encoding='utf-8') as f:
        gv_doc = json.load(f)
    parity = golden_vectors.verify_golden_vectors(
        gv_doc,
        student_onnx_path=os.path.join(bundle_dir, export_torch.STUDENT_ONNX_NAME),
        meta_onnx_path=os.path.join(bundle_dir, export_torch.META_ONNX_NAME),
        atol=atol,
    )
    return {
        'verified': True,
        'files_checked': len(manifest['files']),
        'coreml_total_bytes': cm_total,
        'basin_count': total_rows,
        'parity': parity,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Package & verify Phase E zero-cost mobile bundle')
    parser.add_argument('--student-pt', required=True, help='Path to distilled OpenFlowStudent.pt')
    parser.add_argument('--meta-pt', required=True, help='Path to trained OpenFlowMeta.pt')
    parser.add_argument('--out-dir', required=True, help='Output bundle directory')
    parser.add_argument('--version', default='v3.0.0', help='Release version string')
    parser.add_argument('--caravan-dir', default=None, help='Optional local Caravan dir for global catalog')
    parser.add_argument('--skip-coreml', action='store_true', help='Skip CoreML export (ONNX + SQLite only)')
    args = parser.parse_args(argv)

    build_mobile_bundle(
        args.out_dir,
        args.student_pt,
        args.meta_pt,
        model_version=args.version,
        export_coreml=not args.skip_coreml,
        caravan_dir=args.caravan_dir,
    )
    res = verify_mobile_bundle(args.out_dir)
    logger.info("Mobile bundle verified: %s", res)
    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    raise SystemExit(main())
