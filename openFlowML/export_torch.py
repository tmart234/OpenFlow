"""
Phase B Export Pipeline: PyTorch 2.x (`lstm_model.pt`) -> CoreML 8+ (`iOS18`
MLProgram with native rolled `mil.lstm` ops, FP16) + ONNX (`lstm_model.onnx`
verified via `onnxruntime`) + SHA-256 `manifest.json`.

Unlike legacy TF 2.13 / CoreMLTools 7 export (`export_mobile.py`), exporting
directly from PyTorch 2.x avoids the 330-cell LSTM unrolling hack, keeping
modern iOS bundles compact (~1-3 MB FP16) with native Neural Engine / CPU
rolled recurrence, while ONNX Runtime runs modern CPU inference with zero
TensorFlow or PyTorch dependency.
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch_model  # noqa: E402
import training_utils  # noqa: E402

logger = logging.getLogger(__name__)
if not logging.getLogger().hasHandlers():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

PT_NAME = 'lstm_model.pt'
ONNX_NAME = 'lstm_model.onnx'
MLPACKAGE_NAME = 'lstm_model.mlpackage'
MLPACKAGE_ZIP_NAME = 'lstm_model.mlpackage.zip'
MANIFEST_NAME = 'manifest.json'
TRAINING_CONFIG_NAME = 'training_config.json'

OUTPUT_NAME = torch_model.POINT_OUTPUT
BAND_OUTPUT_NAME = torch_model.QUANTILE_OUTPUT


class _PositionalExportWrapper(nn.Module):
    """
    Positional-argument wrapper around `FlowSeq2SeqModel` or `TorchEnsemble`
    for `torch.jit.trace` / `torch.onnx.export` / `coremltools.convert`.
    """

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.has_static = bool(getattr(net, 'has_static', False))
        self.has_seasonal = bool(getattr(net, 'has_seasonal', False))
        self.has_band = bool(getattr(net, 'has_band', False))

    def forward(self, *args):
        enc, dec, pers, st, ba = args[:5]
        pos = 5
        static_in = None
        if self.has_static:
            static_in = args[pos]
            pos += 1
        seas_in = None
        if self.has_seasonal:
            seas_in = args[pos]
        point, band = self.net.forward_tensors(
            enc, dec, pers, st, ba, static_input=static_in, seasonal_input=seas_in,
        )
        if self.has_band and band is not None:
            return point, band
        return point


def _example_inputs_and_names(net: nn.Module, batch: int = 1) -> Tuple[List[str], Tuple[torch.Tensor, ...]]:
    cfg = net.config
    names = ['encoder_input', 'decoder_input', 'persistence_input', 'station_input', 'basin_input']
    tensors = [
        torch.zeros((batch, cfg['encoder_days'], cfg['encoder_features']), dtype=torch.float32),
        torch.zeros((batch, cfg['decoder_days'], cfg['decoder_features']), dtype=torch.float32),
        torch.zeros((batch, cfg['target_features']), dtype=torch.float32),
        torch.zeros((batch,), dtype=torch.int32),
        torch.zeros((batch,), dtype=torch.int32),
    ]
    if getattr(net, 'has_static', False):
        names.append('static_input')
        tensors.append(torch.zeros((batch, cfg['static_features']), dtype=torch.float32))
    if getattr(net, 'has_seasonal', False):
        names.append('seasonal_input')
        tensors.append(torch.zeros((batch, cfg['seasonal_steps'], cfg['seasonal_features']), dtype=torch.float32))
    return names, tuple(tensors)


def _output_names(net: nn.Module) -> List[str]:
    if getattr(net, 'has_band', False):
        return [OUTPUT_NAME, BAND_OUTPUT_NAME]
    return [OUTPUT_NAME]


sha256_file = training_utils.sha256_file
_sha256 = sha256_file


def _run_onnx_export(
    module: nn.Module,
    ex_inputs: Tuple[torch.Tensor, ...],
    in_names: List[str],
    out_names: List[str],
    out_dir: str,
    filename: str,
    *,
    opset: int = 17,
    verify_parity: bool = True,
    max_abs_tol: float = 1e-4,
    parity_batches: Optional[List[Tuple[List[torch.Tensor], Dict[str, np.ndarray]]]] = None,
    optional_ort: bool = False,
    label: str = 'ONNX',
) -> Dict[str, object]:
    """Shared ONNX export + ONNX Runtime numerical parity verification."""
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, filename)
    export_kwargs = dict(
        input_names=in_names,
        output_names=out_names,
        dynamic_axes={n: {0: 'batch'} for n in in_names + out_names},
        opset_version=int(opset),
        do_constant_folding=True,
    )
    try:
        # Prefer legacy TorchScript ONNX exporter for broad opset-17 + dynamic-batch LSTM stability.
        torch.onnx.export(module, ex_inputs, onnx_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(module, ex_inputs, onnx_path, **export_kwargs)

    info: Dict[str, object] = {
        'onnx_path': onnx_path,
        'input_names': in_names,
        'output_names': out_names,
        'size_bytes': os.path.getsize(onnx_path),
        'parity_max_abs_diff': None,
    }
    if not verify_parity or not parity_batches:
        return info

    try:
        import onnxruntime as ort
    except ImportError:
        if optional_ort:
            logger.warning("onnxruntime not installed; skipping ONNX parity check")
            return info
        raise

    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    max_diff = 0.0
    for feed_pt, feed_ort in parity_batches:
        with torch.no_grad():
            pt_out = module(*feed_pt)
        pt_list = list(pt_out) if isinstance(pt_out, tuple) else [pt_out]
        ort_list = sess.run(out_names, feed_ort)
        for p_arr, o_arr in zip(pt_list, ort_list):
            diff = float(np.max(np.abs(p_arr.detach().cpu().numpy() - o_arr)))
            max_diff = max(max_diff, diff)

    info['parity_max_abs_diff'] = max_diff
    if max_diff > float(max_abs_tol):
        raise RuntimeError(f"{label} parity check failed: max_abs_diff={max_diff:.6f} > {max_abs_tol}")
    logger.info("%s export verified (max_abs_diff=%.2e, size=%.1f KB)",
                label, max_diff, info['size_bytes'] / 1024.0)
    return info


def _run_coreml_export(
    module: nn.Module,
    ex_inputs: Tuple[torch.Tensor, ...],
    in_names: List[str],
    out_names: List[str],
    out_dir: str,
    package_name: str,
    *,
    ios_target: str = 'iOS18',
    fp16: bool = True,
    count_lstm: bool = True,
    allow_export_fallback: bool = False,
    optional_coreml: bool = False,
) -> Optional[Dict[str, object]]:
    """Shared TorchScript trace -> CoreML 8+ MLProgram conversion, save, and zip."""
    try:
        import coremltools as ct
    except ImportError:
        if optional_coreml:
            logger.warning("coremltools not installed; skipping CoreML export")
            return None
        raise

    trace_fn = getattr(torch.jit, 'trace', None) or getattr(getattr(torch.jit, '_trace', None), 'trace', None)
    with torch.no_grad():
        if trace_fn is not None:
            traced = trace_fn(module, ex_inputs)
        elif allow_export_fallback:
            traced = torch.export.export(module, ex_inputs).run_decompositions({})
        else:
            raise RuntimeError("PyTorch tracing unavailable for CoreML export")

    ct_inputs = [
        ct.TensorType(
            name=name,
            shape=tuple(t.shape),
            dtype=np.int32 if t.dtype == torch.int32 else np.float32,
        )
        for name, t in zip(in_names, ex_inputs)
    ]
    ct_outputs = [ct.TensorType(name=name) for name in out_names]
    target_obj = getattr(ct.target, ios_target, None)
    if target_obj is None:
        target_obj = getattr(ct.target, 'iOS17', ct.target.iOS15)

    ml_model = ct.convert(
        traced,
        source='pytorch',
        convert_to='mlprogram',
        minimum_deployment_target=target_obj,
        compute_precision=ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32,
        inputs=ct_inputs,
        outputs=ct_outputs,
    )

    os.makedirs(out_dir, exist_ok=True)
    mlpackage_path = os.path.join(out_dir, package_name)
    if os.path.exists(mlpackage_path):
        shutil.rmtree(mlpackage_path)
    ml_model.save(mlpackage_path)
    zip_path = shutil.make_archive(mlpackage_path, 'zip', root_dir=out_dir, base_dir=package_name)
    size_bytes = os.path.getsize(zip_path)

    res: Dict[str, object] = {
        'mlpackage_path': mlpackage_path,
        'zip_path': zip_path,
        'target': ios_target,
        'fp16': bool(fp16),
        'output_names': [o.name for o in ml_model.get_spec().description.output],
        'zip_size_bytes': size_bytes,
    }
    if count_lstm:
        # Verify native rolled `lstm` MIL op exists (confirming zero unroll bloat)
        rolled_lstm_ops = 0
        mil_prog = getattr(ml_model, '_mil_program', None)
        if mil_prog is not None:
            for fn in mil_prog.functions.values():
                for op in fn.operations:
                    if op.op_type == 'lstm':
                        rolled_lstm_ops += 1
        res['rolled_lstm_ops'] = rolled_lstm_ops
        logger.info(
            "CoreML export complete: %s (target=%s, fp16=%s, rolled_lstm_ops=%d, zip=%.1f KB)",
            zip_path, ios_target, fp16, rolled_lstm_ops, size_bytes / 1024.0,
        )
    else:
        logger.info(
            "CoreML export complete: %s (target=%s, fp16=%s, zip=%.1f KB)",
            zip_path, ios_target, fp16, size_bytes / 1024.0,
        )
    return res


def export_onnx(
    pt_path: str,
    out_dir: str,
    *,
    onnx_name: str = ONNX_NAME,
    opset: int = 17,
    verify_parity: bool = True,
    max_abs_tol: float = 1e-4,
) -> Dict[str, object]:
    """
    Export `lstm_model.pt` -> `lstm_model.onnx` with dynamic batch axis and
    verify numerical parity against `onnxruntime` on random batch-1 & batch-3 inputs.
    """
    net = torch_model.load_checkpoint(pt_path, map_location='cpu')
    net.eval()
    wrapper = _PositionalExportWrapper(net)
    wrapper.eval()

    in_names, ex_inputs = _example_inputs_and_names(net, batch=1)
    out_names = _output_names(net)

    parity_batches = []
    if verify_parity:
        rng = np.random.default_rng(42)
        for bsz in (1, 3):
            _, sample_t = _example_inputs_and_names(net, batch=bsz)
            feed_pt, feed_ort = [], {}
            for name, tmpl in zip(in_names, sample_t):
                if tmpl.dtype == torch.int32:
                    hi = net.config['num_stations'] + 1 if name == 'station_input' else net.config['num_basins'] + 1
                    arr = rng.integers(0, max(hi, 1), size=tuple(tmpl.shape), dtype=np.int32)
                else:
                    arr = rng.normal(0.0, 0.5, size=tuple(tmpl.shape)).astype(np.float32)
                feed_pt.append(torch.from_numpy(arr))
                feed_ort[name] = arr
            parity_batches.append((feed_pt, feed_ort))

    return _run_onnx_export(
        wrapper, ex_inputs, in_names, out_names, out_dir, onnx_name,
        opset=opset, verify_parity=verify_parity, max_abs_tol=max_abs_tol,
        parity_batches=parity_batches, optional_ort=True, label='ONNX',
    )


def export_coreml(
    pt_path: str,
    out_dir: str,
    *,
    mlpackage_name: str = MLPACKAGE_NAME,
    ios_target: str = 'iOS18',
    fp16: bool = True,
) -> Optional[Dict[str, object]]:
    """
    Convert `lstm_model.pt` -> CoreML 8+ MLProgram (`lstm_model.mlpackage` +
    `.zip`) targeting `iOS18` with native rolled `mil.lstm` ops and FP16 weights.
    """
    net = torch_model.load_checkpoint(pt_path, map_location='cpu')
    net.eval()
    wrapper = _PositionalExportWrapper(net)
    wrapper.eval()

    in_names, ex_inputs = _example_inputs_and_names(net, batch=1)
    out_names = _output_names(net)
    return _run_coreml_export(
        wrapper, ex_inputs, in_names, out_names, out_dir, mlpackage_name,
        ios_target=ios_target, fp16=fp16, count_lstm=True,
        allow_export_fallback=True, optional_coreml=True,
    )


def write_manifest(base_path: str, onnx_info: Optional[dict] = None,
                   coreml_info: Optional[dict] = None,
                   student_onnx_info: Optional[dict] = None,
                   student_coreml_info: Optional[dict] = None) -> str:
    """Write mobile/CPU release `manifest.json` with SHA-256 digests and schema."""
    cfg_path = os.path.join(base_path, TRAINING_CONFIG_NAME)
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)

    student_mlpkg_zip = f'{STUDENT_MLPACKAGE_NAME}.zip'
    has_student = any(
        os.path.isfile(os.path.join(base_path, fn))
        for fn in (STUDENT_ONNX_NAME, student_mlpkg_zip, 'OpenFlowStudent.pt')
    )
    files = {}
    for fname in (
        PT_NAME, ONNX_NAME, MLPACKAGE_ZIP_NAME,
        'OpenFlowStudent.pt', STUDENT_ONNX_NAME, student_mlpkg_zip,
        TRAINING_CONFIG_NAME, 'scalers.json', 'station_index.json', 'basin_index.json',
        'upstream_gauges.json', 'basin_zones.json', 'station_attributes.json',
        'wildfire_burns.json', 'quality_report.json',
    ):
        fpath = os.path.join(base_path, fname)
        if os.path.isfile(fpath):
            files[fname] = {
                'sha256': sha256_file(fpath),
                'bytes': os.path.getsize(fpath),
            }

    student_enc = cfg.get('student_encoder_features')
    active_enc = student_enc if (has_student and student_enc) else cfg.get('encoder_features')
    manifest = {
        'format': 'openflow_release_v2_torch',
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'backend': 'torch',
        'torch_version': torch.__version__,
        'asymmetric_smap_distill': bool(cfg.get('asymmetric_smap_distill') and has_student),
        'zero_auth': bool(active_enc is not None and 'soil_moisture' not in active_enc),
        'schema': {
            'encoder_days': cfg.get('encoder_days'),
            'decoder_days': cfg.get('decoder_days'),
            'encoder_features': active_enc,
            'teacher_encoder_features': cfg.get('teacher_encoder_features') or cfg.get('encoder_features'),
            'student_encoder_features': student_enc if has_student else None,
            'decoder_features': cfg.get('decoder_features'),
            'target_features': cfg.get('target_features'),
            'static_features': cfg.get('static_features') or [],
            'seasonal_features': cfg.get('seasonal_features') or [],
            'quantiles': cfg.get('quantiles') or [],
            'output_name': OUTPUT_NAME,
            'band_output_name': BAND_OUTPUT_NAME if cfg.get('quantiles') else None,
        },
        'onnx': {
            'parity_max_abs_diff': (onnx_info or {}).get('parity_max_abs_diff'),
            'size_bytes': (onnx_info or {}).get('size_bytes'),
        } if onnx_info else None,
        'coreml': {
            'target': (coreml_info or {}).get('target'),
            'fp16': (coreml_info or {}).get('fp16'),
            'rolled_lstm_ops': (coreml_info or {}).get('rolled_lstm_ops'),
            'zip_size_bytes': (coreml_info or {}).get('zip_size_bytes'),
        } if coreml_info else None,
        'student_onnx': {
            'parity_max_abs_diff': (student_onnx_info or {}).get('parity_max_abs_diff'),
            'size_bytes': (student_onnx_info or {}).get('size_bytes'),
        } if student_onnx_info else None,
        'student_coreml': {
            'target': (student_coreml_info or {}).get('target'),
            'fp16': (student_coreml_info or {}).get('fp16'),
            'rolled_lstm_ops': (student_coreml_info or {}).get('rolled_lstm_ops'),
            'zip_size_bytes': (student_coreml_info or {}).get('zip_size_bytes'),
        } if student_coreml_info else None,
        'files': files,
    }
    out_path = os.path.join(base_path, MANIFEST_NAME)
    with open(out_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    return out_path


def export_all(base_path: str, *, ios_target: str = 'iOS18', fp16: bool = True,
               verify_onnx_parity: bool = True) -> dict:
    """Export `lstm_model.pt` (and zero-auth `OpenFlowStudent.pt` if present) to ONNX, CoreML 8+, and `manifest.json`."""
    pt_path = os.path.join(base_path, PT_NAME)
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"PyTorch checkpoint missing: {pt_path}")
    onnx_info = export_onnx(pt_path, base_path, verify_parity=verify_onnx_parity)
    coreml_info = export_coreml(pt_path, base_path, ios_target=ios_target, fp16=fp16)
    student_pt = os.path.join(base_path, 'OpenFlowStudent.pt')
    student_onnx = None
    student_coreml = None
    if os.path.exists(student_pt):
        student_onnx = export_onnx(
            student_pt, base_path, onnx_name=STUDENT_ONNX_NAME, verify_parity=verify_onnx_parity
        )
        student_coreml = export_coreml(
            student_pt, base_path, mlpackage_name=STUDENT_MLPACKAGE_NAME, ios_target=ios_target, fp16=fp16
        )
    manifest_path = write_manifest(
        base_path,
        onnx_info=onnx_info,
        coreml_info=coreml_info,
        student_onnx_info=student_onnx,
        student_coreml_info=student_coreml,
    )
    return {
        'onnx': onnx_info,
        'coreml': coreml_info,
        'student_onnx': student_onnx,
        'student_coreml': student_coreml,
        'manifest_path': manifest_path,
    }


# ---------------------------------------------------------------------------
# Phase D: Triple-Clock Student & Level-2 Meta-Stacker Exporters
# ---------------------------------------------------------------------------

STUDENT_ONNX_NAME = 'OpenFlowStudent.onnx'
STUDENT_MLPACKAGE_NAME = 'OpenFlowStudent.mlpackage'
META_ONNX_NAME = 'OpenFlowMeta.onnx'
META_MLPACKAGE_NAME = 'OpenFlowMeta.mlpackage'


class _TripleClockExportWrapper(nn.Module):
    """Fixed positional input/output wrapper around `TripleClockHydroModel`."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.in_names, _ = _triple_clock_example_inputs(net, batch=1)
        self.out_names = _triple_clock_output_names(net)

    def forward(self, *args: torch.Tensor):
        feed = {name: t for name, t in zip(self.in_names, args)}
        out = self.net(feed)
        return tuple(out[k] for k in self.out_names)


def _triple_clock_example_inputs(net: nn.Module, batch: int = 1) -> Tuple[List[str], Tuple[torch.Tensor, ...]]:
    cfg = net.config
    names: List[str] = [
        'encoder_input',
        'decoder_input',
        'persistence_input',
        'hourly_encoder_input',
        'hourly_decoder_input',
        'hourly_persistence_input',
    ]
    tensors: List[torch.Tensor] = [
        torch.zeros((batch, cfg['encoder_days'], cfg['encoder_features']), dtype=torch.float32),
        torch.zeros((batch, cfg['decoder_days'], cfg['decoder_features']), dtype=torch.float32),
        torch.zeros((batch, cfg['target_features']), dtype=torch.float32),
        torch.zeros((batch, cfg['hourly_encoder_hours'], cfg['hourly_encoder_features']), dtype=torch.float32),
        torch.zeros((batch, cfg['hourly_decoder_hours'], cfg['hourly_decoder_features']), dtype=torch.float32),
        torch.zeros((batch, 1), dtype=torch.float32),
    ]
    if cfg.get('static_features', 0) > 0:
        names.append('static_input')
        tensors.append(torch.zeros((batch, cfg['static_features']), dtype=torch.float32))
    if cfg.get('seasonal_features', 0) > 0:
        names.append('seasonal_input')
        tensors.append(torch.zeros((batch, cfg['seasonal_steps'], cfg['seasonal_features']), dtype=torch.float32))
    return names, tuple(tensors)


def _triple_clock_output_names(net: nn.Module) -> List[str]:
    names = ['daily_flow', 'hourly_flow', 'tail_diurnal']
    if getattr(net, 'has_band', False):
        names.extend(['daily_quantiles', 'hourly_quantiles'])
    return names


def _load_triple_clock(net_or_path) -> nn.Module:
    import triple_clock_model as tcm
    net = tcm.load_triple_clock_checkpoint(net_or_path, map_location='cpu') if isinstance(net_or_path, str) else net_or_path
    net.eval()
    return net


def _load_meta_net(net_or_path):
    import meta_stacker
    net = meta_stacker.load_meta_stacker(net_or_path, map_location='cpu') if isinstance(net_or_path, str) else net_or_path
    net.eval()
    return net


def export_triple_clock_onnx(
    net_or_path,
    out_dir: str,
    *,
    filename: str = STUDENT_ONNX_NAME,
    opset: int = 17,
    verify_parity: bool = True,
    max_abs_tol: float = 1e-4,
) -> Dict[str, object]:
    """Export Triple-Clock Student `TripleClockHydroModel` -> ONNX + ORT parity check."""
    net = _load_triple_clock(net_or_path)
    wrapper = _TripleClockExportWrapper(net)
    wrapper.eval()
    in_names, ex_inputs = _triple_clock_example_inputs(net, batch=1)
    out_names = _triple_clock_output_names(net)

    parity_batches = []
    if verify_parity:
        rng = np.random.default_rng(7)
        for bsz in (1, 3):
            _, tmpls = _triple_clock_example_inputs(net, batch=bsz)
            feed_pt, feed_ort = [], {}
            for name, tmpl in zip(in_names, tmpls):
                arr = rng.normal(0.0, 0.5, size=tuple(tmpl.shape)).astype(np.float32)
                feed_pt.append(torch.from_numpy(arr))
                feed_ort[name] = arr
            parity_batches.append((feed_pt, feed_ort))

    return _run_onnx_export(
        wrapper, ex_inputs, in_names, out_names, out_dir, filename,
        opset=opset, verify_parity=verify_parity, max_abs_tol=max_abs_tol,
        parity_batches=parity_batches, label='Triple-Clock ONNX',
    )


def export_triple_clock_coreml(
    net_or_path,
    out_dir: str,
    *,
    package_name: str = STUDENT_MLPACKAGE_NAME,
    ios_target: str = 'iOS18',
    fp16: bool = True,
) -> Dict[str, object]:
    """Export Triple-Clock Student -> CoreML 8+ `MLProgram` (iOS18, FP16, native rolled `mil.lstm`)."""
    net = _load_triple_clock(net_or_path)
    wrapper = _TripleClockExportWrapper(net)
    wrapper.eval()
    in_names, ex_inputs = _triple_clock_example_inputs(net, batch=1)
    out_names = _triple_clock_output_names(net)
    return _run_coreml_export(
        wrapper, ex_inputs, in_names, out_names, out_dir, package_name,
        ios_target=ios_target, fp16=fp16, count_lstm=True,
    )


def _meta_example_inputs(net) -> Tuple[List[str], List[str], Tuple[torch.Tensor, ...]]:
    t_steps = net.max_steps
    ex = (
        torch.zeros((1, t_steps, net.num_specialists), dtype=torch.float32),
        torch.ones((1, t_steps, net.num_specialists), dtype=torch.float32),
        torch.zeros((1, t_steps, net.context_dim), dtype=torch.float32),
    )
    return ['l1_preds', 'l1_mask', 'context'], ['fused_pred', 'fused_weights', 'fused_quantiles'], ex


def export_meta_onnx(
    net_or_path,
    out_dir: str,
    *,
    filename: str = META_ONNX_NAME,
    opset: int = 17,
    verify_parity: bool = True,
    max_abs_tol: float = 1e-4,
) -> Dict[str, object]:
    """Export Level-2 `MetaStackerNet` -> ONNX + ORT parity check."""
    net = _load_meta_net(net_or_path)
    in_names, out_names, ex_inputs = _meta_example_inputs(net)
    t_steps = net.max_steps

    parity_batches = []
    if verify_parity:
        rng = np.random.default_rng(11)
        for bsz in (1, 4):
            p = rng.normal(5.0, 0.5, size=(bsz, t_steps, net.num_specialists)).astype(np.float32)
            m = np.ones((bsz, t_steps, net.num_specialists), dtype=np.float32)
            m[:, :, 1] = 0.0  # test masked missing specialist
            c = rng.uniform(0.0, 1.0, size=(bsz, t_steps, net.context_dim)).astype(np.float32)
            parity_batches.append((
                [torch.from_numpy(p), torch.from_numpy(m), torch.from_numpy(c)],
                {'l1_preds': p, 'l1_mask': m, 'context': c},
            ))

    return _run_onnx_export(
        net, ex_inputs, in_names, out_names, out_dir, filename,
        opset=opset, verify_parity=verify_parity, max_abs_tol=max_abs_tol,
        parity_batches=parity_batches, label='MetaStacker ONNX',
    )


def export_meta_coreml(
    net_or_path,
    out_dir: str,
    *,
    package_name: str = META_MLPACKAGE_NAME,
    ios_target: str = 'iOS18',
    fp16: bool = True,
) -> Dict[str, object]:
    """Export Level-2 `MetaStackerNet` -> CoreML 8+ `MLProgram` (iOS18, FP16)."""
    net = _load_meta_net(net_or_path)
    in_names, out_names, ex_inputs = _meta_example_inputs(net)
    return _run_coreml_export(
        net, ex_inputs, in_names, out_names, out_dir, package_name,
        ios_target=ios_target, fp16=fp16, count_lstm=False,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Export OpenFlow PyTorch model to ONNX & CoreML 8+')
    parser.add_argument('--base-path', default='.', help='Directory containing lstm_model.pt')
    parser.add_argument('--ios-target', default='iOS18', help='CoreML deployment target (default: iOS18)')
    parser.add_argument('--fp32', action='store_true', help='Export CoreML weights in FP32 instead of FP16')
    parser.add_argument('--skip-parity', action='store_true', help='Skip ONNX Runtime numerical parity check')
    args = parser.parse_args(argv)
    export_all(
        os.path.abspath(args.base_path),
        ios_target=args.ios_target,
        fp16=not args.fp32,
        verify_onnx_parity=not args.skip_parity,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
