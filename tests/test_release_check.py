"""Pre-release checks for a trained model (release_check.py); no TensorFlow."""
import hashlib
import json
import os

import release_check


def _write(d, name, data):
    path = os.path.join(d, name)
    with open(path, 'w' if isinstance(data, str) else 'wb') as f:
        f.write(data)
    return path


def _model_dir(tmp_path, gate_passed=True):
    d = str(tmp_path)
    files = {name: '{}' for name in release_check.REQUIRED if name not in ('manifest.json', 'quality_report.json')}
    files['OpenFlowStudent.onnx'] = 'onnx-weights'
    files['OpenFlowStudent.mlpackage.zip'] = 'coreml-fp16-zip'
    files['training_config.json'] = json.dumps({'backend': 'torch', 'num_stations': 192, 'training_years': 25,
                                                 'ensemble_size': 3, 'final_refit': True, 'disabled_sources': ['PRIOR']})
    for name, data in files.items():
        _write(d, name, data)
    manifest = {'model_version': 'model-212', 'backend': 'torch', 'zero_auth': True,
                'files': {n: {'bytes': len(v), 'sha256': hashlib.sha256(v.encode()).hexdigest()}
                          for n, v in files.items()}}
    _write(d, 'manifest.json', json.dumps(manifest))
    _write(d, 'quality_report.json', json.dumps({'gate': {'passed': gate_passed, 'checks': [
        {'check': 'day 1 close to persistence', 'passed': gate_passed, 'detail': 'model 2.9% vs 3.8%'}]}}))
    _write(d, 'quality_report.md', '# OpenFlow forecast quality\n\n**Quality gate: PASSED**\n')
    return d


def test_complete_passing_model_releases_with_notes(tmp_path):
    d = _model_dir(tmp_path)
    assert release_check.problems(d) == []
    notes = str(tmp_path / 'notes.md')
    assert release_check.main(['--dir', d, '--notes', notes, '--run-url', 'https://x/runs/1',
                               '--commit', 'abcdef1234567890', '--branch', 'dev']) == 0
    text = open(notes).read()
    assert 'https://x/runs/1' in text and '`abcdef123456`' in text and '`dev`' in text
    assert '| Training years | 25 |' in text and 'Quality gate: PASSED' in text
    assert 'OpenFlowStudent.mlpackage.zip' in text and 'PRIOR' in text


def test_failed_gate_tampered_file_or_missing_mobile_model_blocks_release(tmp_path, capsys):
    d = _model_dir(tmp_path, gate_passed=False)
    assert any('quality gate failed' in p and 'day 1' in p for p in release_check.problems(d))
    _write(d, 'OpenFlowStudent.onnx', 'tampered')
    assert 'sha256 mismatch for OpenFlowStudent.onnx' in release_check.problems(d)
    os.remove(os.path.join(d, 'OpenFlowStudent.mlpackage.zip'))
    issues = release_check.problems(d)
    assert any(i.startswith('no mobile model') for i in issues)
    assert 'manifest lists OpenFlowStudent.mlpackage.zip but it is missing' in issues
    assert release_check.main(['--dir', d]) == 1
    assert 'Not releasing' in capsys.readouterr().out


def test_missing_required_file_blocks_release(tmp_path):
    d = _model_dir(tmp_path)
    os.remove(os.path.join(d, 'basin_zones.json'))
    assert 'missing basin_zones.json' in release_check.problems(d)


def test_pytorch_v2_dict_manifest_passes_and_detects_tamper(tmp_path):
    d = str(tmp_path)
    files = {
        'lstm_model.pt': 'pt-weights',
        'lstm_model.onnx': 'onnx-graph',
        'lstm_model.mlpackage.zip': 'coreml-fp16-zip',
        'scalers.json': '{}',
        'station_index.json': '{}',
        'basin_index.json': '{}',
        'upstream_gauges.json': '{}',
        'basin_zones.json': '{}',
        'training_config.json': json.dumps({
            'backend': 'torch', 'num_stations': 19, 'training_years': 25,
            'ensemble_size': 3, 'final_refit': True, 'disabled_sources': ['PRIOR'],
        }),
    }
    for name, data in files.items():
        _write(d, name, data)
    manifest = {
        'format': 'openflow_release_v2_torch',
        'backend': 'torch',
        'files': {
            n: {'bytes': len(v), 'sha256': hashlib.sha256(v.encode()).hexdigest()}
            for n, v in files.items()
        },
    }
    _write(d, 'manifest.json', json.dumps(manifest))
    _write(d, 'quality_report.json', json.dumps({'gate': {'passed': True, 'checks': []}}))

    assert release_check.problems(d) == []
    notes = release_check.release_notes(d, commit='1234567890ab', branch='dev')
    assert '| Backend | torch |' in notes
    assert 'lstm_model.onnx' in notes and 'lstm_model.mlpackage.zip' in notes

    # Tampering must be caught on dict-format manifests too
    _write(d, 'lstm_model.onnx', 'corrupted')
    assert 'sha256 mismatch for lstm_model.onnx' in release_check.problems(d)


def test_v3_triple_clock_mobile_bundle_passes_release_check(tmp_path):
    d = str(tmp_path)
    files = {
        'OpenFlowStudent.onnx': 'student-onnx',
        'OpenFlowStudent.mlpackage.zip': 'student-coreml',
        'OpenFlowMeta.onnx': 'meta-onnx',
        'OpenFlowMeta.mlpackage.zip': 'meta-coreml',
        'basins.sqlite': 'sqlite-db',
        'mobile_contract.json': '{}',
        'golden_parity_vectors.json': '{}',
    }
    for name, data in files.items():
        _write(d, name, data)
    manifest = {
        'format': 'openflow_mobile_v3_triple_clock',
        'model_version': 'v3.0.0',
        'files': {
            n: {'bytes': len(v), 'sha256': hashlib.sha256(v.encode()).hexdigest()}
            for n, v in files.items()
        },
    }
    _write(d, 'manifest.json', json.dumps(manifest))
    assert release_check.problems(d) == []
    notes = release_check.release_notes(d, commit='fedcba987654', branch='dev')
    assert '| Model version (manifest) | v3.0.0 |' in notes
    assert 'OpenFlowStudent.mlpackage.zip' in notes

    os.remove(os.path.join(d, 'golden_parity_vectors.json'))
    issues = release_check.problems(d)
    assert 'missing golden_parity_vectors.json' in issues


def test_status_dashboard_skips_disabled_nwm_and_tracks_torch(tmp_path):
    import importlib.util
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location('openflow_status', os.path.join(repo_root, 'scripts', 'status.py'))
    status_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(status_mod)

    # Mid-run PyTorch training log with NWM skipped (OPENFLOW_DISABLE_PRIOR=1)
    mid_log = str(tmp_path / 'rtx6000_mid.log')
    with open(mid_log, 'w') as f:
        f.write(
            "==> Pre-extracting NASA Earthdata SMAP L3 Enhanced\n"
            "SMAP prefetch complete\n"
            "==> Pre-extracting Open-Meteo S3 ERA5-Land + ERA5 daily series\n"
            "ERA5 S3 prefetch complete\n"
            "==> Syncing Feature Store & archived weather forecasts\n"
            "PyTorch compute: NVIDIA RTX 6000 Ada\n"
            "Training member 1/3\n"
            "Epoch 1/50\n"
        )
    st_mid = status_mod.parse_log(mid_log)
    assert st_mid['done_all'] is False
    assert st_mid['active_idx'] == 5
    assert st_mid['details']['nwm'] == 'skipped'
    assert 'member 1/3' in st_mid['details']['train']
    assert 'ep 1/' in st_mid['details']['train']

    # Completed run log with ONNX + CoreML export
    done_log = str(tmp_path / 'rtx6000_done.log')
    with open(done_log, 'w') as f:
        f.write(
            open(mid_log).read()
            + "ONNX export verified (max_abs_diff=1.0e-6)\n"
            + "CoreML export complete: lstm_model.mlpackage.zip\n"
            + "==> Done! Artifacts written to /repo\n"
        )
    st = status_mod.parse_log(done_log)
    assert st['done_all'] is True
    assert st['details']['nwm'] == 'skipped'
    assert st['details']['train'] == 'done'
    assert st['details']['export'] == 'done'
    assert st['overall_pct'] == 100.0


