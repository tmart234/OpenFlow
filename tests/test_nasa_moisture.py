"""
Tests for the consolidated SMAP soil-moisture fetcher (nasa_moisture.main).

We mock at the earthaccess + polygon-lookup boundaries so the test runs offline
and deterministically; the on-disk extraction is exercised by writing a tiny
real HDF5 file and reading it back through _extract_polygon_mean.
"""

import os
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

# h5py is part of requirements-data.txt; skip if not installed.
h5py = pytest.importorskip('h5py')

from data import nasa_moisture


# Polygon big enough to contain the synthetic grids used below.
_POLYGON = [(-106.5, 39.5), (-104.5, 39.5), (-104.5, 41.5), (-106.5, 41.5)]


@pytest.fixture(autouse=True)
def _isolate_series_dir(monkeypatch, tmp_path_factory):
    """Keep tests away from any real pre-extracted series in ~/.cache."""
    monkeypatch.setenv('OPENFLOW_SMAP_SERIES_DIR', str(tmp_path_factory.mktemp('no_series')))


def _write_smap_h5(path, sm_am, sm_pm=None, qflag_am=None, qflag_pm=None):
    """Write a minimal SMAP-shaped HDF5 file at `path`."""
    lat = np.array([
        [40.0, 40.0, 40.0],
        [40.5, 40.5, 40.5],
        [41.0, 41.0, 41.0],
    ])
    lon = np.array([
        [-106.0, -105.5, -105.0],
        [-106.0, -105.5, -105.0],
        [-106.0, -105.5, -105.0],
    ])
    with h5py.File(path, 'w') as f:
        am = f.create_group('Soil_Moisture_Retrieval_Data_AM')
        am.create_dataset('soil_moisture', data=sm_am)
        am.create_dataset('latitude', data=lat)
        am.create_dataset('longitude', data=lon)
        if qflag_am is not None:
            am.create_dataset('retrieval_qual_flag', data=qflag_am)
        if sm_pm is not None:
            pm = f.create_group('Soil_Moisture_Retrieval_Data_PM')
            pm.create_dataset('soil_moisture', data=sm_pm)
            pm.create_dataset('latitude', data=lat)
            pm.create_dataset('longitude', data=lon)
            if qflag_pm is not None:
                pm.create_dataset('retrieval_qual_flag', data=qflag_pm)


class _FakeGranule:
    """Stand-in for an earthaccess granule with the bits nasa_moisture uses."""

    def __init__(self, filename):
        self._filename = filename

    def data_links(self):
        return [f"https://example.test/{self._filename}"]


def test_extract_polygon_mean_averages_valid_pixels_only(tmp_path):
    path = str(tmp_path / 'sm.h5')
    sm = np.array([
        [-9999.0, 0.25, 0.30],
        [0.20, 0.35, 0.40],
        [-9999.0, 0.45, 0.50],
    ])
    _write_smap_h5(path, sm)
    value = nasa_moisture._extract_polygon_mean(path, _POLYGON)
    expected = (0.25 + 0.30 + 0.20 + 0.35 + 0.40 + 0.45 + 0.50) / 7
    assert value == pytest.approx(expected)


def test_extract_polygon_mean_returns_none_when_all_fill(tmp_path):
    path = str(tmp_path / 'sm.h5')
    sm = np.full((3, 3), -9999.0)
    _write_smap_h5(path, sm)
    assert nasa_moisture._extract_polygon_mean(path, _POLYGON) is None


def test_extract_polygon_mean_combines_am_and_pm(tmp_path):
    path = str(tmp_path / 'sm.h5')
    sm_am = np.full((3, 3), 0.20)
    sm_pm = np.full((3, 3), 0.40)
    _write_smap_h5(path, sm_am, sm_pm=sm_pm)
    # 9 AM pixels at 0.2 + 9 PM pixels at 0.4 -> grand mean of 0.30.
    assert nasa_moisture._extract_polygon_mean(path, _POLYGON) == pytest.approx(0.30)


def test_extract_polygon_mean_clips_to_valid_range(tmp_path):
    path = str(tmp_path / 'sm.h5')
    sm = np.array([
        [0.30, 0.40, 5.0],     # 5.0 > VALID_MAX -- rejected
        [0.20, -0.10, 0.50],   # -0.10 < VALID_MIN -- rejected
        [0.10, 0.20, 0.30],
    ])
    _write_smap_h5(path, sm)
    value = nasa_moisture._extract_polygon_mean(path, _POLYGON)
    kept = [0.30, 0.40, 0.20, 0.50, 0.10, 0.20, 0.30]
    assert value == pytest.approx(sum(kept) / len(kept))


def test_granule_date_parses_from_filename():
    g = _FakeGranule('SMAP_L3_SM_P_E_20240115_R18290_001.h5')
    assert nasa_moisture._granule_date(g) == date(2024, 1, 15)


def test_granule_date_returns_none_when_no_pattern():
    g = _FakeGranule('arbitrary_filename.h5')
    assert nasa_moisture._granule_date(g) is None


def test_main_returns_empty_when_polygon_lookup_fails(monkeypatch):
    monkeypatch.setattr(nasa_moisture, '_get_huc8_polygon', lambda lat, lon: None)
    out = nasa_moisture.main(40.0, -105.0, '2024-01-01', '2024-01-03')
    assert out.empty
    assert list(out.columns) == ['Date', 'soil_moisture']


def test_main_returns_empty_when_auth_fails(monkeypatch):
    monkeypatch.setattr(nasa_moisture, '_get_huc8_polygon', lambda lat, lon: _POLYGON)
    monkeypatch.setattr(nasa_moisture, '_login_earthdata', lambda: None)
    out = nasa_moisture.main(40.0, -105.0, '2024-01-01', '2024-01-03')
    assert out.empty


def test_main_returns_empty_when_no_granules(monkeypatch):
    monkeypatch.setattr(nasa_moisture, '_get_huc8_polygon', lambda lat, lon: _POLYGON)
    monkeypatch.setattr(nasa_moisture, '_login_earthdata', lambda: object())
    monkeypatch.setattr(nasa_moisture, '_search_granules',
                        lambda poly, s, e: [])
    out = nasa_moisture.main(40.0, -105.0, '2024-01-01', '2024-01-03')
    assert out.empty


def test_main_end_to_end_with_mocked_search_and_download(monkeypatch, tmp_path):
    # Two distinct dates, each with a known mean. Build the granule fixtures.
    g1_path = str(tmp_path / 'SMAP_L3_SM_P_E_20240115_R18290_001.h5')
    g2_path = str(tmp_path / 'SMAP_L3_SM_P_E_20240116_R18290_001.h5')
    _write_smap_h5(g1_path, np.full((3, 3), 0.30))
    _write_smap_h5(g2_path, np.full((3, 3), 0.50))

    g1 = _FakeGranule('SMAP_L3_SM_P_E_20240115_R18290_001.h5')
    g2 = _FakeGranule('SMAP_L3_SM_P_E_20240116_R18290_001.h5')

    download_map = {id(g1): g1_path, id(g2): g2_path}

    monkeypatch.setattr(nasa_moisture, '_get_huc8_polygon', lambda lat, lon: _POLYGON)
    monkeypatch.setattr(nasa_moisture, '_login_earthdata', lambda: object())
    monkeypatch.setattr(nasa_moisture, '_search_granules',
                        lambda poly, s, e: [g1, g2])

    def fake_download(granule, tmpdir):
        # Copy fixture into the temp dir so the real cleanup path runs cleanly.
        import shutil
        src = download_map[id(granule)]
        dst = f"{tmpdir}/{src.rsplit('/', 1)[-1]}"
        shutil.copy(src, dst)
        return dst

    monkeypatch.setattr(nasa_moisture, '_download_granule', fake_download)

    out = nasa_moisture.main(40.0, -105.0, '2024-01-15', '2024-01-16')
    assert list(out.columns) == ['Date', 'soil_moisture']
    assert len(out) == 2
    assert out.iloc[0]['Date'] == '2024-01-15'
    assert out.iloc[0]['soil_moisture'] == pytest.approx(0.30)
    assert out.iloc[1]['Date'] == '2024-01-16'
    assert out.iloc[1]['soil_moisture'] == pytest.approx(0.50)


def test_main_collapses_multiple_granules_on_same_date(monkeypatch, tmp_path):
    # Two granules tagged with the same date -- the daily series collapses
    # them via mean (single row, averaged value).
    a_path = str(tmp_path / 'SMAP_L3_SM_P_E_20240120_pass_a_001.h5')
    b_path = str(tmp_path / 'SMAP_L3_SM_P_E_20240120_pass_b_001.h5')
    _write_smap_h5(a_path, np.full((3, 3), 0.20))
    _write_smap_h5(b_path, np.full((3, 3), 0.40))

    g_a = _FakeGranule(a_path.rsplit('/', 1)[-1])
    g_b = _FakeGranule(b_path.rsplit('/', 1)[-1])
    download_map = {id(g_a): a_path, id(g_b): b_path}

    monkeypatch.setattr(nasa_moisture, '_get_huc8_polygon', lambda lat, lon: _POLYGON)
    monkeypatch.setattr(nasa_moisture, '_login_earthdata', lambda: object())
    monkeypatch.setattr(nasa_moisture, '_search_granules',
                        lambda poly, s, e: [g_a, g_b])

    def fake_download(granule, tmpdir):
        import shutil
        src = download_map[id(granule)]
        dst = f"{tmpdir}/{src.rsplit('/', 1)[-1]}"
        shutil.copy(src, dst)
        return dst

    monkeypatch.setattr(nasa_moisture, '_download_granule', fake_download)

    out = nasa_moisture.main(40.0, -105.0, '2024-01-20', '2024-01-20')
    assert len(out) == 1
    assert out.iloc[0]['Date'] == '2024-01-20'
    assert out.iloc[0]['soil_moisture'] == pytest.approx(0.30)


def test_main_skips_granules_that_fail_download(monkeypatch, tmp_path):
    good_path = str(tmp_path / 'SMAP_L3_SM_P_E_20240117_R001_001.h5')
    _write_smap_h5(good_path, np.full((3, 3), 0.25))

    g_bad = _FakeGranule('SMAP_L3_SM_P_E_20240115_R000_001.h5')
    g_good = _FakeGranule('SMAP_L3_SM_P_E_20240117_R001_001.h5')

    monkeypatch.setattr(nasa_moisture, '_get_huc8_polygon', lambda lat, lon: _POLYGON)
    monkeypatch.setattr(nasa_moisture, '_login_earthdata', lambda: object())
    monkeypatch.setattr(nasa_moisture, '_search_granules',
                        lambda poly, s, e: [g_bad, g_good])

    def fake_download(granule, tmpdir):
        if granule is g_bad:
            return None
        import shutil
        dst = f"{tmpdir}/{good_path.rsplit('/', 1)[-1]}"
        shutil.copy(good_path, dst)
        return dst

    monkeypatch.setattr(nasa_moisture, '_download_granule', fake_download)

    out = nasa_moisture.main(40.0, -105.0, '2024-01-15', '2024-01-17')
    assert len(out) == 1
    assert out.iloc[0]['Date'] == '2024-01-17'


def test_to_date_accepts_string_datetime_and_date():
    assert nasa_moisture._to_date('2024-01-15') == date(2024, 1, 15)
    assert nasa_moisture._to_date(datetime(2024, 1, 15, 12, 0)) == date(2024, 1, 15)
    assert nasa_moisture._to_date(date(2024, 1, 15)) == date(2024, 1, 15)


def test_extract_polygon_mean_drops_not_recommended_quality_pixels(tmp_path):
    path = str(tmp_path / 'sm.h5')
    # All pixels have legitimate-looking soil moisture; the quality flag
    # rejects half of them (bit 0 = 1 means "not recommended"). The polygon
    # mean must reflect only the recommended pixels.
    sm = np.full((3, 3), 0.40)
    qflag = np.array([
        [1, 1, 1],  # all not-recommended
        [0, 0, 0],  # all recommended
        [1, 1, 1],  # all not-recommended
    ], dtype='int32')
    _write_smap_h5(path, sm, qflag_am=qflag)
    value = nasa_moisture._extract_polygon_mean(path, _POLYGON)
    # Only the middle row's 3 pixels survive -- all happen to be 0.40.
    assert value == pytest.approx(0.40)


def test_extract_polygon_mean_returns_none_when_quality_flag_rejects_all(tmp_path):
    path = str(tmp_path / 'sm.h5')
    sm = np.full((3, 3), 0.40)
    qflag = np.ones((3, 3), dtype='int32')  # every pixel "not recommended"
    _write_smap_h5(path, sm, qflag_am=qflag)
    assert nasa_moisture._extract_polygon_mean(path, _POLYGON) is None


def test_extract_polygon_mean_proceeds_when_quality_dataset_missing(tmp_path):
    # Older granules sometimes omit retrieval_qual_flag; we must not refuse
    # to extract in that case.
    path = str(tmp_path / 'sm.h5')
    sm = np.full((3, 3), 0.30)
    _write_smap_h5(path, sm)  # no qflag dataset
    assert nasa_moisture._extract_polygon_mean(path, _POLYGON) == pytest.approx(0.30)


def test_extract_polygon_mean_ignores_quality_flag_when_disabled(tmp_path):
    path = str(tmp_path / 'sm.h5')
    sm = np.full((3, 3), 0.40)
    qflag = np.ones((3, 3), dtype='int32')  # all "not recommended"
    _write_smap_h5(path, sm, qflag_am=qflag)
    value = nasa_moisture._extract_polygon_mean(
        path, _POLYGON, use_quality_flag=False)
    # With the filter off, every in-bbox / in-range pixel counts.
    assert value == pytest.approx(0.40)


def test_granule_cache_dedupes_downloads_within_a_process(monkeypatch, tmp_path):
    # Two main() calls hitting the same granule must only invoke the actual
    # download once -- the cache lets neighboring stations share global daily
    # granules without re-fetching.
    nasa_moisture._GRANULE_PATH_CACHE.clear()
    cache_dir = str(tmp_path / 'cache')
    monkeypatch.setenv('OPENFLOW_SMAP_CACHE_DIR', cache_dir)

    granule_path = str(tmp_path / 'SMAP_L3_SM_P_E_20240115_R001_001.h5')
    _write_smap_h5(granule_path, np.full((3, 3), 0.25))
    g = _FakeGranule('SMAP_L3_SM_P_E_20240115_R001_001.h5')

    download_calls = {'n': 0}

    class _FakeEA:
        @staticmethod
        def download(granules, local_path):
            download_calls['n'] += 1
            import shutil
            dst = os.path.join(local_path, 'SMAP_L3_SM_P_E_20240115_R001_001.h5')
            shutil.copy(granule_path, dst)
            return [dst]

    import sys
    monkeypatch.setitem(sys.modules, 'earthaccess', _FakeEA)
    monkeypatch.setattr(nasa_moisture, '_get_huc8_polygon', lambda lat, lon: _POLYGON)
    monkeypatch.setattr(nasa_moisture, '_login_earthdata', lambda: object())
    monkeypatch.setattr(nasa_moisture, '_search_granules',
                        lambda poly, s, e: [g])

    out1 = nasa_moisture.main(40.0, -105.0, '2024-01-15', '2024-01-15')
    out2 = nasa_moisture.main(40.1, -105.1, '2024-01-15', '2024-01-15')

    assert not out1.empty and not out2.empty
    # The actual download was invoked exactly once across both main() calls.
    assert download_calls['n'] == 1


def test_granule_cache_picks_up_existing_disk_files(monkeypatch, tmp_path):
    # If a previous process populated the cache dir, a fresh process should
    # still hit the cache without re-downloading.
    nasa_moisture._GRANULE_PATH_CACHE.clear()
    cache_dir = str(tmp_path / 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    monkeypatch.setenv('OPENFLOW_SMAP_CACHE_DIR', cache_dir)

    # Pre-populate the cache dir with the granule file (simulating a previous
    # run that already downloaded it).
    cached_path = os.path.join(cache_dir, 'SMAP_L3_SM_P_E_20240115_R001_001.h5')
    _write_smap_h5(cached_path, np.full((3, 3), 0.35))
    g = _FakeGranule('SMAP_L3_SM_P_E_20240115_R001_001.h5')

    class _FailingEA:
        @staticmethod
        def download(granules, local_path):
            raise AssertionError("download must not be called when cached on disk")

    import sys
    monkeypatch.setitem(sys.modules, 'earthaccess', _FailingEA)
    monkeypatch.setattr(nasa_moisture, '_get_huc8_polygon', lambda lat, lon: _POLYGON)
    monkeypatch.setattr(nasa_moisture, '_login_earthdata', lambda: object())
    monkeypatch.setattr(nasa_moisture, '_search_granules',
                        lambda poly, s, e: [g])

    out = nasa_moisture.main(40.0, -105.0, '2024-01-15', '2024-01-15')
    assert not out.empty
    assert out.iloc[0]['soil_moisture'] == pytest.approx(0.35)


def test_granule_cache_evicts_lru_when_over_budget(monkeypatch, tmp_path):
    nasa_moisture._GRANULE_PATH_CACHE.clear()
    cache_dir = str(tmp_path / 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    monkeypatch.setenv('OPENFLOW_SMAP_CACHE_DIR', cache_dir)

    src1 = str(tmp_path / 'SMAP_L3_SM_P_E_20240115_R001_001.h5')
    src2 = str(tmp_path / 'SMAP_L3_SM_P_E_20240116_R001_001.h5')
    _write_smap_h5(src1, np.full((3, 3), 0.20))
    _write_smap_h5(src2, np.full((3, 3), 0.40))
    one_size = os.path.getsize(src1)

    # Cap just above one file's size so downloading the second must evict the first.
    monkeypatch.setattr(nasa_moisture, '_cache_max_bytes', lambda: one_size + 64)
    monkeypatch.setattr(nasa_moisture, '_free_disk_bytes', lambda p: 10 * 1024 ** 3)

    g1 = _FakeGranule('SMAP_L3_SM_P_E_20240115_R001_001.h5')
    g2 = _FakeGranule('SMAP_L3_SM_P_E_20240116_R001_001.h5')
    src_by_name = {
        'SMAP_L3_SM_P_E_20240115_R001_001.h5': src1,
        'SMAP_L3_SM_P_E_20240116_R001_001.h5': src2,
    }

    class _FakeEA:
        @staticmethod
        def download(granules, local_path):
            import shutil
            name = nasa_moisture._granule_cache_key(granules[0])
            dst = os.path.join(local_path, name)
            shutil.copy(src_by_name[name], dst)
            return [dst]

    import sys
    monkeypatch.setitem(sys.modules, 'earthaccess', _FakeEA)
    p1 = nasa_moisture._download_granule(g1, cache_dir)
    assert p1 and os.path.exists(p1)
    # Give file 1 an older mtime so LRU ordering is deterministic.
    os.utime(p1, (1000, 1000))
    p2 = nasa_moisture._download_granule(g2, cache_dir)
    assert p2 and os.path.exists(p2)
    assert not os.path.exists(p1)
    assert 'SMAP_L3_SM_P_E_20240115_R001_001.h5' not in nasa_moisture._GRANULE_PATH_CACHE


def test_granule_cache_zero_budget_unlinks_after_extract(monkeypatch, tmp_path):
    nasa_moisture._GRANULE_PATH_CACHE.clear()
    cache_dir = str(tmp_path / 'cache')
    monkeypatch.setenv('OPENFLOW_SMAP_CACHE_DIR', cache_dir)
    monkeypatch.setenv('OPENFLOW_SMAP_CACHE_MAX_MB', '0')
    monkeypatch.setattr(nasa_moisture, '_free_disk_bytes', lambda p: 10 * 1024 ** 3)

    src = str(tmp_path / 'SMAP_L3_SM_P_E_20240115_R001_001.h5')
    _write_smap_h5(src, np.full((3, 3), 0.30))
    g = _FakeGranule('SMAP_L3_SM_P_E_20240115_R001_001.h5')

    class _FakeEA:
        @staticmethod
        def download(granules, local_path):
            import shutil
            dst = os.path.join(local_path, 'SMAP_L3_SM_P_E_20240115_R001_001.h5')
            shutil.copy(src, dst)
            return [dst]

    import sys
    monkeypatch.setitem(sys.modules, 'earthaccess', _FakeEA)
    monkeypatch.setattr(nasa_moisture, '_get_huc8_polygon', lambda lat, lon: _POLYGON)
    monkeypatch.setattr(nasa_moisture, '_login_earthdata', lambda: object())
    monkeypatch.setattr(nasa_moisture, '_search_granules', lambda poly, s, e: [g])

    out = nasa_moisture.main(40.0, -105.0, '2024-01-15', '2024-01-15')
    assert len(out) == 1
    assert out.iloc[0]['soil_moisture'] == pytest.approx(0.30)
    assert os.listdir(cache_dir) == []


def test_download_granule_skips_and_evicts_when_disk_space_low(monkeypatch, tmp_path):
    nasa_moisture._GRANULE_PATH_CACHE.clear()
    cache_dir = str(tmp_path / 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    stale = os.path.join(cache_dir, 'old_granule.h5')
    with open(stale, 'wb') as f:
        f.write(b'x' * 128)

    # Simulate host disk below MIN_FREE_DISK_MB.
    monkeypatch.setattr(nasa_moisture, '_free_disk_bytes', lambda p: 100 * 1024 * 1024)

    class _FailingEA:
        @staticmethod
        def download(granules, local_path):
            raise AssertionError("must not download when free disk is below MIN_FREE_DISK_MB")

    import sys
    monkeypatch.setitem(sys.modules, 'earthaccess', _FailingEA)
    g = _FakeGranule('SMAP_L3_SM_P_E_20240118_R001_001.h5')
    assert nasa_moisture._download_granule(g, cache_dir) is None
    assert not os.path.exists(stale)


def _write_series(tmp_path, huc8s, rows=''):
    import json
    d = tmp_path / 'series'
    d.mkdir()
    (d / '10190004.csv').write_text('Date,soil_moisture\n' + rows)
    (d / '_coords_index.json').write_text(json.dumps({'10190004': [40.0, -105.0]}))
    (d / '_done_dates.json').write_text(json.dumps({'huc8s': huc8s, 'dates': ['2024-01-15']}))
    return str(d)


@pytest.mark.parametrize('rows', ['', '2023-07-01,0.2\n'])
def test_main_trusts_empty_prefetched_series(monkeypatch, tmp_path, rows):
    # No rows at all, or none inside the window: never fall back to granules.
    monkeypatch.setenv('OPENFLOW_SMAP_SERIES_DIR', _write_series(tmp_path, ['10190004'], rows))

    def _boom(*a, **k):
        raise AssertionError('fell back to granule download')

    monkeypatch.setattr(nasa_moisture, '_get_huc8_polygon', _boom)
    monkeypatch.setattr(nasa_moisture, '_login_earthdata', _boom)
    out = nasa_moisture.main(40.0, -105.0, '2024-01-15', '2024-01-16')
    assert out.empty
    assert list(out.columns) == ['Date', 'soil_moisture']


def test_main_still_falls_back_when_huc_not_prefetched(monkeypatch, tmp_path):
    monkeypatch.setenv('OPENFLOW_SMAP_SERIES_DIR', _write_series(tmp_path, []))
    calls = []
    monkeypatch.setattr(nasa_moisture, '_get_huc8_polygon', lambda lat, lon: calls.append(1))
    assert nasa_moisture.main(40.0, -105.0, '2024-01-15', '2024-01-16').empty
    assert calls


def test_failed_download_leaves_no_partial_file(monkeypatch, tmp_path):
    import sys
    nasa_moisture._GRANULE_PATH_CACHE.clear()
    name = 'SMAP_L3_SM_P_E_20240115_R001_001.h5'

    class _EA:
        @staticmethod
        def download(granules, local_path):
            with open(os.path.join(local_path, name), 'wb') as f:
                f.write(b'truncated')
            return [RuntimeError('read timed out')]

    monkeypatch.setitem(sys.modules, 'earthaccess', _EA)
    assert nasa_moisture._download_granule(_FakeGranule(name), str(tmp_path)) is None
    assert os.listdir(tmp_path) == []
    assert name not in nasa_moisture._GRANULE_PATH_CACHE


def test_concurrent_downloads_of_one_granule_run_once(monkeypatch, tmp_path):
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor
    nasa_moisture._GRANULE_PATH_CACHE.clear()
    name = 'SMAP_L3_SM_P_E_20240115_R001_001.h5'
    calls = []

    class _EA:
        @staticmethod
        def download(granules, local_path):
            calls.append(1)
            path = os.path.join(local_path, name)
            with open(path, 'wb') as f:
                f.write(b'a')
                f.flush()
                time.sleep(0.2)
                f.write(b'b')
            return [path]

    monkeypatch.setitem(sys.modules, 'earthaccess', _EA)

    def fetch(_):
        with open(nasa_moisture._download_granule(_FakeGranule(name), str(tmp_path)), 'rb') as f:
            return f.read()

    with ThreadPoolExecutor(4) as ex:
        assert list(ex.map(fetch, range(4))) == [b'ab'] * 4
    assert len(calls) == 1


def test_login_session_gets_default_timeout():
    seen = []

    class _Session:
        def request(self, method, url, **kw):
            seen.append(kw.get('timeout'))

    class _Auth:
        def get_session(self):
            return _Session()

    auth = _Auth()
    nasa_moisture._apply_download_timeout(auth)
    nasa_moisture._apply_download_timeout(auth)
    auth.get_session().request('GET', 'http://x')
    auth.get_session().request('GET', 'http://x', timeout=5)
    assert seen == [nasa_moisture.DOWNLOAD_TIMEOUT, 5]
