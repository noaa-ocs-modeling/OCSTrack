"""Tests for ICESat-2 ATL10 freeboard: binning, the IceSat2Data reader, model
freeboard (SCHISM ice tracers, CICE history) and the collocation, plus the
surface-collocation fixes (zero distance, NaN neighbours, Argo duplicates)."""

import os

import numpy as np
import pytest
import xarray as xr

h5py = pytest.importorskip("h5py")

from ocstrack.Collocation.collocate import Collocate, _nan_weighted_mean
from ocstrack.Collocation.spatial import inverse_distance_weights
from ocstrack.Model.model import CICE, SCHISM
from ocstrack.Model.seaice import total_freeboard, RHO_ICE, RHO_SNOW, RHO_WATER
from ocstrack.Observation.get_icesat2 import (
    _in_box, _latest_revisions, _search_boxes,
    bin_atl10_granule, merge_binned)
from ocstrack.Observation.icesat2 import IceSat2Data

FILL = np.float32(3.4028235e38)
# seconds from the ATLAS SDP epoch (2018-01-01) to 2025-02-10T00:00
DT_20250210 = float((np.datetime64('2025-02-10') - np.datetime64('2018-01-01'))
                    / np.timedelta64(1, 's'))


# ---------------------------------------------------------------------------
# Synthetic ATL10 granule
# ---------------------------------------------------------------------------

def _write_atl10(path, sc_orient=0, n=400, lat0=70.0, lon0=-170.0,
                 fb_left=0.30, fb_right=0.10):
    """Two-beam ATL10-like file: gt1l and gt1r, segments 25 m apart along a
    meridian from (lat0, lon0); every 10th freeboard is the fill value and
    every 20th has quality 5."""
    with h5py.File(path, 'w') as h:
        h['orbit_info/sc_orient'] = np.array([sc_orient], dtype=np.int8)
        h['orbit_info/rgt'] = np.array([854], dtype=np.int16)
        h['orbit_info/cycle_number'] = np.array([26], dtype=np.int8)
        h['ancillary_data/atlas_sdp_gps_epoch'] = np.array([1.1988e9])
        for beam, fb0 in (('gt1l', fb_left), ('gt1r', fb_right)):
            g = h.create_group(f'{beam}/freeboard_segment')
            dist = 7.0e6 + 25.0 * np.arange(n)            # seg_dist_x [m]
            fb = np.full(n, fb0, dtype=np.float32)
            fb[::10] = FILL
            q = np.ones(n, dtype=np.int8)
            q[::20] = 5
            g['beam_fb_height'] = fb
            g['beam_fb_quality_flag'] = q
            g['beam_fb_unc'] = np.full(n, 0.02, dtype=np.float32)
            g['latitude'] = lat0 + dist / 111e3 - dist[0] / 111e3
            g['longitude'] = np.full(n, lon0)
            g['delta_time'] = DT_20250210 + 1800.0 + np.arange(n) * 0.0035
            g['seg_dist_x'] = dist
            hts = g.create_group('heights')
            hts['height_segment_length_seg'] = np.full(n, 20.0, dtype=np.float32)
            # as in real v007 granules: AMSR2 all 0, SSMI in percent
            hts['ice_conc_amsr2'] = np.zeros(n, dtype=np.float32)
            hts['ice_conc_ssmi'] = np.full(n, 95.0, dtype=np.float32)
    return path


@pytest.fixture
def atl10_file(tmp_path):
    return _write_atl10(str(tmp_path / 'ATL10-01_20250210002259_08542601_007_01.h5'))


class TestBox:
    def test_in_box_across_dateline(self):
        lon = np.array([160.0, 179.0, -179.0, -141.0, -130.0, 150.0])
        lat = np.full(lon.size, 65.0)
        inside = _in_box(lon, lat, 157, 220, 48, 77)
        assert inside.tolist() == [True, True, True, True, False, False]

    def test_in_box_latitude(self):
        assert not _in_box(np.array([170.0]), np.array([80.0]), 157, 220, 48, 77)[0]

    def test_search_boxes_split_at_dateline(self):
        assert _search_boxes(157, 220, 48, 77) == [(157.0, 48, 180.0, 77),
                                                   (-180.0, 48, -140.0, 77)]

    def test_search_boxes_no_split(self):
        assert _search_boxes(-170, -150, 60, 76) == [(-170.0, 60, -150.0, 76)]

    def test_latest_revision(self):
        names = ['ATL10-01_20250210_085426_007_01.h5',
                 'ATL10-01_20250210_085426_007_02.h5',
                 'ATL10-01_20250211_086001_007_01.h5']
        assert _latest_revisions(names) == [names[1], names[2]]


def test_skip_aws_region_check(monkeypatch):
    import types
    from ocstrack.Observation.get_icesat2 import _skip_aws_region_check

    class Store:
        def _running_in_us_west_2(self):
            raise AssertionError("the AWS probe must not run")

    fake = types.SimpleNamespace(store=types.SimpleNamespace(Store=Store))
    monkeypatch.delenv('OCSTRACK_EARTHACCESS_AWS_CHECK', raising=False)
    _skip_aws_region_check(fake)
    assert Store()._running_in_us_west_2() is False


class TestBinning:
    def test_bins_and_values(self, atl10_file):
        ds = bin_atl10_granule(atl10_file, 157, 220, 48, 77, bin_m=1000.0,
                               min_segments=5)
        assert ds is not None
        # 400 segments x 25 m = 10 km per beam -> 10 bins of 1 km per beam
        assert ds.sizes['time'] == 20
        left = ds.where(ds.beam == 0, drop=True)
        right = ds.where(ds.beam == 1, drop=True)
        np.testing.assert_allclose(left.freeboard, 0.30, rtol=1e-5)
        np.testing.assert_allclose(right.freeboard, 0.10, rtol=1e-5)
        # fill values (every 10th) and quality 5 (every 20th) are dropped
        assert int(left.n_segments.sum()) == 400 - 40
        np.testing.assert_allclose(left.freeboard_std, 0.0, atol=1e-6)
        np.testing.assert_allclose(left.ice_conc, 0.95, rtol=1e-5)
        # 40 segments 25 m apart per 1 km bin, every 10th dropped: the
        # first kept is the 2nd (25 m) and the last the 40th (975 m)
        np.testing.assert_allclose(left.bin_extent, 950.0)

    def test_strong_beams_follow_orientation(self, tmp_path):
        back = bin_atl10_granule(_write_atl10(str(tmp_path / 'b.h5'), sc_orient=0),
                                 157, 220, 48, 77, bin_m=1000.0)
        fwd = bin_atl10_granule(_write_atl10(str(tmp_path / 'f.h5'), sc_orient=1),
                                157, 220, 48, 77, bin_m=1000.0)
        assert set(back.strong_beam.values[back.beam.values == 0]) == {1}
        assert set(back.strong_beam.values[back.beam.values == 1]) == {0}
        assert set(fwd.strong_beam.values[fwd.beam.values == 0]) == {0}
        assert set(fwd.strong_beam.values[fwd.beam.values == 1]) == {1}

    def test_strong_only(self, atl10_file):
        ds = bin_atl10_granule(atl10_file, 157, 220, 48, 77, bin_m=1000.0,
                               strong_only=True)
        assert set(ds.beam.values) == {0}

    def test_time_from_delta_time(self, atl10_file):
        ds = bin_atl10_granule(atl10_file, 157, 220, 48, 77, bin_m=1000.0)
        t0 = np.datetime64('2025-02-10T00:30:00', 'ns')
        assert abs(ds.time.values[0] - t0) < np.timedelta64(2, 's')

    def test_outside_box_returns_none(self, atl10_file):
        assert bin_atl10_granule(atl10_file, 0, 30, 48, 77) is None

    def test_merge(self, atl10_file, tmp_path):
        binned = tmp_path / 'binned'
        binned.mkdir()
        ds = bin_atl10_granule(atl10_file, 157, 220, 48, 77, bin_m=1000.0)
        ds.to_netcdf(binned / 'a.nc')
        out = merge_binned(str(binned), str(tmp_path / 'merged.nc'))
        obs = IceSat2Data(out)
        assert obs.obs_var == 'freeboard'
        assert obs.freeboard.size == 20
        obs.filter_strong_beams()
        assert obs.freeboard.size == 10


# ---------------------------------------------------------------------------
# Model freeboard
# ---------------------------------------------------------------------------

def _expected_fb(vi, vs, a):
    hi, hs = vi / a, vs / a
    return hi * (1 - RHO_ICE / RHO_WATER) + hs * (1 - RHO_SNOW / RHO_WATER)


class TestFreeboard:
    def test_formula(self):
        fb = total_freeboard(np.array([1.0]), np.array([0.2]), np.array([1.0]))
        np.testing.assert_allclose(fb, _expected_fb(1.0, 0.2, 1.0))

    def test_cell_mean_divided_by_concentration(self):
        full = total_freeboard(np.array([1.0]), np.array([0.2]), np.array([1.0]))
        half = total_freeboard(np.array([0.5]), np.array([0.1]), np.array([0.5]))
        np.testing.assert_allclose(full, half)

    def test_low_concentration_is_nan(self):
        fb = total_freeboard(np.array([0.01]), np.array([0.0]), np.array([0.05]))
        assert np.isnan(fb[0])


def _make_hgrid(path, lon, lat):
    with open(path, 'w') as f:
        f.write('test mesh\n')
        f.write(f'0 {lon.size}\n')
        for i, (x, y) in enumerate(zip(lon, lat)):
            f.write(f'{i + 1} {x} {y} 30.0\n')


@pytest.fixture
def schism_ice_run(tmp_path):
    n = 12
    lon = np.linspace(-171.0, -169.0, n)
    lat = np.linspace(69.5, 70.5, n)
    _make_hgrid(str(tmp_path / 'hgrid.gr3'), lon, lat)
    out = tmp_path / 'outputs'
    out.mkdir()
    times = np.array(['2025-02-09T22', '2025-02-10T02', '2025-02-10T06'],
                     dtype='datetime64[ns]')
    vi = np.full((3, n), 1.2)
    vs = np.full((3, n), 0.15)
    a = np.full((3, n), 0.9)
    ds = xr.Dataset({'iceTracer_1': (('time', 'nSCHISM_hgrid_node'), vi),
                     'iceTracer_2': (('time', 'nSCHISM_hgrid_node'), a),
                     'iceTracer_3': (('time', 'nSCHISM_hgrid_node'), vs)},
                    coords={'time': times})
    ds.to_netcdf(out / 'out2d_1.nc')
    return str(tmp_path)


class TestSchismFreeboard:
    def test_load_freeboard(self, schism_ice_run):
        m = SCHISM(schism_ice_run, {'startswith': 'out2d_', 'var': 'freeboard',
                                    'var_type': '2D'},
                   np.datetime64('2025-02-09'), np.datetime64('2025-02-11'))
        fb = m.load_variable(m.files[0])
        np.testing.assert_allclose(fb.values, _expected_fb(1.2, 0.15, 0.9))

    def test_collocate_with_icesat2(self, schism_ice_run, atl10_file, tmp_path):
        binned = tmp_path / 'binned'
        binned.mkdir()
        bin_atl10_granule(atl10_file, 157, 220, 48, 77,
                          bin_m=1000.0).to_netcdf(binned / 'a.nc')
        obs = IceSat2Data(merge_binned(str(binned), str(tmp_path / 'm.nc')))
        m = SCHISM(schism_ice_run, {'startswith': 'out2d_', 'var': 'freeboard',
                                    'var_type': '2D'},
                   np.datetime64('2025-02-09'), np.datetime64('2025-02-11'))
        out = Collocate(m, obs, n_nearest=3).run()
        assert 'obs_freeboard' in out and 'model_freeboard_weighted' in out
        np.testing.assert_allclose(out['model_freeboard_weighted'],
                                   _expected_fb(1.2, 0.15, 0.9), rtol=1e-6)
        # extra observation variables are carried through
        assert 'obs_n_segments' in out and 'obs_strong_beam' in out


def _write_cice_history(path, day, ny=6, nx=8, land_col=0):
    """Daily-mean CICE history file (noleap calendar, days since 0001-01-01,
    time stamped at the end of the day, with time_bounds)."""
    import cftime
    t_end = cftime.date2num(cftime.DatetimeNoLeap(2025, 2, day + 1),
                            'days since 0001-01-01 00:00:00', 'noleap')
    lon, lat = np.meshgrid(np.linspace(188.0, 192.0, nx),
                           np.linspace(69.0, 71.0, ny))
    hi = np.full((1, ny, nx), 1.2, dtype=np.float32)
    hs = np.full((1, ny, nx), 0.15, dtype=np.float32)
    aice = np.full((1, ny, nx), 0.9, dtype=np.float32)
    tmask = np.ones((ny, nx), dtype=np.float32)
    for f in (hi, hs, aice):
        f[0, :, land_col] = 1e30
    tmask[:, land_col] = 0
    ds = xr.Dataset({
        'hi': (('time', 'nj', 'ni'), hi), 'hs': (('time', 'nj', 'ni'), hs),
        'aice': (('time', 'nj', 'ni'), aice),
        'TLON': (('nj', 'ni'), lon), 'TLAT': (('nj', 'ni'), lat),
        'tmask': (('nj', 'ni'), tmask),
        'time_bounds': (('time', 'd2'), np.array([[t_end - 1.0, t_end]])),
    }, coords={'time': ('time', np.array([t_end]))})
    ds['time'].attrs = {'units': 'days since 0001-01-01 00:00:00',
                        'calendar': 'noleap', 'bounds': 'time_bounds'}
    ds.to_netcdf(path, encoding={'time': {'dtype': 'f8'}})


@pytest.fixture
def cice_run(tmp_path):
    hist = tmp_path / 'history'
    hist.mkdir()
    for day in (9, 10, 11):
        _write_cice_history(str(hist / f'iceh.2025-02-{day:02d}.nc'), day)
    return str(tmp_path)


class TestCICE:
    def test_grid_and_time(self, cice_run):
        m = CICE(cice_run, {'var': 'aice'}, np.datetime64('2025-02-10'),
                 np.datetime64('2025-02-10T23'))
        assert len(m.files) == 1
        assert m.mesh_x.size == 6 * 7                 # land column removed
        assert m.time[0] == np.datetime64('2025-02-10T12:00', 'ns')
        a = m.load_variable(m.files[0])
        assert a.dims == ('time', 'node')
        np.testing.assert_allclose(a.values, 0.9, rtol=1e-6)

    def test_freeboard(self, cice_run):
        m = CICE(cice_run, {'var': 'freeboard'}, np.datetime64('2025-02-09'),
                 np.datetime64('2025-02-12'))
        fb = m.load_variable(m.files[0])
        np.testing.assert_allclose(fb.values, _expected_fb(1.2, 0.15, 0.9),
                                   rtol=1e-5)

    def test_collocate_with_icesat2(self, cice_run, atl10_file, tmp_path):
        binned = tmp_path / 'binned'
        binned.mkdir()
        bin_atl10_granule(atl10_file, 157, 220, 48, 77,
                          bin_m=1000.0).to_netcdf(binned / 'a.nc')
        obs = IceSat2Data(merge_binned(str(binned), str(tmp_path / 'm.nc')))
        m = CICE(cice_run, {'var': 'freeboard'}, np.datetime64('2025-02-09'),
                 np.datetime64('2025-02-12'))
        out = Collocate(m, obs, n_nearest=4).run()
        assert out.sizes['time'] == obs.freeboard.size
        np.testing.assert_allclose(out['model_freeboard_weighted'],
                                   _expected_fb(1.2, 0.15, 0.9), rtol=1e-5)


# ---------------------------------------------------------------------------
# Surface-collocation fixes
# ---------------------------------------------------------------------------

class TestFixes:
    def test_zero_distance_only_affects_its_row(self):
        d = np.array([[10.0, 0.0, 30.0], [10.0, 20.0, 40.0]])
        w = inverse_distance_weights(d)
        np.testing.assert_allclose(w[0], [0, 1, 0])
        inv = 1 / d[1]
        np.testing.assert_allclose(w[1], inv / inv.sum())

    def test_nan_weighted_mean_renormalises(self):
        v = np.array([[1.0, np.nan, 3.0], [np.nan, np.nan, np.nan]])
        w = np.array([[0.5, 0.25, 0.25], [0.2, 0.3, 0.5]])
        out = _nan_weighted_mean(v, w)
        np.testing.assert_allclose(out[0], (0.5 * 1 + 0.25 * 3) / 0.75)
        assert np.isnan(out[1])

    def test_dry_neighbour_does_not_blank_the_point(self, schism_ice_run,
                                                    atl10_file, tmp_path):
        # one dry node in the model: the collocated value must stay finite
        f = os.path.join(schism_ice_run, 'outputs', 'out2d_1.nc')
        with xr.open_dataset(f) as ds:
            ds = ds.load()
        ds['iceTracer_1'][:, 5] = np.nan
        ds.to_netcdf(f)
        binned = tmp_path / 'binned'
        binned.mkdir()
        bin_atl10_granule(atl10_file, 157, 220, 48, 77,
                          bin_m=1000.0).to_netcdf(binned / 'a.nc')
        obs = IceSat2Data(merge_binned(str(binned), str(tmp_path / 'm.nc')))
        m = SCHISM(schism_ice_run, {'startswith': 'out2d_', 'var': 'freeboard',
                                    'var_type': '2D'},
                   np.datetime64('2025-02-09'), np.datetime64('2025-02-11'))
        out = Collocate(m, obs, n_nearest=12).run()
        assert np.all(np.isfinite(out['model_freeboard_weighted']))

    def test_argo_same_time_different_floats_kept(self, tmp_path):
        from ocstrack.Observation.argofloat import ArgoData
        t = np.array(['2025-02-10T00', '2025-02-10T00'], dtype='datetime64[ns]')
        ds = xr.Dataset({
            'PRES': (('N_PROF', 'N_LEVELS'), np.ones((2, 3))),
            'TEMP': (('N_PROF', 'N_LEVELS'), np.ones((2, 3))),
            'PSAL': (('N_PROF', 'N_LEVELS'), np.ones((2, 3))),
            'JULD': ('N_PROF', t),
            'LATITUDE': ('N_PROF', [50.0, 52.0]),
            'LONGITUDE': ('N_PROF', [-160.0, -150.0]),
        })
        ds.to_netcdf(tmp_path / 'a.nc')
        ds.isel(N_PROF=[0]).to_netcdf(tmp_path / 'b.nc')   # a true duplicate
        argo = ArgoData(str(tmp_path))
        assert argo.ds.sizes['JULD'] == 2
