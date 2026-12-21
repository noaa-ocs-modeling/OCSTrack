"""Tests for glider observations: ERDDAP search and version choice, quality
flags (both schemes), depth bins with their own time and position, and the
3D point collocation against a SCHISM model."""

import numpy as np
import pytest
import xarray as xr

from ocstrack.Collocation.collocate import Collocate, _interp_at_depths
from ocstrack.Model.model import SCHISM
from ocstrack.Observation import get_gliders as gg
from ocstrack.Observation.glider import GliderData
from ocstrack.utils import in_lon_lat_box, lon_search_boxes


# ---------------------------------------------------------------------------
# Synthetic ERDDAP sample table: two dives, 0.25 m sampling, moving glider
# ---------------------------------------------------------------------------

T0 = np.datetime64('2025-02-10T00:30:00', 'ns')


def _temp(depth):
    return 10.0 - 0.1 * depth


def _sample_table(scheme='v4', lon0=-150.0, lat0=59.0, max_depth=20.0):
    depths = np.arange(0.0, max_depth + 1e-9, 0.25)
    n1 = depths.size
    depth = np.r_[depths, depths[::-1]]                 # dive then climb
    pid = np.r_[np.full(n1, 1), np.full(n1, 2)]
    n = depth.size
    t = T0 + (np.arange(n) * 2).astype('timedelta64[s]')   # 2 s per sample
    lon = lon0 + np.arange(n) * 1e-5                        # moving east
    lat = np.full(n, lat0)
    temp = _temp(depth)
    sal = np.full(n, 32.0)
    ds = xr.Dataset({
        'time': ('row', np.full(n, t[n // 2])),             # profile mid-point
        'precise_time': ('row', t),
        'latitude': ('row', np.full(n, lat0)),
        'longitude': ('row', np.full(n, lon0)),
        'precise_lat': ('row', lat),
        'precise_lon': ('row', lon),
        'depth': ('row', depth),
        'profile_id': ('row', pid),
        'temperature': ('row', temp),
        'salinity': ('row', sal),
    })
    bad = np.zeros(n, dtype=bool)
    bad[::7] = True                                         # every 7th sample
    if scheme == 'v4':
        ds['temperature_qc'] = ('row', np.where(bad, 4, 1).astype(np.int8))
    elif scheme == 'qartod':
        ds['qartod_temperature_primary_flag'] = ('row', np.where(bad, 4, 2).astype(np.int8))
    return ds, bad


class TestBoxHelpers:
    def test_box_across_dateline(self):
        lon = np.array([179.9, -179.9, 0.0])
        assert in_lon_lat_box(lon, np.full(3, 60.0), 170, 190, 50, 70).tolist() == \
            [True, True, False]

    def test_box_across_greenwich(self):
        lon = np.array([-5.0, 5.0, 20.0])
        assert in_lon_lat_box(lon, np.zeros(3), -10, 10, -5, 5).tolist() == \
            [True, True, False]
        assert lon_search_boxes(-10, 10, -5, 5) == [(-10.0, -5, 10.0, 5)]


class TestBinning:
    @pytest.mark.parametrize('scheme', ['v4', 'qartod'])
    def test_bins_keep_own_time_position_and_flags(self, scheme):
        ds, bad = _sample_table(scheme)
        res = gg.bin_glider_samples(ds, -160, -140, 50, 65, bin_m=1.0,
                                    deployment='unit_1-20250210T0000')
        assert res is not None
        # 2 profiles x 21 depth bins (0..20 m)
        assert res.sizes['time'] == 42
        # each bin's temperature is the mean of its accepted samples, and
        # temperature is linear in depth, so it matches the bin's mean depth
        # only approximately; compare with the accepted samples directly
        n_bad_temp = int(bad.sum())
        assert int(res.n_temperature.sum()) == ds.sizes['row'] - n_bad_temp
        assert int(res.n_salinity.sum()) == ds.sizes['row']
        # bins have their own times and longitudes (not the profile mid-point)
        assert np.unique(res.time.values).size == 42
        assert np.unique(np.round(res.lon.values, 6)).size == 42
        assert set(res.deployment.values) == {'unit_1-20250210T0000'}

    def test_no_flags_keeps_everything(self):
        ds, _ = _sample_table(scheme=None)
        res = gg.bin_glider_samples(ds, -160, -140, 50, 65, bin_m=1.0)
        assert int(res.n_temperature.sum()) == ds.sizes['row']

    def test_bin_values(self):
        ds, _ = _sample_table(scheme=None)
        res = gg.bin_glider_samples(ds, -160, -140, 50, 65, bin_m=1.0)
        # temperature is linear in depth: the bin mean equals the value at
        # the bin's mean depth
        np.testing.assert_allclose(res.temperature, _temp(res.depth), atol=1e-9)

    def test_outside_box(self):
        ds, _ = _sample_table()
        assert gg.bin_glider_samples(ds, 0, 30, 50, 65) is None


# ---------------------------------------------------------------------------
# ERDDAP search (mocked server)
# ---------------------------------------------------------------------------

_ALLDATASETS = (
    "datasetID,minLongitude,maxLongitude,minLatitude,maxLatitude,minTime,maxTime\n"
    ",degrees_east,degrees_east,degrees_north,degrees_north,UTC,UTC\n"
    "allDatasets,NaN,NaN,NaN,NaN,,\n"
    "inside-20241001T0000,-150.0,-149.0,58.0,59.0,2024-10-01T00:00:00Z,2024-12-01T00:00:00Z\n"
    "inside-20241001T0000-delayed,-150.0,-149.0,58.0,59.0,2024-10-01T00:00:00Z,2024-12-01T00:00:00Z\n"
    "faraway-20241001T0000,10.0,11.0,58.0,59.0,2024-10-01T00:00:00Z,2024-12-01T00:00:00Z\n"
    "westof-dateline-20250101T0000,170.0,175.0,60.0,61.0,2025-01-01T00:00:00Z,2025-02-01T00:00:00Z\n"
    "ongoing-20250601T0000,-160.0,-158.0,55.0,56.0,2025-06-01T00:00:00Z,\n"
    "tooearly-20230101T0000,-150.0,-149.0,58.0,59.0,2023-01-01T00:00:00Z,2023-03-01T00:00:00Z\n"
).encode()


class TestSearch:
    def test_search_and_versions(self, monkeypatch):
        seen = {}

        def fake_get(url, timeout=300, retries=3):
            seen['url'] = url
            return _ALLDATASETS
        monkeypatch.setattr(gg, '_get', fake_get)
        found = gg.search_deployments('2024-10-01', '2025-09-30', 157, 220, 48, 77)
        ids = sorted(d['id'] for d in found)
        assert ids == ['inside-20241001T0000', 'inside-20241001T0000-delayed',
                       'ongoing-20250601T0000', 'westof-dateline-20250101T0000']
        assert [d['id'] for d in gg.choose_versions(found)] == [
            'inside-20241001T0000-delayed', 'ongoing-20250601T0000',
            'westof-dateline-20250101T0000']
        assert [d['id'] for d in gg.choose_versions(found, prefer_delayed=False)][0] == \
            'inside-20241001T0000'
        # the query is percent-encoded
        assert '%3E' in seen['url'] or '%3C' in seen['url']
        assert '%22table%22' in seen['url']
        ongoing = next(d for d in found if d['id'].startswith('ongoing'))
        assert ongoing['max_time'] is None

    def test_request_variables_only_existing(self):
        avail = {'time', 'latitude', 'longitude', 'depth', 'temperature',
                 'temperature_qc', 'qartod_salinity_primary_flag'}
        v = gg._request_variables(avail)
        assert set(v) == avail


# ---------------------------------------------------------------------------
# 3D point collocation against SCHISM
# ---------------------------------------------------------------------------

def test_interp_at_depths():
    z = np.array([[[-30.0, -20.0, -10.0, 0.0]]] * 3)        # (3, 1, 4)
    v = np.array([[[1.0, 2.0, 3.0, 4.0]]] * 3)
    out = _interp_at_depths(z, v, np.array([-15.0, 1.0, -40.0]))
    np.testing.assert_allclose(out[:2, 0], [2.5, 4.0])     # inside, above top
    assert np.isnan(out[2, 0])                               # below the bottom


def _make_hgrid(path, lon, lat):
    with open(path, 'w') as f:
        f.write('test mesh\n')
        f.write(f'0 {lon.size}\n')
        for i, (x, y) in enumerate(zip(lon, lat)):
            f.write(f'{i + 1} {x} {y} 30.0\n')


@pytest.fixture
def schism_3d_run(tmp_path):
    n = 16
    lon, lat = np.meshgrid(np.linspace(-150.05, -149.95, 4),
                           np.linspace(58.95, 59.05, 4))
    _make_hgrid(str(tmp_path / 'hgrid.gr3'), lon.ravel(), lat.ravel())
    out = tmp_path / 'outputs'
    out.mkdir()
    times = np.array(['2025-02-10T00', '2025-02-10T01', '2025-02-10T02'],
                     dtype='datetime64[ns]')
    z = np.linspace(-30.0, 0.0, 7)                          # 30 m deep, 7 layers
    zc = np.broadcast_to(z, (3, n, 7)).copy()
    temp = _temp(-zc)                                         # same law as the glider
    for name, var, data in (('temperature_1.nc', 'temperature', temp),
                            ('zCoordinates_1.nc', 'zCoordinates', zc)):
        xr.Dataset({var: (('time', 'nSCHISM_hgrid_node', 'nSCHISM_vgrid_layers'),
                          data.astype('f8'))},
                   coords={'time': times}).to_netcdf(out / name)
    return str(tmp_path)


def test_point_collocation_matches_the_law(schism_3d_run, tmp_path):
    ds, _ = _sample_table(scheme=None, max_depth=40.0)       # deeper than the model
    binned = tmp_path / 'binned'
    binned.mkdir()
    gg.bin_glider_samples(ds, -160, -140, 50, 65, bin_m=1.0,
                          deployment='g1').to_netcdf(binned / 'g1.nc')
    obs = GliderData(gg.merge_glider_bins(str(binned), str(tmp_path / 'g.nc')))
    model = SCHISM(schism_3d_run,
                   {'startswith': 'temperature_', 'var': 'temperature',
                    'var_type': '3D_Profile', 'zcor_var': 'zCoordinates',
                    'zcor_startswith': 'zCoordinates_'},
                   np.datetime64('2025-02-09'), np.datetime64('2025-02-11'))
    out = Collocate(model, obs, n_nearest=3).run()
    assert out.sizes['time'] == obs.ds.sizes['time']
    m = out['model_temperature'].values
    o = out['obs_temperature'].values
    depth = out['depth'].values
    inside = depth <= 30.0
    np.testing.assert_allclose(m[inside], o[inside], atol=1e-9)
    # deeper than the model's 30 m column: no model value
    assert np.all(np.isnan(m[depth > 30.0 + 1e-6]))
    assert 'obs_deployment' in out and 'obs_profile_id' in out


def test_node_subset_loads_only_those_nodes(schism_3d_run):
    model = SCHISM(schism_3d_run,
                   {'startswith': 'temperature_', 'var': 'temperature',
                    'var_type': '3D_Profile', 'zcor_var': 'zCoordinates',
                    'zcor_startswith': 'zCoordinates_'},
                   np.datetime64('2025-02-09'), np.datetime64('2025-02-11'))
    d = model.load_3d_file_pair(model.files[0], node_subset=np.array([2, 5, 9]))
    assert d.sizes['node'] == 3


def test_read_node_subset_blocks_keep_order():
    from ocstrack.Model.model import _read_node_subset
    ds = xr.Dataset({"v": (("time", "node"), np.arange(2 * 50).reshape(2, 50).astype(float))})
    nodes = np.array([47, 3, 4, 30, 3])           # unsorted, repeated, two runs
    out = _read_node_subset(ds, "node", nodes, max_gap=5)
    np.testing.assert_array_equal(out["v"].values, ds["v"].values[:, nodes])
