"""Argo profile collocation loads only the profiles' nodes when the model
class supports node_subset; the results must equal the whole-file load."""

import numpy as np
import pytest
import xarray as xr

from ocstrack.Collocation.collocate import Collocate
from ocstrack.Model.model import SCHISM
from ocstrack.Observation.argofloat import ArgoData


def _make_hgrid(path, lon, lat):
    with open(path, 'w') as f:
        f.write('test mesh\n')
        f.write(f'0 {lon.size}\n')
        for i, (x, y) in enumerate(zip(lon, lat)):
            f.write(f'{i + 1} {x} {y} 100.0\n')


@pytest.fixture
def run_and_argo(tmp_path):
    # 400-node mesh; a field that differs from node to node, so picking the
    # wrong node would change the answer
    lon, lat = np.meshgrid(np.linspace(-150.0, -140.0, 20), np.linspace(50.0, 55.0, 20))
    lon, lat = lon.ravel(), lat.ravel()
    n = lon.size
    _make_hgrid(str(tmp_path / 'hgrid.gr3'), lon, lat)
    out = tmp_path / 'outputs'
    out.mkdir()
    times = np.array(['2025-02-10T00', '2025-02-10T06', '2025-02-10T12'],
                     dtype='datetime64[ns]')
    z = np.linspace(-100.0, 0.0, 11)
    zc = np.broadcast_to(z, (3, n, 11)).copy()
    temp = 4.0 + 0.02 * zc + 0.01 * np.arange(n)[None, :, None] \
        + 0.1 * np.arange(3)[:, None, None]
    for name, var, data in (('temperature_1.nc', 'temperature', temp),
                            ('zCoordinates_1.nc', 'zCoordinates', zc)):
        xr.Dataset({var: (('time', 'nSCHISM_hgrid_node', 'nSCHISM_vgrid_layers'),
                          data.astype('f8'))},
                   coords={'time': times}).to_netcdf(out / name)

    adir = tmp_path / 'argo'
    adir.mkdir()
    pres = np.tile(np.linspace(5.0, 90.0, 18), (4, 1))
    ds = xr.Dataset({
        'PRES': (('N_PROF', 'N_LEVELS'), pres),
        'TEMP': (('N_PROF', 'N_LEVELS'), np.full_like(pres, 5.0)),
        'PSAL': (('N_PROF', 'N_LEVELS'), np.full_like(pres, 33.0)),
        'JULD': ('N_PROF', np.array(['2025-02-10T01', '2025-02-10T05',
                                     '2025-02-10T07', '2025-02-10T11'],
                                    dtype='datetime64[ns]')),
        'LATITUDE': ('N_PROF', [50.7, 52.3, 53.9, 54.6]),
        'LONGITUDE': ('N_PROF', [-149.1, -146.4, -143.2, -140.9]),
    })
    ds.to_netcdf(adir / 'argo.nc')
    return str(tmp_path), str(adir)


def _model(rundir):
    return SCHISM(rundir, {'startswith': 'temperature_', 'var': 'temperature',
                           'var_type': '3D_Profile', 'zcor_var': 'zCoordinates',
                           'zcor_startswith': 'zCoordinates_'},
                  np.datetime64('2025-02-09'), np.datetime64('2025-02-11'))


@pytest.mark.parametrize('temporal_interp', [False, True])
def test_subset_equals_full_load(run_and_argo, temporal_interp):
    rundir, adir = run_and_argo
    subset = Collocate(_model(rundir), ArgoData(adir), n_nearest=4,
                       temporal_interp=temporal_interp).run()

    full_model = _model(rundir)
    original = full_model.load_3d_file_pair
    # a loader without node_subset: Collocate must load the whole file
    full_model.load_3d_file_pair = lambda path: original(path)
    full = Collocate(full_model, ArgoData(adir), n_nearest=4,
                     temporal_interp=temporal_interp).run()

    assert subset.sizes['time'] == full.sizes['time'] == 4
    np.testing.assert_array_equal(subset['node_idx'].values, full['node_idx'].values)
    np.testing.assert_allclose(subset['model_temperature'].values,
                               full['model_temperature'].values, equal_nan=True)
    assert np.isfinite(subset['model_temperature'].values).any()
