"""Download ocean glider temperature and salinity from an ERDDAP glider
server (default: the U.S. IOOS Glider DAC, https://gliders.ioos.us/erddap)
and reduce them to depth bins that keep their own time and position.

A glider samples along a sawtooth path: every sample has its own time,
position and depth. The DAC groups the samples into profiles (one dive or
climb, ``profile_id``) with a mid-point time and position, but a deep dive
can span hours and kilometres. Here each profile is divided into depth bins
(``bin_m``, default 1 m) and every bin keeps the mean time, latitude,
longitude and depth of its own samples (``precise_time/lat/lon`` when the
dataset has them), so the bins can be collocated as points in 3D.

Server layout: one ERDDAP tabledap dataset per deployment
(``glider-YYYYMMDDTHHMM``), often with a ``-delayed`` (delayed-mode,
reprocessed) twin of the real-time one; ``allDatasets`` gives every
deployment's extent for the search. Quality flags come in two schemes,
both handled: ``<var>_qc`` (IOOS glider NetCDF v4: 1 good, 2 probably good,
3/4 bad, 9 missing) and ``qartod_<var>_primary_flag`` (v3: 1 pass,
2 not evaluated, 3 suspect, 4 fail, 9 missing).

Example
-------
>>> from ocstrack.Observation.get_gliders import get_gliders
>>> path = get_gliders("2024-10-01", "2025-09-30", "./gliders",
...                    lon_min=157, lon_max=220, lat_min=48, lat_max=77)
"""

import csv
import io
import logging
import os
import time as _time
from typing import Dict, List, Optional, Sequence
from urllib.parse import quote

import numpy as np
import requests
import xarray as xr

from ocstrack.utils import in_lon_lat_box, lon_search_boxes

_logger = logging.getLogger(__name__)

IOOS_GLIDER_ERDDAP = 'https://gliders.ioos.us/erddap'
OBS_VARS = ('temperature', 'salinity')
_CORE = ('time', 'latitude', 'longitude', 'depth', 'pressure', 'profile_id',
         'precise_time', 'precise_lat', 'precise_lon')


# ---------------------------------------------------------------------------
# ERDDAP access
# ---------------------------------------------------------------------------

def _erddap_query(query: str) -> str:
    """Percent-encode an ERDDAP constraint string ('>' '<' '"' and spaces),
    keeping the characters ERDDAP needs literally."""
    return quote(query, safe='=&,:.-_()')


def _get(url: str, timeout: float = 300, retries: int = 3) -> Optional[bytes]:
    """GET with retries; None for ERDDAP's 'no matching results' (404)."""
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=timeout)
        except requests.RequestException as exc:
            if attempt == retries:
                raise
            _logger.warning("GET failed (%s), retry %d/%d", exc, attempt, retries)
            _time.sleep(5 * attempt)
            continue
        if r.status_code == 404 or (r.status_code == 500 and
                                    b'no matching results' in r.content.lower()):
            return None
        if r.status_code >= 500 and attempt < retries:
            _time.sleep(5 * attempt)
            continue
        r.raise_for_status()
        return r.content
    return None


def _csv_rows(content: bytes) -> List[Dict[str, str]]:
    """ERDDAP .csv: header row, units row, then data."""
    rows = list(csv.reader(io.StringIO(content.decode('utf-8'))))
    if len(rows) < 2:
        return []
    head = rows[0]
    return [dict(zip(head, r)) for r in rows[2:] if r]


def _to_float(s: str) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def _to_time(s: str) -> Optional[np.datetime64]:
    if not s or s.lower() == 'nan':
        return None
    try:
        return np.datetime64(s.replace('Z', ''), 's')
    except ValueError:
        return None


def search_deployments(start_date: str, end_date: str,
                       lon_min: float, lon_max: float,
                       lat_min: float, lat_max: float,
                       server: str = IOOS_GLIDER_ERDDAP) -> List[dict]:
    """Deployments whose extent overlaps the box and period.

    Uses the server's allDatasets table (extents only: a deployment found
    here may still have no sample inside the box). A dataset with a start
    and no end time is a near-real-time one still running.
    """
    end_t = f"{end_date}T23:59:59Z"
    query = (f"datasetID,minLongitude,maxLongitude,minLatitude,maxLatitude,"
             f"minTime,maxTime&dataStructure=\"table\"&minTime<={end_t}"
             f"&maxLatitude>={lat_min}&minLatitude<={lat_max}")
    content = _get(f"{server}/tabledap/allDatasets.csv?{_erddap_query(query)}")
    if content is None:
        return []
    t0, t1 = np.datetime64(start_date, 's'), np.datetime64(end_t[:-1], 's')
    boxes = lon_search_boxes(lon_min, lon_max, lat_min, lat_max)
    found = []
    for r in _csv_rows(content):
        dsid = r.get('datasetID', '')
        if not dsid or dsid == 'allDatasets':
            continue
        a, b = _to_float(r.get('minLongitude')), _to_float(r.get('maxLongitude'))
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        a, b = ((a + 180) % 360) - 180, ((b + 180) % 360) - 180
        if not any(a <= east and b >= west for west, _, east, _ in boxes):
            continue
        tmin, tmax = _to_time(r.get('minTime')), _to_time(r.get('maxTime'))
        if tmin is None or tmin > t1 or (tmax is not None and tmax < t0):
            continue
        found.append({'id': dsid, 'min_time': tmin, 'max_time': tmax,
                      'lon': (a, b), 'lat': (_to_float(r.get('minLatitude')),
                                             _to_float(r.get('maxLatitude')))})
    return found


def choose_versions(deployments: List[dict], prefer_delayed: bool = True) -> List[dict]:
    """One dataset per deployment: the '-delayed' twin when it exists and
    prefer_delayed, else the real-time one."""
    by_base = {}
    for d in deployments:
        base = d['id'][:-len('-delayed')] if d['id'].endswith('-delayed') else d['id']
        by_base.setdefault(base, {})['delayed' if d['id'].endswith('-delayed')
                                     else 'rt'] = d
    out = []
    for base in sorted(by_base):
        v = by_base[base]
        first, second = ('delayed', 'rt') if prefer_delayed else ('rt', 'delayed')
        out.append(v.get(first) or v.get(second))
    return out


def dataset_variables(dsid: str, server: str = IOOS_GLIDER_ERDDAP) -> set:
    """Variable names of an ERDDAP dataset (its info table)."""
    content = _get(f"{server}/info/{dsid}/index.csv")
    if content is None:
        return set()
    return {r.get('Variable Name') for r in _csv_rows(content)
            if r.get('Row Type') == 'variable'}


def _request_variables(available: set) -> List[str]:
    want = list(_CORE) + list(OBS_VARS)
    for v in OBS_VARS + ('depth', 'pressure', 'time', 'latitude', 'longitude',
                         'precise_time', 'precise_lat', 'precise_lon'):
        want += [f'{v}_qc', f'qartod_{v}_primary_flag']
    want.append('qartod_location_test_flag')
    return [v for v in want if v in available]


def download_deployment(dsid: str, start: np.datetime64, end: np.datetime64,
                        lat_min: float, lat_max: float, out_path: str,
                        server: str = IOOS_GLIDER_ERDDAP,
                        variables: Optional[Sequence[str]] = None) -> bool:
    """One deployment's samples in [start, end) and the latitude band as an
    ERDDAP .nc table; False when the request matches nothing."""
    if variables is None:
        variables = _request_variables(dataset_variables(dsid, server))
    if not any(v in variables for v in OBS_VARS):
        _logger.info("%s has neither temperature nor salinity.", dsid)
        return False
    query = (",".join(variables)
             + f"&time>={np.datetime_as_string(start, 's')}Z"
             + f"&time<{np.datetime_as_string(end, 's')}Z"
             + f"&latitude>={lat_min}&latitude<={lat_max}")
    content = _get(f"{server}/tabledap/{dsid}.nc?{_erddap_query(query)}")
    if not content:
        return False
    with open(out_path + '.tmp', 'wb') as f:
        f.write(content)
    os.replace(out_path + '.tmp', out_path)
    return True


# ---------------------------------------------------------------------------
# Quality control and depth bins
# ---------------------------------------------------------------------------

def _values(ds: xr.Dataset, name: str) -> Optional[np.ndarray]:
    return np.asarray(ds[name].values) if name in ds else None


def _times(ds: xr.Dataset, name: str) -> Optional[np.ndarray]:
    """Seconds since 1970 (float, NaN when missing)."""
    v = _values(ds, name)
    if v is None:
        return None
    if np.issubdtype(v.dtype, np.datetime64):
        out = v.astype('datetime64[ns]').astype('int64') / 1e9
        out[np.isnat(v)] = np.nan
        return out
    return np.asarray(v, dtype=float)


def _flag_ok(ds: xr.Dataset, var: str, n: int, qc_good: Sequence[int],
             qartod_good: Sequence[int]) -> np.ndarray:
    """Samples (n of them) whose flags (either scheme, when present) are
    acceptable."""
    ok = np.ones(n, dtype=bool)
    for name, good in ((f'{var}_qc', qc_good),
                       (f'qartod_{var}_primary_flag', qartod_good)):
        f = _values(ds, name)
        if f is not None:
            f = np.asarray(f, dtype=float)
            # a missing flag (NaN) means the test was not run: keep
            ok &= np.isnan(f) | np.isin(f, list(good))
    return ok


def bin_glider_samples(ds: xr.Dataset, lon_min: float, lon_max: float,
                       lat_min: float, lat_max: float, bin_m: float = 1.0,
                       qc_good: Sequence[int] = (1, 2),
                       qartod_good: Sequence[int] = (1, 2),
                       deployment: str = '') -> Optional[xr.Dataset]:
    """Depth bins of one glider sample table (an ERDDAP .nc table).

    Samples are kept when their position is in the box, their depth is
    valid and the variable's flags (<var>_qc in qc_good, qartod primary
    flag in qartod_good, when present) accept them; position and depth
    flags are applied to all variables. Each profile (profile_id; one hour
    of samples when the dataset has none) is cut into bins of bin_m metres;
    each bin gets the mean time, latitude, longitude (dateline-safe) and
    depth of its samples and the mean temperature and salinity of the
    samples accepted for each.

    Returns None when no bin is left.
    """
    t = _times(ds, 'precise_time')
    t_mid = _times(ds, 'time')
    if t is None:
        t = t_mid
    elif t_mid is not None:
        t = np.where(np.isfinite(t), t, t_mid)
    lat = _values(ds, 'precise_lat')
    lon = _values(ds, 'precise_lon')
    if lat is None or lon is None:
        lat, lon = _values(ds, 'latitude'), _values(ds, 'longitude')
    else:
        lat = np.where(np.isfinite(lat), lat, _values(ds, 'latitude'))
        lon = np.where(np.isfinite(lon), lon, _values(ds, 'longitude'))
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    depth = _values(ds, 'depth')
    if depth is None and 'pressure' in ds:
        # without gsw: ~1.0197 m per dbar, the approximation OCSTrack uses for Argo
        depth = np.asarray(ds['pressure'].values, dtype=float) * 1.0197
    if t is None or depth is None:
        return None
    depth = np.asarray(depth, dtype=float)

    base = (np.isfinite(t) & np.isfinite(lat) & np.isfinite(lon)
            & np.isfinite(depth) & (depth >= 0)
            & in_lon_lat_box(lon, lat, lon_min, lon_max, lat_min, lat_max))
    for v in ('depth', 'pressure', 'time', 'latitude', 'longitude',
              'precise_time', 'precise_lat', 'precise_lon'):
        base &= _flag_ok(ds, v, t.size, qc_good, qartod_good)
    if 'qartod_location_test_flag' in ds:
        f = np.asarray(ds['qartod_location_test_flag'].values, dtype=float)
        base &= np.isnan(f) | np.isin(f, list(qartod_good))

    good = {}
    for v in OBS_VARS:
        x = _values(ds, v)
        if x is None:
            continue
        x = np.asarray(x, dtype=float)
        good[v] = (x, base & np.isfinite(x)
                   & _flag_ok(ds, v, t.size, qc_good, qartod_good))
    if not good:
        return None
    keep = np.zeros(t.size, dtype=bool)
    for _, ok in good.values():
        keep |= ok
    if not keep.any():
        return None

    pid = _values(ds, 'profile_id')
    if pid is not None:
        pid = np.asarray(pid, dtype=float)
        pid = np.where(np.isfinite(pid) & (pid >= 0), pid, np.floor(t / 3600.0) + 1e9)
    else:
        pid = np.floor(t / 3600.0)
    dbin = np.floor(depth / bin_m)
    idx = np.flatnonzero(keep)
    keys = np.rec.fromarrays([pid[idx], dbin[idx]])
    _, inv = np.unique(keys, return_inverse=True)
    nb = int(inv.max()) + 1

    def mean(v, rows):
        """mean per bin of v over the rows (a mask over idx)"""
        w = rows.astype(float)
        s = np.bincount(inv, weights=np.where(rows, v, 0.0), minlength=nb)
        c = np.bincount(inv, weights=w, minlength=nb)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(c > 0, s / c, np.nan), c.astype(int)

    all_rows = np.ones(idx.size, dtype=bool)
    out = {}
    out['time_s'], _ = mean(t[idx], all_rows)
    out['lat'], _ = mean(lat[idx], all_rows)
    ang = np.deg2rad(lon[idx])
    s, _ = mean(np.sin(ang), all_rows)
    c, _ = mean(np.cos(ang), all_rows)
    out['lon'] = np.rad2deg(np.arctan2(s, c))
    out['depth'], _ = mean(depth[idx], all_rows)
    for v, (x, ok) in good.items():
        out[v], out[f'n_{v}'] = mean(np.where(ok[idx], x[idx], 0.0), ok[idx])
    p_bin, _ = mean(pid[idx], all_rows)
    out['profile_id'] = np.round(p_bin).astype(np.int64)

    order = np.argsort(out['time_s'])
    tt = (np.asarray(out.pop('time_s'))[order] * 1e9).astype('int64').astype('datetime64[ns]')
    data = {k: ('time', np.asarray(v)[order]) for k, v in out.items()}
    data['deployment'] = ('time', np.array([deployment] * nb, dtype=object))
    res = xr.Dataset(data, coords={'time': tt})
    res['depth'].attrs = {'units': 'm', 'positive': 'down',
                          'long_name': 'mean depth of the bin\'s samples'}
    for v in good:
        res[v].attrs = {'long_name': f'mean {v} of the bin\'s accepted samples'}
        res[f'n_{v}'].attrs = {'long_name': f'number of accepted {v} samples'}
    res.attrs = {'source': deployment, 'bin_m': float(bin_m),
                 'qc_good': ','.join(map(str, qc_good)),
                 'qartod_good': ','.join(map(str, qartod_good))}
    return res


# ---------------------------------------------------------------------------
# Download loop
# ---------------------------------------------------------------------------

def _month_chunks(t0: np.datetime64, t1: np.datetime64):
    """[start, end) month pieces covering [t0, t1)."""
    m = t0.astype('datetime64[M]')
    while m.astype('datetime64[s]') < t1:
        a = max(m.astype('datetime64[s]'), t0)
        b = min((m + 1).astype('datetime64[s]'), t1)
        yield str(m), a, b
        m = m + 1


def merge_glider_bins(binned_dir: str, out_path: str,
                      start_date: Optional[str] = None,
                      end_date: Optional[str] = None) -> Optional[str]:
    """Concatenate the binned files of a folder in time order."""
    files = sorted(f for f in os.listdir(binned_dir) if f.endswith('.nc'))
    parts = []
    for f in files:
        with xr.open_dataset(os.path.join(binned_dir, f)) as ds:
            parts.append(ds.load())
    if not parts:
        _logger.warning("No binned glider files in %s.", binned_dir)
        return None
    ds = xr.concat(parts, dim='time', combine_attrs='drop_conflicts').sortby('time')
    if start_date or end_date:
        ds = ds.sel(time=slice(np.datetime64(start_date) if start_date else None,
                               np.datetime64(end_date) if end_date else None))
    ds.attrs.pop('source', None)
    ds.attrs['n_files'] = len(parts)
    ds.to_netcdf(out_path)
    return out_path


def get_gliders(start_date: str, end_date: str, output_dir: str,
                lon_min: float, lon_max: float, lat_min: float, lat_max: float,
                bin_m: float = 1.0, prefer_delayed: bool = True,
                qc_good: Sequence[int] = (1, 2),
                qartod_good: Sequence[int] = (1, 2),
                server: str = IOOS_GLIDER_ERDDAP,
                keep_raw: bool = False) -> Optional[str]:
    """Search, download and bin the glider deployments in a box and period.

    Each deployment is fetched month by month (resume-safe: the bins of a
    month go to output_dir/binned/<dataset>_<YYYY-MM>.nc, or an empty
    marker .empty when nothing is left, and finished months are skipped),
    then all bins are merged into output_dir/gliders_<start>_<end>.nc.

    Parameters
    ----------
    start_date, end_date : str
        'YYYY-MM-DD', end inclusive.
    lon_min, lon_max, lat_min, lat_max : float
        Box; longitudes in either convention, may cross the dateline.
    bin_m : float
        Depth bin of each profile (m).
    prefer_delayed : bool
        Use a deployment's '-delayed' dataset when it exists.
    qc_good, qartod_good : sequence of int
        Accepted <var>_qc and qartod primary flag values.
    server : str
        ERDDAP base URL.
    keep_raw : bool
        Keep the downloaded sample tables in output_dir/raw.

    Returns
    -------
    str or None
        Path of the merged file, None when no bin was found.
    """
    binned = os.path.join(output_dir, 'binned')
    raw = os.path.join(output_dir, 'raw')
    os.makedirs(binned, exist_ok=True)
    os.makedirs(raw, exist_ok=True)
    print(f"Gliders: searching {server} for {start_date} to {end_date} ...",
          flush=True)
    deps = choose_versions(search_deployments(start_date, end_date, lon_min,
                                              lon_max, lat_min, lat_max, server),
                           prefer_delayed)
    print(f"Gliders: {len(deps)} deployment(s) overlap the box and period",
          flush=True)
    t0 = np.datetime64(start_date, 's')
    t1 = np.datetime64(end_date, 's') + np.timedelta64(1, 'D')
    for i, d in enumerate(deps, 1):
        a = max(t0, d['min_time'])
        b = min(t1, d['max_time'] + np.timedelta64(1, 's')) if d['max_time'] is not None else t1
        if a >= b:
            continue
        variables = None
        for month, ca, cb in _month_chunks(a, b):
            stem = f"{d['id']}_{month}"
            out_nc = os.path.join(binned, stem + '.nc')
            empty = os.path.join(binned, stem + '.empty')
            if os.path.exists(out_nc) or os.path.exists(empty):
                continue
            if variables is None:
                variables = _request_variables(dataset_variables(d['id'], server))
            raw_nc = os.path.join(raw, stem + '.nc')
            print(f"  [{i}/{len(deps)}] {d['id']} {month}: downloading ...", flush=True)
            if not download_deployment(d['id'], ca, cb, lat_min, lat_max, raw_nc,
                                       server, variables):
                open(empty, 'w').close()
                print(f"  [{i}/{len(deps)}] {d['id']} {month}: no samples", flush=True)
                continue
            with xr.open_dataset(raw_nc) as ds:
                res = bin_glider_samples(ds.load(), lon_min, lon_max, lat_min,
                                         lat_max, bin_m, qc_good, qartod_good,
                                         deployment=d['id'])
            if not keep_raw:
                os.remove(raw_nc)
            if res is None:
                open(empty, 'w').close()
                print(f"  [{i}/{len(deps)}] {d['id']} {month}: no valid sample "
                      f"in the box", flush=True)
                continue
            res.to_netcdf(out_nc + '.tmp')
            os.replace(out_nc + '.tmp', out_nc)
            print(f"  [{i}/{len(deps)}] {d['id']} {month}: {res.sizes['time']} bins",
                  flush=True)
    out = os.path.join(output_dir, f'gliders_{start_date}_{end_date}.nc')
    return merge_glider_bins(binned, out, start_date, str(t1))
