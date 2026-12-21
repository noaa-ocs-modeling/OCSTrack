"""Download ICESat-2 ATL10 sea-ice freeboard and bin it along track.

ATL10 (ATLAS/ICESat-2 L3A Sea Ice Freeboard, NSIDC, version 007) holds the
total freeboard (snow or ice surface above the local sea surface) of sea-ice
height segments a few metres to ~150 m long, per beam (gt1l ... gt3r), for
ice above 50 % concentration and at least 25 km from the coast. A granule is
half an orbit (~200 MB), mostly outside a regional model domain, so the
granules are streamed: download one, keep the good segments inside the box,
average them in along-track bins, write a small file, delete the granule.

Access needs a (free) NASA Earthdata Login, read by ``earthaccess`` from
~/.netrc or the EARTHDATA_USERNAME / EARTHDATA_PASSWORD variables; install
the extra with ``pip install "ocstrack[icesat2]"``.

Example
-------
>>> from ocstrack.Observation.get_icesat2 import get_icesat2
>>> path = get_icesat2("2025-02-01", "2025-02-28", "./icesat2",
...                    lon_min=157, lon_max=220, lat_min=48, lat_max=77)
"""

import logging
import os
import shutil
import tempfile
import warnings
from typing import List, Optional, Tuple

import numpy as np
import xarray as xr

_logger = logging.getLogger(__name__)

BEAMS = ('gt1l', 'gt1r', 'gt2l', 'gt2r', 'gt3l', 'gt3r')
# ATL10 delta_time: GPS seconds since the ATLAS SDP epoch, 2018-01-01T00:00:00
# UTC. No leap second has been added since 2017-01-01, so adding them to the
# epoch gives UTC exactly.
ATLAS_SDP_EPOCH = np.datetime64('2018-01-01T00:00:00', 'ns')
_INVALID = 1e30          # ATL10 fill value is 3.4028235e+38 (float32 max)


# ---------------------------------------------------------------------------
# Domain box (longitudes in either convention, crossing the dateline or not)
# ---------------------------------------------------------------------------

def _in_box(lon: np.ndarray, lat: np.ndarray, lon_min: float, lon_max: float,
            lat_min: float, lat_max: float) -> np.ndarray:
    """Points inside the box. lon_min/lon_max may be 0-360 (e.g. 157..220,
    across the dateline) or -180-180; the points' longitudes may be either."""
    lo, hi = lon_min % 360.0, lon_max % 360.0
    x = np.asarray(lon, dtype=float) % 360.0
    if np.isclose(lon_max - lon_min, 360.0) or lon_max - lon_min > 360.0:
        in_lon = np.ones_like(x, dtype=bool)
    elif lo <= hi:
        in_lon = (x >= lo) & (x <= hi)
    else:                                   # box crosses 0 / 360
        in_lon = (x >= lo) | (x <= hi)
    return in_lon & (lat >= lat_min) & (lat <= lat_max)


def _search_boxes(lon_min: float, lon_max: float, lat_min: float,
                  lat_max: float) -> List[Tuple[float, float, float, float]]:
    """(west, south, east, north) boxes in -180..180 for the CMR search; a box
    crossing the dateline is split in two."""
    def wrap(v):
        return ((v + 180.0) % 360.0) - 180.0
    if lon_max - lon_min >= 360.0:
        return [(-180.0, lat_min, 180.0, lat_max)]
    west, east = wrap(lon_min), wrap(lon_max)
    if east == -180.0 and lon_max > lon_min:
        east = 180.0
    if west <= east:
        return [(west, lat_min, east, lat_max)]
    return [(west, lat_min, 180.0, lat_max), (-180.0, lat_min, east, lat_max)]


# ---------------------------------------------------------------------------
# Binning one granule
# ---------------------------------------------------------------------------

def _strong_beams(sc_orient: int) -> Optional[Tuple[str, ...]]:
    """Strong beams for the spacecraft orientation: backward (0) -> left
    beams, forward (1) -> right beams, transition (2) -> unknown (None)."""
    if sc_orient == 0:
        return ('gt1l', 'gt2l', 'gt3l')
    if sc_orient == 1:
        return ('gt1r', 'gt2r', 'gt3r')
    return None


def _read(group, name: str) -> Optional[np.ndarray]:
    return np.asarray(group[name][:], dtype=float) if name in group else None


def _valid(a: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if a is None:
        return None
    a = a.copy()
    a[~np.isfinite(a) | (np.abs(a) > _INVALID)] = np.nan
    return a


def _concentration(hts) -> Optional[np.ndarray]:
    """Sea-ice concentration (0-1) of each segment from the heights group:
    AMSR2 where it has a value, else SSMI.

    In real ATL10 v007 files ice_conc_amsr2 can be 0 for every segment (AMSR2
    not used; 0, not the fill value) and ice_conc_ssmi is in percent although
    its units attribute says '1'. ATL10 only holds ice above 50 %
    concentration, so a 0 is treated as missing and values above 1 as
    percent."""
    def clean(name):
        a = _valid(_read(hts, name)) if name in hts else None
        if a is None:
            return None
        a = np.where(a > 1.0001, a / 100.0, a)
        return np.where(a > 0, a, np.nan)
    amsr2, ssmi = clean('ice_conc_amsr2'), clean('ice_conc_ssmi')
    if amsr2 is None:
        return ssmi
    if ssmi is None:
        return amsr2
    return np.where(np.isfinite(amsr2), amsr2, ssmi)


def bin_atl10_granule(path: str, lon_min: float, lon_max: float,
                      lat_min: float, lat_max: float,
                      bin_m: float = 5000.0, max_quality: int = 3,
                      strong_only: bool = False,
                      min_segments: int = 5) -> Optional[xr.Dataset]:
    """Along-track bins of one ATL10 granule inside the box.

    Segments are kept where the freeboard is valid, beam_fb_quality_flag is
    1..max_quality (1 = best, 5 = poor) and the segment is in the box. They
    are grouped per beam in bins of bin_m metres along track (seg_dist_x),
    and averaged weighted by segment length; bins with fewer than
    min_segments segments are dropped.

    Returns
    -------
    xr.Dataset or None
        One row per bin (dimension 'time'), None if no bin is left.
    """
    import h5py

    pieces = []
    with h5py.File(path, 'r') as h:
        orient = int(np.asarray(h['orbit_info/sc_orient'][:]).ravel()[0]) \
            if 'orbit_info/sc_orient' in h else 2
        strong = _strong_beams(orient)
        rgt = int(np.asarray(h['orbit_info/rgt'][:]).ravel()[0]) \
            if 'orbit_info/rgt' in h else -1
        cycle = int(np.asarray(h['orbit_info/cycle_number'][:]).ravel()[0]) \
            if 'orbit_info/cycle_number' in h else -1

        for ib, beam in enumerate(BEAMS):
            is_strong = -1 if strong is None else int(beam in strong)
            if strong_only and is_strong != 1:
                continue
            key = f'{beam}/freeboard_segment'
            if key not in h:
                continue
            fs = h[key]
            fb = _valid(_read(fs, 'beam_fb_height'))
            lat = _read(fs, 'latitude')
            lon = _read(fs, 'longitude')
            dt = _read(fs, 'delta_time')
            dist = _read(fs, 'seg_dist_x')
            if any(v is None for v in (fb, lat, lon, dt, dist)):
                _logger.warning("%s %s: freeboard_segment lacks a required "
                                "variable, skipped.", os.path.basename(path), beam)
                continue
            q = _read(fs, 'beam_fb_quality_flag')
            q = np.ones_like(fb) if q is None else q
            unc = _valid(_read(fs, 'beam_fb_unc'))
            hts = fs['heights'] if 'heights' in fs else {}
            seg_len = _valid(_read(hts, 'height_segment_length_seg')) \
                if 'height_segment_length_seg' in hts else None
            conc = _concentration(hts)

            keep = (np.isfinite(fb) & (q >= 1) & (q <= max_quality)
                    & _in_box(lon, lat, lon_min, lon_max, lat_min, lat_max))
            if not keep.any():
                continue
            w = seg_len[keep] if seg_len is not None else np.ones(keep.sum())
            w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
            fbk = fb[keep]
            dk = dist[keep]
            bins, inv = np.unique(np.floor(dk / bin_m).astype(np.int64),
                                  return_inverse=True)
            nb = bins.size
            # along-track extent of each bin (first to last segment); the
            # segment lengths overlap, so their sum is not a distance
            d_max = np.full(nb, -np.inf)
            d_min = np.full(nb, np.inf)
            np.maximum.at(d_max, inv, dk)
            np.minimum.at(d_min, inv, dk)

            def wmean(v, weights=w):
                """weighted mean per bin, ignoring NaN"""
                ok = np.isfinite(v)
                sw = np.bincount(inv, weights=np.where(ok, weights, 0.0),
                                 minlength=nb)
                s = np.bincount(inv, weights=np.where(ok, v * weights, 0.0),
                                minlength=nb)
                with np.errstate(invalid='ignore', divide='ignore'):
                    return np.where(sw > 0, s / sw, np.nan)

            n = np.bincount(inv, minlength=nb)
            fb_mean = wmean(fbk)
            fb_std = np.sqrt(np.maximum(wmean((fbk - fb_mean[inv]) ** 2), 0.0))
            ang = np.deg2rad(lon[keep])          # dateline-safe mean longitude
            lon_mean = np.rad2deg(np.arctan2(wmean(np.sin(ang)),
                                             wmean(np.cos(ang))))
            piece = {
                'time': ATLAS_SDP_EPOCH + (wmean(dt[keep]) * 1e9).astype(
                    'int64').astype('timedelta64[ns]'),
                'lat': wmean(lat[keep]),
                'lon': lon_mean,
                'freeboard': fb_mean,
                'freeboard_std': fb_std,
                'freeboard_unc': wmean(unc[keep]) if unc is not None
                else np.full(nb, np.nan),
                'ice_conc': wmean(conc[keep]) if conc is not None
                else np.full(nb, np.nan),
                'n_segments': n,
                'bin_extent': d_max - d_min,
                'beam': np.full(nb, ib, dtype=np.int8),
                'strong_beam': np.full(nb, is_strong, dtype=np.int8),
            }
            ok = n >= min_segments
            pieces.append({k: v[ok] for k, v in piece.items()})

    if not pieces or sum(p['freeboard'].size for p in pieces) == 0:
        return None
    cat = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    order = np.argsort(cat['time'])
    n_bins = order.size
    ds = xr.Dataset(
        {k: ('time', v[order]) for k, v in cat.items() if k != 'time'},
        coords={'time': cat['time'][order]})
    ds['rgt'] = ('time', np.full(n_bins, rgt, dtype=np.int32))
    ds['cycle'] = ('time', np.full(n_bins, cycle, dtype=np.int16))
    ds['freeboard'].attrs = {'long_name': 'ATL10 total freeboard, bin mean '
                             'weighted by segment length', 'units': 'm'}
    ds['freeboard_std'].attrs = {'long_name': 'standard deviation of the '
                                 'segment freeboards in the bin', 'units': 'm'}
    ds['freeboard_unc'].attrs = {'long_name': 'mean ATL10 beam_fb_unc', 'units': 'm'}
    ds['ice_conc'].attrs = {'long_name': 'mean ATL10 sea ice concentration '
                            '(AMSR2 where available, else SSMI)', 'units': '1'}
    ds['bin_extent'].attrs = {'long_name': 'along-track distance from the '
                              'bin\'s first to its last segment', 'units': 'm'}
    ds['beam'].attrs = {'long_name': 'beam index',
                        'flag_meanings': ' '.join(BEAMS),
                        'flag_values': np.arange(6, dtype=np.int8)}
    ds['strong_beam'].attrs = {'long_name': '1 strong, 0 weak, -1 unknown '
                               '(spacecraft orientation in transition)'}
    ds.attrs = {'source': os.path.basename(path), 'product': 'ATL10',
                'bin_m': float(bin_m), 'max_quality': int(max_quality),
                'min_segments': int(min_segments)}
    return ds


# ---------------------------------------------------------------------------
# Download loop
# ---------------------------------------------------------------------------

def _skip_aws_region_check(earthaccess) -> None:
    """Do not let earthaccess probe the AWS instance-metadata address.

    earthaccess.login() checks whether it runs inside AWS us-west-2 by
    connecting to 169.254.169.254. On HPC systems whose firewall silently
    drops that connection (e.g. NOAA Gaea) the probe never returns and the
    login hangs. Outside AWS the answer is always "no", so the check is
    replaced by False; set OCSTRACK_EARTHACCESS_AWS_CHECK=1 to keep it (when
    running inside AWS, for direct S3 access)."""
    if os.environ.get('OCSTRACK_EARTHACCESS_AWS_CHECK'):
        return
    store = getattr(getattr(earthaccess, 'store', None), 'Store', None)
    if store is not None and hasattr(store, '_running_in_us_west_2'):
        store._running_in_us_west_2 = lambda self: False


def _granule_name(g) -> str:
    try:
        return g['umm']['GranuleUR']
    except (KeyError, TypeError):
        return os.path.basename(str(g.data_links()[0]))


def _granule_date(name: str) -> Optional[np.datetime64]:
    """Acquisition date from ATL10-HH_yyyymmddhhmmss_..."""
    try:
        s = name.split('_')[1]
        return np.datetime64(f'{s[:4]}-{s[4:6]}-{s[6:8]}')
    except (IndexError, ValueError):
        return None


def _latest_revisions(names: List[str]) -> List[str]:
    """Keep the highest revision (..._vvv_rr.h5) of each granule."""
    best = {}
    for n in names:
        stem, _, rev = n.rpartition('_')
        if stem not in best or rev > best[stem].rpartition('_')[2]:
            best[stem] = n
    return sorted(best.values())


def merge_binned(binned_dir: str, out_path: str,
                 start_date: Optional[str] = None,
                 end_date: Optional[str] = None) -> Optional[str]:
    """Concatenate the binned granule files of a folder (in time order),
    optionally restricted to [start_date, end_date], into out_path."""
    files = sorted(f for f in os.listdir(binned_dir) if f.endswith('.nc'))
    parts = []
    for f in files:
        with xr.open_dataset(os.path.join(binned_dir, f)) as ds:
            parts.append(ds.load())
    if not parts:
        _logger.warning("No binned ICESat-2 files in %s.", binned_dir)
        return None
    ds = xr.concat(parts, dim='time', combine_attrs='drop_conflicts').sortby('time')
    if start_date or end_date:
        ds = ds.sel(time=slice(np.datetime64(start_date) if start_date else None,
                               np.datetime64(end_date) if end_date else None))
    ds.attrs.pop('source', None)
    ds.attrs['n_granules'] = len(parts)
    ds.to_netcdf(out_path)
    return out_path


def get_icesat2(start_date: str, end_date: str, output_dir: str,
                lon_min: float, lon_max: float, lat_min: float, lat_max: float,
                bin_m: float = 5000.0, max_quality: int = 3,
                strong_only: bool = False, min_segments: int = 5,
                version: str = '007', keep_granules: bool = False
                ) -> Optional[str]:
    """Download ATL10 over the box and period, bin it, merge the bins.

    Resume-safe: each granule's bins go to output_dir/binned/<granule>.nc
    (an empty marker <granule>.empty when nothing is left in the box), and
    granules already done are skipped.

    Parameters
    ----------
    start_date, end_date : str
        'YYYY-MM-DD'; end_date inclusive.
    output_dir : str
        Destination; the merged file is
        output_dir/icesat2_atl10_<start>_<end>.nc.
    lon_min, lon_max, lat_min, lat_max : float
        Domain box; longitudes may be 0-360 and cross the dateline.
    bin_m, max_quality, strong_only, min_segments
        See bin_atl10_granule.
    version : str
        ATL10 version ('007').
    keep_granules : bool
        Keep the downloaded .h5 files in output_dir/granules.

    Returns
    -------
    str or None
        Path of the merged file, None if no bin was found.
    """
    try:
        import earthaccess
    except ImportError as exc:
        raise ImportError("get_icesat2 needs earthaccess: "
                          "pip install \"ocstrack[icesat2]\"") from exc

    # earthaccess's own calls to its deprecated DataGranule.size() warn once
    # per granule; they are not ours to fix and would flood the log.
    warnings.filterwarnings('ignore', category=FutureWarning,
                            module=r'earthaccess(\..*)?')
    print("ICESat-2 ATL10: logging in to NASA Earthdata ...", flush=True)
    _skip_aws_region_check(earthaccess)
    auth = earthaccess.login()
    if not getattr(auth, 'authenticated', False):
        raise RuntimeError("Earthdata Login failed: put the credentials in "
                           "~/.netrc (machine urs.earthdata.nasa.gov) or set "
                           "EARTHDATA_USERNAME / EARTHDATA_PASSWORD.")

    binned_dir = os.path.join(output_dir, 'binned')
    os.makedirs(binned_dir, exist_ok=True)
    gran_dir = os.path.join(output_dir, 'granules')
    if keep_granules:
        os.makedirs(gran_dir, exist_ok=True)

    # granule prefixes of the hemispheres the box touches (01 north, 02 south)
    hemis = tuple(p for p, touches in (('ATL10-01', lat_max > 0),
                                       ('ATL10-02', lat_min < 0)) if touches)
    end_incl = str(np.datetime64(end_date) + np.timedelta64(1, 'D'))
    found = {}
    for box in _search_boxes(lon_min, lon_max, lat_min, lat_max):
        print(f"ICESat-2 ATL10: searching {start_date} to {end_date} in "
              f"(W, S, E, N) = {box} ...", flush=True)
        for g in earthaccess.search_data(short_name='ATL10', version=version,
                                         temporal=(start_date, end_incl),
                                         bounding_box=box):
            name = _granule_name(g)
            d = _granule_date(name)
            if not name.startswith(hemis) or d is None:
                continue
            if np.datetime64(start_date) <= d <= np.datetime64(end_date):
                found[name] = g
    names = _latest_revisions(list(found))
    _logger.info("ATL10: %d granule(s) over the box, %s to %s.",
                 len(names), start_date, end_date)
    print(f"ICESat-2 ATL10 v{version}: {len(names)} granule(s) over the box, "
          f"{start_date} to {end_date}", flush=True)

    for i, name in enumerate(names, 1):
        stem = os.path.splitext(name)[0]
        out_nc = os.path.join(binned_dir, stem + '.nc')
        empty = os.path.join(binned_dir, stem + '.empty')
        if os.path.exists(out_nc) or os.path.exists(empty):
            continue
        tmp = tempfile.mkdtemp(prefix='atl10_', dir=output_dir)
        print(f"  [{i}/{len(names)}] {name}: downloading ...", flush=True)
        try:
            paths = earthaccess.download([found[name]], tmp)
            h5 = next((p for p in map(str, paths) if p.endswith('.h5')), None)
            if h5 is None:
                print(f"  [{i}/{len(names)}] {name}: download failed, will "
                      f"retry on the next run")
                continue
            ds = bin_atl10_granule(h5, lon_min, lon_max, lat_min, lat_max,
                                   bin_m=bin_m, max_quality=max_quality,
                                   strong_only=strong_only,
                                   min_segments=min_segments)
            if ds is None:
                open(empty, 'w').close()
                print(f"  [{i}/{len(names)}] {name}: no valid freeboard in the box",
                      flush=True)
            else:
                ds.to_netcdf(out_nc + '.tmp')
                os.replace(out_nc + '.tmp', out_nc)
                print(f"  [{i}/{len(names)}] {name}: {ds.sizes['time']} bins",
                      flush=True)
            if keep_granules:
                shutil.move(h5, os.path.join(gran_dir, os.path.basename(h5)))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    out = os.path.join(output_dir, f'icesat2_atl10_{start_date}_{end_date}.nc')
    return merge_binned(binned_dir, out, start_date, end_incl)
