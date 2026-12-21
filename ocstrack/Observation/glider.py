"""Ocean glider observations as 3D points (depth bins of the glider's
dives and climbs, each with its own time, position and depth).

The files are written by ocstrack.Observation.get_gliders. GliderData loads
one for the Collocate engine, which collocates every bin at its own time,
latitude, longitude and depth (point collocation), rather than as a
vertical profile at one position.
"""

from typing import Optional, Union

import numpy as np
import xarray as xr


class GliderData:
    """
    Binned glider temperature and salinity, one row per depth bin.

    Variables (dimension 'time'): ``lat``, ``lon``, ``depth`` [m, positive
    down], ``temperature``, ``salinity``, ``n_temperature``, ``n_salinity``
    (accepted samples per bin), ``profile_id``, ``deployment``.

    Parameters
    ----------
    filepath : str
        A file written by get_gliders.
    """

    def __init__(self, filepath: str) -> None:
        self.ds: xr.Dataset = xr.open_dataset(filepath)
        missing = [v for v in ('time', 'lat', 'lon', 'depth')
                   if v not in self.ds.variables]
        if missing:
            raise ValueError(f"Missing variable(s) {missing} in {filepath}; "
                             f"expected a file written by get_gliders.")
        self.ds = self.ds.sortby('time')

    @property
    def time(self) -> np.ndarray:
        """Bin times (datetime64)."""
        return self.ds.time.values

    @property
    def lon(self) -> np.ndarray:
        """Bin longitudes (degrees)."""
        return self.ds.lon.values

    @lon.setter
    def lon(self, new_lon: Union[np.ndarray, list]) -> None:
        if len(new_lon) != len(self.ds.lon):
            raise ValueError("New longitude array must match the existing size.")
        self.ds['lon'] = ('time', np.array(new_lon))

    @property
    def lat(self) -> np.ndarray:
        """Bin latitudes (degrees)."""
        return self.ds.lat.values

    @lat.setter
    def lat(self, new_lat: Union[np.ndarray, list]) -> None:
        if len(new_lat) != len(self.ds.lat):
            raise ValueError("New latitude array must match the existing size.")
        self.ds['lat'] = ('time', np.array(new_lat))

    @property
    def depth(self) -> np.ndarray:
        """Bin depths [m, positive down]."""
        return self.ds.depth.values

    @property
    def temperature(self) -> Optional[np.ndarray]:
        return self.ds.temperature.values if 'temperature' in self.ds else None

    @property
    def salinity(self) -> Optional[np.ndarray]:
        return self.ds.salinity.values if 'salinity' in self.ds else None

    def filter_by_time(self, start_date: str, end_date: str) -> None:
        """Keep the bins in [start_date, end_date] (in place)."""
        self.ds = self.ds.sel(time=slice(np.datetime64(start_date),
                                         np.datetime64(end_date)))

    def filter_by_depth(self, min_depth: Optional[float] = None,
                        max_depth: Optional[float] = None) -> None:
        """Keep the bins between the depths [m] (in place)."""
        keep = np.ones(self.ds.sizes['time'], dtype=bool)
        if min_depth is not None:
            keep &= self.depth >= min_depth
        if max_depth is not None:
            keep &= self.depth <= max_depth
        self.ds = self.ds.isel(time=keep)
