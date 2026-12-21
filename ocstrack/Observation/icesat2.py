"""ICESat-2 along-track sea-ice freeboard (ATL10), binned along track.

The files are written by ocstrack.Observation.get_icesat2 (one row per
along-track bin, dimension 'time'). IceSat2Data loads one of them for the
Collocate engine, like SatelliteData does for altimetry.
"""

from typing import Optional, Union

import numpy as np
import xarray as xr


class IceSat2Data:
    """
    Binned ICESat-2 ATL10 total freeboard along the ground tracks.

    Variables (dimension 'time', one row per along-track bin):
    ``freeboard`` [m] (mean total freeboard of the bin's segments, weighted
    by segment length), ``freeboard_std``, ``freeboard_unc``,
    ``n_segments``, ``bin_extent`` [m] (first to last segment along track),
    ``ice_conc`` (0-1, from ATL10: AMSR2 where available, else SSMI),
    ``beam`` (0-5 = gt1l, gt1r, gt2l, gt2r, gt3l, gt3r), ``strong_beam``,
    ``rgt``, ``cycle``; coordinates ``time``, ``lat``, ``lon``.

    Parameters
    ----------
    filepath : str
        A binned file from get_icesat2 (per day or merged).

    Attributes
    ----------
    obs_var : str
        'freeboard': the variable the Collocate engine compares with the
        model's 'freeboard'.
    """

    obs_var = 'freeboard'

    def __init__(self, filepath: str) -> None:
        self.ds: xr.Dataset = xr.open_dataset(filepath)
        missing = [v for v in ('time', 'lat', 'lon', 'freeboard')
                   if v not in self.ds.variables]
        if missing:
            raise ValueError(f"Missing variable(s) {missing} in {filepath}; "
                             f"expected a file written by get_icesat2.")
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
    def freeboard(self) -> np.ndarray:
        """Total freeboard [m]."""
        return self.ds.freeboard.values

    @property
    def freeboard_unc(self) -> Optional[np.ndarray]:
        """Mean ATL10 uncertainty of the bin's segments [m], if present."""
        return self.ds.freeboard_unc.values if 'freeboard_unc' in self.ds else None

    def filter_by_time(self, start_date: str, end_date: str) -> None:
        """Keep the bins in [start_date, end_date] (in place)."""
        self.ds = self.ds.sel(time=slice(np.datetime64(start_date),
                                         np.datetime64(end_date)))

    def filter_strong_beams(self) -> None:
        """Keep only the strong-beam bins (in place)."""
        if 'strong_beam' in self.ds:
            self.ds = self.ds.isel(time=self.ds.strong_beam.values.astype(bool))
