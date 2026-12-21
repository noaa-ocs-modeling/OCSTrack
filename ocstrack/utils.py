"""Utility functions"""

import logging
from typing import List, Tuple, Union

import numpy as np

# Set up logging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
    ]
)
_logger = logging.getLogger()


def convert_longitude(lon: Union[float, np.ndarray],
                      mode: int = 1) -> np.ndarray:
    """
    Convert longitudes between common geographic conventions.

    Args:
        lon: array-like of longitudes
        mode: conversion mode:
            - 1: Convert from [-180, 180] (Greenwich at 0°) → [0, 360] (Greenwich at 0°)
            - 2: Convert from [0, 360] (Greenwich at 0°) → [-180, 180] (Greenwich at 0°)
            - 3: Convert from [-180, 180] (Greenwich at 0°) → [0, 360] (Greenwich at 180°)
            - 4: Convert from [0, 360] (Greenwich at 0°) → [0, 360] (Greenwich at 180°)
            - 5: Convert from [0, 360] (Greenwich at 180°) → [0, 360] (Greenwich at 0°)

    Returns:
        np.ndarray of converted longitudes
    """
    _logger.debug("Converting longitude with mode %d", mode)
    lon = np.asarray(lon)
    if mode == 1:
        return lon % 360
    if mode == 2:
        return np.where(lon > 180, lon - 360, lon)
    if mode == 3:
        return lon + 180
    if mode == 4:
        return (lon + 180) % 360
    if mode == 5:
        return (lon - 180) % 360

    raise ValueError(f"Invalid mode {mode}. Supported modes: 1, 2, 3, 4, 5")


# ---------------------------------------------------------------------------
# Longitude/latitude boxes (any longitude convention, dateline-safe)
# ---------------------------------------------------------------------------

def in_lon_lat_box(lon: np.ndarray, lat: np.ndarray, lon_min: float,
                   lon_max: float, lat_min: float, lat_max: float) -> np.ndarray:
    """Points inside a lon/lat box.

    lon_min/lon_max may use either convention (0..360 or -180..180) and the
    box may cross the dateline or the Greenwich meridian (e.g. 157..220, or
    170..-170, or -10..10); the points' longitudes may use either convention.
    A box 360 degrees wide (or wider) takes every longitude."""
    lo, hi = lon_min % 360.0, lon_max % 360.0
    x = np.asarray(lon, dtype=float) % 360.0
    if np.isclose(lon_max - lon_min, 360.0) or lon_max - lon_min > 360.0:
        in_lon = np.ones_like(x, dtype=bool)
    elif lo <= hi:
        in_lon = (x >= lo) & (x <= hi)
    else:                                   # box crosses 0 / 360
        in_lon = (x >= lo) | (x <= hi)
    lat = np.asarray(lat, dtype=float)
    return in_lon & (lat >= lat_min) & (lat <= lat_max)


def lon_search_boxes(lon_min: float, lon_max: float, lat_min: float,
                     lat_max: float) -> List[Tuple[float, float, float, float]]:
    """The box as (west, south, east, north) boxes in -180..180, for search
    services that need west <= east (NASA CMR, ERDDAP): a box crossing the
    dateline is split in two."""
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
