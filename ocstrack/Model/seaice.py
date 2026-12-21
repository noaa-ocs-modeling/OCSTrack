"""Sea-ice helpers shared by the model classes: total freeboard from model
ice and snow, for comparison with ICESat-2 ATL10.

ATL10 freeboard is the *total* freeboard: the height of the snow (or bare
ice) surface above the local sea surface, measured over ice floes. A model
writes cell means (ice and snow volume per unit cell area), so the floe
values are the cell means divided by the ice concentration:

    h_i = v_i / a,   h_s = v_s / a
    draft     = (rho_i * h_i + rho_s * h_s) / rho_w      (hydrostatic balance)
    freeboard = h_i + h_s - draft
              = h_i * (1 - rho_i / rho_w) + h_s * (1 - rho_s / rho_w)
"""

from typing import Optional

import numpy as np
import xarray as xr

# Icepack defaults (icepack_parameters.F90), used by CICE6 and by SCHISM's
# multi-class ice module (Multi_ice, which runs Icepack).
RHO_ICE = 917.0     # kg/m3
RHO_SNOW = 330.0    # kg/m3
RHO_WATER = 1026.0  # kg/m3

# Below this concentration the floe thickness v/a is not meaningful (and
# ATL10 only reports ice above 50 % concentration).
MIN_CONCENTRATION = 0.15


def total_freeboard(vice, vsno, aice,
                    rho_ice: float = RHO_ICE,
                    rho_snow: float = RHO_SNOW,
                    rho_water: float = RHO_WATER,
                    min_conc: float = MIN_CONCENTRATION):
    """Total freeboard [m] of the ice floes from cell-mean model fields.

    Parameters
    ----------
    vice, vsno : array-like or xr.DataArray
        Ice and snow volume per unit cell area [m] (CICE 'hi', 'hs';
        SCHISM ice tracers 1 and 3).
    aice : array-like or xr.DataArray
        Ice concentration [0-1] (CICE 'aice'; SCHISM ice tracer 2).
    rho_ice, rho_snow, rho_water : float
        Densities [kg/m3]; use the model's own values.
    min_conc : float
        Concentration below which the result is NaN.

    Returns
    -------
    Same type as the inputs: NaN where aice < min_conc or an input is NaN.
    """
    use_xr = isinstance(aice, xr.DataArray)
    a = aice if use_xr else np.asarray(aice, dtype=float)
    vi = vice if use_xr else np.asarray(vice, dtype=float)
    vs = vsno if use_xr else np.asarray(vsno, dtype=float)

    ok = a >= min_conc
    a_safe = a.where(ok) if use_xr else np.where(ok, a, np.nan)
    h_i = vi / a_safe
    h_s = vs / a_safe
    fb = h_i * (1.0 - rho_ice / rho_water) + h_s * (1.0 - rho_snow / rho_water)
    if use_xr:
        fb = fb.rename('freeboard')
        fb.attrs = {'long_name': 'total freeboard (snow + ice above sea level) '
                                 'of the ice floes', 'units': 'm',
                    'rho_ice': rho_ice, 'rho_snow': rho_snow,
                    'rho_water': rho_water, 'min_concentration': min_conc}
    return fb


def freeboard_from_dataset(ds: xr.Dataset, names: dict,
                           model_dict: Optional[dict] = None) -> xr.DataArray:
    """Total freeboard from a model dataset.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset holding the three ice fields.
    names : dict
        {'vice': ..., 'vsno': ..., 'aice': ...}: the dataset's variable names.
    model_dict : dict, optional
        May override the names ('ice_vars': {...}) and the constants
        ('rho_ice', 'rho_snow', 'rho_water', 'min_conc').
    """
    model_dict = model_dict or {}
    names = {**names, **model_dict.get('ice_vars', {})}
    missing = [v for v in names.values() if v not in ds]
    if missing:
        raise KeyError(f"freeboard needs {sorted(names.values())}; missing "
                       f"{missing}. Set model_dict['ice_vars'] = "
                       f"{{'vice': ..., 'vsno': ..., 'aice': ...}} if the "
                       f"output uses other names.")
    return total_freeboard(
        ds[names['vice']], ds[names['vsno']], ds[names['aice']],
        rho_ice=model_dict.get('rho_ice', RHO_ICE),
        rho_snow=model_dict.get('rho_snow', RHO_SNOW),
        rho_water=model_dict.get('rho_water', RHO_WATER),
        min_conc=model_dict.get('min_conc', MIN_CONCENTRATION))
