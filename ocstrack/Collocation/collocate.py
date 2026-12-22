"""Collocate Module"""

from typing import Optional, Tuple, Union
import logging
import numpy as np
import xarray as xr
from tqdm import tqdm

from ocstrack.Observation.satellite import SatelliteData
from ocstrack.Observation.argofloat import ArgoData
from ocstrack.Observation.icesat2 import IceSat2Data
from ocstrack.Observation.glider import GliderData
from ocstrack.Collocation.temporal import temporal_nearest, temporal_interpolated
from ocstrack.Collocation.spatial import GeocentricSpatialLocator, inverse_distance_weights
from ocstrack.Collocation.output import (make_collocated_nc_2d, make_collocated_nc_3d,
                                         make_collocated_nc_points)

# Try to import gsw for accurate depth, but fall back if not installed
try:
    import gsw
    _HAS_GSW = True
except ImportError:
    _HAS_GSW = False

_logger = logging.getLogger(__name__)

# Mapping from model variable names to their corresponding observation
# variable names. Used to align model output with satellite/Argo fields.
MODEL_TO_OBS_VAR = {'sigWaveHeight': 'swh', 'freeboard': 'freeboard'}
# Default observation variable when a model variable is not in the map above.
DEFAULT_OBS_VAR = 'swh'

# Observation types collocated as 2D surface tracks.
_SURFACE_OBS = (SatelliteData, IceSat2Data)

# Model variable -> observation variable of point observations (gliders).
_POINT_OBS_VAR = {'temperature': 'temperature', 'temp': 'temperature',
                  'salinity': 'salinity', 'salt': 'salinity'}


def _interp_at_depths(zcor: np.ndarray, values: np.ndarray,
                      z: np.ndarray) -> np.ndarray:
    """Model values at the heights z (one per point) from the model columns.

    zcor, values : (n_points, k, n_layers) z coordinates (m, up) and values
                   of each point's k nodes; NaN for dry/below-bottom layers.
    z            : (n_points,) target heights (m, up; -depth).

    Above the top layer the top value is used (the observation is in the
    surface layer); below the model's bottom the result is NaN (the
    observation is deeper than the model's water column there).
    """
    n, k, _ = zcor.shape
    out = np.full((n, k), np.nan)
    for i in range(n):
        for j in range(k):
            zz, vv = zcor[i, j], values[i, j]
            ok = np.isfinite(zz) & np.isfinite(vv)
            if not ok.any():
                continue
            zz, vv = zz[ok], vv[ok]
            order = np.argsort(zz)
            zz, vv = zz[order], vv[order]
            if z[i] >= zz[-1]:
                out[i, j] = vv[-1]
            elif z[i] >= zz[0]:
                out[i, j] = np.interp(z[i], zz, vv)
    return out


def _nan_weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Row-wise weighted mean of (N, k) values that skips NaN values (and
    NaN weights) and renormalises the remaining weights; NaN for a row with
    no valid value."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = ~np.isnan(values) & ~np.isnan(weights)
    w = np.where(valid, weights, 0.0)
    total = w.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = (np.where(valid, values, 0.0) * w).sum(axis=1) / total
    out[total == 0] = np.nan
    return out


def _nan_row_mean(values: np.ndarray) -> np.ndarray:
    """Row-wise mean of (N, k) values ignoring NaN; NaN for all-NaN rows
    (without numpy's 'mean of empty slice' warning)."""
    values = np.asarray(values, dtype=float)
    valid = ~np.isnan(values)
    n = valid.sum(axis=1)
    out = np.full(values.shape[0], np.nan)
    ok = n > 0
    out[ok] = np.where(valid, values, 0.0)[ok].sum(axis=1) / n[ok]
    return out

# Mapping from raw model variable names (which may differ between model
# I/O formats) to canonical semantic names used in collocation output.
# This ensures that 'temp' (old SCHISM I/O) and 'temperature' (new I/O)
# both produce output variables named 'model_temperature', and similarly
# 'salt' → 'model_salinity'.
_VAR_SEMANTIC_MAP = {
    'temp':        'temperature',
    'salt':        'salinity',
    'elev':        'elevation',
    'temperature': 'temperature',
    'salinity':    'salinity',
}

# Mapping from model variable name to the corresponding Argo variable name.
# Covers both new I/O names (temperature/salinity) and old I/O names (temp/salt).
_OBS_VAR_MAP = {
    'temperature': 'temp',
    'salinity':    'psal',
    'temp':        'temp',
    'salt':        'psal',
}


class Collocate:
    """
    Model–observation collocation engine (2D and 3D).

    This is the main class. It handles the spatial and temporal
    collocation of observation data (Satellite or Argo) with
    unstructured model outputs.
    
    It dispatches to either a 2D/surface ('2D', '3D_Surface') or
    3D/profile ('3D_Profile') collocation strategy based on the
    model_run's 'var_type'.

    Methods
    -------
    run(output_path=None)
        Run the full collocation and return a combined xarray.Dataset.
    """
    def __init__(self,
                 model_run: object,
                 observation: Union[SatelliteData, IceSat2Data, ArgoData,
                                    GliderData],
                 dist_coast: Optional[xr.Dataset] = None,
                 n_nearest: Optional[int] = 4,
                 search_radius: Optional[float] = None,
                 time_buffer: Optional[np.timedelta64] = None,
                 weight_power: float = 1.0,
                 temporal_interp: bool = False) -> None:
        """
        Initialize the Collocate object.

        Parameters
        ----------
        model_run : object
            Initialized Model object containing grid and file info.
        observation : Union[SatelliteData, IceSat2Data, ArgoData, GliderData]
            Initialized Observation object (SatelliteData or IceSat2Data for
            surface tracks, ArgoData for profiles, GliderData for 3D points;
            the last two with a model var_type of '3D_Profile').
        dist_coast : xarray.Dataset, optional
            Optional dataset containing distance-to-coast info.
        n_nearest : int, optional 
            Number of nearest spatial model nodes to use (default=4).
        search_radius : float, optional
            Radius (in meters) to search for spatial neighbors. 
            If provided, overwrites n_nearest.
        time_buffer : np.timedelta64, optional
            Temporal search buffer; if None, inferred from model timestep.
        weight_power : float, default=1.0
            Power exponent for inverse distance weighting.
        temporal_interp : bool, default=False
            Whether to perform linear temporal interpolation (default=False).
        
        Raises
        ------
        ValueError
            If both or neither of 'n_nearest'/'search_radius' are provided,
            or if time buffer cannot be inferred.
        """
        self.model = model_run
        self.obs = observation
        self.dist_coast = dist_coast["distcoast"] if dist_coast is not None else None
        self.n_nearest = n_nearest
        self.search_radius = search_radius
        self.weight_power = weight_power
        self.temporal_interp = temporal_interp

        if isinstance(self.obs, _SURFACE_OBS + (GliderData,)):
            self.obs_time_coord = 'time'
        elif isinstance(self.obs, ArgoData):
            self.obs_time_coord = 'JULD'
        else:
            raise TypeError("Observation type must be SatelliteData, "
                            "IceSat2Data, ArgoData or GliderData")

        # Store the collocation type based on the model dict
        self.collocation_type = self.model.model_dict.get('var_type', '2D')

        if search_radius is not None and n_nearest is not None:
            _logger.warning("Both search_radius and n_nearest provided; "
                            "ignoring n_nearest and using radius-based spatial matching.")
            self.n_nearest = None # Radius search overrides
        elif search_radius is None and n_nearest is None:
            raise ValueError("Specify either 'n_nearest' or 'search_radius'")

        _logger.info("Initializing 3D Geocentric (WGS 84) spatial locator.")
        self.locator = GeocentricSpatialLocator(
            self.model.mesh_x, self.model.mesh_y, model_height=None
        )

        if (not _HAS_GSW and self.collocation_type == '3D_Profile'
                and isinstance(self.obs, ArgoData)):
            _logger.warning("`gsw` library not found."
                            " `pip install gsw` for accurate depth conversion."
                            " Falling back to simple approximation (dbar * -1.0197).")

        # Time buffer logic based on collocation type
        if time_buffer is None:
            _logger.info("Inferring time_buffer...")

            # STRATEGY 1: Use the full time array if it exists
            if hasattr(self.model, 'time') and len(self.model.time) >= 2:
                sample_times = self.model.time[:100]
                timestep = np.diff(sample_times).mean()
                self.time_buffer = timestep / 2
                _logger.info(f"Inferred time_buffer from model.time: {self.time_buffer}")

            # STRATEGY 2: Scan files until we find one with valid data
            else:
                if not self.model.files:
                    raise ValueError("Cannot infer time_buffer: Model has no files.")

                found_valid_dt = False

                for i, example_file in enumerate(self.model.files):
                    try:
                        if self.collocation_type in ['2D', '3D_Surface']:
                            times = self.model.load_variable(example_file)["time"].values
                        elif self.collocation_type == '3D_Profile':
                            with self.model.load_3d_file_pair(example_file) as m_data:
                                times = m_data.time.values
                        else:
                            raise ValueError(f"Unknown var_type: {self.collocation_type}")

                        if len(times) >= 2:
                            timestep = np.diff(times).mean()
                            self.time_buffer = timestep / 2
                            _logger.info(
                                "Inferred time_buffer from file #%d (%s): %s",
                                i,
                                example_file,
                                self.time_buffer,
                            )
                            found_valid_dt = True
                            break
                        _logger.debug(
                            "File %s has insufficient time steps (%d). Checking next...",
                            example_file,
                            len(times),
                        )

                    except (OSError, KeyError, ValueError) as e:
                        _logger.warning(f"Error reading {example_file} for time buffer: {e}")
                        continue

                if not found_valid_dt:
                    raise ValueError(
                        "Cannot infer time_buffer: Scanned all files but "
                        "none contained >= 2 time steps."
                    )

        else:
            self.time_buffer = time_buffer

    def _obs_var_name(self, model_var_name: str) -> str:
        """Observation variable compared with model_var_name: the
        observation's own primary variable (e.g. IceSat2Data: 'freeboard'),
        else MODEL_TO_OBS_VAR, else DEFAULT_OBS_VAR ('swh')."""
        own = getattr(self.obs, 'obs_var', None)
        if isinstance(own, str) and own:
            return own
        return MODEL_TO_OBS_VAR.get(model_var_name, DEFAULT_OBS_VAR)

    def run(self, output_path: Optional[str] = None) -> xr.Dataset:
        """
        Run the full model–observation collocation process.

        Dispatches to the correct method (surface or profile)
        based on the 'var_type' provided during initialization.

        Parameters
        ----------
        output_path : str, optional
            If provided, writes collocated output to this NetCDF file path.

        Returns
        -------
        xarray.Dataset
            Dataset containing collocated observation and model data.
        
        Raises
        ------
        TypeError
            If the observation object type does not match the collocation type
            (e.g., using ArgoData for '2D' collocation).
        NotImplementedError
            If the 'var_type' is not recognized.
        """
        if self.collocation_type in ['2D', '3D_Surface']:
            if not isinstance(self.obs, _SURFACE_OBS):
                raise TypeError("2D/3D_Surface collocation requires a "
                                "SatelliteData or IceSat2Data observation.")
            _logger.info("Starting 2D/Surface collocation...")
            return self._run_surface_collocation(output_path)

        if self.collocation_type == '3D_Profile' and isinstance(self.obs, GliderData):
            if self.search_radius is not None:
                _logger.warning("Radius search is not yet supported for 3D "
                                "points, using n_nearest=4 instead.")
                self.n_nearest = 4
            _logger.info("Starting 3D point collocation...")
            return self._run_point_collocation(output_path)

        if self.collocation_type == '3D_Profile':
            if not isinstance(self.obs, ArgoData):
                raise TypeError("3D_Profile collocation requires ArgoData or "
                                "GliderData observation type.")
            if self.search_radius is not None:
                _logger.warning("Radius search is not yet supported for 3D_Profile, "
                                "using n_nearest=4 (default) instead.")
                self.n_nearest = 4 # Default for 3D

            _logger.info("Starting 3D Profile collocation...")
            return self._run_profile_collocation(output_path)

        raise NotImplementedError(f"Collocation type {self.collocation_type} not supported.")

    def _run_surface_collocation(self, output_path: Optional[str] = None) -> xr.Dataset:
        """
        Run the collocation process for 2D/surface variables.

        This method iterates over each model file, finds all satellite
        observations within the time window, and performs 2D spatial
        collocation (horizontal only).

        Parameters
        ----------
        output_path : str, optional
            If provided, writes collocated output to this NetCDF file path.

        Returns
        -------
        xarray.Dataset
            Dataset containing collocated 2D satellite and model data.
        """
        # Make variable names generic
        model_var_name = self.model.model_dict['var']
        obs_var_name = self._obs_var_name(model_var_name)

        # Generic results dictionary
        results = {k: [] for k in [
            "time_obs", "lat_obs", "lon_obs", "source_obs",
            f"obs_{obs_var_name}", "obs_sla", f"model_{model_var_name}", "model_dpt",
            "dist_deltas", "node_idx", "time_deltas",
            f"model_{model_var_name}_weighted", "bias_raw", "bias_weighted"
        ]}

        # Remove keys for optional obs variables if not present
        if obs_var_name not in self.obs.ds:
            results.pop(f"obs_{obs_var_name}", None)
        if 'sla' not in self.obs.ds:
            results.pop("obs_sla", None)
        if 'source' not in self.obs.ds:
            results.pop("source_obs", None)

        # Detect any extra 1D observation variables (e.g. CCI-specific fields)
        # and carry them through to the output automatically
        core_obs_vars = {'time', 'lat', 'lon', obs_var_name, 'sla', 'source'}
        extra_obs_vars = [
            v for v in self.obs.ds.data_vars
            if v not in core_obs_vars
            and self.obs.ds[v].dims == (self.obs_time_coord,)
        ]
        for v in extra_obs_vars:
            results[f"obs_{v}"] = []

        include_coast = self.dist_coast is not None
        if include_coast:
            results["dist_coast"] = []

        for path in tqdm(self.model.files, desc="Collocating Surface..."):
            m_var = self.model.load_variable(path)
            m_times = m_var["time"].values

            if self.temporal_interp and len(m_times) >= 2:
                obs_sub, ib, ia, wts, tdel = temporal_interpolated(self.obs.ds,
                                                                   m_times,
                                                                   self.time_buffer,
                                                                   self.obs_time_coord)
                time_args = (ib, ia, wts)
            else:
                if self.temporal_interp:
                    _logger.warning(
                        "Cannot perform temporal interpolation for %s as it has "
                        "less than 2 timesteps. Falling back to nearest neighbor.",
                        path,
                    )
                obs_sub, idx, tdel = temporal_nearest(self.obs.ds,
                                                      m_times,
                                                      self.time_buffer,
                                                      self.obs_time_coord)
                time_args = idx

            if obs_sub[self.obs_time_coord].size == 0:
                _logger.debug(f"No satellite data for file {path}, skipping.")
                continue

            if self.search_radius is not None:
                spatial = self._collocate_with_radius(obs_sub, m_var, time_args)
            else:
                spatial = self._collocate_with_nearest(obs_sub, m_var, time_args)

            # Append generic results
            results["time_obs"].append(obs_sub[self.obs_time_coord].values)
            results["lat_obs"].append(obs_sub["lat"].values)
            results["lon_obs"].append(obs_sub["lon"].values)
            results["time_deltas"].append(tdel)

            if "source_obs" in results:
                results["source_obs"].append(obs_sub["source"].values)
            if f"obs_{obs_var_name}" in results:
                results[f"obs_{obs_var_name}"].append(obs_sub[obs_var_name].values)
            if "obs_sla" in results:
                results["obs_sla"].append(obs_sub["sla"].values)

            # Append extra CCI / source-specific variables
            for v in extra_obs_vars:
                if v in obs_sub:
                    results[f"obs_{v}"].append(obs_sub[v].values)

            results[f"model_{model_var_name}"].append(spatial["model_var"])
            results["model_dpt"].append(spatial["model_dpt"])
            results["dist_deltas"].append(spatial["dist_deltas"])
            results["node_idx"].append(spatial["node_idx"])
            results[f"model_{model_var_name}_weighted"].append(spatial["model_var_weighted"])
            results["bias_raw"].append(spatial["bias_raw"])
            results["bias_weighted"].append(spatial["bias_weighted"])

            if include_coast:
                coast_d = self._coast_distance(obs_sub["lat"].values, obs_sub["lon"].values)
                results["dist_coast"].append(coast_d)

        n_neighbors = None if self.search_radius is not None else self.n_nearest
        ds_out = make_collocated_nc_2d(results, n_neighbors, model_var_name, obs_var_name)

        if output_path:
            ds_out.to_netcdf(output_path)
        return ds_out

    def _run_profile_collocation(self, output_path: Optional[str] = None) -> xr.Dataset:
        """
        Run the full 3D profile collocation.

        This method operates on the single, pre-loaded 3D model dataset.
        It performs temporal, spatial (horizontal), and vertical
        collocation for each Argo profile.

        Parameters
        ----------
        output_path : str, optional
            If provided, writes collocated output to this NetCDF file path.

        Returns
        -------
        xarray.Dataset
            Dataset containing collocated 3D profile data.
        """

        _logger.info("Starting 3D Profile collocation (file-by-file)...")

        # Get variable names from model_dict
        main_var = self.model.model_dict['var']

        # FIX: use .get() with default 'zcor' so that UFS_SCHISM (old I/O)
        # does not require 'zcor_var' to be explicitly set in model_dict.
        # The standard old I/O variable name is 'zcor', which is also the
        # default in UFS_SCHISM.load_3d_file_pair().
        zcor_var = self.model.model_dict.get('zcor_var', 'zcor')

        # FIX: Map raw model variable names (e.g. old I/O 'temp', 'salt')
        # to canonical semantic names used in the output dataset.
        # This ensures consistent output naming regardless of whether the
        # model uses new I/O ('temperature') or old I/O ('temp') names.
        main_var_out = _VAR_SEMANTIC_MAP.get(main_var, main_var)

        # FIX: Map model variable name to the matching Argo variable name.
        # Covers both new I/O names and old I/O names (temp → 'temp',
        # salt → 'psal').
        obs_var = _OBS_VAR_MAP.get(main_var)
        if obs_var is None:
            raise ValueError(
                f"No Argo variable mapping for model var '{main_var}'. "
                f"Supported model variable names: {list(_OBS_VAR_MAP.keys())}"
            )

        max_levels = self.obs.ds.sizes['N_LEVELS']

        # Create lists to store results from each loop.
        # Output arrays use main_var_out (semantic name) for consistency.
        results_list = {
            "time": [],
            "lat": [],
            "lon": [],
            "time_deltas": [],
            "dist_deltas": [],
            "node_idx": [],
            "argo_depth": [],
            f"argo_{obs_var}": [],
            f"model_{main_var_out}": [],
        }

        # Loop through model files
        import inspect
        can_subset = 'node_subset' in inspect.signature(
            self.model.load_3d_file_pair).parameters

        for f_main_path in tqdm(self.model.files, desc="Collocating 3D Profiles"):
            # Model classes that can load a subset of nodes (SCHISM,
            # UFS_SCHISM): find the profiles of this file and their nodes
            # from the file's times first, then load only those nodes. Others
            # (ROMS): load the whole file as before.
            m_data = None
            m_times = self._file_times(f_main_path) if can_subset else None
            if m_times is not None and m_times.size == 0:
                continue
            if m_times is None:
                try:
                    m_data = self.model.load_3d_file_pair(f_main_path)
                except (OSError, KeyError, ValueError) as e:
                    _logger.warning(f"Skipping file {f_main_path} due to load error: {e}")
                    continue
                if "time" in m_data:
                    m_times = m_data["time"].values
                elif "ocean_time" in m_data:
                    m_times = m_data["ocean_time"].values
                else:
                    raise ValueError("Could not find time variable in model data.")

            # 1. Temporal Collocation (find Argo profiles for *this* file)
            if self.temporal_interp:
                argo_sub, ib, ia, wts, tdel = temporal_interpolated(self.obs.ds,
                                                                   m_times,
                                                                   self.time_buffer,
                                                                   self.obs_time_coord)
                time_args = (ib, ia, wts)
            else:
                argo_sub, idx, tdel = temporal_nearest(self.obs.ds,
                                                       m_times,
                                                       self.time_buffer,
                                                       self.obs_time_coord)
                time_args = idx

            if argo_sub[self.obs_time_coord].size == 0:
                if m_data is not None:
                    m_data.close()
                continue # No Argo profiles match this model file

            # 2. Spatial Collocation
            lons = argo_sub["LONGITUDE"].values
            lats = argo_sub["LATITUDE"].values
            heights = np.zeros_like(lons)

            dists, nodes = self.locator.query_nearest(
                lons, lats, heights, k=self.n_nearest
            )

            # Only the nodes of these profiles (indices into the loaded subset)
            local = nodes
            if m_data is None:
                try:
                    m_data, local = self._load_3d_nodes(f_main_path, nodes)
                except (OSError, KeyError, ValueError) as e:
                    _logger.warning(f"Skipping file {f_main_path} due to load error: {e}")
                    continue
                if m_data["time"].size != m_times.size:
                    raise ValueError(
                        f"{f_main_path}: {m_data['time'].size} loaded time records, "
                        f"{m_times.size} expected; the model class slices time "
                        f"differently from Collocate._file_times.")

            # 3. Vertical Collocation
            v_data = self._extract_model_profiles_3d(
                argo_sub=argo_sub,
                time_args=time_args,
                nodes=local,
                dists=dists,
                model_var_name=main_var,
                model_zcor_name=zcor_var,
                obs_var_name=obs_var,
                max_levels=max_levels,
                model_data=m_data
            )

            # 4. Append results to list using semantic output name
            results_list["time"].append(argo_sub[self.obs_time_coord].values)
            results_list["lat"].append(lats)
            results_list["lon"].append(lons)
            results_list["time_deltas"].append(tdel)
            results_list["dist_deltas"].append(dists)
            results_list["node_idx"].append(nodes)
            results_list["argo_depth"].append(v_data["obs_depth"])
            results_list[f"argo_{obs_var}"].append(v_data["obs_var"])
            results_list[f"model_{main_var_out}"].append(v_data["model_var_interp"])

            m_data.close() # Close the file before loading the next

        # --- Concatenate all results at the end ---
        _logger.info("Assembling final dataset from all file chunks...")

        # Check if any results were found
        if not results_list["time"]:
            _logger.warning("No collocated 3D data found. Returning empty dataset.")
            return xr.Dataset()

        final_results = {}
        for key, value in results_list.items():
            if key in ["dist_deltas", "node_idx", "argo_depth",
                       f"argo_{obs_var}", f"model_{main_var_out}"]:
                final_results[key] = np.vstack(value)
            else:
                final_results[key] = np.concatenate(value)

        ds_out = make_collocated_nc_3d(final_results, max_levels)

        if output_path:
            ds_out.to_netcdf(output_path)
        return ds_out

    def _file_times(self, path: str) -> np.ndarray:
        """Record times of a model file inside [start_date, end_date]."""
        with xr.open_dataset(path) as ds:
            name = 'time' if 'time' in ds else ('ocean_time' if 'ocean_time' in ds
                                                else None)
            if name is None:
                return np.array([], dtype='datetime64[ns]')
            t = np.asarray(ds[name].values)
        if not np.issubdtype(t.dtype, np.datetime64):
            return np.array([], dtype='datetime64[ns]')
        start = getattr(self.model, 'start_date', None)
        end = getattr(self.model, 'end_date', None)
        if start is not None:
            t = t[t >= np.datetime64(start)]
        if end is not None:
            t = t[t <= np.datetime64(end)]
        return t

    def _load_3d_nodes(self, path: str, nodes: np.ndarray):
        """(dataset, node indices into its 'node' dimension): only the
        needed nodes when the model class can subset, else every node."""
        import inspect
        loader = self.model.load_3d_file_pair
        if 'node_subset' in inspect.signature(loader).parameters:
            subset = np.unique(nodes)
            return (loader(path, node_subset=subset),
                    np.searchsorted(subset, nodes))
        return loader(path), nodes

    def _run_point_collocation(self, output_path: Optional[str] = None) -> xr.Dataset:
        """
        Collocate 3D point observations (GliderData: depth bins with their
        own time, position and depth) with a 3D model variable.

        For each model file: the points in its time window (nearest model
        time, or linear interpolation between the two neighbouring times),
        their k nearest nodes, each node's model column interpolated to the
        point's depth (top value above the top layer, NaN below the model's
        bottom), then the inverse-distance weighted mean over the valid
        nodes.
        """
        main_var = self.model.model_dict['var']
        zcor_var = self.model.model_dict.get('zcor_var', 'zcor')
        obs_var = _POINT_OBS_VAR.get(main_var)
        if obs_var is None:
            raise ValueError(f"No glider variable for model var '{main_var}'. "
                             f"Supported: {sorted(_POINT_OBS_VAR)}")
        if obs_var not in self.obs.ds:
            raise ValueError(f"The glider data have no '{obs_var}'.")
        var_out = _VAR_SEMANTIC_MAP.get(main_var, main_var)
        obs_ds = self.obs.ds.isel(time=np.isfinite(self.obs.ds[obs_var].values))

        extra = [v for v in obs_ds.data_vars
                 if v not in ('lat', 'lon', 'depth', obs_var)
                 and obs_ds[v].dims == ('time',)]
        res = {k: [] for k in ('time', 'lat', 'lon', 'depth', 'obs', 'model',
                               'time_deltas', 'dist_deltas', 'node_idx')}
        res.update({f'obs_{v}': [] for v in extra})

        for path in tqdm(self.model.files, desc="Collocating 3D points"):
            m_times = self._file_times(path)
            if m_times.size == 0:
                continue
            if self.temporal_interp and m_times.size >= 2:
                sub, ib, ia, wts, tdel = temporal_interpolated(
                    obs_ds, m_times, self.time_buffer, 'time')
            else:
                sub, idx, tdel = temporal_nearest(obs_ds, m_times,
                                                  self.time_buffer, 'time')
                ib = ia = idx
                wts = np.zeros(idx.size)
            n = sub['time'].size
            if n == 0:
                continue
            lons = sub['lon'].values
            lats = sub['lat'].values
            dists, nodes = self.locator.query_nearest(
                lons, lats, np.zeros_like(lons), k=self.n_nearest)
            try:
                m_data, local = self._load_3d_nodes(path, nodes)
            except (OSError, KeyError, ValueError) as exc:
                _logger.warning("Skipping %s: %s", path, exc)
                continue

            def cube(name):
                da = m_data[name]
                lay = next((d for d in da.dims if d not in ('time', 'node')), None)
                order = ('time', 'node') + ((lay,) if lay else ())
                a = np.asarray(da.transpose(*order).values, dtype=float)
                return a if lay else a[..., None]

            v_all, z_all = cube(main_var), cube(zcor_var)
            m_data.close()
            z_target = -np.asarray(sub['depth'].values, dtype=float)
            vb = _interp_at_depths(z_all[ib[:, None], local], v_all[ib[:, None], local],
                                   z_target)
            if self.temporal_interp:
                va = _interp_at_depths(z_all[ia[:, None], local],
                                       v_all[ia[:, None], local], z_target)
                w = np.asarray(wts, dtype=float)[:, None]
                vals = vb * (1 - w) + va * w
            else:
                vals = vb
            weights = inverse_distance_weights(dists, self.weight_power)

            res['time'].append(sub['time'].values)
            res['lat'].append(lats)
            res['lon'].append(lons)
            res['depth'].append(sub['depth'].values)
            res['obs'].append(sub[obs_var].values)
            res['model'].append(_nan_weighted_mean(vals, weights))
            res['time_deltas'].append(tdel)
            res['dist_deltas'].append(dists)
            res['node_idx'].append(nodes)
            for v in extra:
                res[f'obs_{v}'].append(sub[v].values)

        if not res['time']:
            _logger.warning("No collocated 3D point found. Returning empty dataset.")
            return xr.Dataset()
        ds_out = make_collocated_nc_points(res, obs_var, var_out)
        if output_path:
            ds_out.to_netcdf(output_path)
        return ds_out

    def _extract_model_profiles_3d(self,
                                   argo_sub: xr.Dataset,
                                   time_args: tuple,
                                   nodes: np.ndarray,
                                   dists: np.ndarray,
                                   model_var_name: str,
                                   model_zcor_name: str,
                                   obs_var_name: str,
                                   max_levels: int,
                                   model_data: xr.Dataset
                                   ) -> dict:
        """
        Extracts and collocates 3D model profiles onto Argo vertical levels.

        This performs the "vertical-then-horizontal" interpolation:
        1. Temporal interpolation of model data (if enabled) at each nearest node.
        2. Vertical interpolation at *each* nearest node onto the Argo depth levels.
        3. Spatial inverse-distance-weighting of the vertically collocated profiles.

        Parameters
        ----------
        argo_sub : xr.Dataset
            The subset of Argo profiles to collocate.
        time_args : tuple or np.ndarray
            Temporal indices or interpolation arguments.
        nodes : np.ndarray
            Array of nearest node indices, shape (n_profiles, k_nearest).
        dists : np.ndarray
            Array of distances to nearest nodes, shape (n_profiles, k_nearest).
        model_var_name : str
            The name of the main model variable as it appears in the file
            (e.g., 'temperature', 'temp').
        model_zcor_name : str
            The name of the model z-coordinate variable (e.g., 'zcor').
        obs_var_name : str
            The name of the Argo observation variable (e.g., 'temp', 'psal').
        max_levels : int
            The maximum number of vertical levels for padding the output arrays.
        model_data : xr.Dataset
            Single loaded model file dataset.

        Returns
        -------
        dict
            A dictionary containing the padded, collocated profiles:
            - "obs_depth": (n_profiles, max_levels)
            - "obs_var": (n_profiles, max_levels)
            - "model_var_interp": (n_profiles, max_levels)
        """

        # Get spatial weights (shape: [n_profiles, k_nearest])
        spatial_weights = inverse_distance_weights(dists, self.weight_power)
        n_profiles = argo_sub[self.obs_time_coord].size

        out_obs_depth = np.full((n_profiles, max_levels), np.nan)
        out_obs_var = np.full((n_profiles, max_levels), np.nan)
        out_model_var = np.full((n_profiles, max_levels), np.nan)

        def _adj_or_raw(ds, adj_key, raw_key):
            raw = ds[raw_key].values if raw_key in ds else None
            adj = ds[adj_key].values if adj_key in ds else None
            if adj is None:
                return raw
            if raw is None:
                return adj
            return np.where(~np.isnan(adj), adj, raw)

        argo_var_name_adj = f"{obs_var_name.upper()}_ADJUSTED"
        argo_var_name_raw = f"{obs_var_name.upper()}"
        argo_all_pres = _adj_or_raw(argo_sub, 'PRES_ADJUSTED', 'PRES')
        argo_all_var  = _adj_or_raw(argo_sub, argo_var_name_adj, argo_var_name_raw)
        argo_all_lats = argo_sub['LATITUDE'].values

        model_all_var = model_data[model_var_name]
        model_all_zcor = model_data[model_zcor_name]

        def _dim_of(da, *keys):
            for d in da.dims:
                ds = str(d).lower()
                if any(k in ds for k in keys):
                    return d
            return None

        _zcor_layer_dim = _dim_of(model_all_zcor, "vgrid", "layer", "s_rho")
        _zcor_node_dim  = _dim_of(model_all_zcor, "node")
        _var_layer_dim  = _dim_of(model_all_var,  "vgrid", "layer", "s_rho")
        _var_node_dim   = _dim_of(model_all_var,  "node")

        def _to_layers_node(da_sel, layer_dim, node_dim):
            """Return a (layers, k_nearest) numpy array from a selected slice
            whose dims are some order of (layer_dim, node_dim)."""
            if layer_dim is not None and node_dim is not None \
                    and layer_dim in da_sel.dims and node_dim in da_sel.dims:
                da_sel = da_sel.transpose(layer_dim, node_dim)
            return da_sel.values

        for i in tqdm(range(n_profiles), desc="Vertical Collocation"):
            argo_pres_i = argo_all_pres[i, :]
            argo_lat_i = argo_all_lats[i]

            if _HAS_GSW:
                argo_depth = gsw.z_from_p(argo_pres_i, argo_lat_i)
            else:
                argo_depth = argo_pres_i * -1.0197

            argo_var_i = argo_all_var[i, :]

            valid_argo = ~np.isnan(argo_depth) & ~np.isnan(argo_var_i)
            if not np.any(valid_argo):
                continue

            argo_depth_valid = argo_depth[valid_argo]
            argo_var_valid = argo_var_i[valid_argo]

            sort_idx_argo = np.argsort(argo_depth_valid)
            argo_depth_sorted = argo_depth_valid[sort_idx_argo]
            argo_var_sorted = argo_var_valid[sort_idx_argo]
            n_valid_levels = len(argo_depth_sorted)

            out_obs_depth[i, :n_valid_levels] = argo_depth_sorted
            out_obs_var[i, :n_valid_levels] = argo_var_sorted

            # 2. Get Model Data (Temporal Interp)
            node_indices = nodes[i, :]

            if self.temporal_interp:
                ib, ia, wts = time_args
                t_idx_b, t_idx_a, t_wt = ib[i], ia[i], wts[i]

                zcor_b = _to_layers_node(
                    model_all_zcor.isel(time=t_idx_b, node=node_indices),
                    _zcor_layer_dim, _zcor_node_dim)
                zcor_a = _to_layers_node(
                    model_all_zcor.isel(time=t_idx_a, node=node_indices),
                    _zcor_layer_dim, _zcor_node_dim)
                var_b = _to_layers_node(
                    model_all_var.isel(time=t_idx_b, node=node_indices),
                    _var_layer_dim, _var_node_dim)
                var_a = _to_layers_node(
                    model_all_var.isel(time=t_idx_a, node=node_indices),
                    _var_layer_dim, _var_node_dim)

                model_zcor_at_nodes = zcor_b * (1 - t_wt) + zcor_a * t_wt
                model_var_at_nodes = var_b * (1 - t_wt) + var_a * t_wt

            else: # Temporal nearest
                t_idx = time_args[i]
                model_zcor_at_nodes = _to_layers_node(
                    model_all_zcor.isel(time=t_idx, node=node_indices),
                    _zcor_layer_dim, _zcor_node_dim)
                model_var_at_nodes = _to_layers_node(
                    model_all_var.isel(time=t_idx, node=node_indices),
                    _var_layer_dim, _var_node_dim)

            # 3. Vertical-then-Horizontal Interpolation
            model_profiles_at_argo_depths = np.full((self.n_nearest, n_valid_levels), np.nan)
            for k in range(self.n_nearest):
                model_zcor_k = model_zcor_at_nodes[:, k]
                model_var_k = model_var_at_nodes[:, k]

                valid_model = ~np.isnan(model_zcor_k) & ~np.isnan(model_var_k)
                if not np.any(valid_model):
                    continue

                model_zcor_k_valid = model_zcor_k[valid_model]
                model_var_k_valid = model_var_k[valid_model]

                sort_idx_model = np.argsort(model_zcor_k_valid)
                model_zcor_k_sorted = model_zcor_k_valid[sort_idx_model]
                model_var_k_sorted = model_var_k_valid[sort_idx_model]

                model_profile_k_interp = np.interp(
                    argo_depth_sorted,
                    model_zcor_k_sorted,
                    model_var_k_sorted,
                    left=np.nan, right=np.nan
                )

                model_profiles_at_argo_depths[k, :] = model_profile_k_interp

            # 4. Spatial IDW
            weights_i = spatial_weights[i, :]

            with np.errstate(invalid='ignore'):
                profiles_T = model_profiles_at_argo_depths.T
                final_model_profile = np.nansum(profiles_T * weights_i, axis=1)
                norm_weights = np.nansum(
                    (~np.isnan(profiles_T)) * weights_i, axis=1
                )
                norm_weights[norm_weights == 0] = np.nan
                final_model_profile = final_model_profile / norm_weights

            out_model_var[i, :n_valid_levels] = final_model_profile

        return {
            "obs_depth": out_obs_depth,
            "obs_var": out_obs_var,
            "model_var_interp": out_model_var
        }

    def _get_obs_height(self, obs_sub: xr.Dataset) -> np.ndarray:
        """
        Extracts observation height/altitude from the dataset.

        Defaults to 0m (sea level) if not found, which is
        appropriate for Argo floats or satellites without height data.

        Parameters
        ----------
        obs_sub : xr.Dataset
            The subset of observation data.

        Returns
        -------
        np.ndarray
            An array of observation heights.
        """
        if 'height' in obs_sub:
            return obs_sub["height"].values
        if 'altitude' in obs_sub:
            return obs_sub["altitude"].values

        if isinstance(self.obs, ArgoData):
            return np.zeros_like(obs_sub["LONGITUDE"].values)

        _logger.warning("No 'height' or 'altitude' in obs data. "
                        "Defaulting to 0m for geocentric query.")
        try:
            return np.zeros_like(obs_sub["lon"].values)
        except KeyError:
            return np.zeros_like(obs_sub["LONGITUDE"].values)

    def _collocate_with_radius(self, obs_sub, m_var, time_args):
        """
        Perform 2D collocation using a spatial search radius.

        Parameters
        ----------
        obs_sub : xarray.Dataset
            Subset of satellite observations to collocate.
        m_var : xarray.DataArray
            Model variable data for the current time slice.
        time_args : tuple or np.ndarray
            Temporal indices or interpolation arguments.

        Returns
        -------
        dict
            Dictionary containing 2D collocated arrays.
        """

        model_var_name = self.model.model_dict['var']
        obs_var_name = self._obs_var_name(model_var_name)

        lons = obs_sub["lon"].values
        lats = obs_sub["lat"].values
        heights = self._get_obs_height(obs_sub)

        all_dists, all_nodes = self.locator.query_radius(
            lons, lats, heights, radius_m=self.search_radius
        )

        flat_nodes = []
        flat_ib, flat_ia, flat_wt = [], [], []
        obs_lens = []

        for i, nodes in enumerate(all_nodes):
            obs_lens.append(len(nodes))
            if len(nodes) == 0:
                continue

            if self.temporal_interp:
                ib, ia, wts = time_args
                flat_ib.extend([ib[i]] * len(nodes))
                flat_ia.extend([ia[i]] * len(nodes))
                flat_wt.extend([wts[i]] * len(nodes))
            else:
                flat_ib.extend([time_args[i]] * len(nodes))

            flat_nodes.extend(nodes)

        if not flat_nodes:
            n_obs = len(lons)
            nan_arr = np.full((n_obs, 1), np.nan)
            return {
                "model_var": nan_arr,
                "model_dpt": nan_arr,
                "dist_deltas": nan_arr,
                "node_idx": nan_arr,
                "model_var_weighted": np.full(n_obs, np.nan),
                "bias_raw": np.full(n_obs, np.nan),
                "bias_weighted": np.full(n_obs, np.nan),
            }

        if self.temporal_interp:
            m_vals, m_dpts = self._extract_model_values(
                m_var, (np.array(flat_ib),
                        np.array(flat_ia),
                        np.array(flat_wt)), np.array(flat_nodes)
            )
        else:
            m_vals, m_dpts = self._extract_model_values(
                m_var, np.array(flat_ib), np.array(flat_nodes)
            )

        def unflatten(arr, lens):
            return np.split(arr, np.cumsum(lens)[:-1])

        split_vals = unflatten(m_vals, obs_lens)
        split_dpts = unflatten(m_dpts, obs_lens)
        split_dists = unflatten(
            np.concatenate([np.array(d) for d in all_dists if len(d) > 0]), obs_lens
        )
        split_nodes = unflatten(np.array(flat_nodes), obs_lens)

        def pad(arrs):
            max_len = max((len(a) for a in arrs), default=1)
            return np.stack([
                np.pad(a, (0, max_len - len(a)), constant_values=np.nan) for a in arrs
            ])

        weights_list = [inverse_distance_weights(d[None, :], self.weight_power)[0]
                        if len(d) > 0 else np.array([np.nan])
                        for d in split_dists]

        # NaN-aware: a dry/missing node is left out and the other weights
        # renormalised (a plain nansum would bias the value low).
        weighted_vals = [_nan_weighted_mean(v[None, :], w[None, :])[0]
                         if len(v) > 0 else np.nan
                         for v, w in zip(split_vals, weights_list)]
        raw_means = [_nan_row_mean(v[None, :])[0] if len(v) > 0 else np.nan
                     for v in split_vals]

        return {
            "model_var": pad(split_vals),
            "model_dpt": pad(split_dpts),
            "dist_deltas": pad(split_dists),
            "node_idx": pad([a.astype(float) for a in split_nodes]),
            "model_var_weighted": np.array(weighted_vals),
            "bias_raw": np.array(raw_means) - obs_sub[obs_var_name].values,
            "bias_weighted": np.array(weighted_vals) - obs_sub[obs_var_name].values,
        }

    def _collocate_with_nearest(self, obs_sub, m_var, time_args):
        """
        Perform 2D collocation using k-nearest spatial search.

        Parameters
        ----------
        obs_sub : xarray.Dataset
            Subset of satellite observations to collocate.
        m_var : xarray.DataArray
            Model variable data for the current time slice.
        time_args : tuple or np.ndarray
            Temporal indices or interpolation arguments.

        Returns
        -------
        dict
            Dictionary containing 2D collocated arrays.
        """

        model_var_name = self.model.model_dict['var']
        obs_var_name = self._obs_var_name(model_var_name)

        lons = obs_sub["lon"].values
        lats = obs_sub["lat"].values
        heights = self._get_obs_height(obs_sub)

        dists, nodes = self.locator.query_nearest(
            lons, lats, heights, k=self.n_nearest
        )

        m_vals, m_dpts = self._extract_model_values(m_var, time_args, nodes)
        weights = inverse_distance_weights(dists, self.weight_power)
        # NaN-aware: a dry/missing node is left out and the other weights
        # renormalised, instead of making the whole value NaN.
        weighted = _nan_weighted_mean(m_vals, weights)

        return {
            "model_var": m_vals,
            "model_dpt": m_dpts,
            "dist_deltas": dists,
            "node_idx": nodes,
            "model_var_weighted": weighted,
            "bias_raw": _nan_row_mean(m_vals) - obs_sub[obs_var_name].values,
            "bias_weighted": weighted - obs_sub[obs_var_name].values,
        }

    def _extract_model_values(self,
                              m_var: xr.DataArray,
                              times_or_inds: Union[np.ndarray,
                                                   Tuple[np.ndarray,
                                                         np.ndarray,
                                                         np.ndarray]],
                              nodes: np.ndarray) -> Tuple[np.ndarray,
                                                           np.ndarray]:
        """
        Extract model variable values and corresponding depths at given times and nodes.
        (Used by 2D/Surface collocation)

        Parameters
        ----------
        m_var : xarray.DataArray
            Model variable to extract from
        times_or_inds : tuple or list
            Time indices or interpolation args (ib, ia, wts)
        nodes : np.ndarray
            Node indices of nearest spatial neighbors (can be 1D or 2D)

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Extracted model values and node depths
        """
        node_dim = None
        for dim in m_var.dims:
            if dim != 'time':
                node_dim = dim
                break
        if node_dim is None:
            raise ValueError("Could not find a spatial node dimension in model variable.")

        # (time, node) array, indexed with numpy: one fancy-indexing call
        # instead of an xarray .sel per observation.
        model_data = np.asarray(m_var.transpose('time', node_dim).values)
        depths = np.asarray(self.model.mesh_depth)
        nodes = np.asarray(nodes)
        if nodes.size == 0:
            k = nodes.shape[1] if nodes.ndim == 2 else 0
            return np.empty((0, k)), np.empty((0, k))
        nodes = nodes.astype(int)

        def per_obs(idx):
            # time index per observation, broadcast over its k nodes
            idx = np.asarray(idx, dtype=int)
            return idx[:, None] if nodes.ndim == 2 else idx

        if isinstance(times_or_inds, tuple):
            ib, ia, wts = times_or_inds
            w = np.asarray(wts, dtype=float)
            w = w[:, None] if nodes.ndim == 2 else w
            values = (model_data[per_obs(ib), nodes] * (1 - w)
                      + model_data[per_obs(ia), nodes] * w)
        else:
            values = model_data[per_obs(times_or_inds), nodes]

        return np.asarray(values, dtype=float), depths[nodes]

    def _coast_distance(self,
                        lats: np.ndarray,
                        lons: np.ndarray) -> np.ndarray:
        """
        Get distance to coast for given lat/lon points using optional dataset.

        Parameters
        ----------
        lats : array-like
            Latitudes of satellite observations
        lons : array-like
            Longitudes of satellite observations

        Returns
        -------
        np.ndarray
            Interpolated coastal distances, or NaNs if unavailable
        """
        if self.dist_coast is None:
            return np.full_like(lats, fill_value=np.nan, dtype=float)
        return self.dist_coast.sel(
            latitude=xr.DataArray(lats, dims="points"),
            longitude=xr.DataArray(lons, dims="points"),
            method="nearest",
        ).values
