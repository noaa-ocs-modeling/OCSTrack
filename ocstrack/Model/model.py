''' Module for handling the Model data '''

import logging
import os
import re
from typing import List, Optional, Tuple, Union

import numpy as np
import xarray as xr

from ocstrack.Model.seaice import freeboard_from_dataset


_logger = logging.getLogger(__name__)

def natural_sort_key(filename: str) -> List[Union[int, str]]:
    """
    Generate a key for natural sorting of filenames (e.g., file10 comes after file2).

    Parameters
    ----------
    filename : str
        Filename to generate sorting key for

    Returns
    -------
    List[Union[int, str]]
        List of numeric and string parts to be used for sorting
    """
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r'(\d+)', filename)]

def _parse_gr3_mesh(filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parse a SCHISM hgrid.gr3 mesh file to extract node coordinates and depth.

    Parameters
    ----------
    filepath : str
        Path to the hgrid.gr3 mesh file

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        Tuple of (lon, lat, depth) arrays for each mesh node

    Notes
    -----
    Assumes the hgrid.gr3 file contains node-based data with the expected format.
    This was added so we don't need OCSMesh as a requirement anymore.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        _ = f.readline()  # mesh name
        ne_np_line = f.readline()
        _n_elements, n_nodes = map(int, ne_np_line.strip().split())

        lons = np.empty(n_nodes)
        lats = np.empty(n_nodes)
        depths = np.empty(n_nodes)

        for i in range(n_nodes):
            parts = f.readline().strip().split()
            lons[i] = float(parts[1])
            lats[i] = float(parts[2])
            depths[i] = float(parts[3])

    return lons, lats, depths


def _read_node_subset(ds: xr.Dataset, node_dim: str, nodes,
                      max_gap: int = 2000) -> xr.Dataset:
    """Load only the given nodes of a lazily opened dataset, in their order.

    netCDF reads of scattered indices are very slow, so the sorted nodes are
    grouped into runs whose gaps are at most max_gap, each run is read as
    one contiguous block, and the nodes are picked from the blocks in
    memory. Memory is bounded by the blocks, never the full mesh.
    """
    nodes = np.asarray(nodes, dtype=int)
    order = np.unique(nodes)
    cuts = np.flatnonzero(np.diff(order) > max_gap) + 1
    parts = []
    for run in np.split(order, cuts):
        block = ds.isel({node_dim: slice(int(run[0]), int(run[-1]) + 1)}).load()
        parts.append(block.isel({node_dim: run - run[0]}))
    loaded = xr.concat(parts, dim=node_dim) if len(parts) > 1 else parts[0]
    # back to the requested order (np.unique sorted them)
    return loaded.isel({node_dim: np.searchsorted(order, nodes)})


def _check_time_overlap(times: np.ndarray,
                        start_date: np.datetime64,
                        end_date: np.datetime64,
                        filepath: str = "") -> bool:
    """
    Return True if *times* overlaps [start_date, end_date], False otherwise.

    Guards against empty time arrays that would cause an IndexError when
    accessed with times[-1] or times[0].

    Parameters
    ----------
    times : np.ndarray
        Array of datetime64 values decoded from a model file.
    start_date : np.datetime64
        Requested collocation start date.
    end_date : np.datetime64
        Requested collocation end date.
    filepath : str, optional
        File path used only for the warning message.

    Returns
    -------
    bool
        True if the file's time range overlaps the requested window.
    """
    if len(times) == 0:
        _logger.warning(
            "File %s contains no time records — skipping.", filepath
        )
        return False
    return bool(times[-1] >= start_date and times[0] <= end_date)


# SCHISM ice output (out2d_*.nc; iof_mice / iof_ice): tracer 1 = ice volume
# per unit area [m], 2 = concentration, 3 = snow volume per unit area [m].
SCHISM_ICE_VARS = {'vice': 'iceTracer_1', 'aice': 'iceTracer_2',
                   'vsno': 'iceTracer_3'}


class SCHISM:
    """
    SCHISM model interface

    Handles selection, filtering, and loading of model outputs from a SCHISM run directory.
    Also parses the model mesh (hgrid.gr3) for spatial queries.
    This assumes a run directory structure where:
    .
    ├── RunDir
        ├── hgrid.gr3
        ├── ...
        ├── outputs
            ├── out2d_*.nc
            └── *.nc

    Methods
    -------
    load_variable(path)
        Load model variable from a NetCDF file and extract surface layer if 3D
    """
    def __init__(self, rundir: str,
                 model_dict: dict,
                 start_date: np.datetime64,
                 end_date: np.datetime64,
                 output_subdir: str = "outputs"):
        """
        Initialize a SCHISM model run

        Parameters
        ----------
        rundir : str
            Path to the SCHISM model run directory
        model_dict : dict
            Dictionary with keys: 'startswith', 'var', 'var_type'
        start_date : np.datetime64
            Start of the time range for selecting model files
        end_date : np.datetime64
            End of the time range for selecting model files
        output_subdir : str, optional
            Name of the subdirectory containing output NetCDF files (default: "outputs")
        """
        self.rundir = rundir
        self.model_dict = model_dict
        self.start_date = np.datetime64(start_date)
        self.end_date = np.datetime64(end_date)
        self.output_dir = os.path.join(self.rundir, output_subdir)

        self._validate_model_dict()
        self._files = self._select_model_files()

        self._time = None

        self._mesh_path = os.path.join(self.rundir, 'hgrid.gr3')
        self._mesh_x, self._mesh_y, self._mesh_depth = _parse_gr3_mesh(self._mesh_path)

    def _validate_model_dict(self) -> None:
        """
        Ensure the model_dict contains all required keys.

        Raises
        ------
        ValueError
            If required keys are missing from model_dict
        """
        required_keys = ['startswith', 'var', 'var_type']
        missing = [k for k in required_keys if k not in self.model_dict]
        if missing:
            raise ValueError(f"Missing keys in model_dict: {missing}")

        valid_types = ['2D', '3D_Surface', '3D_Profile']
        var_type = self.model_dict['var_type']

        if var_type not in valid_types:
            raise ValueError(
                f"var_type must be one of {valid_types}, "
                f"but got '{var_type}'"
            )

        if var_type == '3D_Profile':
            profile_keys = ['zcor_var', 'zcor_startswith']
            missing_profile = [k for k in profile_keys if k not in self.model_dict]
            if missing_profile:
                raise ValueError(
                    f"For '3D_Profile', model_dict must also include: {missing_profile}"
                )

    def _select_model_files(self) -> List[str]:
        """
        Select NetCDF output files within the specified time range.

        Returns
        -------
        List[str]
            List of file paths to model outputs that overlap with the requested time window
        """
        if not os.path.isdir(self.output_dir):
            _logger.warning(f"Output directory {self.output_dir} does not exist.")
            return []

        all_files = [f for f in os.listdir(self.output_dir)
                     if os.path.isfile(os.path.join(self.output_dir, f))]
        all_files.sort(key=natural_sort_key)

        selected = []
        for fname in all_files:
            if not fname.startswith(self.model_dict['startswith']) or not fname.endswith(".nc"):
                continue

            fpath = os.path.join(self.output_dir, fname)
            try:
                with xr.open_dataset(fpath, decode_times=False) as ds:
                    if 'time' not in ds.variables:
                        continue
                    times = xr.decode_cf(ds[['time']])['time'].values
                    if _check_time_overlap(times, self.start_date,
                                           self.end_date, fpath):
                        selected.append(fpath)
            except (OSError, KeyError, ValueError) as e:
                _logger.warning(f"Error reading {fpath}: {e}")
                continue

        if not selected:
            _logger.warning(
                f"No files matched pattern in {self.output_dir}.\n"
                f"Make sure the model files fall within "
                f"{self.start_date} and {self.end_date}"
            )
        return selected

    def load_variable(self, path: str) -> xr.DataArray:
        """
        Load the specified variable from a model NetCDF file.

        Parameters
        ----------
        path : str
            Path to the NetCDF file to open

        Returns
        -------
        xr.DataArray
            The requested variable, surface-only if var_type is '3D_Surface'

        Notes
        -----
        For 3D variables, this method extracts the surface layer (last index of vertical layers).

        ``var = 'freeboard'`` is derived: the total freeboard of the ice
        floes (see ocstrack.Model.seaice) from SCHISM's ice tracers in the
        out2d files: iceTracer_1 (ice volume per area), iceTracer_2
        (concentration) and iceTracer_3 (snow volume per area), with the
        Icepack densities of the multi-class ice module. model_dict may
        override them ('ice_vars', 'rho_ice', 'rho_snow', 'rho_water',
        'min_conc').
        """
        _logger.info("Opening model file: %s", path)
        with xr.open_dataset(path) as ds:
            if self.model_dict['var'] == 'freeboard':
                return freeboard_from_dataset(
                    ds, SCHISM_ICE_VARS, self.model_dict).load()
            var = ds[self.model_dict['var']]

            # Check for the new '3D_Surface' type
            if self.model_dict.get('var_type') == '3D_Surface':
                _logger.info("Extracting surface layer from 3D variable.")
                var = var.isel(nSCHISM_vgrid_layers=-1)
        return var

    def load_3d_file_pair(self, f_main_path: str,
                          node_subset: Optional[np.ndarray] = None) -> xr.Dataset:
        """
        Loads a single 3D variable file and its matching z-coordinate file.

        This is the memory-efficient method for 3D collocation.

        Parameters
        ----------
        f_main_path : str
            The full path to the main variable file (e.g., "temperature_84.nc").
        node_subset : np.ndarray, optional
            Node indices to load (in this order); None loads every node. The
            'node' dimension of the result then follows node_subset.

        Returns
        -------
        xr.Dataset
            A single, in-memory dataset containing the 3D variable
            and its 'zcor' variable for the time steps in that file.
        """
        main_var = self.model_dict['var']
        main_startswith = self.model_dict['startswith']
        zcor_var = self.model_dict['zcor_var']
        zcor_startswith = self.model_dict['zcor_startswith']
        f_main_name = os.path.basename(f_main_path)

        # Construct the zcor filename
        file_suffix = f_main_name[len(main_startswith):]
        f_zcor_name = f"{zcor_startswith}{file_suffix}"
        f_zcor_path = os.path.join(self.output_dir, f_zcor_name)

        if not os.path.exists(f_zcor_path):
            _logger.error(f"Cannot find matching zcor file for {f_main_path}")
            _logger.error(f"Looked for: {f_zcor_path}")
            raise ValueError(f"Missing zcor file: {f_zcor_name}")

        try:
            ds_main = xr.open_dataset(f_main_path, engine='netcdf4')
            ds_zcor = xr.open_dataset(f_zcor_path, engine='netcdf4')

            # Keep only the essential variables
            ds_main = ds_main[[main_var]]
            ds_zcor = ds_zcor[[zcor_var]]

            # Merge
            ds_merged = xr.merge([ds_main, ds_zcor])

            # Normalise SCHISM New I/O dimension names
            rename_map = {}
            for dim in list(ds_merged.dims):
                if dim == 'nSCHISM_hgrid_node':
                    rename_map[dim] = 'node'
            if rename_map:
                ds_merged = ds_merged.rename(rename_map)

            # Slice by time (and nodes) *before* loading
            time_slice = slice(self.start_date, self.end_date)
            ds_sliced = ds_merged.sel(time=time_slice)
            if node_subset is not None:
                ds_sliced = _read_node_subset(ds_sliced, 'node', node_subset)
            else:
                ds_sliced.load()
            ds_main.close()
            ds_zcor.close()

            return ds_sliced

        except (OSError, KeyError, ValueError) as e:
            _logger.error(f"Error opening/merging {f_main_path} and {f_zcor_path}: {e}")
            raise

    @property
    def mesh_x(self) -> np.ndarray:
        """Return mesh longitudes."""
        return self._mesh_x

    @mesh_x.setter
    def mesh_x(self, new_mesh_x: Union[np.ndarray, list]):
        """Set mesh longitudes."""
        if len(new_mesh_x) != len(self.mesh_x):
            raise ValueError("New longitude array must match existing size.")
        self._mesh_x = new_mesh_x

    @property
    def mesh_y(self) -> np.ndarray:
        """Return mesh latitudes."""
        return self._mesh_y

    @mesh_y.setter
    def mesh_y(self, new_mesh_y: Union[np.ndarray, list]):
        """Set mesh latitudes."""
        if len(new_mesh_y) != len(self.mesh_y):
            raise ValueError("New latitude array must match existing size.")
        self._mesh_y = new_mesh_y

    @property
    def mesh_depth(self) -> np.ndarray:
        """Return mesh node depths."""
        return self._mesh_depth

    @property
    def files(self) -> List[str]:
        """Return the list of selected model output files."""
        return self._files

    @property
    def time(self) -> np.ndarray:
        """
        Return the concatenated time array for all selected files.

        The time array is cached after the first call.
        """
        if self._time is not None:
            return self._time
        if not self.files:
            return np.array([])

        all_times = []
        for fpath in self.files:
            try:
                with xr.open_dataset(fpath) as ds:
                    if 'time' in ds:
                        t = ds['time'].values
                        if not np.issubdtype(t.dtype, np.datetime64):
                            t = xr.decode_cf(ds[['time']])['time'].values
                        all_times.append(t)
            except (OSError, KeyError, ValueError) as e:
                print(f"Warning: Could not read time from {fpath}: {e}")

        if all_times:
            self._time = np.concatenate(all_times)
            self._time.sort()
        else:
            self._time = np.array([])

        return self._time


class ADCSWAN:
    """
    ADCIRC+SWAN model interface.

    Handles selection and loading of model outputs from a single ADCIRC+SWAN
    NetCDF file. This class locates a single file based on 'startswith' and
    validates its time range against the requested start/end dates.
    It reads mesh coordinates (x, y, depth) directly from this file.

    This class mimics the SCHISM interface for compatibility in the collocation
    workflow.
    """
    def __init__(self, rundir: str,
                 model_dict: dict,
                 start_date: np.datetime64,
                 end_date: np.datetime64,
                 **kwargs):
        """
        Initialize an ADCIRC+SWAN model run

        Parameters
        ----------
        rundir : str
            Path to the directory containing the model output NetCDF file
        model_dict : dict
            Dictionary with keys: 'startswith', 'var'.
        start_date : np.datetime64
            Start of the time range for validation and slicing (if needed)
        end_date : np.datetime64
            End of the time range for validation and slicing (if needed)
        **kwargs :
            Ignored. Added for interface compatibility with SCHISM.
        """
        self.rundir = rundir
        self.model_dict = model_dict
        self.start_date = np.datetime64(start_date)
        self.end_date = np.datetime64(end_date)

        self.output_dir = self.rundir

        self._validate_model_dict()
        self._files = self._select_model_files()

        if self._files:
            self._mesh_path = self._files[0]
            self._mesh_x, self._mesh_y, self._mesh_depth = self._load_mesh_data(self._mesh_path)
            _logger.info(f"ADC+SWAN mesh loaded from {self._mesh_path}")
        else:
            self._mesh_path = None
            self._mesh_x, self._mesh_y, self._mesh_depth = (np.array([]),
                                                            np.array([]),
                                                            np.array([]))
            _logger.warning("No ADC+SWAN file found, mesh could not be loaded.")

    def _validate_model_dict(self) -> None:
        """
        Ensure the model_dict contains all required keys.

        Raises
        ------
        ValueError
            If required keys are missing from model_dict, or if an
            optional ``var_type`` value is not recognised.
        """
        required_keys = ['startswith', 'var']
        missing = [k for k in required_keys if k not in self.model_dict]
        if missing:
            raise ValueError(f"Missing keys in model_dict: {missing}")

        valid_types = ['2D', '3D_Surface', '3D_Profile']
        var_type = self.model_dict.get('var_type')
        if var_type is not None and var_type not in valid_types:
            raise ValueError(
                f"var_type must be one of {valid_types}, "
                f"but got '{var_type}'"
            )

    def _load_mesh_data(self, filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Parse the ADC+SWAN NetCDF file to extract node coordinates and depth.
        """
        _logger.debug(f"Loading mesh data from {filepath}")
        try:
            with xr.open_dataset(filepath, drop_variables=['neta','nvel']) as ds:
                lons = ds['x'].load().values
                lats = ds['y'].load().values
                depths = ds['depth'].load().values
            return lons, lats, depths
        except (OSError, KeyError) as e:
            _logger.error(f"Failed to load mesh data from {filepath}: {e}")
            return np.array([]), np.array([]), np.array([])

    def _select_model_files(self) -> List[str]:
        """
        Select the ADCIRC+SWAN NetCDF output file and validate its time range.

        Returns
        -------
        List[str]
            A list containing the path to the model file, if found and valid.
            Otherwise, an empty list.
        """
        if not os.path.isdir(self.rundir):
            _logger.warning(f"Run directory {self.rundir} does not exist.")
            return []

        all_files = [f for f in os.listdir(self.rundir)
                     if os.path.isfile(os.path.join(self.rundir, f))]
        all_files.sort(key=natural_sort_key)

        file_pattern = self.model_dict['startswith']
        found_files = [f for f in all_files
                       if f.startswith(file_pattern) and f.endswith(".nc")]

        if not found_files:
            _logger.warning(f"No file found in {self.rundir} starting with '{file_pattern}'")
            return []

        if len(found_files) > 1:
            _logger.warning(f"Multiple files found matching '{file_pattern}'. "
                            f"Using the first one: {found_files[0]}")

        fpath = os.path.join(self.rundir, found_files[0])

        try:
            with xr.open_dataset(fpath, decode_times=False,
                                 drop_variables=['neta','nvel']) as ds:
                if 'time' not in ds.variables:
                    _logger.warning(f"File {fpath} has no 'time' variable. Skipping.")
                    return []

                times = xr.decode_cf(ds[['time']])['time'].values
                if not _check_time_overlap(times, self.start_date,
                                           self.end_date, fpath):
                    _logger.warning(
                        f"File {fpath} time range does not overlap with "
                        f"requested range ({self.start_date} to {self.end_date})."
                    )
                    return []
                return [fpath]

        except (OSError, KeyError, ValueError) as e:
            _logger.warning(f"Error reading {fpath}: {e}")
            return []

    def load_variable(self, path: str) -> xr.DataArray:
        """
        Load the specified variable from the model NetCDF file.

        Parameters
        ----------
        path : str
            Path to the NetCDF file to open

        Returns
        -------
        xr.DataArray
            The requested variable, sliced by time.
        """
        _logger.info("Opening model file: %s", path)
        try:
            ds = xr.open_dataset(path, drop_variables=['neta','nvel'])
            var = ds[self.model_dict['var']]

            time_slice = slice(self.start_date, self.end_date)
            var_sliced = var.sel(time=time_slice)

            var_loaded = var_sliced.load()
            ds.close()

            return var_loaded

        except KeyError:
            _logger.error(f"Variable '{self.model_dict['var']}' not found in {path}")
            ds.close()
            raise
        except OSError as e:
            _logger.error(f"Error loading variable from {path}: {e}")
            if 'ds' in locals():
                ds.close()
            raise

    @property
    def mesh_x(self) -> np.ndarray:
        """Return mesh longitudes."""
        return self._mesh_x

    @mesh_x.setter
    def mesh_x(self, new_mesh_x: Union[np.ndarray, list]):
        """Set mesh longitudes."""
        if len(new_mesh_x) != len(self.mesh_x):
            raise ValueError("New longitude array must match existing size.")
        self._mesh_x = np.asarray(new_mesh_x)

    @property
    def mesh_y(self) -> np.ndarray:
        """Return mesh latitudes."""
        return self._mesh_y

    @mesh_y.setter
    def mesh_y(self, new_mesh_y: Union[np.ndarray, list]):
        """Set mesh latitudes."""
        if len(new_mesh_y) != len(self.mesh_y):
            raise ValueError("New latitude array must match existing size.")
        self._mesh_y = np.asarray(new_mesh_y)

    @property
    def mesh_depth(self) -> np.ndarray:
        """Return mesh node depths."""
        return self._mesh_depth

    @property
    def files(self) -> List[str]:
        """Return the model file path (a list with 0 or 1 item)."""
        return self._files


class WW3:
    """
    WaveWatchIII (WW3) model interface.

    Handles selection, filtering, and loading of model outputs from a WW3 run directory.
    This assumes a run directory structure where:
    .
    ├── RunDir
        ├── yyyymmdd.hhmmss.out_grd.ww3.nc
        └── ...

    Methods
    -------
    load_variable(path)
        Load model variable from a NetCDF file
    """
    def __init__(self, rundir: str,
                 model_dict: dict,
                 start_date: np.datetime64,
                 end_date: np.datetime64):
        """
        Initialize a WW3 model run

        Parameters
        ----------
        rundir : str
            Path to the WW3 model run directory
        model_dict : dict
            Dictionary with keys: 'var', 'var_type'
        start_date : np.datetime64
            Start of the time range for selecting model files
        end_date : np.datetime64
            End of the time range for selecting model files
        """
        self.rundir = rundir
        self.model_dict = model_dict
        self.start_date = np.datetime64(start_date)
        self.end_date = np.datetime64(end_date)
        self.output_dir = self.rundir

        self._time = None

        self._validate_model_dict()
        self._files = self._select_model_files()

        if self._files:
            self._mesh_path = self._files[0]
            self._mesh_x, self._mesh_y, self._mesh_depth = self._load_mesh_data(self._mesh_path)
            _logger.info(f"WW3 mesh loaded from {self._mesh_path}")
        else:
            self._mesh_path = None
            self._mesh_x, self._mesh_y, self._mesh_depth = (np.array([]),
                                                            np.array([]),
                                                            np.array([]))
            _logger.warning("No WW3 file found, mesh could not be loaded.")

    def _validate_model_dict(self) -> None:
        """
        Ensure the model_dict contains all required keys.

        Raises
        ------
        ValueError
            If required keys are missing from model_dict, or if an
            optional ``var_type`` value is not recognised.
        """
        required_keys = ['var']
        missing = [k for k in required_keys if k not in self.model_dict]
        if missing:
            raise ValueError(f"Missing keys in model_dict: {missing}")

        valid_types = ['2D', '3D_Surface', '3D_Profile']
        var_type = self.model_dict.get('var_type')
        if var_type is not None and var_type not in valid_types:
            raise ValueError(
                f"var_type must be one of {valid_types}, "
                f"but got '{var_type}'"
            )

    def _select_model_files(self) -> List[str]:
        """
        Select NetCDF output files within the specified time range.

        Returns
        -------
        List[str]
            List of file paths to model outputs that overlap with the requested time window
        """
        if not os.path.isdir(self.output_dir):
            _logger.warning(f"Output directory {self.output_dir} does not exist.")
            return []

        all_files = [f for f in os.listdir(self.output_dir)
                     if f.endswith(".out_grd.ww3.nc")]
        all_files.sort()

        selected = []
        for fname in all_files:
            fpath = os.path.join(self.output_dir, fname)
            try:
                with xr.open_dataset(fpath, decode_times=False) as ds:
                    if 'time' not in ds.variables:
                        continue
                    times = xr.decode_cf(ds[['time']])['time'].values
                    if _check_time_overlap(times, self.start_date,
                                           self.end_date, fpath):
                        selected.append(fpath)
            except (OSError, KeyError, ValueError) as e:
                _logger.warning(f"Error reading {fpath}: {e}")
                continue

        if not selected:
            _logger.warning(
                f"No files matched pattern in {self.output_dir}.\n"
                f"Make sure the model files fall within "
                f"{self.start_date} and {self.end_date}"
            )
        return selected

    def _load_mesh_data(self, filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Parse the WW3 NetCDF file to extract node coordinates.
        Depth is not available in WW3 output, so it is returned as an array of NaNs.
        """
        _logger.debug(f"Loading mesh data from {filepath}")
        try:
            with xr.open_dataset(filepath) as ds:
                lons = ds['lon'].load().values.squeeze()
                lats = ds['lat'].load().values.squeeze()
                depths = np.full_like(lons, np.nan)
            return lons, lats, depths
        except (OSError, KeyError) as e:
            _logger.error(f"Failed to load mesh data from {filepath}: {e}")
            return np.array([]), np.array([]), np.array([])

    def load_variable(self, path: str) -> xr.DataArray:
        """
        Load the specified variable from a model NetCDF file.

        Parameters
        ----------
        path : str
            Path to the NetCDF file to open

        Returns
        -------
        xr.DataArray
            The requested variable, sliced by time.
        """
        _logger.info("Opening model file: %s", path)
        try:
            ds = xr.open_dataset(path)
            var = ds[self.model_dict['var']]
            if 'ny' in var.dims:
                var = var.squeeze('ny')
            time_slice = slice(self.start_date, self.end_date)
            var_sliced = var.sel(time=time_slice)
            var_loaded = var_sliced.load()
            ds.close()
            return var_loaded
        except KeyError:
            _logger.error(f"Variable '{self.model_dict['var']}' not found in {path}")
            ds.close()
            raise
        except OSError as e:
            _logger.error(f"Error loading variable from {path}: {e}")
            if 'ds' in locals():
                ds.close()
            raise

    @property
    def mesh_x(self) -> np.ndarray:
        """Return mesh longitudes."""
        return self._mesh_x

    @mesh_x.setter
    def mesh_x(self, new_mesh_x: Union[np.ndarray, list]):
        """Set mesh longitudes."""
        if len(new_mesh_x) != len(self.mesh_x):
            raise ValueError("New longitude array must match existing size.")
        self._mesh_x = np.asarray(new_mesh_x)

    @property
    def mesh_y(self) -> np.ndarray:
        """Return mesh latitudes."""
        return self._mesh_y

    @mesh_y.setter
    def mesh_y(self, new_mesh_y: Union[np.ndarray, list]):
        """Set mesh latitudes."""
        if len(new_mesh_y) != len(self.mesh_y):
            raise ValueError("New latitude array must match existing size.")
        self._mesh_y = np.asarray(new_mesh_y)

    @property
    def mesh_depth(self) -> np.ndarray:
        """Return mesh node depths."""
        return self._mesh_depth

    @property
    def files(self) -> List[str]:
        """Return the list of selected model output files."""
        return self._files

    @property
    def time(self) -> np.ndarray:
        """
        Return the concatenated time array for all selected files.

        The time array is cached after the first call.
        """
        if self._time is not None:
            return self._time
        if not self.files:
            return np.array([])

        all_times = []
        for fpath in self.files:
            try:
                with xr.open_dataset(fpath) as ds:
                    if 'time' in ds:
                        t = ds['time'].values
                        if not np.issubdtype(t.dtype, np.datetime64):
                            t = xr.decode_cf(ds[['time']])['time'].values
                        all_times.append(t)
            except (OSError, KeyError, ValueError) as e:
                print(f"Warning: Could not read time from {fpath}: {e}")

        if all_times:
            self._time = np.concatenate(all_times)
            self._time.sort()
        else:
            self._time = np.array([])

        return self._time


def stretching(Vstretching, theta_s, theta_b, hc, N, kgrid):
    # pylint: disable=invalid-name,too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    # pylint: disable=unused-argument,unused-variable
    """
     STRETCHING:  Compute ROMS vertical coordinate stretching function

     [s,C]=stretching(Vstretching, theta_s, theta_b, hc, N, kgrid, report)

     Given vertical terrain-following vertical stretching parameters, this
     routine computes the vertical stretching function used in ROMS vertical
     coordinate transformation. Check the following link for details:

        https://www.myroms.org/wiki/index.php/Vertical_S-coordinate

     On Input:

        Vstretching   Vertical stretching function:
                        Vstretching = 1,  original (Song and Haidvogel, 1994)
                        Vstretching = 2,  A. Shchepetkin (UCLA-ROMS, 2005)
                        Vstretching = 3,  R. Geyer BBL refinement
                        Vstretching = 4,  A. Shchepetkin (UCLA-ROMS, 2010)
        theta_s       S-coordinate surface control parameter (scalar)
        theta_b       S-coordinate bottom control parameter (scalar)
        hc            Width (m) of surface or bottom boundary layer in which
                        higher vertical resolution is required during
                        stretching (scalar)
        N             Number of vertical levels (scalar)
        kgrid         Depth grid type logical switch:
                        kgrid = 0,        function at vertical RHO-points
                        kgrid = 1,        function at vertical W-points
     On Output:

        s             S-coordinate independent variable, [-1 <= s <= 0] at
                        vertical RHO- or W-points (vector)
        C             Nondimensional, monotonic, vertical stretching function,
                        C(s), 1D array, [-1 <= C(s) <= 0]

    """
    s=[]
    C=[]

    Np=N+1

    if Vstretching == 1:
        ds = 1.0/N
        if kgrid == 1:
            Nlev = Np
            lev  = np.linspace(0.0,N,Np)
            s    = (lev-N)*ds
        else:
            Nlev = N
            lev  = np.linspace(1.0,N,Np)-0.5
            s    = (lev-N)*ds
        if theta_s > 0:
            Ptheta = np.sinh(theta_s*s)/np.sinh(theta_s)
            Rtheta = np.tanh(theta_s*(s+0.5))/(2.0*np.tanh(0.5*theta_s))-0.5
            C      = (1.0-theta_b)*Ptheta+theta_b*Rtheta
        else:
            C=s

    if Vstretching==2:
        alfa = 1.0
        beta = 1.0
        ds   = 1.0/N
        if kgrid == 1:
            Nlev = Np
            lev  = np.linspace(0.0,N,Np)
            s    = (lev-N)*ds
        else:
            Nlev = N
            lev  = np.linspace(1.0,N,Np)-0.5
            s    = (lev-N)*ds
        if theta_s > 0:
            Csur = (1.0-np.cosh(theta_s*s))/(np.cosh(theta_s)-1.0)
            if theta_b > 0:
                Cbot   = -1.0+np.sinh(theta_b*(s+1.0))/np.sinh(theta_b)
                weigth = (s + 1.0) ** alfa * (
                    1.0 + (alfa / beta) * (1.0 - (s + 1.0) ** beta)
                )
                C      = weigth*Csur+(1.0-weigth)*Cbot
            else:
                C=Csur
        else:
            C=s

    if Vstretching==3:
        ds   = 1.0/N
        if kgrid == 1:
            Nlev = Np
            lev  = np.linspace(0.0,N,Np)
            s    = (lev-N)*ds
        else:
            Nlev = N
            lev  = np.linspace(1.0,N,Np)-0.5
            s    = (lev-N)*ds
        if theta_s > 0:
            exp_s = theta_s
            exp_b = theta_b
            alpha = 3
            Cbot  = np.log(np.cosh(alpha*(s+1.0)**exp_b))/np.log(np.cosh(alpha))-1.0
            Csur  = -np.log(np.cosh(alpha*abs(s)**exp_s))/np.log(np.cosh(alpha))
            weight= (1-np.tanh( alpha*(s+0.5)))/2.0
            C     = weight*Cbot+(1.0-weight)*Csur
        else:
            C=s

    if Vstretching == 4:
        ds   = 1.0/N
        if kgrid == 1:
            Nlev = Np
            lev  = np.linspace(0.0,N,Np)
            s    = (lev-N)*ds
        else:
            Nlev = N
            lev  = np.linspace(1.0,N,Np)-0.5
            s    = (lev-N)*ds
        if theta_s > 0:
            Csur = (1.0-np.cosh(theta_s*s))/(np.cosh(theta_s)-1.0)
        else:
            Csur = -s**2
        if theta_b > 0:
            Cbot = (np.exp(theta_b*Csur)-1.0)/(1.0-np.exp(-theta_b))
            C    = Cbot
        else:
            C    = Csur

    return (s,C)


def set_depth(Vtransform, Vstretching, theta_s, theta_b, hc, N, igrid, h, zeta):
    # pylint: disable=invalid-name,too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    """
     Given a bathymetry (h), free-surface (zeta) and terrain-following
     parameters, this function computes the 3D depths for the requested
     C-grid location.
    """
    Np      = N+1
    Lp,Mp   = np.shape(h)
    L       = Lp-1
    M       = Mp-1
    if igrid==5:
        z   = np.empty((Lp,Mp,Np))
    else:
        z   = np.empty((Lp,Mp,N))

    if igrid == 5:
        kgrid=1
    else:
        kgrid=0

    s,C = stretching(Vstretching, theta_s, theta_b, hc, N, kgrid)

    if igrid==1:
        hr    = h
        zetar = zeta
    elif igrid==2:
        hp    = 0.25*(h[0:L,0:M]+h[1:Lp,0:M]+h[0:L,1:Mp]+h[1:Lp,1:Mp])
        zetap = 0.25*(zeta[0:L,0:M]+zeta[1:Lp,0:M]+zeta[0:L,1:Mp]+zeta[1:Lp,1:Mp])
    elif igrid==3:
        hu    = 0.5*(h[0:L,0:Mp]+h[1:Lp,0:Mp])
        zetau = 0.5*(zeta[0:L,0:Mp]+zeta[1:Lp,0:Mp])
    elif igrid==4:
        hv    = 0.5*(h[0:Lp,0:M]+h[0:Lp,1:Mp])
        zetav = 0.5*(zeta[0:Lp,0:M]+zeta[0:Lp,1:Mp])
    elif igrid==5:
        hr    = h
        zetar = zeta

    if Vtransform == 1:
        if igrid==1:
            for k in range(0,N):
                z0 = (s[k]-C[k])*hc + C[k]*hr
                z[:,:,k] = z0 + zetar*(1.0 + z0/hr)
        elif igrid==2:
            for k in range(0,N):
                z0 = (s[k]-C[k])*hc + C[k]*hp
                z[:,:,k] = z0 + zetap*(1.0 + z0/hp)
        elif igrid==3:
            for k in range(0,N):
                z0 = (s[k]-C[k])*hc + C[k]*hu
                z[:,:,k] = z0 + zetau*(1.0 + z0/hu)
        elif igrid==4:
            for k in range(0,N):
                z0 = (s[k]-C[k])*hc + C[k]*hv
                z[:,:,k] = z0 + zetav*(1.0 + z0/hv)
        elif igrid==5:
            z[:,:,0] = -hr
            for k in range(0,Np):
                z0 = (s[k]-C[k])*hc + C[k]*hr
                z[:,:,k] = z0 + zetar*(1.0 + z0/hr)
    elif Vtransform==2:
        if igrid==1:
            for k in range(0,N):
                z0 = (hc*s[k]+C[k]*hr)/(hc+hr)
                z[:,:,k] = zetar+(zeta+hr)*z0
        elif igrid==2:
            for k in range(0,N):
                z0 = (hc*s[k]+C[k]*hp)/(hc+hp)
                z[:,:,k] = zetap+(zetap+hp)*z0
        elif igrid==3:
            for k in range(0,N):
                z0 = (hc*s[k]+C[k]*hu)/(hc+hu)
                z[:,:,k] = zetau+(zetau+hu)*z0
        elif igrid==4:
            for k in range(0,N):
                z0 = (hc*s[k]+C[k]*hv)/(hc+hv)
                z[:,:,k] = zetav+(zetav+hv)*z0
        elif igrid==5:
            for k in range(0,Np):
                z0 = (hc*s[k]+C[k]*hr)/(hc+hr)
                z[:,:,k] = zetar+(zetar+hr)*z0

    return z


class ROMS:
    """
    ROMS model interface.
    """
    def __init__(self, rundir: str, model_dict: dict,
                 start_date: np.datetime64, end_date: np.datetime64):
        self.rundir = rundir
        self.model_dict = model_dict
        self.start_date = np.datetime64(start_date)
        self.end_date = np.datetime64(end_date)
        self.output_dir = os.path.join(self.rundir, "HIS")

        self._time = None
        self.Vtransform = None
        self.Vstretching = None
        self.theta_s = None
        self.theta_b = None
        self.hc = None
        self.N = None
        self.grdname = None

        self._parse_ocean_in()
        self._validate_model_dict()
        self._files = self._select_model_files()
        self._load_mesh_data()

    def _parse_ocean_in(self):
        """Parse the ocean.in file to get vertical coordinate parameters."""
        ocean_in_path = os.path.join(self.rundir, "ocean.in")
        if not os.path.exists(ocean_in_path):
            raise FileNotFoundError("ocean.in not found in the run directory.")

        with open(ocean_in_path, "r", encoding='utf-8') as f:
            for line in f:
                sline = line.strip()
                if not sline or sline.startswith("!"):
                    continue

                line_no_comment = sline.split("!")[0]
                parts = line_no_comment.replace("==", "=").split("=")
                if len(parts) != 2:
                    continue

                keyword = parts[0].strip()
                value_str = parts[1].strip()

                if keyword == "Vtransform":
                    self.Vtransform = int(float(value_str.replace("d", "e")))
                elif keyword == "Vstretching":
                    self.Vstretching = int(float(value_str.replace("d", "e")))
                elif keyword == "THETA_S":
                    self.theta_s = float(value_str.replace("d", "e"))
                elif keyword == "THETA_B":
                    self.theta_b = float(value_str.replace("d", "e"))
                elif keyword == "TCLINE":
                    self.hc = float(value_str.replace("d", "e"))
                elif keyword == "N":
                    self.N = int(float(value_str.replace("d", "e")))
                elif keyword == "GRDNAME":
                    self.grdname = value_str

    def _validate_model_dict(self) -> None:
        """
        Ensure the model_dict contains all required keys.

        Raises
        ------
        ValueError
            If required keys are missing from model_dict, or if
            ``var_type`` is not a recognised value.
        """
        required_keys = ['var', 'var_type']
        missing = [k for k in required_keys if k not in self.model_dict]
        if missing:
            raise ValueError(f"Missing keys in model_dict: {missing}")

        valid_types = ['2D', '3D_Surface', '3D_Profile']
        var_type = self.model_dict['var_type']
        if var_type not in valid_types:
            raise ValueError(
                f"var_type must be one of {valid_types}, "
                f"but got '{var_type}'"
            )

    def _select_model_files(self):
        """Select model files."""
        if not os.path.isdir(self.output_dir):
            _logger.warning(f"Output directory {self.output_dir} does not exist.")
            return []

        all_files = [f for f in os.listdir(self.output_dir)
                     if f.startswith("roms_his_") and f.endswith(".nc")]
        all_files.sort(key=natural_sort_key)

        selected = []
        for fname in all_files:
            fpath = os.path.join(self.output_dir, fname)
            try:
                with xr.open_dataset(fpath, decode_times=False) as ds:
                    if 'ocean_time' not in ds.variables:
                        continue
                    times = xr.decode_cf(ds[['ocean_time']])['ocean_time'].values
                    if _check_time_overlap(times, self.start_date,
                                           self.end_date, fpath):
                        selected.append(fpath)
            except (OSError, KeyError, ValueError) as exception:
                _logger.warning("Error reading %s: %s", fpath, exception)
                continue
        return selected

    def _load_mesh_data(self):
        """Load mesh data."""
        grid_file = self.grdname

        if grid_file and os.path.exists(grid_file):
            with xr.open_dataset(grid_file) as ds:
                self._mesh_x = ds['lon_rho'].values.flatten()
                self._mesh_y = ds['lat_rho'].values.flatten()
                self.h = ds['h'].values
        else:
            if not self.files:
                self._mesh_x, self._mesh_y, self.h = None, None, None
                return

            grid_file_attr = None
            with xr.open_dataset(self.files[0]) as ds:
                if 'grd_file' in ds.attrs:
                    grid_file_attr = ds.attrs['grd_file']

            if grid_file_attr and os.path.exists(grid_file_attr):
                with xr.open_dataset(grid_file_attr) as ds:
                    self._mesh_x = ds['lon_rho'].values.flatten()
                    self._mesh_y = ds['lat_rho'].values.flatten()
                    self.h = ds['h'].values
            else:
                with xr.open_dataset(self.files[0]) as ds:
                    self._mesh_x = ds['lon_rho'].values.flatten()
                    self._mesh_y = ds['lat_rho'].values.flatten()
                    self.h = ds['h'].values

    def load_3d_file_pair(self, f_main_path: str):
        """Load 3D file pair."""
        main_var = self.model_dict['var']
        zcor_var = self.model_dict.get('zcor_var', 'z_rho')

        with xr.open_dataset(f_main_path) as ds:
            main_var_data = ds[main_var]
            zeta_da = ds['zeta']

            z_rho_shape = (
                len(zeta_da['ocean_time']),
                self.N,
                self.h.shape[0],
                self.h.shape[1]
            )
            z_rho_all = np.empty(z_rho_shape)

            for t_idx in range(len(zeta_da['ocean_time'])):
                zeta_t = zeta_da.isel(ocean_time=t_idx).values
                z_rho_t = set_depth(
                    self.Vtransform,
                    self.Vstretching,
                    self.theta_s,
                    self.theta_b,
                    self.hc,
                    self.N,
                    1,
                    self.h,
                    zeta_t,
                )
                z_rho_all[t_idx, :, :, :] = np.transpose(z_rho_t, (2, 0, 1))

            ds_out = xr.Dataset(
                {
                    main_var: main_var_data,
                    zcor_var: (('ocean_time', 's_rho', 'eta_rho', 'xi_rho'), z_rho_all)
                },
                coords=ds.coords
            )
            ds_out = ds_out.stack(node=('eta_rho', 'xi_rho'))
            ds_out = ds_out.rename({'ocean_time': 'time'})
            return ds_out

    @property
    def mesh_x(self):
        """Return mesh longitudes."""
        return self._mesh_x

    @property
    def mesh_y(self):
        """Return mesh latitudes."""
        return self._mesh_y

    @property
    def files(self):
        """Return the list of selected model output files."""
        return self._files

    @property
    def time(self):
        """Return the concatenated time array for all selected files."""
        if self._time is not None:
            return self._time
        if not self.files:
            return np.array([])

        all_times = []
        for fpath in self.files:
            try:
                with xr.open_dataset(fpath) as ds:
                    if 'ocean_time' in ds:
                        t = ds['ocean_time'].values
                        if not np.issubdtype(t.dtype, np.datetime64):
                            t = xr.decode_cf(ds[['ocean_time']])['ocean_time'].values
                        all_times.append(t)
            except (OSError, KeyError, ValueError) as exception:
                print(f"Warning: Could not read time from {fpath}: {exception}")

        if all_times:
            self._time = np.concatenate(all_times)
            self._time.sort()
        else:
            self._time = np.array([])

        return self._time


class UFS_SCHISM:
    """
    UFS-SCHISM (old I/O) model interface.

    Handles selection and loading of model outputs from a UFS-SCHISM run
    that uses the legacy combined output format (``schout_N.nc``).  In this
    format **every variable** — including 2-D surface fields, 3-D profiles,
    and the z-coordinate (``zcor``) — lives in a single file, so no file
    pairing is required.

    Key differences from the new-I/O ``SCHISM`` class
    --------------------------------------------------
    * Files are named ``schout_1.nc``, ``schout_2.nc``, …
    * Mesh coordinates (lon, lat, depth) are embedded in the output files;
      no external ``hgrid.gr3`` is read.
    * Array dimension order for 3-D variables is
      ``(time, nSCHISM_hgrid_node, nSCHISM_vgrid_layers)`` — node axis
      comes *before* the vertical axis.
    * ``zcor`` lives in the same file as all other variables.
    * Dry/missing values are flagged with ``9.96921e+36``; these are
      replaced with ``NaN`` on load.

    Expected run-directory layout::

        RunDir/
        └── outputs/
            ├── schout_1.nc
            ├── schout_2.nc
            └── ...

    Parameters
    ----------
    rundir : str
        Path to the UFS-SCHISM run directory.
    model_dict : dict
        Must contain at minimum:

        * ``'var'`` – variable name to load (e.g. ``'elev'``, ``'temp'``,
          ``'salt'``).
        * ``'var_type'`` – one of ``'2D'``, ``'3D_Surface'``,
          ``'3D_Profile'``.

        For ``'3D_Profile'`` the ``'zcor_var'`` key is optional and
        defaults to ``'zcor'`` (the standard old-I/O name).
    start_date : np.datetime64
        Start of the time range for selecting model files.
    end_date : np.datetime64
        End of the time range for selecting model files.
    output_subdir : str, optional
        Name of the subdirectory containing the output files
        (default: ``'outputs'``).
    missing_value : float, optional
        Fill value used by SCHISM old I/O (default: ``9.96921e+36``).
        Values larger than ``missing_value * 0.9`` are replaced with
        ``NaN`` on load to tolerate minor floating-point differences.

    Methods
    -------
    load_variable(path)
        Load the requested 2-D or surface variable from a single
        ``schout_N.nc`` file.  Returns an ``xr.DataArray`` with the
        spatial node axis named ``'node'``.
    load_3d_file_pair(path)
        For ``'3D_Profile'`` collocation.  Loads the main variable and
        ``zcor`` from the *same* file and returns a merged
        ``xr.Dataset`` with fill values masked and the node dimension
        renamed to ``'node'``.
    """

    def __init__(
        self,
        rundir: str,
        model_dict: dict,
        start_date: np.datetime64,
        end_date: np.datetime64,
        output_subdir: str = "outputs",
        missing_value: float = 9.96921e+36,
    ) -> None:
        self.rundir = rundir
        self.model_dict = model_dict
        self.start_date = np.datetime64(start_date)
        self.end_date = np.datetime64(end_date)
        self.output_dir = os.path.join(self.rundir, output_subdir)
        # Use 90 % of the fill value as the masking threshold so that
        # minor floating-point differences do not slip through.
        self._fill_threshold = missing_value * 0.9

        self._time: Optional[np.ndarray] = None

        self._validate_model_dict()
        self._files = self._select_model_files()
        self._load_mesh_from_files()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_model_dict(self) -> None:
        """
        Ensure the model_dict contains all required keys.

        Raises
        ------
        ValueError
            If required keys are missing or ``var_type`` is not
            a recognised value.
        """
        required = ['var', 'var_type']
        missing = [k for k in required if k not in self.model_dict]
        if missing:
            raise ValueError(f"Missing keys in model_dict: {missing}")

        valid_types = ['2D', '3D_Surface', '3D_Profile']
        var_type = self.model_dict['var_type']
        if var_type not in valid_types:
            raise ValueError(
                f"var_type must be one of {valid_types}, got '{var_type}'"
            )

    # ------------------------------------------------------------------
    # File selection
    # ------------------------------------------------------------------

    def _select_model_files(self) -> List[str]:
        """
        Discover and return ``schout_N.nc`` files whose time ranges
        overlap with ``[start_date, end_date]``.

        Returns
        -------
        List[str]
            Naturally sorted list of matching file paths.
        """
        if not os.path.isdir(self.output_dir):
            _logger.warning(
                "Output directory %s does not exist.", self.output_dir
            )
            return []

        all_files = [
            f for f in os.listdir(self.output_dir)
            if f.startswith("schout_") and f.endswith(".nc")
        ]
        all_files.sort(key=natural_sort_key)

        selected = []
        for fname in all_files:
            fpath = os.path.join(self.output_dir, fname)
            try:
                with xr.open_dataset(fpath, decode_times=False) as ds:
                    if 'time' not in ds.variables:
                        continue
                    times = xr.decode_cf(ds[['time']])['time'].values
                    if _check_time_overlap(times, self.start_date,
                                           self.end_date, fpath):
                        selected.append(fpath)
            except (OSError, KeyError, ValueError) as exc:
                _logger.warning("Error reading %s: %s", fpath, exc)

        if not selected:
            _logger.warning(
                "No schout_*.nc files found in %s within %s – %s.",
                self.output_dir, self.start_date, self.end_date,
            )
        return selected

    # ------------------------------------------------------------------
    # Mesh loading
    # ------------------------------------------------------------------

    def _load_mesh_from_files(self) -> None:
        """
        Read node coordinates and depth from the first available output
        file.  These variables are embedded in every ``schout_N.nc``.
        """
        if not self._files:
            _logger.warning(
                "No files available; mesh coordinates cannot be loaded."
            )
            self._mesh_x = np.array([])
            self._mesh_y = np.array([])
            self._mesh_depth = np.array([])
            return

        try:
            with xr.open_dataset(self._files[0]) as ds:
                self._mesh_x = ds['SCHISM_hgrid_node_x'].values
                self._mesh_y = ds['SCHISM_hgrid_node_y'].values
                self._mesh_depth = ds['depth'].values
            _logger.info(
                "UFS_SCHISM mesh loaded: %d nodes from %s.",
                len(self._mesh_x), self._files[0],
            )
        except (OSError, KeyError) as exc:
            _logger.error(
                "Failed to load mesh from %s: %s", self._files[0], exc
            )
            self._mesh_x = np.array([])
            self._mesh_y = np.array([])
            self._mesh_depth = np.array([])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _mask_fill(self, da: xr.DataArray) -> xr.DataArray:
        """Replace SCHISM old-I/O fill values with NaN."""
        return da.where(da < self._fill_threshold)

    @staticmethod
    def _rename_node_dim(obj: Union[xr.DataArray, xr.Dataset]
                         ) -> Union[xr.DataArray, xr.Dataset]:
        """
        Rename ``nSCHISM_hgrid_node`` → ``node`` so the collocation
        engine always finds the spatial axis under the same name.
        """
        rename_map = {}
        if 'nSCHISM_hgrid_node' in obj.dims:
            rename_map['nSCHISM_hgrid_node'] = 'node'
        return obj.rename(rename_map) if rename_map else obj

    # ------------------------------------------------------------------
    # Public loading interface
    # ------------------------------------------------------------------

    def load_variable(self, path: str) -> xr.DataArray:
        """
        Load the requested variable from a single ``schout_N.nc`` file.

        For ``'3D_Surface'`` variables the top (last) vertical layer is
        extracted automatically.

        Parameters
        ----------
        path : str
            Full path to the ``schout_N.nc`` file.

        Returns
        -------
        xr.DataArray
            The variable, time-sliced to ``[start_date, end_date]``,
            fill values replaced by NaN, and the node dimension renamed
            to ``'node'``.

        Raises
        ------
        KeyError
            If the requested variable is not present in the file.
        OSError
            If the file cannot be opened.
        """
        _logger.info("Opening UFS_SCHISM file: %s", path)
        var_name = self.model_dict['var']
        var_type = self.model_dict['var_type']

        with xr.open_dataset(path) as ds:
            if var_name not in ds:
                raise KeyError(
                    f"Variable '{var_name}' not found in {path}. "
                    f"Available: {list(ds.data_vars)}"
                )
            da = ds[var_name].sel(
                time=slice(self.start_date, self.end_date)
            ).load()

        da = self._mask_fill(da)
        da = self._rename_node_dim(da)

        if var_type == '3D_Surface':
            # Old I/O dim order after rename: (time, node, nSCHISM_vgrid_layers)
            # Surface = last layer index
            layer_dim = next(
                (d for d in da.dims if d not in ('time', 'node')),
                None,
            )
            if layer_dim is not None:
                _logger.info(
                    "Extracting surface layer (last index of '%s').",
                    layer_dim,
                )
                da = da.isel({layer_dim: -1})

        return da

    def load_3d_file_pair(self, path: str,
                          node_subset: Optional[np.ndarray] = None) -> xr.Dataset:
        """
        Load a 3-D variable and its z-coordinate from the **same**
        ``schout_N.nc`` file (only the nodes of node_subset, in that order,
        when given).

        This mirrors the interface of ``SCHISM.load_3d_file_pair`` so
        that the ``Collocate`` engine can use either class without
        modification.

        Parameters
        ----------
        path : str
            Full path to the ``schout_N.nc`` file.

        Returns
        -------
        xr.Dataset
            In-memory dataset containing the main 3-D variable and
            ``zcor``, with fill values replaced by NaN, the node
            dimension renamed to ``'node'``, and the dataset sliced to
            ``[start_date, end_date]``.

        Notes
        -----
        Old I/O dimension order for 3-D variables is
        ``(time, nSCHISM_hgrid_node, nSCHISM_vgrid_layers)``.
        The collocation engine's ``_extract_model_profiles_3d`` helper
        detects the layer dimension by name and handles any storage
        order, so no global transpose is needed here.

        Raises
        ------
        ValueError
            If either the main variable or ``zcor`` is absent in the
            file.
        OSError
            If the file cannot be opened.
        """
        main_var = self.model_dict['var']
        zcor_var = self.model_dict.get('zcor_var', 'zcor')

        _logger.info(
            "Loading 3-D UFS_SCHISM file (single file, old I/O): %s", path
        )
        try:
            with xr.open_dataset(path) as ds:
                for v in (main_var, zcor_var):
                    if v not in ds:
                        raise ValueError(
                            f"Variable '{v}' not found in {path}. "
                            f"Available: {list(ds.data_vars)}"
                        )

                time_slice = slice(self.start_date, self.end_date)
                ds_out = ds[[main_var, zcor_var]].sel(time=time_slice)
                if node_subset is not None:
                    node_dim = ('nSCHISM_hgrid_node' if 'nSCHISM_hgrid_node'
                                in ds_out.dims else 'node')
                    ds_out = _read_node_subset(ds_out, node_dim, node_subset)
                else:
                    ds_out = ds_out.load()

            # Mask fill values in both variables
            for v in (main_var, zcor_var):
                ds_out[v] = self._mask_fill(ds_out[v])

            # Normalise the node dimension name
            ds_out = self._rename_node_dim(ds_out)

            return ds_out

        except (OSError, KeyError) as exc:
            _logger.error(
                "Error loading 3-D data from %s: %s", path, exc
            )
            raise

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def mesh_x(self) -> np.ndarray:
        """Return mesh node longitudes (degrees east)."""
        return self._mesh_x

    @mesh_x.setter
    def mesh_x(self, value: Union[np.ndarray, list]) -> None:
        """Set mesh node longitudes."""
        if len(value) != len(self._mesh_x):
            raise ValueError(
                f"New longitude array length ({len(value)}) must match "
                f"existing size ({len(self._mesh_x)})."
            )
        self._mesh_x = np.asarray(value)

    @property
    def mesh_y(self) -> np.ndarray:
        """Return mesh node latitudes (degrees north)."""
        return self._mesh_y

    @mesh_y.setter
    def mesh_y(self, value: Union[np.ndarray, list]) -> None:
        """Set mesh node latitudes."""
        if len(value) != len(self._mesh_y):
            raise ValueError(
                f"New latitude array length ({len(value)}) must match "
                f"existing size ({len(self._mesh_y)})."
            )
        self._mesh_y = np.asarray(value)

    @property
    def mesh_depth(self) -> np.ndarray:
        """Return mesh node depths (positive down, metres)."""
        return self._mesh_depth

    @property
    def files(self) -> List[str]:
        """Return the naturally sorted list of selected output files."""
        return self._files

    @property
    def time(self) -> np.ndarray:
        """
        Return the concatenated, sorted time array across all selected
        files.  Cached after the first call.
        """
        if self._time is not None:
            return self._time

        if not self._files:
            return np.array([])

        all_times = []
        for fpath in self._files:
            try:
                with xr.open_dataset(fpath, decode_times=False) as ds:
                    if 'time' not in ds:
                        continue
                    t = ds['time'].values
                    if not np.issubdtype(t.dtype, np.datetime64):
                        t = xr.decode_cf(ds[['time']])['time'].values
                    if len(t) > 0:
                        all_times.append(t)
            except (OSError, KeyError, ValueError) as exc:
                _logger.warning(
                    "Could not read time from %s: %s", fpath, exc
                )

        if all_times:
            self._time = np.sort(np.concatenate(all_times))
        else:
            self._time = np.array([])

        return self._time


# CICE history variables (cell means): ice volume per area, snow volume per
# area, concentration.
CICE_ICE_VARS = {'vice': 'hi', 'vsno': 'hs', 'aice': 'aice'}


def _decode_time_any_calendar(var: xr.DataArray) -> np.ndarray:
    """datetime64[ns] values of a CF time variable, whatever its calendar
    (CICE writes e.g. 'days since 0001-01-01' with a noleap calendar, which
    xarray can only decode to cftime objects)."""
    import cftime
    vals = np.asarray(var.values, dtype=float)
    units = var.attrs.get('units')
    calendar = var.attrs.get('calendar', 'standard')
    dates = cftime.num2date(vals.ravel(), units, calendar,
                            only_use_cftime_datetimes=True)
    out = np.array([np.datetime64(d.strftime('%Y-%m-%dT%H:%M:%S'), 'ns')
                    for d in dates])
    return out.reshape(vals.shape)


class CICE:
    """
    CICE6 history output interface (e.g. UFS SCHISM+CICE).

    Reads the history files written by CICE (``history/iceh.YYYY-MM-DD.nc``
    for daily means, one record each). The structured CICE grid (TLON/TLAT,
    nj x ni) is flattened to a list of ocean cells, which the collocation
    engine treats like the nodes of an unstructured mesh.

    Expected layout::

        RunDir/
        └── history/
            ├── iceh.2024-12-01.nc
            └── ...

    Parameters
    ----------
    rundir : str
        Run directory.
    model_dict : dict
        'var': a history variable (e.g. 'aice', 'hi') or 'freeboard'
        (derived from hi, hs and aice, see ocstrack.Model.seaice);
        'var_type': '2D'. Optional: 'startswith' (file prefix, default
        'iceh.'), 'ice_vars', 'rho_ice', 'rho_snow', 'rho_water', 'min_conc'.
    start_date, end_date : np.datetime64
        Files overlapping this period are used.
    history_subdir : str
        Folder of the history files under rundir (default 'history').
    grid_file : str, optional
        CICE grid file with tlon/tlat (in radians or degrees), used when the
        history files have no TLON/TLAT.

    Notes
    -----
    The time of an averaged record is the middle of its averaging interval
    (time_bounds), not CICE's time stamp at the interval's end, so a daily
    mean is matched to observations of that day.
    """

    def __init__(self, rundir: str, model_dict: dict,
                 start_date: np.datetime64, end_date: np.datetime64,
                 history_subdir: str = 'history',
                 grid_file: Optional[str] = None) -> None:
        self.rundir = rundir
        self.model_dict = model_dict
        self.start_date = np.datetime64(start_date)
        self.end_date = np.datetime64(end_date)
        self.output_dir = os.path.join(rundir, history_subdir)
        self.grid_file = grid_file
        self._time = None

        self._validate_model_dict()
        self._file_times = {}
        self._files = self._select_model_files()
        self._load_grid()

    def _validate_model_dict(self) -> None:
        if 'var' not in self.model_dict:
            raise ValueError("Missing keys in model_dict: ['var']")
        var_type = self.model_dict.setdefault('var_type', '2D')
        if var_type != '2D':
            raise ValueError(f"CICE supports var_type '2D' only, got '{var_type}'")

    def _record_times(self, ds: xr.Dataset) -> np.ndarray:
        """Times of the file's records: middle of time_bounds when present."""
        bname = ds['time'].attrs.get('bounds', 'time_bounds')
        if bname in ds:
            b = _decode_time_any_calendar(ds[bname].assign_attrs(
                units=ds[bname].attrs.get('units', ds['time'].attrs.get('units')),
                calendar=ds[bname].attrs.get('calendar',
                                             ds['time'].attrs.get('calendar', 'standard'))))
            b = b.reshape(-1, 2)
            return b[:, 0] + (b[:, 1] - b[:, 0]) / 2
        return _decode_time_any_calendar(ds['time']).ravel()

    def _select_model_files(self) -> List[str]:
        if not os.path.isdir(self.output_dir):
            _logger.warning("History directory %s does not exist.", self.output_dir)
            return []
        prefix = self.model_dict.get('startswith', 'iceh.')
        names = sorted((f for f in os.listdir(self.output_dir)
                        if f.startswith(prefix) and f.endswith('.nc')),
                       key=natural_sort_key)
        selected = []
        for fname in names:
            fpath = os.path.join(self.output_dir, fname)
            try:
                with xr.open_dataset(fpath, decode_times=False) as ds:
                    if 'time' not in ds.variables:
                        continue
                    times = self._record_times(ds)
            except (OSError, KeyError, ValueError) as exc:
                _logger.warning("Error reading %s: %s", fpath, exc)
                continue
            if _check_time_overlap(times, self.start_date, self.end_date, fpath):
                self._file_times[fpath] = times
                selected.append(fpath)
        if not selected:
            _logger.warning("No %s*.nc files in %s within %s - %s.", prefix,
                            self.output_dir, self.start_date, self.end_date)
        return selected

    def _load_grid(self) -> None:
        """Cell centres and the ocean cells (flat indices) of the grid."""
        self._ocean = np.array([], dtype=int)
        self._mesh_x = self._mesh_y = self._mesh_depth = np.array([])
        if not self._files:
            return
        with xr.open_dataset(self._files[0], decode_times=False) as ds:
            if 'TLON' in ds and 'TLAT' in ds:
                lon = np.asarray(ds['TLON'].values, dtype=float)
                lat = np.asarray(ds['TLAT'].values, dtype=float)
            elif self.grid_file:
                with xr.open_dataset(self.grid_file, decode_times=False) as g:
                    lon = np.asarray(g['tlon'].values, dtype=float)
                    lat = np.asarray(g['tlat'].values, dtype=float)
                    if 'rad' in str(g['tlon'].attrs.get('units', '')).lower() \
                            or np.nanmax(np.abs(lat)) <= np.pi / 2 + 1e-6:
                        lon, lat = np.rad2deg(lon), np.rad2deg(lat)
            else:
                raise ValueError(f"{self._files[0]} has no TLON/TLAT; pass "
                                 f"grid_file (the CICE grid with tlon/tlat).")
            if 'tmask' in ds:
                ocean = np.asarray(ds['tmask'].values, dtype=float).ravel() > 0.5
            else:
                # land cells hold the fill value in every field
                ref = 'aice' if 'aice' in ds else next(
                    v for v in ds.data_vars if ds[v].ndim >= 2)
                a = np.asarray(ds[ref].values, dtype=float)
                a = a.reshape(-1, a.shape[-2] * a.shape[-1])[0]
                ocean = np.isfinite(a) & (np.abs(a) < 1e20)
        self._grid_shape = lon.shape
        lon, lat = lon.ravel(), lat.ravel()
        ocean &= np.isfinite(lon) & np.isfinite(lat)
        self._ocean = np.flatnonzero(ocean)
        self._mesh_x = lon[self._ocean]
        self._mesh_y = lat[self._ocean]
        # CICE has no bathymetry; NaN keeps the output's model_dpt honest
        self._mesh_depth = np.full(self._ocean.size, np.nan)
        _logger.info("CICE grid %s: %d ocean cells.", self._grid_shape,
                     self._ocean.size)

    def load_variable(self, path: str) -> xr.DataArray:
        """The model variable of one history file as (time, node), node =
        ocean cell, fill values as NaN, time = middle of each record's
        averaging interval."""
        var = self.model_dict['var']
        with xr.open_dataset(path, decode_times=False) as ds:
            times = self._file_times.get(path)
            if times is None:
                times = self._record_times(ds)
            names = ({**CICE_ICE_VARS, **self.model_dict.get('ice_vars', {})}
                     if var == 'freeboard' else {'var': var})
            fields = {}
            for key, name in names.items():
                if name not in ds:
                    raise KeyError(f"Variable '{name}' not found in {path}. "
                                   f"Available: {list(ds.data_vars)}")
                a = np.asarray(ds[name].values, dtype=float)
                a = a.reshape(-1, a.shape[-2] * a.shape[-1])[:, self._ocean]
                a[~np.isfinite(a) | (np.abs(a) > 1e20)] = np.nan
                fields[key] = xr.DataArray(a, dims=('time', 'node'),
                                           coords={'time': times}, name=name)
        if var == 'freeboard':
            return freeboard_from_dataset(
                xr.Dataset(fields), {k: k for k in CICE_ICE_VARS},
                {k: v for k, v in self.model_dict.items() if k != 'ice_vars'})
        return fields['var'].rename(var)

    @property
    def mesh_x(self) -> np.ndarray:
        """Longitudes of the ocean cells (degrees)."""
        return self._mesh_x

    @property
    def mesh_y(self) -> np.ndarray:
        """Latitudes of the ocean cells (degrees)."""
        return self._mesh_y

    @property
    def mesh_depth(self) -> np.ndarray:
        """NaN: CICE has no bathymetry."""
        return self._mesh_depth

    @property
    def files(self) -> List[str]:
        """Selected history files."""
        return self._files

    @property
    def time(self) -> np.ndarray:
        """Sorted record times of all selected files."""
        if self._time is None:
            t = [self._file_times[f] for f in self._files if f in self._file_times]
            self._time = np.sort(np.concatenate(t)) if t else np.array([])
        return self._time
