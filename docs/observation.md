# Observation Data

This section covers tools for downloading, processing, and handling observational data from satellite altimetry and Argo floats.

## Data Handlers

These classes are used to interact with processed observational data within the collocation workflow.

### Argo Floats

::: ocstrack.Observation.argofloat.ArgoData

### Satellite Altimetry

The `SatelliteData` class handles files from both supported satellite data sources. The format is detected automatically — the collocation workflow is identical regardless of the source.

::: ocstrack.Observation.satellite.SatelliteData

### ICESat-2 Sea-Ice Freeboard

The `IceSat2Data` class reads the binned ATL10 freeboard files written by `get_icesat2` (one row per along-track bin). Its `obs_var` is `freeboard`, which the collocation engine compares with a model's `freeboard`.

::: ocstrack.Observation.icesat2.IceSat2Data

### Ocean Gliders

The `GliderData` class reads the files written by `get_gliders`: depth bins of each glider dive or climb, every bin with its own time, position and depth. The collocation engine treats them as 3D points (model `var_type: '3D_Profile'`): each bin is compared with the model at its own time, position and depth.

::: ocstrack.Observation.glider.GliderData

---

## Data Acquisition

These functions are high-level entry points for downloading and pre-processing raw data from public repositories.

### Argo Data Acquisition

Use these functions to download and prepare Argo float data.

!!! tip
    The main function to use here is `get_argo`. It orchestrates the entire download and processing pipeline.

::: ocstrack.Observation.get_argo.get_argo
::: ocstrack.Observation.get_argo.download_argo_data
::: ocstrack.Observation.get_argo.crop_argo_data
::: ocstrack.Observation.get_argo.clean_argo_data
::: ocstrack.Observation.get_argo.generate_monthly_dates
::: ocstrack.Observation.get_argo.crop_by_box_argo

### Satellite Data Acquisition — CoastWatch (NOAA STAR)

Daily merged NetCDF files from the NOAA STAR CoastWatch program. No credentials required. Note that CoastWatch SWH is capped at 8 m and old data may be removed without notice.

!!! tip
    The main functions to use here are `get_per_sat_coastwatch` for a single satellite and `get_multi_sat_coastwatch` for multiple satellites.

::: ocstrack.Observation.get_sat_coastwatch.get_per_sat_coastwatch
::: ocstrack.Observation.get_sat_coastwatch.get_multi_sat_coastwatch
::: ocstrack.Observation.get_sat_coastwatch.download_sat_data
::: ocstrack.Observation.get_sat_coastwatch.crop_sat_data
::: ocstrack.Observation.get_sat_coastwatch.concat_sat_data
::: ocstrack.Observation.get_sat_coastwatch.generate_daily_dates
::: ocstrack.Observation.get_sat_coastwatch.crop_by_box

### Satellite Data Acquisition — ESA CCI Sea State v5 (IFREMER)

Along-track per-pass files from the ESA Climate Change Initiative Sea State project, served from the IFREMER FTP server. No SWH cap; stable long-term archive. **Credentials required** — register at [https://eftp.ifremer.fr](https://eftp.ifremer.fr).

!!! tip
    The main functions to use here are `get_per_sat_cci` for a single satellite and `get_multi_sat_cci` for multiple satellites.

!!! warning
    FTP credentials are required. Never hard-code them in scripts. Use environment variables instead:
    ```bash
    export CCI_FTP_USER="your_username"
    export CCI_FTP_PASS="your_password"
    ```

::: ocstrack.Observation.get_sat_cci.get_per_sat_cci
::: ocstrack.Observation.get_sat_cci.get_multi_sat_cci
::: ocstrack.Observation.get_sat_cci.download_cci_data
::: ocstrack.Observation.get_sat_cci.crop_cci_data
::: ocstrack.Observation.get_sat_cci.crop_cci_data_by_shape
::: ocstrack.Observation.get_sat_cci.concat_cci_data

---

### ICESat-2 ATL10 Sea-Ice Freeboard (NSIDC)

`get_icesat2` searches ATL10 (version 007) over a box and period, and streams the granules: each is downloaded, its valid segments inside the box are averaged in along-track bins (default 5 km per beam, weighted by segment length), the bins are written to a small file and the granule is deleted. It is resume-safe and finally merges the bins into one file for `IceSat2Data`.

!!! note
    Needs a free NASA Earthdata Login (in `~/.netrc` or `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`) and `pip install "ocstrack[icesat2]"`. ATL10 only covers ice above 50 % concentration and at least 25 km from the coast.

::: ocstrack.Observation.get_icesat2.get_icesat2

::: ocstrack.Observation.get_icesat2.bin_atl10_granule

### Ocean Gliders (IOOS Glider DAC ERDDAP)

`get_gliders` searches an ERDDAP glider server (default: the U.S. IOOS Glider DAC, https://gliders.ioos.us/erddap) for the deployments overlapping a box and period, prefers each deployment's delayed-mode (`-delayed`) dataset, downloads it month by month, applies the quality flags (`<var>_qc` or `qartod_<var>_primary_flag`) and averages each dive or climb into depth bins that keep their own mean time, position and depth. No login is needed. Resume-safe; the bins are merged into one file for `GliderData`.

::: ocstrack.Observation.get_gliders.get_gliders

::: ocstrack.Observation.get_gliders.bin_glider_samples

## Data URLs

This module contains the base URLs and FTP configuration for all data sources.

::: ocstrack.Observation.urls

