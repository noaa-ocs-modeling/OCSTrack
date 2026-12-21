# Model Interfaces

This section provides interfaces for different ocean models.

## SCHISM Model

The `SCHISM` class provides an interface for handling SCHISM model outputs.

::: ocstrack.Model.model.SCHISM

## ADCSWAN Model

The `ADCSWAN` class provides an interface for handling ADCIRC+SWAN model outputs.

::: ocstrack.Model.model.ADCSWAN

## CICE Model

History files of CICE6 (e.g. UFS SCHISM+CICE). The structured grid is flattened to its ocean cells; `var: 'freeboard'` derives the total freeboard from `hi`, `hs` and `aice`.

::: ocstrack.Model.model.CICE

## Sea-Ice Freeboard

Total freeboard of the ice floes from cell-mean model ice and snow (used by `SCHISM` with `var: 'freeboard'` for its ice tracers, and by `CICE`).

::: ocstrack.Model.seaice.total_freeboard

## Utility Functions

These are helper functions used by the model interfaces.

::: ocstrack.Model.model.natural_sort_key
::: ocstrack.Model.model._parse_gr3_mesh
