# OpenFlow Data Modules

Each data module in `openFlowML/data/` is designed to run standalone via CLI or be called programmatically by `combine_data.py`, `ml_inference.py`, and `flow_forecast.py`.

## Core Streamflow & Weather

- `get_flow.py` — USGS NWIS Instantaneous Values (`iv`, aggregated to true daily min/max cfs) and Daily Values (`dv`, daily mean cfs).
- `get_CODWR_flow.py` — Colorado DWR `surfacewatertsday` daily discharge (drops `-999` missing sentinels).
- `get_noaa.py` — Legacy NOAA NCEI GHCND daily weather fetcher (used only when `weather_source="noaa"`; default training uses gauge-collocated 4-km gridMET from `get_basin_precip.py`).
- `get_forecast.py` — Open-Meteo 14-day daily weather, radiation/PET/VPD energy, hourly rainfall intensity, and multi-member weather ensemble spread (`ensemble-api.open-meteo.com`).

## Upstream Gauges (`get_upstream.py`, `upstream_gauges.json`, `nwps.py`)

`upstream_gauges.json` lists, per target station, the upstream gauges whose flow arrives later (with daily `lag_days`/`weight`, hourly `lag_hours`/`k_hours` defaults, optional `anchor` diversion gauge, and optional hourly `routing` anchor/tributaries). `get_upstream.get_upstream(site_id, start, end)` returns the routed daily `upstream_flow` feature used in training. `nwps.py` is a thin client for the NOAA NWPS API (`https://api.water.noaa.gov/nwps/v1/gauges/{LID}/stageflow`), supplying ~30 days of observations and live RFC forecasts for both `flow_forecast.py` and `ml_inference.py`.

To add a station: add an entry keyed by its OpenFlow site ID with the target's `nws_lid`, `timezone`, `forecast_days` (usually 5), and upstream gauge records, then verify with `python openFlowML/flow_forecast.py --site <alias>`.

## Basin Rain & Snow by Travel-Time Zone (`basin_zones.py`, `basin_zones.json`, `build_basin_zones.py`, `get_basin_precip.py`)

Rain that floods a river falls on its **contributing area**, often far from the gauge. `build_basin_zones.py` delineates each station's contributing area from the USGS NLDI stream network (upstream HUC12s, excluding closed basins) and splits it by river distance to the gauge:

- `local`: up to 100 river-km
- `mid`: 100–250 river-km
- `far`: beyond 250 river-km
- `ungauged`: contributing area not upstream of the gauges in `upstream_gauges.json`

Rebuild `basin_zones.json` with `python openFlowML/data/build_basin_zones.py [--site ID]` (needs `shapely` and network access; training and inference only read the JSON).

`get_basin_precip.py` turns zones into daily rain and snow (water equivalent) using one temperature-split rule, and also supplies gauge-collocated gridMET point weather (`TMIN`/`TMAX`/`precipitation`) and energy balance (`srad`, `pet`, `vpd`):

- **gridMET** (4-km daily grids, ~2 days behind): history and training
- **NWS Stage IV** (RFC multi-sensor analysis, out within hours; needs `h5py`): bridges the trailing 1–2 days
- **NWS gridpoint forecasts** (`api.weather.gov/gridpoints/{WFO}/{x},{y}`, ~7 days): forecast rain/snow

## Extended Hydrologic Forcing & Operational Priors (Phases 1–3)

- `get_hydro_forcing.py` — Continuous volumetric soil moisture (`sm_surface`, `sm_rootzone`) and sub-daily rainfall intensity (`precip_max1h`, `precip_max3h`, `precip_wet_hours`) from zero-auth Open-Meteo ERA5-Land (`era5_seamless`) + GFS tail bridge (`OPENFLOW_HYDRO_SOURCE=era5`, default) or optional NASA Earthdata NLDAS-2 (`OPENFLOW_HYDRO_SOURCE=nldas`).
- `get_gridded_swe.py` — Elevation-band gridded SWE (`swe_low`, `swe_mid`, `swe_high`, `delta_swe_mid`, `delta_swe_high`) sampled across low/mid/high elevation tertiles of each basin's points via Open-Meteo Elevation + ERA5-Land + GFS bridge.
- `get_gefs_reforecast.py` — Archived real weather forecasts for decoder training from Open-Meteo Previous Runs (`2024+`, zero auth) and NOAA GEFS v12 Reforecasts on AWS Open Data (`2000–2019`, zero auth).
- `get_nwm_prior.py` — Operational streamflow forecast prior (`prior_flow`) combining NWS RFC forecasts with NOAA National Water Model v3 10-day medium-range blended forecasts via NWPS Reach API (`api.water.noaa.gov/nwps/v1/reaches/{reachId}/streamflow`) and optional NWM v3.0 Retrospective Zarr on AWS.
- `get_swe.py` — NRCS AWDB REST API v1 HUC8 SNOTEL SWE.
- `get_drought.py` — US Drought Monitor (USDM) weekly HUC8 DSCI (`0..500`).
- `nasa_moisture.py` — Opt-in NASA Earthdata SMAP L3 Enhanced (`SPL3SMP_E` v006) HUC8 soil moisture (disabled by default in CI via `OPENFLOW_DISABLE_SMAP=1` because ERA5-Land covers all 25 years without credentials).
- `get_reservoir.py` / `get_s2f.py` / `get_cbrfc.py` / `find_lid.py` — USBR RISE reservoir storage/release (`.github/reservoir_mapping.txt`), USBR Snow-to-Flow seasonal baseline, CBRFC baseline, and NWPS LID lookup helper.

## Static Catchment Attributes & Regional Curation (Phase 5)

- `curate_regional_sites.py` — Queries USGS NWIS Site Service across CO, WY, NM, UT, ID, and MT to curate `.github/site_ids_regional.txt` (80 vetted gauges with ≥15 years of ≥90% complete daily flow, 25–50,000 km²).
- `build_station_attributes.py` — Resolves NHDPlusV2 COMIDs via USGS NLDI and fetches 18 physical catchment metrics from the zero-auth EPA StreamCat REST API (`api.epa.gov/StreamCat/streams/metrics`) into `station_attributes.json`.

## Incremental Feature Store (`feature_store.py`)

`feature_store.py` caches each station's pre-normalized daily merged DataFrame as Parquet (with automatic `.csv.gz` fallback when `pyarrow` isn't installed) under `OPENFLOW_CACHE_DIR` (default `~/.cache/openflow/dataset`). On later runs it only backfills newly requested older years or refreshes the trailing 14 days (picking up USGS provisional revisions and gridMET's ~2-day lag), and automatically invalidates a station whenever its `upstream_gauges.json`, `basin_zones.json`, weather/hydro source, or `OPENFLOW_DISABLE_*` settings change.

```bash
python openFlowML/data/feature_store.py --cache-dir ~/.cache/openflow/dataset --years 25
python openFlowML/data/feature_store.py --cache-dir ~/.cache/openflow/dataset --info
```

In CI, `.github/workflows/sync_dataset.yml` updates the `dataset-cache` GitHub Release weekly so `ml_training.yml` and `crossval.yml` start warm instead of re-downloading 25 years of APIs every run.
