# OpenFlow Data Modules

Each data module in `openFlowML/data/` is designed to run standalone via CLI or be called programmatically by `combine_data.py`, `ml_inference.py`, and `flow_forecast.py`.

## Core Streamflow & Weather

- `get_flow.py` — USGS NWIS Daily Values (`dv`, `statCd=00001,00002,00003` in 10-year chunks for fast multi-year training fetches + IV trailing provisional top-up) and Instantaneous Values (`iv`, exact intraday min/max for short ≤90-day inference windows).
- `get_CODWR_flow.py` — Colorado DWR `surfacewatertsday` daily discharge (drops `-999` missing sentinels).
- `get_noaa.py` — Legacy NOAA NCEI GHCND daily weather fetcher (used only when `weather_source="noaa"`; default training uses gauge-collocated 4-km gridMET from `get_basin_precip.py`).
- `get_forecast.py` — Open-Meteo 14-day daily weather, radiation/PET/VPD energy, hourly rainfall intensity, and multi-member weather ensemble spread (`ensemble-api.open-meteo.com`).

## Upstream Gauges (`get_upstream.py`, `upstream_gauges.json`, `nwps.py`)

`upstream_gauges.json` covers all **19 core Colorado, Green River, Wyoming, and Utah stations**, listing per target station its upstream gauges (training `site_id`, NWS `nws_lid`), daily `lag_days`/`weight`, hourly `lag_hours`/`k_hours` defaults, optional `anchor` diversion gauge, and optional hourly `routing` anchor/tributaries. `get_upstream.get_upstream(site_id, start, end)` returns the routed daily `upstream_flow` feature used in training. `nwps.py` is a thin client for the NOAA NWPS API (`https://api.water.noaa.gov/nwps/v1/gauges/{LID}/stageflow`), supplying ~30 days of observations and live RFC forecasts for both `flow_forecast.py` and `ml_inference.py`.

To add a station: add an entry keyed by its OpenFlow site ID with the target's `nws_lid`, `timezone`, `forecast_days` (usually 5), and upstream gauge records, then run `build_basin_zones.py --skip-existing` and verify with `python openFlowML/flow_forecast.py --site <alias>`.

## Basin Rain & Snow by Travel-Time Zone (`basin_zones.py`, `basin_zones.json`, `build_basin_zones.py`, `get_basin_precip.py`)

Rain that floods a river falls on its **contributing area**, often far from the gauge. `build_basin_zones.py` delineates each station's contributing area from the USGS NLDI stream network (upstream HUC12s, excluding closed basins) and splits it by river distance to the gauge:

- `local`: up to 100 river-km
- `mid`: 100–250 river-km
- `far`: beyond 250 river-km
- `ungauged`: contributing area not upstream of the gauges in `upstream_gauges.json`

Rebuild `basin_zones.json` with `python openFlowML/data/build_basin_zones.py --skip-existing [--site ID]` (needs `shapely` and network access; training and inference only read the JSON).

`get_basin_precip.py` turns zones into daily rain and snow (water equivalent) using one temperature-split rule, applies soil-texture/frozen-ground/burn-severity modulated initial abstraction (`effective_abstraction_mm`), and supplies gauge-collocated gridMET point weather (`TMIN`/`TMAX`/`precipitation`) and watershed-averaged energy balance (`gridmet_basin_energy`: `srad`, `pet`, `vpd`):

- **gridMET** (4-km daily grids, ~2 days behind): history and training
- **NWS Stage IV** (RFC multi-sensor analysis, out within hours; needs `h5py`): bridges the trailing 1–2 days
- **NWS gridpoint forecasts** (`api.weather.gov/gridpoints/{WFO}/{x},{y}`, ~7 days): forecast rain/snow

## Extended Hydrologic Forcing, Hydrogeology & Operational Priors (Phases 1–3, 6–7)

- `get_hydro_forcing.py` — Continuous volumetric soil moisture (`sm_surface`, `sm_rootzone`, `sm_deep` 100–255 cm vadose layer), frozen-ground state (`soil_temp_surf`, `soil_frozen_frac`), and sub-daily rainfall intensity (`precip_max1h`, `precip_max3h`, `precip_wet_hours`) sampled across watershed elevation bands from zero-auth Open-Meteo ERA5-Land (`era5_seamless`) + GFS tail bridge (`OPENFLOW_HYDRO_SOURCE=era5`, default) or optional NASA Earthdata NLDAS-2.
- `hydro_state.py` & `wildfire_burns.json` — Pure, zero-auth causal hydrologic state derived from daily flow, forcing, soil hydraulics, and MTBS wildfire histories (115 burned stations / 536 monthly burn events): Eckhardt (2005) baseflow separation (`baseflow_q`, `quickflow_frac`), 7/30-day log-flow recession slopes, 30-day API, 90/365-day cumulative $P-\text{PET}$ water balances, Saxton & Rawls effective saturation & 1 m storage deficit, and exponentially decaying post-fire `burn_severity_index`.
- `get_groundwater.py` — Zero-auth USGS NWIS groundwater monitoring well (`siteType=GW`, `parameterCd=72019`) HUC8 standardized water-table anomaly (`gw_storage_index`, disable via `OPENFLOW_DISABLE_GROUNDWATER=1`).
- `get_gridded_swe.py` — Elevation-band gridded SWE (`swe_low`, `swe_mid`, `swe_high`, `delta_swe_mid`, `delta_swe_high`) sampled across low/mid/high elevation tertiles via Open-Meteo Elevation + ERA5-Land + GFS bridge, with optional Western US Sturm alpine seasonal snowpack density (`OPENFLOW_SEASONAL_SNOW_DENSITY=1`).
- `get_gefs_reforecast.py` — Archived real weather forecasts for decoder training stitching Open-Meteo Historical Forecast (`2018–2023`, zero auth), Previous Runs (`2024+`, zero auth), and optional NOAA GEFS v12 Reforecasts on AWS Open Data (`2000–2019`).
- `get_nwm_prior.py` — Operational streamflow forecast prior (`prior_flow`) combining NWS RFC forecasts with NOAA NWM v3 10-day medium-range blended forecasts via NWPS Reach API and NWM v3.0 Retrospective Zarr on AWS (plus `fetch_historical_nwm_groundwater` for NWM `gwout.zarr`).
- `get_swe.py` — NRCS AWDB REST API v1 SNOTEL SWE with watershed headwater HUC8 aggregation (`get_basin_swe`) and HUC6 fallback.
- `get_drought.py` — US Drought Monitor (USDM) weekly HUC8 DSCI (`0..500`).
- `nasa_moisture.py` — Opt-in NASA Earthdata SMAP L3 Enhanced (`SPL3SMP_E` v006) HUC8 soil moisture (disabled by default in CI via `OPENFLOW_DISABLE_SMAP=1` because ERA5-Land covers all 25 years without credentials).
- `get_reservoir.py` / `get_s2f.py` / `get_cbrfc.py` / `find_lid.py` — USBR RISE reservoir storage/release (`.github/reservoir_mapping.txt`), USBR Snow-to-Flow seasonal baseline, CBRFC baseline, and NWPS LID lookup helper.

## Static Catchment Attributes & Regional Curation (Phases 5, 7–8)

- `curate_regional_sites.py` — Queries USGS NWIS Site Service across CO, WY, UT, MT, ID, and NM with CO/WY/UT state quotas and pinned priority basins to curate `.github/site_ids_regional.txt` (**150 vetted gauges** with ≥15 years of ≥90% complete daily flow, 25–150,000 km²).
- `build_station_attributes.py` — Resolves NHDPlusV2 COMIDs via USGS NLDI and populates **28 EPA StreamCat physical catchment/soil/lithology metrics** plus Saxton & Rawls (2006) pedotransfer soil hydraulics into `station_attributes.json` for all 150 stations (supporting both live EPA StreamCat REST API and local StreamCat Parquet mirrors via `--streamcat-parquet`).

## Incremental Feature Store (`feature_store.py`, Schema v4)

`feature_store.py` caches each station's pre-normalized daily merged DataFrame as Parquet (with automatic `.csv.gz` fallback when `pyarrow` isn't installed) under `OPENFLOW_CACHE_DIR` (default `~/.cache/openflow/dataset`). On later runs it only backfills newly requested older years or refreshes the trailing 14 days (picking up USGS provisional revisions and gridMET's ~2-day lag), and automatically invalidates a station whenever its `upstream_gauges.json`, `basin_zones.json`, weather/hydro source, or `OPENFLOW_DISABLE_*` settings change.

```bash
python openFlowML/data/feature_store.py --cache-dir ~/.cache/openflow/dataset --years 25
python openFlowML/data/feature_store.py --cache-dir ~/.cache/openflow/dataset --info
```

In CI, `.github/workflows/sync_dataset.yml` updates the `dataset-cache` GitHub Release weekly so `ml_training.yml` and `crossval.yml` start warm instead of re-downloading 25 years of APIs every run.
