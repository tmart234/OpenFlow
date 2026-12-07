# openFlowML

Core data-collection, feature-engineering, routing, ML training, verification, and mobile-export code for OpenFlow.

## Key Modules

- **Data & Feature Store (`data/`):** standalone fetchers for USGS, CO DWR, gridMET, NWS Stage IV / gridpoints / NWPS, Open-Meteo (ERA5-Land, GFS, Ensemble, Previous Runs), NOAA GEFS v12 / NWM v3, NRCS SNOTEL, USDM, EPA StreamCat, USBR RISE, and NASA SMAP/NLDAS-2 — see [data/README.md](data/README.md).
- **Training Pipeline:** `combine_data.py` → `normalize_data.py` → `windowing.py` → `model.py` → `train.py`.
- **Verification & Cross-Validation:** `evaluate.py` (quality gate), `live_forcing.py`, `crossval.py` (`water-year` & `leave-basin-out`), `crest_backtest.py`, `score_archive.py`, `hindcast.py`, `baselines.py`.
- **Forecasting & Fusion:** `routing.py`, `ml_inference.py`, `fusion.py`, `charts.py`, `flow_forecast.py`.
- **Mobile Export & Delivery:** `export_mobile.py`, `release_check.py`, `feature_feed.py`.

See the root [README.md](../README.md), [docs/INFERENCE.md](../docs/INFERENCE.md), and the [OpenFlow Wiki](https://github.com/tmart234/OpenFlow/wiki) for full documentation.
