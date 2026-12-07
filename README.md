# OpenFlow

Automated MLOps and hydrologic river-flow forecasting pipeline for Mountain West rivers, powering on-device mobile forecasts ([OpenFlowMobile](https://github.com/tmart234/OpenFlowMobile)) and daily operational hydrographs.

New here? See the **[OpenFlow Wiki](https://github.com/tmart234/OpenFlow/wiki)** for full architecture, ML training, routing, mobile deployment, and data-source documentation.

![OpenFlow ML Workflow](https://raw.githubusercontent.com/tmart234/OpenFlow/dev/assets/OpenFlowML_diagram.svg "ML workflow")

## What OpenFlow Does

OpenFlow combines two complementary forecasting engines and blends them by lead time:

1. **Hourly upstream routing (`openFlowML/routing.py`, `flow_forecast.py`):** tracks flood waves already observed at upstream gauges with kinematic flow-dependent travel times, 28-day rolling calibration, diversion-capacity anchoring (Lobatos), gauged tributaries, ungauged basin rain, and NWS RFC upstream forecasts — excelling over hours **0–36**.
2. **14-day probabilistic Seq2Seq LSTM (`openFlowML/model.py`, `train.py`):** a 60-day encoder → 14-day decoder residual LSTM ensemble trained on 25 years of multi-source hydrologic forcing, outputting daily min/max flow (`persistence_plus_delta`) and calibrated 5–95% non-crossing quantiles (`flow_quantiles`) — excelling over days **2–14**.
3. **Lead-weighted Routing + ML Fusion (`openFlowML/fusion.py`):** blends hourly routing/NWS and daily ML in `log1p`-flow space with an exponential lead weight and mixture-variance uncertainty bands.

## Production Stations

The default model trains on 25 years of data across **8 core gauges** (`.github/site_ids.txt`), with an opt-in **80-station Mountain West regional list** (`.github/site_ids_regional.txt`) for regional scaling and zero-shot transfer:

| River / Reach | Site ID | CLI Aliases | Upstream Routing / Anchor |
|---|---|---|---|
| Lower Taos Box (Rio Grande) | `USGS:08276500` | `taos-box`, `taos`, `TJBN5` | Alamosa + Conejos → Lobatos anchor; hourly Cerro + Red River + Rio Pueblo de Taos |
| Royal Gorge (Arkansas River) | `DWR:ARKCANCO` | `royal-gorge`, `CNCC2` | Wellsville (`DWR:ARKWELCO`) |
| Conejos River near Mogote | `DWR:CONMOGCO` | `conejos`, `mogote`, `MOGC2` | NWS RFC + ML |
| Dolores River (Gateway–Dewey) | `USGS:09180000` | `dolores`, `DOLU1` | Bedrock + San Miguel at Uravan |
| Colorado River (State Line / Westwater) | `USGS:09163500` | `westwater`, `state-line`, `ruby-horsethief`, `CCUC2` | Cameo + Gunnison near Grand Junction |
| Clear Creek at Golden | `USGS:06719505` | `clear-creek`, `golden`, `GLDC2` | Clear Creek near Lawson |
| Colorado River near Dotsero | `USGS:09070500` | `EGLC2` | Kremmling + Eagle below Gypsum |
| Gunnison River near Gunnison | `USGS:09114500` | `GUSC2` | Taylor + East at Almont |

## Capabilities

- [x] **25-year Incremental Feature Store:** automated multi-source dataset builder (`combine_data.py`) backed by a Parquet/CSV incremental cache (`openFlowML/data/feature_store.py`) synced weekly to the `dataset-cache` GitHub Release so training and CV start warm.
- [x] **Multi-source hydrologic forcing:** USGS IV/DV and CO DWR daily/hourly flows; gauge-collocated 4-km gridMET weather and radiation/PET/VPD energy balance; basin travel-time zone rain & snow (gridMET + NWS Stage IV + NWS gridpoint QPF); continuous ERA5-Land (or optional NASA NLDAS-2) soil moisture & sub-daily convective rain intensity; elevation-band gridded SWE + NRCS SNOTEL; USDM HUC8 drought index; NWS RFC + NOAA NWM v3 operational streamflow priors; opt-in NASA SMAP L3 and USBR RISE reservoirs.
- [x] **Upstream-gauge routing & mass-balance delta:** all 8 core rivers registered in `openFlowML/data/upstream_gauges.json` with a physically consistent held `upstream_change` delta (`mass_balance_hold`), shared linear skip, and learned per-river gain (`StationUpstreamGain`).
- [x] **Probabilistic 14-day forecasts:** 3-member seed ensemble outputting calibrated 5/25/50/75/95% non-crossing `flow_quantiles` (split-conformal per-lead, per-station, and rising-limb calibration), plus real archived weather forecast decoder training (`get_gefs_reforecast.py`) — see [docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md).
- [x] **Routing–ML fusion & Forecast CLI (no trained model required):** run `python openFlowML/flow_forecast.py --site taos-box` (or `royal-gorge`, `conejos`, `dolores`, `westwater`, `clear-creek`; add `--model-dir <release>` to overlay the trained ML model and fused curve) to produce CSV, JSON, and PNG hydrographs with the peak called out.
- [x] **Quality-gated Mobile Model Releases:** every passing `Weekly ML Training` run on `dev`/`main` is exported to CoreML (`.mlpackage.zip` for iOS 15+), float32 TFLite, and parity-gated int8 TFLite (`builtins` mode, no Flex delegate required) with SHA-256 `manifest.json` and published as a `model-YYYY.MM.DD` GitHub Release — see [docs/INFERENCE.md](docs/INFERENCE.md).
- [x] **Daily Mobile Feature Feed:** the daily `Flow Forecast` workflow runs `openFlowML/feature_feed.py` against the newest `model-*` release and publishes ~22 KB SHA-256 & schema-verified input tensors per station to `forecast-archive` (`feed/catalog.json`, `feed/inputs/<slug>.json`), giving iOS/Android 100% parity with Python inference and zero API credentials on device.
- [x] **Regional scaling & zero-shot transfer (opt-in):** 80 vetted Mountain West gauges (`curate_regional_sites.py`), 18 EPA StreamCat static physical catchment attributes (`station_attributes.json`, optional 6th `static_input` MLP + attribute-gated upstream skip), area-normalized specific discharge (`mm/day`), and leave-basin-out cross-validation (`crossval.py --mode leave-basin-out`).
- [x] **Continuous verification:** held-out `quality_report` + real-forecast scoring (`live_forcing.py`), leave-water-years-out & leave-basin-out CV (`crossval.py`), hourly `Routing Crest Backtest` on 2015–present floods (`crest_backtest.py`), and daily live archive scoring of routing vs NWS vs ML (`score_archive.py`) — see [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Quick Start

### Run a live river forecast locally

```bash
# Hourly routing / NWS forecast only (no trained model or TensorFlow needed)
pip install -r openFlowML/requirements-data.txt matplotlib scipy h5py
python openFlowML/flow_forecast.py --site taos-box --days 7 --out-dir forecast_out

# Overlay the latest published ML release + Routing–ML fused curve (requires TensorFlow)
pip install -r openFlowML/requirements.txt scipy h5py -c openFlowML/constraints-train.txt
gh release download --pattern '*' --dir model_release   # downloads latest model-* release
python openFlowML/flow_forecast.py --site westwater --model-dir model_release --out-dir forecast_out
```

### Run the test suite

```bash
pip install -r requirements-dev.txt
python -m pytest -v -m "not network"
```

## GitHub Actions Workflows

| Workflow | File | Schedule / Trigger | Purpose |
|---|---|---|---|
| **Sync Dataset Cache** | `.github/workflows/sync_dataset.yml` | Sundays 22:00 UTC + manual | Incrementally refreshes 25-year feature store + archived weather forecasts → `dataset-cache` release |
| **Weekly ML Training** | `.github/workflows/ml_training.yml` | Mondays 00:00 UTC, `train/**` push, manual | Trains 3-member ensemble, runs quality gate (`evaluate.py`), exports CoreML + TFLite + `manifest.json` |
| **Release Model** | `.github/workflows/release_model.yml` | After passing training on `dev`/`main` + manual (`run_id`) | Verifies checksums & gate (`release_check.py`) and publishes `model-YYYY.MM.DD` GitHub Release |
| **Flow Forecast** | `.github/workflows/flow_forecast.yml` | Daily 13:17 UTC + manual | Generates daily forecasts/charts, publishes Mobile Feature Feed (`feed/`), archives & scores on `forecast-archive` |
| **Cross-validate Model** | `.github/workflows/crossval.yml` | Manual | Runs `water-year` or `leave-basin-out` CV (`crossval.py`) for model/feature decisions |
| **Routing Crest Backtest** | `.github/workflows/routing_backtest.yml` | Routing PRs, monthly (2nd), manual | Backtests hourly routing crest timing & height since 2015 (`crest_backtest.py`) |
| **Mobile Export Parity** | `.github/workflows/export.yml` | Model/export PRs + manual | Verifies Keras ↔ CoreML ↔ TFLite numerical parity (`tests/test_export_parity.py`) |
| **Tests** | `.github/workflows/tests.yml` | Push (`dev`/`main`), PRs, manual | Runs offline unit suite + TensorFlow model-smoke suite |

## Documentation

- **[OpenFlow Wiki](https://github.com/tmart234/OpenFlow/wiki)** — project overview, ML training guide, routing & fusion, mobile deployment guide, and data-source API reference
- **[docs/INFERENCE.md](docs/INFERENCE.md)** — canonical tensor contract, scaling/inversion rules, CoreML/TFLite notes, and Daily Mobile Feature Feed spec
- **[docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md)** — LSTM architecture rationale, ablation experiments, and quantile calibration record
- **[docs/VERIFICATION.md](docs/VERIFICATION.md)** — ML quality reports, live-forcing gap, routing crest backtest results, and per-river guidance
- **[openFlowML/data/README.md](openFlowML/data/README.md)** — data modules, basin travel-time zones, feature store, and static attributes
