# OpenFlow

Automated MLOps and hydrologic river-flow forecasting pipeline for Mountain West rivers, powering on-device mobile forecasts ([OpenFlowMobile](https://github.com/tmart234/OpenFlowMobile)) and daily operational hydrographs.

New here? See the **[OpenFlow Wiki](https://github.com/tmart234/OpenFlow/wiki)** for full architecture, ML training, routing, mobile deployment, and data-source documentation.

![OpenFlow Architecture](assets/OpenFlowML_diagram.svg "OpenFlow Architecture")

## What OpenFlow Does

OpenFlow combines two complementary forecasting engines and blends them by lead time:

1. **Hourly upstream routing (`openFlowML/routing.py`, `flow_forecast.py`):** tracks flood waves already observed at upstream gauges with kinematic flow-dependent travel times, 28-day rolling calibration, diversion-capacity anchoring (Lobatos), gauged tributaries, ungauged basin rain, and NWS RFC upstream forecasts — excelling over hours **0–36**.
2. **14-day probabilistic Seq2Seq LSTM (`openFlowML/model.py`, `train.py`):** a 60-day encoder → 14-day decoder residual LSTM ensemble trained on 25 years of multi-source hydrologic forcing, outputting daily min/max flow (`persistence_plus_delta`) and calibrated 5–95% non-crossing quantiles (`flow_quantiles`) — excelling over days **2–14**.
3. **Lead-weighted Routing + ML Fusion (`openFlowML/fusion.py`):** blends hourly routing/NWS and daily ML in `log1p`-flow space with an exponential lead weight and mixture-variance uncertainty bands.

## Production Stations

The default model trains on 25 years of data across **19 core Colorado, Green River, Wyoming, and Utah gauges** (`.github/site_ids.txt`), with an opt-in **150-station Mountain West regional pool** (`.github/site_ids_regional.txt`) for regional scaling and zero-shot transfer:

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
| Cache la Poudre at Canyon Mouth | `DWR:CLAFTCCO` | `poudre`, `cache-la-poudre`, `FTDC2` | North Fork Poudre (`USGS:06751150`) |
| Yampa River at Deerlodge Park | `USGS:09260050` | `yampa`, `deerlodge`, `YDLC2` | Maybell + Little Snake near Lily |
| Animas River at Durango | `USGS:09361500` | `animas`, `durango`, `DRGC2` | NWS RFC + ML |
| Green River at Warren Bridge, WY | `USGS:09188500` | `green-warren`, `warren-bridge`, `WBRW4` | Headwater snowmelt (Wind River Range) |
| Green River near Greendale (Flaming Gorge) | `USGS:09234500` | `green-greendale`, `flaming-gorge`, `GRZU1` | Regulated release below Flaming Gorge Dam |
| Green River near Jensen (Gates of Lodore / Split Mtn) | `USGS:09261000` | `green-jensen`, `lodore`, `split-mountain`, `JESU1` | Greendale (Flaming Gorge) + Yampa at Deerlodge |
| Green River at Green River, UT (Desolation / Gray) | `USGS:09315000` | `green-river-ut`, `desolation`, `deso`, `GRVU1` | Green at Jensen + White near Watson |
| Colorado River near Cisco (Moab / Fisher Towers) | `USGS:09180500` | `cisco`, `moab`, `fisher-towers`, `CLRU1` | Westwater (State Line) + Dolores near Cisco |
| Snake River above Reservoir near Alpine, WY | `USGS:13022500` | `snake-alpine`, `alpine-canyon`, `ALPW4` | Snake below Flat Creek near Jackson |
| North Platte River above Seminoe / Saratoga, WY | `USGS:06627000` | `north-platte`, `saratoga`, `SRAW4` | Northgate + Encampment River |
| San Juan River near Bluff / Mexican Hat, UT | `USGS:09379500` | `san-juan`, `bluff`, `mexican-hat`, `BFFU1` | NWS RFC + ML |

## Capabilities

- [x] **25-year Incremental Feature Store (Schema v4):** automated multi-source dataset builder (`combine_data.py`) backed by fast 10-year chunk USGS Daily Values (`get_flow.py`) and a Parquet/CSV incremental cache (`openFlowML/data/feature_store.py`) synced weekly to `dataset-cache`.
- [x] **Deep Hydrogeology, Saturation & Soil Physics (Phase 7):** 28 EPA StreamCat static catchment/soil/lithology attributes (`station_attributes.json`) with Saxton & Rawls (2006) pedotransfer soil hydraulics ($\theta_{\text{wp}}, \theta_{\text{fc}}, \theta_{\text{sat}}, K_{\text{sat}}$); ERA5-Land 100–255 cm deep vadose moisture & frozen-ground fraction sampled across watershed elevation bands; causal Eckhardt (2005) baseflow separation (`baseflow_q`, `quickflow_frac`), 7/30-day recession slopes, API-30, 90/365-day cumulative $P-\text{PET}$ water balances, and effective soil saturation / storage deficit (`hydro_state.py`); zero-auth USGS NWIS groundwater monitoring well anomalies (`get_groundwater.py`); dynamic MTBS post-wildfire recovery curves (`wildfire_burns.json` across 115 burned basins including Cameron Peak, 416, East Troublesome, Mullen); watershed-averaged gridMET energy (`gridmet_basin_energy`), headwater HUC8 SNOTEL (`get_basin_swe`), seasonal alpine snowpack density (`seasonal_snow_density`), and texture/frozen/burn-aware routing abstraction.
- [x] **Multi-source forcing & real archived forecasts (Phase 6):** USGS IV/DV and CO DWR flows; 4-km gridMET weather & energy; basin travel-time zone rain & snow (gridMET + NWS Stage IV + NWS gridpoint QPF); ERA5-Land (or optional NLDAS-2) sub-daily convective rain intensity; elevation-band gridded SWE; USDM HUC8 drought; NWS RFC + NOAA NWM v3 operational streamflow priors (with Zarr retrospective enabled in CI); stitched 2018+ Open-Meteo Historical Forecast + 2024+ Previous Runs (+ optional GEFS v12 2000–2019) real-forecast decoder training (`get_gefs_reforecast.py`) and dead-channel pruning (`windowing.prune_dead_features`).
- [x] **Regional Scaling & Dual-Clock Architecture (Phases 5 & 8):** 150 vetted Mountain West gauges heavily representing CO, WY, and UT (`curate_regional_sites.py`, up to 150,000 km²); 28-feature `static_input` MLP + attribute-gated upstream skip + area-normalized specific discharge (`mm/day`) enabled by default; optional Phase 8 **Dual-Clock Seasonal Encoder** (`seasonal_input`, 36 × 10-day causal blocks = 1 water year seeding `encoder_lstm`), NeuralHydrology forget-gate bias initialization (`ForgetGateBiasInitializer`), asymmetric flood-aware Huber & Kratzert NSE* losses (`AsymmetricHuberLoss`, `BasinNormalizedNSELoss`), and leave-basin-out cross-validation (`crossval.py --mode leave-basin-out`).
- [x] **Probabilistic 14-day forecasts & Routing–ML Fusion:** 3-member seed ensemble outputting calibrated 5/25/50/75/95% non-crossing `flow_quantiles` (split-conformal per-lead, per-station, and rising-limb calibration), blended with hourly kinematic upstream routing via `fusion.py` — see [docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md).
- [x] **Quality-gated Zero-Auth Mobile Model Releases & Daily Feature Feed:** every passing `Weekly ML Training` run on `dev`/`main` trains on PyTorch 2.x (RTX 6000 Ada `bf16` + Asymmetric SMAP Distillation), exports a compact zero-auth CoreML 8+ FP16 model (`OpenFlowStudent.mlpackage.zip`, iOS 18+ Apple Neural Engine rolled `mil.lstm`) and ONNX Runtime model (`OpenFlowStudent.onnx`, $0 / zero credentials at inference) with SHA-256 `manifest.json`, and `feature_feed.py` publishes schema-verified daily input tensors to `forecast-archive` — see [docs/INFERENCE.md](docs/INFERENCE.md).
- [x] **Continuous verification:** held-out `quality_report` + real-forecast scoring (`live_forcing.py`), leave-water-years-out & leave-basin-out CV (`crossval.py`), hourly `Routing Crest Backtest` on 2015–present floods (`crest_backtest.py`), and daily live archive scoring (`score_archive.py`) — see [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Quick Start

### Run a live river forecast locally

```bash
# Install PyTorch / ONNX Runtime zero-auth inference stack
pip install -r openFlowML/requirements.txt

# Hourly routing / NWS forecast only
python openFlowML/flow_forecast.py --site taos-box --days 7 --out-dir forecast_out

# Overlay the latest published zero-auth ONNX ML release + Routing–ML fused curve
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
| **Weekly ML Training** | `.github/workflows/ml_training.yml` | Mondays 00:00 UTC, `train/**` push, manual | Trains PyTorch 2.x ensemble (hosted CPU default, or `rtx6000_ada_torch` on RTX 6000 Ada), runs quality gate (`evaluate.py`), exports ONNX + CoreML iOS18 NPU + `manifest.json` |
| **Release Model** | `.github/workflows/release_model.yml` | After passing training on `dev`/`main` + manual (`run_id`) | Verifies checksums & gate (`release_check.py`) and publishes `model-YYYY.MM.DD` GitHub Release |
| **Flow Forecast** | `.github/workflows/flow_forecast.yml` | Daily 13:17 UTC + manual | Generates daily forecasts/charts, publishes Mobile Feature Feed (`feed/`), archives & scores on `forecast-archive` |
| **Cross-validate Model** | `.github/workflows/crossval.yml` | Manual | Runs `water-year` or `leave-basin-out` CV (`crossval.py`) on hosted CPU (≤4h) or `self-hosted-gpu` |
| **Routing Crest Backtest** | `.github/workflows/routing_backtest.yml` | Routing PRs, monthly (2nd), manual | Backtests hourly routing crest timing & height since 2015 (`crest_backtest.py`) |
| **Mobile Export Parity** | `.github/workflows/export.yml` | Model/export PRs + manual | Verifies PyTorch ↔ ONNX ↔ CoreML iOS18 NPU parity & Asymmetric SMAP distillation |
| **Tests** | `.github/workflows/tests.yml` | Push (`dev`/`main`), PRs, manual | Runs offline unit suite + TensorFlow model-smoke suite |

## Documentation

- **[OpenFlow Wiki](https://github.com/tmart234/OpenFlow/wiki)** — project overview, ML training guide, routing & fusion, mobile deployment guide, and data-source API reference
- **[docs/GPU_TRAINING.md](docs/GPU_TRAINING.md)** — GitHub Actions 4-hour CPU budget guardrails, local NVIDIA RTX 6000 training (`scripts/train_rtx6000.sh`), and self-hosted GPU runner setup
- **[docs/INFERENCE.md](docs/INFERENCE.md)** — canonical tensor contract, scaling/inversion rules, CoreML/TFLite notes, and Daily Mobile Feature Feed spec
- **[docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md)** — LSTM architecture rationale, ablation experiments, and quantile calibration record
- **[docs/VERIFICATION.md](docs/VERIFICATION.md)** — ML quality reports, live-forcing gap, routing crest backtest results, and per-river guidance
- **[openFlowML/data/README.md](openFlowML/data/README.md)** — data modules, basin travel-time zones, feature store, and static attributes
