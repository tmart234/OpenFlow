# OpenFlow

Automated MLOps and hydrologic river-flow forecasting pipeline for **Mountain West & Appalachian (West Virginia)** rivers, powering **$0 zero-auth** on-device mobile forecasts ([OpenFlowMobile](https://github.com/tmart234/OpenFlowMobile)) and daily operational hydrographs.

New here? See the **[OpenFlow Wiki](https://github.com/tmart234/OpenFlow/wiki)** for full architecture, ML training, routing, mobile deployment, and data-source documentation.

![OpenFlow Architecture](assets/OpenFlowML_diagram.svg "OpenFlow Architecture")

## What OpenFlow Does

OpenFlow combines complementary physical and machine-learning forecasters and blends them by lead time and hydrologic regime:

1. **Hourly upstream routing (`openFlowML/routing.py`, `flow_forecast.py`):** tracks flood waves already observed at upstream gauges with kinematic flow-dependent travel times, 28-day rolling calibration, diversion-capacity anchoring (Lobatos), gauged tributaries, ungauged basin rain, and NWS RFC upstream forecasts — excelling over hours **0–36**.
2. **14-day probabilistic PyTorch 2.x Triple-Clock 4-Expert Hydro-MoE (`openFlowML/triple_clock_model.py`, `torch_model.py`, `torch_train.py`):** a seasonal water-year clock (`36 × 10d`) → 60-day encoder → 14-day decoder 4-expert Soft Hydro-MoE + native 96-hour Clock 3 storm/diurnal head + Level-1C Tabular GBDT (`tabular_specialist.py`), trained on 25 years of multi-source forcing with rising-limb peak-preserving loss and calibrated 5–95% non-crossing quantiles — excelling over days **1–14**.
3. **Smart Zero-Auth Reservoir Operations (`openFlowML/data/get_reservoir.py`, `hydro_state.py`):** normalizes **USBR RISE** (Western US) and **USACE CWMS** (Appalachia/Eastern US, e.g. Summersville & Bluestone) storage by reservoir capacity (`reservoir_fill_frac`, basin-depth `reservoir_headroom_mm`, 7-day fill trend, snowmelt `reservoir_spill_risk`) and injects free, zero-auth **NWS NWPS / USACE CWMS** operational dam-release schedules into the decoder — remaining strictly neutral (`0.0`) on unregulated rivers.
4. **Level-2 Meta-Fusion (`openFlowML/fusion.py`, `meta_stacker.py`):** blends hourly routing, neural predictions, GBDT, and NWS RFC priors in `log1p`-flow space via learned regime-aware `OpenFlowMeta` weights (or adaptive exponential e-folding when running standalone) with split-conformal 90% uncertainty bands.

## Hydrologic Ontology & 4-Expert Mixture of Experts

Rivers respond to four distinct physical mechanisms that vary across space (snow-dominated Rockies vs. rain- and karst-driven Appalachia) and season. Inside `TripleClockHydroNet`, a static + seasonal gating network softly blends **four specialized Hydro-MoE experts** for every forecast window:

| Hydro-MoE Expert | Physical Mechanism | Key Zero-Auth Student Signals | Privileged Training-Only Teacher Signals (Distilled Out) |
|---|---|---|---|
| **1. Snowmelt** | Alpine accumulation, radiation melt & diurnal hydrographs | Elevation-band ERA5-Land SWE (`swe_mid`/`high`), melt rate (`delta_swe_*`), `net_melt_energy`, `srad`, `snotel_swe`, `snow_frac_precip` | **NOAA SNODAS 1 km** daily SWE (`snodas_swe`) |
| **2. Rain / Storm** | Convective flash floods, antecedent saturation & rain-on-snow | Basin zone rain (`rain_local`/`mid`/`far`), convective 1h burst (`precip_max1h`), `api_30`, `sm_sat_deficit_mm`, multi-model ECMWF/GFS/ICON QPF spread | **NOAA MRMS 1 km** radar peak 1h rainfall (`mrms_precip_max1h`) & **NASA SMAP L3** 9 km root-zone saturation (`smap_rzsm`) |
| **3. Groundwater / Baseflow** | Aquifer recharge, karst storage & multi-month drought recession | Causal Eckhardt `baseflow_q` & `quickflow_frac`, 7/30d recession slopes, 90/365d $P-\text{PET}$ water balance, `sm_deep_anom`, USGS wells, `karst_perm_idx` | **NASA GRACE-FO** JPL Mascon deep groundwater storage anomaly (`grace_tws_anom`) |
| **4. Routed / Regulated** | Flood-wave translation & operational dam releases | Lagged `upstream_flow`, USBR RISE + **USACE CWMS** `reservoir_fill_frac` / `headroom_mm` / `spill_risk`, live NWS RFC & USACE `CELRH-FCST-DAILY` planned releases | Full ensemble Teacher soft targets + heteroscedastic quantiles |

> **Privileged Teacher → $0 Zero-Auth Student:** During RTX 6000 Ada GPU training, the multi-member **Teacher** learns the true physics of 1 km snowpack, radar storms, satellite soil moisture, and deep aquifer storage. Asymmetric distillation (`openFlowML/distill.py`) compresses that knowledge into a single compact **`OpenFlowStudent`** (`CoreML` / `ONNX`) that runs **100% free with zero API logins or credentials** on iPhone NPU or desktop.

## Production Stations

The production regional pool trains on 25 years of data across **205 curated perennial gauges** (`.github/site_ids_regional.txt`) spanning the Mountain West (**192 gauges**) and **Appalachia / West Virginia (13 gauges)**, anchored on core whitewater & river-management reaches:

### Mountain West Reaches (CO, WY, UT, NM)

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

### Appalachia / West Virginia Reaches (WV, MD)

| River / Reach | Site ID | CLI Aliases | Hydrologic Regime & Dam / Routing |
|---|---|---|---|
| New River Gorge (at Thurmond, WV) | `USGS:03185400` | `new-river`, `new-river-gorge`, `nrg`, `THMW2` | Regulated (**USACE Bluestone Dam** CWMS forecast) + Hinton (`HINW2`) routing |
| Gauley River (above Belva, WV) | `USGS:03192000` | `gauley`, `upper-gauley`, `lower-gauley`, `BVAW2` | Regulated (**USACE Summersville Dam** CWMS storage + `CELRH-FCST-DAILY` release schedule) |
| Cheat Canyon (at Albright, WV) | `USGS:03070260` | `cheat`, `cheat-canyon`, `albright`, `ABRW2` | Free-flowing storm + snowmelt · routed from Cheat Narrows (`PSNW2`) |
| Cheat Narrows (near Parsons, WV) | `USGS:03069500` | `cheat-narrows`, `parsons`, `PSNW2` | Free-flowing · routed from Shavers Fork (`BOWW2`) + Blackwater (`BWRW2`) |
| Greenbrier River (at Alderson & Hilldale, WV) | `USGS:03183500` / `03184000` | `greenbrier`, `ALDW2`, `HLLW2` | Free-flowing karst/groundwater-fed basin |
| Tygart Valley River (at Philippi, WV) | `USGS:03054500` | `tygart`, `arden`, `philippi`, `PHIW2` | Rain-driven sandstone gorge · routed from Belington (`BELW2`) |
| Upper Youghiogheny (at Friendsville, MD) | `USGS:03076500` | `upper-yough`, `yough`, `FRDM2` | Steep Class IV–V mountain watershed (`FRDM2`) |
| Steep WV Flash & Headwater Creeks | `USGS:03190400`, `03066000`, `03070500`, `03187500`, `03068800` | `meadow`, `blackwater`, `big-sandy`, `cranberry`, `shavers-fork` | Rain flash-flood & high-elevation Appalachian snowmelt creeks |

## Capabilities

- [x] **25-year Incremental Feature Store (Schema v4):** automated multi-source dataset builder (`combine_data.py`) backed by fast 10-year chunk USGS Daily Values (`get_flow.py`) and a Parquet/CSV incremental cache (`openFlowML/data/feature_store.py`) synced weekly to `dataset-cache`.
- [x] **Deep Hydrogeology, Saturation & Soil Physics (Phase 7):** 28 EPA StreamCat static catchment/soil/lithology attributes (`station_attributes.json`) with Saxton & Rawls (2006) pedotransfer soil hydraulics ($\theta_{\text{wp}}, \theta_{\text{fc}}, \theta_{\text{sat}}, K_{\text{sat}}$); ERA5-Land 100–255 cm deep vadose moisture & frozen-ground fraction sampled across watershed elevation bands; causal Eckhardt (2005) baseflow separation (`baseflow_q`, `quickflow_frac`), 7/30-day recession slopes, API-30, 90/365-day cumulative $P-\text{PET}$ water balances, and effective soil saturation / storage deficit (`hydro_state.py`); zero-auth USGS NWIS groundwater monitoring well anomalies (`get_groundwater.py`); dynamic MTBS post-wildfire recovery curves (`wildfire_burns.json` across 115 burned basins including Cameron Peak, 416, East Troublesome, Mullen); watershed-averaged gridMET energy (`gridmet_basin_energy`), headwater HUC8 SNOTEL (`get_basin_swe`), seasonal alpine snowpack density (`seasonal_snow_density`), and texture/frozen/burn-aware routing abstraction.
- [x] **Multi-source forcing & real archived forecasts (Phase 6):** USGS IV/DV and CO DWR flows; 4-km gridMET weather & energy; basin travel-time zone rain & snow (gridMET + NWS Stage IV + NWS gridpoint QPF); ERA5-Land sub-daily convective rain intensity (`precip_max1h`); elevation-band gridded SWE + active snowmelt rates (`delta_swe_mid`/`high`); **USBR RISE + USACE CWMS** reservoir fill/headroom/spill-risk + NWS RFC & USACE planned outflow decoder channels; USDM HUC8 drought; stitched 2018+ Multi-NWP (ECMWF + GFS + ICON) real-forecast decoder training (`get_gefs_reforecast.py`) and dead-channel pruning (`windowing.prune_dead_features`).
- [x] **Regional Scaling & Triple-Clock 4-Expert Hydro-MoE:** **205 vetted perennial gauges** (192 Mountain West + 13 West Virginia/Appalachia); EPA StreamCat & Global HydroATLAS `static_input` (`karst_perm_idx`, `degree_of_regulation`) + area-normalized specific discharge (`mm/day`); **Triple-Clock MTS-LSTM + 4-Expert Soft Hydro-MoE** (`triple_clock_model.py`) with zero-copy `bf16` training, Jozefowicz forget-gate bias initialization, spike-preserving rising-limb peak loss, and leave-basin-out cross-validation (`crossval.py --mode leave-basin-out`).
- [x] **Probabilistic 14-day forecasts & Level-2 Meta-Fusion:** multi-member ensembles outputting calibrated 5/25/50/75/95% non-crossing `flow_quantiles` (split-conformal per-lead, per-station, and rising-limb calibration), fused with hourly kinematic upstream routing, Tabular GBDT, and NWS RFC priors via `fusion.py` + `meta_stacker.py` — see [docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md).
- [x] **Quality-gated Zero-Auth Mobile Releases ($0 Inference):** every passing `Weekly ML Training` run trains on PyTorch 2.x (hosted `github_cpu` CI default, or `rtx6000_ada_torch` Triple-Clock Hydro-MoE on RTX 6000 Ada `bf16` + Privileged Teacher Distillation from **SMAP + SNODAS + GRACE-FO + MRMS**), exports compact zero-auth CoreML 8+ FP16 (`OpenFlowStudent.mlpackage.zip`, iOS 18+ Apple Neural Engine rolled `mil.lstm`) + ONNX Runtime (`OpenFlowStudent.onnx`, `OpenFlowMeta.onnx`, $0 / zero credentials at inference) with SHA-256 `manifest.json` and post-training hindcast charts (`hindcast.py`), and `feature_feed.py` publishes daily input tensors to `forecast-archive` — see [docs/INFERENCE.md](docs/INFERENCE.md).
- [x] **Continuous verification:** held-out `quality_report` + post-training hindcast charts (`hindcast.py`) + real-forecast scoring (`live_forcing.py`), leave-water-years-out & leave-basin-out CV (`crossval.py`), hourly `Routing Crest Backtest` on 2015–present floods (`crest_backtest.py`), and daily live archive scoring (`score_archive.py`) — see [docs/VERIFICATION.md](docs/VERIFICATION.md).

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
| **Tests** | `.github/workflows/tests.yml` | Push (`dev`/`main`), PRs, manual | Runs offline unit suite + PyTorch model, distillation & export parity tests |

## Documentation

- **[OpenFlow Wiki](https://github.com/tmart234/OpenFlow/wiki)** — project overview, ML training guide, routing & fusion, mobile deployment guide, and data-source API reference
- **[docs/GPU_TRAINING.md](docs/GPU_TRAINING.md)** — GitHub Actions 4-hour CPU budget guardrails, local NVIDIA RTX 6000 training (`scripts/train_rtx6000.sh`), and self-hosted GPU runner setup
- **[docs/INFERENCE.md](docs/INFERENCE.md)** — canonical tensor contract, scaling/inversion rules, CoreML 8+ / ONNX notes, and Daily Mobile Feature Feed spec
- **[docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md)** — LSTM architecture rationale, ablation experiments, and quantile calibration record
- **[docs/VERIFICATION.md](docs/VERIFICATION.md)** — ML quality reports, live-forcing gap, routing crest backtest results, and per-river guidance
- **[openFlowML/data/README.md](openFlowML/data/README.md)** — data modules, basin travel-time zones, feature store, and static attributes
