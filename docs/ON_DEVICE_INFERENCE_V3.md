# OpenFlow v3 On-Device Inference Contract (iOS 18+ CoreML 8+ & CPU ONNX)

**Zero-Server-Cost (`$0/mo`) Architecture:** Every river forecast—whether for a Colorado snowmelt canyon, a Western US regional reach, or a Chilean Patagonian glacial river—executes 100% locally on the user's iPhone (Apple Silicon Neural Engine / CPU, iOS 18+) or modern laptop CPU with **zero backend inference servers**.

---

## 1. Versioned Release Bundle (`manifest.json`)

Published directly via GitHub Releases by `openFlowML/export_mobile_bundle.py` (`format: "openflow_mobile_v3_triple_clock"`):

| Artifact | Purpose | Typical Size |
|---|---|---|
| `OpenFlowStudent.mlpackage.zip` | Distilled Triple-Clock `MTS-LSTM` (CoreML 8+ `iOS18` MLProgram FP16, 5 native rolled `mil.lstm` ops) | ~0.5–2.5 MB |
| `OpenFlowStudent.onnx` | CPU ONNX Runtime equivalent (`< 1e-4` numerical parity with PyTorch) | ~1.1–3.5 MB |
| `OpenFlowMeta.mlpackage.zip` | Level-2 Masked Convex Meta-Stacker + Split-Conformal Calibrator (FP16 CoreML 8+) | < 50 KB |
| `OpenFlowMeta.onnx` | CPU ONNX Runtime equivalent (`< 1e-4` parity) | < 50 KB |
| `basins.sqlite` | Compact Global HydroATLAS static catalog (14 attributes + Saxton-Rawls soil hydraulics for US + Chile + Caravan) | ~0.2–4 MB |
| `mobile_contract.json` | Machine-readable tensor names, shapes, feature order, scalers, and API templates | < 20 KB |
| `golden_parity_vectors.json` | Deterministic Colorado (`DWR:CLAFTCCO`) + Chilean Patagonia (`DGA:10704002`) test vectors | ~150 KB |
| `manifest.json` | Unified SHA-256 digests, byte counts, rolled LSTM op count, and parity diffs | < 5 KB |

**Client Update Check:** Verify SHA-256 of every downloaded file against `manifest.json` before swapping models atomically.

---

## 2. Direct Zero-Auth Public API Calls From the iPhone (2–3 Calls)

Because every device fetches directly from public endpoints under its own IP, there is no central server or rate-limit bottleneck:

1. **Call 1 — Local Gauge Streamflow (Hourly + Daily History):**
   - **US (USGS):** `https://nwis.waterservices.usgs.gov/nwis/iv/?sites={id}&parameterCd=00060&period=P92D&format=json` (plus `dv` once on first open for 365-day seasonal cache).
   - **Colorado (DWR):** `https://dwr.state.co.us/Rest/GET/api/v2/telemetrystations/telemetrytimeserieshour/?abbrev={id}&parameter=DISCHRG`
   - **Chile (DGA):** `https://snia.mop.gob.cl/dga/api/estaciones/{id}/caudal_diario` (and `/caudal_horario` when telemetered).
2. **Call 2 — Batched Global Multi-NWP Weather & Land State (Single JSON Request):**
   - `https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&models=ecmwf_ifs025,gfs_seamless,icon_seamless&past_days=92&forecast_days=14&hourly=temperature_2m,precipitation,shortwave_radiation,soil_moisture_0_to_7cm,soil_moisture_7_to_28cm,soil_moisture_28_to_100cm,soil_moisture_100_to_255cm,soil_temperature_0_to_7cm,snow_depth&daily=temperature_2m_min,temperature_2m_max,precipitation_sum,et0_fao_evapotranspiration,shortwave_radiation_sum&timezone=auto`
   - Blend available models (`ecmwf_ifs025`, `gfs_seamless`, `icon_seamless`) for each lead day and compute causal inter-model standard deviation (`precip_spread_intermodel`, `temp_spread_intermodel`).
   - **Clock 1 Seasonal Cache:** On first open of a new river, fetch `archive-api.open-meteo.com/v1/archive` for the prior 365 days and persist compressed 10-day summaries in local CoreData/SQLite; subsequent refreshes roll forward incrementally using only `past_days=92`.
3. **Call 3 (Optional Hydrological Prior):**
   - **Global / Chile:** `https://flood-api.open-meteo.com/v1/flood?latitude={lat}&longitude={lon}&daily=river_discharge,river_discharge_mean,river_discharge_p25,river_discharge_p75&past_days=14&forecast_days=14&ensemble=true`
   - **US (optional booster):** `https://api.water.noaa.gov/nwps/v1/reaches/{reach_id}/streamflow?series=medium_range_blend`
   - Causally align prior to local gauge flow using the median ratio over overlapping observed days (`<= today`, clamped to `[0.2, 5.0]`).

---

## 3. Causal On-Device Math (Parity-Tested Against Python)

Reference Swift implementation lives in [OpenFlowOnDeviceMath.swift](swift/OpenFlowOnDeviceMath.swift):

1. **Hemisphere-Aligned Solar Phase (`doy_sin`, `doy_cos`):**
   - `angle = 2 * pi * (day_of_year - 1) / (is_leap ? 366 : 365)`
   - If `latitude < 0` (Southern Hemisphere, e.g. Chile/Patagonia): `angle += pi` so austral summer (January) matches boreal summer (July).
2. **Specific Discharge & Log-Z Scaling:**
   - `q_mm_day = q_cfs * (2.446575545 / area_km2)`
   - `z = (log1p(max(x, 0)) - mean) / scale` (for `transform == "log1p"`), else `(x - mean) / scale`.
   - Invert: `q_mm_day = max(expm1(z * scale + mean), 0)` → `q_cfs = q_mm_day * (area_km2 / 2.446575545)`.
3. **Eckhardt Recursive Baseflow (`alpha = 0.98`, `bfi_max = 0.80`):**
   - `b[0] = min(q[0], bfi_max * q[0])`
   - `b[t] = min(((1 - bfi_max) * alpha * b[t-1] + (1 - alpha) * bfi_max * q[t]) / (1 - alpha * bfi_max), q[t])`
4. **Glacial Ablation Index (Patagonia / Alpine):**
   - `glacier_melt_idx = max(temp_mean_c, 0) * (1 + max(srad_wm2, 0) / 250.0) * (glacier_pct / 100.0)`
5. **14-Feature Static Catchment Vector (`basins.sqlite`):**
   - Read `global_features_json` for `site_id`, apply `(raw - mean) / scale` from `mobile_contract.json -> catalog.static_scalers` in exact order:
     `log_area_km2, elev_mean_m, slope_mean, aridity_idx, precip_mean_mm, snow_frac_precip, tmean_c, soil_sand_pct, soil_clay_pct, soil_depth_cm, karst_perm_idx, forest_pct, glacier_pct, degree_of_regulation`.
6. **Mass-Conserving Diurnal Tail Synthesis (Hours 96–336 / Days 5–14):**
   - Given Clock 2 daily means `daily_tail_cfs[d]` and `tail_diurnal[d] = (amp, peak_sin, peak_cos)` with `amp = clip(amp, 0, 0.85)`:
     - `wave[h] = peak_cos * cos(2*pi*h/24) + peak_sin * sin(2*pi*h/24)` for `h = 0..23` (subtract mean over `0..23`).
     - `q_h = max(daily[d] * (1 + amp * wave[h]), 0)` renormalized so `mean(q_h[0..23]) == daily[d]` identically.

---

## 4. CoreML Tensor Contract

### `OpenFlowStudent.mlpackage` (Triple-Clock `MTS-LSTM`)
- **Inputs (`Float32`):**
  - `encoder_input`: `[1, 60, F_enc]` (distilled 28 features)
  - `decoder_input`: `[1, 14, F_dec]` (distilled 18 features)
  - `persistence_input`: `[1, 2]` (anchor-day scaled `[Min Flow, Max Flow]`)
  - `hourly_encoder_input`: `[1, 72, 8]` (or zeros when river is daily-only)
  - `hourly_decoder_input`: `[1, 96, 8]`
  - `hourly_persistence_input`: `[1, 1]`
  - `static_input`: `[1, 14]` (scaled Global HydroATLAS attributes)
  - `seasonal_input`: `[1, 36, 8]` (36 × 10-day water-year blocks)
- **Outputs (`Float32`):**
  - `daily_flow`: `[1, 14, 2]`
  - `hourly_flow`: `[1, 96, 1]` (native Hours 0–96)
  - `tail_diurnal`: `[1, 10, 3]` (Days 5–14 diurnal envelope)
  - `daily_quantiles`: `[1, 14, 2, 5]` (`q05, q25, q50, q75, q95`)
  - `hourly_quantiles`: `[1, 96, 1, 5]`

### `OpenFlowMeta.mlpackage` (Level-2 Meta-Stacker)
- **Inputs (`Float32`):**
  - `l1_preds`: `[1, T, 4]` in `log1p(cfs)` space (`[neural, routing, gbdt, prior]`)
  - `l1_mask`: `[1, T, 4]` (`1.0` available, `0.0` absent — e.g. `[1, 0, 1, 1]` on headwaters or Chilean rivers without upstream routing!)
  - `context`: `[1, T, 5]` (`[lead_norm, neural_width, l1_disagreement, dor_norm, upstream_known]`)
- **Outputs (`Float32`):**
  - `fused_pred`: `[1, T]` (`log1p(cfs)`)
  - `fused_weights`: `[1, T, 4]` (exact `0.0` where `l1_mask == 0`, sums to `1.0`)
  - `fused_quantiles`: `[1, T, 3]` (`[q05, q50, q95]` in `log1p(cfs)`)

---

## 5. Parity Verification (XCTest / CI)

Run `python openFlowML/export_mobile_bundle.py --student-pt ... --meta-pt ... --out-dir dist/` to generate and verify the bundle, then load `golden_parity_vectors.json` inside `OpenFlowMobileTests` using `OpenFlowOnDeviceMath` to assert `< 1e-4` numerical agreement on both:
- `colorado_poudre` (`DWR:CLAFTCCO`, Northern Hemisphere snowmelt + monsoon + active routing)
- `chile_futaleufu` (`DGA:10704002`, Southern Hemisphere `+pi` solar shift + Patagonian glacial melt + GloFAS v4 + masked routing)
