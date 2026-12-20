import Foundation

/// Reference Swift implementation of OpenFlow v3 causal on-device preprocessing
/// and mass-conserving diurnal tail synthesis (Phase E).
///
/// Matches Python (`normalize_data.py`, `hydro_state.py`, `triple_clock_model.py`,
/// `global_catalog.py`) to `< 1e-5` on `golden_parity_vectors.json` for both
/// Northern Hemisphere (Colorado) and Southern Hemisphere (Chile/Patagonia) rivers.
public enum OpenFlowOnDeviceMath {
    public static let cfsToMmDayPerKm2: Double = 2.446575545

    public struct ScalerParam: Codable, Sendable {
        public let mean: Double
        public let scale: Double
        public let transform: String?

        public init(mean: Double, scale: Double, transform: String? = "identity") {
            self.mean = mean
            self.scale = scale
            self.transform = transform
        }
    }

    /// Hemisphere-aligned cyclical solar day-of-year `(doy_sin, doy_cos)`.
    /// Shifts Southern Hemisphere (`latitude < 0`) by `+pi` so austral summer
    /// snowmelt/glacial melt (January) aligns with boreal summer (July).
    public static func solarDayOfYear(
        dayOfYear: Int,
        isLeapYear: Bool,
        latitude: Double?
    ) -> (sinVal: Double, cosVal: Double) {
        let daysInYear = isLeapYear ? 366.0 : 365.0
        var angle = 2.0 * Double.pi * Double(dayOfYear - 1) / daysInYear
        if let lat = latitude, lat.isFinite, lat < 0.0 {
            angle += Double.pi
        }
        return (sin(angle), cos(angle))
    }

    /// Convert volumetric streamflow (cfs) to specific discharge (mm/day).
    public static func cfsToSpecificDischarge(_ qCfs: Double, areaKm2: Double) -> Double {
        precondition(areaKm2 > 0.0, "areaKm2 must be positive")
        return qCfs * (cfsToMmDayPerKm2 / areaKm2)
    }

    /// Convert specific discharge (mm/day) back to volumetric streamflow (cfs).
    public static func specificDischargeToCfs(_ qMmDay: Double, areaKm2: Double) -> Double {
        precondition(areaKm2 > 0.0, "areaKm2 must be positive")
        return qMmDay * (areaKm2 / cfsToMmDayPerKm2)
    }

    /// Forward z-score scaling with optional `log1p` transform.
    public static func scaleValue(_ raw: Double, param: ScalerParam) -> Double {
        let sd = (param.scale.isFinite && param.scale > 1e-8) ? param.scale : 1.0
        let x: Double
        if param.transform == "log1p" {
            x = log1p(max(raw, 0.0))
        } else {
            x = raw
        }
        return (x - param.mean) / sd
    }

    /// Invert scaled value back into physical space (`expm1` when `log1p`).
    public static func invertValue(_ scaled: Double, param: ScalerParam) -> Double {
        let sd = (param.scale.isFinite && param.scale > 1e-8) ? param.scale : 1.0
        let unscaled = scaled * sd + param.mean
        if param.transform == "log1p" {
            return max(expm1(unscaled), 0.0)
        }
        return unscaled
    }

    /// Causal Eckhardt (2005) two-parameter recursive digital baseflow filter.
    public static func eckhardtBaseflow(
        _ q: [Double],
        alpha: Double = 0.98,
        bfiMax: Double = 0.80
    ) -> (baseflow: [Double], quickflowFrac: [Double]) {
        let n = q.count
        if n == 0 { return ([], []) }
        var bf = Array(repeating: 0.0, count: n)
        var qf = Array(repeating: 0.0, count: n)
        let denom = max(1.0 - alpha * bfiMax, 1e-6)
        let q0 = max(q[0].isFinite ? q[0] : 0.0, 0.0)
        bf[0] = min(q0, bfiMax * q0)
        qf[0] = q0 > 1e-6 ? min(max((q0 - bf[0]) / q0, 0.0), 1.0) : 0.0
        for t in 1..<n {
            let qt = max(q[t].isFinite ? q[t] : 0.0, 0.0)
            let raw = ((1.0 - bfiMax) * alpha * bf[t - 1] + (1.0 - alpha) * bfiMax * qt) / denom
            bf[t] = min(max(raw, 0.0), qt)
            qf[t] = qt > 1e-6 ? min(max((qt - bf[t]) / qt, 0.0), 1.0) : 0.0
        }
        return (bf, qf)
    }

    /// Thermal-radiative glacial ablation proxy for Patagonian / alpine basins.
    public static func glacierMeltIndex(
        tempMeanC: Double,
        sradWm2: Double,
        glacierPct: Double
    ) -> Double {
        let gFrac = min(max(glacierPct, 0.0), 100.0) / 100.0
        let tPos = max(tempMeanC.isFinite ? tempMeanC : 0.0, 0.0)
        let sPos = max(sradWm2.isFinite ? sradWm2 : 0.0, 0.0)
        return tPos * (1.0 + sPos / 250.0) * gFrac
    }

    /// Exact mass-conserving diurnal hourly synthesis for Days 5-14 (`Hours 96..336`).
    /// Guarantees `mean(hourly[d*24 ..< (d+1)*24]) == dailyTailCfs[d]` and `>= 0`.
    public static func synthesizeTailHourly(
        dailyTailCfs: [Double],
        tailDiurnal: [[Double]]
    ) -> [Double] {
        precondition(dailyTailCfs.count == tailDiurnal.count)
        var out: [Double] = []
        out.reserveCapacity(dailyTailCfs.count * 24)
        let cosH = (0..<24).map { cos(2.0 * Double.pi * Double($0) / 24.0) }
        let sinH = (0..<24).map { sin(2.0 * Double.pi * Double($0) / 24.0) }

        for (dayIdx, rawDaily) in dailyTailCfs.enumerated() {
            let daily = max(rawDaily, 0.0)
            let params = tailDiurnal[dayIdx]
            let amp = min(max(params[0], 0.0), 0.85)
            let pSin = params[1]
            let pCos = params[2]
            var wave = (0..<24).map { h in pCos * cosH[h] + pSin * sinH[h] }
            let wMean = wave.reduce(0.0, +) / 24.0
            wave = wave.map { $0 - wMean }
            var dayHours = wave.map { max(daily * (1.0 + amp * $0), 0.0) }
            let hMean = dayHours.reduce(0.0, +) / 24.0
            if hMean > 1e-12 {
                let scale = daily / hMean
                dayHours = dayHours.map { $0 * scale }
            } else {
                dayHours = Array(repeating: 0.0, count: 24)
            }
            out.append(contentsOf: dayHours)
        }
        return out
    }
}

/// Decodable container matching `golden_parity_vectors.json` for Swift XCTest parity checks.
public struct OpenFlowGoldenParityDocument: Codable, Sendable {
    public let spec_version: String
    public let cfs_to_mm_day_per_km2: Double
    public let global_static_features: [String]
}
