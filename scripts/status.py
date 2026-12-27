#!/usr/bin/env python3
"""
Overall OpenFlow RTX 6000 pipeline progress & ETA dashboard (all stages + training).

Parses ~/openflow_rtx6000.log (or --log PATH) and reports:
  - Total weighted % done across data prefetch, feature store, GPU training, and mobile export
  - Per-stage status, % done, and remaining ETA
  - Live tmux session state and NVIDIA RTX 6000 Ada telemetry

Usage:
    python3 scripts/status.py
    python3 scripts/status.py --watch 10
"""

import argparse
import os
import re
import subprocess
import time
from typing import Dict, Optional

DEFAULT_LOG = os.path.expanduser("~/openflow_rtx6000.log")


def _regional_site_count() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(repo_root, ".github", "site_ids_regional.txt")
    try:
        with open(path) as f:
            n = sum(1 for ln in f if ln.strip() and not ln.strip().startswith("#"))
            if n > 0:
                return n
    except OSError:
        pass
    return 192


# Ordered pipeline stages: (key, label, marker_regex, default_weight_min)
STAGES = [
    ("smap",   "1. NASA Earthdata SMAP",       r"Pre-extracting NASA Earthdata SMAP", 360.0),
    ("era5",   "2. Open-Meteo S3 ERA5/SWE",    r"Pre-extracting Open-Meteo S3 ERA5",   35.0),
    ("nwm",    "3. NOAA NWM v3.0 S3 Priors",   r"Pre-extracting NOAA NWM v3\.0",       75.0),
    ("fstore", f"4. Feature Store Sync ({_regional_site_count()})", r"Syncing Feature Store", 80.0),
    ("refc",   "5. Archived Weather Forecasts", r"get_gefs_reforecast|\(issue_date",     5.0),
    ("train",  "6. RTX 6000 Ada Triple-Clock Hydro-MoE", r"Compute configured:|PyTorch compute:|Triple-Clock|Training member|Epoch 1/", 180.0),
    ("export", "7. Quality Gate & Export",     r"Running held-out quality gate|Exporting CoreML|ONNX export verified|CoreML export complete|Mobile bundle", 5.0),
]


def _bar(pct: float, width: int = 30) -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int(round(width * pct / 100.0))
    return "[" + "#" * filled + "-" * (width - filled) + f"] {pct:5.1f}%"


def _fmt_min(mins: float) -> str:
    if mins < 1.0:
        return f"{int(round(mins * 60))}s"
    if mins < 90.0:
        return f"{mins:.0f}m"
    h = int(mins // 60)
    m = int(round(mins % 60))
    return f"{h}h {m:02d}m"


def _gpu_line() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            name, util, used, total, temp, pwr = [x.strip() for x in out.split(",")]
            return f"{name} | util {util}% | VRAM {used}/{total} MiB | {temp}C | {pwr}W"
    except Exception:
        pass
    return "GPU telemetry unavailable"


def _tmux_running() -> bool:
    try:
        subprocess.check_output(["tmux", "has-session", "-t", "openflow"], stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


def parse_log(log_path: str) -> dict:
    if not os.path.exists(log_path):
        return {"exists": False}
    text = open(log_path, errors="replace").read()
    lines = text.splitlines()

    # Check if optional prefetch stages were skipped (e.g. disable_smap / disable_prior=true)
    smap_enabled = bool(re.search(r"Pre-extracting NASA Earthdata SMAP", text))
    nwm_enabled = bool(re.search(r"Pre-extracting NOAA NWM v3\.0", text))
    done_all = bool(re.search(r"==> Done! Artifacts written", text))

    # Determine highest stage reached
    active_idx = -1
    for idx, (key, _, pat, _) in enumerate(STAGES):
        if re.search(pat, text):
            active_idx = idx
    if done_all:
        active_idx = len(STAGES)

    # Parse fine-grained progress inside each stage
    pcts: Dict[str, float] = {k: 0.0 for k, _, _, _ in STAGES}
    details: Dict[str, str] = {k: "pending" for k, _, _, _ in STAGES}
    stage_eta_min: Dict[str, Optional[float]] = {k: None for k, _, _, _ in STAGES}

    reused_combined = bool(re.search(r"Reusing existing combined_data_all_sites\.csv", text))
    for idx, (key, _, _, _) in enumerate(STAGES):
        if reused_combined and idx < 5:
            pcts[key] = 100.0
            details[key] = "cached"
        elif key == "smap" and not smap_enabled:
            pcts[key] = 100.0
            details[key] = "skipped"
        elif key == "nwm" and not nwm_enabled and active_idx >= 3:
            pcts[key] = 100.0
            details[key] = "skipped"
        elif idx < active_idx:
            pcts[key] = 100.0
            details[key] = "done"

    # Stage 1: SMAP
    m_smap = list(re.finditer(
        r"SMAP:\s+(\d+)/(\d+)\s+\(([\d.]+)%\)\s+\|\s+([\d.]+)/min\s+\|\s+elapsed=([\d.]+)m\s+\|\s+eta=([\d.]+)m",
        text,
    ))
    if m_smap:
        g = m_smap[-1]
        pcts["smap"] = float(g.group(3))
        stage_eta_min["smap"] = float(g.group(6))
        details["smap"] = f"{g.group(1)}/{g.group(2)} ({g.group(4)}/min, eta {_fmt_min(float(g.group(6)))})"
    elif active_idx == 0:
        details["smap"] = "starting workers..."
    if re.search(r"SMAP prefetch complete", text):
        pcts["smap"] = 100.0
        stage_eta_min["smap"] = 0.0
        details["smap"] = "done"

    # Stage 2: ERA5 S3
    m_era = list(re.finditer(
        r"ERA5 S3 progress:\s+(\d+)/(\d+)\s+periods\s+\(([\d.]+)%\)\s+\|\s+elapsed=(\d+)s\s+\|\s+eta=(\d+)s",
        text,
    ))
    if m_era:
        g = m_era[-1]
        done_p, tot_p = int(g.group(1)), int(g.group(2))
        # First 21 periods are full years (~18x heavier than the 88 21-day chunks)
        yr_w = min(done_p, 21) * 12.0 + max(0, done_p - 21) * 1.0
        tot_w = min(tot_p, 21) * 12.0 + max(0, tot_p - 21) * 1.0
        pcts["era5"] = 100.0 * yr_w / max(1.0, tot_w)
        el_s = float(g.group(4))
        rem_min = ((el_s / max(1.0, yr_w)) * max(0.0, tot_w - yr_w)) / 60.0
        stage_eta_min["era5"] = rem_min
        details["era5"] = f"{done_p}/{tot_p} periods (eta {_fmt_min(rem_min)})"
    if re.search(r"ERA5 S3 prefetch complete", text):
        pcts["era5"] = 100.0
        stage_eta_min["era5"] = 0.0
        details["era5"] = "done"

    # Stage 3: NWM v3
    m_nwm = list(re.finditer(
        r"NWM:\s+(\d+)/(\d+)\s+chunks\s+\(([\d.]+)%\).*?eta=([\d.]+)m",
        text,
    ))
    if m_nwm:
        g = m_nwm[-1]
        pcts["nwm"] = float(g.group(3))
        stage_eta_min["nwm"] = float(g.group(4))
        details["nwm"] = f"{g.group(1)}/{g.group(2)} chunks (eta {_fmt_min(float(g.group(4)))})"
    if re.search(r"NWM v3 prefetch complete", text):
        pcts["nwm"] = 100.0
        stage_eta_min["nwm"] = 0.0
        details["nwm"] = "done"

    # Stage 4: Feature Store
    m_fs = list(re.finditer(
        r"Feature store:\s+(\d+)/(\d+)\s+\(([\d.]+)%\)\s+\|\s+elapsed=([\d.]+)m\s+\|\s+eta=([\d.]+)m",
        text,
    ))
    if m_fs:
        g = m_fs[-1]
        pcts["fstore"] = float(g.group(3))
        stage_eta_min["fstore"] = float(g.group(5))
        details["fstore"] = f"{g.group(1)}/{g.group(2)} stations (eta {_fmt_min(float(g.group(5)))})"

    # Stage 6: Training (real per-epoch timing + member/refit/student/triple-clock tracking)
    if active_idx == 5:
        from datetime import datetime as _dt
        ep_matches = re.findall(
            r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ - INFO - (?:Training member \d+/\d+ [—-] |Student Distill )?Epoch (\d+)/(\d+)",
            text,
        )
        n_epochs = len(ep_matches) or len(re.findall(r"Epoch \d+/\d+", text))
        mem_headers = re.findall(r"Training member (\d+)/(\d+)(?!\s*[—-]\s*Epoch)", text)
        mem_any = re.findall(r"Training member (\d+)/(\d+)", text)
        mem_matches = mem_headers or mem_any
        n_members = int(mem_matches[-1][1]) if mem_matches else 3
        cur_member = int(mem_matches[-1][0]) if mem_matches else 1
        is_tc = bool(re.search(r"triple_clock=1|Triple-Clock|IndexedTripleClock", text))
        in_distill = bool(re.search(r"Student Distill Epoch", text))
        in_meta = bool(re.search(r"Tabular GBDT|OpenFlowMeta|Training Level-2", text))
        in_refit = (not in_distill) and (not is_tc) and (len(mem_headers) > n_members or bool(re.search(r"Refit member", text)))
        # Estimate total epochs: Triple-Clock (~16/member + ~12 distill) vs Dual-Clock (~14/member + ~6/refit + ~15 distill)
        has_distill = "rtx6000_ada_torch" in text or is_tc or in_distill
        est_total_ep = max(
            n_epochs + 2,
            (n_members * 16 + 12) if is_tc else (n_members * 20 + (15 if has_distill else 0)),
        )
        if in_distill:
            d_m = re.findall(r"Student Distill Epoch (\d+)/(\d+)", text)
            if d_m:
                d_cur, d_tot = int(d_m[-1][0]), int(d_m[-1][1])
                est_total_ep = max(n_epochs + (d_tot - d_cur), 1)
        if in_meta:
            pcts["train"] = 97.0
        else:
            pcts["train"] = min(96.0, 100.0 * n_epochs / est_total_ep) if n_epochs else 2.0
        phase = (
            "GBDT / Meta-Stacker" if in_meta
            else ("student distill" if in_distill
                  else (f"refit {cur_member}/{n_members}" if in_refit
                        else f"member {cur_member}/{n_members}"))
        )
        eta_str = ""
        deltas = []
        if len(ep_matches) >= 2:
            ts = [_dt.strptime(m[0], "%Y-%m-%d %H:%M:%S").timestamp() for m in ep_matches]
            deltas = [ts[i] - ts[i - 1] for i in range(1, len(ts)) if 1.0 <= (ts[i] - ts[i - 1]) <= 3600.0]
        elif len(ep_matches) == 1:
            m_start = re.findall(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ - INFO - (?:Training member 1/|Triple-Clock)", text)
            if m_start:
                t0 = _dt.strptime(m_start[-1], "%Y-%m-%d %H:%M:%S").timestamp()
                t1 = _dt.strptime(ep_matches[0][0], "%Y-%m-%d %H:%M:%S").timestamp()
                if 5.0 <= (t1 - t0) <= 3600.0:
                    deltas = [t1 - t0]
        if deltas and not in_meta:
            recent = deltas[-5:]
            min_per_ep = (sum(recent) / len(recent)) / 60.0
            rem_ep = max(1, est_total_ep - n_epochs)
            stage_eta_min["train"] = rem_ep * min_per_ep
            eta_str = f", {_fmt_min(min_per_ep)}/ep, eta {_fmt_min(stage_eta_min['train'])}"
        details["train"] = f"{phase}, ep {n_epochs}/~{est_total_ep}{eta_str}"

    if done_all:
        for k, _, _, _ in STAGES:
            pcts[k] = 100.0
            if details[k] != "skipped":
                details[k] = "done"
            stage_eta_min[k] = 0.0

    # Weighted total % across ALL active stages (including GPU training & export!)
    total_weight = 0.0
    done_weight = 0.0
    total_eta_min = 0.0
    for key, _, _, w in STAGES:
        if (key == "smap" and not smap_enabled) or (key == "nwm" and not nwm_enabled) or details[key] in ("skipped", "cached"):
            continue
        # Dynamically replace default weight with measured total for active stage if known
        eff_w = w
        if stage_eta_min[key] is not None and 0.0 < pcts[key] < 100.0:
            est_total = stage_eta_min[key] / max(0.01, (1.0 - pcts[key] / 100.0))
            eff_w = max(1.0, est_total)
        total_weight += eff_w
        done_weight += eff_w * (pcts[key] / 100.0)
        if pcts[key] < 100.0:
            if stage_eta_min[key] is not None:
                total_eta_min += stage_eta_min[key]
            else:
                total_eta_min += eff_w * (1.0 - pcts[key] / 100.0)

    overall_pct = 100.0 * done_weight / max(1e-6, total_weight)
    return {
        "exists": True,
        "overall_pct": overall_pct,
        "total_eta_min": total_eta_min,
        "active_idx": active_idx,
        "done_all": done_all,
        "paused_before_train": bool(re.search(r"PAUSED BEFORE STAGE 6", text)) and not bool(re.search(r"resuming Stage 6", text)),
        "pcts": pcts,
        "details": details,
        "stage_eta_min": stage_eta_min,
        "running": _tmux_running(),
        "gpu": _gpu_line(),
        "last_line": lines[-1] if lines else "",
    }


def render(log_path: str) -> None:
    st = parse_log(log_path)
    if not st.get("exists"):
        print(f"No log found at {log_path}")
        return
    _paused = bool(st.get("paused_before_train"))
    state = ("COMPLETED" if st["done_all"]
             else ("PAUSED BEFORE STAGE 6 (awaiting confirmation)" if _paused
                   else ("RUNNING (tmux: openflow)" if st["running"] else "STOPPED")))
    print(f"OpenFlow RTX 6000 Pipeline  |  State: {state}")
    print(f"TOTAL PROGRESS (data + GPU training + export): {_bar(st['overall_pct'], 32)}  |  Total ETA: {_fmt_min(st['total_eta_min'])}")
    print(f"GPU: {st['gpu']}")
    print("-" * 88)
    for idx, (key, label, _, _) in enumerate(STAGES):
        mark = "*" if idx == st["active_idx"] else ("+" if st["pcts"][key] >= 100.0 else " ")
        print(f" {mark} {label:<28} {_bar(st['pcts'][key], 20)}  {st['details'][key]}")
    print("-" * 88)
    print(f"Last log: {st['last_line'][:110]}")


def main() -> int:
    p = argparse.ArgumentParser(description="OpenFlow overall pipeline progress & ETA dashboard")
    p.add_argument("--log", default=DEFAULT_LOG)
    p.add_argument("--watch", type=int, default=0, help="Refresh every N seconds")
    args = p.parse_args()
    if args.watch > 0:
        try:
            while True:
                os.system("clear")
                render(args.log)
                time.sleep(args.watch)
        except KeyboardInterrupt:
            return 0
    else:
        render(args.log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
