"""
Legacy PSCam Sensor — Telemetry Benchmark & Calibration Comparator
Compares 3D acceleration telemetry streams between Camera (Virtual Phone) and
DualShock 4 physical hardware IMU for the same Just Dance song to benchmark
accuracy, peak G-forces, time latency, and determine the optimal sensitivity gain.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def parse_telemetry_csv(file_path: str | Path) -> Dict[str, Any]:
    """
    Parses a Legacy PSCam Sensor accelerometer telemetry CSV file.
    Supports both legacy 10-column and extended 13-column schemas.
    """
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"Telemetry log not found: {file_path}")

    timestamps_ms: List[int] = []
    ax_list: List[float] = []
    ay_list: List[float] = []
    az_list: List[float] = []
    mag_list: List[float] = []
    speed_list: List[float] = []
    feedback_list: List[Tuple[int, str]] = []

    detected_source = "unknown"
    detected_map = ""

    # Infer from filename if available: e.g. Levitating_camera_1700000000.csv
    fn_lower = p.name.lower()
    if "_camera_" in fn_lower or fn_lower.endswith("_camera.csv") or "cam" in fn_lower:
        detected_source = "camera"
    elif "_ds4_" in fn_lower or fn_lower.endswith("_ds4.csv") or "ds4" in fn_lower:
        detected_source = "ds4"

    # Extract map name from filename prefix
    parts = p.stem.split("_")
    if len(parts) >= 2 and parts[1] in ("camera", "ds4", "vphone"):
        detected_map = parts[0]

    with open(p, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        col_map: Dict[str, int] = {}
        if header:
            col_map = {str(col).strip().lower(): idx for idx, col in enumerate(header)}

        # Support BOTH the modern 28-column SessionLogger schema (named columns)
        # AND legacy 10/13-column positional benchmark CSV files.
        is_named_schema = ("ax" in col_map and "ay" in col_map and "az" in col_map)
        idx_ts = col_map.get("timestamp_ms", 0) if is_named_schema else 0
        idx_ax = col_map.get("ax", 1) if is_named_schema else 1
        idx_ay = col_map.get("ay", 2) if is_named_schema else 2
        idx_az = col_map.get("az", 3) if is_named_schema else 3
        idx_spd = col_map.get("speed_mps", col_map.get("speed", 4)) if is_named_schema else 4
        idx_src = col_map.get("source", 10) if is_named_schema else 10
        idx_map = col_map.get("song_name", col_map.get("map_name", 11)) if is_named_schema else 11
        idx_fb = col_map.get("game_feedback", 12) if is_named_schema else 12
        min_cols = max(idx_ts, idx_ax, idx_ay, idx_az) + 1

        for row in reader:
            if not row or len(row) < min_cols:
                continue
            try:
                ts = int(float(row[idx_ts]))
                ax = float(row[idx_ax])
                ay = float(row[idx_ay])
                az = float(row[idx_az])
                if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
                    continue
                mag = math.sqrt(ax * ax + ay * ay + az * az)

                spd = float(row[idx_spd]) if len(row) > idx_spd and row[idx_spd].strip() else 0.0
                if not math.isfinite(spd):
                    spd = 0.0

                timestamps_ms.append(ts)
                ax_list.append(ax)
                ay_list.append(ay)
                az_list.append(az)
                mag_list.append(mag)
                speed_list.append(spd)

                # Extended columns if present
                if len(row) > idx_src and row[idx_src].strip():
                    detected_source = row[idx_src].strip().lower()
                if len(row) > idx_map and row[idx_map].strip():
                    detected_map = row[idx_map].strip()
                if len(row) > idx_fb and row[idx_fb].strip():
                    feedback_list.append((ts, row[idx_fb].strip().upper()))

            except (ValueError, IndexError):
                continue

    if not timestamps_ms:
        raise ValueError(f"Telemetry log '{p.name}' contains no valid data rows.")

    ts_arr = np.array(timestamps_ms, dtype=np.int64)
    mag_arr = np.array(mag_list, dtype=np.float32)
    speed_arr = np.array(speed_list, dtype=np.float32)
    ax_arr = np.array(ax_list, dtype=np.float32)
    ay_arr = np.array(ay_list, dtype=np.float32)
    az_arr = np.array(az_list, dtype=np.float32)

    # Guarantee monotonic time ordering for np.interp
    if len(ts_arr) > 1 and np.any(np.diff(ts_arr) < 0):
        order = np.argsort(ts_arr, kind="mergesort")
        ts_arr = ts_arr[order]
        mag_arr = mag_arr[order]
        speed_arr = speed_arr[order]
        ax_arr = ax_arr[order]
        ay_arr = ay_arr[order]
        az_arr = az_arr[order]

    # Normalize relative time to start at 0.0 seconds
    time_s = (ts_arr - ts_arr[0]) / 1000.0
    duration_s = float(time_s[-1]) if len(time_s) > 0 else 0.0
    hz = float(len(time_s) / duration_s) if duration_s > 0.1 else 0.0

    peak_g = float(np.max(mag_arr)) if len(mag_arr) > 0 else 1.0
    p95_g = float(np.percentile(mag_arr, 95)) if len(mag_arr) > 0 else 1.0
    p99_g = float(np.percentile(mag_arr, 99)) if len(mag_arr) > 0 else 1.0
    mean_g = float(np.mean(mag_arr)) if len(mag_arr) > 0 else 1.0

    return {
        "file_path": str(p.resolve()),
        "file_name": p.name,
        "source": detected_source,
        "map_name": detected_map or "UnknownSong",
        "sample_count": len(timestamps_ms),
        "duration_s": round(duration_s, 2),
        "sample_rate_hz": round(hz, 1),
        "peak_g": round(peak_g, 3),
        "p95_g": round(p95_g, 3),
        "p99_g": round(p99_g, 3),
        "mean_g": round(mean_g, 3),
        "time_s": time_s,
        "mag_g": mag_arr,
        "ax": ax_arr,
        "ay": ay_arr,
        "az": az_arr,
        "speed": speed_arr,
        "feedbacks": feedback_list,
    }


def compare_telemetries(
    camera_data: Dict[str, Any] | str | Path,
    ds4_data: Dict[str, Any] | str | Path,
    current_sensitivity: float = 1.2,
    target_hz: float = 60.0,
) -> Dict[str, Any]:
    """
    Compares two telemetry runs of the same song (Camera vs DualShock 4),
    performing dynamic time alignment (cross-correlation), peak matching,
    latency calculation, and optimal sensitivity suggestion.
    """
    if not isinstance(camera_data, dict):
        camera_data = parse_telemetry_csv(camera_data)
    if not isinstance(ds4_data, dict):
        ds4_data = parse_telemetry_csv(ds4_data)

    cam_time = camera_data["time_s"]
    cam_mag = camera_data["mag_g"]
    ds4_time = ds4_data["time_s"]
    ds4_mag = ds4_data["mag_g"]

    # Common duration
    common_duration = min(camera_data["duration_s"], ds4_data["duration_s"])
    if common_duration < 2.0:
        raise ValueError("Logs are too short for meaningful benchmark (< 2.0s).")

    # Uniform resampling grid at target_hz (default 60 FPS)
    dt = 1.0 / target_hz
    grid_t = np.arange(0.0, common_duration, dt)

    cam_interp = np.interp(grid_t, cam_time, cam_mag)
    ds4_interp = np.interp(grid_t, ds4_time, ds4_mag)

    # Center curves by removing mean gravity baseline (~1.0G)
    cam_centered = cam_interp - np.mean(cam_interp)
    ds4_centered = ds4_interp - np.mean(ds4_interp)

    # Cross-correlation to find optimal alignment lag within +- 5.0 seconds,
    # capped to at most 1/3 of the series so short logs always preserve >= 67% overlap.
    max_lag_samples = min(int(5.0 * target_hz), max(1, len(cam_centered) // 3))
    correlation = np.correlate(ds4_centered, cam_centered, mode="full")
    lags = np.arange(-len(cam_centered) + 1, len(ds4_centered))

    # Restrict search within [-max_lag_samples, +max_lag_samples]
    valid_mask = (lags >= -max_lag_samples) & (lags <= max_lag_samples)
    lags_window = lags[valid_mask]
    corr_window = correlation[valid_mask]

    best_idx = np.argmax(corr_window)
    best_lag_samples = lags_window[best_idx]
    lag_ms = round(float(best_lag_samples * dt * 1000.0), 1)

    # Shift camera curve according to best lag
    if best_lag_samples > 0:
        aligned_ds4 = ds4_interp[best_lag_samples:]
        aligned_cam = cam_interp[: len(aligned_ds4)]
        aligned_t = grid_t[: len(aligned_ds4)]
    elif best_lag_samples < 0:
        shift = abs(best_lag_samples)
        aligned_cam = cam_interp[shift:]
        aligned_ds4 = ds4_interp[: len(aligned_cam)]
        aligned_t = grid_t[: len(aligned_cam)]
    else:
        aligned_cam = cam_interp
        aligned_ds4 = ds4_interp
        aligned_t = grid_t

    # Compute Pearson correlation coefficient R on aligned segment
    c_norm_cam = aligned_cam - np.mean(aligned_cam)
    c_norm_ds4 = aligned_ds4 - np.mean(aligned_ds4)
    denom = np.sqrt(np.sum(c_norm_cam**2) * np.sum(c_norm_ds4**2))
    pearson_r = float(np.sum(c_norm_cam * c_norm_ds4) / denom) if denom > 1e-6 else 0.0

    # Dynamic peak analysis (acceleration peaks above 1.4G)
    cam_peaks = aligned_cam[aligned_cam > 1.4]
    ds4_peaks = aligned_ds4[aligned_ds4 > 1.4]

    cam_peak_val = float(np.percentile(cam_peaks, 90)) if len(cam_peaks) > 5 else float(np.percentile(aligned_cam, 95))
    ds4_peak_val = float(np.percentile(ds4_peaks, 90)) if len(ds4_peaks) > 5 else float(np.percentile(aligned_ds4, 95))

    # Base gravity subtraction for ratio calculation: G_dynamic = G_peak - 1.0G
    dyn_cam = max(0.2, cam_peak_val - 1.0)
    dyn_ds4 = max(0.2, ds4_peak_val - 1.0)
    gain_ratio = dyn_ds4 / dyn_cam

    suggested_sensitivity = round(float(current_sensitivity * gain_ratio), 2)
    suggested_sensitivity = max(0.5, min(3.5, suggested_sensitivity))

    # Subsample aligned preview points for UI charting (up to 300 points)
    step = max(1, len(aligned_t) // 250)
    chart_t = [round(float(v), 2) for v in aligned_t[::step]]
    chart_cam = [round(float(v), 2) for v in aligned_cam[::step]]
    chart_ds4 = [round(float(v), 2) for v in aligned_ds4[::step]]

    return {
        "map_name": camera_data.get("map_name") or ds4_data.get("map_name") or "UnknownSong",
        "camera_file": camera_data["file_name"],
        "ds4_file": ds4_data["file_name"],
        "aligned_duration_s": round(float(aligned_t[-1] if len(aligned_t) else 0.0), 1),
        "correlation_pct": round(float(pearson_r * 100.0), 1),
        "lag_ms": lag_ms,
        "cam_max_g": camera_data["peak_g"],
        "ds4_max_g": ds4_data["peak_g"],
        "cam_p95_g": camera_data["p95_g"],
        "ds4_p95_g": ds4_data["p95_g"],
        "cam_sample_rate": camera_data["sample_rate_hz"],
        "ds4_sample_rate": ds4_data["sample_rate_hz"],
        "current_sensitivity": round(float(current_sensitivity), 2),
        "gain_ratio": round(float(gain_ratio), 3),
        "suggested_sensitivity": suggested_sensitivity,
        "chart_t": chart_t,
        "chart_cam": chart_cam,
        "chart_ds4": chart_ds4,
    }


def find_available_benchmarks(logs_dir: str | Path) -> List[Dict[str, Any]]:
    """
    Scans the logs folder and identifies songs that have both a Camera log
    and a DualShock 4 log, ready for 1-click comparison.
    """
    p = Path(logs_dir)
    if not p.is_dir():
        return []

    csv_files = list(p.glob("*.csv"))
    groups: Dict[str, Dict[str, Path]] = {}

    pattern = re.compile(r"^(.+?)_(camera|ds4|vphone)(?:_.*)?$", re.IGNORECASE)
    for f in csv_files:
        m = pattern.match(f.stem)
        if m:
            map_name = m.group(1)
            tag = m.group(2).lower()
            resolved_tag = "camera" if tag in ("camera", "vphone") else "ds4"
            if map_name not in groups:
                groups[map_name] = {}
            # Keep latest file per tag
            if resolved_tag not in groups[map_name] or f.stat().st_mtime > groups[map_name][resolved_tag].stat().st_mtime:
                groups[map_name][resolved_tag] = f

    benchmarks = []
    for map_name, data in groups.items():
        benchmarks.append({
            "map_name": map_name,
            "has_camera": "camera" in data,
            "has_ds4": "ds4" in data,
            "is_ready": ("camera" in data and "ds4" in data),
            "camera_path": str(data["camera"].resolve()) if "camera" in data else "",
            "ds4_path": str(data["ds4"].resolve()) if "ds4" in data else "",
        })

    # Sort ready benchmarks first, then alphabetically
    benchmarks.sort(key=lambda b: (not b["is_ready"], b["map_name"]))
    return benchmarks


# =============================================================================
# Offline Kinematic Regression Suite (Skalitz Tracking Engine)
# =============================================================================

def _make_kinematic_pose(hand_x: float, hand_y: float, hand_z: float) -> List[Tuple[float, float, float, float]]:
    """Builds a clean 25-joint Kinect v2 standing skeleton with right arm positioned at `(hand_x, hand_y, hand_z)`."""
    pose: List[Tuple[float, float, float, float]] = [
        (0.0, 1.00, 2.00, 0.95),   # 0 SpineBase
        (0.0, 1.24, 2.00, 0.95),   # 1 SpineMid
        (0.0, 1.61, 1.99, 0.95),   # 2 Neck (derived, rebuilt below)
        (0.0, 1.72, 1.98, 0.95),   # 3 Head
        (-0.20, 1.48, 2.00, 0.95), # 4 ShoulderLeft
        (-0.24, 1.20, 1.98, 0.95), # 5 ElbowLeft
        (-0.25, 0.95, 1.96, 0.95), # 6 WristLeft
        (-0.25, 0.85, 1.96, 0.95), # 7 HandLeft
        (0.20, 1.48, 2.00, 0.95),  # 8 ShoulderRight
        (0.24, 1.20, 1.98, 0.95),  # 9 ElbowRight (updated below)
        (0.25, 0.95, 1.96, 0.95),  # 10 WristRight (updated below)
        (0.25, 0.85, 1.96, 0.95),  # 11 HandRight (updated below)
        (-0.10, 0.98, 2.00, 0.95), # 12 HipLeft
        (-0.10, 0.56, 2.00, 0.95), # 13 KneeLeft
        (-0.10, 0.14, 2.00, 0.95), # 14 AnkleLeft
        (-0.10, 0.08, 1.92, 0.95), # 15 FootLeft
        (0.10, 0.98, 2.00, 0.95),  # 16 HipRight
        (0.10, 0.56, 2.00, 0.95),  # 17 KneeRight
        (0.10, 0.14, 2.00, 0.95),  # 18 AnkleRight
        (0.10, 0.08, 1.92, 0.95),  # 19 FootRight
        (0.0, 1.50, 2.00, 0.95),   # 20 SpineShoulder
        (0.0, 0.0, 0.0, 0.95),     # 21..24 HandTip / Thumb (derived, rebuilt below)
        (0.0, 0.0, 0.0, 0.95),
        (0.0, 0.0, 0.0, 0.95),
        (0.0, 0.0, 0.0, 0.95),
    ]
    sh = pose[8]
    # Place wrist 10 cm behind hand along shoulder->hand direction, elbow midway (anatomically consistent)
    vx, vy, vz = hand_x - sh[0], hand_y - sh[1], hand_z - sh[2]
    dist = max(0.20, math.sqrt(vx * vx + vy * vy + vz * vz))
    ux, uy, uz = vx / dist, vy / dist, vz / dist
    wx, wy, wz = hand_x - ux * 0.10, hand_y - uy * 0.10, hand_z - uz * 0.10
    ex, ey, ez = sh[0] + 0.52 * (wx - sh[0]), sh[1] + 0.52 * (wy - sh[1]) - 0.04, sh[2] + 0.52 * (wz - sh[2])
    pose[9] = (ex, ey, ez, 0.95)
    pose[10] = (wx, wy, wz, 0.95)
    pose[11] = (hand_x, hand_y, hand_z, 0.95)
    from skalitz.kinematics.durango_body25 import refresh_derived_joints
    return refresh_derived_joints(pose)


def generate_canonical_scenarios(fps: float = 30.0) -> Dict[str, List[List[Tuple[float, float, float, float]]]]:
    """
    Generates 4 deterministic canonical 25-joint dance scenarios for offline kinematic regression testing:
      1. `still_with_jitter`: resting hand with +/-6mm XY, +/-12mm Z noise + two 1-frame -10cm Z-flips
      2. `slow_ramp`: continuous 0.32 m/s arm raise + lateral sweep
      3. `fast_snap`: crisp 2.2 m/s punch followed by dead stop (lag & overshoot test)
      4. `rapid_reversal`: rhythmic 1.5 Hz back-and-forth swing (sawtooth & continuity test)
    """
    import random

    rng = random.Random(2026)
    f = max(15.0, float(fps))
    dt = 1.0 / f

    # 1. Still with jitter + 2 isolated 1-frame monocular Z-flips
    n_still = int(round(4.0 * f))
    flip_a, flip_b = n_still // 3, (2 * n_still) // 3
    still_poses = []
    for k in range(n_still):
        z_pop = -0.10 if k in (flip_a, flip_b) else 0.0
        still_poses.append(
            _make_kinematic_pose(
                0.28 + rng.gauss(0.0, 0.006),
                1.05 + rng.gauss(0.0, 0.006),
                1.82 + rng.gauss(0.0, 0.012) + z_pop,
            )
        )

    # 2. Slow continuous ramp (0.32 m/s)
    n_settle = int(round(0.6 * f))
    n_ramp = int(round(2.0 * f))
    n_hold = int(round(0.5 * f))
    ramp_poses = []
    for k in range(n_settle + n_ramp + n_hold):
        if k < n_settle:
            t_r = 0.0
        elif k < n_settle + n_ramp:
            t_r = (k - n_settle) * dt
        else:
            t_r = n_ramp * dt
        ramp_poses.append(_make_kinematic_pose(0.24 + 0.22 * t_r, 0.95 + 0.23 * t_r, 1.85))

    # 3. Fast snap punch (+0.52m in 0.24s) followed by dead stop
    n_pre = int(round(0.5 * f))
    n_punch = max(4, int(round(0.24 * f)))
    n_stop = int(round(0.8 * f))
    snap_poses = []
    for k in range(n_pre + n_punch + n_stop):
        if k < n_pre:
            frac = 0.0
        elif k < n_pre + n_punch:
            frac = (k - n_pre + 1) / float(n_punch)
        else:
            frac = 1.0
        snap_poses.append(_make_kinematic_pose(0.22 + 0.52 * frac, 1.28, 1.82))

    # 4. Rapid rhythmic reversal (1.5 Hz sinusoid, +/-0.28m)
    n_rev = int(round(2.5 * f))
    rev_poses = []
    for k in range(n_pre + n_rev):
        t_s = max(0.0, (k - n_pre) * dt)
        hx = 0.35 + 0.28 * math.sin(2.0 * math.pi * 1.5 * t_s)
        hy = 1.25 + 0.08 * math.cos(2.0 * math.pi * 1.5 * t_s)
        rev_poses.append(_make_kinematic_pose(hx, hy, 1.84))

    return {
        "still_with_jitter": still_poses,
        "slow_ramp": ramp_poses,
        "fast_snap": snap_poses,
        "rapid_reversal": rev_poses,
    }


def evaluate_smoother_on_scenario(
    poses: List[List[Tuple[float, float, float, float]]],
    dt: float,
    smoother_kwargs: Optional[Dict[str, Any]] = None,
    measured_latency_ms: Optional[float] = None,
    scenario_name: str = "",
) -> Dict[str, Any]:
    """
    Replays a 25-joint pose sequence through `AdaptiveSmoother` and returns objective
    kinematic health metrics (`still_jitter_mm`, `max_accel_g`, `p95_accel_g`,
    `false_spike_count`, `snap_lag_ms`, `stop_overshoot_mm`, `passed`).
    """
    from skalitz.kinematics.pose_filters import AdaptiveSmoother

    kw = dict(smoother_kwargs or {})
    sm = AdaptiveSmoother(**kw)
    raw_hand = []
    out_hand = []
    for p in poses:
        out = sm.apply(p, dt=dt, measured_latency_ms=measured_latency_ms)
        raw_hand.append(p[11][:3])
        out_hand.append(out[11][:3])

    raw_arr = np.asarray(raw_hand, dtype=np.float64)
    out_arr = np.asarray(out_hand, dtype=np.float64)
    # Evaluate G-force acceleration at 30 Hz game-scoring cadence (matching Legacy20's 30.000 Hz pacer)
    stride = max(1, int(round((1.0 / max(1e-6, dt)) / 30.0)))
    game_arr = out_arr[::stride]
    game_dt = dt * stride
    vel = np.diff(game_arr, axis=0) / max(1e-6, game_dt)
    acc = np.diff(vel, axis=0) / max(1e-6, game_dt) / 9.81 if len(vel) >= 2 else np.zeros((1, 3), dtype=np.float64)
    acc_mag = np.linalg.norm(acc, axis=1)

    warmup = min(10, max(1, len(out_arr) // 6))
    xy_std_m = float(np.mean(np.std(out_arr[warmup:, :2], axis=0))) if len(out_arr) > warmup else 0.0
    still_jitter_mm = round(xy_std_m * 1000.0, 2)
    max_accel_g = round(float(np.max(acc_mag)) if len(acc_mag) else 0.0, 2)
    p95_accel_g = round(float(np.percentile(acc_mag, 95)) if len(acc_mag) else 0.0, 2)
    false_spike_count = int(np.sum(acc_mag > 12.0))

    # Measure 80% excursion phase lag & stop overshoot (meaningful on ramp / snap)
    x0 = float(raw_arr[0, 0])
    x_end = float(raw_arr[-1, 0])
    dx_total = x_end - x0
    snap_lag_ms = 0.0
    stop_overshoot_mm = 0.0
    if abs(dx_total) > 0.15:
        thresh = x0 + 0.80 * dx_total
        if dx_total > 0:
            raw_cross = np.where(raw_arr[:, 0] >= thresh)[0]
            out_cross = np.where(out_arr[:, 0] >= thresh)[0]
            stop_overshoot_mm = round(max(0.0, float(np.max(out_arr[:, 0]) - x_end)) * 1000.0, 2)
        else:
            raw_cross = np.where(raw_arr[:, 0] <= thresh)[0]
            out_cross = np.where(out_arr[:, 0] <= thresh)[0]
            stop_overshoot_mm = round(max(0.0, float(x_end - np.min(out_arr[:, 0]))) * 1000.0, 2)
        if len(raw_cross) > 0 and len(out_cross) > 0:
            snap_lag_ms = round((int(out_cross[0]) - int(raw_cross[0])) * dt * 1000.0, 1)

    passed = True
    if scenario_name == "still_with_jitter":
        passed = (still_jitter_mm <= 4.5) and (p95_accel_g <= 1.2) and (false_spike_count == 0)
    elif scenario_name == "slow_ramp":
        passed = (false_spike_count == 0) and (max_accel_g <= 6.0)
    elif scenario_name == "fast_snap":
        passed = (snap_lag_ms <= 75.0) and (stop_overshoot_mm <= 35.0)
    elif scenario_name == "rapid_reversal":
        passed = (max_accel_g <= 18.0) and (p95_accel_g <= 8.5)

    return {
        "scenario": scenario_name or "custom",
        "fps": round(1.0 / max(1e-6, dt), 1),
        "frames": len(poses),
        "still_jitter_mm": still_jitter_mm,
        "max_accel_g": max_accel_g,
        "p95_accel_g": p95_accel_g,
        "false_spike_count": false_spike_count,
        "snap_lag_ms": snap_lag_ms,
        "stop_overshoot_mm": stop_overshoot_mm,
        "passed": bool(passed),
    }


def run_kinematic_regression_suite(
    fps_list: Tuple[float, ...] = (30.0, 60.0),
    smoother_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Runs all 4 canonical kinematic regression scenarios across the requested frame rates
    (default 30 FPS Webcam/Phone with universal phase-lead & 60 FPS PS4 Camera).
    """
    results: List[Dict[str, Any]] = []
    for fps in fps_list:
        dt = 1.0 / float(fps)
        scenarios = generate_canonical_scenarios(fps=fps)
        base_kw = {"base_alpha": 0.75, "alpha_fast": 0.92, "latency_lead_ms": 14.0 if fps >= 50.0 else 0.0}
        if smoother_kwargs:
            base_kw.update(smoother_kwargs)
        meas_lat = 12.0 if fps >= 50.0 else 16.0
        for name, seq in scenarios.items():
            res = evaluate_smoother_on_scenario(
                seq,
                dt=dt,
                smoother_kwargs=base_kw,
                measured_latency_ms=meas_lat,
                scenario_name=name,
            )
            results.append(res)
    return {
        "all_passed": all(r["passed"] for r in results),
        "results": results,
    }


def replay_telemetry_csv_kinematics(file_path: str | Path) -> Dict[str, Any]:
    """
    Evaluates kinematic health metrics on a real recorded `session_telemetry.csv`:
    effective FPS, G-force percentiles (P50/P95/P99/Peak), spurious spike rate (>12G),
    and resting-frame stability (`still_p95_g`).
    """
    parsed = parse_telemetry_csv(file_path)
    mag = parsed["mag_g"]
    spd = parsed["speed"]

    p50_g = float(np.percentile(mag, 50)) if len(mag) else 0.0
    p95_g = float(np.percentile(mag, 95)) if len(mag) else 0.0
    p99_g = float(np.percentile(mag, 99)) if len(mag) else 0.0
    peak_g = float(np.max(mag)) if len(mag) else 0.0
    spike_frames = int(np.sum(mag > 12.0))

    still_mask = spd < 0.15
    still_count = int(np.sum(still_mask))
    still_frac_pct = round(100.0 * still_count / max(1, len(mag)), 1)
    still_p95_g = round(float(np.percentile(mag[still_mask], 95)) if still_count >= 5 else p50_g, 3)

    if spike_frames == 0 and still_p95_g <= 1.8 and parsed["sample_rate_hz"] >= 28.0:
        grade = "EXCELLENT"
    elif spike_frames <= 3 and still_p95_g <= 2.6:
        grade = "GOOD"
    elif spike_frames <= 12:
        grade = "FAIR"
    else:
        grade = "NOISY"

    return {
        "file_name": parsed["file_name"],
        "source": parsed["source"],
        "map_name": parsed["map_name"],
        "sample_count": parsed["sample_count"],
        "duration_s": parsed["duration_s"],
        "sample_rate_hz": parsed["sample_rate_hz"],
        "p50_g": round(p50_g, 3),
        "p95_g": round(p95_g, 3),
        "p99_g": round(p99_g, 3),
        "peak_g": round(peak_g, 3),
        "spike_frames_over_12g": spike_frames,
        "still_fraction_pct": still_frac_pct,
        "still_p95_g": still_p95_g,
        "health_grade": grade,
    }
