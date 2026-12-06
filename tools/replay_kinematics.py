"""
Offline Kinematic Regression & Telemetry Replay CLI — Legacy PSCam Sensor.

Usage:
    python tools/replay_kinematics.py
    python tools/replay_kinematics.py --fps 30 60
    python tools/replay_kinematics.py --csv "%APPDATA%/LegacyPSCam_Sensor/logs/session_telemetry.csv"
    python tools/replay_kinematics.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sensor.telemetry_benchmark import (  # noqa: E402
    replay_telemetry_csv_kinematics,
    run_kinematic_regression_suite,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline kinematic regression & session telemetry replay tool.")
    parser.add_argument("--csv", type=str, default="", help="Path to a recorded session_telemetry.csv file.")
    parser.add_argument(
        "--fps",
        type=float,
        nargs="+",
        default=[30.0, 60.0],
        help="Frame rates to test in canonical regression suite (default: 30 60).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if args.csv:
        report = replay_telemetry_csv_kinematics(args.csv)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"=== Telemetry Kinematic Replay: {report['file_name']} ===")
            print(
                f"  Source: {report['source']} | Map: {report['map_name']} | "
                f"Samples: {report['sample_count']} ({report['duration_s']}s @ {report['sample_rate_hz']} Hz)"
            )
            print(
                f"  Accel G: P50={report['p50_g']} | P95={report['p95_g']} | "
                f"P99={report['p99_g']} | Peak={report['peak_g']} | Spikes(>12G)={report['spike_frames_over_12g']}"
            )
            print(
                f"  Resting: {report['still_fraction_pct']}% of frames | "
                f"Still P95={report['still_p95_g']}G | Health={report['health_grade']}"
            )
        return 0

    suite = run_kinematic_regression_suite(fps_list=tuple(args.fps))
    if args.json:
        print(json.dumps(suite, indent=2))
    else:
        print("=== Offline Kinematic Regression Suite ===")
        print(
            f"{'Scenario':<20} {'FPS':>5} {'Jitter(mm)':>10} {'P95(G)':>7} "
            f"{'Max(G)':>7} {'Spikes':>6} {'Lag(ms)':>8} {'Over(mm)':>9} {'Status':>7}"
        )
        print("-" * 88)
        for r in suite["results"]:
            status = "PASS" if r["passed"] else "FAIL"
            print(
                f"{r['scenario']:<20} {r['fps']:>5.0f} {r['still_jitter_mm']:>10.2f} {r['p95_accel_g']:>7.2f} "
                f"{r['max_accel_g']:>7.2f} {r['false_spike_count']:>6d} {r['snap_lag_ms']:>8.1f} "
                f"{r['stop_overshoot_mm']:>9.2f} {status:>7}"
            )
        print("-" * 88)
        print(f"Overall: {'ALL PASSED' if suite['all_passed'] else 'FAILED'}")
    return 0 if suite["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
