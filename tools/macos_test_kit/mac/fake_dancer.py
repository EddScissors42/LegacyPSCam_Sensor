"""
TEST 4 (end to end, no camera): a synthetic dancer sent to the game through the REAL app code.

Uses the repository's sensor/kinect_shared_memory.py (KinectBridge: JDB2 + JMI1/JMI2 + JXC1,
the exact bytes the Windows app writes), with its mmaps swapped for the macOS transport. The figure
waves both arms; in Just Dance the player silhouette/skeleton should move and the game should react
(menus that wait for a body, the coach screen, scoring).

    python3 fake_dancer.py --mode relay --seconds 120
    python3 fake_dancer.py --mode filemap --dir ~/lpsc_ipc --seconds 120

Needs: numpy, opencv-python (pip). Run the Wine side first (lpsc_wine_bridge.py relay|filemap) and the
injector (lpsc_wine_inject.py) with the game open.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
from lpsc_kit_common import KIT_DIR, RELAY_PORT, load_repo_module  # noqa: E402
from lpsc_mac_ipc import MacTransport  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

FOCAL = 525.0  # pixels, 640x480 (Kinect-like)


def make_pose(t: float):
    """25 Kinect v2 joints (x, y, z, conf) in meters, camera space (y up), standing 2.2 m away."""
    z = 2.2
    sway = 0.08 * math.sin(t * 1.3)
    hip = (sway, 0.0, z)
    spine = (sway, 0.25, z)
    sh_c = (sway, 0.50, z)
    head = (sway, 0.70, z)
    neck = (sway, 0.60, z)
    joints = [hip, spine, neck, head]
    for side in (-1, 1):  # left then right (Kinect v2 order: left arm block, right arm block)
        phase = t * 3.0 + (0.0 if side < 0 else math.pi)
        lift = 0.5 + 0.5 * math.sin(phase)                 # 0 = arm down, 1 = arm up
        sh = (sway + side * 0.19, 0.48, z)
        theta = math.radians(150.0 * lift)                 # 0 = hanging down, 150 deg = raised overhead
        dx, dy = side * math.sin(theta), -math.cos(theta)  # arm direction, outward from the body
        el = (sh[0] + 0.27 * dx, sh[1] + 0.27 * dy, z - 0.05)
        wr = (el[0] + 0.25 * dx, el[1] + 0.25 * dy, z - 0.10)
        hd = (wr[0] + 0.07 * dx, wr[1] + 0.07 * dy, z - 0.11)
        joints += [sh, el, wr, hd]
    for side in (-1, 1):
        hp = (sway + side * 0.10, -0.02, z)
        kn = (sway + side * 0.11, -0.47, z + 0.02)
        an = (sway + side * 0.11, -0.90, z + 0.02)
        ft = (sway + side * 0.11, -0.95, z - 0.10)
        joints += [hp, kn, an, ft]
    joints += [sh_c] + [joints[7], joints[7], joints[11], joints[11]]   # SpineShoulder + hand tips/thumbs (rebuilt)
    return [(x, y, zz, 1.0) for (x, y, zz) in joints]


def project(j):
    return int(320 + j[0] / j[2] * FOCAL), int(240 - j[1] / j[2] * FOCAL)


BONES = [(0, 1), (1, 20), (20, 2), (2, 3), (20, 4), (4, 5), (5, 6), (6, 7), (20, 8), (8, 9), (9, 10), (10, 11),
         (0, 12), (12, 13), (13, 14), (14, 15), (0, 16), (16, 17), (17, 18), (18, 19)]


def render(joints):
    """640x480 BGR frame with the figure (mirrored, as the app sends it) and its 320x240 index mask."""
    frame = np.full((480, 640, 3), 40, dtype=np.uint8)
    mask = np.zeros((480, 640), dtype=np.uint8)
    for a, b in BONES:
        pa, pb = project(joints[a]), project(joints[b])
        cv2.line(frame, pa, pb, (230, 230, 230), 18)
        cv2.line(mask, pa, pb, 1, 26)
    cv2.circle(frame, project(joints[3]), 34, (230, 230, 230), -1)
    cv2.circle(mask, project(joints[3]), 40, 1, -1)
    frame = cv2.flip(frame, 1)
    mask = cv2.resize(cv2.flip(mask, 1), (320, 240), interpolation=cv2.INTER_NEAREST)
    return frame, mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["filemap", "relay"], required=True)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--port", type=int, default=RELAY_PORT)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    transport = MacTransport(args.mode, file_dir=args.dir, port=args.port)
    ksm = load_repo_module("sensor.kinect_shared_memory")
    transport.install_into(ksm)
    bridge = ksm.KinectBridge()
    print(f"bridge connected: {bridge.is_connected}")

    t0 = time.time()
    n = 0
    next_t = time.perf_counter()
    while time.time() - t0 < args.seconds:
        t = time.time() - t0
        b25 = ksm.body25_from_joints(make_pose(t))
        frame, mask = render(b25["joints"])
        bridge.write_multi([b25["joints"]], frame, mask, tracked_mask=1, players_body25=[b25])
        n += 1
        if n % int(args.fps * 5) == 0:
            print(f"  {n} frames, {n / (time.time() - t0):.1f} fps, relay msgs={transport.sent_msgs}")
        next_t += 1.0 / args.fps
        time.sleep(max(0.0, next_t - time.perf_counter()))
    bridge.write_empty()
    time.sleep(0.2)
    msg = f"fake_dancer: {n} frames in {time.time() - t0:.1f} s, mode={args.mode}"
    print(msg)
    with open(KIT_DIR / "results" / "mac_fake_dancer_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    transport.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
