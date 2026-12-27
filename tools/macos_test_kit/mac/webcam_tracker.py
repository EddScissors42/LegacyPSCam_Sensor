"""
TEST 5 (the goal): real webcam tracking on macOS feeding Just Dance in Wine.

Webcam (AVFoundation) -> pose_backends/mediapipe -> skalitz PoseTracker (the app's engine, unchanged) ->
sensor/kinect_shared_memory.KinectBridge (the app's byte layout, unchanged) -> macOS transport -> Wine.
Same order of operations as sensor/tracking_session.py + skalitz/engine/async_pipeline.py:
inference runs on the RAW frame (never mirrored); only the image and mask sent to the game are mirrored.

    python3 webcam_tracker.py --mode relay
    python3 webcam_tracker.py --mode filemap --dir ~/lpsc_ipc --camera 0 --preview

Needs: numpy, opencv-python, mediapipe (pip), and macOS camera permission for the Terminal app.
Press Q in the preview window (or Ctrl+C) to stop.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
from lpsc_kit_common import KIT_DIR, RELAY_PORT, ensure_repo_on_path, load_repo_module  # noqa: E402
from lpsc_mac_ipc import MacTransport  # noqa: E402

import cv2  # noqa: E402

LOG = KIT_DIR / "results" / "mac_webcam_log.txt"


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def open_camera(index: int, w: int, h: int, fps: int):
    backend = getattr(cv2, "CAP_AVFOUNDATION", 0) if sys.platform == "darwin" else 0
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["filemap", "relay"], required=True)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--port", type=int, default=RELAY_PORT)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--model", choices=["lite", "full"], default="full")
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = until Q / Ctrl+C")
    ap.add_argument("--preview", action="store_true", help="show the camera with the tracked joints")
    args = ap.parse_args()

    log("=" * 70)
    cap = open_camera(args.camera, args.width, args.height, args.fps)
    ok, frame = cap.read()
    if not ok or frame is None:
        log("ERROR: camera did not deliver a frame (camera permission for Terminal? another app using it?)")
        return 1
    h, w = frame.shape[:2]
    log(f"camera {args.camera}: {w}x{h} requested {args.width}x{args.height}@{args.fps}")

    transport = MacTransport(args.mode, file_dir=args.dir, port=args.port)
    ksm = load_repo_module("sensor.kinect_shared_memory")
    transport.install_into(ksm)
    bridge = ksm.KinectBridge()

    ensure_repo_on_path()
    from pose_backends import create_pose_backend
    from skalitz.engine.tracker import PoseTracker

    cfg = {"_room_key": f"webcam:{args.camera}", "_target_fps": args.fps, "_source_width": w, "max_players": 1}
    tracker = PoseTracker(detection_confidence=0.5, smoothing_alpha=0.75, target_height_m=1.70,
                          cfg=cfg, model_variant=args.model, max_players=1, backend_factory=create_pose_backend)
    log(f"tracker ready (model={args.model}); sending to the game via {args.mode}")

    t0 = t_rep = time.time()
    frames = tracked = 0
    infer_ms_sum = 0.0
    try:
        while args.seconds <= 0 or time.time() - t0 < args.seconds:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            t_inf = time.perf_counter()
            res = tracker.process_frame_multi(frame, capture_ts=time.time())   # RAW frame, never mirrored
            infer_ms_sum += (time.perf_counter() - t_inf) * 1000.0
            players_3d = [pf.kinect_joints if (pf is not None and pf.tracked) else None for pf in res.players]
            players_b25 = [pf.body25 if (pf is not None and pf.tracked) else None for pf in res.players]
            display_frame = cv2.flip(frame, 1)
            mask = getattr(res, "player_index_mask", None)
            display_mask = cv2.flip(mask, 1) if mask is not None else None
            if res.tracked_mask > 0:
                bridge.write_multi(players_3d, display_frame, display_mask, tracked_mask=res.tracked_mask,
                                   players_body25=players_b25)
                tracked += 1
            else:
                bridge.write_multi([None], display_frame, None, tracked_mask=0, players_body25=[None])
            frames += 1
            if args.preview:
                view = display_frame.copy()
                cv2.putText(view, f"tracked={res.tracked_mask > 0}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 0) if res.tracked_mask else (0, 0, 255), 2)
                cv2.imshow("Legacy PSCam macOS test", view)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                    break
            if time.time() - t_rep >= 5.0:
                dt = time.time() - t_rep
                log(f"  {frames / dt:.1f} fps | tracked {100.0 * tracked / max(1, frames):.0f}% | "
                    f"pose {infer_ms_sum / max(1, frames):.1f} ms/frame | relay msgs={transport.sent_msgs}")
                t_rep = time.time()
                frames = tracked = 0
                infer_ms_sum = 0.0
    except KeyboardInterrupt:
        pass
    finally:
        bridge.write_empty()
        time.sleep(0.2)
        tracker.close()
        cap.release()
        transport.close()
        if args.preview:
            cv2.destroyAllWindows()
    log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
