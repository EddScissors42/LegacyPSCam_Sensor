"""
Skalitz Tuner (Standalone) — PlayStation 4 Camera Exclusive Room Calibration Tool.

Runs as a dedicated fullscreen experience (`SkalitzTuner.exe`) directly against the
PlayStation 4 Camera (native WinUSB stereo backend or FrameBus — never falls back to a
standard webcam, never touches live game shared memory `KinectBridge` or `KinectEmulator`).

Opens on a home page with two options (`tools/tuner_home.py`): "Calibração de Espaço" plays a short full-screen
tutorial while the camera gets ready and then enters step 2 below; "Verificar Câmera" opens step 1 on its own.

5-Step Console Calibration Flow (ZERO "Clear Room / Step out of the room"):
  1. Camera & Angle:    Smooth HD PS-Blue stereo depth (320x200 SGBM + temporal/bilateral
                        refinement) / RGB preview, overhead hands margin, tilt arrows,
                        passive wall depth (~body_mask), FPS & light, raised-arm start.
  2. Walk to Center:    Minimalist Kinect-style stage (no grid pads — only the center circle
                        and animated figure in the corner). Figure defaults to Left and
                        switches smoothly to Right if detected on the right; steps ONE foot
                        into the center circle when you put one foot in; then triggers a
                        prominent circular "FIQUE AÍ!" loading ring when centered.
  3. Paint the Floor:   Option 2 free-roam scan on an 11x7 3D perspective grid with the
                        animated figure walking over glowing tiles. After 10 seconds, pops
                        in the raised-arm "AVANÇAR" sticker waiting for you to raise an arm.
  4. Left -> Right:     Guided Left then Right confirmation with the figure demonstrating
                        each side (+ smart wall-stop auto-accept for compact rooms).
  5. Summary:           Clean fullscreen Room Score (0-100), 4 diagnostic cards, Auto-Tune
                        recommendations, and optional Save to Legacy PSCam `config.json`.

Usage:
    SkalitzTuner.exe
    py LegacyPSCam_Sensor/tools/skalitz_tuner.py [--eye right|left] [--orientation 0] [--windowed] [--demo]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import (  # noqa: E402
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QImage,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QShortcut,
)
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from skalitz.kinematics.landmarks import KINECT_CONNECTIONS  # noqa: E402
from skalitz.kinematics.tuner_flow import (  # noqa: E402
    CameraCheckInfo,
    PaintFloorInfo,
    SideBoundsInfo,
    TunerFlowCalibrator,
    TunerOutcome,
    estimate_background_wall_z,
)
from tools.tuner_home import (  # noqa: E402
    CAMERA_TROUBLES,
    ROOM_FOR,
    STAGE_FADE_MS,
    SURFACE_FADE_MS,
    CameraTroublePage,
    FadeStack,
    HomePage,
    StepProgress,
    TunerBackdrop,
    TutorialPage,
    camera_trouble_kind,
    report_in_portuguese,
)
from tools.tuner_scene import draw_avatar  # noqa: E402
from tools.tuner_walk_stage import WalkToCenterStage  # noqa: E402
from ui.play_space_wizard import colorize_depth_ps_blue  # noqa: E402
from ui.theme import FONT_BODY, FONT_HEADING, FONT_TITLE, FONTS_DIR, PALETTE, apply_theme_palette  # noqa: E402
from ui.widgets import CardSectionHeader, SegmentedControl  # noqa: E402

ERROR_LOG = Path(tempfile.gettempdir()) / "skalitz_tuner_error.log"
SFX_DIR = PROJECT_ROOT / "assets" / "sfx"


def _bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _load_bundled_fonts() -> Tuple[str, str, str]:
    loaded_families: List[str] = []
    if FONTS_DIR.is_dir():
        for ttf in sorted(FONTS_DIR.rglob("*.ttf")):
            fid = QFontDatabase.addApplicationFont(str(ttf))
            if fid >= 0:
                loaded_families.extend(QFontDatabase.applicationFontFamilies(fid))
    families_set = set(loaded_families)
    ft = FONT_TITLE if FONT_TITLE in families_set else "Segoe UI"
    fh = FONT_HEADING if FONT_HEADING in families_set else "Segoe UI"
    fb = FONT_BODY if FONT_BODY in families_set else "Segoe UI"
    return ft, fh, fb


# =============================================================================
# SOUND EFFECTS PLAYER (assets/sfx/tuner_*.mp3 via PySide6.QtMultimedia)
# =============================================================================
class _TunerSfxPlayer:
    """
    Low-latency preloaded MP3 sound effects player using PySide6.QtMultimedia:
      - 'confirmation': assets/sfx/tuner_confirmation.mp3 (confirmations / 10s sticker)
      - 'selected'    : assets/sfx/tuner_selected.mp3     (advancing between steps)
      - 'error'       : assets/sfx/tuner_error.mp3        (errors / tracking lost warning)
    Silently no-ops under headless/offscreen Qt tests so CI never touches audio hardware.
    """

    FILES = {
        "confirmation": "tuner_confirmation.mp3",
        "selected": "tuner_selected.mp3",
        "error": "tuner_error.mp3",
    }

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        self._players: Dict[str, Any] = {}
        self._outputs: List[Any] = []
        self._last_error_ts: float = 0.0
        if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            return
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            for key, fname in self.FILES.items():
                path = SFX_DIR / fname
                if not path.is_file():
                    continue
                audio_out = QAudioOutput(parent)
                audio_out.setVolume(0.85)
                player = QMediaPlayer(parent)
                player.setAudioOutput(audio_out)
                player.setSource(QUrl.fromLocalFile(str(path.resolve())))
                self._players[key] = player
                self._outputs.append(audio_out)
        except Exception:
            self._players.clear()

    def play(self, kind: str, *, cooldown_s: float = 0.0) -> None:
        if cooldown_s > 0.0 and kind == "error":
            now = time.perf_counter()
            if now - self._last_error_ts < cooldown_s:
                return
            self._last_error_ts = now
        player = self._players.get(kind)
        if player is None:
            return
        try:
            player.stop()
            player.setPosition(0)
            player.play()
        except Exception:
            pass


# =============================================================================
# HD SMOOTH PS-BLUE DEPTH REFINER (320x200 SGBM + TEMPORAL EMA + EDGE-PRESERVING)
# =============================================================================
class _TunerDepthRefiner:
    """
    Produces a clean, velvety, high-resolution PlayStation Blue depth map:
      - Computes SGBM at 320x200 (4x more pixels than legacy 160x100) with MODE_SGBM_3WAY
      - Fills tiny 1-2 px speckle holes via morphological closing on valid depth
      - Applies motion-adaptive temporal EMA (smooth walls, responsive moving limbs)
      - Applies edge-preserving median + bilateral smoothing so contours stay crisp
    """

    SGBM_W = 320
    SGBM_H = 200
    SGBM_NDISP = 48
    SGBM_BLOCK = 5

    def __init__(self) -> None:
        bs = self.SGBM_BLOCK
        self._matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.SGBM_NDISP,
            blockSize=bs,
            P1=8 * bs * bs,
            P2=48 * bs * bs,
            disp12MaxDiff=1,
            uniquenessRatio=18,
            speckleWindowSize=60,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        self._ema_depth: Optional[np.ndarray] = None

    def compute_depth_m(
        self,
        primary_bgr: np.ndarray,
        secondary_gray: np.ndarray,
        *,
        stereo_eye: str,
        fb_at_1280: float,
    ) -> Optional[np.ndarray]:
        from skalitz.vision.stereo_matcher import StereoDepthEngine

        pri_g = primary_bgr[:, :, 1] if primary_bgr.ndim == 3 else primary_bgr
        sec_g = secondary_gray[:, :, 1] if secondary_gray.ndim == 3 else secondary_gray
        pm = cv2.resize(pri_g, (self.SGBM_W, self.SGBM_H), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(sec_g, (self.SGBM_W, self.SGBM_H), interpolation=cv2.INTER_AREA)

        if stereo_eye == "left":
            disp16 = StereoDepthEngine._sgbm_full_width(self._matcher, self.SGBM_NDISP, pm, sm)
        else:
            disp16 = cv2.flip(
                StereoDepthEngine._sgbm_full_width(
                    self._matcher, self.SGBM_NDISP, cv2.flip(pm, 1), cv2.flip(sm, 1)
                ),
                1,
            )

        disp = disp16.astype(np.float32) / 16.0
        disp_1280 = disp * (1280.0 / float(self.SGBM_W))
        depth_m = np.zeros_like(disp_1280, dtype=np.float32)
        valid = disp_1280 > 1.0
        depth_m[valid] = float(fb_at_1280) / disp_1280[valid]
        depth_m[(depth_m < 0.55) | (depth_m > 5.80)] = 0.0

        # Small hole fill (median 3x3 on invalid pixels surrounded by valid depth)
        med3 = cv2.medianBlur(depth_m, 3)
        fill = (depth_m <= 0.0) & (med3 >= 0.55)
        depth_m[fill] = med3[fill]

        # Motion-adaptive temporal EMA: smooth static walls, fast update for moving arms/body
        if self._ema_depth is None or self._ema_depth.shape != depth_m.shape:
            self._ema_depth = depth_m.copy()
        else:
            cur_v = depth_m > 0.0
            prev_v = self._ema_depth > 0.0
            both = cur_v & prev_v
            diff = np.abs(depth_m - self._ema_depth)
            alpha = np.where(diff > 0.22, 0.62, 0.24).astype(np.float32)
            self._ema_depth[both] = (1.0 - alpha[both]) * self._ema_depth[both] + alpha[both] * depth_m[both]
            new_only = cur_v & (~prev_v)
            self._ema_depth[new_only] = depth_m[new_only]
            # Decay stale invalid spots gradually so background stays clean without trailing ghosts
            stale = (~cur_v) & prev_v
            self._ema_depth[stale] *= 0.0

        # Edge-preserving bilateral filter on normalized depth
        out = self._ema_depth.copy()
        v_mask = out > 0.0
        if np.any(v_mask):
            out = cv2.bilateralFilter(out, d=5, sigmaColor=0.18, sigmaSpace=6.0)
            out[~v_mask] = 0.0
        return out


def render_hd_tuner_preview_bgr(
    frame_bgr: np.ndarray,
    *,
    depth_m: Optional[np.ndarray] = None,
    use_depth_view: bool = False,
    player=None,
    floor_y_norm: Optional[float] = None,
    out_w: int = 800,
    out_h: int = 500,
) -> np.ndarray:
    """
    Renders a crisp, velvety PlayStation Blue depth view (or RGB + blue silhouette view)
    designed to stay sharp even in Fullscreen:
      - Smooth bilateral-filtered 320x200 stereo depth upscaled via INTER_CUBIC
      - Subtle 14% mirrored luminance shading inside valid depth so surfaces & faces look HD
      - Clean antialiased body contour + skeleton + dashed floor guide
    """
    fh, fw = frame_bgr.shape[:2]
    mirrored_rgb = cv2.flip(frame_bgr, 1)
    rgb_scaled = cv2.resize(mirrored_rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    if use_depth_view and depth_m is not None and depth_m.size > 0:
        heat_small = cv2.flip(colorize_depth_ps_blue(depth_m), 1)
        # Smooth color transitions cleanly while preserving strong edges
        heat_smooth = cv2.bilateralFilter(heat_small, d=5, sigmaColor=24, sigmaSpace=10)
        canvas = cv2.resize(heat_smooth, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

        # Blend subtle RGB surface detail (14%) so the PS-Blue depth looks sculptural instead of blurry
        gray = cv2.cvtColor(rgb_scaled, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        shade = 0.86 + 0.28 * gray[:, :, None]
        canvas = np.clip(canvas.astype(np.float32) * shade, 0, 255).astype(np.uint8)

        if player is not None and getattr(player, "body_mask", None) is not None:
            m = cv2.flip(player.body_mask, 1)
            m_res = cv2.resize(m, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            m_soft = cv2.GaussianBlur(m_res, (5, 5), 0)
            person_alpha = np.clip((m_soft.astype(np.float32) - 48.0) / 140.0, 0.0, 1.0) * 0.30
            if float(person_alpha.max()) > 0.02:
                tint = np.array([254.0, 232.0, 178.0], dtype=np.float32)
                canvas = np.clip(
                    canvas.astype(np.float32) * (1.0 - person_alpha[:, :, None]) + tint * person_alpha[:, :, None],
                    0,
                    255,
                ).astype(np.uint8)
                contours, _ = cv2.findContours(
                    (m_soft >= 110).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    cv2.drawContours(canvas, contours, -1, (254, 238, 198), 2, cv2.LINE_AA)
    else:
        canvas = rgb_scaled
        if player is not None and getattr(player, "body_mask", None) is not None:
            m = cv2.flip(player.body_mask, 1)
            m_res = cv2.resize(m, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            m_soft = cv2.GaussianBlur(m_res, (5, 5), 0)
            person_alpha = np.clip((m_soft.astype(np.float32) - 64.0) / 140.0, 0.0, 1.0) * 0.28
            if float(person_alpha.max()) > 0.02:
                sil_col = np.array([242.0, 174.0, 58.0], dtype=np.float32)
                canvas = np.clip(
                    canvas.astype(np.float32) * (1.0 - person_alpha[:, :, None]) + sil_col * person_alpha[:, :, None],
                    0,
                    255,
                ).astype(np.uint8)
                contours, _ = cv2.findContours(
                    (m_soft >= 110).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    cv2.drawContours(canvas, contours, -1, (255, 212, 118), 2, cv2.LINE_AA)

    if floor_y_norm is not None and 0.55 <= floor_y_norm <= 0.99:
        fy = int(round(floor_y_norm * (out_h - 1)))
        for x0 in range(16, out_w - 16, 20):
            cv2.line(canvas, (x0, fy), (min(out_w - 16, x0 + 11), fy), (252, 224, 165), 1, cv2.LINE_AA)

    if player is not None and getattr(player, "pixel_joints", None):
        pj = player.pixel_joints
        sx = out_w / float(max(1, fw))
        sy = out_h / float(max(1, fh))

        def _pt(idx: int) -> Optional[Tuple[int, int]]:
            if idx < len(pj):
                px, py, conf = pj[idx]
                if math.isfinite(px) and math.isfinite(py) and conf > 0.20:
                    return (int(round((fw - 1 - px) * sx)), int(round(py * sy)))
            return None

        for a, b in KINECT_CONNECTIONS:
            pa, pb = _pt(a), _pt(b)
            if pa is not None and pb is not None:
                cv2.line(canvas, pa, pb, (12, 24, 48), 5, cv2.LINE_AA)
                cv2.line(canvas, pa, pb, (255, 246, 232), 2, cv2.LINE_AA)
        for j in range(len(pj)):
            p = _pt(j)
            if p is not None:
                cv2.circle(canvas, p, 5, (12, 24, 48), -1, cv2.LINE_AA)
                cv2.circle(canvas, p, 3, (255, 255, 255), -1, cv2.LINE_AA)

    return canvas


def decorate_check_preview_bgr(canvas: np.ndarray, info: Optional[CameraCheckInfo]) -> np.ndarray:
    """Adds overhead hands headroom line, tilt guidance banner, and raised-arm ring."""
    out = canvas.copy()
    h, w = out.shape[:2]

    hy = int(round(h * 0.12))
    overhead_ok = True if info is None else bool(info.overhead_ok or not info.tracked)
    line_col = (245, 214, 128) if overhead_ok else (80, 175, 255)
    for x0 in range(18, w - 18, 22):
        cv2.line(out, (x0, hy), (min(w - 18, x0 + 12), hy), line_col, 1, cv2.LINE_AA)
    cv2.putText(
        out,
        "MARGEM NO ALTO",
        (18, max(18, hy - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        line_col,
        1,
        cv2.LINE_AA,
    )

    if info is None:
        return out

    if info.tilt_guidance in ("tilt_up", "tilt_down"):
        up = info.tilt_guidance == "tilt_up"
        label = "INCLINE A CAMERA PARA CIMA" if up else "INCLINE A CAMERA PARA BAIXO"
        cy = 52 if up else h - 42
        cx = w // 2
        box_w, box_h = 330, 38
        overlay = out.copy()
        cv2.rectangle(
            overlay,
            (cx - box_w // 2, cy - box_h // 2),
            (cx + box_w // 2, cy + box_h // 2),
            (18, 42, 92),
            -1,
        )
        cv2.addWeighted(overlay, 0.80, out, 0.20, 0, out)
        cv2.rectangle(
            out,
            (cx - box_w // 2, cy - box_h // 2),
            (cx + box_w // 2, cy + box_h // 2),
            (110, 215, 255),
            1,
            cv2.LINE_AA,
        )
        ax = cx - box_w // 2 + 24
        pts = (
            np.array([[ax, cy - 8], [ax - 9, cy + 7], [ax + 9, cy + 7]], np.int32)
            if up
            else np.array([[ax, cy + 8], [ax - 9, cy - 7], [ax + 9, cy - 7]], np.int32)
        )
        cv2.fillConvexPoly(out, pts, (125, 232, 255), cv2.LINE_AA)
        cv2.putText(out, label, (ax + 18, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)

    if info.hand_raise_progress > 0.03:
        rcx, rcy, rad = w - 50, 50, 26
        cv2.circle(out, (rcx, rcy), rad + 5, (10, 24, 54), -1, cv2.LINE_AA)
        cv2.circle(out, (rcx, rcy), rad, (95, 160, 235), 2, cv2.LINE_AA)
        ang = int(round(360.0 * info.hand_raise_progress))
        cv2.ellipse(out, (rcx, rcy), (rad, rad), -90, 0, ang, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(out, "GO", (rcx - 13, rcy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    return out


# =============================================================================
# DIRECT PLAYSTATION 4 CAMERA BACKGROUND WORKER
# =============================================================================
class _PS4TunerWorker:
    """
    Opens the PlayStation 4 Camera directly at 1280x800 @ 60 FPS, runs 1P SkalitzTracker +
    HD smooth 320x200 stereo depth + passive wall depth estimation (`~body_mask`).
    """

    def __init__(
        self,
        *,
        cfg: Dict[str, Any],
        eye: str = "right",
        orientation: int = 0,
        demo_mode: bool = False,
    ) -> None:
        self.cfg = dict(cfg)
        self.eye = str(eye or "right").strip().lower()
        self.orientation = int(orientation or 0)
        self.demo_mode = bool(demo_mode)

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._after: Optional["_PS4TunerWorker"] = None

        self.state: str = "connecting"
        self.error_msg: str = ""
        self.latest_snapshot: Optional[Dict[str, Any]] = None

    def start(self, after: Optional["_PS4TunerWorker"] = None) -> None:
        """`after`: a worker on its way out. The camera is opened only once that one has let go of it."""
        self._after = after
        self._thread = threading.Thread(target=self._run, daemon=True, name="SkalitzTunerPS4Worker")
        self._thread.start()

    def request_stop(self) -> None:
        """Asks the worker to end without waiting for it (safe on the UI thread)."""
        self._stop.set()

    def stop(self, timeout: float = 4.0) -> None:
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive() and threading.current_thread() is not th:
            th.join(timeout=timeout)
        self._thread = None

    def get_snapshot(self) -> Tuple[str, str, Optional[Dict[str, Any]]]:
        with self._lock:
            return self.state, self.error_msg, self.latest_snapshot

    def _run(self) -> None:
        previous, self._after = self._after, None
        if previous is not None:
            previous.stop(timeout=12.0)
        if self._stop.is_set():
            return
        if self.demo_mode:
            self._run_demo()
            return
        self._run_ps4_live()

    def _run_ps4_live(self) -> None:
        camera = None
        tracker = None
        try:
            from pose_backends import create_pose_backend
            from sensor.camera_capture import LatestFrameCamera
            from sensor.camera_manager import CameraManager
            from skalitz.engine.tracker import SkalitzTracker
            from skalitz.vision.stereo_matcher import (
                NOMINAL_FOCAL_AT_1280,
                PS4_STEREO_BASELINE_M,
                geometric_stereo_eye,
            )

            ps4_backend_mode = str(self.cfg.get("ps4_camera_backend", "native") or "native").strip().lower()
            ps4_state = CameraManager.get_ps4_camera_state()
            if not (ps4_state.get("active_hw") or ps4_state.get("bootloader") or ps4_state.get("vcam_count")):
                raise RuntimeError(
                    "PlayStation 4 Camera não detectada.\n"
                    "Conecte a PS4 Camera em uma porta USB 3.0 e clique em Reconectar."
                )

            if ps4_backend_mode != "pscam4win":
                CameraManager.initialize_ps4_camera()

            cam_idx = int(self.cfg.get("ps4_camera_index", 0) or 0)
            camera = LatestFrameCamera(
                camera_index=cam_idx,
                target_w=1280,
                target_h=800,
                target_fps=60,
                is_pscam=True,
                orientation=self.orientation,
                ps4_eye=self.eye,
                ps4_backend_mode=ps4_backend_mode,
                is_phone_cam=False,
                anti_motion_blur=True,
            )
            if camera.ps4_backend is None and not (camera.fb_reader and camera.fb_reader.is_connected):
                camera.release()
                camera = None
                raise RuntimeError(
                    "Backend estéreo nativo da PlayStation 4 Camera indisponível.\n"
                    "Verifique o driver WinUSB ou feche outro aplicativo usando a PS4 Camera."
                )

            tuner_cfg = dict(self.cfg)
            tuner_cfg["camera_mode"] = "pscam"
            tuner_cfg["max_players"] = 1
            tuner_cfg["camera_orientation"] = self.orientation
            tuner_cfg["ps4_eye"] = self.eye

            tracker = SkalitzTracker(
                cfg=tuner_cfg,
                max_players=1,
                target_height_m=float(tuner_cfg.get("target_height_m", 1.75)),
                backend_factory=create_pose_backend,
            )
            tracker.stereo_mode = "sparse_metric"
            depth_refiner = _TunerDepthRefiner()
            fb_1280 = float(NOMINAL_FOCAL_AT_1280 * PS4_STEREO_BASELINE_M)

            with self._lock:
                self.state = "running"

            last_depth_m: Optional[np.ndarray] = None
            last_wall_z: Optional[float] = None
            depth_tick = 0
            ts_hist: deque = deque(maxlen=40)
            last_ts = time.perf_counter()

            while not self._stop.is_set():
                if hasattr(camera, "read_synced"):
                    ret, frame, secondary, _cap_fps = camera.read_synced(only_new=True)
                else:
                    ret, frame, _cap_fps = camera.read(only_new=True)
                    secondary = None

                if not ret or frame is None:
                    wait_fn = getattr(camera, "wait_for_new_frame", None)
                    if wait_fn is not None:
                        wait_fn(0.02)
                    else:
                        time.sleep(0.008)
                    continue

                now = time.perf_counter()
                dt = max(0.004, min(0.15, now - last_ts))
                last_ts = now
                ts_hist.append(now)
                if len(ts_hist) >= 3 and (ts_hist[-1] - ts_hist[0]) > 0.05:
                    live_fps = (len(ts_hist) - 1) / (ts_hist[-1] - ts_hist[0])
                else:
                    live_fps = float(_cap_fps or 0.0)

                luma = float(frame[::16, ::16].mean())
                kwargs = {"frame_left": secondary, "primary_eye": self.eye} if secondary is not None else {}
                multi = tracker.process_frame_multi(frame, **kwargs)
                player = multi.primary_player

                slot0 = tracker.slots[0]
                cal = slot0.calibrator
                stereo_z = getattr(cal, "stereo_baseline_z", None)
                floor_y = getattr(slot0.body_cache, "floor_y_norm", None)
                pitch_deg = float(getattr(cal, "camera_pitch_deg", 0.0) or 0.0)

                if secondary is not None and (depth_tick % 2 == 0):
                    st_eye = geometric_stereo_eye(self.eye, self.orientation)
                    if st_eye is not None:
                        try:
                            last_depth_m = depth_refiner.compute_depth_m(
                                frame, secondary, stereo_eye=st_eye, fb_at_1280=fb_1280
                            )
                            body_mask = getattr(player, "body_mask", None) if player is not None else None
                            last_wall_z = estimate_background_wall_z(
                                last_depth_m,
                                body_mask,
                                player_z_m=(float(stereo_z) if stereo_z is not None else None),
                            )
                        except Exception:
                            pass
                depth_tick += 1

                snap = {
                    "frame": frame,
                    "depth_m": last_depth_m,
                    "wall_z_m": last_wall_z,
                    "player": player,
                    "tracked": bool(player is not None and getattr(player, "tracked", False)),
                    "luma": luma,
                    "fps": live_fps,
                    "stereo_z": stereo_z,
                    "floor_y": floor_y,
                    "pitch_deg": pitch_deg,
                    "dt": dt,
                    "ts": now,
                }
                with self._lock:
                    self.latest_snapshot = snap

        except Exception as exc:
            with self._lock:
                self.state = "error"
                self.error_msg = str(exc)
        finally:
            if camera is not None:
                try:
                    camera.release()
                except Exception:
                    pass
            if tracker is not None:
                try:
                    tracker.close()
                except Exception:
                    pass
            with self._lock:
                if self.state != "error":
                    self.state = "stopped"

    def _run_demo(self) -> None:
        """Synthetic PS4 stereo stream for UI testing without hardware (`--demo`)."""
        from types import SimpleNamespace

        with self._lock:
            self.state = "running"
        t0 = time.perf_counter()
        w, h = 640, 400
        while not self._stop.is_set():
            now = time.perf_counter()
            el = now - t0
            mx = 0.50 + 0.30 * math.sin(el * 0.65)
            raw_x = 1.0 - mx
            z_m = 2.05 + 0.30 * math.cos(el * 0.50)
            frame = np.full((h, w, 3), (48, 28, 16), dtype=np.uint8)
            depth_m = np.full((200, 320), 3.35, dtype=np.float32)

            cx_px = raw_x * w
            pj = [(0.0, 0.0, 0.0)] * 25
            pj[3] = (cx_px, h * 0.22, 0.95)
            pj[20] = (cx_px, h * 0.32, 0.95)
            pj[4] = (cx_px - 34, h * 0.34, 0.95)
            pj[8] = (cx_px + 34, h * 0.34, 0.95)
            pj[6] = (cx_px - 52, h * 0.52, 0.90)
            pj[10] = (cx_px + 52, h * 0.52, 0.90)
            pj[0] = (cx_px, h * 0.56, 0.95)
            pj[1] = (cx_px, h * 0.44, 0.95)
            pj[12] = (cx_px - 18, h * 0.58, 0.92)
            pj[16] = (cx_px + 18, h * 0.58, 0.92)
            pj[13] = (cx_px - 20, h * 0.74, 0.90)
            pj[17] = (cx_px + 20, h * 0.74, 0.90)
            pj[14] = (cx_px - 22, h * 0.88, 0.90)
            pj[18] = (cx_px + 22, h * 0.88, 0.90)
            pj[15] = (cx_px - 24, h * 0.91, 0.90)
            pj[19] = (cx_px + 24, h * 0.91, 0.90)

            mask = np.zeros((240, 320), dtype=np.uint8)
            mx_i = int(round(raw_x * 320))
            cv2.ellipse(mask, (mx_i, 125), (26, 82), 0, 0, 360, 255, -1)
            cv2.ellipse(depth_m, (mx_i, 104), (26, 68), 0, 0, 360, float(z_m), -1)

            kj = [(0.0, 0.0, z_m, 1.0)] * 25
            player = SimpleNamespace(tracked=True, pixel_joints=pj, kinect_joints=kj, body_mask=mask)
            wall_z = estimate_background_wall_z(depth_m, mask, player_z_m=z_m)
            snap = {
                "frame": frame,
                "depth_m": depth_m,
                "wall_z_m": wall_z,
                "player": player,
                "tracked": True,
                "luma": 112.0,
                "fps": 60.0,
                "stereo_z": z_m,
                "floor_y": 0.91,
                "pitch_deg": -1.5,
                "dt": 0.016,
                "ts": now,
            }
            with self._lock:
                self.latest_snapshot = snap
            time.sleep(0.016)


def _draw_stage_heading(
    painter: QPainter, w: float, sc: float, title: str, hint: str, heading: str, body: str, color: Optional[QColor] = None
) -> None:
    """Large light title and one line under it, as in the walk stage and in the tutorial."""
    font = QFont(heading)
    font.setPixelSize(int(round(46 * sc)))
    font.setWeight(QFont.Weight.Light)
    painter.setFont(font)
    painter.setPen(color or QColor("#FFFFFF"))
    painter.drawText(QRectF(28, 56 * sc, w - 56, 58 * sc), Qt.AlignmentFlag.AlignCenter, title)
    font = QFont(body)
    font.setPixelSize(int(round(21 * sc)))
    painter.setFont(font)
    painter.setPen(QColor(219, 234, 254, 230))
    painter.drawText(QRectF(36, 116 * sc, w - 72, 32 * sc), Qt.AlignmentFlag.AlignCenter, hint)


# =============================================================================
# STEP 2 STAGE: PAINT THE FLOOR (11x7) + RAISED-ARM "AVANÇAR" STICKER AFTER 10S
# =============================================================================
class PaintFloorStage(QWidget):
    """
    Fullscreen 3D perspective 11x7 paintable floor grid (Option 2):
      - Luminous cyan-blue tiles paint wherever you walk + glowing trail + live avatar
      - After 10 seconds, pops in a prominent raised-arm "AVANÇAR" Sticker card showing the
        figure raising its arm + circular confirmation progress ring!
    """

    def __init__(self, font_heading: str = "Segoe UI", font_body: str = "Segoe UI", parent=None):
        super().__init__(parent)
        self.font_heading = font_heading
        self.font_body = font_body
        self.setMinimumSize(560, 380)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._info: Optional[PaintFloorInfo] = None
        self._grid: Tuple[Tuple[float, ...], ...] = ()
        self._trail: Tuple[Tuple[float, float], ...] = ()
        self._u_smooth: float = 0.50
        self._v_smooth: float = 0.50
        self._facing: float = 1.0
        self._sticker_anim: float = 0.0
        self._pip_pixmap: Optional[QPixmap] = None
        self._t0: float = time.perf_counter()

    def set_state(
        self,
        info: PaintFloorInfo,
        grid: Tuple[Tuple[float, ...], ...],
        trail: Tuple[Tuple[float, float], ...],
        pip_pixmap: Optional[QPixmap],
    ) -> None:
        self._info = info
        self._grid = grid
        self._trail = trail
        du = info.player_u - self._u_smooth
        if abs(du) > 0.008:
            self._facing = 1.0 if du > 0 else -1.0
        self._u_smooth += 0.28 * du
        self._v_smooth += 0.24 * (info.player_v - self._v_smooth)
        if info.advance_sticker_visible:
            self._sticker_anim = min(1.0, self._sticker_anim + 0.14)
        else:
            self._sticker_anim = 0.0
        if pip_pixmap is not None and not pip_pixmap.isNull():
            self._pip_pixmap = pip_pixmap
        self.update()

    def _project(self, u: float, v: float, rect: QRectF) -> QPointF:
        cx = rect.center().x()
        top_y = rect.top() + rect.height() * 0.44
        bot_y = rect.top() + rect.height() * 0.84
        top_w = min(rect.width() * 0.54, 720.0)
        bot_w = min(rect.width() * 0.84, 1140.0)
        vp = max(0.0, min(1.0, v)) ** 1.15
        y = top_y + (bot_y - top_y) * vp
        half_w = 0.5 * (top_w + (bot_w - top_w) * vp)
        x = cx + (u - 0.5) * 2.0 * half_w
        return QPointF(x, y)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w, h = float(self.width()), float(self.height())
        sc = max(0.75, min(w / 1280.0, h / 720.0))
        stage = QRectF(0.0, 0.0, w, h)
        clip = QPainterPath()
        clip.addRoundedRect(stage.adjusted(0.5, 0.5, -0.5, -0.5), 16.0, 16.0)
        painter.setClipPath(clip)

        bg = QRadialGradient(QPointF(w * 0.5, h * 0.62), max(w, h) * 0.74)
        bg.setColorAt(0.0, QColor("#103872"))
        bg.setColorAt(0.54, QColor("#081A38"))
        bg.setColorAt(1.0, QColor("#030A16"))
        painter.fillRect(stage, bg)

        now = time.perf_counter() - self._t0
        pulse = 0.5 + 0.5 * math.sin(now * 4.2)
        info = self._info
        cols = info.grid_cols if info else 11
        rows = info.grid_rows if info else 7
        tracked = bool(info.tracked) if info else False

        # 1. Paintable 11x7 perspective floor tiles
        for r in range(rows):
            v0, v1 = r / float(rows), (r + 1) / float(rows)
            row_vals = self._grid[r] if r < len(self._grid) else ()
            for c in range(cols):
                val = float(row_vals[c]) if c < len(row_vals) else 0.0
                u0, u1 = c / float(cols), (c + 1) / float(cols)
                poly = QPolygonF([
                    self._project(u0 + 0.004, v0 + 0.012, stage),
                    self._project(u1 - 0.004, v0 + 0.012, stage),
                    self._project(u1 - 0.004, v1 - 0.012, stage),
                    self._project(u0 + 0.004, v1 - 0.012, stage),
                ])
                if val >= 0.70:
                    glow_a = int(175 + 45 * pulse)
                    painter.setPen(QPen(QColor(186, 238, 255, 225), 1.5))
                    painter.setBrush(QColor(42, 178, 252, glow_a))
                elif val >= 0.25:
                    painter.setPen(QPen(QColor(96, 185, 255, 130), 1.1))
                    painter.setBrush(QColor(22, 92, 182, 125))
                else:
                    painter.setPen(QPen(QColor(78, 138, 215, 70), 0.9))
                    painter.setBrush(QColor(9, 27, 58, 155))
                painter.drawPolygon(poly)

        # 2. Center anchor & P1/P2 Duo rings
        c_pt = self._project(0.50, 0.50, stage)
        painter.setPen(QPen(QColor(255, 255, 255, 145), 1.6, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(c_pt, 32.0 * sc, 11.0 * sc)

        if info and info.duo_verdict == "2p_duo":
            for u_p, lbl_p, col_p in ((0.35, "P1", QColor("#38BDF8")), (0.65, "P2", QColor("#FB923C"))):
                pt = self._project(u_p, 0.50, stage)
                painter.setPen(QPen(col_p, 2.2))
                painter.setBrush(QColor(col_p.red(), col_p.green(), col_p.blue(), 44))
                painter.drawEllipse(pt, 28.0 * sc, 10.0 * sc)
                painter.setPen(QColor("#FFFFFF"))
                painter.setFont(QFont(self.font_heading, int(round(9.5 * sc)), QFont.Weight.Bold))
                painter.drawText(QRectF(pt.x() - 20, pt.y() - 10, 40, 20), Qt.AlignmentFlag.AlignCenter, lbl_p)

        # 3. Walked Trail Ribbon
        if len(self._trail) >= 2:
            path = QPainterPath()
            p0 = self._project(self._trail[0][0], self._trail[0][1], stage)
            path.moveTo(p0)
            for tu, tv in self._trail[1:]:
                path.lineTo(self._project(tu, tv, stage))
            painter.setPen(QPen(QColor(224, 248, 255, 180), 3.2 * sc, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

        # 4. Clean Vertical White Light Beam + Floor Halo (NO moving avatar on the painted floor!)
        foot_pt = self._project(self._u_smooth, self._v_smooth, stage)
        op = 1.0 if tracked else 0.30
        halo_grad = QRadialGradient(foot_pt, 58.0 * sc)
        halo_grad.setColorAt(0.0, QColor(255, 255, 255, int(215 * op)))
        halo_grad.setColorAt(0.45, QColor(56, 189, 248, int(115 * op)))
        halo_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo_grad)
        painter.drawEllipse(foot_pt, 58.0 * sc, 19.0 * sc)

        b_top = h * 0.16
        for bx_scale, ba in ((1.0, int(65 * op)), (0.34, int(195 * op))):
            sub_w = 72.0 * sc * bx_scale
            sub_r = QRectF(foot_pt.x() - sub_w * 0.5, b_top, sub_w, foot_pt.y() - b_top)
            v_grad = QLinearGradient(0, b_top, 0, foot_pt.y())
            v_grad.setColorAt(0.0, QColor(255, 255, 255, 0))
            v_grad.setColorAt(0.32, QColor(224, 242, 254, ba))
            v_grad.setColorAt(1.0, QColor(255, 255, 255, min(255, int(ba * 1.3))))
            painter.setBrush(v_grad)
            painter.drawRoundedRect(sub_r, sub_w * 0.45, sub_w * 0.45)

        painter.setPen(QPen(QColor("#FFFFFF"), 2.2 * sc))
        painter.setBrush(QColor("#38BDF8"))
        painter.drawEllipse(foot_pt, 10.0 * sc, 4.0 * sc)

        # 5. Floating Raised-Arm "AVANÇAR" Sticker (pops in after 10 seconds!)
        if info and info.advance_sticker_visible and self._sticker_anim > 0.02:
            ease = 1.0 - (1.0 - self._sticker_anim) ** 3
            st_w = 210.0 * sc * (0.85 + 0.15 * ease)
            st_h = 220.0 * sc * (0.85 + 0.15 * ease)
            st_x = w - st_w - 28.0 * sc
            st_y = 148.0 * sc
            st_rect = QRectF(st_x, st_y, st_w, st_h)

            painter.save()
            painter.setOpacity(ease)

            # Soft outer glow behind sticker
            glow_r = QRadialGradient(st_rect.center(), st_w * 0.85)
            glow_r.setColorAt(0.0, QColor(52, 211, 153, int(90 + 45 * pulse)))
            glow_r.setColorAt(1.0, QColor(52, 211, 153, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(glow_r)
            painter.drawEllipse(st_rect.center(), st_w * 0.82, st_h * 0.78)

            # Glassy sticker card
            b_col = QColor("#34D399") if info.advance_hold_progress > 0.05 else QColor("#7DD3FC")
            painter.setPen(QPen(b_col, 2.6 * sc))
            painter.setBrush(QColor(8, 28, 62, 232))
            painter.drawRoundedRect(st_rect, 20.0 * sc, 20.0 * sc)

            # Sticker circular ring around the raised-arm avatar
            icon_c = QPointF(st_rect.center().x(), st_rect.top() + st_h * 0.44)
            icon_r = 62.0 * sc
            icon_rect = QRectF(icon_c.x() - icon_r, icon_c.y() - icon_r, icon_r * 2, icon_r * 2)
            painter.setPen(QPen(QColor(125, 211, 252, 95), 4.0 * sc))
            painter.setBrush(QColor(12, 42, 88, 190))
            painter.drawEllipse(icon_rect)

            if info.advance_hold_progress > 0.01:
                ap = QPen(QColor("#34D399"), 6.0 * sc)
                ap.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(ap)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawArc(icon_rect, 90 * 16, -int(round(360.0 * info.advance_hold_progress * 16.0)))

            draw_avatar(
                painter,
                QPointF(icon_c.x() - icon_r * 0.10, icon_c.y() + icon_r * 0.80),
                icon_r * 1.62,
                "raise_arm",
                now,
            )

            # Sticker bold text: AVANÇAR
            painter.setPen(QColor("#FFFFFF"))
            painter.setFont(QFont(self.font_heading, int(round(18 * sc)), QFont.Weight.Bold))
            painter.drawText(
                QRectF(st_rect.left() + 8, st_rect.bottom() - 56 * sc, st_rect.width() - 16, 28 * sc),
                Qt.AlignmentFlag.AlignCenter,
                "AVANÇAR",
            )
            painter.setPen(QColor("#A7F3D0"))
            painter.setFont(QFont(self.font_body, int(round(10.5 * sc)), QFont.Weight.DemiBold))
            painter.drawText(
                QRectF(st_rect.left() + 8, st_rect.bottom() - 30 * sc, st_rect.width() - 16, 22 * sc),
                Qt.AlignmentFlag.AlignCenter,
                "Levante o braço",
            )
            painter.restore()

        # 6. Top Metric Pills + Headings
        if info is not None:
            m_pill = QRectF(24, 20 * sc, 270 * sc, 34 * sc)
            painter.setPen(QPen(QColor(125, 211, 252, 125), 1.2))
            painter.setBrush(QColor(7, 22, 48, 208))
            painter.drawRoundedRect(m_pill, 17 * sc, 17 * sc)
            painter.setPen(QColor("#E0F2FE"))
            painter.setFont(QFont(self.font_heading, int(round(10.5 * sc)), QFont.Weight.Bold))
            painter.drawText(
                m_pill,
                Qt.AlignmentFlag.AlignCenter,
                f"{info.usable_width_m:.1f} m de largura  •  {info.painted_depth_m:.1f} m de fundo".replace(".", ","),
            )

            v_col = (
                QColor("#34D399")
                if info.duo_verdict == "2p_duo"
                else (QColor("#38BDF8") if info.duo_verdict == "1p_comfortable" else QColor("#FBBF24"))
            )
            v_pill = QRectF(w - 266 * sc - 24, 20 * sc, 266 * sc, 34 * sc)
            painter.setPen(QPen(v_col, 1.5))
            painter.setBrush(QColor(v_col.red(), v_col.green(), v_col.blue(), 36))
            painter.drawRoundedRect(v_pill, 17 * sc, 17 * sc)
            painter.setPen(QColor("#FFFFFF"))
            painter.setFont(QFont(self.font_heading, int(round(10.5 * sc)), QFont.Weight.Bold))
            painter.drawText(v_pill, Qt.AlignmentFlag.AlignCenter, ROOM_FOR.get(info.duo_verdict, info.duo_label))

        title = info.title if info else "Pinte o seu espaço de dança!"
        hint = info.hint if info else "Ande livremente pela área."

        _draw_stage_heading(painter, w, sc, title, hint, self.font_heading, self.font_body)

        # 7. 10-second unlock progress bar under floor
        prog = float(info.progress) if info else 0.0
        bar_w = min(w * 0.44, 520.0 * sc)
        bar_h = 11.0 * sc
        bar_x = (w - bar_w) * 0.5
        bar_y = h * 0.89
        bar_rect = QRectF(bar_x, bar_y, bar_w, bar_h)
        painter.setPen(QPen(QColor(147, 197, 253, 95), 1.0))
        painter.setBrush(QColor(10, 26, 56, 215))
        painter.drawRoundedRect(bar_rect, bar_h * 0.5, bar_h * 0.5)
        if prog > 0.005:
            fill_rect = QRectF(bar_x, bar_y, max(bar_h, bar_w * prog), bar_h)
            pg = QLinearGradient(fill_rect.left(), 0, fill_rect.right(), 0)
            pg.setColorAt(0.0, QColor("#38BDF8"))
            pg.setColorAt(1.0, QColor("#34D399") if (info and info.advance_sticker_visible) else QColor("#FFFFFF"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(pg)
            painter.drawRoundedRect(fill_rect, bar_h * 0.5, bar_h * 0.5)

        # 8. Mini-PiP bottom-right
        if self._pip_pixmap is not None and not self._pip_pixmap.isNull():
            pip_w, pip_h = 232.0 * sc, 144.0 * sc
            pip_rect = QRectF(w - pip_w - 22.0, h - pip_h - 22.0, pip_w, pip_h)
            pip_clip = QPainterPath()
            pip_clip.addRoundedRect(pip_rect, 12.0, 12.0)
            painter.save()
            painter.setClipPath(pip_clip)
            painter.drawPixmap(pip_rect.toRect(), self._pip_pixmap)
            painter.restore()
            painter.setPen(QPen(QColor(255, 255, 255, 175), 1.6))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(pip_rect, 12.0, 12.0)

        painter.setClipping(False)
        painter.setPen(QPen(QColor(96, 165, 250, 75), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(stage.adjusted(0.5, 0.5, -0.5, -0.5), 16.0, 16.0)
        painter.end()


# =============================================================================
# STEP 3 STAGE: GUIDED LEFT -> RIGHT WITH AVATAR ("ESQUERDA / DIREITA")
# =============================================================================
class SideBoundsStage(QWidget):
    """
    Fullscreen Step 4 stage showing your painted floor faintly in the background while the
    stylized avatar guides you cleanly to the LEFT edge and then to the RIGHT edge.
    """

    def __init__(self, font_heading: str = "Segoe UI", font_body: str = "Segoe UI", parent=None):
        super().__init__(parent)
        self.font_heading = font_heading
        self.font_body = font_body
        self.setMinimumSize(560, 380)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._info: Optional[SideBoundsInfo] = None
        self._grid: Tuple[Tuple[float, ...], ...] = ()
        self._u_smooth: float = 0.50
        self._v_smooth: float = 0.50
        self._pip_pixmap: Optional[QPixmap] = None
        self._t0: float = time.perf_counter()

    def set_state(
        self,
        info: SideBoundsInfo,
        painted_grid: Tuple[Tuple[float, ...], ...],
        pip_pixmap: Optional[QPixmap],
    ) -> None:
        self._info = info
        self._grid = painted_grid
        self._u_smooth += 0.28 * (info.player_u - self._u_smooth)
        self._v_smooth += 0.22 * (info.player_v - self._v_smooth)
        if pip_pixmap is not None and not pip_pixmap.isNull():
            self._pip_pixmap = pip_pixmap
        self.update()

    def _project(self, u: float, v: float, rect: QRectF) -> QPointF:
        cx = rect.center().x()
        top_y = rect.top() + rect.height() * 0.48
        bot_y = rect.top() + rect.height() * 0.84
        top_w = min(rect.width() * 0.52, 680.0)
        bot_w = min(rect.width() * 0.82, 1100.0)
        vp = max(0.0, min(1.0, v)) ** 1.15
        y = top_y + (bot_y - top_y) * vp
        half_w = 0.5 * (top_w + (bot_w - top_w) * vp)
        x = cx + (u - 0.5) * 2.0 * half_w
        return QPointF(x, y)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w, h = float(self.width()), float(self.height())
        sc = max(0.75, min(w / 1280.0, h / 720.0))
        stage = QRectF(0.0, 0.0, w, h)
        clip = QPainterPath()
        clip.addRoundedRect(stage.adjusted(0.5, 0.5, -0.5, -0.5), 16.0, 16.0)
        painter.setClipPath(clip)

        bg = QRadialGradient(QPointF(w * 0.5, h * 0.66), max(w, h) * 0.72)
        bg.setColorAt(0.0, QColor("#113772"))
        bg.setColorAt(0.52, QColor("#081A38"))
        bg.setColorAt(1.0, QColor("#030A16"))
        painter.fillRect(stage, bg)

        now = time.perf_counter() - self._t0
        pulse = 0.5 + 0.5 * math.sin(now * 4.5)
        info = self._info
        is_left = (info.subphase == "reach_left") if info else True
        tracked = bool(info.tracked) if info else False
        in_target = bool(info.in_target) if info else False
        progress = float(info.progress) if info else 0.0
        target_u = float(info.target_u) if info else (0.22 if is_left else 0.78)

        # 1. Faint translucent backdrop of your painted floor from Step 3 (visual continuity!)
        rows = len(self._grid)
        cols = len(self._grid[0]) if rows > 0 else 0
        for r in range(rows):
            v0, v1 = r / float(rows), (r + 1) / float(rows)
            for c in range(cols):
                val = float(self._grid[r][c])
                if val < 0.30:
                    continue
                u0, u1 = c / float(cols), (c + 1) / float(cols)
                poly = QPolygonF([
                    self._project(u0 + 0.004, v0 + 0.012, stage),
                    self._project(u1 - 0.004, v0 + 0.012, stage),
                    self._project(u1 - 0.004, v1 - 0.012, stage),
                    self._project(u0 + 0.004, v1 - 0.012, stage),
                ])
                painter.setPen(QPen(QColor(125, 211, 252, 48), 0.9))
                painter.setBrush(QColor(42, 165, 245, 55 if val >= 0.70 else 28))
                painter.drawPolygon(poly)

        # 2. Target Side Zone Circle + Animated Directional Chevrons
        tgt_pt = self._project(target_u, 0.52, stage)
        rx, ry = 88.0 * sc, 28.0 * sc
        t_col = QColor("#34D399") if in_target else QColor("#FFFFFF")

        t_halo = QRadialGradient(tgt_pt, rx * 1.55)
        t_halo.setColorAt(0.0, QColor(t_col.red(), t_col.green(), t_col.blue(), int(110 + 50 * pulse)))
        t_halo.setColorAt(1.0, QColor(t_col.red(), t_col.green(), t_col.blue(), 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(t_halo)
        painter.drawEllipse(tgt_pt, rx * 1.55, ry * 1.65)

        painter.setPen(QPen(QColor(t_col.red(), t_col.green(), t_col.blue(), 230), 3.0 * sc))
        painter.setBrush(QColor(56, 189, 248, 52 if not in_target else 90))
        painter.drawEllipse(tgt_pt, rx, ry)

        if progress > 0.01:
            arc_r = QRectF(tgt_pt.x() - rx - 8 * sc, tgt_pt.y() - ry - 5 * sc, (rx + 8 * sc) * 2, (ry + 5 * sc) * 2)
            ap = QPen(QColor("#34D399"), 5.5 * sc)
            ap.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(ap)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawArc(arc_r, 90 * 16, -int(round(progress * 360.0 * 16.0)))

        # Directional chevrons from center/player toward the requested side
        if not in_target:
            src_u = self._u_smooth if tracked else 0.50
            du = target_u - src_u
            if abs(du) > 0.08:
                direction = 1.0 if du > 0 else -1.0
                ps = (now * 2.3) % 1.0
                for i in range(4):
                    frac = (i + ps) / 4.0
                    if frac < 0.14 or frac > 0.86:
                        continue
                    pt = self._project(src_u + du * frac, 0.52, stage)
                    fade = math.sin(frac * math.pi)
                    painter.setPen(
                        QPen(QColor(125, 240, 255, int(235 * fade)), 3.6 * sc, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                    )
                    sz = 14.0 * sc
                    painter.drawLine(QPointF(pt.x() - direction * sz, pt.y() - sz * 0.7), pt)
                    painter.drawLine(QPointF(pt.x() - direction * sz, pt.y() + sz * 0.7), pt)

        # 3. Guide Avatar demonstrating LEFT or RIGHT side!
        draw_avatar(painter, tgt_pt, 230.0 * sc, "point", now, mirrored=not is_left)

        # 4. Live Player Foot Beam (smooth vertical fade into stage backdrop)
        if tracked:
            p_pt = self._project(self._u_smooth, self._v_smooth, stage)
            b_top = h * 0.20
            for bx_scale, ba in ((1.0, 48), (0.38, 125)):
                sub_w = 64.0 * sc * bx_scale
                sub_r = QRectF(p_pt.x() - sub_w * 0.5, b_top, sub_w, p_pt.y() - b_top)
                v_grad = QLinearGradient(0, b_top, 0, p_pt.y())
                v_grad.setColorAt(0.0, QColor(255, 255, 255, 0))
                v_grad.setColorAt(0.35, QColor(224, 242, 254, ba))
                v_grad.setColorAt(1.0, QColor(255, 255, 255, int(ba * 1.35)))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(v_grad)
                painter.drawRoundedRect(sub_r, sub_w * 0.45, sub_w * 0.45)
            painter.setPen(QPen(QColor("#FFFFFF"), 2.0 * sc))
            painter.setBrush(QColor("#38BDF8"))
            painter.drawEllipse(p_pt, 12.0 * sc, 5.0 * sc)

        # 5. Headings
        title = info.title if info else "Vá para a ESQUERDA."
        hint = info.hint if info else "Dê passos para o lado indicado pelo boneco."

        color = QColor("#34D399") if in_target else QColor("#FFFFFF")
        _draw_stage_heading(painter, w, sc, title, hint, self.font_heading, self.font_body, color)

        # 6. Progress Bar
        bar_w = min(w * 0.44, 520.0 * sc)
        bar_h = 11.0 * sc
        bar_x = (w - bar_w) * 0.5
        bar_y = h * 0.89
        bar_rect = QRectF(bar_x, bar_y, bar_w, bar_h)
        painter.setPen(QPen(QColor(147, 197, 253, 95), 1.0))
        painter.setBrush(QColor(10, 26, 56, 215))
        painter.drawRoundedRect(bar_rect, bar_h * 0.5, bar_h * 0.5)
        if progress > 0.005:
            fill_rect = QRectF(bar_x, bar_y, max(bar_h, bar_w * progress), bar_h)
            pg = QLinearGradient(fill_rect.left(), 0, fill_rect.right(), 0)
            pg.setColorAt(0.0, QColor("#38BDF8"))
            pg.setColorAt(1.0, QColor("#34D399"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(pg)
            painter.drawRoundedRect(fill_rect, bar_h * 0.5, bar_h * 0.5)

        # 7. Mini-PiP bottom-right
        if self._pip_pixmap is not None and not self._pip_pixmap.isNull():
            pip_w, pip_h = 232.0 * sc, 144.0 * sc
            pip_rect = QRectF(w - pip_w - 22.0, h - pip_h - 22.0, pip_w, pip_h)
            pip_clip = QPainterPath()
            pip_clip.addRoundedRect(pip_rect, 12.0, 12.0)
            painter.save()
            painter.setClipPath(pip_clip)
            painter.drawPixmap(pip_rect.toRect(), self._pip_pixmap)
            painter.restore()
            painter.setPen(QPen(QColor(255, 255, 255, 175), 1.6))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(pip_rect, 12.0, 12.0)

        painter.setClipping(False)
        painter.setPen(QPen(QColor(96, 165, 250, 75), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(stage.adjusted(0.5, 0.5, -0.5, -0.5), 16.0, 16.0)
        painter.end()


# =============================================================================
# MAIN STANDALONE FULLSCREEN SKALITZ TUNER WINDOW
# =============================================================================
class SkalitzTunerWindow(QMainWindow):
    """
    Standalone Fullscreen PlayStation 4 Camera Skalitz Tuner application window.

    `surface_stack` holds what fills the window: home, tutorial, the wizard and the camera-trouble page.
    Inside the wizard, `step_stack` holds the camera check (step 0) and the calibration stages (steps 1 to 4).
    """

    SURFACE_HOME, SURFACE_TUTORIAL, SURFACE_WIZARD, SURFACE_TROUBLE = range(4)
    CAMERA_START_LIMIT_S = 35.0  # first start: firmware upload, camera and body model
    CAMERA_SILENCE_LIMIT_S = 6.0

    def __init__(
        self,
        *,
        eye: Optional[str] = None,
        orientation: Optional[int] = None,
        demo_mode: bool = False,
        auto_start_camera: bool = True,
    ) -> None:
        super().__init__()
        apply_theme_palette(True)
        self.font_title, self.font_heading, self.font_body = _load_bundled_fonts()
        self._sfx = _TunerSfxPlayer(self)

        from sensor.config_manager import ConfigManager
        self._cfg_mgr = ConfigManager()
        self.cfg: Dict[str, Any] = dict(self._cfg_mgr.config)

        self._eye = str(eye or self.cfg.get("ps4_eye", "right") or "right").strip().lower()
        self._orientation = int(
            orientation if orientation is not None else (self.cfg.get("camera_orientation", 0) or 0)
        )
        self._demo_mode = bool(demo_mode)
        self._use_depth_view = True

        self.active_step: int = 0
        self._calibrator = TunerFlowCalibrator(is_pscam=True)
        self._outcome: Optional[TunerOutcome] = None
        self._worker: Optional[_PS4TunerWorker] = None
        self._leaving_worker: Optional[_PS4TunerWorker] = None
        self._profile_saved: bool = False
        self._watch_ts: float = -1.0
        self._watch_perf: float = time.perf_counter()
        self._last_snap_ts: float = -1.0
        self._last_tick_perf: float = time.perf_counter()
        self._last_error_state_played: bool = False
        self._was_tracked_in_step: bool = False
        self._lost_track_s: float = 0.0
        self._last_raw_x: float = 0.50
        self._last_z_m: Optional[float] = None
        self._last_floor_y: Optional[float] = None
        self._last_pitch: float = 0.0

        self.setWindowTitle("Skalitz Tuner")
        self.resize(1240, 760)
        self.setMinimumSize(960, 620)
        icon_path = PROJECT_ROOT / "assets" / "icons" / "app_icon.ico"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._build_ui()
        self._apply_styles()

        for key, action in (
            (Qt.Key.Key_Escape, self._handle_back),
            (Qt.Key.Key_F11, self._toggle_fullscreen),
            (Qt.Key.Key_Space, self._handle_space_shortcut),
        ):
            QShortcut(QKeySequence(key), self, action).setAutoRepeat(False)  # a key held down counts once

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(33)
        self._tick_timer.timeout.connect(self._on_tick)

        self.home_page.setFocus(Qt.FocusReason.OtherFocusReason)
        if auto_start_camera:
            self.start_camera()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        self.surface_stack = FadeStack(self, opaque_pages=True)
        self.setCentralWidget(self.surface_stack)

        # Opening pages share one background, so going from one to another only changes the text
        backdrop = TunerBackdrop()
        fonts = {"font_heading": self.font_heading, "font_body": self.font_body}
        self.home_page = HomePage(backdrop, font_title=self.font_title, **fonts)
        self.home_page.space_requested.connect(self._open_space_calibration)
        self.home_page.camera_requested.connect(self._open_camera_check)
        self.home_page.fullscreen_requested.connect(self._toggle_fullscreen)
        self.home_page.exit_requested.connect(self.close)
        self.tutorial_page = TutorialPage(backdrop, **fonts)
        self.tutorial_page.finished.connect(lambda: self._advance_to_step1(play_sfx=True))
        self.tutorial_page.troubled.connect(self._show_camera_trouble)
        self.tutorial_page.left.connect(self._go_home)
        self.trouble_page = CameraTroublePage(backdrop, **fonts)
        self.trouble_page.retry_requested.connect(self._retry_camera)
        self.trouble_page.home_requested.connect(self._go_home)

        root = QWidget(self)
        root.setObjectName("tunerRoot")
        root.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.wizard_page = root
        for page in (self.home_page, self.tutorial_page, root, self.trouble_page):
            self.surface_stack.addWidget(page)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(24, 14, 24, 14)
        outer.setSpacing(12)

        # Header: name on the left, thin progress line in the middle, window controls on the right
        self.lbl_brand = QLabel("Skalitz Tuner", root)
        self.lbl_brand.setObjectName("tunerBrand")
        self.step_progress = StepProgress(5, root)

        self.lbl_hw_pill = QLabel("Ligando a câmera...", root)
        self.lbl_hw_pill.setObjectName("hwStatusPill")
        self.lbl_hw_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_hw_pill.setFixedHeight(30)

        self.btn_fullscreen = QPushButton("Tela cheia", root)
        self.btn_fullscreen.setObjectName("tunerGhostBtn")
        self.btn_fullscreen.setToolTip("Tela cheia ou janela (F11)")
        self.btn_fullscreen.clicked.connect(self._toggle_fullscreen)
        self.btn_exit = QPushButton("Sair", root)
        self.btn_exit.setObjectName("tunerGhostBtn")
        self.btn_exit.setToolTip("Fechar o Skalitz Tuner")
        self.btn_exit.clicked.connect(self.close)

        controls = QHBoxLayout()
        controls.setSpacing(4)
        controls.addStretch(1)
        controls.addWidget(self.lbl_hw_pill)
        for btn in (self.btn_fullscreen, self.btn_exit):
            btn.setFixedHeight(30)
            controls.addWidget(btn)
        top = QGridLayout()
        top.addWidget(self.lbl_brand, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.step_progress, 0, 1, Qt.AlignmentFlag.AlignCenter)
        top.addLayout(controls, 0, 2)
        top.setColumnStretch(0, 1)
        top.setColumnStretch(2, 1)
        outer.addLayout(top)

        # Buttons under the stages: "Voltar" on the left, what each step needs on the right
        self.btn_back = QPushButton("Voltar", root)
        self.btn_back.clicked.connect(self._handle_back)
        self.btn_reconnect = QPushButton("Reconectar", root)
        self.btn_reconnect.setToolTip("Desligar e ligar a câmera de novo")
        self.btn_reconnect.clicked.connect(self.start_camera)
        self._step_buttons: Dict[int, List[QPushButton]] = {0: [self.btn_reconnect]}

        self.step_stack = FadeStack(root)
        self.step_stack.addWidget(self._build_step0_camera())
        self.step_stack.addWidget(self._build_step1_walk_to_center())
        self.step_stack.addWidget(self._build_step2_paint_floor())
        self.step_stack.addWidget(self._build_step3_side_bounds())
        self.step_stack.addWidget(self._build_step4_summary())
        outer.addWidget(self.step_stack, 1)

        footer = QHBoxLayout()
        footer.setSpacing(10)
        footer.addWidget(self.btn_back)
        footer.addStretch(1)
        for buttons in self._step_buttons.values():
            for btn in buttons:
                footer.addWidget(btn)
        for btn in (self.btn_back, *(b for buttons in self._step_buttons.values() for b in buttons)):
            if not btn.objectName():
                btn.setObjectName("tunerSecBtn")
            btn.setFixedHeight(38)
        outer.addLayout(footer)

        for btn in root.findChildren(QPushButton):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._refresh_chrome()

    def _make_chip(self, title: str, val: str = "--") -> Tuple[QFrame, QLabel]:
        box = QFrame(self)
        box.setObjectName("tunerChip")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(3)
        lt = QLabel(title.upper(), box)
        lt.setObjectName("tunerChipTitle")
        lv = QLabel(val, box)
        lv.setObjectName("tunerChipVal")
        lv.setWordWrap(True)
        lay.addWidget(lt)
        lay.addWidget(lv)
        lay.addStretch(1)
        return box, lv

    def _build_step0_camera(self) -> QWidget:
        page = QWidget(self.step_stack)
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 2)
        lay.setSpacing(16)

        pv_card = QFrame(page)
        pv_card.setObjectName("tunerCard")
        pv_lay = QVBoxLayout(pv_card)
        pv_lay.setContentsMargins(0, 0, 0, 14)
        pv_lay.setSpacing(10)

        self.hdr_step0_pv = CardSectionHeader(
            "Verificar Câmera",
            "Fique de pé na frente da câmera e veja se o seu corpo todo aparece",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=pv_card,
        )
        self.seg_view = SegmentedControl(
            ["Profundidade", "Imagem"],
            tooltips=["Mostra o que está perto e o que está longe", "Mostra a imagem da câmera, como num espelho"],
            font_heading=self.font_heading,
            parent=self.hdr_step0_pv,
        )
        self.seg_view.indexChanged.connect(lambda i: setattr(self, "_use_depth_view", i == 0))
        self.hdr_step0_pv.right_layout.addWidget(self.seg_view)
        pv_lay.addWidget(self.hdr_step0_pv)

        self.lbl_preview = QLabel("Ligando a câmera...", pv_card)
        self.lbl_preview.setWordWrap(True)
        self.lbl_preview.setObjectName("tunerPreview")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(480, 320)
        self.lbl_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        wrap = QHBoxLayout()
        wrap.setContentsMargins(16, 0, 16, 0)
        wrap.addWidget(self.lbl_preview)
        pv_lay.addLayout(wrap, 1)
        lay.addWidget(pv_card, 3)

        side = QFrame(page)
        side.setObjectName("tunerCard")
        side.setFixedWidth(340)
        s_lay = QVBoxLayout(side)
        s_lay.setContentsMargins(0, 0, 0, 16)
        s_lay.setSpacing(10)

        self.hdr_step0_side = CardSectionHeader(
            "O que a câmera vê",
            "Muda na hora, enquanto você se mexe",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=side,
        )
        s_lay.addWidget(self.hdr_step0_side)

        col = QVBoxLayout()
        col.setContentsMargins(16, 4, 16, 0)
        col.setSpacing(10)

        c1, self.lbl_c_light = self._make_chip("Luz", "Medindo...")
        c2, self.lbl_c_frame = self._make_chip("Enquadramento", "Fique na frente da câmera")
        c3, self.lbl_c_dist = self._make_chip("Distância", "Medindo...")
        col.addWidget(c1)
        col.addWidget(c2)
        col.addWidget(c3)

        self.lbl_c_tip = QLabel(
            "Para começar sem voltar ao computador, levante um braço acima da cabeça por 1 segundo.",
            side,
        )
        self.lbl_c_tip.setObjectName("tunerMuted")
        self.lbl_c_tip.setWordWrap(True)
        col.addWidget(self.lbl_c_tip)
        col.addStretch(1)

        self.btn_start_wtc = QPushButton("INICIAR CALIBRAÇÃO", side)
        self.btn_start_wtc.setObjectName("tunerPrimaryBtn")
        self.btn_start_wtc.setFixedHeight(48)
        self.btn_start_wtc.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_start_wtc.clicked.connect(lambda: self._advance_to_step1(play_sfx=True))
        col.addWidget(self.btn_start_wtc)

        s_lay.addLayout(col, 1)
        lay.addWidget(side)
        return page

    def _build_step1_walk_to_center(self) -> QWidget:
        page = QWidget(self.step_stack)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 2)
        lay.setSpacing(10)

        self.wtc_stage = WalkToCenterStage(font_heading=self.font_heading, font_body=self.font_body, parent=page)
        lay.addWidget(self.wtc_stage, 1)

        self.btn_wtc_restart = QPushButton("Recomeçar", self.wizard_page)
        self.btn_wtc_restart.clicked.connect(lambda: self._calibrator.reset_walk_to_center())
        self.btn_wtc_skip = QPushButton("Pular", self.wizard_page)
        self.btn_wtc_skip.setToolTip("Usar o lugar onde você está agora como centro")
        self.btn_wtc_skip.clicked.connect(self._skip_walk_to_center)
        self._step_buttons[1] = [self.btn_wtc_restart, self.btn_wtc_skip]
        return page

    def _build_step2_paint_floor(self) -> QWidget:
        page = QWidget(self.step_stack)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 2)
        lay.setSpacing(10)

        self.paint_stage = PaintFloorStage(font_heading=self.font_heading, font_body=self.font_body, parent=page)
        lay.addWidget(self.paint_stage, 1)

        self.btn_clear_paint = QPushButton("Recomeçar", self.wizard_page)
        self.btn_clear_paint.setToolTip("Apagar o que já foi pintado")
        self.btn_clear_paint.clicked.connect(lambda: self._calibrator.reset_paint_floor())
        self.btn_finish_paint = QPushButton("Continuar", self.wizard_page)
        self.btn_finish_paint.setObjectName("tunerPrimaryBtn")
        self.btn_finish_paint.clicked.connect(lambda: self._advance_to_step3_sides(play_sfx=True))
        self._step_buttons[2] = [self.btn_clear_paint, self.btn_finish_paint]
        return page

    def _build_step3_side_bounds(self) -> QWidget:
        page = QWidget(self.step_stack)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 2)
        lay.setSpacing(10)

        self.sides_stage = SideBoundsStage(font_heading=self.font_heading, font_body=self.font_body, parent=page)
        lay.addWidget(self.sides_stage, 1)

        self.btn_side_restart = QPushButton("Recomeçar", self.wizard_page)
        self.btn_side_restart.clicked.connect(lambda: self._calibrator.reset_side_bounds())
        self.btn_side_accept = QPushButton("Confirmar aqui", self.wizard_page)
        self.btn_side_accept.setToolTip("Usar o lugar onde você está agora como limite deste lado")
        self.btn_side_accept.clicked.connect(self._manual_accept_side)
        self._step_buttons[3] = [self.btn_side_restart, self.btn_side_accept]
        return page

    def _build_step4_summary(self) -> QWidget:
        """Clean centered Fullscreen Summary (NO top-down map!)."""
        page = QWidget(self.step_stack)
        outer = QHBoxLayout(page)
        outer.setContentsMargins(0, 12, 0, 4)
        outer.addStretch(1)

        col_host = QWidget(page)
        col_host.setMaximumWidth(780)
        col = QVBoxLayout(col_host)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(16)
        col.addStretch(1)

        res_card = QFrame(col_host)
        res_card.setObjectName("tunerCard")
        rl = QVBoxLayout(res_card)
        rl.setContentsMargins(0, 0, 0, 20)
        rl.setSpacing(14)

        self.hdr_sum = CardSectionHeader(
            "Seu espaço está medido!",
            "Veja como ficou e salve para usar no Legacy PSCam Sensor",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=res_card,
        )
        rl.addWidget(self.hdr_sum)

        body = QVBoxLayout()
        body.setContentsMargins(20, 4, 20, 0)
        body.setSpacing(14)

        # Score Hero Box
        score_box = QFrame(res_card)
        score_box.setObjectName("tunerChip")
        sb = QVBoxLayout(score_box)
        sb.setContentsMargins(18, 16, 18, 16)
        sb.setSpacing(9)

        top_s = QHBoxLayout()
        self.lbl_score_val = QLabel("-- / 100", score_box)
        self.lbl_score_val.setObjectName("tunerScoreVal")
        self.lbl_score_badge = QLabel("Pronto", score_box)
        self.lbl_score_badge.setObjectName("tunerScoreBadge")
        self.lbl_score_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_score_badge.setFixedHeight(28)
        top_s.addWidget(self.lbl_score_val)
        top_s.addStretch(1)
        top_s.addWidget(self.lbl_score_badge)
        sb.addLayout(top_s)

        self.bar_score = QProgressBar(score_box)
        self.bar_score.setObjectName("tunerScoreBar")
        self.bar_score.setRange(0, 100)
        self.bar_score.setTextVisible(False)
        self.bar_score.setFixedHeight(10)
        sb.addWidget(self.bar_score)

        self.lbl_score_head = QLabel("", score_box)
        self.lbl_score_head.setObjectName("tunerMuted")
        self.lbl_score_head.setWordWrap(True)
        sb.addWidget(self.lbl_score_head)
        body.addWidget(score_box)

        # 4 Metrics Grid
        mg = QGridLayout()
        mg.setSpacing(12)
        c_d, self.lbl_s_dist = self._make_chip("Distância", "--")
        c_a, self.lbl_s_area = self._make_chip("Espaço para dançar", "--")
        c_c, self.lbl_s_cam = self._make_chip("Câmera", "--")
        c_l, self.lbl_s_light = self._make_chip("Luz", "--")
        mg.addWidget(c_d, 0, 0)
        mg.addWidget(c_a, 0, 1)
        mg.addWidget(c_c, 1, 0)
        mg.addWidget(c_l, 1, 1)
        body.addLayout(mg)

        self.chk_small_space = QCheckBox("Ligar o ajuste para espaços pequenos", res_card)
        self.chk_small_space.setToolTip("No Legacy PSCam Sensor ele se chama Small Space Assist")
        self.chk_small_space.setObjectName("tunerCheck")
        body.addWidget(self.chk_small_space)

        self.lbl_save_status = QLabel("", res_card)
        self.lbl_save_status.setObjectName("tunerMuted")
        self.lbl_save_status.setWordWrap(True)
        body.addWidget(self.lbl_save_status)

        btns = QHBoxLayout()
        btns.setSpacing(12)
        self.btn_recal = QPushButton("Medir de novo", res_card)
        self.btn_recal.setObjectName("tunerSecBtn")
        self.btn_recal.setFixedHeight(46)
        self.btn_recal.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_recal.clicked.connect(lambda: self._advance_to_step1(play_sfx=True))
        btns.addWidget(self.btn_recal)

        self.btn_save = QPushButton("Salvar meu espaço", res_card)
        self.btn_save.setObjectName("tunerPrimaryBtn")
        self.btn_save.setFixedHeight(46)
        self.btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save.clicked.connect(self._save_profile)
        btns.addWidget(self.btn_save, 1)
        body.addLayout(btns)

        rl.addLayout(body)
        col.addWidget(res_card)
        col.addStretch(1)

        outer.addWidget(col_host, 10)
        outer.addStretch(1)
        return page

    # -------------------------------------------------------------- lifecycle
    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self.btn_fullscreen.setText("Janela" if self.isFullScreen() else "Tela cheia")
            self.home_page.set_fullscreen(self.isFullScreen())

    def start_camera(self) -> None:
        """(Re)starts the camera in the background. It never waits here and never changes the page on the screen."""
        self._release_camera()
        self.lbl_hw_pill.setText("Ligando a câmera...")
        self.lbl_preview.setPixmap(QPixmap())
        self.lbl_preview.setText("Ligando a câmera...")
        self._clear_check_chips("Medindo...")
        self.btn_start_wtc.setEnabled(False)
        self._last_snap_ts = -1.0
        self._watch_ts = -1.0
        self._watch_perf = time.perf_counter()
        self._last_error_state_played = False
        self._calibrator.reset_all()
        self._place_step(0, animate=False)

        self._worker = _PS4TunerWorker(
            cfg=self.cfg,
            eye=self._eye,
            orientation=self._orientation,
            demo_mode=self._demo_mode,
        )
        self._worker.start(after=self._leaving_worker)
        self._leaving_worker = None
        self._tick_timer.start()

    def _release_camera(self) -> None:
        """Lets go of the camera without holding the window until it is off."""
        self._tick_timer.stop()
        if self._worker is not None:
            self._worker.request_stop()
            self._leaving_worker = self._worker
            self._worker = None

    def stop_camera(self) -> None:
        self._release_camera()
        w = self._leaving_worker
        self._leaving_worker = None
        if w is not None:
            w.stop()

    def closeEvent(self, event) -> None:
        self.tutorial_page.stop()
        self.stop_camera()
        super().closeEvent(event)

    # ------------------------------------------------------------ surfaces
    @property
    def surface(self) -> int:
        return self.surface_stack.currentIndex()

    def _show_surface(self, index: int, animate: bool = True) -> None:
        if index != self.SURFACE_TUTORIAL:
            self.tutorial_page.stop()
        # Taken off the old page first: otherwise Qt gives the focus to a button the person did not choose
        self.surface_stack.setFocus(Qt.FocusReason.OtherFocusReason)
        if animate:
            self.surface_stack.fade_to(index, SURFACE_FADE_MS)
        else:
            self.surface_stack.setCurrentIndex(index)
        self.surface_stack.currentWidget().setFocus(Qt.FocusReason.OtherFocusReason)

    def _go_home(self) -> None:
        self._release_camera()
        self._calibrator.reset_check()
        self.home_page.play_intro()
        self._show_surface(self.SURFACE_HOME)

    def _ensure_camera(self) -> None:
        if self._worker is None or self._worker.get_snapshot()[0] in ("error", "stopped"):
            self.start_camera()

    def _open_camera_check(self) -> None:
        self._sfx.play("selected")
        self._ensure_camera()
        self._calibrator.reset_check()
        self._set_step(0, animate=False)

    def _open_space_calibration(self) -> None:
        """The tutorial starts at once and the camera gets ready behind it."""
        self._sfx.play("selected")
        self._ensure_camera()
        self.tutorial_page.start()
        self._show_surface(self.SURFACE_TUTORIAL)

    def _camera_trouble(self, state: str, error: str, snap: Optional[Dict[str, Any]]) -> Optional[str]:
        """What is wrong with the camera now (a key of CAMERA_TROUBLES), or None."""
        if state == "error":
            return camera_trouble_kind(error)
        now = time.perf_counter()
        if snap is not None and float(snap["ts"]) != self._watch_ts:
            self._watch_ts = float(snap["ts"])
            self._watch_perf = now
        silence = now - self._watch_perf
        if self._watch_ts < 0.0:
            return "silent" if silence > self.CAMERA_START_LIMIT_S else None
        return "lost" if silence > self.CAMERA_SILENCE_LIMIT_S else None

    def _show_camera_trouble(self) -> None:
        worker = self._worker
        state, error, snap = worker.get_snapshot() if worker is not None else ("error", "", None)
        self.trouble_page.set_trouble(self._camera_trouble(state, error, snap) or "silent")
        self._note_camera_error(error)
        self._show_surface(self.SURFACE_TROUBLE)

    def _note_camera_error(self, error: str) -> None:
        """One error sound and one line in the log per failure; the screen only shows plain words."""
        if self._last_error_state_played:
            return
        self._last_error_state_played = True
        self._sfx.play("error", cooldown_s=2.0)
        if error:
            try:
                ERROR_LOG.write_text(error, encoding="utf-8")
            except OSError:
                pass

    def _retry_camera(self) -> None:
        """From the camera-trouble page: the tutorial goes on where it stopped, a lost stage starts over."""
        from_stage = self.active_step > 0
        self.start_camera()
        self.tutorial_page.wait_for_camera(then_start=from_stage)
        self._show_surface(self.SURFACE_TUTORIAL)

    def _place_step(self, idx: int, animate: bool) -> None:
        self.active_step = max(0, min(4, int(idx)))
        self._was_tracked_in_step = False
        self._lost_track_s = 0.0
        if self.active_step in (1, 2, 3):
            self._on_tick(before_showing=True)
        if self.active_step == 1 and not self.wtc_stage.isVisible():
            self.wtc_stage.step_time(1.0)  # the room is already turned to the right side when it fades in
        if animate:
            self.step_stack.fade_to(self.active_step, STAGE_FADE_MS)
        else:
            self.step_stack.setCurrentIndex(self.active_step)
        self._refresh_chrome()

    def _set_step(self, idx: int, animate: bool = True) -> None:
        in_wizard = self.surface == self.SURFACE_WIZARD
        self._place_step(idx, animate and in_wizard)
        if not in_wizard:
            self._show_surface(self.SURFACE_WIZARD)

    def _advance_to_step1(self, *, play_sfx: bool = True) -> None:
        self._profile_saved = False
        self._calibrator.reset_walk_to_center()
        self._outcome = None
        self._last_tick_perf = time.perf_counter()
        if play_sfx:
            self._sfx.play("selected")
        self._set_step(1, animate=True)

    def _advance_to_step2_paint(self, *, play_sfx: bool = True) -> None:
        self._calibrator.reset_paint_floor()
        self._outcome = None
        self._last_tick_perf = time.perf_counter()
        if play_sfx:
            self._sfx.play("selected")
        self._set_step(2, animate=True)

    def _advance_to_step3_sides(self, *, play_sfx: bool = True) -> None:
        self._calibrator.reset_side_bounds()
        self._outcome = None
        self._last_tick_perf = time.perf_counter()
        if play_sfx:
            self._sfx.play("selected")
        self._set_step(3, animate=True)

    def _finish_to_summary(self, *, play_sfx: bool = True) -> None:
        self._outcome = self._calibrator.finalize()
        self._populate_summary(self._outcome)
        if play_sfx:
            self._sfx.play("selected")
        self._set_step(4, animate=True)

    def _skip_walk_to_center(self) -> None:
        self._calibrator.skip_walk_to_center_using_current(
            raw_x=self._last_raw_x,
            z_m=self._last_z_m,
            floor_y_norm=self._last_floor_y,
            pitch_deg=self._last_pitch,
        )
        self._advance_to_step2_paint(play_sfx=True)

    def _manual_accept_side(self) -> None:
        done = self._calibrator.accept_current_side_bound()
        if done:
            self._finish_to_summary(play_sfx=True)
        else:
            self._sfx.play("confirmation")

    def _handle_back(self) -> None:
        if self.surface == self.SURFACE_HOME:
            self.close()
        elif self.surface != self.SURFACE_WIZARD or self._step_leads_home():
            self._go_home()
        elif self.active_step == 2:
            self._advance_to_step1(play_sfx=False)
        elif self.active_step == 3:
            self._advance_to_step2_paint(play_sfx=False)
        else:
            self._advance_to_step3_sides(play_sfx=False)

    def _step_leads_home(self) -> bool:
        """Whether "Voltar" in this step leaves the wizard instead of going to the step before."""
        return self.active_step <= 1 or (self.active_step == 4 and self._profile_saved)

    def _press_focused_button(self) -> bool:
        """Presses the button that has the focus. Buttons only take it with Tab, never from a click."""
        focused = self.focusWidget()
        if not isinstance(focused, (QPushButton, QCheckBox)) or not focused.isVisible():
            return False
        focused.click()
        return True

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if event.isAutoRepeat():
            event.accept()
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._press_focused_button():
            event.accept()
        elif self.surface != self.SURFACE_WIZARD and self.surface_stack.currentWidget().handle_key(key):
            event.accept()
        else:
            super().keyPressEvent(event)

    def _handle_space_shortcut(self) -> None:
        if self._press_focused_button():
            return
        if self.surface != self.SURFACE_WIZARD:
            self.surface_stack.currentWidget().handle_key(Qt.Key.Key_Space)
        elif self.active_step == 0 and self.btn_start_wtc.isEnabled():
            self._advance_to_step1(play_sfx=True)
        elif self.active_step == 1:
            self._skip_walk_to_center()
        elif self.active_step == 2:
            self._advance_to_step3_sides(play_sfx=True)
        elif self.active_step == 3:
            self._manual_accept_side()

    # -------------------------------------------------------------- live tick
    def _on_tick(self, *, before_showing: bool = False) -> None:
        """`before_showing`: gives the stage about to appear its first frame, so it fades in already complete."""
        worker = self._worker
        if worker is None:
            return
        state, err_msg, snap = worker.get_snapshot()
        trouble = self._camera_trouble(state, err_msg, snap)
        if before_showing:
            if trouble is not None:
                return
            self._last_snap_ts = -1.0  # this frame also has to fill the small preview
        elif self.surface != self.SURFACE_WIZARD:
            self._tick_opening_pages(trouble, snap)
            return
        if trouble is not None and self.active_step in (1, 2, 3):
            self._show_camera_trouble()
            return
        if trouble is not None and self.active_step == 0:
            screen = CAMERA_TROUBLES[trouble]
            self.lbl_hw_pill.setText("Câmera desligada")
            self.lbl_preview.setPixmap(QPixmap())
            self.lbl_preview.setText(
                f"<p style='font-size: 30px; color: #FFFFFF;'>{screen.title}</p><p style='font-size: 15px;'>{screen.body}</p>"
            )
            self._clear_check_chips("Sem imagem")
            self.btn_start_wtc.setEnabled(False)
            self._note_camera_error(err_msg)
            return
        if state == "error" or snap is None:
            return

        now_wall = time.perf_counter()
        dt_wall = max(0.004, min(0.15, now_wall - self._last_tick_perf))
        self._last_tick_perf = now_wall

        is_new_frame = float(snap["ts"]) != self._last_snap_ts
        self._last_snap_ts = float(snap["ts"])

        frame = snap["frame"]
        fh, fw = frame.shape[:2]
        player = snap["player"]
        tracked = bool(snap["tracked"])
        luma = float(snap["luma"])
        fps = float(snap.get("fps", 0.0) or 0.0)
        stereo_z = snap["stereo_z"]
        floor_y = snap["floor_y"]
        pitch_deg = float(snap["pitch_deg"])
        depth_m = snap["depth_m"]
        wall_z = snap.get("wall_z_m")
        pj = getattr(player, "pixel_joints", None) if player is not None else None
        kj = getattr(player, "kinect_joints", None) if player is not None else None

        self._last_z_m = float(stereo_z) if stereo_z is not None else self._last_z_m
        self._last_floor_y = floor_y if floor_y is not None else self._last_floor_y
        self._last_pitch = pitch_deg

        self._last_error_state_played = False
        self.lbl_hw_pill.setText(f"{'Demonstração' if self._demo_mode else 'Câmera ligada'}  •  {fps:.0f} FPS")
        self.btn_start_wtc.setEnabled(True)

        # Play gentle error SFX if tracking drops for > 1.8s mid-calibration (steps 1..3)
        if self.active_step in (1, 2, 3):
            if tracked:
                self._was_tracked_in_step = True
                self._lost_track_s = 0.0
            elif self._was_tracked_in_step:
                self._lost_track_s += dt_wall
                if self._lost_track_s >= 1.8:
                    self._sfx.play("error", cooldown_s=5.0)
                    self._lost_track_s = 0.0

        def _make_pip() -> Optional[QPixmap]:
            if not is_new_frame:
                return None
            pip_bgr = render_hd_tuner_preview_bgr(
                frame,
                depth_m=depth_m,
                use_depth_view=(self._use_depth_view and depth_m is not None),
                player=player,
                floor_y_norm=floor_y,
                out_w=240,
                out_h=150,
            )
            return _bgr_to_qpixmap(pip_bgr)

        if self.active_step == 0:
            if is_new_frame:
                info = self._calibrator.observe_camera_check(
                    dt=dt_wall,
                    tracked=tracked,
                    lighting_luma=luma,
                    camera_fps=fps,
                    pixel_joints=pj,
                    kinect_joints=kj,
                    frame_w=fw,
                    frame_h=fh,
                    stereo_z_m=stereo_z,
                    floor_y_norm=floor_y,
                    pitch_deg=pitch_deg,
                    passive_wall_z_m=wall_z,
                )
                self._update_check_chips(info)

                pv_w = max(420, self.lbl_preview.width())
                pv_h = max(280, self.lbl_preview.height())
                s = min(pv_w / float(fw), pv_h / float(fh))
                out_w = max(240, int(round(fw * s)))
                out_h = max(150, int(round(fh * s)))
                bgr = render_hd_tuner_preview_bgr(
                    frame,
                    depth_m=depth_m,
                    use_depth_view=(self._use_depth_view and depth_m is not None),
                    player=player,
                    floor_y_norm=info.floor_y_norm,
                    out_w=out_w,
                    out_h=out_h,
                )
                bgr = decorate_check_preview_bgr(bgr, info)
                self.lbl_preview.setPixmap(_bgr_to_qpixmap(bgr))

                if info.hand_raise_triggered:
                    self._advance_to_step1(play_sfx=True)

        elif self.active_step == 1:
            winfo = self._calibrator.observe_walk_to_center(
                dt=dt_wall,
                tracked=tracked,
                lighting_luma=luma,
                pixel_joints=pj,
                kinect_joints=kj,
                frame_w=fw,
                frame_h=fh,
                stereo_z_m=stereo_z,
                floor_y_norm=floor_y,
                pitch_deg=pitch_deg,
                passive_wall_z_m=wall_z,
            )
            self._last_raw_x = 1.0 - winfo.player_nx_mirror
            self.wtc_stage.set_state(winfo, _make_pip())

            if winfo.just_hit_corner:
                self._sfx.play("confirmation")
            if winfo.just_completed:
                self._advance_to_step2_paint(play_sfx=True)

        elif self.active_step == 2:
            pinfo = self._calibrator.observe_paint_floor(
                dt=dt_wall,
                tracked=tracked,
                lighting_luma=luma,
                pixel_joints=pj,
                kinect_joints=kj,
                frame_w=fw,
                frame_h=fh,
                stereo_z_m=stereo_z,
                floor_y_norm=floor_y,
                pitch_deg=pitch_deg,
                passive_wall_z_m=wall_z,
            )
            self.paint_stage.set_state(
                pinfo,
                self._calibrator.get_paint_grid_snapshot(),
                self._calibrator.get_trail_snapshot(),
                _make_pip(),
            )
            if pinfo.just_sticker_appeared:
                self._sfx.play("confirmation")
            if pinfo.completed:
                self._advance_to_step3_sides(play_sfx=True)

        elif self.active_step == 3:
            sinfo = self._calibrator.observe_side_bounds(
                dt=dt_wall,
                tracked=tracked,
                lighting_luma=luma,
                pixel_joints=pj,
                kinect_joints=kj,
                frame_w=fw,
                frame_h=fh,
                stereo_z_m=stereo_z,
                floor_y_norm=floor_y,
                pitch_deg=pitch_deg,
                passive_wall_z_m=wall_z,
            )
            self.sides_stage.set_state(
                sinfo,
                self._calibrator.get_paint_grid_snapshot(),
                _make_pip(),
            )
            if sinfo.just_completed:
                self._finish_to_summary(play_sfx=True)
            elif sinfo.just_confirmed_side:
                self._sfx.play("confirmation")

    def _tick_opening_pages(self, trouble: Optional[str], snap: Optional[Dict[str, Any]]) -> None:
        """Camera frames while no wizard page is on the screen: only whether they arrive matters."""
        if self.surface == self.SURFACE_TUTORIAL:
            if trouble is not None:
                self.tutorial_page.set_camera("trouble")
                return
            if snap is None:
                return
            if float(snap["ts"]) != self._last_snap_ts:
                # Light and frame rate for the summary. Nobody is in place yet, so no body and no wall
                self._last_snap_ts = float(snap["ts"])
                self._calibrator.observe_camera_check(
                    dt=0.0,
                    tracked=False,
                    lighting_luma=float(snap["luma"]),
                    camera_fps=float(snap.get("fps", 0.0) or 0.0),
                    pixel_joints=None,
                    kinect_joints=None,
                    frame_w=snap["frame"].shape[1],
                    frame_h=snap["frame"].shape[0],
                )
            self.tutorial_page.set_camera("ready")
        elif self.surface == self.SURFACE_TROUBLE and trouble is None and snap is not None:
            # The image came back by itself (a loose cable, a computer waking up): go on from the same place
            self._last_error_state_played = False
            if self.active_step in (1, 2, 3):
                self._last_tick_perf = time.perf_counter()
                self._show_surface(self.SURFACE_WIZARD)
            else:
                self.tutorial_page.wait_for_camera()
                self._show_surface(self.SURFACE_TUTORIAL)

    @staticmethod
    def _meters(value: float) -> str:
        return f"{value:.2f} m".replace(".", ",")

    def _clear_check_chips(self, text: str) -> None:
        for label in (self.lbl_c_light, self.lbl_c_frame, self.lbl_c_dist):
            label.setText(text)
        self.lbl_c_tip.setText("")

    def _update_check_chips(self, info: CameraCheckInfo) -> None:
        self.lbl_c_light.setText("Boa" if info.lighting_ok else "Está escuro. Acenda uma luz.")

        if not info.tracked:
            self.lbl_c_frame.setText("Fique na frente da câmera")
        else:
            f_map = {
                "full": "Corpo inteiro",
                "knees": "Os pés estão cortados",
                "upper": "As pernas estão cortadas",
                "bust": "Você está muito perto",
            }
            ov = "sobra espaço para levantar as mãos" if info.overhead_ok else "falta espaço para levantar as mãos"
            self.lbl_c_frame.setText(f"{f_map.get(info.body_framing, info.body_framing)}, {ov}")

        if info.distance_m is None:
            self.lbl_c_dist.setText("Medindo...")
        else:
            wall = f", parede a {self._meters(info.wall_z_m)}" if info.wall_z_m is not None else ""
            self.lbl_c_dist.setText(f"Você está a {self._meters(info.distance_m)}{wall}")
        self.lbl_c_tip.setText(info.headline.replace(" — ", ": "))

    def _populate_summary(self, out: TunerOutcome) -> None:
        rep = out.score_report
        res = out.result

        self.lbl_score_val.setText(f"{rep.score} / 100")
        self.lbl_score_badge.setText(report_in_portuguese(rep.rating))
        self.bar_score.setValue(rep.score)
        self.lbl_score_head.setText(report_in_portuguese(rep.headline))

        wall_txt = f", parede a {self._meters(out.wall_z_m)}" if out.wall_z_m else ""
        self.lbl_s_dist.setText(f"Você dança a {self._meters(res.baseline_z_m)}{wall_txt}")
        size = f"{self._meters(out.usable_width_m)} de largura por {self._meters(out.painted_depth_m)} de fundo"
        self.lbl_s_area.setText(f"{ROOM_FOR.get(out.duo_verdict, out.duo_label)}\n{size}")

        ov_txt = "As mãos no alto aparecem" if out.overhead_ok else "Incline um pouco para cima"
        self.lbl_s_cam.setText(ov_txt)
        self.lbl_s_light.setText("Boa" if res.lighting_ok else "Está escuro. Acenda uma luz.")

        self.chk_small_space.setChecked(bool(res.recommend_small_space))
        self.lbl_save_status.setText(report_in_portuguese(rep.tip))

    def _save_profile(self) -> None:
        out = self._outcome
        if out is None:
            return
        cam_idx = int(self.cfg.get("ps4_camera_index", 0) or 0)
        room_key = f"pscam:{cam_idx}"
        kwargs = out.result.to_cache_kwargs()
        ok = self._cfg_mgr.update_room_calibration(room_key, **kwargs)
        if self.chk_small_space.isChecked():
            self._cfg_mgr.config["small_space_assist_enabled"] = True
            self._cfg_mgr.save()
        if ok:
            self.lbl_save_status.setText("Pronto! O seu espaço foi salvo. Você já pode fechar o Skalitz Tuner.")
            self._profile_saved = True
            self._refresh_chrome()
            self._sfx.play("confirmation")
        else:
            self.lbl_save_status.setText("Não deu para salvar. Tente de novo.")
            self._sfx.play("error")

    # ------------------------------------------------------------------ theme
    def _refresh_chrome(self) -> None:
        """Shows around the page only what the current step needs."""
        checking = self.active_step == 0
        focused = self.focusWidget()
        for step, buttons in self._step_buttons.items():
            for btn in buttons:
                if btn is focused and step != self.active_step:
                    self.wizard_page.setFocus(Qt.FocusReason.OtherFocusReason)  # else Qt picks the next button
                btn.setVisible(step == self.active_step)
        self.lbl_hw_pill.setVisible(checking)
        self.step_progress.setVisible(not checking)
        if not checking:
            self.step_progress.set_step(self.active_step)
        self.btn_back.setText("Voltar ao início" if self._step_leads_home() else "Voltar")

    def _apply_styles(self) -> None:
        self.setStyleSheet(f"""
            QWidget#tunerRoot {{
                background-color: {PALETTE["bg_window"]};
                color: {PALETTE["text_main"]};
            }}
            QLabel#tunerBrand {{
                font-family: '{self.font_title}';
                font-size: 17px;
                font-weight: 600;
                color: {PALETTE["text_muted"]};
            }}
            QLabel#hwStatusPill {{
                font-family: '{self.font_heading}';
                font-size: 10.5px;
                font-weight: 600;
                color: #BAE6FD;
                background-color: #11223E;
                border: 1px solid #24477A;
                border-radius: 15px;
                padding: 0px 12px;
            }}
            QFrame#tunerCard {{
                background-color: {PALETTE["bg_card"]};
                border: 1px solid {PALETTE["border_subtle"]};
                border-radius: 16px;
            }}
            QFrame#tunerChip {{
                background-color: {PALETTE["bg_card_subtle"]};
                border: 1px solid {PALETTE["border_subtle"]};
                border-radius: 11px;
            }}
            QLabel#tunerChipTitle {{
                font-family: '{self.font_heading}';
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 0.6px;
                color: {PALETTE["text_dim"]};
            }}
            QLabel#tunerChipVal {{
                font-family: '{self.font_body}';
                font-size: 13px;
                font-weight: 600;
                color: {PALETTE["text_main"]};
            }}
            QLabel#tunerMuted {{
                font-family: '{self.font_body}';
                font-size: 11.5px;
                color: {PALETTE["text_muted"]};
            }}
            QLabel#tunerPreview {{
                background-color: #061020;
                color: #BAE6FD;
                border: 1px solid {PALETTE["border_subtle"]};
                border-radius: 12px;
                font-family: '{self.font_heading}';
                font-size: 14px;
            }}
            QLabel#tunerScoreVal {{
                font-family: '{self.font_heading}';
                font-size: 30px;
                font-weight: 700;
                color: #FFFFFF;
            }}
            QLabel#tunerScoreBadge {{
                font-family: '{self.font_heading}';
                font-size: 12px;
                font-weight: 700;
                color: #7DD3FC;
                background-color: #13284A;
                border: 1px solid #28528A;
                border-radius: 14px;
                padding: 0px 14px;
            }}
            QProgressBar#tunerScoreBar {{
                background-color: #1E293B;
                border: none;
                border-radius: 5px;
            }}
            QProgressBar#tunerScoreBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #1A73E8, stop:1 #38BDF8);
                border-radius: 5px;
            }}
            QCheckBox#tunerCheck {{
                font-family: '{self.font_body}';
                font-size: 12.5px;
                color: {PALETTE["text_main"]};
                spacing: 8px;
            }}
            QCheckBox#tunerCheck::indicator {{
                width: 17px;
                height: 17px;
                border-radius: 5px;
                border: 1px solid {PALETTE["input_border"]};
                background-color: {PALETTE["input_bg"]};
            }}
            QCheckBox#tunerCheck::indicator:hover, QCheckBox#tunerCheck::indicator:focus {{
                border-color: #93C5FD;
            }}
            QCheckBox#tunerCheck::indicator:checked {{
                background-color: {PALETTE["ps_blue"]};
                border-color: {PALETTE["ps_blue"]};
            }}
            QPushButton#tunerPrimaryBtn {{
                font-family: '{self.font_heading}';
                font-size: 12.5px;
                font-weight: 700;
                color: #FFFFFF;
                background-color: {PALETTE["ps_blue"]};
                border: none;
                border-radius: 10px;
                padding: 0px 18px;
            }}
            QPushButton#tunerPrimaryBtn:hover {{
                background-color: {PALETTE["ps_blue_hover"]};
            }}
            QPushButton#tunerPrimaryBtn:disabled {{
                background-color: {PALETTE["btn_cta_disabled_bg"]};
                color: {PALETTE["btn_cta_disabled_fg"]};
            }}
            QPushButton#tunerSecBtn {{
                font-family: '{self.font_heading}';
                font-size: 11.5px;
                font-weight: 600;
                color: {PALETTE["text_main"]};
                background-color: #202736;
                border: 1px solid {PALETTE["border_subtle"]};
                border-radius: 9px;
                padding: 0px 14px;
            }}
            QPushButton#tunerSecBtn:hover {{
                background-color: #2A3346;
                border-color: #3B82F6;
            }}
            QPushButton#tunerGhostBtn {{
                font-family: '{self.font_heading}';
                font-size: 12.5px;
                font-weight: 500;
                color: {PALETTE["text_muted"]};
                background: transparent;
                border: 1px solid transparent;
                border-radius: 8px;
                padding: 0px 12px;
            }}
            QPushButton#tunerGhostBtn:hover {{
                color: #FFFFFF;
                background-color: {PALETTE["tab_gray_hover"]};
            }}
            QPushButton#tunerSecBtn:focus, QPushButton#tunerGhostBtn:focus {{
                border: 2px solid #FFFFFF;
            }}
            QPushButton#tunerPrimaryBtn:focus {{
                border: 2px solid #FFFFFF;
            }}
        """)
        for hdr in (self.hdr_step0_pv, self.hdr_step0_side, self.hdr_sum):
            hdr.refresh_theme()
        self.seg_view.refresh_theme()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Skalitz Tuner — Standalone PlayStation 4 Camera Calibrator")
    parser.add_argument("--eye", choices=("left", "right"), default=None, help="PS4 Camera primary eye")
    parser.add_argument("--orientation", type=int, choices=(0, 90, 180, 270), default=None, help="Camera rotation")
    parser.add_argument("--windowed", action="store_true", help="Open in windowed mode instead of fullscreen")
    parser.add_argument("--demo", action="store_true", help="Run with synthetic dancer (no PS4 Camera required)")
    args = parser.parse_args(argv)

    try:
        app = QApplication.instance() or QApplication(sys.argv)
        win = SkalitzTunerWindow(
            eye=args.eye,
            orientation=args.orientation,
            demo_mode=args.demo,
            auto_start_camera=False,  # the camera turns on only when one of the two options is chosen
        )
        if args.windowed or os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            win.show()
        else:
            win.showFullScreen()
        return int(app.exec())
    except Exception:
        tb = traceback.format_exc()
        try:
            ERROR_LOG.write_text(tb, encoding="utf-8")
        except Exception:
            pass
        sys.stderr.write(tb)
        return 1


if __name__ == "__main__":
    sys.exit(main())
