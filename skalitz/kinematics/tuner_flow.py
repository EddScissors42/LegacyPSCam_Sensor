"""
Skalitz Tuner v2 Flow Engine — Pure, Isolated Room Calibration State Machine.

Replaces the legacy "Step out of the room / Clear Room" stage with a 5-step console-style
calibration flow built for PlayStation 4 Camera:
  - Passive background wall measurement from stereo depth outside the dilated player mask
    (no need to leave the room — moving laterally even exposes the wall behind center!)
  - Step 0 (Camera & Angle): Live lighting, camera FPS, full-body framing, overhead hand
    headroom check, camera pitch tilt arrows, and optional hands-free arm-raise trigger.
  - Step 1 (Walk to Center — Kinect-style):
      * Corner phase: generic "Vá para o canto da sala" (figure defaults to Left, smoothly
        switches to Right if the player steps into the Right corner).
      * Center phase: glowing circle in the center ("Agora vá para o centro"), detects when
        ONE FOOT steps into the circle (`foot_state = "one_foot_left" | "one_foot_right"`)
        so the avatar places one foot into the circle, then triggers circular `"FIQUE AÍ!"`
        loading (`1.5 s`) once centered to lock baseline distance, center X, floor & pitch.
  - Step 2 (Paint the Floor — Free-Roam 11x7): Walk freely across your usable dance area
    painting glowing tiles in real time. After 10 seconds, reveals the raised-arm `"AVANÇAR"`
    sticker (never auto-cuts mid-walk!) and advances when the player raises an arm (`1.0 s`).
  - Step 3 (Side Bounds — Left -> Right with Avatar): Guided Left then Right confirmation
    with the avatar demonstrating each side, including smart wall-stop auto-accept for tight
    rooms so furniture/walls never block calibration.
  - Step 4 (Summary): Produces `TunerOutcome` with a standard `PlaySpaceResult` + 0-100 Score.

Strict isolation rule (`tests/test_skalitz_isolation.py`):
  - ZERO imports of `mediapipe`, `pose_backends`, `PySide6`, `ui`, `sensor`, or `ctypes.windll`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from skalitz.kinematics.play_space_calibrator import (
    PlaySpaceResult,
    PlaySpaceScoreReport,
    compute_play_space_score,
)

# Kinect v2 25-joint indices (skalitz/kinematics/landmarks.py JointType order)
_J_SPINE_BASE = 0
_J_HEAD = 3
_J_SH_L = 4
_J_WRIST_L = 6
_J_SH_R = 8
_J_WRIST_R = 10
_J_HIP_L = 12
_J_KNEE_L = 13
_J_ANKLE_L = 14
_J_FOOT_L = 15
_J_HIP_R = 16
_J_KNEE_R = 17
_J_ANKLE_R = 18
_J_FOOT_R = 19


def _median(vals: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if not clean:
        return None
    clean.sort()
    n = len(clean)
    mid = n // 2
    if n % 2 == 1:
        return clean[mid]
    return 0.5 * (clean[mid - 1] + clean[mid])


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _joint_xy(
    pixel_joints: Optional[Sequence],
    idx: int,
    frame_w: int,
    frame_h: int,
    min_conf: float = 0.25,
) -> Optional[Tuple[float, float]]:
    if not pixel_joints or idx >= len(pixel_joints) or frame_w <= 0 or frame_h <= 0:
        return None
    pt = pixel_joints[idx]
    if pt is None or len(pt) < 3:
        return None
    px, py, conf = float(pt[0]), float(pt[1]), float(pt[2])
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(conf)) or conf < min_conf:
        return None
    return (px / float(frame_w), py / float(frame_h))


def estimate_background_wall_z(
    depth_m: Optional[np.ndarray],
    body_mask: Optional[np.ndarray] = None,
    *,
    player_z_m: Optional[float] = None,
) -> Optional[float]:
    """
    Passively measures the room's back wall depth (meters) from a stereo depth map
    WITHOUT asking the user to leave the room.

    Dilates the player's `body_mask` with a generous safety margin, crops out the lower
    floor region (bottom 24%) and ceiling edge (top 8%), and computes the 65th percentile
    of valid background depth pixels. When `player_z_m` is known, prefers pixels behind
    the player (`z >= player_z_m + 0.15 m`) so nearby side furniture doesn't pull the
    wall reading in front of the dancer.
    """
    if depth_m is None or not isinstance(depth_m, np.ndarray) or depth_m.ndim != 2 or depth_m.size < 100:
        return None
    dh, dw = depth_m.shape[:2]

    bg_mask = np.ones((dh, dw), dtype=bool)
    y_top = int(round(dh * 0.08))
    y_bot = int(round(dh * 0.76))
    bg_mask[:y_top, :] = False
    bg_mask[y_bot:, :] = False

    if body_mask is not None and isinstance(body_mask, np.ndarray) and body_mask.size > 0:
        m = body_mask
        if m.ndim == 3:
            m = m[:, :, 0]
        if m.shape[:2] != (dh, dw):
            m = cv2.resize(m, (dw, dh), interpolation=cv2.INTER_NEAREST)
        person_bin = (m >= 48).astype(np.uint8)
        if np.any(person_bin):
            k_w = max(11, int(round(dw * 0.16)) | 1)
            k_h = max(9, int(round(dh * 0.14)) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_w, k_h))
            dilated = cv2.dilate(person_bin, kernel, iterations=1)
            bg_mask &= (dilated == 0)

    valid = bg_mask & np.isfinite(depth_m) & (depth_m >= 0.90) & (depth_m <= 5.80)
    vals = depth_m[valid]
    if vals.size < 45:
        return None

    if player_z_m is not None and math.isfinite(player_z_m) and 0.60 <= player_z_m <= 4.50:
        behind = vals[vals >= float(player_z_m) + 0.15]
        if behind.size >= 35:
            vals = behind

    wall_z = float(np.percentile(vals, 65.0))
    return round(_clamp(wall_z, 0.90, 5.80), 3) if math.isfinite(wall_z) else None


@dataclass(frozen=True)
class CameraCheckInfo:
    """Live telemetry for Step 0 (Camera, Angle, Overhead Reach & FPS check)."""

    tracked: bool
    lighting_luma: float
    lighting_ok: bool
    camera_fps: float
    fps_ok: bool
    head_visible: bool
    feet_visible: bool
    overhead_ok: bool
    body_framing: str
    tilt_guidance: str          # "ok" | "tilt_up" | "tilt_down"
    pitch_deg: float
    distance_m: Optional[float]
    wall_z_m: Optional[float]
    floor_y_norm: Optional[float]
    head_y_norm: Optional[float]
    hand_raise_progress: float  # 0.0 -> 1.0
    hand_raise_triggered: bool
    headline: str


@dataclass(frozen=True)
class WalkToCenterInfo:
    """Live telemetry for Step 1 (Kinect-style Corner -> One Foot In -> Center 'Fique aí!')."""

    subphase: str               # "go_to_side" | "walk_to_center" | "locked"
    corner_side: str            # "left" (default) | "right" (auto-switches if player goes right)
    tracked: bool
    player_nx_mirror: float     # 0..1 mirrored horizontal body position
    player_z_norm: float        # 0..1 visual depth (0=far, 1=near)
    distance_m: Optional[float]
    target_nx_mirror: float     # 0.18 / 0.82 during corner, 0.50 during center
    target_z_norm: float        # ~0.50
    in_zone: bool
    foot_state: str             # "outside" | "one_foot_left" | "one_foot_right" | "both_in"
    center_loading: bool        # True while player is centered holding "Fique aí!"
    horiz_dir: str              # "left" | "right" | "ok"
    depth_dir: str              # "forward" | "back" | "ok"
    progress: float             # 0.0 -> 1.0 for current subphase
    title: str
    hint: str
    step_badge: str
    just_hit_corner: bool
    just_completed: bool


@dataclass(frozen=True)
class PaintFloorInfo:
    """Live telemetry for Step 2 (Option 2: Free-Roam 11x7 + Raised-Arm 'Avançar' Sticker after 10s)."""

    tracked: bool
    grid_cols: int
    grid_rows: int
    player_u: float
    player_v: float
    player_x_m: float
    player_dz_m: float
    distance_m: Optional[float]
    painted_tiles: int
    total_tiles: int
    walked_width_m: float
    usable_width_m: float
    painted_depth_m: float
    painted_area_m2: float
    duo_verdict: str            # "2p_duo" | "1p_comfortable" | "1p_compact"
    duo_label: str
    elapsed_s: float
    duration_s: float
    progress: float             # 0..1 up to 10s unlock
    advance_sticker_visible: bool
    advance_hold_progress: float  # 0..1 raised-arm hold on the sticker after 10s
    can_finish: bool
    title: str
    hint: str
    step_badge: str
    just_painted_new_tile: bool
    just_sticker_appeared: bool
    completed: bool


@dataclass(frozen=True)
class SideBoundsInfo:
    """Live telemetry for Step 3 (Guided Left -> Right confirmation with Avatar)."""

    subphase: str               # "reach_left" | "reach_right" | "done"
    tracked: bool
    player_u: float             # 0..1 on the 11x7 floor perspective
    player_v: float
    player_x_m: float
    target_u: float
    target_x_m: float
    in_target: bool
    wall_stop_active: bool      # True when steady near physical room wall
    progress: float             # 0..1 hold progress for current side
    confirmed_left_x_m: Optional[float]
    confirmed_right_x_m: Optional[float]
    title: str
    hint: str
    step_badge: str
    just_confirmed_side: bool
    just_completed: bool


@dataclass(frozen=True)
class TunerOutcome:
    """Final result produced by `TunerFlowCalibrator.finalize()`."""

    result: PlaySpaceResult
    score_report: PlaySpaceScoreReport
    walked_width_m: float
    usable_width_m: float
    painted_depth_m: float
    painted_area_m2: float
    confirmed_left_x_m: Optional[float]
    confirmed_right_x_m: Optional[float]
    duo_verdict: str
    duo_label: str
    overhead_ok: bool
    camera_fps: float
    wall_z_m: Optional[float]
    grid_cols: int
    grid_rows: int
    painted_grid: Tuple[Tuple[float, ...], ...]
    trail_uv: Tuple[Tuple[float, float], ...]
    center_u: float
    center_v: float


class TunerFlowCalibrator:
    """
    Stateful calibration engine for the standalone PS4 Camera Skalitz Tuner v2:
      Step 0: Camera & Angle Check (+ overhead margin + passive wall depth + arm-raise trigger)
      Step 1: Kinect-style Corner -> One Foot In -> Center Loading ("Fique aí!")
      Step 2: Free-Roam Paint the Floor (11x7) -> after 10s reveals raised-arm "AVANÇAR" sticker
      Step 3: Guided Left -> Right bounds check with avatar (+ wall-stop auto-accept)
      Step 4: Summary (`finalize()` -> `TunerOutcome` containing standard `PlaySpaceResult`)
    """

    PS4_HFOV_DEG: float = 76.3
    NOMINAL_SHOULDER_WIDTH_M: float = 0.40
    MIN_LUMA_OK: float = 48.0
    MIN_FPS_OK: float = 24.0
    HEADROOM_MIN_Y: float = 0.12

    # Hands-free arm-raise trigger
    HAND_RAISE_HOLD_S: float = 1.05

    # Step 1 (Corner -> One Foot In -> Center Loading) tuning
    CORNER_LEFT_MAX_X: float = 0.34
    CORNER_RIGHT_MIN_X: float = 0.66
    CORNER_HOLD_S: float = 0.60
    CENTER_RING_OUTER_X: float = 0.175   # radius where 1st foot crosses into the center circle
    CENTER_BODY_EDGE_X: float = 0.195    # fallback torso rim radius if feet are temporarily occluded
    CENTER_TOL_X: float = 0.105          # full-body centered radius -> starts "Fique aí!" loading
    CENTER_HOLD_S: float = 1.50
    IDEAL_Z_MIN_M: float = 1.45
    IDEAL_Z_MAX_M: float = 2.85

    # Step 2 (Paint the Floor 11x7 + 10s Sticker) tuning
    PAINT_COLS: int = 11
    PAINT_ROWS: int = 7
    PAINT_HALF_SPAN_X_M: float = 1.75    # total 3.50 m horizontal grid window
    PAINT_HALF_SPAN_Z_M: float = 0.95    # total 1.90 m depth window around baseline_z
    PAINT_DURATION_S: float = 10.0

    # Step 3 (Guided Left -> Right confirmation with avatar) tuning
    SIDE_TARGET_MIN_M: float = 0.68
    SIDE_TARGET_MAX_M: float = 1.25
    SIDE_HOLD_S: float = 0.95
    SIDE_WALL_STOP_MIN_M: float = 0.32
    SIDE_WALL_STOP_HOLD_S: float = 1.40
    SIDE_WALL_STOP_SPEED_MPS: float = 0.22

    def __init__(self, *, is_pscam: bool = True, paint_duration_s: float = PAINT_DURATION_S) -> None:
        self.is_pscam: bool = bool(is_pscam)
        self.paint_duration_s: float = max(2.0, float(paint_duration_s))
        self.reset_all()

    # ------------------------------------------------------------------ resets
    def reset_all(self) -> None:
        self._luma_samples: List[float] = []
        self._fps_samples: List[float] = []
        self._wall_z_samples: List[float] = []
        self._overhead_ok_flags: List[bool] = []
        self._check_hand_raise_s: float = 0.0
        self._check_hand_triggered: bool = False
        self.reset_walk_to_center()
        self.reset_paint_floor()
        self.reset_side_bounds()

    def reset_check(self) -> None:
        self._check_hand_raise_s = 0.0
        self._check_hand_triggered = False

    def reset_walk_to_center(self) -> None:
        self._wtc_subphase: str = "go_to_side"
        # Default avatar corner is ALWAYS left; dynamically switches to right if player goes right
        self._wtc_corner_side: str = "left"
        self._wtc_corner_hold: float = 0.0
        self._wtc_center_hold: float = 0.0
        self._wtc_corner_x_m: Optional[float] = None
        self._wtc_corner_mirror_x: Optional[float] = None

        self._center_raw_x: List[float] = []
        self._center_z: List[float] = []
        self._center_sh_w: List[float] = []
        self._center_floor_y: List[float] = []
        self._center_pitch: List[float] = []
        self._center_feet_vis: List[bool] = []
        self._center_knees_vis: List[bool] = []
        self._center_hips_vis: List[bool] = []

        self.locked_baseline_z_m: float = 2.05
        self.locked_center_raw_x: float = 0.50
        self.locked_center_mirror_x: float = 0.50

    def reset_paint_floor(self) -> None:
        self._paint_grid: List[List[float]] = [
            [0.0 for _ in range(self.PAINT_COLS)] for _ in range(self.PAINT_ROWS)
        ]
        cc = self.PAINT_COLS // 2
        cr = self.PAINT_ROWS // 2
        self._paint_grid[cr][cc] = 0.55

        self._paint_elapsed: float = 0.0
        self._paint_sticker_announced: bool = False
        self._paint_completed: bool = False
        self._paint_hand_raise_s: float = 0.0
        self._paint_trail: List[Tuple[float, float]] = []
        self._paint_min_x_m: float = 0.0
        self._paint_max_x_m: float = 0.0
        self._paint_min_z_m: Optional[float] = None
        self._paint_max_z_m: Optional[float] = None
        self._paint_xs_m: List[float] = []
        self._paint_zs_m: List[float] = []
        self._paint_raw_x: List[float] = []
        self._paint_sh_w: List[float] = []
        self._paint_floor_y: List[float] = []
        self._paint_pitch: List[float] = []
        self._paint_feet_vis: List[bool] = []
        self._paint_knees_vis: List[bool] = []
        self._paint_hips_vis: List[bool] = []
        self._smooth_x_m: float = 0.0
        self._smooth_dz_m: float = 0.0

    def reset_side_bounds(self) -> None:
        self._side_subphase: str = "reach_left"
        self._side_hold_s: float = 0.0
        self._side_wall_stop_s: float = 0.0
        self._side_prev_x_m: Optional[float] = None
        self._side_left_samples: List[float] = []
        self._side_right_samples: List[float] = []
        self._confirmed_left_x_m: Optional[float] = None
        self._confirmed_right_x_m: Optional[float] = None

    # ------------------------------------------------------------ body helpers
    def _extract_body(
        self,
        *,
        tracked: bool,
        pixel_joints: Optional[Sequence],
        kinect_joints: Optional[Sequence],
        frame_w: int,
        frame_h: int,
        stereo_z_m: Optional[float],
        floor_y_norm: Optional[float],
    ) -> Dict[str, object]:
        out: Dict[str, object] = {
            "tracked": False,
            "raw_x": 0.5,
            "mirror_x": 0.5,
            "foot_l_mirror_x": None,
            "foot_r_mirror_x": None,
            "sh_w": None,
            "z_m": None,
            "head_vis": False,
            "head_y": None,
            "feet_vis": False,
            "knees_vis": False,
            "hips_vis": False,
            "framing": "none",
            "floor_y": floor_y_norm,
            "hand_raised": False,
        }
        if not tracked or not pixel_joints or frame_w <= 0 or frame_h <= 0:
            return out

        sh_l = _joint_xy(pixel_joints, _J_SH_L, frame_w, frame_h, 0.25)
        sh_r = _joint_xy(pixel_joints, _J_SH_R, frame_w, frame_h, 0.25)
        hip_l = _joint_xy(pixel_joints, _J_HIP_L, frame_w, frame_h, 0.20)
        hip_r = _joint_xy(pixel_joints, _J_HIP_R, frame_w, frame_h, 0.20)
        spine = _joint_xy(pixel_joints, _J_SPINE_BASE, frame_w, frame_h, 0.20)
        head = _joint_xy(pixel_joints, _J_HEAD, frame_w, frame_h, 0.25)
        wrist_l = _joint_xy(pixel_joints, _J_WRIST_L, frame_w, frame_h, 0.30)
        wrist_r = _joint_xy(pixel_joints, _J_WRIST_R, frame_w, frame_h, 0.30)

        xs: List[float] = []
        if sh_l is not None and sh_r is not None:
            xs.append(0.5 * (sh_l[0] + sh_r[0]))
            sh_w = abs(sh_r[0] - sh_l[0])
            if 0.03 <= sh_w <= 0.95:
                out["sh_w"] = sh_w
        if hip_l is not None and hip_r is not None:
            xs.append(0.5 * (hip_l[0] + hip_r[0]))
        elif spine is not None:
            xs.append(spine[0])
        if not xs and head is not None:
            xs.append(head[0])
        if not xs:
            return out

        raw_x = _clamp(sum(xs) / len(xs), 0.02, 0.98)
        out["tracked"] = True
        out["raw_x"] = raw_x
        out["mirror_x"] = 1.0 - raw_x

        if head is not None and 0.01 <= head[1] <= 0.95:
            out["head_vis"] = True
            out["head_y"] = head[1]

        if head is not None:
            head_y = head[1]
            if (wrist_l is not None and wrist_l[1] < head_y - 0.03) or (
                wrist_r is not None and wrist_r[1] < head_y - 0.03
            ):
                out["hand_raised"] = True

        # Individual foot X in mirrored display space (prefer Foot, fallback to Ankle)
        fl = _joint_xy(pixel_joints, _J_FOOT_L, frame_w, frame_h, 0.30) or _joint_xy(
            pixel_joints, _J_ANKLE_L, frame_w, frame_h, 0.30
        )
        fr = _joint_xy(pixel_joints, _J_FOOT_R, frame_w, frame_h, 0.30) or _joint_xy(
            pixel_joints, _J_ANKLE_R, frame_w, frame_h, 0.30
        )
        if fl is not None:
            out["foot_l_mirror_x"] = _clamp(1.0 - fl[0], 0.02, 0.98)
        if fr is not None:
            out["foot_r_mirror_x"] = _clamp(1.0 - fr[0], 0.02, 0.98)

        foot_ys: List[float] = []
        for idx in (_J_ANKLE_L, _J_ANKLE_R, _J_FOOT_L, _J_FOOT_R):
            pt = _joint_xy(pixel_joints, idx, frame_w, frame_h, 0.35)
            if pt is not None and 0.50 <= pt[1] <= 0.98:
                foot_ys.append(pt[1])
        feet_vis = len(foot_ys) >= 2
        out["feet_vis"] = feet_vis

        knee_ys = [
            pt[1]
            for idx in (_J_KNEE_L, _J_KNEE_R)
            for pt in (_joint_xy(pixel_joints, idx, frame_w, frame_h, 0.35),)
            if pt is not None and 0.42 <= pt[1] <= 0.97
        ]
        knees_vis = len(knee_ys) >= 2
        out["knees_vis"] = knees_vis

        hips_vis = (
            hip_l is not None
            and hip_r is not None
            and 0.28 <= hip_l[1] <= 0.96
            and 0.28 <= hip_r[1] <= 0.96
        )
        out["hips_vis"] = hips_vis

        if feet_vis:
            out["framing"] = "full"
            if out["floor_y"] is None and foot_ys:
                out["floor_y"] = _clamp(max(foot_ys), 0.55, 0.99)
        elif knees_vis:
            out["framing"] = "knees"
        elif hips_vis:
            out["framing"] = "upper"
        else:
            out["framing"] = "bust"

        z_m: Optional[float] = None
        if stereo_z_m is not None and math.isfinite(float(stereo_z_m)) and 0.40 <= float(stereo_z_m) <= 5.00:
            z_m = float(stereo_z_m)
        elif kinect_joints and len(kinect_joints) > _J_SPINE_BASE:
            sb = kinect_joints[_J_SPINE_BASE]
            if sb is not None and len(sb) >= 3 and math.isfinite(float(sb[2])) and 0.40 <= float(sb[2]) <= 5.00:
                z_m = float(sb[2])
        if z_m is None and out["sh_w"] is not None:
            half_tan = math.tan(math.radians(self.PS4_HFOV_DEG * 0.5))
            span = self.NOMINAL_SHOULDER_WIDTH_M / float(out["sh_w"])
            z_m = _clamp(span / (2.0 * half_tan), 0.45, 4.20)
        out["z_m"] = z_m
        return out

    def _record_passive_wall(self, wall_z_m: Optional[float], player_z_m: Optional[float]) -> Optional[float]:
        if wall_z_m is not None and math.isfinite(float(wall_z_m)) and 0.90 <= float(wall_z_m) <= 5.80:
            wz = float(wall_z_m)
            if player_z_m is None or wz >= float(player_z_m) + 0.08:
                self._wall_z_samples.append(wz)
                if len(self._wall_z_samples) > 160:
                    del self._wall_z_samples[:40]
        return _median(self._wall_z_samples)

    def _fov_span_at_z(self, z_m: float) -> float:
        return 2.0 * float(z_m) * math.tan(math.radians(self.PS4_HFOV_DEG * 0.5))

    def _z_to_visual_v(self, z_m: Optional[float], ref_z: float) -> float:
        if z_m is None:
            return 0.50
        dz = float(z_m) - float(ref_z)
        return _clamp(0.50 - dz / (2.0 * self.PAINT_HALF_SPAN_Z_M), 0.08, 0.92)

    def _classify_duo_space(self, usable_width_m: float, fov_span_x_m: float) -> Tuple[str, str]:
        if usable_width_m >= 2.10 and fov_span_x_m >= 2.25:
            return "2p_duo", "Cabem duas pessoas dançando"
        if usable_width_m >= 1.45:
            return "1p_comfortable", "Bom para uma pessoa"
        return "1p_compact", "Espaço pequeno, para uma pessoa"

    # ------------------------------------------------------------ STEP 0 CHECK
    def observe_camera_check(
        self,
        *,
        dt: float,
        tracked: bool,
        lighting_luma: float,
        camera_fps: float,
        pixel_joints: Optional[Sequence],
        kinect_joints: Optional[Sequence],
        frame_w: int,
        frame_h: int,
        stereo_z_m: Optional[float] = None,
        floor_y_norm: Optional[float] = None,
        pitch_deg: float = 0.0,
        passive_wall_z_m: Optional[float] = None,
    ) -> CameraCheckInfo:
        dt_c = _clamp(dt, 0.0, 0.25)
        luma = _clamp(lighting_luma, 0.0, 255.0)
        fps_v = _clamp(camera_fps, 0.0, 120.0)
        self._luma_samples.append(luma)
        if len(self._luma_samples) > 180:
            del self._luma_samples[:40]
        if fps_v > 1.0:
            self._fps_samples.append(fps_v)
            if len(self._fps_samples) > 120:
                del self._fps_samples[:30]

        body = self._extract_body(
            tracked=tracked,
            pixel_joints=pixel_joints,
            kinect_joints=kinect_joints,
            frame_w=frame_w,
            frame_h=frame_h,
            stereo_z_m=stereo_z_m,
            floor_y_norm=floor_y_norm,
        )
        is_tracked = bool(body["tracked"])
        z_m = body["z_m"]
        wall_med = self._record_passive_wall(passive_wall_z_m, z_m if isinstance(z_m, float) else None)

        head_vis = bool(body["head_vis"])
        feet_vis = bool(body["feet_vis"])
        head_y = body["head_y"] if isinstance(body["head_y"], float) else None
        framing = str(body["framing"])
        overhead_ok = bool(head_vis and head_y is not None and head_y >= self.HEADROOM_MIN_Y)
        if is_tracked and head_vis:
            self._overhead_ok_flags.append(overhead_ok)
            if len(self._overhead_ok_flags) > 120:
                del self._overhead_ok_flags[:30]

        if is_tracked and ((not head_vis) or (head_y is not None and head_y < 0.11) or pitch_deg < -10.5):
            tilt_guidance = "tilt_up"
        elif is_tracked and ((head_y is not None and head_y > 0.34 and not feet_vis) or pitch_deg > 10.5):
            tilt_guidance = "tilt_down"
        else:
            tilt_guidance = "ok"

        just_triggered = False
        if is_tracked and bool(body["hand_raised"]):
            self._check_hand_raise_s = min(self.HAND_RAISE_HOLD_S, self._check_hand_raise_s + dt_c)
            if self._check_hand_raise_s >= self.HAND_RAISE_HOLD_S and not self._check_hand_triggered:
                self._check_hand_triggered = True
                just_triggered = True
        else:
            self._check_hand_raise_s = max(0.0, self._check_hand_raise_s - dt_c * 1.8)

        lighting_ok = luma >= self.MIN_LUMA_OK
        fps_ok = fps_v <= 0.5 or fps_v >= self.MIN_FPS_OK

        if not is_tracked:
            headline = "Fique na frente da PlayStation 4 Camera para verificar o ângulo."
        elif tilt_guidance == "tilt_up":
            headline = "Incline a câmera um pouco para CIMA para não cortar suas mãos no alto."
        elif tilt_guidance == "tilt_down":
            headline = "Incline a câmera um pouco para BAIXO para enxergar melhor seus pés."
        elif not lighting_ok:
            headline = "Está escuro aqui. Acenda uma luz para eu te ver melhor."
        elif self._check_hand_raise_s > 0.15:
            headline = "Segure o braço levantado para iniciar..."
        else:
            headline = "Tudo certo! Levante o braço ou clique em INICIAR para calibrar."

        return CameraCheckInfo(
            tracked=is_tracked,
            lighting_luma=round(luma, 1),
            lighting_ok=lighting_ok,
            camera_fps=round(fps_v, 1),
            fps_ok=fps_ok,
            head_visible=head_vis,
            feet_visible=feet_vis,
            overhead_ok=overhead_ok,
            body_framing=framing,
            tilt_guidance=tilt_guidance,
            pitch_deg=round(float(pitch_deg), 1),
            distance_m=(round(float(z_m), 2) if isinstance(z_m, float) else None),
            wall_z_m=wall_med,
            floor_y_norm=(round(float(body["floor_y"]), 3) if isinstance(body["floor_y"], float) else None),
            head_y_norm=(round(head_y, 3) if head_y is not None else None),
            hand_raise_progress=round(_clamp(self._check_hand_raise_s / self.HAND_RAISE_HOLD_S, 0.0, 1.0), 3),
            hand_raise_triggered=just_triggered,
            headline=headline,
        )

    # ---------------------------------------------- STEP 1 WALK TO CENTER
    def _classify_center_foot_state(
        self,
        *,
        tracked: bool,
        mx: float,
        foot_l_mx: Optional[float],
        foot_r_mx: Optional[float],
        too_close_hard: bool,
    ) -> str:
        """
        Determines whether the dancer is:
          - 'both_in'        : centered inside the target circle (starts 'Fique aí!' loading)
          - 'one_foot_left'  : stepping into the circle from the left (extending a foot in)
          - 'one_foot_right' : stepping into the circle from the right (extending a foot in)
          - 'outside'        : still away from the center circle
        """
        if not tracked or too_close_hard:
            return "outside"

        dx = mx - 0.50
        body_in_center = abs(dx) <= self.CENTER_TOL_X

        if foot_l_mx is not None and foot_r_mx is not None:
            l_in = abs(foot_l_mx - 0.50) <= self.CENTER_RING_OUTER_X
            r_in = abs(foot_r_mx - 0.50) <= self.CENTER_RING_OUTER_X
            if body_in_center or (l_in and r_in):
                return "both_in"
            if l_in != r_in:
                # Visually match which side the player is stepping from
                return "one_foot_left" if mx <= 0.50 else "one_foot_right"
        else:
            if body_in_center:
                return "both_in"

        # Smooth rim fallback when one foot is approaching or feet are partially cut off
        if abs(dx) <= self.CENTER_BODY_EDGE_X:
            return "one_foot_left" if dx < 0.0 else "one_foot_right"
        return "outside"

    def observe_walk_to_center(
        self,
        *,
        dt: float,
        tracked: bool,
        lighting_luma: float,
        pixel_joints: Optional[Sequence],
        kinect_joints: Optional[Sequence],
        frame_w: int,
        frame_h: int,
        stereo_z_m: Optional[float] = None,
        floor_y_norm: Optional[float] = None,
        pitch_deg: float = 0.0,
        passive_wall_z_m: Optional[float] = None,
    ) -> WalkToCenterInfo:
        dt_c = _clamp(dt, 0.0, 0.25)
        self._luma_samples.append(_clamp(lighting_luma, 0.0, 255.0))
        if len(self._luma_samples) > 180:
            del self._luma_samples[:40]

        body = self._extract_body(
            tracked=tracked,
            pixel_joints=pixel_joints,
            kinect_joints=kinect_joints,
            frame_w=frame_w,
            frame_h=frame_h,
            stereo_z_m=stereo_z_m,
            floor_y_norm=floor_y_norm,
        )
        is_tracked = bool(body["tracked"])
        mx = float(body["mirror_x"])
        raw_x = float(body["raw_x"])
        foot_l_mx = body["foot_l_mirror_x"] if isinstance(body["foot_l_mirror_x"], float) else None
        foot_r_mx = body["foot_r_mirror_x"] if isinstance(body["foot_r_mirror_x"], float) else None
        z_m = body["z_m"] if isinstance(body["z_m"], float) else None
        self._record_passive_wall(passive_wall_z_m, z_m)

        if is_tracked and bool(body["head_vis"]) and isinstance(body["head_y"], float):
            self._overhead_ok_flags.append(body["head_y"] >= self.HEADROOM_MIN_Y)

        z_norm = self._z_to_visual_v(z_m, ref_z=2.05)
        just_hit_corner = False
        just_completed = False

        # --- Subphase A: Generic "Vá para o canto da sala" (default Left; switches to Right if detected right) ---
        if self._wtc_subphase == "go_to_side":
            in_left = is_tracked and mx <= self.CORNER_LEFT_MAX_X
            in_right = is_tracked and mx >= self.CORNER_RIGHT_MIN_X
            in_zone = in_left or in_right

            # Left is the default visual side; switch smoothly to Right if player is detected in Right corner
            if in_right:
                self._wtc_corner_side = "right"
            elif in_left:
                self._wtc_corner_side = "left"

            target_x = 0.18 if self._wtc_corner_side == "left" else 0.82
            if in_zone:
                self._wtc_corner_hold = min(self.CORNER_HOLD_S, self._wtc_corner_hold + dt_c)
                if self._wtc_corner_hold >= self.CORNER_HOLD_S:
                    self._wtc_corner_mirror_x = mx
                    if z_m is not None:
                        self._wtc_corner_x_m = (mx - 0.50) * self._fov_span_at_z(z_m)
                    self._wtc_subphase = "walk_to_center"
                    self._wtc_center_hold = 0.0
                    just_hit_corner = True
            else:
                self._wtc_corner_hold = max(0.0, self._wtc_corner_hold - dt_c * 1.5)

            horiz_dir = "ok" if in_zone else ("left" if self._wtc_corner_side == "left" else "right")
            if not is_tracked:
                title = "Vá para o canto da sala."
                hint = "Fique visível para a PlayStation 4 Camera em um dos cantos laterais."
            elif in_zone:
                title = "Canto detectado!"
                hint = "Segure um instante..."
            else:
                title = "Vá para o canto da sala."
                hint = "Dê alguns passos para o lado, como o boneco."

            return WalkToCenterInfo(
                subphase="go_to_side" if not just_hit_corner else "walk_to_center",
                corner_side=self._wtc_corner_side,
                tracked=is_tracked,
                player_nx_mirror=mx,
                player_z_norm=z_norm,
                distance_m=(round(z_m, 2) if z_m is not None else None),
                target_nx_mirror=target_x,
                target_z_norm=0.50,
                in_zone=in_zone,
                foot_state="outside",
                center_loading=False,
                horiz_dir=horiz_dir,
                depth_dir="ok",
                progress=round(_clamp(self._wtc_corner_hold / self.CORNER_HOLD_S, 0.0, 1.0), 3),
                title=title,
                hint=hint,
                step_badge="PASSO 2 DE 5  •  POSICIONAMENTO INICIAL",
                just_hit_corner=just_hit_corner,
                just_completed=False,
            )

        # --- Subphase B: Walk to Center Circle -> One Foot In -> Center Loading ("Fique aí!") ---
        if self._wtc_subphase == "walk_to_center":
            dx = mx - 0.50
            too_close_hard = z_m is not None and z_m < 0.75
            foot_state = self._classify_center_foot_state(
                tracked=is_tracked,
                mx=mx,
                foot_l_mx=foot_l_mx,
                foot_r_mx=foot_r_mx,
                too_close_hard=too_close_hard,
            )
            in_center = foot_state == "both_in"
            one_foot_in = foot_state in ("one_foot_left", "one_foot_right")

            if dx < -self.CENTER_TOL_X:
                horiz_dir = "right"
            elif dx > self.CENTER_TOL_X:
                horiz_dir = "left"
            else:
                horiz_dir = "ok"

            if z_m is not None and z_m < self.IDEAL_Z_MIN_M:
                depth_dir = "back"
            elif z_m is not None and z_m > self.IDEAL_Z_MAX_M:
                depth_dir = "forward"
            else:
                depth_dir = "ok"

            if in_center:
                self._wtc_center_hold = min(self.CENTER_HOLD_S, self._wtc_center_hold + dt_c)
                self._center_raw_x.append(raw_x)
                if z_m is not None:
                    self._center_z.append(z_m)
                if isinstance(body["sh_w"], float):
                    self._center_sh_w.append(body["sh_w"])
                if isinstance(body["floor_y"], float):
                    self._center_floor_y.append(body["floor_y"])
                self._center_pitch.append(float(pitch_deg))
                self._center_feet_vis.append(bool(body["feet_vis"]))
                self._center_knees_vis.append(bool(body["knees_vis"]))
                self._center_hips_vis.append(bool(body["hips_vis"]))

                if self._wtc_center_hold >= self.CENTER_HOLD_S:
                    self._commit_center_lock()
                    self._wtc_subphase = "locked"
                    just_completed = True
            else:
                self._wtc_center_hold = max(0.0, self._wtc_center_hold - dt_c * 1.4)

            if not is_tracked:
                title = "Agora vá para o centro."
                hint = "Não estou te vendo. Volte para a frente da câmera."
            elif in_center:
                title = "Fique aí!"
                if depth_dir == "back":
                    hint = "Medindo... Se puder, dê meio passo para trás."
                elif depth_dir == "forward":
                    hint = "Medindo... Você está um pouco longe da câmera."
                else:
                    hint = "Estou medindo a distância, o chão e a parede."
            elif one_foot_in:
                title = "Quase lá! Entre no círculo."
                hint = "Coloque o outro pé dentro também."
            else:
                title = "Agora vá para o centro."
                if horiz_dir == "right":
                    hint = "Ande para a direita até entrar no círculo."
                elif horiz_dir == "left":
                    hint = "Ande para a esquerda até entrar no círculo."
                else:
                    hint = "Afaste-se um pouco da câmera e entre no círculo."

            return WalkToCenterInfo(
                subphase="locked" if just_completed else "walk_to_center",
                corner_side=self._wtc_corner_side,
                tracked=is_tracked,
                player_nx_mirror=mx,
                player_z_norm=z_norm,
                distance_m=(round(z_m, 2) if z_m is not None else None),
                target_nx_mirror=0.50,
                target_z_norm=0.50,
                in_zone=in_center,
                foot_state=foot_state,
                center_loading=in_center,
                horiz_dir=horiz_dir,
                depth_dir=depth_dir,
                progress=round(_clamp(self._wtc_center_hold / self.CENTER_HOLD_S, 0.0, 1.0), 3),
                title=title,
                hint=hint,
                step_badge="PASSO 2 DE 5  •  ALINHAMENTO CENTRAL",
                just_hit_corner=False,
                just_completed=just_completed,
            )

        return WalkToCenterInfo(
            subphase="locked",
            corner_side=self._wtc_corner_side,
            tracked=is_tracked,
            player_nx_mirror=mx,
            player_z_norm=z_norm,
            distance_m=(round(z_m, 2) if z_m is not None else None),
            target_nx_mirror=0.50,
            target_z_norm=0.50,
            in_zone=True,
            foot_state="both_in",
            center_loading=False,
            horiz_dir="ok",
            depth_dir="ok",
            progress=1.0,
            title="Centro calibrado!",
            hint="Avançando para pintar seu espaço...",
            step_badge="PASSO 2 DE 5  •  CENTRO TRAVADO",
            just_hit_corner=False,
            just_completed=False,
        )

    def _commit_center_lock(self) -> None:
        bz = _median(self._center_z)
        if bz is not None:
            self.locked_baseline_z_m = _clamp(bz, 0.50, 4.20)
        rx = _median(self._center_raw_x)
        if rx is not None:
            self.locked_center_raw_x = _clamp(rx, 0.25, 0.75)
            self.locked_center_mirror_x = 1.0 - self.locked_center_raw_x

    def skip_walk_to_center_using_current(
        self,
        *,
        raw_x: Optional[float] = None,
        z_m: Optional[float] = None,
        floor_y_norm: Optional[float] = None,
        pitch_deg: Optional[float] = None,
    ) -> None:
        """Manual fallback if the user skips Step 1 directly into Paint the Floor."""
        if raw_x is not None and math.isfinite(float(raw_x)):
            self._center_raw_x.append(_clamp(raw_x, 0.25, 0.75))
        if z_m is not None and math.isfinite(float(z_m)):
            self._center_z.append(_clamp(z_m, 0.50, 4.20))
        if floor_y_norm is not None and math.isfinite(float(floor_y_norm)):
            self._center_floor_y.append(_clamp(floor_y_norm, 0.55, 0.99))
        if pitch_deg is not None and math.isfinite(float(pitch_deg)):
            self._center_pitch.append(_clamp(pitch_deg, -25.0, 25.0))
        self._commit_center_lock()
        self._wtc_subphase = "locked"

    # ---------------------------------------------- STEP 2 PAINT THE FLOOR
    def observe_paint_floor(
        self,
        *,
        dt: float,
        tracked: bool,
        lighting_luma: float,
        pixel_joints: Optional[Sequence],
        kinect_joints: Optional[Sequence],
        frame_w: int,
        frame_h: int,
        stereo_z_m: Optional[float] = None,
        floor_y_norm: Optional[float] = None,
        pitch_deg: float = 0.0,
        passive_wall_z_m: Optional[float] = None,
    ) -> PaintFloorInfo:
        dt_c = _clamp(dt, 0.0, 0.25)
        self._luma_samples.append(_clamp(lighting_luma, 0.0, 255.0))
        if len(self._luma_samples) > 220:
            del self._luma_samples[:40]

        body = self._extract_body(
            tracked=tracked,
            pixel_joints=pixel_joints,
            kinect_joints=kinect_joints,
            frame_w=frame_w,
            frame_h=frame_h,
            stereo_z_m=stereo_z_m,
            floor_y_norm=floor_y_norm,
        )
        is_tracked = bool(body["tracked"])
        mx = float(body["mirror_x"])
        raw_x = float(body["raw_x"])
        z_m = body["z_m"] if isinstance(body["z_m"], float) else None
        self._record_passive_wall(passive_wall_z_m, z_m)

        just_painted_new = False
        just_sticker_appeared = False

        if is_tracked and not self._paint_completed:
            eff_z = z_m if z_m is not None else self.locked_baseline_z_m
            fov_span = self._fov_span_at_z(eff_z)
            x_m = _clamp((mx - self.locked_center_mirror_x) * fov_span, -2.10, 2.10)
            dz_m = _clamp(eff_z - self.locked_baseline_z_m, -1.20, 1.20)

            self._smooth_x_m += 0.35 * (x_m - self._smooth_x_m)
            self._smooth_dz_m += 0.28 * (dz_m - self._smooth_dz_m)

            self._paint_min_x_m = min(self._paint_min_x_m, self._smooth_x_m)
            self._paint_max_x_m = max(self._paint_max_x_m, self._smooth_x_m)
            if self._paint_min_z_m is None or eff_z < self._paint_min_z_m:
                self._paint_min_z_m = eff_z
            if self._paint_max_z_m is None or eff_z > self._paint_max_z_m:
                self._paint_max_z_m = eff_z

            self._paint_xs_m.append(self._smooth_x_m)
            self._paint_zs_m.append(eff_z)
            self._paint_raw_x.append(raw_x)
            if isinstance(body["sh_w"], float):
                self._paint_sh_w.append(body["sh_w"])
            if isinstance(body["floor_y"], float):
                self._paint_floor_y.append(body["floor_y"])
            self._paint_pitch.append(float(pitch_deg))
            self._paint_feet_vis.append(bool(body["feet_vis"]))
            self._paint_knees_vis.append(bool(body["knees_vis"]))
            self._paint_hips_vis.append(bool(body["hips_vis"]))
            if bool(body["head_vis"]) and isinstance(body["head_y"], float):
                self._overhead_ok_flags.append(body["head_y"] >= self.HEADROOM_MIN_Y)

            u = _clamp(0.50 + self._smooth_x_m / (2.0 * self.PAINT_HALF_SPAN_X_M), 0.03, 0.97)
            v = _clamp(0.50 - self._smooth_dz_m / (2.0 * self.PAINT_HALF_SPAN_Z_M), 0.04, 0.96)

            col = int(_clamp(math.floor(u * self.PAINT_COLS), 0, self.PAINT_COLS - 1))
            row = int(_clamp(math.floor(v * self.PAINT_ROWS), 0, self.PAINT_ROWS - 1))

            if self._paint_grid[row][col] < 0.70:
                just_painted_new = True
            self._paint_grid[row][col] = 1.0
            for dc, dr, halo_v in ((-1, 0, 0.42), (1, 0, 0.42), (0, -1, 0.35), (0, 1, 0.35)):
                nc, nr = col + dc, row + dr
                if 0 <= nc < self.PAINT_COLS and 0 <= nr < self.PAINT_ROWS:
                    if self._paint_grid[nr][nc] < halo_v:
                        self._paint_grid[nr][nc] = halo_v

            if not self._paint_trail or math.hypot(u - self._paint_trail[-1][0], v - self._paint_trail[-1][1]) >= 0.015:
                self._paint_trail.append((round(u, 4), round(v, 4)))
                if len(self._paint_trail) > 400:
                    del self._paint_trail[:100]

            # Count up to 10s -> unlock raised-arm "AVANÇAR" sticker (never auto-cuts!)
            self._paint_elapsed += dt_c
            if self._paint_elapsed >= self.paint_duration_s and not self._paint_sticker_announced:
                self._paint_sticker_announced = True
                just_sticker_appeared = True

            # Once the 10s sticker is visible, raising ANY arm anywhere advances to Step 3!
            if self._paint_sticker_announced:
                if bool(body["hand_raised"]):
                    self._paint_hand_raise_s = min(self.HAND_RAISE_HOLD_S, self._paint_hand_raise_s + dt_c)
                    if self._paint_hand_raise_s >= self.HAND_RAISE_HOLD_S:
                        self._paint_completed = True
                else:
                    self._paint_hand_raise_s = max(0.0, self._paint_hand_raise_s - dt_c * 1.8)
        else:
            u = _clamp(0.50 + self._smooth_x_m / (2.0 * self.PAINT_HALF_SPAN_X_M), 0.03, 0.97)
            v = _clamp(0.50 - self._smooth_dz_m / (2.0 * self.PAINT_HALF_SPAN_Z_M), 0.04, 0.96)

        painted_tiles = sum(1 for row_vals in self._paint_grid for val in row_vals if val >= 0.70)
        total_tiles = self.PAINT_COLS * self.PAINT_ROWS
        walked_w = max(0.0, self._paint_max_x_m - self._paint_min_x_m)
        usable_w = min(4.20, walked_w + 0.65)
        painted_depth = (
            max(0.35, (self._paint_max_z_m - self._paint_min_z_m) + 0.35)
            if (self._paint_min_z_m is not None and self._paint_max_z_m is not None)
            else 0.50
        )
        painted_area = round(usable_w * painted_depth, 2)

        fov_span_base = self._fov_span_at_z(self.locked_baseline_z_m)
        duo_verdict, duo_label = self._classify_duo_space(usable_w, fov_span_base)

        rem_s = max(0.0, self.paint_duration_s - self._paint_elapsed)
        sticker_vis = self._paint_sticker_announced
        can_finish = self._paint_elapsed >= 1.5 or painted_tiles >= 3

        if not is_tracked:
            title = "Volte para a câmera para continuar pintando."
            hint = "Ande livremente pela área onde você consegue dançar."
        elif sticker_vis and self._paint_hand_raise_s > 0.12:
            title = "Avançando..."
            hint = "Segure o braço levantado para confirmar!"
        elif sticker_vis:
            title = "Área pronta! Levante o braço."
            hint = "Se quiser, continue pintando mais um pouco."
        else:
            title = "Pinte o seu espaço de dança!"
            hint = "Ande para os lados, para a frente e para trás."

        badge = (
            "PASSO 3 DE 5  •  LEVANTE O BRAÇO PARA AVANÇAR"
            if sticker_vis
            else f"PASSO 3 DE 5  •  PINTAR ESPAÇO ({rem_s:.0f}s)"
        )

        return PaintFloorInfo(
            tracked=is_tracked,
            grid_cols=self.PAINT_COLS,
            grid_rows=self.PAINT_ROWS,
            player_u=round(u, 4),
            player_v=round(v, 4),
            player_x_m=round(self._smooth_x_m, 3),
            player_dz_m=round(self._smooth_dz_m, 3),
            distance_m=(round(z_m, 2) if z_m is not None else round(self.locked_baseline_z_m, 2)),
            painted_tiles=painted_tiles,
            total_tiles=total_tiles,
            walked_width_m=round(walked_w, 2),
            usable_width_m=round(usable_w, 2),
            painted_depth_m=round(painted_depth, 2),
            painted_area_m2=painted_area,
            duo_verdict=duo_verdict,
            duo_label=duo_label,
            elapsed_s=round(self._paint_elapsed, 2),
            duration_s=self.paint_duration_s,
            progress=round(_clamp(self._paint_elapsed / self.paint_duration_s, 0.0, 1.0), 3),
            advance_sticker_visible=sticker_vis,
            advance_hold_progress=round(_clamp(self._paint_hand_raise_s / self.HAND_RAISE_HOLD_S, 0.0, 1.0), 3),
            can_finish=can_finish,
            title=title,
            hint=hint,
            step_badge=badge,
            just_painted_new_tile=just_painted_new,
            just_sticker_appeared=just_sticker_appeared,
            completed=self._paint_completed,
        )

    # ---------------------------------------------- STEP 3 SIDE BOUNDS (L -> R)
    def _side_target_x_m(self, side: str) -> float:
        """Uses the painted floor extreme (clamped to a comfortable reach) as the Left/Right target."""
        if side == "left":
            painted = abs(self._paint_min_x_m)
            dist = _clamp(max(self.SIDE_TARGET_MIN_M, painted * 0.85), self.SIDE_TARGET_MIN_M, self.SIDE_TARGET_MAX_M)
            return -dist
        painted = abs(self._paint_max_x_m)
        dist = _clamp(max(self.SIDE_TARGET_MIN_M, painted * 0.85), self.SIDE_TARGET_MIN_M, self.SIDE_TARGET_MAX_M)
        return dist

    def observe_side_bounds(
        self,
        *,
        dt: float,
        tracked: bool,
        lighting_luma: float,
        pixel_joints: Optional[Sequence],
        kinect_joints: Optional[Sequence],
        frame_w: int,
        frame_h: int,
        stereo_z_m: Optional[float] = None,
        floor_y_norm: Optional[float] = None,
        pitch_deg: float = 0.0,
        passive_wall_z_m: Optional[float] = None,
    ) -> SideBoundsInfo:
        dt_c = _clamp(dt, 0.0, 0.25)
        self._luma_samples.append(_clamp(lighting_luma, 0.0, 255.0))
        if len(self._luma_samples) > 220:
            del self._luma_samples[:40]

        body = self._extract_body(
            tracked=tracked,
            pixel_joints=pixel_joints,
            kinect_joints=kinect_joints,
            frame_w=frame_w,
            frame_h=frame_h,
            stereo_z_m=stereo_z_m,
            floor_y_norm=floor_y_norm,
        )
        is_tracked = bool(body["tracked"])
        mx = float(body["mirror_x"])
        z_m = body["z_m"] if isinstance(body["z_m"], float) else None
        self._record_passive_wall(passive_wall_z_m, z_m)

        eff_z = z_m if z_m is not None else self.locked_baseline_z_m
        fov_span = self._fov_span_at_z(eff_z)
        if is_tracked:
            x_m = _clamp((mx - self.locked_center_mirror_x) * fov_span, -2.10, 2.10)
            dz_m = _clamp(eff_z - self.locked_baseline_z_m, -1.20, 1.20)
            self._smooth_x_m += 0.35 * (x_m - self._smooth_x_m)
            self._smooth_dz_m += 0.25 * (dz_m - self._smooth_dz_m)

        u = _clamp(0.50 + self._smooth_x_m / (2.0 * self.PAINT_HALF_SPAN_X_M), 0.04, 0.96)
        v = _clamp(0.50 - self._smooth_dz_m / (2.0 * self.PAINT_HALF_SPAN_Z_M), 0.06, 0.94)

        if self._side_subphase == "done":
            return SideBoundsInfo(
                subphase="done",
                tracked=is_tracked,
                player_u=round(u, 4),
                player_v=round(v, 4),
                player_x_m=round(self._smooth_x_m, 3),
                target_u=0.50,
                target_x_m=0.0,
                in_target=True,
                wall_stop_active=False,
                progress=1.0,
                confirmed_left_x_m=self._confirmed_left_x_m,
                confirmed_right_x_m=self._confirmed_right_x_m,
                title="Limites laterais confirmados!",
                hint="Já vou mostrar como ficou.",
                step_badge="PASSO 4 DE 5  •  LIMITES CONFIRMADOS",
                just_confirmed_side=False,
                just_completed=False,
            )

        is_left = self._side_subphase == "reach_left"
        tgt_x = self._side_target_x_m("left" if is_left else "right")
        tgt_u = _clamp(0.50 + tgt_x / (2.0 * self.PAINT_HALF_SPAN_X_M), 0.12, 0.88)

        # In-target check (either metric reach OR mirror_x near side edge)
        if is_left:
            in_target = is_tracked and (self._smooth_x_m <= tgt_x + 0.14 or mx <= 0.28)
            moved_right_dir = is_tracked and self._smooth_x_m <= -self.SIDE_WALL_STOP_MIN_M
        else:
            in_target = is_tracked and (self._smooth_x_m >= tgt_x - 0.14 or mx >= 0.72)
            moved_right_dir = is_tracked and self._smooth_x_m >= self.SIDE_WALL_STOP_MIN_M

        speed = (
            abs(self._smooth_x_m - self._side_prev_x_m) / max(0.01, dt_c)
            if (is_tracked and self._side_prev_x_m is not None)
            else 9.9
        )
        if is_tracked:
            self._side_prev_x_m = self._smooth_x_m

        wall_stop_active = False
        just_confirmed_side = False
        just_completed = False

        if in_target:
            self._side_hold_s = min(self.SIDE_HOLD_S, self._side_hold_s + dt_c)
            self._side_wall_stop_s = 0.0
            if is_left:
                self._side_left_samples.append(self._smooth_x_m)
            else:
                self._side_right_samples.append(self._smooth_x_m)
            prog = self._side_hold_s / self.SIDE_HOLD_S
        elif moved_right_dir and speed <= self.SIDE_WALL_STOP_SPEED_MPS:
            # Smart wall-stop auto-accept for compact rooms
            wall_stop_active = True
            self._side_wall_stop_s = min(self.SIDE_WALL_STOP_HOLD_S, self._side_wall_stop_s + dt_c)
            self._side_hold_s = max(0.0, self._side_hold_s - dt_c * 1.2)
            if is_left:
                self._side_left_samples.append(self._smooth_x_m)
            else:
                self._side_right_samples.append(self._smooth_x_m)
            prog = self._side_wall_stop_s / self.SIDE_WALL_STOP_HOLD_S
        else:
            self._side_hold_s = max(0.0, self._side_hold_s - dt_c * 1.5)
            self._side_wall_stop_s = max(0.0, self._side_wall_stop_s - dt_c * 1.8)
            prog = max(
                self._side_hold_s / self.SIDE_HOLD_S,
                self._side_wall_stop_s / self.SIDE_WALL_STOP_HOLD_S,
            )

        if self._side_hold_s >= self.SIDE_HOLD_S or self._side_wall_stop_s >= self.SIDE_WALL_STOP_HOLD_S:
            if is_left:
                med_l = _median(self._side_left_samples)
                self._confirmed_left_x_m = round(med_l if med_l is not None else self._smooth_x_m, 3)
                self._paint_min_x_m = min(self._paint_min_x_m, self._confirmed_left_x_m)
                self._side_subphase = "reach_right"
                self._side_hold_s = 0.0
                self._side_wall_stop_s = 0.0
                just_confirmed_side = True
            else:
                med_r = _median(self._side_right_samples)
                self._confirmed_right_x_m = round(med_r if med_r is not None else self._smooth_x_m, 3)
                self._paint_max_x_m = max(self._paint_max_x_m, self._confirmed_right_x_m)
                self._side_subphase = "done"
                self._side_hold_s = 0.0
                self._side_wall_stop_s = 0.0
                just_confirmed_side = True
                just_completed = True

        side_word = "ESQUERDA" if is_left else "DIREITA"
        if not is_tracked:
            title = f"Vá para a {side_word}."
            hint = "Volte para o campo de visão da câmera."
        elif in_target or wall_stop_active:
            title = "Ótimo! Fique aí."
            hint = (
                "Encontrei a parede. Confirmando..."
                if wall_stop_active
                else "Fique aí só um instante."
            )
        else:
            title = "Vá para a ESQUERDA." if is_left else "Agora vá para a DIREITA."
            hint = (
                "Dê passos para a esquerda até onde consegue dançar com conforto."
                if is_left
                else "Agora ande para a direita até onde consegue dançar com conforto."
            )

        badge = (
            "PASSO 4 DE 5  •  LIMITE ESQUERDO (1/2)"
            if is_left
            else "PASSO 4 DE 5  •  LIMITE DIREITO (2/2)"
        )

        return SideBoundsInfo(
            subphase=self._side_subphase if just_confirmed_side else ("reach_left" if is_left else "reach_right"),
            tracked=is_tracked,
            player_u=round(u, 4),
            player_v=round(v, 4),
            player_x_m=round(self._smooth_x_m, 3),
            target_u=round(tgt_u, 4),
            target_x_m=round(tgt_x, 3),
            in_target=in_target or wall_stop_active,
            wall_stop_active=wall_stop_active,
            progress=round(_clamp(prog, 0.0, 1.0), 3),
            confirmed_left_x_m=self._confirmed_left_x_m,
            confirmed_right_x_m=self._confirmed_right_x_m,
            title=title,
            hint=hint,
            step_badge=badge,
            just_confirmed_side=just_confirmed_side,
            just_completed=just_completed,
        )

    def accept_current_side_bound(self) -> bool:
        """Manual accept for the current side in Step 3. Returns True if both sides are now done."""
        if self._side_subphase == "reach_left":
            self._confirmed_left_x_m = round(self._smooth_x_m, 3)
            self._paint_min_x_m = min(self._paint_min_x_m, self._confirmed_left_x_m)
            self._side_subphase = "reach_right"
            self._side_hold_s = 0.0
            self._side_wall_stop_s = 0.0
            return False
        if self._side_subphase == "reach_right":
            self._confirmed_right_x_m = round(self._smooth_x_m, 3)
            self._paint_max_x_m = max(self._paint_max_x_m, self._confirmed_right_x_m)
            self._side_subphase = "done"
            self._side_hold_s = 0.0
            self._side_wall_stop_s = 0.0
            return True
        return True

    def get_paint_grid_snapshot(self) -> Tuple[Tuple[float, ...], ...]:
        return tuple(tuple(round(v, 3) for v in row) for row in self._paint_grid)

    def get_trail_snapshot(self) -> Tuple[Tuple[float, float], ...]:
        return tuple(self._paint_trail)

    # ------------------------------------------------------------ FINALIZE
    def finalize(self) -> TunerOutcome:
        baseline_z = _median(self._center_z)
        if baseline_z is None:
            baseline_z = _median(self._paint_zs_m) or self.locked_baseline_z_m
        baseline_z = _clamp(baseline_z, 0.35, 4.50)

        # Combine painted bounds and confirmed Left/Right bounds
        min_x_m = self._paint_min_x_m
        max_x_m = self._paint_max_x_m
        if self._confirmed_left_x_m is not None:
            min_x_m = min(min_x_m, self._confirmed_left_x_m)
        if self._confirmed_right_x_m is not None:
            max_x_m = max(max_x_m, self._confirmed_right_x_m)

        center_raw_x = _median(self._center_raw_x)
        if center_raw_x is None:
            center_raw_x = self.locked_center_raw_x
        if self._paint_xs_m or (self._confirmed_left_x_m is not None and self._confirmed_right_x_m is not None):
            fov_span = max(0.5, self._fov_span_at_z(baseline_z))
            mid_x_m = 0.5 * (min_x_m + max_x_m)
            mid_raw_x = self.locked_center_raw_x - (mid_x_m / fov_span)
            center_raw_x = 0.70 * center_raw_x + 0.30 * mid_raw_x
        center_offset = _clamp(center_raw_x - 0.50, -0.20, 0.20)

        span_x = _clamp(self._fov_span_at_z(baseline_z), 0.35, 4.20)

        front_z = _clamp(self._paint_min_z_m, 0.30, 4.50) if self._paint_min_z_m is not None else None
        back_z = _clamp(self._paint_max_z_m, 0.35, 5.00) if self._paint_max_z_m is not None else None
        wall_z = _median(self._wall_z_samples)
        if wall_z is not None:
            wall_z = _clamp(wall_z, 0.50, 6.00)

        feet_flags = self._center_feet_vis + self._paint_feet_vis
        knees_flags = self._center_knees_vis + self._paint_knees_vis
        hips_flags = self._center_hips_vis + self._paint_hips_vis
        feet_vis = ((sum(feet_flags) / len(feet_flags)) >= 0.5) if feet_flags else False
        knees_vis = ((sum(knees_flags) / len(knees_flags)) >= 0.5) if knees_flags else False
        hips_vis = ((sum(hips_flags) / len(hips_flags)) >= 0.5) if hips_flags else False

        if feet_vis:
            body_framing = "full"
        elif knees_vis:
            body_framing = "knees"
        elif hips_vis:
            body_framing = "upper"
        else:
            body_framing = "bust"

        floor_y = _median(self._center_floor_y + self._paint_floor_y) if feet_vis else None
        if floor_y is not None:
            floor_y = _clamp(floor_y, 0.55, 0.99)

        pitch_med = _median(self._center_pitch + self._paint_pitch)
        pitch_deg = _clamp(pitch_med if pitch_med is not None else 0.0, -25.0, 25.0)

        luma_med = _median(self._luma_samples)
        luma_val = float(luma_med) if luma_med is not None else 100.0
        lighting_ok = luma_val >= self.MIN_LUMA_OK

        fps_med = _median(self._fps_samples)
        fps_val = float(fps_med) if fps_med is not None else 0.0

        overhead_ok = (
            ((sum(self._overhead_ok_flags) / len(self._overhead_ok_flags)) >= 0.5)
            if self._overhead_ok_flags
            else True
        )

        walked_w = max(0.0, max_x_m - min_x_m)
        usable_w = min(4.20, walked_w + 0.65)
        painted_depth = (
            max(0.35, (self._paint_max_z_m - self._paint_min_z_m) + 0.35)
            if (self._paint_min_z_m is not None and self._paint_max_z_m is not None)
            else 0.50
        )
        painted_area = round(usable_w * painted_depth, 2)
        duo_verdict, duo_label = self._classify_duo_space(usable_w, span_x)

        if baseline_z < 1.65 or (not feet_vis) or usable_w < 1.45:
            tier = "compact"
            recommend_small = True
        elif baseline_z > 2.00 and usable_w >= 2.10 and span_x >= 2.35:
            tier = "wide"
            recommend_small = False
        else:
            tier = "standard"
            recommend_small = False

        total_samples = len(self._center_raw_x) + len(self._paint_raw_x)

        res = PlaySpaceResult(
            baseline_z_m=round(baseline_z, 3),
            center_x_offset_norm=round(center_offset, 4),
            span_x_m=round(span_x, 3),
            floor_y_norm=(round(floor_y, 4) if floor_y is not None else None),
            pitch_deg=round(pitch_deg, 3),
            lighting_luma=round(luma_val, 1),
            lighting_ok=lighting_ok,
            feet_visible=feet_vis,
            play_space_tier=tier,
            recommend_small_space=recommend_small,
            samples_count=int(total_samples),
            front_z_m=(round(front_z, 3) if front_z is not None else None),
            back_z_m=(round(back_z, 3) if back_z is not None else None),
            empty_room_z_m=(round(wall_z, 3) if wall_z is not None else None),
            body_framing=body_framing,
            calibrated_via_wizard=True,
        )
        report = compute_play_space_score(res)

        return TunerOutcome(
            result=res,
            score_report=report,
            walked_width_m=round(walked_w, 2),
            usable_width_m=round(usable_w, 2),
            painted_depth_m=round(painted_depth, 2),
            painted_area_m2=painted_area,
            confirmed_left_x_m=self._confirmed_left_x_m,
            confirmed_right_x_m=self._confirmed_right_x_m,
            duo_verdict=duo_verdict,
            duo_label=duo_label,
            overhead_ok=overhead_ok,
            camera_fps=round(fps_val, 1),
            wall_z_m=(round(wall_z, 2) if wall_z is not None else None),
            grid_cols=self.PAINT_COLS,
            grid_rows=self.PAINT_ROWS,
            painted_grid=self.get_paint_grid_snapshot(),
            trail_uv=self.get_trail_snapshot(),
            center_u=0.50,
            center_v=0.50,
        )


__all__ = [
    "estimate_background_wall_z",
    "CameraCheckInfo",
    "WalkToCenterInfo",
    "PaintFloorInfo",
    "SideBoundsInfo",
    "TunerOutcome",
    "TunerFlowCalibrator",
]
