"""
Multi-Player Slot State and Player Index Mask Compositor for Legacy PSCam Sensor.

Re-ID, plausibility filtering, duplicate pose suppression (NMS), and multi-player
association live in `sensor/player_reid.py` and are re-exported here for 100%
backwards compatibility.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

from skalitz.logging_bridge import log_throttled
from skalitz.kinematics.landmarks import (
    NOSE,
    LEFT_EAR,
    RIGHT_EAR,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_PINKY,
    RIGHT_PINKY,
    LEFT_INDEX,
    RIGHT_INDEX,
    LEFT_THUMB,
    RIGHT_THUMB,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
    LEFT_FOOT_INDEX,
    RIGHT_FOOT_INDEX,
    avg,
    lerp,
    neck_between,
    SPINE_SHOULDER,
    JOINT_COUNT,
)
from skalitz.kinematics.calibration import resolve_room_calibration_entry
from skalitz.kinematics.energy_scale import LimbEnergyScaler, RootSwayFilter
from skalitz.kinematics.pose_filters import (
    HandAnchorFilter, SkeletonCalibrator,
    CameraSpaceXTracker, CameraSpaceYTracker,
    apply_camera_space_translation, apply_camera_space_y_translation, apply_slot_snap,
)
from skalitz.vision.person_lock import PersonLockController
from skalitz.kinematics.body_cache import SessionBodyCache
from skalitz.kinematics.arm_surgery import WristOpticalFlowTracker, ArmTwoBoneIKSolver
from skalitz.kinematics.skeleton_estimator import UnifiedSkeletonEstimator
from skalitz.kinematics.small_space import SmallSpaceAssist
from skalitz.vision.body_mask import SilhouetteMaskBuilder
from skalitz.vision.stereo_matcher import STEREO_MODE_DISABLED
from skalitz.vision.player_reid import (
    AppearanceSignature,
    _compare_hist_01,
    compute_signature_similarity,
    is_plausible_human_dancer,
    explain_plausibility_rejection,
    _pose_torso_geometry,
    suppress_duplicate_poses,
    extract_detection_features,
    compute_bbox_iou,
    LongTermIdentityProfile,
    MultiPlayerAssociator,
)
from skalitz.kinematics.confidence_hold import JointConfidenceHold
from skalitz.kinematics.durango_body25 import (
    _DURANGO_BONE_PARENTS as _DURANGO_BONE_PARENTS,
    _bone_orientation_quat as _bone_orientation_quat,
    _quat_from_basis as _quat_from_basis,
    HandQuaternionSmoother,
    build_durango_body25 as build_durango_body25,
    to_kinect_v2_proportions,
)


def _neck_pixel(sh_c_px, head_px):
    """Neck pixel on the SpineShoulder->Head segment (same fraction as the 3D Neck)."""
    nx, ny, nconf = neck_between(sh_c_px, head_px)
    return (int(round(nx)), int(round(ny)), float(nconf))


def _refresh_derived_pixels(px, thumb_l_px, thumb_r_px, swapped: bool = False):
    """Rebuilds the derived HUD pixels (Neck, HandTip, Thumb) from the smoothed 25-joint pixel skeleton."""
    if px is None or len(px) < JOINT_COUNT:
        return px
    out = list(px)
    out[2] = _neck_pixel(out[SPINE_SHOULDER], out[3])
    if swapped:
        thumb_l_px, thumb_r_px = thumb_r_px, thumb_l_px
    for wrist_i, hand_i, tip_i, thumb_i, thumb_px in ((6, 7, 21, 22, thumb_l_px), (10, 11, 23, 24, thumb_r_px)):
        wr, hd = out[wrist_i], out[hand_i]
        out[tip_i] = (int(round(hd[0] + 0.6 * (hd[0] - wr[0]))), int(round(hd[1] + 0.6 * (hd[1] - wr[1]))), float(hd[2]))
        out[thumb_i] = (int(thumb_px[0]), int(thumb_px[1]), min(float(hd[2]), float(thumb_px[2])))
    return out


@dataclass
class PlayerFrame:
    """Tracking output for an individual player slot on a single video frame."""
    slot_index: int
    tracked: bool
    coasting: bool = False
    kinect_joints: Optional[List[Tuple[float, float, float, float]]] = None
    body25: Optional[Dict[str, Any]] = None
    pixel_joints: Optional[List[Tuple[int, int, float]]] = None
    pixel_hand_details: Optional[Dict[str, Any]] = None
    body_mask: Optional[np.ndarray] = None
    norm_landmarks: Any = None
    calibration_tier: str = "none"
    is_calibrated: bool = False
    center_z: float = 2.0


@dataclass
class MultiPoseFrame:
    """Unified multi-player tracking result for 1P and 2P modes."""
    players: List[Optional[PlayerFrame]] = field(default_factory=list)
    tracked_mask: int = 0
    player_index_mask: Optional[np.ndarray] = None
    active_count: int = 0
    pending_mask_jobs: Optional[List[Any]] = None

    @property
    def any_tracked(self) -> bool:
        return self.tracked_mask > 0

    @property
    def primary_player(self) -> Optional[PlayerFrame]:
        for p in self.players:
            if p is not None and p.tracked and p.kinect_joints:
                return p
        return None


@dataclass(frozen=True)
class SlotFrameContext:
    """Per-frame inputs that every slot of one camera frame shares (see PlayerSlotState.run_detection)."""
    frame_bgr: np.ndarray
    frame_left: Optional[np.ndarray]
    stereo_engine: Any
    stereo_mode: str
    extract_joints_2d_fn: Callable
    build_body_mask_fn: Callable
    dt_infer: Optional[float]
    w: int
    h: int
    sample_bgr: Optional[np.ndarray] = None
    primary_eye: str = "right"
    infer_ms_ema: Optional[float] = None
    pipeline_latency_ms: Optional[float] = None
    rectified_stereo: Optional[Tuple[np.ndarray, np.ndarray]] = None
    stereo_frame_token: Optional[int] = None
    defer_mask: bool = False
    segmentation_mode: str = "accurate"
    shared_luma_cache: Optional[Dict[str, Optional[np.ndarray]]] = None
    multi_player_mode: bool = False


@dataclass(frozen=True)
class SlotDetection:
    """One detected pose handed to a slot; `other_norm_lm` is the neighbouring pose or a list of them."""
    world_lm: Any
    norm_lm: Any
    seg_mask_obj: Any
    other_norm_lm: Any = None
    is_crowded: bool = False
    enforce_single_person_gate: bool = False
    bypass_entry_confirm: bool = False


class _LandmarkReader:
    """Reads one pose's MediaPipe (world, normalized) landmarks as Kinect-style joints and frame pixels."""

    __slots__ = ("world", "norm", "w", "h")

    def __init__(self, world_lm: Any, norm_lm: Any, w: int, h: int) -> None:
        self.world = world_lm
        self.norm = norm_lm
        self.w = w
        self.h = h

    def joint(self, idx: int) -> Tuple[float, float, float, float]:
        wl = self.world[idx]
        nl = self.norm[idx]
        wx = float(wl.x)
        wy = float(wl.y)
        wz = float(wl.z)
        vis = float(getattr(nl, "visibility", 1.0))
        pres = float(getattr(nl, "presence", 1.0))
        if not (
            math.isfinite(wx)
            and math.isfinite(wy)
            and math.isfinite(wz)
            and math.isfinite(vis)
            and math.isfinite(pres)
        ):
            return (0.0, 0.0, 0.0, 0.0)
        conf = min(1.0, max(0.0, min(vis, pres)))
        return (wx, wy, wz, conf)

    def pixel(self, idx: int) -> Tuple[int, int, float]:
        nl = self.norm[idx]
        nx = float(nl.x)
        ny = float(nl.y)
        vis = float(getattr(nl, "visibility", 1.0))
        pres = float(getattr(nl, "presence", 1.0))
        if not (math.isfinite(nx) and math.isfinite(ny) and math.isfinite(vis) and math.isfinite(pres)):
            return (0, 0, 0.0)
        px = int(nx * self.w)
        py = int(ny * self.h)
        conf = min(1.0, max(0.0, min(vis, pres)))
        return (px, py, conf)

    def palm_joint(self, idx_index: int, idx_pinky: int, idx_thumb: Optional[int] = None) -> Tuple[float, float, float, float]:
        """Synthesizes Kinect-aligned palm center from INDEX + PINKY + THUMB landmarks."""
        world_lm, norm_lm = self.world, self.norm
        j_idx = self.joint(idx_index)
        pts = []
        if j_idx[3] >= 0.25:
            pts.append((j_idx, 0.42 * j_idx[3]))
        if idx_pinky < len(world_lm) and idx_pinky < len(norm_lm):
            j_pnk = self.joint(idx_pinky)
            if j_pnk[3] >= 0.25:
                pts.append((j_pnk, 0.36 * j_pnk[3]))
        if idx_thumb is not None and idx_thumb < len(world_lm) and idx_thumb < len(norm_lm):
            j_thm = self.joint(idx_thumb)
            if j_thm[3] >= 0.28:
                pts.append((j_thm, 0.22 * j_thm[3]))
        if pts:
            w_sum = sum(w_p for _, w_p in pts)
            if w_sum > 1e-6:
                px = sum(p[0] * w_p for p, w_p in pts) / w_sum
                py = sum(p[1] * w_p for p, w_p in pts) / w_sum
                pz = sum(p[2] * w_p for p, w_p in pts) / w_sum
                pconf = max(p[3] for p, _ in pts)
                return (px, py, pz, pconf)
        if idx_pinky < len(world_lm) and idx_pinky < len(norm_lm):
            j_pnk = self.joint(idx_pinky)
            if j_pnk[3] > j_idx[3]:
                return j_pnk
        return j_idx

    def palm_pixel(self, idx_index: int, idx_pinky: int) -> Tuple[int, int, float]:
        p_idx = self.pixel(idx_index)
        if idx_pinky < len(self.norm):
            p_pnk = self.pixel(idx_pinky)
            if p_idx[2] >= 0.25 and p_pnk[2] >= 0.25:
                w_sum = p_idx[2] + p_pnk[2]
                wi = p_idx[2] / w_sum
                wp = p_pnk[2] / w_sum
                return (
                    int(round(p_idx[0] * wi + p_pnk[0] * wp)),
                    int(round(p_idx[1] * wi + p_pnk[1] * wp)),
                    max(p_idx[2], p_pnk[2]),
                )
            if p_pnk[2] > p_idx[2]:
                return p_pnk
        return p_idx


@dataclass
class _RawSkeleton:
    """The raw 25-joint skeleton of one detection, with the visibility facts later stages need."""
    raw_kinect: List[Tuple[float, float, float, float]]
    hips_visible: bool
    left_leg_visible: bool
    right_leg_visible: bool
    legs_visible: bool
    raw_ank_l: Tuple[float, float, float, float]
    raw_ank_r: Tuple[float, float, float, float]
    raw_knee_l: Tuple[float, float, float, float]
    raw_knee_r: Tuple[float, float, float, float]


class PlayerSlotState:
    """
    Independent per-player tracking pipeline state (Slot 0 = Player 1, Slot 1 = Player 2).
    Owns its own HandAnchorFilter, UnifiedSkeletonEstimator, SkeletonCalibrator, CameraSpaceXTracker,
    PersonLockController, temporal segmentation EMA, and LongTermIdentityProfile.
    """
    MASK_INTERNAL_W = 320
    IDENTITY_HOLD_S = 6.0  # a dancer gone for longer leaves an empty room (their colours stay remembered)
    MASK_INTERNAL_H = 240
    # Torso joints (room Z + forward/back lean), Elbows/Wrists (arm-thrust Z fusion) & Ankles (Stereo Auto-Pitch)
    _STEREO_TORSO_JOINTS = (0, 1, SPINE_SHOULDER, 3, 4, 5, 6, 8, 9, 10, 12, 14, 16, 18)

    @staticmethod
    def _resolve_velocity_lead_ms(cfg: Optional[Dict[str, Any]]) -> float:
        """
        Enables conservative 14 ms feedforward velocity-lead ONLY for PlayStation 4 Camera @ >= 50 FPS,
        where true 60 FPS hardware pacing cuts derivative noise in half (0 ms on 30 FPS webcams/phones).
        """
        if not cfg:
            return 0.0
        if str(cfg.get("camera_mode", "")).strip().lower() != "pscam":
            return 0.0
        preset = str(cfg.get("pscam_preset", "1280x800 @ 60 FPS"))
        fps = 60
        try:
            if "@" in preset:
                fps_tok = preset.split("@", 1)[1].strip().split()[0]
                fps = int(round(float(fps_tok)))
            elif "_target_fps" in cfg:
                fps = int(round(float(cfg["_target_fps"])))
        except Exception:
            fps = 60
        if fps < 50:
            return 0.0
        return max(0.0, min(25.0, float(cfg.get("ps4_velocity_lead_ms", 14.0))))

    def __init__(
        self,
        slot_index: int,
        smoothing_alpha: float = 0.75,
        target_height_m: float = 1.75,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        self.slot_index = int(slot_index)
        self.cfg = dict(cfg) if cfg else {}
        self.hand_filter = HandAnchorFilter(hand_length=0.12)
        self.smoother = UnifiedSkeletonEstimator(
            base_alpha=smoothing_alpha,
            latency_lead_ms=self._resolve_velocity_lead_ms(self.cfg),
        )
        # `energy_scale` < 1 shrinks how far the limbs swing around their average (see energy_scale.py)
        self.energy_scaler = LimbEnergyScaler()
        self.root_sway = RootSwayFilter()
        # Time this slot spends after the latency measurement, and spacing of its poses (EMA, ms)
        self._own_latency_ms: float = 0.0
        self._pose_interval_ms: Optional[float] = None
        self.calibrator = SkeletonCalibrator(target_height_m=target_height_m, cfg=self.cfg)
        self.calibrator.uncertainty_fusion = True
        self.body_cache = SessionBodyCache()
        rentry = resolve_room_calibration_entry(self.cfg, require_wizard=False)
        if isinstance(rentry, dict) and "floor_y_norm" in rentry:
            self.body_cache.seed_floor_y(rentry["floor_y_norm"])
        self.wrist_flow = WristOpticalFlowTracker()
        self.arm_ik = ArmTwoBoneIKSolver()
        self.hand_quat_smoother = HandQuaternionSmoother()
        self.conf_hold = JointConfidenceHold()
        # {joint: network confidence} of the leg joints _resolve_leg invented in this frame
        self._guessed_legs: Dict[int, float] = {}
        self._absent_s = 0.0  # since the coasting ended with nobody found
        self.camera_x_tracker = CameraSpaceXTracker(cfg=self.cfg)
        self.camera_y_tracker = CameraSpaceYTracker(cfg=self.cfg)
        self.person_lock = PersonLockController(cfg=self.cfg)
        self.identity_profile = LongTermIdentityProfile(slot_index=self.slot_index)
        self.mask_builder = SilhouetteMaskBuilder()
        self._mask_lock = threading.Lock()
        self.last_norm_landmarks: Any = None
        self.last_world_landmarks: Any = None   # of the same pose (read by the game admission)
        self._warned_stereo_err: bool = False
        # Empty-room entry confirmation gate (prevents spinning fans/bedsheets from latching on 1-2 noisy frames)
        self._entry_confirm_streak: int = 0
        self._entry_prev_anchor: Optional[Tuple[float, float, float]] = None
        # Continuous hip/knee-relative leg coasting (prevents 1-frame snaps into hips/knees when feet leave view)
        self._last_leg_offsets: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = {}
        # Load-aware stereo triangulation cadence state (15 Hz under CPU load > 26 ms)
        self._stereo_tick: int = 0
        self._cached_stereo_bg_mask: Optional[np.ndarray] = None
        # Deferred mask build inputs when pose-first IPC publishing is active
        self._deferred_mask_args: Optional[tuple] = None
        # Seconds since the filters last saw a real detection / since the coasting state last advanced
        self._dt_since_detection: float = 0.0
        self._dt_since_advance: float = 0.0
        self.small_space = SmallSpaceAssist()

    def elapsed_dt(self, dt: Optional[float]) -> Optional[float]:
        """Time since this slot's last real detection, given the current tick's `dt`."""
        return self._add_dt(dt, self._dt_since_detection)

    @staticmethod
    def _add_dt(dt: Optional[float], pending: float) -> Optional[float]:
        return (float(dt or 0.0) + pending) if pending > 0.0 else dt

    def _latency_until_read_ms(self, pipeline_ms: Optional[float], dt: Optional[float]) -> Optional[float]:
        """Age the pose will have when the game reads it: pipeline + this slot's work + mean wait for the read."""
        if dt is not None and 0.004 <= dt <= 0.10:
            ms = float(dt) * 1000.0
            prev = self._pose_interval_ms
            self._pose_interval_ms = ms if prev is None else 0.9 * prev + 0.1 * ms
        if pipeline_ms is None:
            return None
        return float(pipeline_ms) + self._own_latency_ms + 0.5 * min(33.4, self._pose_interval_ms or 0.0)

    def _estimated_end_to_end_latency_ms(self, pipeline_ms: Optional[float], dt: Optional[float]) -> Optional[float]:
        """
        Estimated physical end-to-end age (ms) when the game reads shared memory:
        shutter exposure midpoint-to-readout (~0.5 frame) + software pipeline-to-read latency.
        """
        sw_lat = self._latency_until_read_ms(pipeline_ms, dt)
        if sw_lat is None:
            return None
        exposure_ms = 0.5 * min(33.4, self._pose_interval_ms or 0.0)
        return sw_lat + exposure_ms

    @property
    def is_currently_tracked(self) -> bool:
        """True when this slot currently holds an active/coasting confirmed human dancer."""
        return (
            self.person_lock.coasting.last_joints_3d is not None
            or (self.person_lock.identity.is_locked and self._absent_s < self.IDENTITY_HOLD_S)
            or self.last_norm_landmarks is not None
        )

    def reset(self, reset_identity: bool = True) -> None:
        self.calibrator.reset()
        self.small_space.reset()
        self.body_cache.reset()
        self.wrist_flow.reset()
        self.arm_ik.reset()
        self.hand_quat_smoother.reset()
        self.conf_hold.reset()
        self.smoother.reset()
        self.energy_scaler.reset()
        self.root_sway.reset()
        self.camera_x_tracker.reset()
        self.camera_y_tracker.reset()
        self.person_lock.reset()
        with self._mask_lock:
            self.mask_builder.reset()
        self.last_norm_landmarks = self.last_world_landmarks = None
        self._entry_confirm_streak = 0
        self._entry_prev_anchor = None
        self._last_leg_offsets.clear()
        self._stereo_tick = 0
        self._cached_stereo_bg_mask = None
        self._deferred_mask_args = None
        self._dt_since_detection = 0.0
        self._dt_since_advance = 0.0
        self._absent_s = 0.0
        if reset_identity:
            self.identity_profile.reset()

    def reset_transient(self) -> None:
        """Resets kinematic filters after dropout expiration while preserving long-term identity memory."""
        self.small_space.reset()
        self.wrist_flow.reset()
        self.arm_ik.reset()
        self.hand_quat_smoother.reset()
        self.conf_hold.reset()
        self.smoother.reset(preserve_reacquire=True)
        self.camera_x_tracker.reset()
        self.root_sway.reset()
        self.camera_y_tracker.reset(preserve_baseline=True)
        self.person_lock.reset(preserve_identity=True)
        with self._mask_lock:
            self.mask_builder.reset()
        self.last_norm_landmarks = self.last_world_landmarks = None
        self._entry_confirm_streak = 0
        self._entry_prev_anchor = None
        self._last_leg_offsets.clear()
        self._stereo_tick = 0
        self._cached_stereo_bg_mask = None
        self._deferred_mask_args = None
        self._dt_since_detection = 0.0
        self._dt_since_advance = 0.0
        self.body_cache.note_absence()
        self.identity_profile.mark_missing()

    def update_config(
        self,
        smoothing_alpha: Optional[float] = None,
        target_height_m: Optional[float] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        if cfg is not None:
            self.cfg.update(cfg)
            self.calibrator.cfg = self.cfg
            self.camera_x_tracker.cfg = self.cfg
            self.camera_y_tracker.cfg = self.cfg
            self.person_lock.update_config(self.cfg)
            self.smoother.latency_lead_sec = max(
                0.0, min(0.030, self._resolve_velocity_lead_ms(self.cfg) / 1000.0)
            )
        if smoothing_alpha is not None:
            self.smoother.update_base_alpha(smoothing_alpha)
        if target_height_m is not None:
            self.calibrator.target_height_m = float(target_height_m)
            self.calibrator.reset()

    def handle_missing(
        self,
        dt: Optional[float],
        frame_w: int,
        frame_h: int,
        is_crowded: bool = False,
        is_two_player: bool = False,
        is_staggered_hold: bool = False,
    ) -> Optional[PlayerFrame]:
        """
        Attempts inertial coasting during transient dropouts.
        During 2-player close overlap occlusions (`is_crowded=True`), extends coasting up to
        650 ms with stronger velocity damping (0.65) so a brief arm crossover never blinks a dancer out.
        In 2-player non-crowded misses (`is_two_player=True`), bridges up to 450 ms (damping 0.70)
        to cover MediaPipe multi-pose re-detection latency without alternating player dropouts.
        When `is_staggered_hold=True` (3P/4P Checkerboard 2+2 alternating tick), projects the
        skeleton smoothly by 1 frame (~16 ms) without consuming coasting budget or marking the
        player as lost.
        """
        tick_dt = float(dt or 0.0)
        dt = self._add_dt(dt, self._dt_since_advance)
        self._dt_since_detection += tick_dt
        self._dt_since_advance = (self._dt_since_advance + tick_dt) if is_staggered_hold else 0.0
        with self._mask_lock:
            if is_staggered_hold:
                is_coasting, c_3d, c_2d, c_mask = self.person_lock.coasting.peek(
                    dt=dt,
                    frame_w=frame_w,
                    frame_h=frame_h,
                    max_ms_override=650.0,
                    damping_override=0.82,
                )
            elif is_crowded:
                is_coasting, c_3d, c_2d, c_mask = self.person_lock.coast(
                    dt=dt,
                    frame_w=frame_w,
                    frame_h=frame_h,
                    max_ms_override=650.0,
                    damping_override=0.65,
                )
            elif is_two_player:
                is_coasting, c_3d, c_2d, c_mask = self.person_lock.coast(
                    dt=dt,
                    frame_w=frame_w,
                    frame_h=frame_h,
                    max_ms_override=450.0,
                    damping_override=0.70,
                )
            else:
                is_coasting, c_3d, c_2d, c_mask = self.person_lock.coast(
                    dt=dt, frame_w=frame_w, frame_h=frame_h
                )
        if is_coasting and c_3d and c_2d:
            cz = float(c_3d[0][2]) if len(c_3d) > 0 else 2.0
            cal_scale = float(self.calibrator.scale) if self.calibrator.is_calibrated else 1.0
            cal_dg = float(self.cfg.get("depth_gain", 0.78))
            c_3d, c_2d = self._published_pose(c_3d, c_2d)
            coasting_body25 = build_durango_body25(
                c_3d,
                world_lm=None,
                norm_lm=self.last_norm_landmarks,
                scale=cal_scale,
                depth_gain=cal_dg,
            )
            self._hold_published_confidence(coasting_body25, dt, None, is_staggered_hold)
            return PlayerFrame(
                slot_index=self.slot_index,
                tracked=True,
                coasting=(not is_staggered_hold),
                kinect_joints=coasting_body25["joints"] if coasting_body25 else c_3d,
                body25=coasting_body25,
                pixel_joints=c_2d,
                body_mask=c_mask,
                norm_landmarks=self.last_norm_landmarks,
                calibration_tier=self.calibrator.calibration_tier,
                is_calibrated=self.calibrator.is_calibrated,
                center_z=cz,
            )
        if is_staggered_hold:
            return None
        self._absent_s += tick_dt
        self.reset_transient()
        return None

    def process_detection(
        self,
        world_lm: Any,
        norm_lm: Any,
        seg_mask_obj: Any,
        frame_bgr: np.ndarray,
        frame_left: Optional[np.ndarray],
        stereo_engine: Any,
        stereo_mode: str,
        extract_joints_2d_fn: Callable,
        build_body_mask_fn: Callable,
        dt_infer: Optional[float],
        w: int,
        h: int,
        enforce_single_person_gate: bool = False,
        bypass_entry_confirm: bool = False,
        sample_bgr: Optional[np.ndarray] = None,
        primary_eye: str = "right",
        other_norm_lm: Any = None,
        other_norm_lms: Optional[List[Any]] = None,
        is_crowded: bool = False,
        infer_ms_ema: Optional[float] = None,
        pipeline_latency_ms: Optional[float] = None,
        rectified_stereo: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        stereo_frame_token: Optional[int] = None,
        defer_mask: bool = False,
        segmentation_mode: str = "accurate",
        shared_luma_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
        multi_player_mode: bool = False,
    ) -> Optional[PlayerFrame]:
        """Runs the full 25-joint Kinect v2 kinematic, calibration, smoothing, and mask pipeline for this slot."""
        if other_norm_lms is not None:
            other_norm_lm = other_norm_lms
        det = SlotDetection(
            world_lm=world_lm,
            norm_lm=norm_lm,
            seg_mask_obj=seg_mask_obj,
            other_norm_lm=other_norm_lm,
            is_crowded=is_crowded,
            enforce_single_person_gate=enforce_single_person_gate,
            bypass_entry_confirm=bypass_entry_confirm,
        )
        ctx = SlotFrameContext(
            frame_bgr=frame_bgr,
            frame_left=frame_left,
            stereo_engine=stereo_engine,
            stereo_mode=stereo_mode,
            extract_joints_2d_fn=extract_joints_2d_fn,
            build_body_mask_fn=build_body_mask_fn,
            dt_infer=dt_infer,
            w=w,
            h=h,
            sample_bgr=sample_bgr,
            primary_eye=primary_eye,
            infer_ms_ema=infer_ms_ema,
            pipeline_latency_ms=pipeline_latency_ms,
            rectified_stereo=rectified_stereo,
            stereo_frame_token=stereo_frame_token,
            defer_mask=defer_mask,
            segmentation_mode=segmentation_mode,
            shared_luma_cache=shared_luma_cache,
            multi_player_mode=multi_player_mode,
        )
        return self.run_detection(det, ctx)

    def run_detection(self, det: SlotDetection, ctx: SlotFrameContext) -> Optional[PlayerFrame]:
        """
        The per-frame pipeline of one slot, in order: entry gate, dt bookkeeping, Small Space completion, raw
        25-joint skeleton, hand anchor + calibration, stereo, Kinect-space transform, body cache, wrist flow,
        skeleton fit, energy scale, room placement, pixel skeleton, silhouette (now or deferred), coasting record
        and the body25 / PlayerFrame assembly.
        """
        if det.enforce_single_person_gate:
            proceed, early = self._gate_candidate(det, ctx)
            if not proceed:
                return early

        self.last_norm_landmarks = det.norm_lm
        self.last_world_landmarks = det.world_lm
        self._absent_s = 0.0
        t_slot_start = time.perf_counter()
        dt_infer, dt_advance = self._consume_pending_dt(ctx.dt_infer)
        w, h = ctx.w, ctx.h

        # The silhouette shows only what the camera sees, never the completed limbs
        seen_norm_lm = det.norm_lm
        world_lm, norm_lm, small_space = self._complete_small_space(det.world_lm, det.norm_lm, w, h, dt_infer)
        rd = _LandmarkReader(world_lm, norm_lm, w, h)

        raw = self._build_raw_skeleton(rd, dt_infer)
        anchored = self._anchor_and_calibrate(raw, norm_lm, small_space)
        stereo_depths, stereo_bg_mask = self._triangulate_stereo(ctx, norm_lm)
        kinect_space, depth_gain = self._to_kinect_space(
            anchored, stereo_depths, ctx.stereo_engine, norm_lm, w, h, dt_infer, small_space
        )
        flow_src = ctx.sample_bgr if ctx.sample_bgr is not None else ctx.frame_bgr
        self._observe_body_cache(kinect_space, norm_lm, flow_src, dt_infer)
        kinect_space = self._refine_wrists(kinect_space, norm_lm, flow_src, ctx.shared_luma_cache)
        smoothed_kinect = self._smooth_skeleton(kinect_space, stereo_depths, ctx.pipeline_latency_ms, dt_infer)
        smoothed_kinect = self._apply_energy_filters(smoothed_kinect, dt_infer)
        snapped = self._place_in_room(smoothed_kinect, norm_lm, w, h, dt_infer)
        pixel_joints = self._build_pixel_skeleton(rd, raw, w, h, dt_infer)
        body_mask = self._build_or_defer_mask(det, ctx, seen_norm_lm, stereo_bg_mask)

        snapped, pixel_joints, body_mask = self.person_lock.record_valid_frame(
            snapped, pixel_joints, body_mask, norm_landmarks=norm_lm, dt=dt_advance
        )

        own_ms = min(20.0, (time.perf_counter() - t_slot_start) * 1000.0)
        self._own_latency_ms = 0.9 * self._own_latency_ms + 0.1 * own_ms

        frame = self._finish_frame(snapped, pixel_joints, body_mask, rd, world_lm, norm_lm, depth_gain, dt_infer)
        self._hold_published_confidence(frame.body25, dt_advance, seen_norm_lm)
        if frame.body25:
            frame.kinect_joints = frame.body25["joints"]
        return frame

    # ------------------------------------------------------------------ entry gate and dt bookkeeping

    def _entry_confirmed(self, norm_lm: Any, bypass: bool) -> bool:
        """
        Empty-room temporal entry confirmation: require `entry_confirm_frames` (default 4, ~120ms)
        of spatially coherent human detections before acquiring from untracked state.
        Stops spinning fans & wrinkled bedsheets from flashing a skeleton before the dancer walks in.
        """
        req_frames = 1 if bypass else max(1, int(self.cfg.get("entry_confirm_frames", 4)))
        if bypass:
            self._entry_confirm_streak = 0
            self._entry_prev_anchor = None
        if self.is_currently_tracked or req_frames <= 1:
            return True
        sh_l_n = norm_lm[LEFT_SHOULDER]
        sh_r_n = norm_lm[RIGHT_SHOULDER]
        sh_cx = 0.5 * (float(sh_l_n.x) + float(sh_r_n.x))
        sh_cy = 0.5 * (float(sh_l_n.y) + float(sh_r_n.y))
        sh_wn = max(0.01, math.hypot(float(sh_r_n.x) - float(sh_l_n.x), float(sh_r_n.y) - float(sh_l_n.y)))
        if self._entry_prev_anchor is not None:
            px, py, pw = self._entry_prev_anchor
            step = math.hypot(sh_cx - px, sh_cy - py)
            w_ratio = sh_wn / max(1e-3, pw)
            if step <= 0.12 and 0.55 <= w_ratio <= 1.80:
                self._entry_confirm_streak += 1
            else:
                # Chaotic jumping hallucination (e.g. spinning fan blades) -> reset confirmation
                self._entry_confirm_streak = 1
        else:
            self._entry_confirm_streak = 1
        self._entry_prev_anchor = (sh_cx, sh_cy, sh_wn)
        if self._entry_confirm_streak < req_frames:
            return False
        self._entry_confirm_streak = 0
        self._entry_prev_anchor = None
        return True

    def _gate_candidate(self, det: SlotDetection, ctx: SlotFrameContext) -> Tuple[bool, Optional[PlayerFrame]]:
        """(True, None): track this pose. (False, frame): skip it and return `frame` (None while confirming)."""
        if not self._entry_confirmed(det.norm_lm, det.bypass_entry_confirm):
            return False, None
        gate_img = ctx.sample_bgr if ctx.sample_bgr is not None else ctx.frame_bgr
        lock = getattr(self.person_lock, "identity", None)
        rejected = lock.rejected_streak if lock is not None else 0
        if not self.person_lock.validate_candidate(gate_img, det.norm_lm, dt=ctx.dt_infer):
            return False, self.handle_missing(dt=ctx.dt_infer, frame_w=ctx.w, frame_h=ctx.h)
        if lock is not None and rejected and lock.rejected_streak == 0 and lock.stable_frames == 1:
            self.body_cache.note_absence()    # the lock gave up on the known dancer: this may be another one
        return True, None

    def _consume_pending_dt(self, dt_infer: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
        """
        (dt since the last detection, dt since the coasting state last advanced). The filters were not updated
        on missed/held ticks: feeding them a single-frame dt would overestimate speed and make the spike guards
        reject a genuine fast swing.
        """
        dt_advance = self._add_dt(dt_infer, self._dt_since_advance)
        dt_eff = self.elapsed_dt(dt_infer)
        self._dt_since_detection = 0.0
        self._dt_since_advance = 0.0
        return dt_eff, dt_advance

    def _complete_small_space(
        self, world_lm: Any, norm_lm: Any, w: int, h: int, dt_infer: Optional[float]
    ) -> Tuple[Any, Any, bool]:
        """0. Small Space Assist: complete the limbs that the image border cuts off."""
        small_space = bool(self.cfg.get("small_space_assist_enabled", False))
        if small_space:
            world_lm, norm_lm = self.small_space.complete(
                world_lm, norm_lm, aspect=(float(w) / float(h)) if h > 0 else 4.0 / 3.0, dt=dt_infer,
                body_cache=self.body_cache,
                scale=self.calibrator.scale if self.calibrator.is_calibrated else 1.0,
                drop_m=-self.camera_y_tracker.offset,
            )
        return world_lm, norm_lm, small_space

    # ------------------------------------------------------------------ raw 25-joint skeleton

    _SYN_LEG_CONF = 0.35

    def _build_raw_skeleton(self, rd: _LandmarkReader, dt_infer: Optional[float]) -> _RawSkeleton:
        """1. Build the raw 25-joint Kinect v2 skeleton in world coordinates with Partial-Body Synthesis."""
        sh_l = rd.joint(LEFT_SHOULDER)
        sh_r = rd.joint(RIGHT_SHOULDER)
        sh_c = avg(sh_l, sh_r)
        sh_w = math.sqrt((sh_r[0] - sh_l[0]) ** 2 + (sh_r[1] - sh_l[1]) ** 2 + (sh_r[2] - sh_l[2]) ** 2)
        sh_w = max(0.28, min(0.65, sh_w))

        ear_center = avg(rd.joint(LEFT_EAR), rd.joint(RIGHT_EAR))
        nose = rd.joint(NOSE)
        head = avg(ear_center, nose)

        raw_hip_l = rd.joint(LEFT_HIP)
        raw_hip_r = rd.joint(RIGHT_HIP)
        hips_visible = (raw_hip_l[3] >= 0.25 and raw_hip_r[3] >= 0.25)
        torso_len = max(0.38, sh_w * 1.35)

        if hips_visible:
            hip_l = raw_hip_l
            hip_r = raw_hip_r
            hip_center = avg(hip_l, hip_r)
        else:
            hip_l, hip_r, hip_center = self._synthesize_hips(sh_l, sh_r, sh_c, sh_w, torso_len)

        spine = lerp(hip_center, sh_c, 0.52)

        raw_ank_l = rd.joint(LEFT_ANKLE)
        raw_ank_r = rd.joint(RIGHT_ANKLE)
        raw_knee_l = rd.joint(LEFT_KNEE)
        raw_knee_r = rd.joint(RIGHT_KNEE)
        # In full-body standing mode, accept fast kicking/cha-cha ankles down to 0.16 conf
        # before falling back to knee-relative coasting (prevents raised feet teleporting to floor).
        ank_thresh = 0.16 if (self.calibrator.is_calibrated and self.calibrator.calibration_tier == "full_body") else 0.25
        left_leg_visible = raw_ank_l[3] >= ank_thresh
        right_leg_visible = raw_ank_r[3] >= ank_thresh
        legs_visible = left_leg_visible and right_leg_visible

        thigh_len, calf_len = self.body_cache.get_leg_lengths(
            torso_len, scale=self.calibrator.scale if self.calibrator.is_calibrated else 1.0
        )

        leg_decay_dt = float(dt_infer) if (dt_infer is not None and dt_infer > 0.0) else (1.0 / 30.0)
        leg_decay_alpha = 1.0 - math.exp(-min(0.15, max(0.004, leg_decay_dt)) / 0.25)

        knee_l, ank_l, foot_l = self._resolve_leg(
            "left", left_leg_visible, hip_l, raw_knee_l, raw_ank_l, LEFT_FOOT_INDEX, rd, thigh_len, calf_len,
            leg_decay_alpha,
        )
        knee_r, ank_r, foot_r = self._resolve_leg(
            "right", right_leg_visible, hip_r, raw_knee_r, raw_ank_r, RIGHT_FOOT_INDEX, rd, thigh_len, calf_len,
            leg_decay_alpha,
        )

        self._guessed_legs = {}
        for idx, used, seen in (
            (13, knee_l, raw_knee_l), (14, ank_l, raw_ank_l), (17, knee_r, raw_knee_r), (18, ank_r, raw_ank_r),
        ):
            if used is not seen:
                self._guessed_legs[idx] = seen[3]
        for idx, visible, foot_mp_idx in (
            (15, left_leg_visible, LEFT_FOOT_INDEX), (19, right_leg_visible, RIGHT_FOOT_INDEX),
        ):
            if not visible:
                self._guessed_legs[idx] = rd.joint(foot_mp_idx)[3]

        wrist_l = rd.joint(LEFT_WRIST)
        wrist_r = rd.joint(RIGHT_WRIST)
        hand_l = rd.palm_joint(LEFT_INDEX, LEFT_PINKY, LEFT_THUMB)
        hand_r = rd.palm_joint(RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB)
        # Kinect v2 JointType order. Neck (2), HandTip (21/23) and Thumb (22/24) are derived joints: these raw
        # estimates ride along and are rebuilt from their parents on the final skeleton (refresh_derived_joints).
        raw_kinect = [
            hip_center,
            spine,
            neck_between(sh_c, head),
            head,
            sh_l,
            rd.joint(LEFT_ELBOW),
            wrist_l,
            hand_l,
            sh_r,
            rd.joint(RIGHT_ELBOW),
            wrist_r,
            hand_r,
            hip_l,
            knee_l,
            ank_l,
            foot_l,
            hip_r,
            knee_r,
            ank_r,
            foot_r,
            sh_c,
            lerp(wrist_l, hand_l, 1.6),
            rd.joint(LEFT_THUMB),
            lerp(wrist_r, hand_r, 1.6),
            rd.joint(RIGHT_THUMB),
        ]
        return _RawSkeleton(
            raw_kinect=raw_kinect,
            hips_visible=hips_visible,
            left_leg_visible=left_leg_visible,
            right_leg_visible=right_leg_visible,
            legs_visible=legs_visible,
            raw_ank_l=raw_ank_l,
            raw_ank_r=raw_ank_r,
            raw_knee_l=raw_knee_l,
            raw_knee_r=raw_knee_r,
        )

    def _synthesize_hips(self, sh_l, sh_r, sh_c, sh_w: float, torso_len: float):
        """(hip_l, hip_r, hip_center) placed under the shoulders when the hips are not seen."""
        syn_hip_y = sh_c[1] + torso_len
        syn_conf = max(0.48, min(sh_l[3], sh_r[3]) * 0.85)
        hip_center = (sh_c[0], syn_hip_y, sh_c[2], syn_conf)
        lat_sign = 1.0 if (sh_l[0] - sh_r[0]) >= 0.0 else -1.0
        learned_hip_w = self.body_cache.get_hip_width()
        if learned_hip_w is not None and self.calibrator.is_calibrated:
            hip_half_w = (learned_hip_w / max(0.75, min(1.50, self.calibrator.scale))) * 0.5
        else:
            hip_half_w = sh_w * 0.38
        hip_l = (hip_center[0] + lat_sign * hip_half_w, syn_hip_y, hip_center[2], syn_conf)
        hip_r = (hip_center[0] - lat_sign * hip_half_w, syn_hip_y, hip_center[2], syn_conf)
        return hip_l, hip_r, hip_center

    @staticmethod
    def _decay_vec(
        cur: Tuple[float, float, float], target: Tuple[float, float, float], alpha: float
    ) -> Tuple[float, float, float]:
        return (
            cur[0] + alpha * (target[0] - cur[0]),
            cur[1] + alpha * (target[1] - cur[1]),
            cur[2] + alpha * (target[2] - cur[2]),
        )

    def _resolve_leg(
        self, side: str, is_vis: bool, hip_j, raw_knee_j, raw_ank_j, foot_mp_idx: int, rd: _LandmarkReader,
        thigh_len: float, calf_len: float, decay_alpha: float,
    ):
        """
        (knee, ankle, foot) of one leg. A leg out of view keeps its last hip/knee-relative offsets and eases
        them towards a neutral standing leg (prevents 1-frame snaps into hips/knees when feet leave view).
        """
        syn_leg_conf = self._SYN_LEG_CONF
        neutral_k = (0.0, thigh_len, 0.0)
        neutral_a = (0.0, calf_len, 0.0)
        neutral_f = (0.0, 0.05, -0.12)
        if is_vis:
            kn = raw_knee_j
            ak = raw_ank_j
            ft = rd.joint(foot_mp_idx)
            k_off = (kn[0] - hip_j[0], kn[1] - hip_j[1], kn[2] - hip_j[2])
            a_off = (ak[0] - kn[0], ak[1] - kn[1], ak[2] - kn[2])
            f_off = (ft[0] - ak[0], ft[1] - ak[1], ft[2] - ak[2])
            if (
                math.sqrt(k_off[0] ** 2 + k_off[1] ** 2 + k_off[2] ** 2) <= 0.75
                and math.sqrt(a_off[0] ** 2 + a_off[1] ** 2 + a_off[2] ** 2) <= 0.70
            ):
                self._last_leg_offsets[side] = (k_off, a_off, f_off)
            return kn, ak, ft

        cached = self._last_leg_offsets.get(side)
        if not (cached is not None and isinstance(cached, tuple) and len(cached) == 3):
            cached = None
        if raw_knee_j[3] >= 0.20:
            kn = raw_knee_j
            k_off = (kn[0] - hip_j[0], kn[1] - hip_j[1], kn[2] - hip_j[2])
            if cached is not None:
                _, prev_a, prev_f = cached
                na = self._decay_vec(prev_a, neutral_a, decay_alpha)
                nf = self._decay_vec(prev_f, neutral_f, decay_alpha)
            else:
                na, nf = neutral_a, neutral_f
            self._last_leg_offsets[side] = (k_off, na, nf)
            ak = (kn[0] + na[0], kn[1] + na[1], kn[2] + na[2], syn_leg_conf)
            ft = (ak[0] + nf[0], ak[1] + nf[1], ak[2] + nf[2], syn_leg_conf)
            return kn, ak, ft

        if cached is not None:
            prev_k, prev_a, prev_f = cached
            nk = self._decay_vec(prev_k, neutral_k, decay_alpha)
            na = self._decay_vec(prev_a, neutral_a, decay_alpha)
            nf = self._decay_vec(prev_f, neutral_f, decay_alpha)
            self._last_leg_offsets[side] = (nk, na, nf)
        else:
            nk, na, nf = neutral_k, neutral_a, neutral_f
        kn = (hip_j[0] + nk[0], hip_j[1] + nk[1], hip_j[2] + nk[2], syn_leg_conf)
        ak = (kn[0] + na[0], kn[1] + na[1], kn[2] + na[2], syn_leg_conf)
        ft = (ak[0] + nf[0], ak[1] + nf[1], ak[2] + nf[2], syn_leg_conf)
        return kn, ak, ft

    def _anchor_and_calibrate(self, raw: _RawSkeleton, norm_lm: Any, small_space: bool) -> List[Any]:
        """2. Hand Anchor Filter, then 3. auto-calibration of height and origin."""
        # Hand Anchor Filter (adapts to dancer's learned palm length from SessionBodyCache)
        learned_hand_world = self.body_cache.get_hand_length(
            scale=self.calibrator.scale if self.calibrator.is_calibrated else 1.0,
            in_world_units=True,
        )
        anchored = self.hand_filter.apply(raw.raw_kinect, learned_hand_length=learned_hand_world)

        # Auto-calibrate height and origin (+ gentle upright scale refinement over first ~30 frames)
        ankles_in_frame = (
            raw.legs_visible
            and raw.raw_ank_l[3] >= 0.50
            and raw.raw_ank_r[3] >= 0.50
            and float(norm_lm[LEFT_ANKLE].y) <= 0.96
            and float(norm_lm[RIGHT_ANKLE].y) <= 0.96
            and (not small_space or self.small_space.legs_trusted)
        )
        old_scale = self.calibrator.scale if self.calibrator.is_calibrated else None
        if self.calibrator.needs_calibration(ankles_in_frame):
            self.calibrator.calibrate(anchored, legs_visible=ankles_in_frame, hips_visible=raw.hips_visible and (not small_space or self.small_space.hips_seen))
        elif ankles_in_frame:
            self.calibrator.refine_full_body_scale(anchored)
        # Without the ankles the full-body scale is kept as it is. The learned bones cannot correct it: they are
        # measured on the skeleton this scale already sized, so that loop shrank the body by ~20% in 30 s.
        if old_scale is not None and self.calibrator.scale != old_scale:
            # E.g. calibrated sitting at the PC, then seen from head to toe
            self.body_cache.rescale_bones(self.calibrator.scale / old_scale)
        return anchored

    # ------------------------------------------------------------------ stereo (PS4 Camera)

    def _triangulate_stereo(self, ctx: SlotFrameContext, norm_lm: Any) -> Tuple[Optional[dict], Optional[np.ndarray]]:
        """
        3.1 Stereo Triangulation (automatic on PS4 Camera dual sensor: Torso + Ankles + Occluded Arm Rescue +
        Depth Gate). Returns (stereo_depths, stereo_bg_mask), both None without stereo.
        """
        if not (ctx.stereo_mode != STEREO_MODE_DISABLED and ctx.frame_left is not None and ctx.stereo_engine is not None):
            return None, None
        self._stereo_tick += 1
        if self._skip_full_stereo(ctx):
            stereo_bg_mask = self._cached_stereo_bg_mask
            return self._stereo_wrists_only(ctx, norm_lm), stereo_bg_mask
        return self._stereo_full(ctx, norm_lm)

    def _skip_full_stereo(self, ctx: SlotFrameContext) -> bool:
        """
        Under heavy CPU load (> 26 ms) once stereo baseline Z is locked, cadence sparse triangulation to 1/2
        frames (~15 Hz) so stereo never pushes a loaded laptop below Kinect's 30 FPS skeleton pacer. In
        multi-player, stagger full torso stereo across slots (even/odd frames) once baseline Z is locked so
        P1 and P2 never spike 2x matchTemplate + PyrLK on the same frame.
        """
        stereo_load_thresh = 18.0 if ctx.multi_player_mode else 26.0
        return (
            self.calibrator.stereo_baseline_z is not None
            and ((self._stereo_tick + self.slot_index) % 2 != 0)
            and (
                ctx.multi_player_mode
                or (ctx.infer_ms_ema is not None and float(ctx.infer_ms_ema) > stereo_load_thresh)
            )
        )

    @staticmethod
    def _is_left_primary(primary_eye: Any) -> bool:
        return str(primary_eye or "right").strip().lower() == "left"

    @classmethod
    def _rectified_pair(cls, ctx: SlotFrameContext) -> Tuple[np.ndarray, np.ndarray]:
        """The rectified (left, right) pair: the one given, or the primary eye's frame rectified with the other."""
        if ctx.rectified_stereo is not None:
            rect_left_frame, rect_right_frame = ctx.rectified_stereo
            return rect_left_frame, rect_right_frame
        frame_bgr, frame_left = ctx.frame_bgr, ctx.frame_left
        mono_pri = frame_bgr[:, :, 1] if (frame_left.ndim == 2 and frame_bgr.ndim == 3) else frame_bgr
        if cls._is_left_primary(ctx.primary_eye):
            rect_left_frame, rect_right_frame = ctx.stereo_engine.calibrator.rectify(mono_pri, frame_left)
        else:
            rect_left_frame, rect_right_frame = ctx.stereo_engine.calibrator.rectify(frame_left, mono_pri)
        return rect_left_frame, rect_right_frame

    def _stereo_wrists_only(self, ctx: SlotFrameContext, norm_lm: Any) -> Optional[dict]:
        """
        Express 30 Hz wrist-only stereo triangulation (~0.10 ms, zero-copy on identity rectify): keeps frontal
        jab/punch Z metric even while full torso + SGBM are cadenced at 15 Hz. Any error means no depths.
        """
        stereo_engine = ctx.stereo_engine
        try:
            rect_left_frame, rect_right_frame = self._rectified_pair(ctx)
            joints_2d_all = ctx.extract_joints_2d_fn(norm_lm, ctx.w, ctx.h)
            joints_2d_wrists = {
                j_id: joints_2d_all[j_id]
                for j_id in (6, 10)
                if j_id in joints_2d_all
            }
            if joints_2d_wrists:
                slot_kw = {"slot_index": self.slot_index} if getattr(stereo_engine, "_supports_slot_index", False) else {}
                return stereo_engine.triangulate_sparse_joints(
                    rect_left_frame,
                    rect_right_frame,
                    joints_2d_wrists,
                    primary_eye=ctx.primary_eye,
                    **slot_kw,
                )
        except Exception:
            return None
        return None

    def _stereo_full(self, ctx: SlotFrameContext, norm_lm: Any) -> Tuple[Optional[dict], Optional[np.ndarray]]:
        """Torso triangulation, occluded arm rescue and the depth gate; any error falls back to mono (warned once)."""
        stereo_engine = ctx.stereo_engine
        stereo_bg_mask = None
        try:
            is_left_pri = self._is_left_primary(ctx.primary_eye)
            rect_left_frame, rect_right_frame = self._rectified_pair(ctx)
            joints_2d_all = ctx.extract_joints_2d_fn(norm_lm, ctx.w, ctx.h)
            joints_2d_torso = {
                j_id: joints_2d_all[j_id]
                for j_id in self._STEREO_TORSO_JOINTS
                if j_id in joints_2d_all
            }
            slot_kw: Dict[str, Any] = {}
            if getattr(stereo_engine, "_supports_slot_index", False):
                slot_kw["slot_index"] = self.slot_index
            if ctx.multi_player_mode and getattr(stereo_engine, "_supports_skip_non_arm_lk", False):
                slot_kw["skip_non_arm_lk"] = True
            stereo_depths = stereo_engine.triangulate_sparse_joints(
                rect_left_frame,
                rect_right_frame,
                joints_2d_torso,
                primary_eye=ctx.primary_eye,
                **slot_kw,
            )
            est_player_z, stereo_depths = self._rescue_occluded_arms(
                stereo_engine, rect_left_frame, rect_right_frame, joints_2d_all, stereo_depths, slot_kw,
                ctx.primary_eye,
            )
            stereo_bg_mask = self._stereo_depth_gate(ctx, rect_left_frame, rect_right_frame, est_player_z, is_left_pri)
        except Exception as exc:
            if not self._warned_stereo_err:
                print(f"[WARN] Stereo triangulation fallback to mono: {exc}")
                self._warned_stereo_err = True
            stereo_depths = None
            stereo_bg_mask = None
        return stereo_depths, stereo_bg_mask

    def _rescue_occluded_arms(
        self, stereo_engine: Any, rect_left_frame, rect_right_frame, joints_2d_all: dict,
        stereo_depths: Optional[dict], slot_kw: Dict[str, Any], primary_eye: str,
    ) -> Tuple[Optional[float], Optional[dict]]:
        """
        Dual-Eye Occluded Arm Rescue: runs ONLY when an elbow/wrist visibility dips in primary eye.
        Returns (estimated player Z, the depths with any rescued arm joints added).
        """
        torso_z_cands = [
            stereo_depths[j][2]
            for j in (0, 1, SPINE_SHOULDER, 4, 8, 12, 16)
            if stereo_depths and j in stereo_depths and stereo_depths[j][3] >= 0.55 and 0.8 <= stereo_depths[j][2] <= 4.5
        ]
        est_player_z = (
            float(np.median(torso_z_cands))
            if torso_z_cands
            else self.calibrator.stereo_baseline_z
        )
        if est_player_z is not None and hasattr(stereo_engine, "rescue_occluded_arm_depth"):
            need_arm_rescue = any(
                j_arm in joints_2d_all and 0.20 <= joints_2d_all[j_arm][2] < 0.52
                for j_arm in (5, 6, 9, 10)
            )
            if need_arm_rescue:
                rescued_arms = stereo_engine.rescue_occluded_arm_depth(
                    rect_left_frame,
                    rect_right_frame,
                    joints_2d_all,
                    stereo_depths or {},
                    parent_z_m=est_player_z,
                    primary_eye=primary_eye,
                    # skip_non_arm_lk is for triangulate_sparse_joints only: passing it here
                    # raised TypeError and dropped every 2P frame with a half-hidden arm to mono.
                    **{k: v for k, v in slot_kw.items() if k == "slot_index"},
                )
                if rescued_arms:
                    if stereo_depths is None:
                        stereo_depths = {}
                    stereo_depths.update(rescued_arms)
        return est_player_z, stereo_depths

    def _stereo_depth_gate(
        self, ctx: SlotFrameContext, rect_left_frame, rect_right_frame, est_player_z: Optional[float],
        is_left_pri: bool,
    ) -> Optional[np.ndarray]:
        """
        Depth-Gated Silhouette (PS4 Camera exclusive, cadenced 10-15 Hz async worker -> <0.1 ms on main loop):
        positively removes confirmed background clutter (chairs/walls behind Z + 0.65m). None when not run.
        """
        stereo_engine = ctx.stereo_engine
        infer_ms_ema = ctx.infer_ms_ema
        sgbm_paused = infer_ms_ema is not None and float(infer_ms_ema) > 30.0
        if ctx.segmentation_mode in ("fast", "geometric"):  # those silhouettes never read it
            self._cached_stereo_bg_mask = None
            return None
        if (
            not sgbm_paused
            and est_player_z is not None
            and bool(self.cfg.get("stereo_depth_gate_enabled", True))
            and hasattr(stereo_engine, "compute_confirmed_background_mask_cached")
        ):
            base_cadence = max(1, int(self.cfg.get("stereo_depth_gate_cadence", 6)))
            eff_cadence = (
                max(18, base_cadence * 3)
                if (infer_ms_ema is not None and float(infer_ms_ema) > 26.0)
                else base_cadence
            )
            stereo_bg_mask = stereo_engine.compute_confirmed_background_mask_cached(
                rect_left_frame,
                rect_right_frame,
                player_z_m=est_player_z,
                target_w=self.MASK_INTERNAL_W,
                target_h=self.MASK_INTERNAL_H,
                margin_m=float(self.cfg.get("stereo_depth_gate_margin_m", 0.65)),
                cadence=eff_cadence,
                align_to_right=(not is_left_pri),
                frame_token=ctx.stereo_frame_token,
            )
            self._cached_stereo_bg_mask = stereo_bg_mask
            return stereo_bg_mask
        if sgbm_paused:
            self._cached_stereo_bg_mask = None
        return None

    # ------------------------------------------------------------------ Kinect space, body cache, fit

    def _to_kinect_space(
        self, anchored: List[Any], stereo_depths: Optional[dict], stereo_engine: Any, norm_lm: Any, w: int, h: int,
        dt_infer: Optional[float], small_space: bool,
    ) -> Tuple[List[Any], float]:
        """
        4. Transform to the engine's Kinect-style metric space (floor-based Y, see calibration.py).
        On monocular cameras (Webcam / Phone Camera without stereo), estimate smooth apparent-scale room Z.
        Returns (kinect_space, depth_gain).
        """
        mono_room_z = None
        if stereo_depths is None and self.calibrator.stereo_baseline_z is None:
            tuner_z = getattr(self.calibrator, "tuner_baseline_z_m", None)
            if tuner_z is not None:
                base_z_cfg = max(1.45, min(3.00, float(tuner_z)))
            else:
                base_z_cfg = float(self.cfg.get("baseline_z_m", 2.2))
            mono_room_z = self.body_cache.estimate_monocular_room_z(norm_lm, base_z=base_z_cfg, dt=dt_infer, aspect_ratio=(float(w) / float(h)) if h > 0 else None
            )
        if stereo_depths is not None and stereo_engine is not None:
            stereo_cal = getattr(stereo_engine, "calibrator", None)
            focal, base_m = getattr(stereo_cal, "fx", None), getattr(stereo_engine, "baseline_m", None)
            if isinstance(focal, (int, float)) and isinstance(base_m, (int, float)) and focal * base_m > 1.0:
                self.calibrator.stereo_fb = float(focal * base_m)
        depth_gain = float(self.cfg.get("depth_gain", 0.78))
        if small_space and mono_room_z is not None:
            depth_gain = self.small_space.depth_gain(depth_gain)
        kinect_space = self.calibrator.transform(
            anchored, stereo_depths=stereo_depths, monocular_baseline_z=mono_room_z, dt=dt_infer, depth_gain=depth_gain
        )
        return kinect_space, depth_gain

    def _observe_body_cache(self, kinect_space: List[Any], norm_lm: Any, flow_src: np.ndarray, dt_infer: Optional[float]) -> None:
        """4.05 Ephemeral per-session passive body cache (bone lengths, A-pose lock, dancer switch)."""
        self.body_cache.observe(kinect_space, norm_lm)
        self.body_cache.observe_a_pose(kinect_space, norm_lm, frame_bgr=flow_src, dt=dt_infer)
        if self.body_cache.just_locked_a_pose:
            log_throttled(
                f"apose_lock_p{self.slot_index + 1}",
                "INFO",
                "TRACKING",
                f"P{self.slot_index + 1} A-Pose Auto-Lock engaged (10 bones locked, skin_shirt_ready={self.body_cache.appearance.skin_shirt_ready}).",
                interval_s=5.0,
            )
        if self.body_cache.last_switch_detected:
            self.calibrator.restart_height()
            log_throttled(
                f"body_cache_switch_p{self.slot_index + 1}",
                "INFO",
                "TRACKING",
                f"P{self.slot_index + 1} dancer switch detected (>22% proportion shift) — body cache and height scale restarted.",
                interval_s=5.0,
            )

    def _refine_wrists(
        self, kinect_space: List[Any], norm_lm: Any, flow_src: np.ndarray,
        shared_luma_cache: Optional[Dict[str, Optional[np.ndarray]]],
    ) -> List[Any]:
        """4.07 Surgery 1: Forward-Backward PyrLK Optical Flow on Wrists + Skin/Shirt slip guard."""
        if bool(self.cfg.get("arm_optical_flow_enabled", True)):
            kinect_space = self.wrist_flow.refine(
                flow_src,
                norm_lm,
                kinect_space,
                appearance=self.body_cache.appearance,
                shared_luma_cache=shared_luma_cache,
            )
        return kinect_space

    @staticmethod
    def _stereo_arm_z_sign(stereo_depths: Optional[dict], ref_torso_z: Optional[float]) -> Optional[Dict[int, float]]:
        """Stereo wrist Z relative to the torso (confident wrists only), for Bone-Constrained Z-Thrust."""
        if stereo_depths and ref_torso_z is not None:
            st_signs = {}
            for w_idx in (6, 10):
                if w_idx in stereo_depths and float(stereo_depths[w_idx][3]) >= 0.55:
                    st_signs[w_idx] = float(stereo_depths[w_idx][2]) - float(ref_torso_z)
            if st_signs:
                return st_signs
        return None

    def _smooth_skeleton(
        self, kinect_space: List[Any], stereo_depths: Optional[dict], pipeline_latency_ms: Optional[float],
        dt_infer: Optional[float],
    ) -> List[Any]:
        """4.1 Bones, joint limits, smoothing and prediction in a single fit (see skeleton_estimator.py)."""
        eff_measured_lat_ms = (
            pipeline_latency_ms
            if (pipeline_latency_ms is not None and bool(self.cfg.get("adaptive_phase_lead_enabled", True)))
            else None
        )
        # Latency the prediction leaves uncompensated (default 0: compensate the whole end-to-end delay)
        kinect_target_ms = max(0.0, min(60.0, float(self.cfg.get("kinect_target_latency_ms", 0.0))))
        total_lat_ms = self._estimated_end_to_end_latency_ms(eff_measured_lat_ms, dt_infer)
        stereo_arm_z_sign = self._stereo_arm_z_sign(stereo_depths, getattr(self.calibrator, "_last_raw_torso_z", None))
        return self.smoother.apply(
            kinect_space,
            dt=dt_infer,
            body_cache=self.body_cache,
            measured_latency_ms=total_lat_ms,
            depth_sigma=self.calibrator.limb_depth_sigma or None,
            stereo_arm_z_sign=stereo_arm_z_sign,
            target_latency_ms=kinect_target_ms,
        )

    @staticmethod
    def _cfg_float(cfg: Dict[str, Any], key: str, default: float) -> float:
        try:
            return float(cfg.get(key, default))
        except (TypeError, ValueError):
            return default

    def _energy_cfg(self) -> Tuple[float, float, float]:
        """(energy_scale, energy_z_scale, energy_deadzone_deg); a value that is not a number reads as its default."""
        return (
            self._cfg_float(self.cfg, "energy_scale", 1.0),
            self._cfg_float(self.cfg, "energy_z_scale", 1.0),
            self._cfg_float(self.cfg, "energy_deadzone_deg", 0.0),
        )

    def _apply_energy_filters(self, smoothed_kinect: List[Any], dt_infer: Optional[float]) -> List[Any]:
        """`energy_scale` < 1 shrinks how far the limbs swing around their average (see energy_scale.py)."""
        energy_scale, energy_z_scale, energy_deadzone_deg = self._energy_cfg()
        smoothed_kinect = self.energy_scaler.apply(
            smoothed_kinect,
            dt_infer or (1.0 / 30.0),
            energy_scale,
            z_scale=energy_z_scale,
            deadzone_rad=math.radians(max(0.0, energy_deadzone_deg)),
        )
        return smoothed_kinect

    def _place_in_room(self, smoothed_kinect: List[Any], norm_lm: Any, w: int, h: int, dt_infer: Optional[float]) -> List[Any]:
        """4.2-4.5 Camera-space X translation, slot snap, camera-space Y translation and root sway."""
        # 4.2 Apply lateral pinhole camera-space translation for dancer slot selection
        live_room_z = float(smoothed_kinect[0][2]) if smoothed_kinect else None
        live_ar = (float(w) / float(h)) if (w > 0 and h > 0) else (4.0 / 3.0)
        learned_sh_m = self.body_cache.get_bone_length("shoulder_width") if hasattr(self, "body_cache") else None
        translated = apply_camera_space_translation(
            smoothed_kinect, norm_lm, self.camera_x_tracker, self.cfg,
            dt=dt_infer, room_z_m=live_room_z, shoulder_width_m=learned_sh_m,
        )

        # 4.3 Apply C0-continuous slot snap
        snapped = apply_slot_snap(translated, self.cfg)

        # 4.4 Apply vertical squat/floor-sit/bounce/jump pinhole camera-space translation (with Floor-Plane Lock)
        snapped = apply_camera_space_y_translation(
            snapped, norm_lm, self.camera_y_tracker, self.cfg, dt=dt_infer,
            room_z_m=live_room_z, aspect_ratio=live_ar, floor_y_norm=self.body_cache.floor_y_norm,
        )
        # 4.5 Steady the whole body's slow sway (last, so the camera-space shifts above are smoothed too)
        if self.cfg.get("root_sway_filter_enabled", True):
            snapped = self.root_sway.apply(snapped, dt_infer or (1.0 / 30.0))
        else:
            self.root_sway.reset()
        return snapped

    # ------------------------------------------------------------------ pixels, silhouette, assembly

    def _build_pixel_skeleton(
        self, rd: _LandmarkReader, raw: _RawSkeleton, w: int, h: int, dt_infer: Optional[float]
    ) -> List[Tuple[int, int, float]]:
        """5. Build 2D pixel coordinates for preview drawing (after the wrist flow and the skeleton fit)."""
        px_sh_l = rd.pixel(LEFT_SHOULDER)
        px_sh_r = rd.pixel(RIGHT_SHOULDER)
        px_sh_c = (
            int((px_sh_l[0] + px_sh_r[0]) * 0.5),
            int((px_sh_l[1] + px_sh_r[1]) * 0.5),
            min(px_sh_l[2], px_sh_r[2]),
        )
        sh_w_px = max(20, int(math.hypot(px_sh_r[0] - px_sh_l[0], px_sh_r[1] - px_sh_l[1])))
        px_hip_l, px_hip_r, px_hip_c = self._pixel_hips(rd, raw.hips_visible, px_sh_l, px_sh_r, px_sh_c, sh_w_px, w, h)

        px_spine = (
            int(px_hip_c[0] + 0.52 * (px_sh_c[0] - px_hip_c[0])),
            int(px_hip_c[1] + 0.52 * (px_sh_c[1] - px_hip_c[1])),
            px_sh_c[2],
        )
        px_nose = rd.pixel(NOSE)

        thigh_px = int(sh_w_px * 1.4)
        calf_px = int(sh_w_px * 1.3)
        px_knee_l, px_ank_l, px_foot_l = self._pixel_leg(
            rd, raw.left_leg_visible, raw.raw_knee_l[3], LEFT_KNEE, LEFT_ANKLE, LEFT_FOOT_INDEX, px_hip_l,
            thigh_px, calf_px, h,
        )
        px_knee_r, px_ank_r, px_foot_r = self._pixel_leg(
            rd, raw.right_leg_visible, raw.raw_knee_r[3], RIGHT_KNEE, RIGHT_ANKLE, RIGHT_FOOT_INDEX, px_hip_r,
            thigh_px, calf_px, h,
        )

        pixel_joints = [
            px_hip_c,
            px_spine,
            _neck_pixel(px_sh_c, px_nose),
            px_nose,
            px_sh_l,
            rd.pixel(LEFT_ELBOW),
            rd.pixel(LEFT_WRIST),
            rd.palm_pixel(LEFT_INDEX, LEFT_PINKY),
            px_sh_r,
            rd.pixel(RIGHT_ELBOW),
            rd.pixel(RIGHT_WRIST),
            rd.palm_pixel(RIGHT_INDEX, RIGHT_PINKY),
            px_hip_l,
            px_knee_l,
            px_ank_l,
            px_foot_l,
            px_hip_r,
            px_knee_r,
            px_ank_r,
            px_foot_r,
            px_sh_c,
            (0, 0, 0.0),   # HandTip / Thumb pixels are derived after smoothing (_refresh_derived_pixels)
            (0, 0, 0.0),
            (0, 0, 0.0),
            (0, 0, 0.0),
        ]

        if getattr(self.wrist_flow, "last_optical_unswapped", False) and len(pixel_joints) >= 12:
            # Mirror optical wrist un-swap into 2D preview wrists/hands so HUD matches 3D Kinect skeleton
            pixel_joints[6], pixel_joints[10] = pixel_joints[10], pixel_joints[6]
            pixel_joints[7], pixel_joints[11] = pixel_joints[11], pixel_joints[7]

        pixel_joints = self.hand_filter.apply_pixel(pixel_joints)
        pixel_joints = self.smoother.apply_pixel(pixel_joints, frame_w=w, frame_h=h, dt=dt_infer)
        pixel_joints = _refresh_derived_pixels(
            pixel_joints, rd.pixel(LEFT_THUMB), rd.pixel(RIGHT_THUMB), swapped=bool(getattr(self.wrist_flow, "last_optical_unswapped", False))
        )
        return pixel_joints

    @staticmethod
    def _pixel_hips(rd: _LandmarkReader, hips_visible: bool, px_sh_l, px_sh_r, px_sh_c, sh_w_px: int, w: int, h: int):
        """(px_hip_l, px_hip_r, px_hip_c): the seen hips, or hips placed under the shoulders."""
        if hips_visible:
            px_hip_l = rd.pixel(LEFT_HIP)
            px_hip_r = rd.pixel(RIGHT_HIP)
            px_hip_c = (
                int((px_hip_l[0] + px_hip_r[0]) * 0.5),
                int((px_hip_l[1] + px_hip_r[1]) * 0.5),
                min(px_hip_l[2], px_hip_r[2]),
            )
        else:
            syn_px_y = min(h - 2, int(px_sh_c[1] + sh_w_px * 1.35))
            px_hip_c = (px_sh_c[0], syn_px_y, px_sh_c[2])
            px_lat_sign = 1 if (px_sh_l[0] - px_sh_r[0]) >= 0 else -1
            px_hip_half = int(sh_w_px * 0.38)
            px_hip_l = (max(0, min(w - 1, px_hip_c[0] + px_lat_sign * px_hip_half)), syn_px_y, px_sh_c[2])
            px_hip_r = (max(0, min(w - 1, px_hip_c[0] - px_lat_sign * px_hip_half)), syn_px_y, px_sh_c[2])
        return px_hip_l, px_hip_r, px_hip_c

    @staticmethod
    def _pixel_leg(
        rd: _LandmarkReader, visible: bool, raw_knee_conf: float, knee_idx: int, ank_idx: int, foot_idx: int,
        px_hip, thigh_px: int, calf_px: int, h: int,
    ):
        """(knee, ankle, foot) pixels of one leg: seen, hung from a seen knee, or hung from the hip."""
        if visible:
            return rd.pixel(knee_idx), rd.pixel(ank_idx), rd.pixel(foot_idx)
        if raw_knee_conf >= 0.25:
            px_knee = rd.pixel(knee_idx)
            px_ank = (px_knee[0], min(h - 2, px_knee[1] + calf_px), 0.35)
            px_foot = (px_knee[0], min(h - 2, px_knee[1] + calf_px + 10), 0.35)
            return px_knee, px_ank, px_foot
        px_knee = (px_hip[0], min(h - 2, px_hip[1] + thigh_px), 0.35)
        px_ank = (px_hip[0], min(h - 2, px_hip[1] + thigh_px + calf_px), 0.35)
        px_foot = (px_hip[0], min(h - 2, px_hip[1] + thigh_px + calf_px + 10), 0.35)
        return px_knee, px_ank, px_foot

    def _build_or_defer_mask(
        self, det: SlotDetection, ctx: SlotFrameContext, seen_norm_lm: Any, stereo_bg_mask: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        """6. Build 320x240 player silhouette mask (or defer until after pose-first IPC publish)."""
        mw, mh = self.MASK_INTERNAL_W, self.MASK_INTERNAL_H
        if ctx.defer_mask:
            self._deferred_mask_args = (
                det.seg_mask_obj,
                seen_norm_lm,
                mw,
                mh,
                ctx.build_body_mask_fn,
                det.other_norm_lm,
                det.is_crowded,
                stereo_bg_mask,
                ctx.segmentation_mode,
            )
            return None
        self._deferred_mask_args = None
        return self._build_player_mask(
            seg_mask_obj=det.seg_mask_obj,
            norm_lm=seen_norm_lm,
            mw=mw,
            mh=mh,
            build_body_mask_fn=ctx.build_body_mask_fn,
            other_norm_lm=det.other_norm_lm,
            is_crowded=det.is_crowded,
            stereo_bg_mask=stereo_bg_mask,
            segmentation_mode=ctx.segmentation_mode,
        )

    @staticmethod
    def _pixel_hand_details(rd: _LandmarkReader, body25: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "left": {
                "index": rd.pixel(LEFT_INDEX),
                "pinky": rd.pixel(LEFT_PINKY),
                "thumb": rd.pixel(LEFT_THUMB),
                "state": int(body25.get("hand_left_state", 2)) if body25 else 2,
                "conf": int(body25.get("hand_left_conf", 1)) if body25 else 1,
            },
            "right": {
                "index": rd.pixel(RIGHT_INDEX),
                "pinky": rd.pixel(RIGHT_PINKY),
                "thumb": rd.pixel(RIGHT_THUMB),
                "state": int(body25.get("hand_right_state", 2)) if body25 else 2,
                "conf": int(body25.get("hand_right_conf", 1)) if body25 else 1,
            },
        }

    def _published_pose(self, joints: List[Any], pixels: List[Any]) -> Tuple[List[Any], List[Any]]:
        """Copies of the final skeleton and its preview pixels with the proportions of a Kinect v2."""
        if not self.cfg.get("kinect_proportions_enabled", True):
            return joints, pixels
        return to_kinect_v2_proportions(joints), to_kinect_v2_proportions(pixels, pixels=True)

    def _finish_frame(
        self, snapped: List[Any], pixel_joints: List[Tuple[int, int, float]], body_mask: Optional[np.ndarray],
        rd: _LandmarkReader, world_lm: Any, norm_lm: Any, depth_gain: float, dt_infer: Optional[float],
    ) -> PlayerFrame:
        """Durango body25 (joints + bone orientations + hand states) and the slot's PlayerFrame."""
        cz = float(snapped[0][2]) if len(snapped) > 0 else 2.0
        cal_scale = float(self.calibrator.scale) if self.calibrator.is_calibrated else 1.0
        snapped, pixel_joints = self._published_pose(snapped, pixel_joints)
        body25 = build_durango_body25(
            snapped,
            world_lm=world_lm,
            norm_lm=norm_lm,
            scale=cal_scale,
            depth_gain=depth_gain,
            hand_quat_smoother=self.hand_quat_smoother,
            dt=dt_infer,
            hands_swapped=self._arms_exchanged() != bool(self.smoother._last_cross_unswapped),
        )
        return PlayerFrame(
            slot_index=self.slot_index,
            tracked=True,
            coasting=False,
            kinect_joints=body25["joints"] if body25 else snapped,
            body25=body25,
            pixel_joints=pixel_joints,
            pixel_hand_details=self._pixel_hand_details(rd, body25),
            body_mask=body_mask,
            norm_landmarks=norm_lm,
            calibration_tier=self.calibrator.calibration_tier,
            is_calibrated=self.calibrator.is_calibrated,
            center_z=cz,
        )

    def _arms_exchanged(self) -> bool:
        """True when the arms of this frame sit on the other side than the network labelled them (wrists may differ)."""
        flow, tick = bool(self.wrist_flow.last_optical_unswapped), bool(self.smoother._last_tick_swapped)
        return (flow != tick) != bool(getattr(self.smoother, "_last_spin_unflipped", False))

    def _hold_published_confidence(
        self, body25: Optional[Dict[str, Any]], dt: Optional[float], seen_norm_lm: Any, staggered: bool = False
    ) -> None:
        """
        Keeps short confidence dips out of the published body (last step: the filters and the coasting state keep
        the raw values).
        """
        if not self.cfg.get("confidence_hold_enabled", True):
            self.conf_hold.reset()
        elif body25 and staggered:
            body25["joints"] = self.conf_hold.peek(body25["joints"])
        elif body25 and seen_norm_lm is None:
            body25["joints"] = self.conf_hold.apply(body25["joints"], dt, guessed=self._guessed_legs)
        elif body25:
            both = self._arms_exchanged()
            body25["joints"] = self.conf_hold.apply(
                body25["joints"], dt, seen_norm_lm,
                elbows_swapped=both != self.smoother._last_cross_elbows_swapped,
                hands_swapped=both != self.smoother._last_cross_unswapped,
                guessed=self._guessed_legs,
            )

    def take_deferred_mask_job(self, pf: Optional[PlayerFrame]) -> Optional[tuple]:
        """
        Detaches the deferred mask build inputs for off-thread execution inside
        `AsyncBridgeImageWorker` so 320x240 mask morphology/connected-components
        never block `AsyncPoseWorker` from starting the next MediaPipe frame.
        """
        args = self._deferred_mask_args
        self._deferred_mask_args = None
        if pf is None:
            return None
        if args is None and pf.body_mask is None:
            return None
        return (self, pf, args)

    def execute_mask_job(self, pf: PlayerFrame, args: Optional[tuple]) -> Optional[np.ndarray]:
        """Thread-safe mask execution invoked by `compose_mask_jobs` on AsyncBridgeImageWorker."""
        if args is None:
            return pf.body_mask
        (
            seg_mask_obj,
            norm_lm,
            mw,
            mh,
            build_body_mask_fn,
            other_norm_lm,
            is_crowded,
            stereo_bg_mask,
            segmentation_mode,
        ) = args
        with self._mask_lock:
            body_mask = self._build_player_mask(
                seg_mask_obj=seg_mask_obj,
                norm_lm=norm_lm,
                mw=mw,
                mh=mh,
                build_body_mask_fn=build_body_mask_fn,
                other_norm_lm=other_norm_lm,
                is_crowded=is_crowded,
                stereo_bg_mask=stereo_bg_mask,
                segmentation_mode=segmentation_mode,
            )
            pf.body_mask = body_mask
            if body_mask is not None:
                self.person_lock.coasting.last_mask = body_mask.copy()
        return body_mask

    def finalize_deferred_mask(self, pf: Optional[PlayerFrame]) -> Optional[PlayerFrame]:
        """
        Completes the 320x240 silhouette mask after pose-first IPC publishing so mask
        morphology/connected-components never delay skeleton delivery to the game.
        """
        args = self._deferred_mask_args
        self._deferred_mask_args = None
        if pf is None or args is None:
            return pf
        self.execute_mask_job(pf, args)
        return pf

    _ELLIPSE_3X3 = SilhouetteMaskBuilder._ELLIPSE_3X3
    _ELLIPSE_15X15 = SilhouetteMaskBuilder._ELLIPSE_15X15
    _PATCH_OFFS = SilhouetteMaskBuilder._PATCH_OFFS
    FAST_MASK_W = SilhouetteMaskBuilder.FAST_MASK_W
    FAST_MASK_H = SilhouetteMaskBuilder.FAST_MASK_H

    # The silhouette state lives in `self.mask_builder` (skalitz.vision.body_mask.SilhouetteMaskBuilder);
    # these keep the slot attribute names the re-ID swap and older callers use.
    @property
    def _seg_prob_ema(self) -> Optional[np.ndarray]:
        return self.mask_builder._seg_prob_ema

    @_seg_prob_ema.setter
    def _seg_prob_ema(self, value: Optional[np.ndarray]) -> None:
        self.mask_builder._seg_prob_ema = value

    @property
    def _warned_seg_err(self) -> bool:
        return self.mask_builder._warned_seg_err

    @_warned_seg_err.setter
    def _warned_seg_err(self, value: bool) -> None:
        self.mask_builder._warned_seg_err = value

    def _build_player_mask(
        self,
        seg_mask_obj: Any,
        norm_lm: Any,
        mw: int,
        mh: int,
        build_body_mask_fn: Callable,
        other_norm_lm: Any = None,
        other_norm_lms: Optional[List[Any]] = None,
        is_crowded: bool = False,
        stereo_bg_mask: Optional[np.ndarray] = None,
        segmentation_mode: str = "accurate",
    ) -> np.ndarray:
        """Dispatches between geometric, ultra-light retro pixelated Fast, and full-detail Accurate cutout."""
        seg_m = str(segmentation_mode).strip().lower()
        if seg_m == "geometric":
            return build_body_mask_fn(norm_lm, mw, mh)
        if seg_m == "fast":
            return self._build_fast_pixelated_mask(
                seg_mask_obj=seg_mask_obj,
                norm_lm=norm_lm,
                mw=mw,
                mh=mh,
                build_body_mask_fn=build_body_mask_fn,
                other_norm_lm=other_norm_lm,
                is_crowded=is_crowded,
            )
        return self._build_exact_player_mask(
            seg_mask_obj=seg_mask_obj,
            norm_lm=norm_lm,
            mw=mw,
            mh=mh,
            build_body_mask_fn=build_body_mask_fn,
            other_norm_lm=other_norm_lm,
            is_crowded=is_crowded,
            stereo_bg_mask=stereo_bg_mask,
        )

    _unpack_other_lms = staticmethod(SilhouetteMaskBuilder.unpack_other_lms)

    def _build_fast_pixelated_mask(
        self,
        seg_mask_obj: Any,
        norm_lm: Any,
        mw: int,
        mh: int,
        build_body_mask_fn: Callable,
        other_norm_lm: Any = None,
        other_norm_lms: Optional[List[Any]] = None,
        is_crowded: bool = False,
    ) -> np.ndarray:
        """80x60 retro pixelated neural silhouette (see SilhouetteMaskBuilder.build_fast)."""
        return self.mask_builder.build_fast(
            seg_mask_obj=seg_mask_obj,
            norm_lm=norm_lm,
            mw=mw,
            mh=mh,
            build_body_mask_fn=build_body_mask_fn,
            other_norm_lm=other_norm_lm,
            is_crowded=is_crowded,
        )

    def _build_exact_player_mask(
        self,
        seg_mask_obj: Any,
        norm_lm: Any,
        mw: int,
        mh: int,
        build_body_mask_fn: Callable,
        other_norm_lm: Any = None,
        other_norm_lms: Optional[List[Any]] = None,
        is_crowded: bool = False,
        stereo_bg_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Full-detail neural silhouette (see SilhouetteMaskBuilder.build_exact)."""
        return self.mask_builder.build_exact(
            seg_mask_obj=seg_mask_obj,
            norm_lm=norm_lm,
            mw=mw,
            mh=mh,
            build_body_mask_fn=build_body_mask_fn,
            other_norm_lm=other_norm_lm,
            is_crowded=is_crowded,
            stereo_bg_mask=stereo_bg_mask,
        )


def compose_player_index_mask(
    players: List[Optional[PlayerFrame]],
    width: int = 320,
    height: int = 240,
    out_buf: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """
    Composes a single 320x240 uint8 player index mask for Kinect JMI2 shared memory:
      - 0 = Background
      - 1 = Player 1 (Slot 0)
      - 2 = Player 2 (Slot 1)
    When both players overlap, the player closer to the camera (smaller `center_z`) overwrites the farther one.
    When `out_buf` is provided with shape `(height, width)` and dtype `uint8`, reuses it in-place.
    """
    active = [p for p in players if p is not None and p.tracked and p.body_mask is not None]
    if not active:
        return None

    if (
        out_buf is not None
        and out_buf.shape == (height, width)
        and out_buf.dtype == np.uint8
    ):
        out_buf.fill(0)
        combined = out_buf
    else:
        combined = np.zeros((height, width), dtype=np.uint8)
    ordered = sorted(active, key=lambda p: float(p.center_z), reverse=True)
    for p in ordered:
        p_idx = int(p.slot_index) + 1  # 1 for Slot 0, 2 for Slot 1
        m = p.body_mask
        if m.shape[0] != height or m.shape[1] != width:
            m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
        combined[m >= 64] = p_idx

    return combined


def _remote_mask_item(slot: "PlayerSlotState", args: Optional[tuple]) -> Optional[tuple]:
    """
    The `SilhouetteProcess.build` item for an "accurate" job with a probability map, else None. Its last
    field, the slot's `mask_builder.state_key`, picks the child's temporal state, so that state follows a
    re-ID swap and restarts when the slot resets, like the slot's own.
    """
    if args is None:
        return None
    seg_mask_obj, norm_lm, mw, mh, _fn, other_norm_lm, is_crowded, stereo_bg_mask, segmentation_mode = args
    if str(segmentation_mode).strip().lower() not in ("accurate", "") or seg_mask_obj is None or norm_lm is None:
        return None
    if (mw, mh) != (320, 240):
        return None
    try:
        seg_view = seg_mask_obj.numpy_view()
    except Exception:
        return None
    if seg_view.ndim == 3:
        seg_view = seg_view[:, :, 0]
    return (
        slot.slot_index, seg_view, norm_lm, slot._unpack_other_lms(other_norm_lm), bool(is_crowded), stereo_bg_mask,
        slot.mask_builder.state_key,
    )


def compose_mask_jobs(
    mask_jobs: Optional[List[tuple]],
    width: int = 320,
    height: int = 240,
    out_buf: Optional[np.ndarray] = None,
    silhouette_process: Any = None,
) -> Optional[np.ndarray]:
    """
    Executes deferred per-slot silhouette build jobs off the pose thread and composes
    the unified 320x240 player_index_mask (0=bg, 1=P1, 2=P2).
    With a ready `SilhouetteProcess`, the "accurate" silhouettes are built in that child process,
    off the GIL the pose thread needs; anything it cannot take is built here as before.
    """
    if not mask_jobs:
        return None
    local_jobs = list(mask_jobs)
    if silhouette_process is not None and getattr(silhouette_process, "ready", False):
        remote = [(job, _remote_mask_item(job[0], job[2])) for job in mask_jobs]
        remote = [(job, item) for job, item in remote if item is not None]
        masks = silhouette_process.build([item for _, item in remote]) if remote else None
        if masks is not None:
            built = set()
            for (slot, pf, _args), mask in zip([job for job, _ in remote], masks, strict=False):
                if mask is None:
                    continue
                with slot._mask_lock:
                    pf.body_mask = mask
                    slot.person_lock.coasting.last_mask = mask.copy()
                built.add(id(pf))
            local_jobs = [job for job in mask_jobs if id(job[1]) not in built]
    for slot, pf, args in local_jobs:
        try:
            slot.execute_mask_job(pf, args)
        except Exception:
            pass
    players: List[Optional[PlayerFrame]] = [pf for _slot, pf, _args in mask_jobs]
    return compose_player_index_mask(players, width=width, height=height, out_buf=out_buf)


__all__ = [
    "AppearanceSignature",
    "_compare_hist_01",
    "compute_signature_similarity",
    "is_plausible_human_dancer",
    "explain_plausibility_rejection",
    "_pose_torso_geometry",
    "suppress_duplicate_poses",
    "extract_detection_features",
    "compute_bbox_iou",
    "LongTermIdentityProfile",
    "MultiPlayerAssociator",
    "PlayerFrame",
    "MultiPoseFrame",
    "SlotFrameContext",
    "SlotDetection",
    "PlayerSlotState",
    "compose_player_index_mask",
    "compose_mask_jobs",
]
