"""
Skalitz Tracking Engine — Core Pose Tracker Orchestrator.

100% backend-agnostic (zero `mediapipe`, zero `PySide6`, zero Win32 imports):
consumes neutral `RawPoseDetection` outputs from any injected `PoseBackend`
(e.g., `pose_backends.mediapipe.MediaPipePoseBackend`, or future ONNX/DirectML/CoreML)
and runs Hand Anchor Filtering, Adaptive Dynamic EMA Smoothing, Height Normalization,
Kinect v2 (Durango) 25-joint mapping, Stereo Depth, and 1P/2P Anti-Swap Re-ID.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace as dc_replace
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import cv2

from skalitz.logging_bridge import log_event, log_throttled
from skalitz.types import PoseBackend, RawPoseDetection
from skalitz.vision.body_mask import (
    MORPH_KERNEL_SMALL,
    MORPH_KERNEL_LARGE,
    extract_joints_2d,
    build_body_mask as _build_body_mask_geom,
)
from skalitz.kinematics.pose_filters import (
    NOSE, LEFT_EYE_INNER, LEFT_EYE, LEFT_EYE_OUTER,
    RIGHT_EYE_INNER, RIGHT_EYE, RIGHT_EYE_OUTER,
    LEFT_EAR, RIGHT_EAR, MOUTH_LEFT, MOUTH_RIGHT,
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST, LEFT_PINKY, RIGHT_PINKY,
    LEFT_INDEX, RIGHT_INDEX, LEFT_THUMB, RIGHT_THUMB,
    LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE,
    LEFT_ANKLE, RIGHT_ANKLE, LEFT_HEEL, RIGHT_HEEL,
    LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX,
    KINECT_CONNECTIONS, EXTREMITY_JOINTS, avg, lerp,
    HandAnchorFilter, AdaptiveSmoother, SkeletonCalibrator,
    CameraSpaceXTracker, CameraSpaceYTracker,
    apply_camera_space_translation, apply_camera_space_y_translation,
    apply_slot_snap,
)
from skalitz.vision.stereo_matcher import (
    StereoDepthEngine,
    STEREO_MODE_DISABLED,
    STEREO_MODE_SPARSE_METRIC,
    STEREO_MODE_FULL_DEPTH,
    PS4_STEREO_BASELINE_M,
    geometric_stereo_eye,
)
from skalitz.vision.person_lock import (
    InertialCoastingFilter,
    DancerIdentityLock,
    PersonLockController,
)
from skalitz.engine.player_slot import (
    PlayerFrame,
    MultiPoseFrame,
    PlayerSlotState,
    MultiPlayerAssociator,
    compose_player_index_mask,
    is_plausible_human_dancer,
    explain_plausibility_rejection,
    suppress_duplicate_poses,
)
from skalitz.vision.player_reid import StaticBackgroundRejector, compute_bbox_iou, extract_detection_features
from skalitz.engine.gpu_accelerator import get_gpu_accelerator, wants_mediapipe_gpu_delegate



def _landmark_height(lms: Any) -> float:
    """Vertical span of a pose's landmarks in normalised image units (0 when empty)."""
    if not lms:
        return 0.0
    ys = [float(p.y) for p in lms]
    return max(ys) - min(ys)


def _landmark_box(lms: Any, min_vis: float = 0.3) -> Optional[Tuple[float, float, float, float]]:
    """(x0, y0, x1, y1) of a pose's landmarks seen with at least `min_vis` (all of them if too few are)."""
    if not lms:
        return None
    pts = [p for p in lms if float(getattr(p, "visibility", 1.0)) >= min_vis]
    if len(pts) < 6:
        pts = list(lms)
    xs = [float(p.x) for p in pts]
    ys = [float(p.y) for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


# A pose this much inside another's box, and this much shorter, is a second pose on the same body
PARTIAL_POSE_INSIDE = 0.80
PARTIAL_POSE_HEIGHT = 0.80


def _partial_pose_inside(small: Any, big: Any) -> bool:
    """
    True when pose `small` lies inside pose `big` (PARTIAL_POSE_INSIDE of its box) and is clearly shorter.
    Seated or on the floor MediaPipe sometimes fits a second, smaller pose onto part of the dancer's body
    (the folded legs, say): its shoulders sit far from the dancer's, so the shoulder test misses it.
    """
    a, b = _landmark_box(small), _landmark_box(big)
    if a is None or b is None:
        return False
    ah, bh = a[3] - a[1], b[3] - b[1]
    area = max(1e-6, (a[2] - a[0]) * ah)
    if bh <= 1e-3 or ah > PARTIAL_POSE_HEIGHT * bh:
        return False
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / area >= PARTIAL_POSE_INSIDE

class _RemappedLandmark:
    """Lightweight normalized landmark remapped from Dynamic Body ROI crop back to full-frame [0..1]."""
    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, x: float, y: float, z: float, visibility: float, presence: float) -> None:
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility
        self.presence = presence


class _RemappedSegMask:
    """Lightweight wrapper presenting a full-frame pasted float32 segmentation map with `.numpy_view()`."""
    __slots__ = ("_arr",)

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def numpy_view(self) -> np.ndarray:
        return self._arr


@dataclass
class PendingRelayJob:
    """In-flight 1P MediaPipe Relay job awaiting FIFO completion in `finalize_relay_job`."""

    future: Any
    frame_bgr: np.ndarray
    frame_left: Optional[np.ndarray]
    sample_bgr: Optional[np.ndarray]
    primary_eye: str
    w: int
    h: int
    roi_box: Optional[Tuple[float, float, float, float]]
    dt_infer: Optional[float]
    now_perf: float
    capture_ts: Optional[float]
    t_infer_start: float
    is_acquiring_empty_room: bool
    # True for a pipelined 2P job: the future holds both players' crop results, not a frame's detections
    duo_crops: bool = False


class SkalitzTracker:
    """
    High-level Backend-Agnostic Pose Tracking Engine,
    supporting 1 or 2 simultaneous players with per-slot kinematic filters
    and long-term visual re-identification across crossovers and waltz turns.
    """

    # Native Kinect player segmentation mask resolution (320x240)
    MASK_INTERNAL_W = 320
    MASK_INTERNAL_H = 240
    # Maximum width fed into MediaPipe RGB conversion & segmentation tensor (aspect-preserving)
    INFER_MAX_W = 640
    INFER_MAX_W_2P = 640
    # "auto" quality feeds MediaPipe a fixed 480 px wide picture. A smaller one saves no time: the
    # pose detector and the landmark model resize their input to 224/256 px themselves, so shrinking
    # the picture under CPU load only threw detail away (measured on an i5-1334U: 640 px 69.4 ms,
    # 480 px 69.0 ms, 320 px 68.7 ms per pose).
    INFER_AUTO_W = 480
    # 2P, one dancer in view: how often the second-player probe runs, and how long the full 2P path
    # stays on after the probe sees someone (or after the second dancer was last tracked)
    SOLO_2P_PROBE_INTERVAL_S = 0.30
    SOLO_2P_JOIN_HOLD_S = 3.0
    # 3P/4P with 2+ dancers in view: the probe (the followed dancers painted grey) is what finds a newcomer;
    # its detection is added to the next SQUAD_SEED_FRAMES frames' candidates so the newcomer is acquired.
    # The whole-picture multi-pose search often misses a third or fourth person standing beside the others.
    SQUAD_SEED_FRAMES = 8
    # Game admission (2P-4P): the first dancer goes to the game at once; anyone joining while another is
    # in the game is tracked but kept out of it until they dance: ADMIT_MIN_S in view, wrists moving
    # ADMIT_ACTIVITY body units (relative to their own shoulders) over ADMIT_WINDOW_S, standing in place
    # (at most ADMIT_MAX_DRIFT body units over 1 s, so people walking past never qualify) and, on the
    # stereo PlayStation Camera, within ADMIT_MAX_DZ_M of a dancer already in the game. A dancer standing
    # still for OUT_STILL_S while another one dances leaves the game until they dance again: to stay in, wrist
    # and ankle motion together only need STAY_LEVEL (steps with the arms down, slow parts of a song count),
    # and frames where they are not seen (overlap coasting, a held lock) do not count as standing still.
    ADMIT_MIN_S = 1.5
    ADMIT_WINDOW_S = 3.0
    # Measured: a slow dance (arms opening and closing about once a second) scores 4.0-5.6 over the window,
    # someone standing still 1.6 at most (2.5 on the 3P/4P Lite crops)
    ADMIT_ACTIVITY = 3.2
    # Wrist motion is measured in body units (the larger of the shoulder width and a quarter of the body
    # height, so a bent or side-on body does not inflate it), smoothed over ACTIVITY_SMOOTH_S, sampled every
    # ACTIVITY_SAMPLE_S (so it does not grow with the frame rate), and each sample ignores the first
    # ACTIVITY_DEADBAND units (the landmark jitter of someone standing still, larger on the 3P/4P Lite crops)
    ACTIVITY_SMOOTH_S = 0.1
    ACTIVITY_SAMPLE_S = 0.4
    ACTIVITY_DEADBAND = 0.3
    ADMIT_MAX_DRIFT = 1.5
    ADMIT_MAX_DZ_M = 1.2
    ACTIVE_LEVEL = 3.0
    STAY_LEVEL = 1.5
    OUT_STILL_S = 15.0
    SOLO_2P_LEAVE_HOLD_S = 1.5
    # A slot counts as a dancer in view only with a real detection this recent (not coasting, not a
    # held identity lock): one dancer re-found in slot 2 while slot 1 still holds them is still one dancer
    SOLO_2P_FRESH_S = 0.30
    SOLO_2P_PROBE_CONFIRM = 2          # probes in a row that must see the second dancer
    SOLO_2P_MIN_HEIGHT_RATIO = 0.60    # second dancer's height vs the tallest body seen
    # A pose that was tracked, never moved, never joined the game and was lost marks its place as a still
    # ghost (an object the network reads as a person). For STATIC_GHOST_S the probe ignores a pose standing
    # there (within STATIC_GHOST_REACH shoulder widths, similar size) unless its wrists moved by
    # STATIC_GHOST_MOVE shoulder widths since the last probe saw it. 2026-12-25: a ghost seen while the
    # dancer stood still switched the song to the 2P path, dropped tracking to 13-22 frames/s for 5 s and
    # lost the real player's slot.
    STATIC_GHOST_S = 180.0
    STATIC_GHOST_REACH = 1.0
    STATIC_GHOST_MOVE = 0.35
    # The probe hides the followed dancer and runs num_poses=1 on the rest of the picture, and only
    # when something moved there since the last probe, or at least every SOLO_2P_PROBE_FORCE_S.
    SOLO_2P_PROBE_FORCE_S = 2.0
    SOLO_2P_PROBE_THUMB_W = 64
    SOLO_2P_PROBE_MOTION_LEVEL = 18     # grey levels a thumbnail pixel must change by
    SOLO_2P_PROBE_MOTION_FRAC = 0.004   # share of the thumbnail outside the dancer that must change
    SOLO_2P_PROBE_MAX_HIDE = 0.70       # never hide more than this share of the width
    # Low pose rate (1P): below LOW_FPS_ON poses/s for LOW_FPS_ON_HOLD_S the backend keeps following the
    # dancer through bigger frame-to-frame jumps; above LOW_FPS_OFF for LOW_FPS_OFF_HOLD_S it goes back.
    LOW_FPS_ON = 15.0
    LOW_FPS_OFF = 22.0
    LOW_FPS_ON_HOLD_S = 3.0
    LOW_FPS_OFF_HOLD_S = 10.0
    LOW_FPS_MIN_SWITCH_S = 20.0      # each switch rebuilds the landmarker, so never flap
    # Warm re-acquisition (1P): for WARM_REACQUIRE_S after the last real pose, a pose whose shoulders
    # appear within the radius (normalized picture units, growing with the time lost) of where they were
    # passes the tracking gate instead of the strict empty-room one.
    WARM_REACQUIRE_S = 6.0
    WARM_RADIUS_BASE = 0.20
    WARM_RADIUS_PER_S = 0.20
    WARM_RADIUS_MAX = 0.45
    # Idle (empty, still room): IDLE_AFTER_S after the last tracked dancer, and while the picture does not
    # change, the full-picture search runs IDLE_DETECT_HZ times a second instead of on every frame. Any
    # change in a 64 px thumbnail since the last search runs it on that very frame. The wait is longer than
    # WARM_REACQUIRE_S, so a dancer lost for a moment is searched for on every frame as before.
    IDLE_AFTER_S = 6.0
    IDLE_DETECT_HZ = 4.0
    # 3P/4P crop scheduling: any two tracked players' crops overlapping more than CB_CROSSOVER_IOU is a
    # crossover, which takes the full-picture search
    CB_CROSSOVER_IOU = 0.45
    _MORPH_KERNEL_SMALL = MORPH_KERNEL_SMALL
    _MORPH_KERNEL_LARGE = MORPH_KERNEL_LARGE

    _extract_joints_2d = staticmethod(extract_joints_2d)

    def __init__(
        self,
        model_path=None,
        detection_confidence=0.45,
        smoothing_alpha=0.75,
        target_height_m=1.75,
        cfg=None,
        model_variant=None,
        max_players=None,
        backend: Optional[PoseBackend] = None,
    ):
        self.cfg = dict(cfg) if cfg else {}
        self.model_variant = str(model_variant or self.cfg.get("pose_model", "full")).strip().lower()
        if self.model_variant not in ("full",):
            self.model_variant = "full"
        self.model_path = Path(model_path) if model_path else None

        raw_mp = max_players if max_players is not None else self.cfg.get("max_players", 1)
        self.max_players = max(1, min(4, int(raw_mp)))
        self.detection_confidence = float(detection_confidence)
        self.smoothing_alpha = float(smoothing_alpha)
        self.target_height_m = float(target_height_m)

        # Resolve quality controls (inference resolution mode + silhouette cutout mode)
        self.infer_quality_mode: str = "auto"
        self.segmentation_mode: str = "accurate"
        self._fixed_infer_max_w: int = self.INFER_AUTO_W
        self._apply_quality_settings(self.cfg)

        self._injected_backend = backend is not None
        self.backend: Optional[PoseBackend] = backend
        self.detector = None
        self._init_detector()

        self.slots = [
            PlayerSlotState(
                slot_index=i,
                smoothing_alpha=self.smoothing_alpha,
                target_height_m=self.target_height_m,
                cfg=self.cfg,
            )
            for i in range(4)
        ]
        self.associator = MultiPlayerAssociator(max_players=self.max_players)
        self.static_rejector = StaticBackgroundRejector(cfg=self.cfg)
        self.stereo_mode = str(self.cfg.get("stereo_mode", STEREO_MODE_SPARSE_METRIC)).strip().lower()
        self.stereo_engine = StereoDepthEngine(baseline_m=PS4_STEREO_BASELINE_M)

        self.start_time = time.time()
        self._start_perf = time.perf_counter()
        self.frame_index = 0
        self.last_timestamp_ms = 0
        self.last_infer_perf = None
        self._last_capture_ts = None
        self._pipeline_latency_ms_ema: Optional[float] = None
        self._infer_bgr = None
        self._infer_rgb = None
        self._low_light_lut: Optional[np.ndarray] = None
        self._low_light_gamma: float = 1.0
        self._luma_check_counter: int = 0
        # Parallel 2P/4P per-slot crop state (1P Stage Focus crop was removed)
        self._roi_box: Optional[Tuple[float, float, float, float]] = None
        self._active_roi_box: Optional[Tuple[float, float, float, float]] = None
        self._roi_miss_streak: int = 0
        self._roi_oversize_streak: int = 0
        self._slot_stage_rois: List[Optional[Tuple[float, float, float, float]]] = [None] * 4
        self._slot_roi_oversize: List[int] = [0] * 4
        self._parallel_2p_miss_cooldown: int = 0
        self._parallel_2p_partial_streak: int = 0
        # Low pose rate assist and warm re-acquisition (1P)
        self._pose_rate_ema: Optional[float] = None
        self._low_fps_since: Optional[float] = None
        self._high_fps_since: Optional[float] = None
        self._low_fps_last_switch: float = -1e9
        self._warm_anchor_1p: Optional[Tuple[float, float, float]] = None
        self._warm_anchors_mp: Dict[int, Tuple[float, float, float]] = {}
        self.warm_reacquires: int = 0
        # Turbo pipeline telemetry counters
        self.frames_parallel_2p: int = 0
        self.frames_checkerboard_4p: int = 0
        self.frames_fullframe: int = 0
        self.frames_relay_1p: int = 0
        self._duo_lane: int = 0
        # One buffer per relay job that can be in flight (= the backend's relay workers, resized on use)
        self._relay_rgb_ring: List[Optional[np.ndarray]] = [None, None]
        self._relay_bgr_ring: List[Optional[np.ndarray]] = [None, None]
        self._relay_ring_idx: int = 0
        # 2P with one dancer in view runs the fast relay path; the second-player probe (num_poses=2,
        # own thread, every SOLO_2P_PROBE_INTERVAL_S) switches to the full 2P path when someone joins
        self._duo_hold_until: float = 0.0
        self._squad_seed: List[Any] = []
        self._admission: List[Dict[str, Any]] = [self._new_admission() for _ in range(4)]
        # (time, x, y, shoulder width, game slot) of in-game players lost moments ago
        self._admit_ghosts: List[Tuple[float, float, float, float, Optional[int]]] = []
        # Still ghosts: [time last seen, x, y, shoulder width, wrists relative to the shoulders last seen]
        self._static_ghosts: List[List[Any]] = []
        # Game slots (2P-4P): the game's body id is its slot (TrackingId 1001 + slot), so a player keeps
        # one game slot while the engine moves them between its own slots
        self._game_slot_of: Dict[int, int] = {}
        self._game_hold: Dict[int, Tuple[float, Any]] = {}
        self._last_game_out: List[Any] = []
        self._last_live_game_slots: set = set()
        self._dup_since: Dict[Tuple[int, int], float] = {}
        # 1P relay: shrinks the picture inside a grey border while the dancer fills it (too close)
        self._close_pad_on: bool = False
        self._close_pad_streak: int = 0
        self._close_pad_lost_at: Optional[float] = None
        self._squad_seed_frames: int = 0
        self._solo_probe_future: Any = None
        self._solo_probe_next_ts: float = 0.0
        self._probe_last_run: float = 0.0
        self._probe_thumb: Optional[np.ndarray] = None
        # Which path 2P frames took since the last diagnostics line, and why the fast one was refused
        self._path_counts: Dict[str, int] = {"relay": 0, "duo": 0, "sync": 0, "probe_hits": 0, "probe_runs": 0, "probe_skips": 0, "idle_runs": 0, "idle_skips": 0}
        self._probe_streak = 0
        # Idle mode (empty, still room)
        self._room_empty_since: Optional[float] = None
        self._idle_last_run: float = -1e9
        self._idle_thumb: Optional[np.ndarray] = None
        self.idle_active: bool = False
        self._idle_decided_frame: Any = None
        self._idle_decided_skip: bool = False
        self._idle_decided_at: float = -1e9
        # 3P/4P: crop credit per slot (fair-share crop scheduling)
        self._slot_crop_credit: List[float] = [0.0, 0.0, 0.0, 0.0]
        # Relay timing since the last path_diagnostics(): time blocked waiting on MediaPipe
        # and time spent after it (filters, stereo, kinematics, IPC) per frame.
        self._relay_wait_ms_sum = 0.0
        self._relay_post_ms_sum = 0.0
        self._relay_timed = 0
        self._solo_block_reason: str = ""
        # Average CPU time of one tracked frame (MediaPipe + filters + IPC), read by the player slots
        self._infer_ms_ema: Optional[float] = None
        self._external_loop_timing = False
        self._target_fps: float = float(self.cfg.get("_target_fps", 60.0))
        self._source_width: int = int(self.cfg.get("_source_width", 0))

    def _apply_quality_settings(self, cfg: dict) -> bool:
        """
        Applies `infer_quality_mode` ('low' | 'auto' | 'high') and `segmentation_mode`
        ('fast' | 'accurate' | 'geometric') from config. Returns True if segmentation mode changed.
        """
        prev_seg = getattr(self, "segmentation_mode", "accurate")
        raw_seg = str(cfg.get("segmentation_mode", "accurate")).strip().lower()
        if raw_seg == "fast":
            self.segmentation_mode = "fast"
        elif raw_seg in ("geometric", "off", "false", "0"):
            self.segmentation_mode = "geometric"
        else:
            self.segmentation_mode = "accurate"

        self.low_end_mode = bool(cfg.get("low_end_mode", False))
        raw_q = str(cfg.get("infer_quality_mode", "auto")).strip().lower()
        if raw_q not in ("low", "auto", "high"):
            raw_q = "auto"
        self.infer_quality_mode = raw_q

        if self.low_end_mode:
            self._fixed_infer_max_w = 256
        elif raw_q == "low":
            self._fixed_infer_max_w = 320
        elif raw_q == "high":
            self._fixed_infer_max_w = int(cfg.get("infer_max_w", self.INFER_MAX_W))
        else:
            self._fixed_infer_max_w = self.INFER_AUTO_W

        return self.segmentation_mode != prev_seg

    # --- Backwards-compatible properties delegating to Slot 0 (Player 1) ---
    @property
    def hand_filter(self) -> HandAnchorFilter:
        return self.slots[0].hand_filter

    @property
    def smoother(self) -> AdaptiveSmoother:
        return self.slots[0].smoother

    @property
    def calibrator(self) -> SkeletonCalibrator:
        return self.slots[0].calibrator

    @property
    def camera_x_tracker(self) -> CameraSpaceXTracker:
        return self.slots[0].camera_x_tracker

    @property
    def person_lock(self) -> PersonLockController:
        return self.slots[0].person_lock

    @property
    def coasting_filter(self) -> InertialCoastingFilter:
        return self.slots[0].person_lock.coasting

    @property
    def identity_lock(self) -> DancerIdentityLock:
        return self.slots[0].person_lock.identity

    @property
    def last_norm_landmarks(self):
        return self.slots[0].last_norm_landmarks

    @last_norm_landmarks.setter
    def last_norm_landmarks(self, val):
        self.slots[0].last_norm_landmarks = val

    def _effective_segmentation_mode(self) -> str:
        """
        Resolves the active segmentation mode.
        - In 3P/4P with `auto_geometric_3p4p=True` and 3+ dancers in view, uses `'geometric'` to keep
          multi-player CPU load low, whatever `segmentation_mode` says: the neural silhouette costs
          ~3.4-5.5 ms of Python per player against ~0.6 ms for the anatomical one. With up to 2 in view
          the 1P/2P paths (and their neural silhouette) are used.
        - In Low-End PC / Eco Mode (1P/2P), uses `'fast'` (lightweight neural silhouette at
          160x120) so the player keeps a real body contour instead of a stick-figure mask.
        """
        seg_m = getattr(self, "segmentation_mode", "accurate")
        if (
            self.max_players >= 3
            and bool(self.cfg.get("auto_geometric_3p4p", True))
            and len(self._tracked_slot_indices()) >= 3
        ):
            return "geometric"
        if getattr(self, "low_end_mode", False):
            return "fast"
        return seg_m

    def _init_detector(self):
        eff_seg = self._effective_segmentation_mode()
        use_neural_seg = (eff_seg != "geometric")
        if self.backend is not None:
            if not self._injected_backend:
                self.backend.reconfigure(
                    max_players=self.max_players,
                    detection_confidence=self.detection_confidence,
                    use_segmentation=use_neural_seg,
                    infer_quality_mode=getattr(self, "infer_quality_mode", "auto"),
                    segmentation_mode=getattr(self, "segmentation_mode", "accurate"),
                    gpu_acceleration_enabled=wants_mediapipe_gpu_delegate(self.cfg),
                )
            self.detector = getattr(self.backend, "detector", self.backend)
            return

        from pose_backends import create_pose_backend
        self.backend = create_pose_backend(
            self.cfg,
            model_path=self.model_path,
            model_variant=self.model_variant,
            max_players=self.max_players,
            detection_confidence=self.detection_confidence,
            use_segmentation=use_neural_seg,
            infer_quality_mode=getattr(self, "infer_quality_mode", "auto"),
            segmentation_mode=getattr(self, "segmentation_mode", "accurate"),
            gpu_accelerator=get_gpu_accelerator(),
            use_lite_model=bool(getattr(self, "low_end_mode", False)),
        )
        if self.model_path is None and hasattr(self.backend, "model_path"):
            self.model_path = self.backend.model_path
        self.detector = getattr(self.backend, "detector", self.backend)

    def update_settings(
        self,
        smoothing_alpha=None,
        detection_confidence=None,
        target_height_m=None,
        cfg=None,
        max_players=None,
    ):
        reinit_needed = False
        if cfg is not None:
            self.cfg.update(cfg)
            self.static_rejector.cfg = self.cfg
            if self._apply_quality_settings(self.cfg):
                reinit_needed = True
            if "stereo_mode" in self.cfg:
                self.stereo_mode = str(self.cfg.get("stereo_mode", STEREO_MODE_SPARSE_METRIC)).strip().lower()
            if max_players is None and "max_players" in cfg:
                max_players = cfg["max_players"]

        if max_players is not None:
            new_mp = max(1, min(4, int(max_players)))
            if new_mp != self.max_players:
                self.max_players = new_mp
                self.associator.max_players = new_mp
                reinit_needed = True

        if smoothing_alpha is not None:
            self.smoothing_alpha = float(smoothing_alpha)
        if target_height_m is not None:
            self.target_height_m = float(target_height_m)

        for slot in self.slots:
            slot.update_config(
                smoothing_alpha=smoothing_alpha,
                target_height_m=target_height_m,
                cfg=self.cfg if cfg is not None else None,
            )

        if detection_confidence is not None and abs(self.detection_confidence - detection_confidence) > 0.02:
            self.detection_confidence = float(detection_confidence)
            reinit_needed = True

        if reinit_needed:
            eff_seg = self._effective_segmentation_mode()
            use_neural_seg = (eff_seg != "geometric")
            if self.backend is not None:
                self.backend.reconfigure(
                    max_players=self.max_players,
                    detection_confidence=self.detection_confidence,
                    use_segmentation=use_neural_seg,
                    infer_quality_mode=getattr(self, "infer_quality_mode", "auto"),
                    segmentation_mode=eff_seg,
                    gpu_acceleration_enabled=wants_mediapipe_gpu_delegate(self.cfg),
                )
                self.detector = getattr(self.backend, "detector", self.backend)
            else:
                self._init_detector()

    def recalibrate(self):
        self._warm_anchor_1p = None
        if hasattr(self, "_warm_anchors_mp"):
            self._warm_anchors_mp.clear()
        for slot in self.slots:
            slot.reset(reset_identity=True)
        self.associator.reset()
        self.static_rejector.reset()
        self.stereo_engine.reset_calibration()
        self._roi_box = None
        self._active_roi_box = None
        self._roi_miss_streak = 0
        self._roi_oversize_streak = 0
        self._slot_stage_rois = [None] * 4
        self._slot_roi_oversize = [0] * 4
        self._parallel_2p_miss_cooldown = 0

    def get_turbo_stats(self) -> dict:
        """Returns live 1P Relay & Parallel 2P usage ratios for session diagnostics."""
        total = max(1, int(self.frames_parallel_2p + self.frames_fullframe))
        return {
            "frames_parallel_2p": int(self.frames_parallel_2p),
            "frames_fullframe": int(self.frames_fullframe),
            "frames_relay_1p": int(self.frames_relay_1p),
            "parallel_2p_pct": round((self.frames_parallel_2p / float(total)) * 100.0, 1),
            "relay_1p_pct": round((self.frames_relay_1p / float(total)) * 100.0, 1),
        }

    def build_body_mask(self, norm_landmarks, width: int, height: int) -> np.ndarray:
        """Builds an anatomical silhouette mask from 33 MediaPipe pose landmarks."""
        return _build_body_mask_geom(norm_landmarks, width, height)

    # ------------------------------------------------------------------
    # Frame Pipeline Helpers (called per frame in process_frame_multi)
    # ------------------------------------------------------------------
    @staticmethod
    def _unpack_frame_input(frame_bgr, frame_left):
        """Normalizes dict/tuple/ndarray stereo inputs into (frame_bgr, frame_left)."""
        if isinstance(frame_bgr, dict):
            if frame_left is None:
                frame_left = frame_bgr.get("left_bgr")
            frame_bgr = frame_bgr.get("right_bgr")
        elif isinstance(frame_bgr, (tuple, list)) and len(frame_bgr) == 2:
            if frame_left is None:
                frame_left = frame_bgr[1]
            frame_bgr = frame_bgr[0]
        return frame_bgr, frame_left

    def report_loop_cpu_ms(self, loop_cpu_ms: float) -> None:
        """
        Takes the CPU time of one tracked frame from the pose worker (MediaPipe + stereo + filters +
        IPC, without camera waits or preview drawing) and keeps its average for the player slots.
        """
        self._external_loop_timing = True
        self._record_frame_cpu_ms(loop_cpu_ms)

    def _record_frame_cpu_ms(self, frame_ms: float) -> None:
        if self._infer_ms_ema is None:
            self._infer_ms_ema = float(frame_ms)
        else:
            self._infer_ms_ema = 0.85 * self._infer_ms_ema + 0.15 * float(frame_ms)

    def _get_active_body_luma_roi(self, ih: int, iw: int) -> Optional[Tuple[int, int, int, int]]:
        """
        Computes a tight pixel bounding box `(x0, y0, x1, y1)` inside the inference buffer
        covering the active 1P/2P dancer(s) so backlight auto-calibration measures the dancer's
        actual illumination instead of being fooled by bright windows or TVs in the background.
        """
        slots = getattr(self, "slots", None)
        if not slots:
            return None
        xs: List[float] = []
        ys: List[float] = []
        for slot in slots[: max(1, int(getattr(self, "max_players", 1)))]:
            norm_lm = getattr(slot, "last_norm_landmarks", None)
            if not norm_lm or len(norm_lm) < 25:
                continue
            for idx in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26):
                lm = norm_lm[idx]
                if min(float(getattr(lm, "visibility", 1.0)), float(getattr(lm, "presence", 1.0))) >= 0.30:
                    xs.append(max(0.0, min(1.0, float(lm.x))))
                    ys.append(max(0.0, min(1.0, float(lm.y))))
        if len(xs) < 4:
            return None

        rx0, ry0, rx1, ry1 = min(xs), min(ys), max(xs), max(ys)
        active_crop = getattr(self, "_active_roi_box", None)
        if active_crop is not None:
            cx0, cy0, cx1, cy1 = active_crop
            cw = max(1e-4, cx1 - cx0)
            ch = max(1e-4, cy1 - cy0)
            rx0 = max(0.0, min(1.0, (rx0 - cx0) / cw))
            ry0 = max(0.0, min(1.0, (ry0 - cy0) / ch))
            rx1 = max(0.0, min(1.0, (rx1 - cx0) / cw))
            ry1 = max(0.0, min(1.0, (ry1 - cy0) / ch))

        x0 = max(0, min(iw - 8, int(round(rx0 * iw))))
        y0 = max(0, min(ih - 8, int(round(ry0 * ih))))
        x1 = max(x0 + 8, min(iw, int(round(rx1 * iw))))
        y1 = max(y0 + 8, min(ih, int(round(ry1 * ih))))
        if (x1 - x0) < 16 or (y1 - y0) < 16:
            return None
        return (x0, y0, x1, y1)

    def _apply_low_light_gamma(self, img_rgb: np.ndarray, lut_already_applied: bool = False) -> np.ndarray:
        """
        Ultra-lightweight (< 0.15 ms) adaptive low-light & anti-backlight tonal LUT applied
        strictly to the downscaled MediaPipe inference buffer (never touches the user preview):
          - Measures both global frame luma and active dancer Body-ROI luma (1P/2P).
          - Detects both dark rooms (`body_luma < 60`) AND backlit scenes (bright window/TV behind
            a dark silhouette: `body_luma < 72` and `global_luma - body_luma >= 20`).
          - Applies shadow lift + soft highlight roll-off above 210 in backlight mode so bright
            windows do not clip while arms/legs become crisp for MediaPipe.
          - Zero-cost no-op (`lut is None`) in well-lit, balanced rooms.
        """
        ctr = getattr(self, "_luma_check_counter", 0)
        if ctr % 15 == 0 and not lut_already_applied:
            ih, iw = img_rgb.shape[:2]
            global_luma = float(img_rgb[::16, ::16, 1].mean())
            body_roi = self._get_active_body_luma_roi(ih, iw)
            if body_roi is not None:
                bx0, by0, bx1, by1 = body_roi
                body_luma = float(img_rgb[by0:by1:8, bx0:bx1:8, 1].mean())
            else:
                body_luma = global_luma

            is_backlit = (body_luma < 72.0) and ((global_luma - body_luma) >= 20.0)
            if is_backlit:
                # Lift dark backlit dancer shadows cleanly while preserving highlight headroom
                target_g = max(0.54, min(0.88, 0.54 + (body_luma / 72.0) * 0.34))
            elif body_luma < 60.0:
                target_g = max(0.58, min(0.92, 0.58 + (body_luma / 60.0) * 0.34))
            elif global_luma < 58.0:
                target_g = max(0.58, min(0.92, 0.58 + (global_luma / 58.0) * 0.34))
            else:
                target_g = 1.0

            prev_g = float(getattr(self, "_low_light_gamma", 1.0))
            prev_bl = bool(getattr(self, "_low_light_backlit", False))
            # Return immediately to identity (1.0) in well-lit rooms; smooth hysteresis inside dark/backlit regimes
            if target_g >= 0.99:
                smooth_g = 1.0
            elif prev_g < 0.99 and abs(target_g - prev_g) < 0.22:
                smooth_g = round(prev_g + 0.35 * (target_g - prev_g), 2)
            else:
                smooth_g = round(target_g, 2)
            if abs(smooth_g - prev_g) >= 0.03 or (is_backlit != prev_bl and smooth_g < 0.96):
                self._low_light_gamma = smooth_g
                self._low_light_backlit = is_backlit
                if smooth_g < 0.96:
                    vals = []
                    for i in range(256):
                        v = ((i / 255.0) ** smooth_g) * 255.0
                        if is_backlit and v > 210.0:
                            # Soft shoulder roll-off above 210 prevents bright windows from clipping
                            v = 210.0 + (v - 210.0) * 0.72
                        vals.append(min(255, int(round(v))))
                    self._low_light_lut = np.array(vals, dtype=np.uint8)
                else:
                    self._low_light_lut = None
        self._luma_check_counter = ctr + 1
        if not lut_already_applied:
            lut = getattr(self, "_low_light_lut", None)
            if lut is not None:
                cv2.LUT(img_rgb, lut, dst=img_rgb)
        return img_rgb

    @staticmethod
    def _compute_hysteresis_stage_box(
        norm_lm: Any,
        prev_box: Optional[Tuple[float, float, float, float]],
        oversize_streak: int,
        *,
        min_w: float = 0.46,
        min_h: float = 0.56,
        pad_x_min: float = 0.20,
        pad_y_min: float = 0.14,
        safe_margin_frac: float = 0.09,
        max_area_skip: float = 0.88,
    ) -> Tuple[Optional[Tuple[float, float, float, float]], int]:
        """
        Computes a quantized, rock-steady stage ROI `(rx0, ry0, rx1, ry1)` around `norm_lm`.
        Unlike a per-frame sliding crop (which resets MediaPipe RunningMode.VIDEO's internal
        ROI tracker and retriggers pose_detector.tflite), this box stays 100% FROZEN (0 px drift)
        as long as all visible landmarks remain inside its inner safe margin.
        """
        if not norm_lm or len(norm_lm) < 25:
            return None, 0

        xs = []
        ys = []
        for lm in norm_lm:
            vis = float(getattr(lm, "visibility", 1.0))
            pres = float(getattr(lm, "presence", 1.0))
            if min(vis, pres) >= 0.30:
                xs.append(max(0.0, min(1.0, float(lm.x))))
                ys.append(max(0.0, min(1.0, float(lm.y))))
        if len(xs) < 6:
            return None, 0

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        bw = max(0.08, max_x - min_x)
        bh = max(0.15, max_y - min_y)

        # Ideal generous athletic box (never clips fast swings, kicks, jumps, or floor squats)
        pad_x = max(pad_x_min, bw * 0.52)
        pad_y = max(pad_y_min, bh * 0.28)
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        target_w = min(1.0, max(min_w, bw + 2.0 * pad_x))
        target_h = min(1.0, max(min_h, bh + 2.0 * pad_y))
        ideal_x0 = max(0.0, min(1.0 - target_w, cx - 0.5 * target_w))
        ideal_y0 = max(0.0, min(1.0 - target_h, cy - 0.5 * target_h))
        ideal_x1 = min(1.0, ideal_x0 + target_w)
        ideal_y1 = 1.0 if max_y >= 0.65 else min(1.0, ideal_y0 + target_h)
        ideal_area = max(1e-4, (ideal_x1 - ideal_x0) * (ideal_y1 - ideal_y0))

        # Hysteresis hold: freeze previous box completely while dancer stays comfortably inside
        if prev_box is not None:
            px0, py0, px1, py1 = prev_box
            pw = max(1e-4, px1 - px0)
            ph = max(1e-4, py1 - py0)
            mx = pw * safe_margin_frac
            my = ph * safe_margin_frac
            inside_x = (min_x >= px0 + mx or px0 <= 0.002) and (max_x <= px1 - mx or px1 >= 0.998)
            inside_y = (min_y >= py0 + my or py0 <= 0.002) and (max_y <= py1 - my or py1 >= 0.998)
            if inside_x and inside_y:
                prev_area = pw * ph
                if prev_area > ideal_area * 2.15:
                    oversize_streak += 1
                else:
                    oversize_streak = 0
                if oversize_streak < 45:
                    if prev_area >= max_area_skip:
                        return None, 0
                    return prev_box, oversize_streak

        # Quantize box to 2% grid steps for clean integer snapping and stability
        q = 0.02
        qx0 = max(0.0, math.floor(ideal_x0 / q) * q)
        qy0 = max(0.0, math.floor(ideal_y0 / q) * q)
        qx1 = min(1.0, math.ceil(ideal_x1 / q) * q)
        qy1 = 1.0 if ideal_y1 >= 0.98 else min(1.0, math.ceil(ideal_y1 / q) * q)
        if (qx1 - qx0) * (qy1 - qy0) >= max_area_skip:
            return None, 0
        return (qx0, qy0, qx1, qy1), 0

    def _compute_dynamic_body_roi(self) -> Optional[Tuple[float, float, float, float]]:
        """1P Stage Focus crop was removed; always runs full-frame to preserve full camera FOV."""
        self._roi_box = None
        self._roi_oversize_streak = 0
        return None

    def _compute_parallel_2p_crops(self) -> Optional[List[Tuple[float, float, float, float]]]:
        """
        Returns 2 hysteresis-stabilized per-player crop boxes for Parallel 2P MediaPipe inference
        when both players are actively tracked, non-coasting, and horizontally well-separated.
        Returns None to fall back transparently to full-frame `num_poses=2` during acquisition,
        crossovers, or close overlap.
        """
        if self.max_players < 2 or not bool(self.cfg.get("parallel_2p_enabled", True)):
            return None
        if not hasattr(self.backend, "detect_video_crops") or not self._crops_ready():
            return None
        if getattr(self, "_parallel_2p_miss_cooldown", 0) > 0:
            self._parallel_2p_miss_cooldown -= 1
            return None
        if getattr(self.associator, "was_crowded", False):
            return None

        if self.max_players == 2:
            pair = [0, 1]
        else:
            # 3P/4P: this path serves exactly 2 dancers in view, and not while a third is being acquired
            pair = self._tracked_slot_indices()
            if len(pair) != 2:
                return None
        s0, s1 = self.slots[pair[0]], self.slots[pair[1]]
        if (
            not s0.is_currently_tracked
            or not s1.is_currently_tracked
            or s0.last_norm_landmarks is None
            or s1.last_norm_landmarks is None
            or len(s0.last_norm_landmarks) < 25
            or len(s1.last_norm_landmarks) < 25
        ):
            self._slot_stage_rois = [None] * 4
            self._slot_roi_oversize = [0] * 4
            return None

        # Check horizontal shoulder separation to stay on full-frame during crossovers/hugs
        cx0 = 0.5 * (float(s0.last_norm_landmarks[LEFT_SHOULDER].x) + float(s0.last_norm_landmarks[RIGHT_SHOULDER].x))
        cx1 = 0.5 * (float(s1.last_norm_landmarks[LEFT_SHOULDER].x) + float(s1.last_norm_landmarks[RIGHT_SHOULDER].x))
        if abs(cx0 - cx1) < 0.20:
            return None

        boxes: List[Tuple[float, float, float, float]] = []
        for idx, slot in zip(pair, (s0, s1), strict=True):
            box, ov = self._compute_hysteresis_stage_box(
                slot.last_norm_landmarks,
                self._slot_stage_rois[idx],
                self._slot_roi_oversize[idx],
                min_w=0.38,
                min_h=0.56,
                pad_x_min=0.14,
                pad_y_min=0.14,
                safe_margin_frac=0.08,
                max_area_skip=0.95,
            )
            self._slot_stage_rois[idx] = box
            self._slot_roi_oversize[idx] = ov
            if box is None:
                return None
            boxes.append(box)
        boxes = self._split_duo_boxes(boxes, (s0.last_norm_landmarks, s1.last_norm_landmarks))
        if boxes is None:
            return None

        # Reject parallel crops if the two crop boxes overlap heavily (crossover imminent)
        a, b = boxes[0], boxes[1]
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            area_a = max(1e-4, (a[2] - a[0]) * (a[3] - a[1]))
            area_b = max(1e-4, (b[2] - b[0]) * (b[3] - b[1]))
            iou = inter / max(1e-4, area_a + area_b - inter)
            if iou > self.CB_CROSSOVER_IOU:
                return None

        return boxes

    # Partner rescue (2P and elastic 3P/4P with two dancers): when the whole-picture search finds one of two
    # tracked dancers (two people close together read as one), the found body is painted over and the other
    # one is searched in a crop where they were last seen
    RESCUE_PAD_X = 0.10
    RESCUE_PAD_Y = 0.08
    RESCUE_MIN_W = 0.30
    RESCUE_MIN_H = 0.50
    RESCUE_MIN_GAP = 0.5        # the rescued pose's shoulders must be this many shoulder widths from the found one
    _BODY_SEGMENTS = ((11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 25), (25, 27),
                      (24, 26), (26, 28), (11, 12), (23, 24), (15, 19), (16, 20), (27, 31), (28, 32))

    def _rescue_lost_partner(self, frame_bgr: Any, timestamp_ms: int, result: Any) -> Any:
        """Returns `result` plus the missing one of two tracked dancers when a masked crop finds them."""
        try:
            if (self.max_players < 2 or not bool(self.cfg.get("partner_rescue_enabled", True))
                    or self.backend is None or not hasattr(self.backend, "detect_video_crops") or not self._crops_ready()):
                return result
            dets = list(result or [])
            if len(dets) != 1 or frame_bgr is None:
                return result
            tracked = [i for i in self._tracked_slot_indices() if self.slots[i].last_norm_landmarks is not None]
            if len(tracked) != 2:
                return result
            found_lms = dets[0].norm_landmarks
            found = self._shoulder_centre(found_lms)
            last = [self._shoulder_centre(self.slots[i].last_norm_landmarks) for i in tracked]
            if found is None or any(c is None for c in last):
                return result
            dist = [math.hypot(found[0] - c[0], found[1] - c[1]) for c in last]
            owner = 0 if dist[0] <= dist[1] else 1
            missing_idx, missing_c = tracked[1 - owner], last[1 - owner]
            sh = max(found[2], missing_c[2], 1e-3)
            if math.hypot(found[0] - missing_c[0], found[1] - missing_c[1]) < self.RESCUE_MIN_GAP * sh:
                return result      # they were on the same spot: nobody else to look for
            h, w = frame_bgr.shape[:2]
            box = self._rescue_box(self.slots[missing_idx].last_norm_landmarks)
            if box is None:
                return result
            buf = getattr(self, "_rescue_buf", None)
            if buf is None or buf.shape != frame_bgr.shape:
                buf = np.empty_like(frame_bgr)
                self._rescue_buf = buf
            np.copyto(buf, frame_bgr)
            thick = max(6, int(0.75 * found[2] * w))
            pts = {}
            for k in range(min(33, len(found_lms))):
                lm = found_lms[k]
                if min(float(getattr(lm, "visibility", 1.0)), float(getattr(lm, "presence", 1.0))) >= 0.3:
                    pts[k] = (int(float(lm.x) * w), int(float(lm.y) * h))
            for a, b in self._BODY_SEGMENTS:
                if a in pts and b in pts:
                    cv2.line(buf, pts[a], pts[b], (114, 114, 114), thick)
            torso = [pts[k] for k in (11, 12, 24, 23) if k in pts]
            if len(torso) == 4:
                cv2.fillConvexPoly(buf, np.array(torso, np.int32), (114, 114, 114))
            if 0 in pts:
                cv2.circle(buf, pts[0], max(4, int(0.6 * found[2] * w)), (114, 114, 114), -1)
            if getattr(self.backend, "supports_bgr_crops", False) is True:
                crop_out = self.backend.detect_video_crops(buf, timestamp_ms, [box], max_crop_w=256, src_is_bgr=True,
                                                           slot_indices=[missing_idx])
            else:
                crop_out = self.backend.detect_video_crops(cv2.cvtColor(buf, cv2.COLOR_BGR2RGB), timestamp_ms, [box],
                                                           slot_indices=[missing_idx])
            if not crop_out or crop_out[0][0] is None:
                return result
            det, snapped = crop_out[0]
            r_nlm, r_seg = self._remap_crop_detection(det.norm_landmarks, det.segmentation_mask, snapped)
            got = self._shoulder_centre(r_nlm)
            if got is None or math.hypot(got[0] - found[0], got[1] - found[1]) < self.RESCUE_MIN_GAP * sh:
                return result
            self._path_counts["rescue"] = self._path_counts.get("rescue", 0) + 1
            log_throttled("partner_rescue", "INFO", "TRACKING_2P",
                          f"P{missing_idx + 1} re-found beside P{tracked[owner] + 1} with a masked crop "
                          f"(two dancers close together read as one).", interval_s=10.0)
            return dets + [RawPoseDetection(world_landmarks=det.world_landmarks, norm_landmarks=r_nlm,
                                            segmentation_mask=r_seg)]
        except Exception as exc:
            log_throttled("partner_rescue_err", "WARN", "TRACKING_2P", f"Partner rescue skipped: {exc}", interval_s=30.0)
            return result

    def _rescue_box(self, lms: Any) -> Optional[Tuple[float, float, float, float]]:
        pts = [(float(lm.x), float(lm.y)) for lm in lms
               if min(float(getattr(lm, "visibility", 1.0)), float(getattr(lm, "presence", 1.0))) >= 0.3]
        if len(pts) < 6:
            return None
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, x1 = min(xs) - self.RESCUE_PAD_X, max(xs) + self.RESCUE_PAD_X
        y0, y1 = min(ys) - self.RESCUE_PAD_Y, max(ys) + self.RESCUE_PAD_Y
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        bw, bh = max(x1 - x0, self.RESCUE_MIN_W), max(y1 - y0, self.RESCUE_MIN_H)
        x0, x1 = max(0.0, cx - bw / 2), min(1.0, cx + bw / 2)
        y0, y1 = max(0.0, cy - bh / 2), min(1.0, cy + bh / 2)
        if x1 - x0 < 0.1 or y1 - y0 < 0.1:
            return None
        return (x0, y0, x1, y1)

    DUO_SPLIT_MARGIN = 0.03  # each 2P crop may reach this far past the line between the two dancers

    @staticmethod
    def _split_duo_boxes(boxes: List[Tuple[float, float, float, float]], lms_pair: Tuple[Any, Any]) -> Optional[List[Tuple[float, float, float, float]]]:
        """
        Cuts two side-by-side 2P crops at the line halfway between the dancers (plus DUO_SPLIT_MARGIN).
        The stage box pads each side by half the body width, so two dancers a normal distance apart got
        crops overlapping past the crossover limit and the frame went to the slow full-picture search,
        which cannot see dancers far from the camera. A crop never cuts into its own dancer's landmarks.
        When the dancers' own extents overlap the boxes come back as they were.
        """
        ext = []
        for lms in lms_pair:
            xs = [float(lm.x) for lm in lms if min(float(getattr(lm, "visibility", 1.0)), float(getattr(lm, "presence", 1.0))) >= 0.30]
            if len(xs) < 6:
                return list(boxes)
            ext.append((max(0.0, min(xs)), min(1.0, max(xs))))
        left, right = (0, 1) if ext[0][0] + ext[0][1] <= ext[1][0] + ext[1][1] else (1, 0)
        gap_lo, gap_hi = ext[left][1], ext[right][0]
        if gap_hi <= gap_lo:
            return list(boxes)  # hands overlapping: no line to cut at, the overlap limit decides
        mid = round(0.5 * (gap_lo + gap_hi) / 0.02) * 0.02
        m = SkalitzTracker.DUO_SPLIT_MARGIN
        out = list(boxes)
        lb, rb = out[left], out[right]
        out[left] = (lb[0], lb[1], max(min(lb[2], mid + m), min(1.0, gap_lo + 0.02)), lb[3])
        out[right] = (min(max(rb[0], mid - m), max(0.0, gap_hi - 0.02)), rb[1], rb[2], rb[3])
        return out

    def _compute_checkerboard_crops(
        self,
    ) -> Optional[Tuple[List[int], List[Tuple[float, float, float, float]], List[int]]]:
        """
        Staggered crop scheduler for 3P/4P: 2 crops per frame on the 2 MediaPipe workers, shared out
        fairly, so every player gets the same rate of real updates; the others hold for that tick via
        inertial projection.
        Returns `(infer_slot_indices, infer_boxes, hold_slot_indices)` or `None` for full-frame.
        """
        if self.max_players < 3 or not bool(self.cfg.get("checkerboard_4p_enabled", True)):
            return None
        if not hasattr(self.backend, "detect_video_crops") or not self._crops_ready():
            return None
        if getattr(self, "_parallel_2p_miss_cooldown", 0) > 0:
            self._parallel_2p_miss_cooldown -= 1
            return None

        active_slots = self.slots[: self.max_players]
        tracked_indices = [
            idx
            for idx, sl in enumerate(active_slots)
            if (
                sl.is_currently_tracked
                and sl.last_norm_landmarks is not None
                and len(sl.last_norm_landmarks) >= 25
            )
        ]
        # Require at least 3 tracked dancers to enter checkerboard steady-state;
        # periodically run full-frame discovery every 30 frames if room isn't full yet.
        if len(tracked_indices) < 3:
            self._slot_stage_rois = [None] * 4
            self._slot_roi_oversize = [0] * 4
            return None
        if len(tracked_indices) < self.max_players and (self.frame_index % 30 == 0 or self._squad_seed_frames > 0):
            return None

        # Fair share: every frame each tracked slot earns 2/n of a crop, the two with the most credit are
        # inferred and pay 1 each, so all get the same rate and none waits more than 2 frames. Each crop
        # has its own landmarker, so neighbours may share a batch. Two tracked crops overlapping more than
        # CB_CROSSOVER_IOU is a crossover and takes the full-picture search. The old fixed pairs fell back
        # to that search whenever a pair's crops touched (IoU > 0.28), which in 3P starved the two players
        # standing close of crop updates.
        boxes: Dict[int, Tuple[float, float, float, float]] = {}
        for idx in tracked_indices:
            box, ov = self._compute_hysteresis_stage_box(
                active_slots[idx].last_norm_landmarks,
                self._slot_stage_rois[idx],
                self._slot_roi_oversize[idx],
                min_w=0.26,
                min_h=0.52,
                pad_x_min=0.09,
                pad_y_min=0.12,
                safe_margin_frac=0.07,
                max_area_skip=0.95,
            )
            self._slot_stage_rois[idx] = box
            self._slot_roi_oversize[idx] = ov
            if box is None:
                return None
            boxes[idx] = box

        for i_pos, ia in enumerate(tracked_indices):
            for ib in tracked_indices[i_pos + 1:]:
                if compute_bbox_iou(boxes[ia], boxes[ib]) > self.CB_CROSSOVER_IOU:
                    return None

        credit = self._slot_crop_credit
        share = 2.0 / float(len(tracked_indices))
        for idx in range(len(credit)):
            if idx in boxes:
                credit[idx] = min(2.0, credit[idx] + share)
            else:
                credit[idx] = 1.0   # a player found again gets a crop on the next frame
        infer_indices = sorted(tracked_indices, key=lambda i: (-credit[i], i))[:2]
        for idx in infer_indices:
            credit[idx] -= 1.0
        hold_indices = [idx for idx in range(self.max_players) if idx not in infer_indices]
        infer_boxes: List[Tuple[float, float, float, float]] = [boxes[idx] for idx in infer_indices]
        return infer_indices, infer_boxes, hold_indices

    def _remap_crop_detection(self, norm_lm, seg_obj, roi_box: Tuple[float, float, float, float]):
        """Remaps cropped MediaPipe 2D landmarks & neural segmentation mask back to full-frame coords."""
        rx0, ry0, rx1, ry1 = roi_box
        rw = max(1e-4, rx1 - rx0)
        rh = max(1e-4, ry1 - ry0)
        remapped_lm = [
            _RemappedLandmark(
                x=rx0 + float(lm.x) * rw,
                y=ry0 + float(lm.y) * rh,
                z=float(lm.z),
                visibility=float(getattr(lm, "visibility", 1.0)),
                presence=float(getattr(lm, "presence", 1.0)),
            )
            for lm in norm_lm
        ]

        remapped_seg = seg_obj
        seg_mode = getattr(self, "segmentation_mode", "accurate")
        if seg_mode == "geometric":
            remapped_seg = None
        elif seg_obj is not None:
            try:
                seg_view = seg_obj.numpy_view()
                if seg_view.ndim == 3:
                    seg_view = seg_view[:, :, 0]
                if seg_mode == "fast":
                    mw, mh = PlayerSlotState.FAST_MASK_W, PlayerSlotState.FAST_MASK_H
                else:
                    mw, mh = self.MASK_INTERNAL_W, self.MASK_INTERNAL_H
                full_prob = np.zeros((mh, mw), dtype=np.float32)
                if 0.0 <= rx0 and rx1 <= 1.0 and 0.0 <= ry0 and ry1 <= 1.0:
                    x0 = max(0, min(mw - 1, int(round(rx0 * mw))))
                    x1 = max(x0 + 1, min(mw, int(round(rx1 * mw))))
                    y0 = max(0, min(mh - 1, int(round(ry0 * mh))))
                    y1 = max(y0 + 1, min(mh, int(round(ry1 * mh))))
                    patch = cv2.resize(seg_view, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                    full_prob[y0:y1, x0:x1] = patch
                else:
                    # Box reaching past the picture (zoomed-out relay): scale the whole map, keep what lies inside
                    px0, py0 = int(round(rx0 * mw)), int(round(ry0 * mh))
                    pw = max(1, int(round((rx1 - rx0) * mw)))
                    ph = max(1, int(round((ry1 - ry0) * mh)))
                    patch = cv2.resize(seg_view, (pw, ph), interpolation=cv2.INTER_LINEAR)
                    fx0, fy0 = max(0, px0), max(0, py0)
                    fx1, fy1 = min(mw, px0 + pw), min(mh, py0 + ph)
                    if fx1 > fx0 and fy1 > fy0:
                        full_prob[fy0:fy1, fx0:fx1] = patch[fy0 - py0:fy1 - py0, fx0 - px0:fx1 - px0]
                remapped_seg = _RemappedSegMask(full_prob)
            except Exception:
                remapped_seg = seg_obj

        return remapped_lm, remapped_seg

    def _prepare_inference_buffer(
        self,
        frame_bgr,
        *,
        dst_rgb: Optional[np.ndarray] = None,
        dst_bgr: Optional[np.ndarray] = None,
        isolated_dst: bool = False,
    ):
        """
        Pre-downscales raw (un-mirrored) BGR frame into pre-allocated RGB buffer for MediaPipe,
        applying Dynamic Body ROI cropping (1P) or peripheral ROI attenuation. Returns full-frame
        `sample_bgr` for appearance sampling.
        When `dst_rgb` (and optional `dst_bgr`) are supplied (e.g. 1P Relay ring slots), writes
        directly into those target buffers to avoid a second full-frame `np.copyto`.
        """
        h, w = frame_bgr.shape[:2]
        if self.max_players >= 2:
            if getattr(self, "low_end_mode", False):
                max_infer_w = min(320, int(self.cfg.get("infer_max_w_2p", self.INFER_MAX_W_2P)))
            elif getattr(self, "infer_quality_mode", "auto") == "low":
                max_infer_w = min(480, int(self.cfg.get("infer_max_w_2p", self.INFER_MAX_W_2P)))
            else:
                max_infer_w = int(self.cfg.get("infer_max_w_2p", self.INFER_MAX_W_2P))
        else:
            max_infer_w = int(getattr(self, "_fixed_infer_max_w", self.cfg.get("infer_max_w", self.INFER_MAX_W)))

        self._roi_box = None
        self._active_roi_box = None
        src_bgr = frame_bgr

        sh, sw = src_bgr.shape[:2]
        gpu_acc = get_gpu_accelerator()
        is_luma_probe_frame = (getattr(self, "_luma_check_counter", 0) % 15 == 0)
        fused_lut = None if is_luma_probe_frame else getattr(self, "_low_light_lut", None)
        target_rgb = dst_rgb if (isolated_dst or dst_rgb is not None) else self._infer_rgb
        target_bgr = dst_bgr if (isolated_dst or dst_bgr is not None) else self._infer_bgr
        if sw > max_infer_w:
            infer_w = max_infer_w
            infer_h = max(180, (int(round(sh * (infer_w / float(sw)))) // 2) * 2)
            need_bgr = True
            # Mild downscale (< 1.5x) uses faster INTER_LINEAR (~2x faster than INTER_AREA with identical BlazePose accuracy)
            interp = cv2.INTER_LINEAR if (sw / float(infer_w)) < 1.5 else cv2.INTER_AREA
            out_bgr, out_rgb, _ = gpu_acc.preprocess_for_inference(
                src_bgr,
                infer_w,
                infer_h,
                gamma_lut=fused_lut,
                dst_bgr=target_bgr if need_bgr else None,
                dst_rgb=target_rgb,
                need_bgr=need_bgr,
                interpolation=interp,
            )
            if not isolated_dst and dst_bgr is None:
                self._infer_bgr = out_bgr
            self._infer_rgb = out_rgb
            sample_bgr = out_bgr
        else:
            _, out_rgb, _ = gpu_acc.preprocess_for_inference(
                src_bgr,
                sw,
                sh,
                gamma_lut=fused_lut,
                dst_bgr=None,
                dst_rgb=target_rgb,
                need_bgr=False,
            )
            self._infer_rgb = out_rgb
            sample_bgr = frame_bgr

        self._apply_low_light_gamma(self._infer_rgb, lut_already_applied=(fused_lut is not None))

        # Peripheral ROI attenuation in 1-Player full-frame mode, only while the dancer's pose is live:
        # once tracking has dropped the lock keeps its identity but the dancer may be standing anywhere
        # (e.g. walked up to the PC at the side), so the whole picture must reach MediaPipe at full brightness.
        if self.max_players == 1 and self.slots[0].last_norm_landmarks is not None:
            self.slots[0].person_lock.apply_pre_inference_roi(self._infer_rgb)

        return sample_bgr

    def _next_monotonic_timestamp(self, capture_ts: Optional[float] = None) -> tuple[int, Optional[float], float]:
        """Advances strictly monotonic VIDEO-mode timestamp in ms and returns (ts_ms, dt_infer, now_perf).
        When real hardware capture_ts is provided, uses the true inter-capture delta for kinematic dt_infer
        to eliminate 60Hz-camera vs ~34Hz-inference temporal aliasing (2x velocity sawtooth).
        """
        self.frame_index += 1
        now_perf = time.perf_counter()
        dt_infer = (now_perf - self.last_infer_perf) if self.last_infer_perf is not None else None
        self.last_infer_perf = now_perf

        if capture_ts is not None:
            if self._last_capture_ts is not None:
                dt_cap = float(capture_ts) - self._last_capture_ts
                if 0.004 <= dt_cap <= 0.25:
                    dt_infer = dt_cap
            self._last_capture_ts = float(capture_ts)

        now_ms = int((now_perf - self._start_perf) * 1000)
        timestamp_ms = max(now_ms, self.frame_index)
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = timestamp_ms
        return timestamp_ms, dt_infer, now_perf

    def _extract_valid_candidates(
        self,
        result,
        w: int,
        h: int,
        roi_box: Optional[Tuple[float, float, float, float]] = None,
        acquiring: bool = False,
        warm_anchor: Optional[Tuple[float, float, float]] = None,
    ):
        """Filters backend pose detections through plausibility gate and 2P Pose NMS (remapping ROI crops to full-frame).

        `warm_anchor` `(x, y, radius)`: while re-acquiring a 1P dancer lost moments ago, a pose whose
        shoulders lie within `radius` of `(x, y)` is judged by the tracking gate, not the empty-room one.
        """
        if isinstance(result, list):
            world_list = [d.world_landmarks for d in result]
            norm_list = [d.norm_landmarks for d in result]
            seg_list = [d.segmentation_mask for d in result]
        else:
            world_list = list(result.pose_world_landmarks) if getattr(result, "pose_world_landmarks", None) else []
            norm_list = list(result.pose_landmarks) if getattr(result, "pose_landmarks", None) else []
            seg_list = list(result.segmentation_masks) if getattr(result, "segmentation_masks", None) else []

        candidates = []
        raw_pose_count = min(len(world_list), len(norm_list))
        for idx in range(raw_pose_count):
            w_lm = world_list[idx]
            n_lm = norm_list[idx]
            if w_lm and n_lm:
                # Never fall back to another player's segmentation mask (seg_list[0]); use None to
                # trigger clean per-player anatomical mask fallback if MediaPipe omitted a mask.
                seg_obj = seg_list[idx] if idx < len(seg_list) else None
                if roi_box is not None:
                    n_lm, seg_obj = self._remap_crop_detection(n_lm, seg_obj, roi_box)
                    norm_list[idx] = n_lm
                    if idx < len(seg_list):
                        seg_list[idx] = seg_obj
                eff_acquiring = acquiring
                if acquiring and warm_anchor is not None:
                    if isinstance(warm_anchor, list):
                        if any(self._is_near_warm_anchor(n_lm, wa) for wa in warm_anchor):
                            eff_acquiring = False
                    elif self._is_near_warm_anchor(n_lm, warm_anchor):
                        eff_acquiring = False
                is_plausible, score = is_plausible_human_dancer(
                    n_lm, w, h, acquiring=eff_acquiring, seg_mask_obj=seg_obj
                )
                if is_plausible:
                    candidates.append((score, (w_lm, n_lm, seg_obj)))

        candidates.sort(key=lambda c: c[0], reverse=True)
        if self.max_players >= 2 and len(candidates) > 1:
            # 3P/4P: more candidates than dancers seen just now take the stricter same-torso test, so a
            # second pose MediaPipe puts on one person is not acquired as a new player
            expected = None
            if self.max_players >= 3:
                expected = sum(self._slot_freshly_detected(s) for s in self.slots[: self.max_players])
            candidates, nms_suppressed = suppress_duplicate_poses(
                candidates, max_players=self.max_players, expected_players=expected
            )
            if nms_suppressed > 0:
                log_throttled(
                    "2p_nms_dup",
                    "INFO",
                    "TRACKING_2P",
                    f"Pose NMS suppressed {nms_suppressed} duplicate detection(s) (raw={raw_pose_count}, kept={len(candidates)}).",
                    interval_s=3.0,
                )

        if len(candidates) > 0:
            candidates, static_suppressed = self.static_rejector.filter_candidates(
                candidates, max_players=self.max_players
            )
            if static_suppressed > 0:
                log_throttled(
                    "static_ghost_suppressed",
                    "INFO",
                    "TRACKING",
                    f"StaticBackgroundRejector suppressed {static_suppressed} static/excluded background ghost(s).",
                    interval_s=4.0,
                )

        # In 1P mode take top 1; in 2P mode pass ALL NMS-filtered candidates to MultiPlayerAssociator
        valid_dets = [c[1] for c in (candidates[:1] if self.max_players == 1 else candidates)]
        return valid_dets, raw_pose_count, norm_list, seg_list

    # -------------------------------------------------------------------------
    # Low pose rate assist & warm re-acquisition (1P)
    # -------------------------------------------------------------------------
    def _crops_ready(self) -> bool:
        """False while the backend's per-player crop detectors are still being built in the background:
        the frame then takes the whole-picture search instead of a crop that would come back empty."""
        ready = getattr(self.backend, "crops_ready", None)
        return True if ready is None else bool(ready())

    def _update_low_fps_assist(self, dt_infer: Optional[float], now_perf: float) -> None:
        """Follows the 1P pose rate and switches the backend's low-FPS thresholds with hysteresis."""
        backend = self.backend
        if backend is None or not hasattr(backend, "set_low_fps_tracking"):
            return
        if not bool(self.cfg.get("low_fps_tracking_assist", True)):
            if getattr(backend, "low_fps_tracking", False):
                backend.set_low_fps_tracking(False)
                self.detector = getattr(backend, "detector", backend)
            return
        if dt_infer is None or not (0.004 <= float(dt_infer) <= 1.0):
            return
        rate = 1.0 / float(dt_infer)
        ema = getattr(self, "_pose_rate_ema", None)
        ema = rate if ema is None else (0.92 * ema + 0.08 * rate)
        self._pose_rate_ema = ema
        active = bool(getattr(backend, "low_fps_tracking", False))
        if not active:
            self._high_fps_since = None
            if ema < self.LOW_FPS_ON:
                if self._low_fps_since is None:
                    self._low_fps_since = now_perf
            else:
                self._low_fps_since = None
            want_switch = (
                self._low_fps_since is not None and (now_perf - self._low_fps_since) >= self.LOW_FPS_ON_HOLD_S
            )
        else:
            self._low_fps_since = None
            if ema > self.LOW_FPS_OFF:
                if self._high_fps_since is None:
                    self._high_fps_since = now_perf
            else:
                self._high_fps_since = None
            want_switch = (
                self._high_fps_since is not None and (now_perf - self._high_fps_since) >= self.LOW_FPS_OFF_HOLD_S
            )
        if not want_switch or (now_perf - self._low_fps_last_switch) < self.LOW_FPS_MIN_SWITCH_S:
            return
        self._low_fps_last_switch = now_perf
        self._low_fps_since = None
        self._high_fps_since = None
        if backend.set_low_fps_tracking(not active):
            self.detector = getattr(backend, "detector", backend)
            log_throttled(
                "1p_low_fps_assist",
                "INFO",
                "TRACKING_1P",
                (
                    f"Low pose rate ({ema:.1f} poses/s): following the dancer through bigger jumps between frames."
                    if not active
                    else f"Pose rate recovered ({ema:.1f} poses/s): normal tracking thresholds restored."
                ),
                interval_s=1.0,
            )

    @staticmethod
    def _shoulder_center(norm_lm) -> Optional[Tuple[float, float]]:
        """Midpoint of the shoulders (or hips) in normalized picture coordinates, if visible."""
        for a, b in ((11, 12), (23, 24)):
            if norm_lm is None or len(norm_lm) <= b:
                return None
            la, lb = norm_lm[a], norm_lm[b]
            if min(float(getattr(la, "visibility", 1.0)), float(getattr(lb, "visibility", 1.0))) >= 0.30:
                return ((float(la.x) + float(lb.x)) * 0.5, (float(la.y) + float(lb.y)) * 0.5)
        return None

    def _remember_warm_anchor(self, norm_lm, now_perf: float, slot_idx: int = 0) -> None:
        c = self._shoulder_center(norm_lm)
        if c is not None:
            entry = (c[0], c[1], float(now_perf))
            if slot_idx == 0:
                self._warm_anchor_1p = entry
            anchors = getattr(self, "_warm_anchors_mp", None)
            if anchors is None:
                anchors = {}
                self._warm_anchors_mp = anchors
            anchors[int(slot_idx)] = entry

    def _warm_reacquire_anchor(self, now_perf: float) -> Optional[Tuple[float, float, float]]:
        """`(x, y, radius)` around where the 1P dancer was last seen, while that is recent enough."""
        anchor = getattr(self, "_warm_anchor_1p", None)
        if anchor is None or not bool(self.cfg.get("warm_reacquire_enabled", True)):
            return None
        gap = float(now_perf) - anchor[2]
        if gap < 0.0 or gap > self.WARM_REACQUIRE_S:
            if gap > self.WARM_REACQUIRE_S:
                self._warm_anchor_1p = None
            return None
        radius = min(self.WARM_RADIUS_MAX, self.WARM_RADIUS_BASE + self.WARM_RADIUS_PER_S * gap)
        return (anchor[0], anchor[1], radius)

    def _warm_reacquire_anchors_mp(self, now_perf: float) -> Optional[List[Tuple[float, float, float]]]:
        """Active warm re-acquire anchors across all 2P-4P slots (so a floor dropout in PS4 4P recovers cleanly)."""
        if not bool(self.cfg.get("warm_reacquire_enabled", True)):
            return None
        anchors = getattr(self, "_warm_anchors_mp", None)
        if not anchors:
            return None
        active: List[Tuple[float, float, float]] = []
        expired: List[int] = []
        for slot_i, (ax, ay, ts) in list(anchors.items()):
            gap = float(now_perf) - ts
            if gap < 0.0 or gap > self.WARM_REACQUIRE_S:
                if gap > self.WARM_REACQUIRE_S:
                    expired.append(slot_i)
                continue
            radius = min(self.WARM_RADIUS_MAX, self.WARM_RADIUS_BASE + self.WARM_RADIUS_PER_S * gap)
            active.append((ax, ay, radius))
        for slot_i in expired:
            anchors.pop(slot_i, None)
        return active or None

    def _is_near_warm_anchor(self, norm_lm, warm_anchor: Tuple[float, float, float]) -> bool:
        c = self._shoulder_center(norm_lm)
        if c is None:
            return False
        # Anisotropic vertical tolerance (dy * 0.35): dropping straight from standing to the floor
        # stays inside the dancer's column, while distant background objects remain gated out.
        dx = c[0] - warm_anchor[0]
        dy = (c[1] - warm_anchor[1]) * 0.35
        return math.hypot(dx, dy) <= warm_anchor[2]

    def _note_warm_reacquire(self, norm_lm, w: int, h: int, seg_obj, now_perf: float) -> None:
        """Counts and logs a re-acquisition that the strict empty-room gate would have refused."""
        anchor = getattr(self, "_warm_anchor_1p", None)
        if anchor is None:
            return
        strict_ok, _ = is_plausible_human_dancer(norm_lm, w, h, acquiring=True, seg_mask_obj=seg_obj)
        if strict_ok:
            return
        self.warm_reacquires += 1
        log_throttled(
            "1p_warm_reacquire",
            "INFO",
            "TRACKING_1P",
            f"Dancer picked up again near where they were lost {float(now_perf) - anchor[2]:.1f}s ago "
            f"(warm re-acquisitions: {self.warm_reacquires}).",
            interval_s=3.0,
        )

    def _handle_no_detections(
        self,
        active_slots,
        raw_pose_count: int,
        norm_list,
        dt_infer: Optional[float],
        w: int,
        h: int,
        acquiring: bool = False,
        seg_list=None,
    ) -> List[Optional[PlayerFrame]]:
        """Handles coasting and drop diagnostics when no plausible detections are present."""
        players_out: List[Optional[PlayerFrame]] = [None] * self.max_players
        if self.max_players == 1 and raw_pose_count > 0:
            seg0 = seg_list[0] if (seg_list and len(seg_list) > 0) else None
            reason = (
                explain_plausibility_rejection(norm_list[0], w, h, acquiring=acquiring, seg_mask_obj=seg0)
                if norm_list
                else "empty"
            )
            log_throttled(
                "1p_plaus_reject",
                "INFO",
                "TRACKING_1P",
                f"Pose detected by MediaPipe (raw={raw_pose_count}) rejected by plausibility gate ({reason}).",
                interval_s=3.0,
            )

        crowded_fallback = self.max_players >= 2 and self.associator.was_crowded
        for s_idx, slot in enumerate(active_slots):
            was_tracked_1p = (
                self.max_players == 1
                and slot.person_lock.coasting.last_joints_3d is not None
            )
            pf_miss = slot.handle_missing(
                dt=dt_infer,
                frame_w=w,
                frame_h=h,
                is_crowded=crowded_fallback,
                is_two_player=(self.max_players >= 2),
            )
            players_out[s_idx] = pf_miss
            if was_tracked_1p and pf_miss is None:
                dt_ms = round((dt_infer or 0.0) * 1000.0, 1)
                log_throttled(
                    "1p_drop",
                    "WARN",
                    "TRACKING_1P",
                    f"1P tracking dropped after coasting (raw_poses={raw_pose_count}, dt={dt_ms}ms).",
                    interval_s=2.5,
                )
        return players_out

    def _dispatch_two_players(
        self,
        active_slots,
        valid_dets,
        raw_pose_count: int,
        frame_bgr,
        frame_left,
        sample_bgr,
        dt_infer: Optional[float],
        now_perf: float,
        w: int,
        h: int,
        primary_eye: str,
        rectified_stereo: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        defer_mask: bool = False,
        direct_slot_dets: Optional[Dict[int, Tuple[Any, Any, Any]]] = None,
        staggered_hold_slots: Optional[set] = None,
    ) -> List[Optional[PlayerFrame]]:
        """Associates detections to persistent 2..4P slots with Long-Term Identity Memory."""
        players_out: List[Optional[PlayerFrame]] = [None] * self.max_players
        eff_seg_mode = self._effective_segmentation_mode()
        shared_luma_cache: dict[str, Optional[np.ndarray]] = {"snap": None, "gray": None}

        # Fast path for Checkerboard 2+2 ticks: each inferred crop maps directly to its own slot,
        # while the alternating 1–2 slots hold smoothly for 1 tick without losing tracking.
        if direct_slot_dets is not None:
            hold_set = staggered_hold_slots or set()
            prev_crowded = getattr(self.associator, "last_crowded_slots", [False] * self.max_players)
            for s_idx, slot in enumerate(active_slots):
                s_crowded = bool(prev_crowded[s_idx]) if s_idx < len(prev_crowded) else False
                if s_idx in direct_slot_dets:
                    w_lm, n_lm, seg_obj = direct_slot_dets[s_idx]
                    # Keep identity profile position/velocity warm during checkerboard ticks
                    feats = extract_detection_features(sample_bgr, n_lm)
                    if feats is not None:
                        slot.identity_profile.update(
                            *feats, is_crowded=s_crowded, dt=slot.elapsed_dt(dt_infer), now=now_perf
                        )
                    other_nlms = [
                        (direct_slot_dets[oi][1] if oi in direct_slot_dets else active_slots[oi].last_norm_landmarks)
                        for oi in range(len(active_slots))
                        if oi != s_idx
                    ]
                    other_nlms = [lm for lm in other_nlms if lm is not None]
                    players_out[s_idx] = slot.process_detection(
                        world_lm=w_lm,
                        norm_lm=n_lm,
                        seg_mask_obj=seg_obj,
                        frame_bgr=frame_bgr,
                        frame_left=frame_left,
                        stereo_engine=self.stereo_engine,
                        stereo_mode=self.stereo_mode,
                        extract_joints_2d_fn=self._extract_joints_2d,
                        build_body_mask_fn=self.build_body_mask,
                        dt_infer=dt_infer,
                        w=w,
                        h=h,
                        enforce_single_person_gate=False,
                        sample_bgr=sample_bgr,
                        primary_eye=primary_eye,
                        other_norm_lms=other_nlms,
                        is_crowded=s_crowded,
                        infer_ms_ema=self._infer_ms_ema,
                        pipeline_latency_ms=self._pipeline_latency_ms_ema,
                        rectified_stereo=rectified_stereo,
                        defer_mask=defer_mask,
                        segmentation_mode=eff_seg_mode,
                        shared_luma_cache=shared_luma_cache,
                        multi_player_mode=True,
                    )
                elif s_idx in hold_set:
                    players_out[s_idx] = slot.handle_missing(
                        dt=dt_infer,
                        frame_w=w,
                        frame_h=h,
                        is_crowded=s_crowded,
                        is_two_player=True,
                        is_staggered_hold=True,
                    )
                else:
                    players_out[s_idx] = slot.handle_missing(
                        dt=dt_infer,
                        frame_w=w,
                        frame_h=h,
                        is_crowded=s_crowded,
                        is_two_player=True,
                    )
            return players_out

        assignments, is_crowded = self.associator.match(
            slots=active_slots,
            detections_norm_lm=[d[1] for d in valid_dets],
            sample_bgr=sample_bgr,
            dt=dt_infer,
            now=now_perf,
        )
        if self.max_players >= 3:
            assignments = self._keep_newcomers_off_tracked(active_slots, assignments, valid_dets)
        crowded_slots = getattr(self.associator, "last_crowded_slots", [is_crowded] * len(active_slots))
        if self.associator.last_swap_audit_triggered:
            log_throttled(
                "2p_swap_audit",
                "INFO",
                "TRACKING_2P",
                "Post-Separation Re-ID Audit corrected a player identity swap.",
                interval_s=2.0,
            )

        for s_idx, slot in enumerate(active_slots):
            s_crowded = bool(crowded_slots[s_idx]) if s_idx < len(crowded_slots) else is_crowded
            if s_idx in assignments:
                d_idx = assignments[s_idx]
                w_lm, n_lm, seg_obj = valid_dets[d_idx]
                other_nlms = [
                    (
                        valid_dets[assignments[oi]][1]
                        if oi in assignments
                        else active_slots[oi].last_norm_landmarks
                    )
                    for oi in range(len(active_slots))
                    if oi != s_idx
                ]
                other_nlms = [lm for lm in other_nlms if lm is not None]
                players_out[s_idx] = slot.process_detection(
                    world_lm=w_lm,
                    norm_lm=n_lm,
                    seg_mask_obj=seg_obj,
                    frame_bgr=frame_bgr,
                    frame_left=frame_left,
                    stereo_engine=self.stereo_engine,
                    stereo_mode=self.stereo_mode,
                    extract_joints_2d_fn=self._extract_joints_2d,
                    build_body_mask_fn=self.build_body_mask,
                    dt_infer=dt_infer,
                    w=w,
                    h=h,
                    enforce_single_person_gate=False,
                    sample_bgr=sample_bgr,
                    primary_eye=primary_eye,
                    other_norm_lms=other_nlms,
                    is_crowded=s_crowded,
                    infer_ms_ema=self._infer_ms_ema,
                    pipeline_latency_ms=self._pipeline_latency_ms_ema,
                    rectified_stereo=rectified_stereo,
                    defer_mask=defer_mask,
                    segmentation_mode=eff_seg_mode,
                    shared_luma_cache=shared_luma_cache,
                    multi_player_mode=(self.max_players >= 2),
                )
            else:
                was_active = slot.identity_profile.active
                pf_miss = slot.handle_missing(
                    dt=dt_infer,
                    frame_w=w,
                    frame_h=h,
                    is_crowded=s_crowded,
                    is_two_player=True,
                )
                players_out[s_idx] = pf_miss
                if pf_miss is not None and pf_miss.coasting and s_crowded:
                    log_throttled(
                        f"2p_crowd_coast_p{s_idx + 1}",
                        "INFO",
                        "TRACKING_2P",
                        f"Player {s_idx + 1} entered overlap coasting (raw_poses={raw_pose_count}, kept={len(valid_dets)}, crowded={s_crowded}).",
                        interval_s=2.5,
                    )
                elif was_active and pf_miss is None:
                    log_throttled(
                        f"2p_drop_p{s_idx + 1}",
                        "WARN",
                        "TRACKING_2P",
                        f"Player {s_idx + 1} tracking dropped after coasting (raw_poses={raw_pose_count}, kept={len(valid_dets)}, crowded={s_crowded}).",
                        interval_s=2.5,
                    )
        return players_out

    def process_frame_multi(
        self,
        frame_bgr,
        frame_left=None,
        primary_eye: str = "right",
        capture_ts: Optional[float] = None,
        on_pose_ready: Optional[Any] = None,
        offload_mask: bool = False,
    ) -> MultiPoseFrame:
        """
        Processes a BGR camera frame (or stereo pair) for 1 or 2 simultaneous players.
        Returns a MultiPoseFrame containing per-slot PlayerFrames, tracked_mask bitmask (bit 0 = P1, bit 1 = P2),
        and a combined 320x240 player_index_mask (0=bg, 1=P1, 2=P2).
        When `on_pose_ready(players_out, tracked_mask)` is provided, it is invoked immediately
        after 3D kinematics/body25 finish and BEFORE 320x240 silhouette mask construction.
        When `offload_mask=True`, mask construction is deferred as thread-safe jobs in
        `MultiPoseFrame.pending_mask_jobs` so `AsyncBridgeImageWorker` builds them off the pose thread.
        """
        frame_bgr, frame_left = self._unpack_frame_input(frame_bgr, frame_left)
        if frame_bgr is None or not hasattr(frame_bgr, "shape"):
            return MultiPoseFrame(players=[], tracked_mask=0, player_index_mask=None)
        h, w = frame_bgr.shape[:2]

        t_infer_start = time.perf_counter()
        timestamp_ms, dt_infer, now_perf = self._next_monotonic_timestamp(capture_ts=capture_ts)
        if self.max_players >= 2:
            self._path_counts["sync"] += 1

        active_slots = self.slots[: self.max_players]
        is_acquiring_empty_room = all(not s.is_currently_tracked for s in active_slots)

        t_det_start = time.perf_counter()
        used_parallel_2p = False
        used_checkerboard_4p = False
        direct_slot_dets: Optional[dict[int, Tuple[Any, Any, Any]]] = None
        staggered_hold_slots: Optional[set] = None
        prepared_full_buf = False
        sample_bgr = frame_bgr
        result: Any = []
        idle_skip = self.backend is not None and is_acquiring_empty_room and self._idle_skip_search(frame_bgr, now_perf)
        if self.max_players >= 3 and self.backend is not None and not idle_skip:
            n_tracked = len(self._tracked_slot_indices())
            if 3 <= n_tracked < self.max_players:
                # Squad with room for one more: the probe (followed dancers painted grey) looks for them
                self._collect_probe(now_perf, n_tracked)
                self._maybe_probe_second_player(frame_bgr, timestamp_ms, now_perf, is_bgr=True)
        seed_plan = self._seed_crop_plan() if (self.max_players >= 2 and not idle_skip) else None
        if idle_skip:
            result = []
        elif seed_plan is not None:
            seed_boxes, seed_indices = seed_plan
            self._active_roi_box = None
            crop_out = self.backend.detect_video_crops(
                frame_bgr, timestamp_ms, seed_boxes, max_crop_w=256, src_is_bgr=True, slot_indices=seed_indices
            )
            result = []
            for det_slot, snapped_box in crop_out:
                if det_slot is not None:
                    r_nlm, r_seg = self._remap_crop_detection(det_slot.norm_landmarks, det_slot.segmentation_mask, snapped_box)
                    result.append(RawPoseDetection(world_landmarks=det_slot.world_landmarks, norm_landmarks=r_nlm, segmentation_mask=r_seg))
            used_parallel_2p = True
            self._path_counts["seed"] = self._path_counts.get("seed", 0) + 1
        elif self.backend is not None:
            cb_plan = self._compute_checkerboard_crops() if self.max_players >= 3 else None
            if cb_plan is not None:
                infer_indices, infer_boxes, hold_indices = cb_plan
                if getattr(self.backend, "supports_bgr_crops", False) is True:
                    self._active_roi_box = None
                    crop_out = self.backend.detect_video_crops(
                        frame_bgr,
                        timestamp_ms,
                        infer_boxes,
                        max_crop_w=256,
                        src_is_bgr=True,
                        slot_indices=infer_indices,
                    )
                else:
                    sample_bgr = self._prepare_inference_buffer(frame_bgr)
                    prepared_full_buf = True
                    crop_out = self.backend.detect_video_crops(
                        self._infer_rgb,
                        timestamp_ms,
                        infer_boxes,
                        slot_indices=infer_indices,
                    )

                direct_map: dict[int, Tuple[Any, Any, Any]] = {}
                for s_idx, (det_slot, snapped_box) in zip(infer_indices, crop_out, strict=False):
                    if det_slot is not None:
                        r_nlm, r_seg = self._remap_crop_detection(
                            det_slot.norm_landmarks, det_slot.segmentation_mask, snapped_box
                        )
                        direct_map[s_idx] = (det_slot.world_landmarks, r_nlm, r_seg)

                if direct_map:
                    if len(direct_map) < len(infer_indices):
                        self._parallel_2p_miss_cooldown = 4
                    direct_slot_dets = direct_map
                    staggered_hold_slots = set(hold_indices)
                    used_checkerboard_4p = True
                else:
                    self._parallel_2p_miss_cooldown = 4
                    self._slot_stage_rois = [None] * 4
                    self._slot_roi_oversize = [0] * 4

            p2_crops = self._compute_parallel_2p_crops() if (not used_checkerboard_4p and self.max_players >= 2) else None
            if p2_crops is not None:
                if getattr(self.backend, "supports_bgr_crops", False) is True:
                    # Slice native HD BGR crops directly into pre-allocated 256px slot buffers
                    # (skips full-frame 640px resize + BGR2RGB conversion completely!)
                    self._active_roi_box = None
                    crop_out = self.backend.detect_video_crops(
                        frame_bgr,
                        timestamp_ms,
                        p2_crops,
                        max_crop_w=256,
                        src_is_bgr=True,
                    )
                else:
                    sample_bgr = self._prepare_inference_buffer(frame_bgr)
                    prepared_full_buf = True
                    crop_out = self.backend.detect_video_crops(self._infer_rgb, timestamp_ms, p2_crops)

                valid_crop_pairs = [(det_slot, s_box) for det_slot, s_box in crop_out if det_slot is not None]
                if len(crop_out) == 2 and len(valid_crop_pairs) == 2:
                    self._parallel_2p_partial_streak = 0
                    remapped_parallel: List[RawPoseDetection] = []
                    for det_slot, snapped_box in valid_crop_pairs:
                        r_nlm, r_seg = self._remap_crop_detection(
                            det_slot.norm_landmarks, det_slot.segmentation_mask, snapped_box
                        )
                        remapped_parallel.append(
                            RawPoseDetection(
                                world_landmarks=det_slot.world_landmarks,
                                norm_landmarks=r_nlm,
                                segmentation_mask=r_seg,
                            )
                        )
                    result = remapped_parallel
                    used_parallel_2p = True
                elif len(valid_crop_pairs) >= 1 and self._parallel_2p_partial_streak < 1:
                    # Partial miss (e.g. 1 player stepped outside crop): keep valid detections on THIS
                    # frame to avoid a ~55 ms synchronous double-inference spike, let the missing slot
                    # coast for 1 tick (16 ms), and schedule full-frame discovery on the NEXT frame.
                    self._parallel_2p_partial_streak += 1
                    self._parallel_2p_miss_cooldown = 4
                    self._slot_stage_rois = [None] * 4
                    self._slot_roi_oversize = [0] * 4
                    remapped_partial: List[RawPoseDetection] = []
                    for det_slot, snapped_box in valid_crop_pairs:
                        r_nlm, r_seg = self._remap_crop_detection(
                            det_slot.norm_landmarks, det_slot.segmentation_mask, snapped_box
                        )
                        remapped_partial.append(
                            RawPoseDetection(
                                world_landmarks=det_slot.world_landmarks,
                                norm_landmarks=r_nlm,
                                segmentation_mask=r_seg,
                            )
                        )
                    result = remapped_partial
                    used_parallel_2p = True
                else:
                    # Both crops missed or 2nd consecutive partial miss -> synchronous full-frame fallback
                    self._parallel_2p_partial_streak = 0
                    self._parallel_2p_miss_cooldown = 4
                    self._slot_stage_rois = [None] * 4
                    self._slot_roi_oversize = [0] * 4
            if not used_parallel_2p and not used_checkerboard_4p:
                if not prepared_full_buf:
                    sample_bgr = self._prepare_inference_buffer(frame_bgr)
                    prepared_full_buf = True
                result = self.backend.detect_video(self._infer_rgb, timestamp_ms)
                result = self._rescue_lost_partner(frame_bgr, timestamp_ms, result)
        else:
            sample_bgr = self._prepare_inference_buffer(frame_bgr)
        get_gpu_accelerator().record_inference_time((time.perf_counter() - t_det_start) * 1000.0)

        if idle_skip:
            pass
        elif used_checkerboard_4p:
            self.frames_checkerboard_4p += 1
        elif used_parallel_2p:
            self.frames_parallel_2p += 1
        else:
            self.frames_fullframe += 1

        return self._finalize_detections(
            result=result,
            frame_bgr=frame_bgr,
            frame_left=frame_left,
            sample_bgr=sample_bgr,
            primary_eye=primary_eye,
            w=w,
            h=h,
            roi_box=(None if (used_parallel_2p or used_checkerboard_4p) else self._active_roi_box),
            dt_infer=dt_infer,
            now_perf=now_perf,
            capture_ts=capture_ts,
            t_infer_start=t_infer_start,
            is_acquiring_empty_room=is_acquiring_empty_room,
            on_pose_ready=on_pose_ready,
            offload_mask=offload_mask,
            direct_slot_dets=direct_slot_dets,
            staggered_hold_slots=staggered_hold_slots,
        )

    def prepare_relay_job(
        self,
        frame_bgr,
        frame_left=None,
        primary_eye: str = "right",
        capture_ts: Optional[float] = None,
    ) -> Optional[PendingRelayJob]:
        """
        Phase 1 of 1P 2-Worker Pipelined Relay: runs fast ROI/RGB preprocessing into a
        ping-pong buffer and immediately dispatches MediaPipe inference to Worker A or B.
        Returns `PendingRelayJob` for FIFO finalization, or `None` if relay is unavailable.
        """
        if self.backend is None or not hasattr(self.backend, "submit_video_relay"):
            return None
        frame_bgr, frame_left = self._unpack_frame_input(frame_bgr, frame_left)
        if frame_bgr is None or not hasattr(frame_bgr, "shape"):
            return None
        # 3P/4P is elastic: up to 2 dancers in view it takes the 1P/2P paths below; with 3+ in view the
        # synchronous path runs the squad crops.
        if self.max_players >= 3 and len(self._tracked_slot_indices()) >= 3:
            return None
        if self.max_players >= 2 and not self._solo_2p_relay_allowed():
            return self._prepare_duo_crop_job(frame_bgr, frame_left, primary_eye, capture_ts)
        # Idle: a frame that skips its search goes to the sync path (process_frame_multi), which finishes it
        if all(not s.is_currently_tracked for s in self.slots[: self.max_players]) and self._idle_skip_search(
            frame_bgr, time.perf_counter()
        ):
            return None
        h, w = frame_bgr.shape[:2]

        t_infer_start = time.perf_counter()
        # Write directly into the rotating ring buffers (zero extra np.copyto!) so the next frame's
        # `_prepare_inference_buffer` never overwrites a frame still in flight.
        ring_n = max(2, min(4, int(getattr(self.backend, "relay_worker_count", 2) or 2)))
        if len(self._relay_rgb_ring) != ring_n:
            self._relay_rgb_ring = [None] * ring_n
            self._relay_bgr_ring = [None] * ring_n
            self._relay_ring_idx = 0
        ring_idx = self._relay_ring_idx % ring_n
        self._relay_ring_idx = (ring_idx + 1) % ring_n
        sample_bgr = self._prepare_inference_buffer(
            frame_bgr,
            dst_rgb=self._relay_rgb_ring[ring_idx],
            dst_bgr=self._relay_bgr_ring[ring_idx],
            isolated_dst=True,
        )
        ring_buf = self._infer_rgb
        self._relay_rgb_ring[ring_idx] = ring_buf
        if sample_bgr is not frame_bgr:
            self._relay_bgr_ring[ring_idx] = sample_bgr
        timestamp_ms, dt_infer, now_perf = self._next_monotonic_timestamp(capture_ts=capture_ts)
        pad_box = self._close_pad_box(now_perf)
        if pad_box is not None:
            self._pad_into_border(ring_buf)

        fut = self.backend.submit_video_relay(ring_buf, timestamp_ms)
        if fut is None:
            return None
        if self.max_players >= 2:
            self._path_counts["relay"] += 1
            if pad_box is None:  # the probe reads frame coordinates; nobody else fits beside a dancer this close
                self._maybe_probe_second_player(ring_buf, timestamp_ms, now_perf)
            else:
                self._path_counts["close_pad"] = self._path_counts.get("close_pad", 0) + 1

        active_slots = self.slots[: self.max_players]
        is_acquiring_empty_room = all(not s.is_currently_tracked for s in active_slots)
        return PendingRelayJob(
            future=fut,
            frame_bgr=frame_bgr,
            frame_left=frame_left,
            sample_bgr=sample_bgr,
            primary_eye=primary_eye,
            w=w,
            h=h,
            roi_box=pad_box if pad_box is not None else self._active_roi_box,
            dt_infer=dt_infer,
            now_perf=now_perf,
            capture_ts=capture_ts,
            t_infer_start=t_infer_start,
            is_acquiring_empty_room=is_acquiring_empty_room,
        )

    # Dancer too close (taller than CLOSE_PAD_ON_H of the picture for CLOSE_PAD_FRAMES relay frames): the
    # relay shrinks the picture inside a grey border of CLOSE_PAD of its size on each side, so head and feet
    # are back in view for MediaPipe. Off below CLOSE_PAD_OFF_H; after a loss it stays on CLOSE_PAD_LOST_S.
    CLOSE_PAD = 0.25
    CLOSE_PAD_ON_H = 1.15
    CLOSE_PAD_OFF_H = 0.95
    CLOSE_PAD_FRAMES = 3
    CLOSE_PAD_LOST_S = 1.5
    CLOSE_PAD_MIN_ON_S = 1.0  # each switch rescales the picture and MediaPipe must find the dancer again

    def _close_pad_box(self, now: float) -> Optional[Tuple[float, float, float, float]]:
        """The relay's padded box in frame coordinates (beyond 0-1), or None for the plain picture."""
        if not bool(self.cfg.get("close_dancer_padding", False)):
            self._close_pad_on = False
            return None
        heights = [_landmark_height(s.last_norm_landmarks) for s in self.slots[: self.max_players]
                   if s.is_currently_tracked and s.last_norm_landmarks is not None]
        if heights:
            self._close_pad_lost_at = None
            tallest = max(heights)
            if not self._close_pad_on:
                self._close_pad_streak = self._close_pad_streak + 1 if tallest >= self.CLOSE_PAD_ON_H else 0
                if self._close_pad_streak >= self.CLOSE_PAD_FRAMES:
                    self._close_pad_on = True
                    self._close_pad_since = now
                    self._close_pad_streak = 0
                    log_throttled("close_pad_on", "INFO", "TRACKING",
                                  "Dancer very close to the camera: showing MediaPipe a zoomed-out picture.",
                                  interval_s=20.0)
            elif tallest < self.CLOSE_PAD_OFF_H and now - getattr(self, "_close_pad_since", now) >= self.CLOSE_PAD_MIN_ON_S:
                self._close_pad_on = False
        elif self._close_pad_on:
            if self._close_pad_lost_at is None:
                self._close_pad_lost_at = now
            elif now - self._close_pad_lost_at > self.CLOSE_PAD_LOST_S:
                self._close_pad_on = False
                self._close_pad_lost_at = None
        if not self._close_pad_on:
            return None
        p = self.CLOSE_PAD
        return (-p, -p, 1.0 + p, 1.0 + p)

    def _pad_into_border(self, buf: np.ndarray) -> None:
        """Shrinks `buf` in place to 1/(1+2*CLOSE_PAD) of its size, centred in a grey border."""
        bh, bw = buf.shape[:2]
        k = 1.0 / (1.0 + 2.0 * self.CLOSE_PAD)
        sw, sh = max(2, int(round(bw * k))), max(2, int(round(bh * k)))
        small = cv2.resize(buf, (sw, sh), interpolation=cv2.INTER_AREA)
        x0, y0 = (bw - sw) // 2, (bh - sh) // 2
        buf[:] = 114
        buf[y0:y0 + sh, x0:x0 + sw] = small

    def _prepare_duo_crop_job(
        self,
        frame_bgr: np.ndarray,
        frame_left: Optional[np.ndarray],
        primary_eye: str,
        capture_ts: Optional[float],
    ) -> Optional[PendingRelayJob]:
        """
        2P with both dancers tracked apart: sends both crops of this frame to the next crop lane and
        returns at once, so frame N+1 infers while frame N is post-processed (as the 1P relay does).
        None sends the frame down the synchronous 2P path: crossovers, acquisition, a recent crop miss.
        """
        backend = self.backend
        submit = getattr(backend, "submit_video_crops", None)
        if (
            submit is None
            or getattr(backend, "supports_bgr_crops", False) is not True
            or not bool(self.cfg.get("pipelined_2p_enabled", True))
            or self._parallel_2p_miss_cooldown > 0  # the synchronous path counts it down
        ):
            return None
        lanes = max(2, min(4, int(getattr(backend, "relay_worker_count", 2) or 2)))
        ensure = getattr(backend, "_ensure_crop_lanes", None)
        if ensure is not None and not ensure(lanes):
            return None
        boxes = self._compute_parallel_2p_crops()
        if boxes is None:
            return None
        h, w = frame_bgr.shape[:2]
        t_infer_start = time.perf_counter()
        timestamp_ms, dt_infer, now_perf = self._next_monotonic_timestamp(capture_ts=capture_ts)
        lane = self._duo_lane % lanes
        try:
            fut = submit(frame_bgr, timestamp_ms, boxes, lane, max_crop_w=256)
        except Exception:
            fut = None
        if fut is None:
            return None
        self._duo_lane = (lane + 1) % lanes
        self._active_roi_box = None
        self._path_counts["duo"] += 1
        if self.max_players >= 3:
            self._maybe_probe_second_player(frame_bgr, timestamp_ms, now_perf, is_bgr=True)
        return PendingRelayJob(
            future=fut,
            frame_bgr=frame_bgr,
            frame_left=frame_left,
            sample_bgr=frame_bgr,
            primary_eye=primary_eye,
            w=w,
            h=h,
            roi_box=None,
            dt_infer=dt_infer,
            now_perf=now_perf,
            capture_ts=capture_ts,
            t_infer_start=t_infer_start,
            is_acquiring_empty_room=False,
            duo_crops=True,
        )

    def _remap_duo_crops(self, crop_out: Any) -> List[RawPoseDetection]:
        """Maps a pipelined 2P job's crop results back to the frame; a missed crop sends the next frames full-frame."""
        valid = [(det, box) for det, box in (crop_out or []) if det is not None]
        if len(valid) < 2:
            self._parallel_2p_miss_cooldown = 4
            self._slot_stage_rois = [None] * 4
            self._slot_roi_oversize = [0] * 4
        out: List[RawPoseDetection] = []
        for det, box in valid:
            r_nlm, r_seg = self._remap_crop_detection(det.norm_landmarks, det.segmentation_mask, box)
            out.append(RawPoseDetection(world_landmarks=det.world_landmarks, norm_landmarks=r_nlm, segmentation_mask=r_seg))
        return out

    def _solo_2p_relay_allowed(self) -> bool:
        """
        2P+: True while only one dancer is tracked, so that frame can take the fast 1-pose relay path.
        Also collects the probe: with one dancer it looks for a second, in 3P/4P with two for a third.
        """
        if not bool(self.cfg.get("solo_relay_2p_enabled", True)) or len(self.slots) < 2:
            return False
        now = time.perf_counter()
        n_fresh = sum(self._slot_freshly_detected(s) for s in self.slots[: self.max_players])
        self._collect_probe(now, n_fresh)
        if n_fresh >= 2:
            self._duo_hold_until = now + self.SOLO_2P_LEAVE_HOLD_S
            self._solo_block_reason = "two dancers detected"
            return False
        return now >= self._duo_hold_until

    def _collect_probe(self, now: float, n_fresh: int) -> None:
        """
        Reads a finished probe. Two hits in a row confirm a newcomer, and the probe's own detection seeds
        the next frames' candidates (`_squad_seed`). With one dancer in view the next frames also take the
        full 2P path (`_duo_hold_until`).
        """
        fut = self._solo_probe_future
        if fut is None or not fut.done() or (n_fresh >= 2 and self.max_players < 3):
            return
        self._solo_probe_future = None
        try:
            dets = fut.result()
        except Exception:
            dets = []
        # A new dancer must show up in two probes in a row: one-off ghosts (a poster,
        # a reflection, part of the dancer) no longer switch the whole song to the slow path.
        newcomers = self._probe_newcomers(dets)
        self._probe_streak = self._probe_streak + 1 if newcomers else 0
        if self._probe_streak < self.SOLO_2P_PROBE_CONFIRM:
            return
        self._probe_streak = 0
        self._path_counts["probe_hits"] += 1
        if n_fresh >= 2:
            self._squad_seed = newcomers
            self._squad_seed_frames = self.SQUAD_SEED_FRAMES
            self._solo_block_reason = "probe saw another dancer"
            log_throttled(
                "squad_join", "INFO", "TRACKING_4P",
                "Another dancer seen beside the others: adding them (up to 4).",
                interval_s=10.0,
            )
        else:
            self._duo_hold_until = now + self.SOLO_2P_JOIN_HOLD_S
            # The probe's own detection seeds the 2P path too: a dancer far from the camera is too small
            # for the full-frame search, which would then lose both (the first one tracked by its crop)
            self._squad_seed = newcomers
            self._squad_seed_frames = self.SQUAD_SEED_FRAMES
            self._solo_block_reason = "probe saw a second dancer"
            log_throttled(
                "solo_2p_join", "INFO", "TRACKING_2P",
                "Second dancer seen: switching from the 1-dancer relay to the full 2P path.",
                interval_s=10.0,
            )

    def _take_squad_seed(self, result: Any) -> Any:
        """Adds the probe's newcomer to this frame's candidates unless one already stands there."""
        if self._squad_seed_frames <= 0 or not self._squad_seed:
            return result
        self._squad_seed_frames -= 1
        if len(self._tracked_slot_indices()) >= self.max_players:
            self._squad_seed_frames = 0
            return result
        out = list(result or [])
        have = []
        for det in out:
            lms = getattr(det, "norm_landmarks", None)
            if lms is not None and len(lms) > max(LEFT_SHOULDER, RIGHT_SHOULDER):
                have.append(0.5 * (float(lms[LEFT_SHOULDER].x) + float(lms[RIGHT_SHOULDER].x)))
        for det in self._squad_seed:
            lms = det.norm_landmarks
            cx = 0.5 * (float(lms[LEFT_SHOULDER].x) + float(lms[RIGHT_SHOULDER].x))
            if all(abs(cx - x) >= 0.15 for x in have):
                out.append(det)
        return out

    def _seed_crop_plan(self) -> Optional[Tuple[List[Tuple[float, float, float, float]], List[int]]]:
        """
        While the probe's newcomer seeds the candidates: one crop per tracked dancer plus one per newcomer
        not standing on any of them, each on its own slot landmarker. The full-picture search the path
        took before cannot see dancers far from the camera (MediaPipe found nobody under ~40% of a
        1280x800 frame's height), so it lost the newcomer and the dancers already followed with it.
        None when there is nothing left to seed or a body is too large for a crop (then the full
        picture sees it anyway).
        """
        if (
            self._squad_seed_frames <= 0
            or not self._squad_seed
            or getattr(self.backend, "supports_bgr_crops", False) is not True
            or not hasattr(self.backend, "detect_video_crops")
            or not self._crops_ready()
        ):
            return None
        tracked = self._tracked_slot_indices()
        centres = []
        boxes: List[Tuple[float, float, float, float]] = []
        indices: List[int] = []
        for idx in tracked:
            lms = self.slots[idx].last_norm_landmarks
            sc = self._shoulder_centre(lms)
            if sc is None or len(lms) < 25:
                return None
            box, _ov = self._compute_hysteresis_stage_box(lms, None, 0)
            if box is None:
                return None
            centres.append(sc[0])
            boxes.append(box)
            indices.append(idx)
        empty = [i for i in range(self.max_players) if i not in tracked]
        added = 0
        for det in self._squad_seed:
            sc = self._shoulder_centre(getattr(det, "norm_landmarks", None))
            if sc is None or added >= len(empty) or any(abs(sc[0] - c) < 0.15 for c in centres):
                continue
            box, _ov = self._compute_hysteresis_stage_box(det.norm_landmarks, None, 0)
            if box is None:
                return None
            centres.append(sc[0])
            boxes.append(box)
            indices.append(empty[added])
            added += 1
        if added == 0:
            self._squad_seed_frames = 0  # every newcomer is followed now
            return None
        return boxes, indices

    @staticmethod
    def _shoulder_centre(lms: Any) -> Optional[Tuple[float, float, float]]:
        if lms is None or len(lms) <= max(LEFT_SHOULDER, RIGHT_SHOULDER):
            return None
        ls, rs = lms[LEFT_SHOULDER], lms[RIGHT_SHOULDER]
        sh_w = math.hypot(float(rs.x) - float(ls.x), float(rs.y) - float(ls.y))
        return 0.5 * (float(ls.x) + float(rs.x)), 0.5 * (float(ls.y) + float(rs.y)), sh_w

    def _keep_newcomers_off_tracked(self, active_slots: List[Any], assignments: Dict[int, int], valid_dets: List[Any]) -> Dict[int, int]:
        """
        3P/4P: a detection given to an empty slot while it stands on a tracked dancer who got nothing this
        frame goes to that dancer instead. Otherwise one person whose pose jitters (or who gets a second
        pose) ends up in two slots, and the extra slot keeps the path from going back to 1P/2P.
        """
        out = dict(assignments)
        for s_idx, d_idx in list(out.items()):
            if active_slots[s_idx].is_currently_tracked:
                continue
            c = self._shoulder_centre(valid_dets[d_idx][1])
            if c is None:
                continue
            for t_idx, slot in enumerate(active_slots):
                if t_idx == s_idx or t_idx in out or not slot.is_currently_tracked:
                    continue
                k = self._shoulder_centre(slot.last_norm_landmarks)
                if k is None:
                    continue
                reach = max(0.06, 0.6 * max(c[2], k[2]))
                if math.hypot(c[0] - k[0], c[1] - k[1]) < reach:
                    del out[s_idx]
                    out[t_idx] = d_idx
                    break
        return out

    @staticmethod
    def _new_admission() -> Dict[str, Any]:
        return {"in_game": False, "held": False, "since": None, "prev": None, "ema": None, "ema_t": None,
                "moves": deque(), "drift": deque(), "last_active": 0.0, "pos": None, "shadow_t": None,
                "legs": deque(), "legs_prev": None, "tick": None, "unseen_s": 0.0}

    # A player lost from their slot and found again in another slot (or a second pose that sat on them
    # takes over) within this time and distance keeps their place in the game
    ADMIT_HANDOVER_S = 3.0
    ADMIT_HANDOVER_REACH = 0.12
    # A pose kept out of the game that sat on an in-game player this recently inherits their place when
    # they are lost, wherever they went meanwhile (crouching, jumping: the lost pose froze where it was)
    ADMIT_SHADOW_S = 1.0

    def _take_admission_handover(self, i: int, now: float) -> Optional[Tuple[Any, ...]]:
        """The place of an in-game player lost moments ago where slot `i` stands now (used up), or None."""
        pos = self._admission[i].get("pos")
        ghosts = [g for g in getattr(self, "_admit_ghosts", []) if now - g[0] <= self.ADMIT_HANDOVER_S]
        self._admit_ghosts = ghosts
        if pos is None:
            return None
        shadow_t = self._admission[i].get("shadow_t")
        if ghosts and shadow_t is not None and now - shadow_t <= self.ADMIT_SHADOW_S:
            ghosts.sort(key=lambda g: math.hypot(pos[0] - g[1], pos[1] - g[2]))
            return ghosts.pop(0)
        for g in ghosts:
            reach = max(self.ADMIT_HANDOVER_REACH, 1.5 * max(g[3], pos[2]))
            if math.hypot(pos[0] - g[1], pos[1] - g[2]) <= reach:
                ghosts.remove(g)
                return g
        return None

    def _admit_for_game(self, active_slots: List[Any], players_out: List[Any], now: float, stereo: bool) -> List[Any]:
        """
        2P-4P: keeps out of the game (body, tracked bit and silhouette) any dancer not admitted yet, so a
        person watching, filming or walking past is never a player. Tracking itself is not touched.
        """
        adm = self._admission
        while len(adm) < len(active_slots):
            adm.append(self._new_admission())
        # Per-slot activity: wrist motion relative to the dancer's own shoulders, and how far the body drifts
        for i, slot in enumerate(active_slots):
            a = adm[i]
            pf = players_out[i] if i < len(players_out) else None
            if not slot.is_currently_tracked:
                if a["since"] is not None:
                    still_ghost = (
                        not a["in_game"] and a["last_active"] == 0.0 and a["pos"] is not None
                        and (a["shadow_t"] is None or now - a["shadow_t"] > self.ADMIT_SHADOW_S)
                    )
                    if still_ghost:
                        self._remember_static_ghost(now, a["pos"])
                    if a["in_game"] and a["pos"] is not None:
                        self._admit_ghosts = getattr(self, "_admit_ghosts", [])
                        self._admit_ghosts.append((now, *a["pos"], self._game_slots().pop(i, None)))
                    adm[i] = self._new_admission()
                continue
            if a["since"] is None:
                a["since"] = now
            lms = getattr(pf, "norm_landmarks", None) if pf is not None and pf.tracked and not pf.coasting else None
            c = self._shoulder_centre(lms) if lms is not None else None
            tick, a["tick"] = a.get("tick"), now
            if c is None or c[2] < 1e-3:
                # Not seen this frame (coasting, overlap, held lock): the standing-still clock waits
                if a["in_game"] and tick is not None:
                    a["unseen_s"] = a.get("unseen_s", 0.0) + (now - tick)
                continue
            sh_x, sh_y, sh_w = c
            a["pos"] = (sh_x, sh_y, sh_w)
            unit = max(sh_w, 0.25 * _landmark_height(lms), 1e-3)
            raw = []
            for wi in (LEFT_WRIST, RIGHT_WRIST):
                wl = lms[wi]
                ok = min(float(getattr(wl, "visibility", 1.0)), float(getattr(wl, "presence", 1.0))) >= 0.5
                raw.append(((float(wl.x) - sh_x) / unit, (float(wl.y) - sh_y) / unit) if ok else None)
            # Short smoothing of the wrist positions (time-based, so the same at 30 and 60 FPS)
            ema = a["ema"]
            k = 1.0 if ema is None else 1.0 - math.exp(-max(0.0, now - a["ema_t"]) / self.ACTIVITY_SMOOTH_S)
            rel = []
            for j, r in enumerate(raw):
                e = ema[j] if ema is not None else None
                if r is None:
                    rel.append(None)
                elif e is None:
                    rel.append(r)
                else:
                    rel.append((e[0] + k * (r[0] - e[0]), e[1] + k * (r[1] - e[1])))
            a["ema"], a["ema_t"] = rel, now
            legs = []
            for ai in (LEFT_ANKLE, RIGHT_ANKLE):
                al = lms[ai] if len(lms) > ai else None
                ok = al is not None and min(float(getattr(al, "visibility", 1.0)), float(getattr(al, "presence", 1.0))) >= 0.5
                legs.append(((float(al.x) - sh_x) / unit, (float(al.y) - sh_y) / unit) if ok else None)
            sh_w = unit
            prev = a["prev"]
            if prev is not None and now - prev[0] < self.ACTIVITY_SAMPLE_S:
                continue
            step = 0.0
            if prev is not None:
                for r0, r1 in zip(prev[1], rel, strict=True):
                    if r0 is not None and r1 is not None:
                        step += max(0.0, min(1.5, math.hypot(r1[0] - r0[0], r1[1] - r0[1])) - self.ACTIVITY_DEADBAND)
            a["prev"] = (now, rel)
            leg_step = 0.0
            if a.get("legs_prev") is not None:
                for r0, r1 in zip(a["legs_prev"], legs, strict=True):
                    if r0 is not None and r1 is not None:
                        leg_step += max(0.0, min(1.5, math.hypot(r1[0] - r0[0], r1[1] - r0[1])) - self.ACTIVITY_DEADBAND)
            a["legs_prev"] = legs
            a.setdefault("legs", deque()).append((now, leg_step))
            while a["legs"] and now - a["legs"][0][0] > self.ADMIT_WINDOW_S:
                a["legs"].popleft()
            a["moves"].append((now, step))
            a["drift"].append((now, sh_x / sh_w))
            while a["moves"] and now - a["moves"][0][0] > self.ADMIT_WINDOW_S:
                a["moves"].popleft()
            while a["drift"] and now - a["drift"][0][0] > 1.0:
                a["drift"].popleft()
            arms = sum(s for _, s in a["moves"])
            if arms >= self.ACTIVE_LEVEL or (a["in_game"] and arms + sum(s for _, s in a["legs"]) >= self.STAY_LEVEL):
                a["last_active"] = now
                a["unseen_s"] = 0.0

        def activity(i: int) -> float:
            return sum(s for _, s in adm[i]["moves"])

        def drift(i: int) -> float:
            d = adm[i]["drift"]
            return abs(d[-1][1] - d[0][1]) if len(d) >= 2 else 0.0

        tracked = [i for i, s in enumerate(active_slots) if s.is_currently_tracked]
        # Poses kept out of the game that sit on an in-game player (one person seen twice)
        for i in tracked:
            pos = adm[i]["pos"]
            if adm[i]["in_game"] or pos is None:
                continue
            for j in tracked:
                q = adm[j]["pos"]
                if j == i or not adm[j]["in_game"] or q is None:
                    continue
                reach = max(self.ADMIT_HANDOVER_REACH, 1.5 * max(q[2], pos[2]))
                if math.hypot(pos[0] - q[0], pos[1] - q[1]) <= reach:
                    adm[i]["shadow_t"] = now
                    break
        for i in tracked:
            a = adm[i]
            others = [j for j in tracked if j != i and adm[j]["in_game"]]
            if a["in_game"]:
                # Standing still while someone else dances: out of the game until they dance again
                dancing_others = [j for j in others if now - adm[j]["last_active"] < 2.0]
                quiet_s = now - max(a["last_active"], a["since"]) - a.get("unseen_s", 0.0)
                if dancing_others and quiet_s > self.OUT_STILL_S:
                    a["in_game"] = False
                    a["unseen_s"] = 0.0
                    a["held"] = True
                    a["since"] = now
                    a["moves"].clear()
                    log_throttled(f"admit_out_{i}", "INFO", "TRACKING_MP",
                                  f"P{i + 1} stood still while others danced: out of the game until they dance.",
                                  interval_s=5.0)
                continue
            ghost = self._take_admission_handover(i, now)
            if ghost is not None:
                # The same person, lost from their slot and found in this one (or a second pose that sat on
                # them taking over): keeps playing, in the same game slot, instead of waiting to dance again
                game_slot = ghost[4] if len(ghost) > 4 else None
                if game_slot is not None and game_slot not in self._game_slots().values():
                    self._game_slots()[i] = game_slot
                a["in_game"] = True
                a["held"] = False
                a["since"] = now
                a["last_active"] = now
                continue
            if not others and not a["held"]:
                a["in_game"] = True   # the first dancer into an empty game plays at once
                a["last_active"] = now
                continue
            # Kept out once (watching, filming, walking past): they join only by dancing, even when alone
            a["held"] = True
            if now - a["since"] < self.ADMIT_MIN_S or activity(i) < self.ADMIT_ACTIVITY or drift(i) > self.ADMIT_MAX_DRIFT:
                continue
            if stereo:
                pf = players_out[i] if i < len(players_out) else None
                zs = [float(players_out[j].center_z) for j in others
                      if j < len(players_out) and players_out[j] is not None and players_out[j].tracked]
                if pf is not None and zs and min(abs(float(pf.center_z) - z) for z in zs) > self.ADMIT_MAX_DZ_M:
                    continue
            a["in_game"] = True
            a["last_active"] = now
            log_throttled(f"admit_in_{i}", "INFO", "TRACKING_MP", f"P{i + 1} is dancing: joins the game.", interval_s=5.0)

        out = list(players_out)
        for i, pf in enumerate(out):
            if pf is not None and pf.tracked and i < len(adm) and not adm[i]["in_game"]:
                out[i] = dc_replace(pf, tracked=False)
        return out

    def _game_slots(self) -> Dict[int, int]:
        if not hasattr(self, "_game_slot_of"):
            self._game_slot_of = {}
        return self._game_slot_of

    # Two slots on one person this long: the extra one is released (see _release_duplicate_slots)
    DUP_RELEASE_S = 0.3
    DUP_REACH = 0.6  # shoulder centres closer than this many shoulder widths are one person

    # Depth gap (m) above which a smaller pose inside another's box is a second person behind them
    DUP_PARTIAL_MAX_DZ_M = 0.5

    def _release_duplicate_slots(
        self, active_slots: List[Any], players_out: List[Any], now: float, stereo: bool = False
    ) -> List[Any]:
        """
        2P-4P: one person followed by two slots (MediaPipe put a second pose on them) for DUP_RELEASE_S
        frees one of them. It keeps the slot with the live pose; with two live poses, the one in the game,
        else the older one. A smaller pose lying inside the other (`_partial_pose_inside`, e.g. on the
        folded legs of a dancer on the floor) is the second pose too, and the whole body keeps the slot.
        The game-admission handover then keeps the person playing.
        """
        dup_since = getattr(self, "_dup_since", None)
        if dup_since is None:
            dup_since = self._dup_since = {}
        cents = {}
        for i, slot in enumerate(active_slots):
            pf = players_out[i] if i < len(players_out) else None
            if pf is None or not slot.is_currently_tracked:
                continue
            c = self._shoulder_centre(getattr(slot, "last_norm_landmarks", None))
            if c is not None and c[2] > 1e-3:
                cents[i] = c
        close = set()
        partial: Dict[Tuple[int, int], int] = {}   # pair -> the slot holding the smaller pose inside the other
        keys = sorted(cents)
        for a_i, i in enumerate(keys):
            for j in keys[a_i + 1:]:
                ci, cj = cents[i], cents[j]
                reach = max(0.06, self.DUP_REACH * max(ci[2], cj[2]))
                same = math.hypot(ci[0] - cj[0], ci[1] - cj[1]) < reach
                if not same:
                    lm_i = getattr(active_slots[i], "last_norm_landmarks", None)
                    lm_j = getattr(active_slots[j], "last_norm_landmarks", None)
                    inner = i if _partial_pose_inside(lm_i, lm_j) else j if _partial_pose_inside(lm_j, lm_i) else None
                    if inner is not None and stereo:
                        zi, zj = float(players_out[i].center_z), float(players_out[j].center_z)
                        if abs(zi - zj) > self.DUP_PARTIAL_MAX_DZ_M:
                            inner = None   # a second person standing behind (or in front of) this one
                    if inner is not None:
                        partial[(i, j)] = inner
                        same = True
                if same:
                    close.add((i, j))
                    dup_since.setdefault((i, j), now)
        for k in list(dup_since):
            if k not in close:
                del dup_since[k]
        out = list(players_out)
        released = set()
        adm = getattr(self, "_admission", [])
        for (i, j) in sorted(close):
            if i in released or j in released or now - dup_since[(i, j)] < self.DUP_RELEASE_S:
                continue
            live_i, live_j = not out[i].coasting, not out[j].coasting
            if not live_i and not live_j:
                continue
            if (i, j) in partial and live_i and live_j:
                loser = partial[(i, j)]
            elif live_i != live_j:
                loser = j if live_i else i
            else:
                in_i = bool(adm[i]["in_game"]) if i < len(adm) else False
                in_j = bool(adm[j]["in_game"]) if j < len(adm) else False
                if in_i != in_j:
                    loser = j if in_i else i
                else:
                    since_i = (adm[i]["since"] if i < len(adm) else None) or now
                    since_j = (adm[j]["since"] if j < len(adm) else None) or now
                    loser = j if since_i <= since_j else i
            winner = j if loser == i else i
            if loser < len(adm) and winner < len(adm) and adm[loser]["in_game"] and not adm[winner]["in_game"]:
                # The live copy takes the player's place and game slot at once (no wait, no gap in the game)
                w_adm = adm[winner]
                w_adm["in_game"], w_adm["held"], w_adm["since"], w_adm["last_active"] = True, False, now, now
                game_slots = self._game_slots()
                if loser in game_slots:
                    game_slots[winner] = game_slots.pop(loser)
                adm[loser] = self._new_admission()
            active_slots[loser].reset(reset_identity=True)
            out[loser] = None
            released.add(loser)
            del dup_since[(i, j)]
            log_throttled(f"dup_release_{loser}", "INFO", "TRACKING_MP",
                          f"P{loser + 1} was a second pose on P{(j if loser == i else i) + 1}: slot released.",
                          interval_s=5.0)
        return out

    # A player lost from the game is still sent, frozen, for this long (rides through a short loss)
    GAME_HOLD_S = 0.8

    def _to_game_slots(self, active_slots: List[Any], players_out: List[Any], now: float) -> Tuple[List[Any], Dict[int, int]]:
        """
        2P-4P: reorders the in-game players into game slots. A player keeps their game slot while the engine
        moves them between its own slots, since the game knows a body by its slot (TrackingId 1001 + slot):
        a new slot is a new body to the game, which drops the player. The first player into an empty game
        gets P1. A player just lost is held (frozen) in their slot for GAME_HOLD_S. Returns the game-ordered
        frames and the map game slot -> engine slot.
        """
        n = len(players_out)
        mapping = self._game_slots()
        hold = getattr(self, "_game_hold", None)
        if hold is None:
            hold = self._game_hold = {}
        last = getattr(self, "_last_game_out", None) or []
        in_game = [i for i, pf in enumerate(players_out)
                   if pf is not None and pf.tracked and pf.kinect_joints is not None]
        for e in list(mapping):
            if e not in in_game or mapping[e] >= n:
                mapping.pop(e)
        # Game slots that had a live player last frame and lost them (here or in the admission) are held
        for g in getattr(self, "_last_live_game_slots", set()):
            if g not in mapping.values() and g not in hold and g < len(last) and last[g] is not None:
                hold[g] = (now, last[g])
        for g in list(hold):
            if now - hold[g][0] > self.GAME_HOLD_S or g in mapping.values():
                del hold[g]
        reserved = {g[4] for g in getattr(self, "_admit_ghosts", [])
                    if len(g) > 4 and g[4] is not None and now - g[0] <= self.ADMIT_HANDOVER_S}
        for e in in_game:
            if e in mapping:
                continue
            used = set(mapping.values())
            if not used:
                g = 0   # alone in the game: P1, like a Kinect
                hold.clear()
            else:
                free = [k for k in range(n) if k not in used and k not in hold and k not in reserved]
                free = free or [k for k in range(n) if k not in used]
                if not free:
                    continue
                g = free[0]
            hold.pop(g, None)
            mapping[e] = g
        game_out: List[Any] = [None] * n
        game_to_engine: Dict[int, int] = {}
        for e, g in mapping.items():
            pf = players_out[e]
            game_out[g] = pf if pf.slot_index == g else dc_replace(pf, slot_index=g)
            game_to_engine[g] = e
        for g, (_t, pf) in hold.items():
            if game_out[g] is None:
                game_out[g] = pf
        self._last_game_out = game_out
        self._last_live_game_slots = set(mapping.values())
        return game_out, game_to_engine

    def _tracked_slot_indices(self) -> List[int]:
        """Indices of the slots with a dancer currently tracked."""
        return [i for i, s in enumerate(getattr(self, "slots", [])[: self.max_players]) if s.is_currently_tracked]

    def _slot_freshly_detected(self, slot: Any) -> bool:
        if getattr(slot, "last_norm_landmarks", None) is None:
            return False
        return float(getattr(slot, "_dt_since_detection", 0.0) or 0.0) < self.SOLO_2P_FRESH_S

    def _idle_skip_search(self, frame_bgr: Any, now_perf: float) -> bool:
        """
        True when this frame's full-picture search can be skipped: nobody tracked for IDLE_AFTER_S, the
        64 px thumbnail has not changed since the last search, and the last search was less than
        1 / IDLE_DETECT_HZ ago. The frame is then finished as an empty room without calling MediaPipe.
        """
        t_now = time.perf_counter()
        if frame_bgr is not None and frame_bgr is self._idle_decided_frame and t_now - self._idle_decided_at < 0.004:
            return self._idle_decided_skip   # the relay path decided for this frame a moment ago
        skip = self._idle_decide(frame_bgr, now_perf)
        self._idle_decided_frame, self._idle_decided_skip, self._idle_decided_at = frame_bgr, skip, t_now
        return skip

    def _idle_decide(self, frame_bgr: Any, now_perf: float) -> bool:
        if not bool(self.cfg.get("idle_mode_enabled", True)):
            self.idle_active = False
            return False
        if any(s.is_currently_tracked for s in self.slots[: self.max_players]):
            self._room_empty_since = None
            self._idle_thumb = None
            self.idle_active = False
            return False
        if self._room_empty_since is None:
            self._room_empty_since = now_perf
        if now_perf - self._room_empty_since < float(self.cfg.get("idle_after_s", self.IDLE_AFTER_S)):
            self.idle_active = False
            return False
        self.idle_active = True
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3:
            return False
        ih, iw = frame_bgr.shape[:2]
        tw = self.SOLO_2P_PROBE_THUMB_W
        th = max(8, int(round(ih * tw / float(max(1, iw)))))
        thumb = cv2.cvtColor(cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        prev = self._idle_thumb
        hz = max(0.1, float(self.cfg.get("idle_detect_hz", self.IDLE_DETECT_HZ)))
        due = (now_perf - self._idle_last_run) >= 1.0 / hz
        moved = (
            prev is None
            or prev.shape != thumb.shape
            or int(np.count_nonzero(cv2.absdiff(thumb, prev) > self.SOLO_2P_PROBE_MOTION_LEVEL))
            >= self.SOLO_2P_PROBE_MOTION_FRAC * thumb.size
        )
        if due or moved:
            # The reference is the picture at the last search, so a slow walk-in adds up until it counts
            self._idle_thumb = thumb
            self._idle_last_run = now_perf
            self._path_counts["idle_runs"] += 1
            return False
        self._path_counts["idle_skips"] += 1
        return True

    def path_diagnostics(self) -> str:
        """One log line: frames per path since the last call, why the fast path was refused, slot states."""
        c = self._path_counts
        parts = [
            f"relay={c['relay']}", f"duo={c['duo']}", f"sync={c['sync']}", f"probe_hits={c['probe_hits']}",
            f"probes={c['probe_runs']}/{c['probe_runs'] + c['probe_skips']}",
        ]
        if c.get("seed"):
            parts.append(f"seed={c['seed']}")
        if c.get("rescue"):
            parts.append(f"rescue={c['rescue']}")
        if c["idle_runs"] or c["idle_skips"]:
            parts.append(f"idle={c['idle_runs']}/{c['idle_runs'] + c['idle_skips']}")
        if self._relay_timed:
            n = float(self._relay_timed)
            parts.append(
                f"relay_wait={self._relay_wait_ms_sum / n:.1f}ms post={self._relay_post_ms_sum / n:.1f}ms"
            )
        if self._solo_block_reason:
            parts.append(f"last_block='{self._solo_block_reason}'")
        for idx, s in enumerate(self.slots[: self.max_players]):
            lms = getattr(s, "last_norm_landmarks", None)
            if lms is None:
                state = "empty"
            elif self._slot_freshly_detected(s):
                state = "detected"
            else:
                state = f"stale {float(getattr(s, '_dt_since_detection', 0.0)):.1f}s"
            if getattr(s.person_lock.identity, "is_locked", False):
                state += "+locked"
            if lms is not None and len(lms) > max(LEFT_SHOULDER, RIGHT_SHOULDER):
                cx = 0.5 * (float(lms[LEFT_SHOULDER].x) + float(lms[RIGHT_SHOULDER].x))
                ys = [float(p.y) for p in lms]
                state += f" x={cx:.2f} h={max(ys) - min(ys):.2f}"
            parts.append(f"P{idx + 1}: {state}")
        self._path_counts = {"relay": 0, "duo": 0, "sync": 0, "probe_hits": 0, "probe_runs": 0, "probe_skips": 0, "idle_runs": 0, "idle_skips": 0}
        self._solo_block_reason = ""
        self._relay_wait_ms_sum = self._relay_post_ms_sum = 0.0
        self._relay_timed = 0
        return ", ".join(parts)

    def _maybe_probe_second_player(
        self, rgb: np.ndarray, timestamp_ms: int, now_perf: float, *, is_bgr: bool = False
    ) -> None:
        """
        Every SOLO_2P_PROBE_INTERVAL_S, looks for a second dancer next to the one followed:
          - nobody followed: no probe, the relay frame itself is already searching the whole picture;
          - the followed dancer's column of the picture is painted grey and a num_poses=1 probe runs on
            the copy, so whoever it finds is someone else (about half the cost of num_poses=2);
          - it runs only if a 64 px thumbnail outside that column changed since the last probe, while a
            hit is waiting for its confirmation, or at least every SOLO_2P_PROBE_FORCE_S.
        """
        probe = getattr(self.backend, "submit_second_player_probe", None)
        if probe is None or self._solo_probe_future is not None or now_perf < self._solo_probe_next_ts:
            return
        self._solo_probe_next_ts = now_perf + self.SOLO_2P_PROBE_INTERVAL_S
        known_all = [self.slots[i].last_norm_landmarks for i in self._tracked_slot_indices()]
        known_all = [k for k in known_all if k is not None]
        if not known_all or rgb is None or getattr(rgb, "ndim", 0) != 3:
            self._probe_thumb = None
            return
        ih, iw = rgb.shape[:2]
        bands = [bd for bd in (self._probe_hide_band(k) for k in known_all) if bd is not None]

        tw = self.SOLO_2P_PROBE_THUMB_W
        th = max(8, int(round(ih * tw / float(max(1, iw)))))
        to_gray = cv2.COLOR_BGR2GRAY if is_bgr else cv2.COLOR_RGB2GRAY
        thumb = cv2.cvtColor(cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA), to_gray)
        hidden = np.zeros(tw, dtype=bool)
        for bd in bands:
            hidden[int(bd[0] * tw): int(np.ceil(bd[1] * tw))] = True
        thumb[:, hidden] = 0
        prev = self._probe_thumb
        self._probe_thumb = thumb
        forced = self._probe_streak > 0 or (now_perf - self._probe_last_run) >= self.SOLO_2P_PROBE_FORCE_S
        if not forced and prev is not None and prev.shape == thumb.shape:
            outside = th * int(np.count_nonzero(~hidden))
            changed = int(np.count_nonzero(cv2.absdiff(thumb, prev) > self.SOLO_2P_PROBE_MOTION_LEVEL))
            if changed < self.SOLO_2P_PROBE_MOTION_FRAC * max(1, outside):
                self._path_counts["probe_skips"] += 1
                return
        img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB) if is_bgr else np.ascontiguousarray(rgb).copy()
        # The whole column is painted: hiding only the body leaves pieces of the followed dancer, which the
        # 1-pose probe then finds instead of the newcomer
        for bd in bands:
            img[:, int(bd[0] * iw): int(np.ceil(bd[1] * iw))] = 114
        try:
            self._solo_probe_future = probe(img, int(timestamp_ms))
        except Exception:
            self._solo_probe_future = None
        if self._solo_probe_future is not None:
            self._probe_last_run = now_perf
            self._path_counts["probe_runs"] += 1

    def _probe_hide_band(self, lms: Any) -> Optional[Tuple[float, float]]:
        """Horizontal span `(x0, x1)` (0-1) covering the followed dancer, or None when too wide to hide."""
        xs = [
            float(lm.x) for lm in lms
            if min(float(getattr(lm, "visibility", 1.0)), float(getattr(lm, "presence", 1.0))) >= 0.30
        ]
        if len(xs) < 6:
            return None
        lo, hi = max(0.0, min(xs)), min(1.0, max(xs))
        pad = max(0.04, 0.15 * (hi - lo))
        lo, hi = max(0.0, lo - pad), min(1.0, hi + pad)
        if hi - lo > self.SOLO_2P_PROBE_MAX_HIDE:
            return None
        return lo, hi

    def _probe_sees_second_dancer(self, dets: Any) -> bool:
        return bool(self._probe_newcomers(dets))

    def _remember_static_ghost(self, now: float, pos: Tuple[float, float, float]) -> None:
        ghosts = getattr(self, "_static_ghosts", [])
        ghosts = [g for g in ghosts if now - g[0] <= self.STATIC_GHOST_S]
        for g in ghosts:
            if math.hypot(pos[0] - g[1], pos[1] - g[2]) <= self.STATIC_GHOST_REACH * max(pos[2], g[3], 0.03):
                g[0], g[1], g[2], g[3] = now, pos[0], pos[1], pos[2]
                break
        else:
            ghosts.append([now, pos[0], pos[1], pos[2], None])
            log_event("INFO", "TRACKING_2P",
                      f"A still pose that never danced was lost at x={pos[0]:.2f}: the probe ignores it there now.")
        self._static_ghosts = ghosts

    def _is_static_ghost(self, lms: Any, now: float) -> bool:
        """True for a probe pose standing still where a still ghost was (its wrists did not move since)."""
        c = self._shoulder_centre(lms)
        if c is None or c[2] < 1e-3:
            return False
        ghosts = [g for g in getattr(self, "_static_ghosts", []) if now - g[0] <= self.STATIC_GHOST_S]
        self._static_ghosts = ghosts
        for g in ghosts:
            gw = max(g[3], 0.03)
            if math.hypot(c[0] - g[1], c[1] - g[2]) > self.STATIC_GHOST_REACH * max(c[2], gw):
                continue
            if not 0.7 <= c[2] / gw <= 1.4:
                continue
            wrists = []
            for wi in (LEFT_WRIST, RIGHT_WRIST):
                wl = lms[wi] if len(lms) > wi else None
                wrists.append(None if wl is None else ((float(wl.x) - c[0]) / c[2], (float(wl.y) - c[1]) / c[2]))
            moved = 0.0
            if g[4] is not None:
                for w0, w1 in zip(g[4], wrists, strict=True):
                    if w0 is not None and w1 is not None:
                        moved = max(moved, math.hypot(w1[0] - w0[0], w1[1] - w0[1]))
            g[4] = wrists
            if moved >= self.STATIC_GHOST_MOVE:
                return False   # a person moving there now
            g[0] = now
            return True
        return False

    def _probe_newcomers(self, dets: Any) -> List[Any]:
        """The probe's detections standing apart from every dancer already followed (by shoulder centre).

        A candidate must also be person-sized: at least SOLO_2P_MIN_HEIGHT_RATIO of the tallest body
        in the probe or of the dancer already followed, so small partial detections do not count.
        """
        known_all = [self.slots[i].last_norm_landmarks for i in self._tracked_slot_indices()]
        known_all = [k for k in known_all if k is not None and len(k) > max(LEFT_SHOULDER, RIGHT_SHOULDER)]
        known = known_all[0] if known_all else None
        cands: List[Tuple[float, float, Any]] = []
        for det in dets or []:
            lms = getattr(det, "norm_landmarks", None)
            if lms is None or len(lms) <= max(LEFT_SHOULDER, RIGHT_SHOULDER):
                continue
            ls, rs = lms[LEFT_SHOULDER], lms[RIGHT_SHOULDER]
            if min(float(getattr(ls, "visibility", 1.0)), float(getattr(rs, "visibility", 1.0))) < 0.5:
                continue
            if any(_partial_pose_inside(lms, k) for k in known_all):
                continue   # a second pose on part of the dancer already followed (seated, on the floor)
            if self._is_static_ghost(lms, time.perf_counter()):
                continue   # an object that was already read as a still person here
            cands.append((0.5 * (float(ls.x) + float(rs.x)), _landmark_height(lms), det))
        ref_h = max([h for _, h, _d in cands] + [_landmark_height(k) for k in known_all] + [0.0])
        min_h = self.SOLO_2P_MIN_HEIGHT_RATIO * ref_h
        sized = [(c, d) for c, h, d in cands if h >= min_h]
        if len(known_all) <= 1 and len(sized) >= 2 and abs(sized[0][0] - sized[1][0]) >= 0.12:
            return [d for _c, d in sized]
        if sized and known is not None:
            kx = [0.5 * (float(k[LEFT_SHOULDER].x) + float(k[RIGHT_SHOULDER].x)) for k in known_all]
            return [d for c, d in sized if all(abs(c - x) >= 0.20 for x in kx)]
        return []

    def finalize_relay_job(
        self,
        job: PendingRelayJob,
        on_pose_ready: Optional[Any] = None,
        offload_mask: bool = False,
    ) -> MultiPoseFrame:
        """
        Phase 2 of 1P 2-Worker Pipelined Relay: awaits the worker's Future in strict FIFO order
        and completes candidate filtering, stereo depth, kinematics, and pose-first IPC.
        """
        t_wait = time.perf_counter()
        try:
            result, infer_ms = job.future.result()
        except Exception:
            result, infer_ms = [], 0.0
        t_post = time.perf_counter()
        get_gpu_accelerator().record_inference_time(float(infer_ms))

        if job.duo_crops:
            result = self._remap_duo_crops(result)
            self.frames_parallel_2p += 1
        else:
            self.frames_relay_1p += 1
            self.frames_fullframe += 1

        try:
            return self._finalize_detections(
                result=result,
                frame_bgr=job.frame_bgr,
                frame_left=job.frame_left,
                sample_bgr=job.sample_bgr,
                primary_eye=job.primary_eye,
                w=job.w,
                h=job.h,
                roi_box=job.roi_box,
                dt_infer=job.dt_infer,
                now_perf=job.now_perf,
                capture_ts=job.capture_ts,
                t_infer_start=job.t_infer_start,
                is_acquiring_empty_room=job.is_acquiring_empty_room,
                on_pose_ready=on_pose_ready,
                offload_mask=offload_mask,
            )
        finally:
            now_t = time.perf_counter()
            self._relay_wait_ms_sum += (t_post - t_wait) * 1000.0
            self._relay_post_ms_sum += (now_t - t_post) * 1000.0
            self._relay_timed += 1

    def _finalize_detections(
        self,
        *,
        result: Any,
        frame_bgr: np.ndarray,
        frame_left: Optional[np.ndarray],
        sample_bgr: Optional[np.ndarray],
        primary_eye: str,
        w: int,
        h: int,
        roi_box: Optional[Tuple[float, float, float, float]],
        dt_infer: Optional[float],
        now_perf: float,
        capture_ts: Optional[float],
        t_infer_start: float,
        is_acquiring_empty_room: bool,
        on_pose_ready: Optional[Any] = None,
        offload_mask: bool = False,
        direct_slot_dets: Optional[Dict[int, Tuple[Any, Any, Any]]] = None,
        staggered_hold_slots: Optional[set] = None,
    ) -> MultiPoseFrame:
        active_slots = self.slots[: self.max_players]
        # Translate PS4 Camera's viewer-perspective eye name into its geometric place in the stereo pair
        stereo_eye = geometric_stereo_eye(primary_eye, int(self.cfg.get("camera_orientation", 0) or 0))
        if stereo_eye is None:
            frame_left = None
        primary_eye = stereo_eye or "right"
        if capture_ts is not None:
            raw_lat_ms = max(0.0, min(60.0, (time.perf_counter() - float(capture_ts)) * 1000.0))
            if self._pipeline_latency_ms_ema is None:
                self._pipeline_latency_ms_ema = raw_lat_ms
            else:
                self._pipeline_latency_ms_ema = 0.85 * self._pipeline_latency_ms_ema + 0.15 * raw_lat_ms

        if self.max_players >= 2 and direct_slot_dets is None and self._squad_seed_frames > 0:
            result = self._take_squad_seed(result)

        warm_anchor: Any = None
        if self.max_players == 1:
            self._update_low_fps_assist(dt_infer, now_perf)
            if is_acquiring_empty_room:
                warm_anchor = self._warm_reacquire_anchor(now_perf)
        elif is_acquiring_empty_room:
            warm_anchor = self._warm_reacquire_anchors_mp(now_perf)

        if direct_slot_dets is not None:
            valid_dets = list(direct_slot_dets.values())
            raw_pose_count = len(valid_dets)
            norm_list = [d[1] for d in valid_dets]
            seg_list = [d[2] for d in valid_dets]
        else:
            valid_dets, raw_pose_count, norm_list, seg_list = self._extract_valid_candidates(
                result,
                w,
                h,
                roi_box=roi_box,
                acquiring=is_acquiring_empty_room,
                warm_anchor=warm_anchor,
            )

        # Rectify stereo pair ONCE per frame (shared across 1P/2P/4P slots instead of rectifying per slot)
        rectified_stereo = None
        if (
            valid_dets
            and self.stereo_mode != STEREO_MODE_DISABLED
            and frame_left is not None
            and self.stereo_engine is not None
        ):
            try:
                mono_pri = frame_bgr[:, :, 1] if (frame_left.ndim == 2 and frame_bgr.ndim == 3) else frame_bgr
                is_left_pri = str(primary_eye or "right").strip().lower() == "left"
                if is_left_pri:
                    rectified_stereo = self.stereo_engine.calibrator.rectify(mono_pri, frame_left)
                else:
                    rectified_stereo = self.stereo_engine.calibrator.rectify(frame_left, mono_pri)
            except Exception:
                rectified_stereo = None

        defer_mask = (on_pose_ready is not None) or bool(offload_mask)

        if not valid_dets and direct_slot_dets is None:
            self._roi_miss_streak += 1
            self._roi_box = None
            self._roi_oversize_streak = 0
            players_out = self._handle_no_detections(
                active_slots,
                raw_pose_count,
                norm_list,
                dt_infer,
                w,
                h,
                acquiring=is_acquiring_empty_room,
                seg_list=seg_list,
            )
        elif self.max_players == 1:
            self._roi_miss_streak = 0
            w_lm, n_lm, seg_obj = valid_dets[0]
            warm_reacquiring_1p = bool(
                warm_anchor is not None
                and not isinstance(warm_anchor, list)
                and self._is_near_warm_anchor(n_lm, warm_anchor)
            )
            pf0 = active_slots[0].process_detection(
                world_lm=w_lm,
                norm_lm=n_lm,
                seg_mask_obj=seg_obj,
                frame_bgr=frame_bgr,
                frame_left=frame_left,
                stereo_engine=self.stereo_engine,
                stereo_mode=self.stereo_mode,
                extract_joints_2d_fn=self._extract_joints_2d,
                build_body_mask_fn=self.build_body_mask,
                dt_infer=dt_infer,
                w=w,
                h=h,
                enforce_single_person_gate=True,
                bypass_entry_confirm=warm_reacquiring_1p,
                sample_bgr=sample_bgr,
                primary_eye=primary_eye,
                infer_ms_ema=self._infer_ms_ema,
                pipeline_latency_ms=self._pipeline_latency_ms_ema,
                rectified_stereo=rectified_stereo,
                defer_mask=defer_mask,
                segmentation_mode=self._effective_segmentation_mode(),
            )
            players_out = [pf0]
            if pf0 is not None and not pf0.coasting:
                if warm_anchor is not None:
                    self._note_warm_reacquire(n_lm, w, h, seg_obj, now_perf)
                self._remember_warm_anchor(n_lm, now_perf, slot_idx=0)
            if pf0 is None or pf0.coasting:
                log_throttled(
                    "1p_impostor_gate",
                    "INFO",
                    "TRACKING_1P",
                    f"DancerIdentityLock gated candidate (coasting={bool(pf0 and pf0.coasting)}, streak={active_slots[0].person_lock.identity.rejected_streak}).",
                    interval_s=2.5,
                )
        else:
            players_out = self._dispatch_two_players(
                active_slots, valid_dets, raw_pose_count, frame_bgr, frame_left,
                sample_bgr, dt_infer, now_perf, w, h, primary_eye,
                rectified_stereo=rectified_stereo,
                defer_mask=defer_mask,
                direct_slot_dets=direct_slot_dets,
                staggered_hold_slots=staggered_hold_slots,
            )
            for s_idx, pf_mp in enumerate(players_out):
                if pf_mp is not None and pf_mp.tracked and not pf_mp.coasting and pf_mp.norm_landmarks is not None:
                    self._remember_warm_anchor(pf_mp.norm_landmarks, now_perf, slot_idx=s_idx)

        game_to_engine: Optional[Dict[int, int]] = None
        if self.max_players >= 2:
            players_out = self._release_duplicate_slots(active_slots, players_out, now_perf, stereo=frame_left is not None)
            if bool(self.cfg.get("game_admission_enabled", True)):
                players_out = self._admit_for_game(active_slots, players_out, now_perf, stereo=frame_left is not None)
            players_out, game_to_engine = self._to_game_slots(active_slots, players_out, now_perf)

        tracked_mask = sum(
            (1 << i)
            for i, pf in enumerate(players_out)
            if pf is not None and pf.tracked and pf.kinect_joints is not None
        )
        active_count = sum(
            1
            for pf in players_out
            if pf is not None and pf.tracked and pf.kinect_joints is not None
        )

        # Pose-First IPC hook: publish skeleton BEFORE building 320x240 masks (-1.5 to -5 ms latency)
        if on_pose_ready is not None:
            try:
                on_pose_ready(players_out, tracked_mask)
            except Exception:
                pass

        def _engine_slot(g: int) -> Optional[Any]:
            # Game slot g's engine slot; None for a player held after being lost (their mask is kept)
            if game_to_engine is None:
                return active_slots[g] if g < len(active_slots) else None
            e = game_to_engine.get(g)
            return active_slots[e] if e is not None else None

        pending_mask_jobs = None
        if offload_mask:
            jobs = []
            for g, pf in enumerate(players_out):
                if pf is None or not pf.tracked:
                    continue
                slot = _engine_slot(g)
                if slot is not None:
                    job = slot.take_deferred_mask_job(pf)
                elif pf.body_mask is not None:
                    job = (active_slots[0], pf, None)
                else:
                    job = None
                if job is not None:
                    jobs.append(job)
            pending_mask_jobs = jobs
            index_mask = None
        else:
            if defer_mask:
                for g, pf in enumerate(players_out):
                    slot = _engine_slot(g)
                    if pf is not None and slot is not None:
                        slot.finalize_deferred_mask(pf)
            index_mask = compose_player_index_mask(
                players_out, width=self.MASK_INTERNAL_W, height=self.MASK_INTERNAL_H
            )

        if not getattr(self, "_external_loop_timing", False):
            # Frame timing when process_frame_multi is called directly (tests / headless); a live session
            # reports the whole pose-worker loop through report_loop_cpu_ms().
            self._record_frame_cpu_ms((time.perf_counter() - t_infer_start) * 1000.0)

        return MultiPoseFrame(
            players=players_out,
            tracked_mask=tracked_mask,
            player_index_mask=index_mask,
            active_count=active_count,
            pending_mask_jobs=pending_mask_jobs,
        )

    def process_frame(self, frame_bgr, frame_left=None, primary_eye: str = "right"):
        """
        Backwards-compatible single-player API.
        Returns:
            tracked (bool): True if primary pose detected.
            kinect_joints (list): 25 Kinect v2 joints in 3D space (x, y, z, conf).
            pixel_joints (list): 25 joints in pixel coordinates (px, py, conf) for HUD drawing.
            body_mask (np.ndarray): Binary silhouette mask (320x240) with 255 for player.
        """
        multi = self.process_frame_multi(frame_bgr, frame_left=frame_left, primary_eye=primary_eye)
        p0 = multi.primary_player
        if p0 is None or not p0.tracked or p0.kinect_joints is None:
            return False, None, None, None
        return True, p0.kinect_joints, p0.pixel_joints, p0.body_mask

    def close(self):
        if getattr(self, "stereo_engine", None) is not None:
            try:
                self.stereo_engine.close()
            except Exception:
                pass
        if getattr(self, "backend", None) is not None:
            try:
                self.backend.close()
            except Exception:
                pass
            self.backend = None
        self.detector = None


# Backwards-compatible canonical alias
PoseTracker = SkalitzTracker

__all__ = [
    "SkalitzTracker",
    "PoseTracker",
    "NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER", "RIGHT_EYE", "RIGHT_EYE_OUTER",
    "LEFT_EAR", "RIGHT_EAR", "MOUTH_LEFT", "MOUTH_RIGHT",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_PINKY", "RIGHT_PINKY",
    "LEFT_INDEX", "RIGHT_INDEX", "LEFT_THUMB", "RIGHT_THUMB",
    "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
    "KINECT_CONNECTIONS", "EXTREMITY_JOINTS", "avg", "lerp",
    "HandAnchorFilter", "AdaptiveSmoother", "SkeletonCalibrator",
    "CameraSpaceXTracker", "CameraSpaceYTracker",
    "apply_camera_space_translation", "apply_camera_space_y_translation",
    "apply_slot_snap",
    "StereoDepthEngine", "STEREO_MODE_DISABLED", "STEREO_MODE_SPARSE_METRIC",
    "STEREO_MODE_FULL_DEPTH", "PS4_STEREO_BASELINE_M",
    "InertialCoastingFilter", "DancerIdentityLock", "PersonLockController",
    "PlayerFrame", "MultiPoseFrame", "PlayerSlotState",
    "MultiPlayerAssociator", "compose_player_index_mask", "suppress_duplicate_poses",
]

