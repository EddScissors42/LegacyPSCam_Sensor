"""
Skalitz Tracking Engine — Core Pose Tracker Orchestrator.

100% backend-agnostic (zero `mediapipe`, zero `PySide6`, zero Win32 imports):
consumes neutral `RawPoseDetection` outputs from any injected `PoseBackend`
(e.g., `pose_backends.mediapipe.MediaPipePoseBackend`, or future ONNX/DirectML/CoreML)
and runs Hand Anchor Filtering, Adaptive Dynamic EMA Smoothing, Height Normalization,
Kinect v2 (Durango) 25-joint mapping, Stereo Depth, and 1P/2P Anti-Swap Re-ID.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import cv2

from skalitz.logging_bridge import log_throttled
from skalitz.types import (
    PoseBackend,
    PoseBackendFactory,
    RawPoseDetection,
    backend_crops_ready,
    backend_detector_handle,
    backend_relay_lanes,
    backend_takes_bgr_crops,
)
from skalitz.engine.crop_scheduler import (
    PendingRelayJob as PendingRelayJob,
    TrackerCropSchedulerMixin,
    _RemappedLandmark as _RemappedLandmark,
    _RemappedSegMask as _RemappedSegMask,
)
from skalitz.engine.game_slots import (
    PARTIAL_POSE_HEIGHT as PARTIAL_POSE_HEIGHT,
    PARTIAL_POSE_INSIDE as PARTIAL_POSE_INSIDE,
    TrackerGameSlotsMixin,
    _landmark_box as _landmark_box,
    _landmark_height as _landmark_height,
    _partial_pose_inside as _partial_pose_inside,
)
from skalitz.engine.second_player_probe import TrackerProbeAndIdleMixin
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
from skalitz.vision.player_reid import StaticBackgroundRejector, extract_detection_features
from skalitz.engine.gpu_accelerator import get_gpu_accelerator, wants_mediapipe_gpu_delegate



class SkalitzTracker(
    TrackerCropSchedulerMixin,
    TrackerGameSlotsMixin,
    TrackerProbeAndIdleMixin,
):
    """
    High-level Backend-Agnostic Pose Tracking Engine,
    supporting 1 to 4 simultaneous players with per-slot kinematic filters
    and long-term visual re-identification across crossovers and waltz turns.

    Subsystems live in dedicated mixin modules:
      - `skalitz.engine.crop_scheduler`: 2P/3P/4P stage crops, partner rescue & close-dancer padding
      - `skalitz.engine.game_slots`: game admission, duplicate-slot release & stable Kinect v2 slots
      - `skalitz.engine.second_player_probe`: newcomer probe, static ghost memory & idle room mode
    """

    # Native Kinect player segmentation mask resolution (320x240)
    MASK_INTERNAL_W = 320
    MASK_INTERNAL_H = 240
    # Maximum width fed into MediaPipe RGB conversion & segmentation tensor (aspect-preserving)
    INFER_MAX_W = 640
    INFER_MAX_W_2P = 640
    # "auto" quality feeds MediaPipe a fixed 480 px wide picture.
    INFER_AUTO_W = 480
    # Low pose rate (1P): below LOW_FPS_ON poses/s for LOW_FPS_ON_HOLD_S the backend keeps following the
    # dancer through bigger frame-to-frame jumps; above LOW_FPS_OFF for LOW_FPS_OFF_HOLD_S it goes back.
    LOW_FPS_ON = 15.0
    LOW_FPS_OFF = 22.0
    LOW_FPS_ON_HOLD_S = 3.0
    LOW_FPS_OFF_HOLD_S = 10.0
    LOW_FPS_MIN_SWITCH_S = 20.0      # each switch rebuilds the landmarker, so never flap
    # Warm re-acquisition (1P-4P): for WARM_REACQUIRE_S after the last real pose, a pose whose shoulders
    # appear within the radius (normalized picture units, growing with the time lost) of where they were
    # passes the tracking gate instead of the strict empty-room one.
    WARM_REACQUIRE_S = 6.0
    RELAY_MAX_FAILURES = 5
    WARM_RADIUS_BASE = 0.20
    WARM_RADIUS_PER_S = 0.20
    WARM_RADIUS_MAX = 0.45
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
        backend_factory: Optional[PoseBackendFactory] = None,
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

        # Builds the backend when none is injected, and again after close() if a reinit needs one
        self._backend_factory: Optional[PoseBackendFactory] = backend_factory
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
        self._stereo_frame_seq = 0
        self.last_timestamp_ms = 0
        self.last_infer_perf = None
        self._last_capture_ts = None
        self._relay_failed = 0
        self._pipeline_latency_ms_ema: Optional[float] = None
        self._infer_bgr = None
        self._infer_rgb = None
        self._low_light_lut: Optional[np.ndarray] = None
        self._low_light_gamma: float = 1.0
        self._luma_check_counter: int = 0
        # Parallel 2P/4P per-slot crop state (1P Stage Focus crop was removed) [owner: TrackerCropSchedulerMixin,
        # except _roi_miss_streak and _parallel_2p_partial_streak, which SkalitzTracker keeps]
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
        # Turbo pipeline telemetry counters (_duo_lane: TrackerCropSchedulerMixin)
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
        # [owners: _duo_hold_until, _squad_seed: TrackerProbeAndIdleMixin; _admission: TrackerGameSlotsMixin]
        self._duo_hold_until: float = 0.0
        self._squad_seed: List[Any] = []
        self._admission: List[Dict[str, Any]] = [self._new_admission() for _ in range(4)]
        # (time, x, y, shoulder width, game slot) of in-game players lost moments ago [owner: TrackerGameSlotsMixin]
        self._admit_ghosts: List[Tuple[float, float, float, float, Optional[int]]] = []
        # Still ghosts: [time last seen, x, y, shoulder width, wrists relative to the shoulders last seen]
        # [owner: TrackerProbeAndIdleMixin]
        self._static_ghosts: List[List[Any]] = []
        # Game slots (2P-4P): the game's body id is its slot (TrackingId 1001 + slot), so a player keeps
        # one game slot while the engine moves them between its own slots [owner: TrackerGameSlotsMixin]
        self._game_slot_of: Dict[int, int] = {}
        self._game_hold: Dict[int, Tuple[float, Any]] = {}
        self._last_game_out: List[Any] = []
        self._last_live_game_slots: set = set()
        self._dup_since: Dict[Tuple[int, int], float] = {}
        # 1P relay: shrinks the picture inside a grey border while the dancer fills it (too close)
        # [owner: TrackerCropSchedulerMixin; from _squad_seed_frames on: TrackerProbeAndIdleMixin]
        self._close_pad_on: bool = False
        self._close_pad_streak: int = 0
        self._close_pad_lost_at: Optional[float] = None
        self._squad_seed_frames: int = 0
        self._solo_probe_future: Any = None
        self._solo_probe_next_ts: float = 0.0
        self._probe_last_run: float = 0.0
        self._probe_thumb: Optional[np.ndarray] = None
        # Which path 2P frames took since the last diagnostics line, and why the fast one was refused
        # [_path_counts: SkalitzTracker, counted by every mixin; _probe_streak: TrackerProbeAndIdleMixin]
        self._path_counts: Dict[str, int] = {"relay": 0, "duo": 0, "sync": 0, "probe_hits": 0, "probe_runs": 0, "probe_skips": 0, "idle_runs": 0, "idle_skips": 0}
        self._probe_streak = 0
        self._probe_hit_ts: float = -1e9
        # Idle mode (empty, still room) [owner: TrackerProbeAndIdleMixin]
        self._room_empty_since: Optional[float] = None
        self._idle_last_run: float = -1e9
        self._idle_thumb: Optional[np.ndarray] = None
        self.idle_active: bool = False
        self._idle_decided_frame: Any = None
        self._idle_decided_skip: bool = False
        self._idle_decided_at: float = -1e9
        # 3P/4P: crop credit per slot (fair-share crop scheduling) [owner: TrackerCropSchedulerMixin]
        self._slot_crop_credit: List[float] = [0.0, 0.0, 0.0, 0.0]
        # Relay timing since the last path_diagnostics(): time blocked waiting on MediaPipe
        # and time spent after it (filters, stereo, kinematics, IPC) per frame.
        self._relay_wait_ms_sum = 0.0
        self._relay_post_ms_sum = 0.0
        self._relay_timed = 0
        # [owner: TrackerProbeAndIdleMixin]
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
            self.detector = backend_detector_handle(self.backend)
            return

        factory = self._resolve_backend_factory()
        self.backend = factory(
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
        self.detector = backend_detector_handle(self.backend)

    def _resolve_backend_factory(self) -> PoseBackendFactory:
        """The injected `backend_factory`; skalitz/ never picks a pose backend on its own."""
        factory = getattr(self, "_backend_factory", None)
        if factory is None:
            raise TypeError(
                "SkalitzTracker needs backend= or backend_factory= to build its pose backend "
                "(e.g. backend_factory=pose_backends.create_pose_backend)"
            )
        return factory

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
                self.detector = backend_detector_handle(self.backend)
            else:
                self._init_detector()

    def recalibrate(self):
        self._warm_anchor_1p = None
        if hasattr(self, "_warm_anchors_mp"):
            self._warm_anchors_mp.clear()
        for slot in self.slots:
            slot.reset(reset_identity=True)
        # The admission records end here, not on the next frame: that frame may find every dancer again in
        # other engine slots (always left to right), and a record carried on would keep its old game slot.
        # Ended, each in-game player leaves a handover ghost carrying their game slot to whoever stands there.
        self._end_admission_records(time.perf_counter())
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
        """
        Returns live 1P Relay, Parallel 2P and 3P/4P checkerboard usage ratios for session diagnostics, as
        shares of every searched frame (relay frames are full-picture frames too).
        """
        total = max(1, int(self.frames_parallel_2p + self.frames_checkerboard_4p + self.frames_fullframe))
        return {
            "frames_parallel_2p": int(self.frames_parallel_2p),
            "frames_checkerboard_4p": int(self.frames_checkerboard_4p),
            "frames_fullframe": int(self.frames_fullframe),
            "frames_relay_1p": int(self.frames_relay_1p),
            "parallel_2p_pct": round((self.frames_parallel_2p / float(total)) * 100.0, 1),
            "checkerboard_4p_pct": round((self.frames_checkerboard_4p / float(total)) * 100.0, 1),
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

    def _light_crops(self, frame_bgr: np.ndarray) -> None:
        """The dark-room / backlight curve for crops cut straight from the camera picture, measured on it as usual."""
        self._apply_low_light_gamma(frame_bgr, lut_already_applied=True)
        self.backend.crop_gamma_lut = self._low_light_lut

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
        return backend_crops_ready(self.backend)

    def _update_low_fps_assist(self, dt_infer: Optional[float], now_perf: float) -> None:
        """Follows the 1P pose rate and switches the backend's low-FPS thresholds with hysteresis."""
        backend = self.backend
        if backend is None or not hasattr(backend, "set_low_fps_tracking"):
            return
        if not bool(self.cfg.get("low_fps_tracking_assist", True)):
            if getattr(backend, "low_fps_tracking", False):
                backend.set_low_fps_tracking(False)
                self.detector = backend_detector_handle(backend)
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
            self.detector = backend_detector_handle(backend)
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
        stereo_frame_token: Optional[int] = None,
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
                        stereo_frame_token=stereo_frame_token,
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
                    stereo_frame_token=stereo_frame_token,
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
            result = self._remap_crop_pairs([(det, box) for det, box in crop_out if det is not None])
            used_parallel_2p = True
            self._path_counts["seed"] = self._path_counts.get("seed", 0) + 1
        elif self.backend is not None:
            direct_slot_dets, staggered_hold_slots, cb_sample_bgr = self._run_checkerboard_crops(frame_bgr, timestamp_ms)
            if cb_sample_bgr is not None:
                sample_bgr, prepared_full_buf = cb_sample_bgr, True
            used_checkerboard_4p = direct_slot_dets is not None
            if not used_checkerboard_4p and self.max_players >= 2:
                p2_result, sample_bgr, prepared_full_buf = self._run_parallel_2p_crops(
                    frame_bgr, timestamp_ms, sample_bgr, prepared_full_buf
                )
                if p2_result is not None:
                    result = p2_result
                    used_parallel_2p = True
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

    def _run_checkerboard_crops(
        self, frame_bgr: np.ndarray, timestamp_ms: int
    ) -> Tuple[Optional[Dict[int, Tuple[Any, Any, Any]]], Optional[set], Optional[np.ndarray]]:
        """
        3P/4P staggered crops (two per frame, see _compute_checkerboard_crops). Returns
        `(direct_slot_dets, staggered_hold_slots, sample_bgr)`: the per-slot remapped detections and the slots
        that hold this tick (both None when no crop ran or every crop missed), and the inference buffer's
        sample when the RGB crop path had to prepare it (None otherwise).
        """
        cb_plan = self._compute_checkerboard_crops() if self.max_players >= 3 else None
        if cb_plan is None:
            return None, None, None
        infer_indices, infer_boxes, hold_indices = cb_plan
        sample_bgr: Optional[np.ndarray] = None
        if backend_takes_bgr_crops(self.backend):
            self._active_roi_box = None
            self._light_crops(frame_bgr)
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

        if not direct_map:
            self._reset_crop_lanes()
            return None, None, sample_bgr
        if len(direct_map) < len(infer_indices):
            self._parallel_2p_miss_cooldown = 4   # a missed crop: full picture next, the stage boxes stay
        return direct_map, set(hold_indices), sample_bgr

    def _run_parallel_2p_crops(
        self, frame_bgr: np.ndarray, timestamp_ms: int, sample_bgr: Any, prepared_full_buf: bool
    ) -> Tuple[Optional[List[RawPoseDetection]], Any, bool]:
        """
        2P (and elastic 3P/4P with two dancers in view): one crop per dancer when they stand apart. Returns
        `(result, sample_bgr, prepared_full_buf)`; result is None when no crop ran or the frame must take the
        full-picture search (both crops missed, or a second partial miss in a row).
        """
        p2_crops = self._compute_parallel_2p_crops()
        if p2_crops is None:
            return None, sample_bgr, prepared_full_buf
        if backend_takes_bgr_crops(self.backend):
            # Slice native HD BGR crops directly into pre-allocated 256px slot buffers
            # (skips full-frame 640px resize + BGR2RGB conversion completely!)
            self._active_roi_box = None
            self._light_crops(frame_bgr)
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

        found = self._remap_crop_pairs([(det_slot, s_box) for det_slot, s_box in crop_out if det_slot is not None])
        if len(found) == 2:
            self._parallel_2p_partial_streak = 0
            return found, sample_bgr, prepared_full_buf
        if found and self._parallel_2p_partial_streak < 1:
            # Partial miss (e.g. 1 player stepped outside crop): keep valid detections on THIS
            # frame to avoid a ~55 ms synchronous double-inference spike, let the missing slot
            # coast for 1 tick (16 ms), and schedule full-frame discovery on the NEXT frame.
            self._parallel_2p_partial_streak += 1
            self._reset_crop_lanes()
            return found, sample_bgr, prepared_full_buf
        # Both crops missed or 2nd consecutive partial miss -> synchronous full-frame fallback
        self._parallel_2p_partial_streak = 0
        self._reset_crop_lanes()
        return None, sample_bgr, prepared_full_buf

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
        ring_n = backend_relay_lanes(self.backend)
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
        clocks = (self.last_infer_perf, self._last_capture_ts)
        timestamp_ms, dt_infer, now_perf = self._next_monotonic_timestamp(capture_ts=capture_ts)
        pad_box = self._close_pad_box(now_perf)
        if pad_box is not None:
            self._pad_into_border(ring_buf)

        fut = None if self._relay_failed >= self.RELAY_MAX_FAILURES else self.backend.submit_video_relay(ring_buf, timestamp_ms)
        if fut is None:
            self.last_infer_perf, self._last_capture_ts = clocks  # the synchronous path measures this frame again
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
            self._relay_failed = 0
        except Exception as exc:
            result, infer_ms = [], 0.0
            self._relay_failed += 1  # after a few in a row the synchronous path takes over, which reports its errors
            log_throttled("relay_infer_err", "WARN", "TRACKING", f"Pose relay inference failed ({self._relay_failed} in a row): {exc}")
        t_post = time.perf_counter()
        get_gpu_accelerator().record_inference_time(float(infer_ms))

        if job.duo_crops:
            result = self._remap_duo_crops(result)
            self.frames_parallel_2p += 1
        else:
            self.frames_relay_1p += 1
            self.frames_fullframe += 1
            # Each relay lane holds on to whoever it found: with two people in the picture they sit on one each
            if job.roi_box is None and self.max_players >= 2 and len(self._tracked_slot_indices()) == 1:
                result = self._rescue_lost_partner(job.frame_bgr, self.last_timestamp_ms, result)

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
        """
        Shared tail of every path (sync, relay, duo crops): candidates -> stereo rectify -> per-slot kinematics
        -> game slots -> pose-first `on_pose_ready` -> 320x240 masks (built, deferred or offloaded).
        """
        active_slots = self.slots[: self.max_players]
        # Translate PS4 Camera's viewer-perspective eye name into its geometric place in the stereo pair
        stereo_eye = geometric_stereo_eye(primary_eye, int(self.cfg.get("camera_orientation", 0) or 0))
        if stereo_eye is None:
            frame_left = None
        primary_eye = stereo_eye or "right"
        self._update_pipeline_latency(capture_ts)

        if self.max_players >= 2 and direct_slot_dets is None and self._squad_seed_frames > 0:
            result = self._take_squad_seed(result)

        warm_anchor = self._frame_warm_anchor(dt_infer, now_perf, is_acquiring_empty_room)
        valid_dets, raw_pose_count, norm_list, seg_list = self._frame_candidates(
            result, w, h, roi_box, is_acquiring_empty_room, warm_anchor, direct_slot_dets
        )
        rectified_stereo, stereo_frame_token = self._rectify_stereo_once(valid_dets, frame_bgr, frame_left, primary_eye)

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
            players_out = self._track_single_player(
                active_slots=active_slots,
                valid_dets=valid_dets,
                warm_anchor=warm_anchor,
                frame_bgr=frame_bgr,
                frame_left=frame_left,
                sample_bgr=sample_bgr,
                dt_infer=dt_infer,
                w=w,
                h=h,
                primary_eye=primary_eye,
                rectified_stereo=rectified_stereo,
                stereo_frame_token=stereo_frame_token,
                defer_mask=defer_mask,
                now_perf=now_perf,
            )
        else:
            players_out = self._dispatch_two_players(
                active_slots, valid_dets, raw_pose_count, frame_bgr, frame_left,
                sample_bgr, dt_infer, now_perf, w, h, primary_eye,
                rectified_stereo=rectified_stereo,
                stereo_frame_token=stereo_frame_token,
                defer_mask=defer_mask,
                direct_slot_dets=direct_slot_dets,
                staggered_hold_slots=staggered_hold_slots,
            )
            self._remember_warm_anchors_mp(players_out, now_perf)

        game_to_engine: Optional[Dict[int, int]] = None
        if self.max_players >= 2:
            players_out, game_to_engine = self._game_slot_pipeline(
                active_slots, players_out, now_perf, stereo=frame_left is not None, aspect=w / max(1, h)
            )

        tracked_mask, active_count = self._tracked_mask_and_count(players_out)

        # Pose-First IPC hook: publish skeleton BEFORE building 320x240 masks (-1.5 to -5 ms latency)
        if on_pose_ready is not None:
            try:
                on_pose_ready(players_out, tracked_mask)
            except Exception:
                pass

        index_mask, pending_mask_jobs = self._collect_player_masks(
            players_out, active_slots, game_to_engine, offload_mask, defer_mask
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

    # --- _finalize_detections steps, in the order it runs them ---------------------------------
    def _update_pipeline_latency(self, capture_ts: Optional[float]) -> None:
        """Capture-to-now latency EMA (ms, clamped to 0-60) that the player slots' prediction horizon reads."""
        if capture_ts is None:
            return
        raw_lat_ms = max(0.0, min(60.0, (time.perf_counter() - float(capture_ts)) * 1000.0))
        if self._pipeline_latency_ms_ema is None:
            self._pipeline_latency_ms_ema = raw_lat_ms
        else:
            self._pipeline_latency_ms_ema = 0.85 * self._pipeline_latency_ms_ema + 0.15 * raw_lat_ms

    def _frame_warm_anchor(self, dt_infer: Optional[float], now_perf: float, is_acquiring_empty_room: bool) -> Any:
        """
        1P: runs the low pose rate assist, then (empty room only) the single warm anchor `(x, y, radius)`.
        2P-4P (empty room only): the list of warm anchors of every slot. None otherwise.
        """
        warm_anchor: Any = None
        if self.max_players == 1:
            self._update_low_fps_assist(dt_infer, now_perf)
            if is_acquiring_empty_room:
                warm_anchor = self._warm_reacquire_anchor(now_perf)
        elif is_acquiring_empty_room:
            warm_anchor = self._warm_reacquire_anchors_mp(now_perf)
        return warm_anchor

    def _frame_candidates(
        self,
        result: Any,
        w: int,
        h: int,
        roi_box: Optional[Tuple[float, float, float, float]],
        is_acquiring_empty_room: bool,
        warm_anchor: Any,
        direct_slot_dets: Optional[Dict[int, Tuple[Any, Any, Any]]],
    ) -> Tuple[List[Any], int, List[Any], List[Any]]:
        """(valid_dets, raw_pose_count, norm_list, seg_list): the 3P/4P crop results as they are, else filtered."""
        if direct_slot_dets is not None:
            valid_dets = list(direct_slot_dets.values())
            return valid_dets, len(valid_dets), [d[1] for d in valid_dets], [d[2] for d in valid_dets]
        return self._extract_valid_candidates(
            result,
            w,
            h,
            roi_box=roi_box,
            acquiring=is_acquiring_empty_room,
            warm_anchor=warm_anchor,
        )

    def _rectify_stereo_once(
        self,
        valid_dets: List[Any],
        frame_bgr: np.ndarray,
        frame_left: Optional[np.ndarray],
        primary_eye: str,
    ) -> Tuple[Optional[tuple], Optional[int]]:
        """
        Rectifies the stereo pair ONCE per frame (shared across 1P/2P/4P slots instead of rectifying per slot).
        Returns `(rectified_pair, stereo_frame_token)`; the token (_stereo_frame_seq) advances only on success.
        """
        rectified_stereo = None
        stereo_frame_token: Optional[int] = None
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
            if rectified_stereo is not None:
                self._stereo_frame_seq += 1
                stereo_frame_token = self._stereo_frame_seq
        return rectified_stereo, stereo_frame_token

    def _track_single_player(
        self,
        *,
        active_slots: List[PlayerSlotState],
        valid_dets: List[Any],
        warm_anchor: Any,
        frame_bgr: np.ndarray,
        frame_left: Optional[np.ndarray],
        sample_bgr: Optional[np.ndarray],
        dt_infer: Optional[float],
        w: int,
        h: int,
        primary_eye: str,
        rectified_stereo: Optional[tuple],
        stereo_frame_token: Optional[int],
        defer_mask: bool,
        now_perf: float,
    ) -> List[Optional[PlayerFrame]]:
        """1P: the best candidate through slot 0 (single-person gate), then the warm re-acquire bookkeeping."""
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
            stereo_frame_token=stereo_frame_token,
            defer_mask=defer_mask,
            segmentation_mode=self._effective_segmentation_mode(),
        )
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
        return [pf0]

    def _remember_warm_anchors_mp(self, players_out: List[Optional[PlayerFrame]], now_perf: float) -> None:
        """2P-4P: every live (tracked, not coasting) player leaves a warm anchor for a quick re-acquisition."""
        for s_idx, pf_mp in enumerate(players_out):
            if pf_mp is not None and pf_mp.tracked and not pf_mp.coasting and pf_mp.norm_landmarks is not None:
                self._remember_warm_anchor(pf_mp.norm_landmarks, now_perf, slot_idx=s_idx)

    def _game_slot_pipeline(
        self, active_slots: List[PlayerSlotState], players_out: List[Any], now_perf: float, stereo: bool,
        aspect: float = 1.0,
    ) -> Tuple[List[Any], Dict[int, int]]:
        """2P-4P: duplicate-slot release, game admission (unless disabled), then the stable game-slot order."""
        players_out = self._release_duplicate_slots(active_slots, players_out, now_perf, stereo=stereo)
        if bool(self.cfg.get("game_admission_enabled", True)):
            players_out = self._admit_for_game(active_slots, players_out, now_perf, stereo=stereo, aspect=aspect)
        return self._to_game_slots(active_slots, players_out, now_perf)

    @staticmethod
    def _tracked_mask_and_count(players_out: List[Optional[PlayerFrame]]) -> Tuple[int, int]:
        """(tracked_mask bit per game slot, active_count) over the players tracked with Kinect joints."""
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
        return tracked_mask, active_count

    def _collect_player_masks(
        self,
        players_out: List[Optional[PlayerFrame]],
        active_slots: List[PlayerSlotState],
        game_to_engine: Optional[Dict[int, int]],
        offload_mask: bool,
        defer_mask: bool,
    ) -> Tuple[Optional[np.ndarray], Optional[list]]:
        """
        Runs after `on_pose_ready`. `offload_mask`: detaches each tracked player's deferred mask build as a job
        (no index mask). Otherwise finishes the deferred masks (if any) and composes the 320x240 index mask.
        Returns `(index_mask, pending_mask_jobs)`.
        """

        def _engine_slot(g: int) -> Optional[Any]:
            # Game slot g's engine slot; None for a player held after being lost (their mask is kept)
            if game_to_engine is None:
                return active_slots[g] if g < len(active_slots) else None
            e = game_to_engine.get(g)
            return active_slots[e] if e is not None else None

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
            return None, jobs
        if defer_mask:
            for g, pf in enumerate(players_out):
                slot = _engine_slot(g)
                if pf is not None and slot is not None:
                    slot.finalize_deferred_mask(pf)
        index_mask = compose_player_index_mask(
            players_out, width=self.MASK_INTERNAL_W, height=self.MASK_INTERNAL_H
        )
        return index_mask, None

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

