"""
Play Space Calibration state machine and room-geometry math for Legacy PSCam Sensor.

Pure Python/NumPy module inside `skalitz/kinematics/` (strictly isolated: zero PySide6,
zero UI, zero sensor/hardware, zero MediaPipe, zero Win32).

Implements the 4-stage interactive room calibration flow:
  1. Camera & Angle Check (`observe_check_frame`)
  2. Clear Room 5s Empty-Space Scan (`observe_clear_room_frame`)
  3. 3s Dancer Entry Gate (`observe_entry_presence_frame`) followed by the
     4-Square Floor Grid sequence: Left -> Right -> Front -> Back (`observe_square_frame`)
  4. Summary & Persistence (`finalize` -> `room_calibration_cache`)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class SquareTarget:
    key: str
    title: str
    instruction: str
    grid_col: int        # 0..4 (left to right on the 5x3 grid)
    grid_row: int        # 0..2 (0 = far/back, 1 = middle, 2 = near/front)
    nx_target: float     # target horizontal position in mirrored view (0..1)
    axis: str = "x"      # "x" (left/right) | "z_front" | "z_back"
    nx_tol: float = 0.11
    hold_seconds: float = 1.4


DEFAULT_SQUARE_TARGETS: Tuple[SquareTarget, ...] = (
    SquareTarget(
        key="left",
        title="Left",
        instruction="Take a comfortable step left onto the white square.",
        grid_col=1,
        grid_row=1,
        nx_target=0.31,
        axis="x",
        nx_tol=0.11,
        hold_seconds=1.0,
    ),
    SquareTarget(
        key="right",
        title="Right",
        instruction="Take a comfortable step right onto the white square.",
        grid_col=3,
        grid_row=1,
        nx_target=0.69,
        axis="x",
        nx_tol=0.11,
        hold_seconds=1.0,
    ),
    SquareTarget(
        key="front",
        title="Front",
        instruction="Move to the center and take a step forward onto the white square.",
        grid_col=2,
        grid_row=2,
        nx_target=0.50,
        axis="z_front",
        nx_tol=0.14,
        hold_seconds=1.0,
    ),
    SquareTarget(
        key="back",
        title="Back",
        instruction="Stay centered and take a step back onto the white square.",
        grid_col=2,
        grid_row=0,
        nx_target=0.50,
        axis="z_back",
        nx_tol=0.14,
        hold_seconds=1.0,
    ),
)


def build_adaptive_grid_layout(
    empty_room_z_m: Optional[float],
) -> Tuple[int, int, Tuple[SquareTarget, ...], float, str]:
    """
    Adapts the floor grid dimensions and step targets based on the empty room depth
    measured in Stage 2:
      - Compact room (< 2.25 m):   3x3 grid (shorter steps, larger tiles)
      - Standard room (2.25-3.15): 5x3 grid (default)
      - Wide room (>= 3.15 m):     5x4 grid (extra depth row for deep rooms)
    Returns (grid_cols, grid_rows, targets, z_step_delta_m, label).
    """
    if empty_room_z_m is not None and math.isfinite(float(empty_room_z_m)):
        z = float(empty_room_z_m)
        if z < 2.25:
            targets = (
                SquareTarget("left", "Left", "Take a small step left onto the white square.", 0, 1, 0.35, "x", 0.12, 1.0),
                SquareTarget("right", "Right", "Take a small step right onto the white square.", 2, 1, 0.65, "x", 0.12, 1.0),
                SquareTarget("front", "Front", "Center yourself and step slightly forward.", 1, 2, 0.50, "z_front", 0.15, 1.0),
                SquareTarget("back", "Back", "Stay centered and step slightly back.", 1, 0, 0.50, "z_back", 0.15, 1.0),
            )
            return 3, 3, targets, 0.16, "3x3 Compact"
        if z >= 3.15:
            targets = (
                SquareTarget("left", "Left", "Take a wide step left onto the white square.", 1, 2, 0.28, "x", 0.11, 1.0),
                SquareTarget("right", "Right", "Take a wide step right onto the white square.", 3, 2, 0.72, "x", 0.11, 1.0),
                SquareTarget("front", "Front", "Move to the center and step forward onto the white square.", 2, 3, 0.50, "z_front", 0.14, 1.0),
                SquareTarget("back", "Back", "Stay centered and step back onto the white square.", 2, 0, 0.50, "z_back", 0.14, 1.0),
            )
            return 5, 4, targets, 0.24, "5x4 Wide"
    return 5, 3, DEFAULT_SQUARE_TARGETS, 0.20, "5x3 Standard"


@dataclass(frozen=True)
class PlaySpaceLiveStatus:
    tracked: bool
    lighting_luma: float
    lighting_ok: bool
    head_visible: bool
    feet_visible: bool
    distance_m: Optional[float]
    floor_y_norm: Optional[float]
    pitch_deg: float
    player_nx_mirror: float
    player_z_m: Optional[float]
    compact_hint: bool


@dataclass(frozen=True)
class PlaySpaceResult:
    baseline_z_m: float
    center_x_offset_norm: float
    span_x_m: float
    floor_y_norm: Optional[float]
    pitch_deg: float
    lighting_luma: float
    lighting_ok: bool
    feet_visible: bool
    play_space_tier: str          # "compact" | "standard" | "wide"
    recommend_small_space: bool
    samples_count: int
    front_z_m: Optional[float] = None
    back_z_m: Optional[float] = None
    empty_room_z_m: Optional[float] = None
    body_framing: str = "full"    # "full" | "knees" | "upper" | "bust"
    calibrated_via_wizard: bool = True

    def to_cache_kwargs(self) -> Dict[str, object]:
        return {
            "pitch_deg": self.pitch_deg,
            "floor_y_norm": self.floor_y_norm,
            "baseline_z_m": self.baseline_z_m,
            "center_x_offset_norm": self.center_x_offset_norm,
            "span_x_m": self.span_x_m,
            "front_z_m": self.front_z_m,
            "back_z_m": self.back_z_m,
            "empty_room_z_m": self.empty_room_z_m,
            "lighting_luma": self.lighting_luma,
            "feet_visible": self.feet_visible,
            "body_framing": self.body_framing,
            "play_space_tier": self.play_space_tier,
            "calibrated_via_wizard": True,
        }


def _median(values: List[float]) -> Optional[float]:
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not clean:
        return None
    n = len(clean)
    mid = n // 2
    if n % 2 == 1:
        return clean[mid]
    return 0.5 * (clean[mid - 1] + clean[mid])


class PlaySpaceCalibrator:
    """
    Pure state machine and robust metric estimator for the 4-stage Play Space Calibration Wizard.
    """

    MIN_LUMA_OK = 48.0
    NOMINAL_SHOULDER_WIDTH_M = 0.39
    PS4_HFOV_DEG = 76.3
    WEBCAM_NOMINAL_HFOV_DEG = 62.0
    WEBCAM_DEFAULT_SPAN_M = 2.20
    CLEAR_ROOM_SECONDS = 3.0
    ENTRY_PRESENCE_SECONDS = 2.0
    Z_STEP_DELTA_M = 0.20          # default forward/back step delta in meters (adapted by room depth)
    SH_W_FRONT_RATIO = 1.09        # min shoulder width growth for monocular forward step
    SH_W_BACK_RATIO = 0.91         # max shoulder width ratio for monocular backward step

    def __init__(
        self,
        *,
        is_pscam: bool = False,
        targets: Tuple[SquareTarget, ...] = DEFAULT_SQUARE_TARGETS,
        clear_room_seconds: float = CLEAR_ROOM_SECONDS,
        entry_presence_seconds: float = ENTRY_PRESENCE_SECONDS,
    ) -> None:
        self.is_pscam = bool(is_pscam)
        self._base_targets = targets
        self.targets = targets
        self.grid_cols: int = 5
        self.grid_rows: int = 3
        self.grid_label: str = "5x3 Standard"
        self.z_step_delta_m: float = self.Z_STEP_DELTA_M
        self.clear_room_seconds = max(0.5, float(clear_room_seconds))
        self.entry_presence_seconds = max(0.5, float(entry_presence_seconds))
        self.reset()

    def adapt_grid_from_empty_room(self) -> Tuple[int, int, str]:
        """Adapts grid size (`3x3`, `5x3`, `5x4`) and targets using Stage 2's measured empty-room depth."""
        empty_z = _median(self._empty_room_z_samples)
        cols, rows, adapted_targets, z_delta, label = build_adaptive_grid_layout(empty_z)
        self.grid_cols = cols
        self.grid_rows = rows
        self.grid_label = label
        self.z_step_delta_m = z_delta
        if self._base_targets == DEFAULT_SQUARE_TARGETS:
            self.targets = adapted_targets
        return cols, rows, label

    def reset(self) -> None:
        self.reset_clear_room()
        self.reset_grid()

    def reset_clear_room(self) -> None:
        self.clear_elapsed: float = 0.0
        self.clear_completed: bool = False
        self._last_clear_countdown: Optional[int] = None
        self._empty_room_z_samples: List[float] = []

    def reset_grid(self) -> None:
        self.entry_elapsed: float = 0.0
        self.entry_ready: bool = False
        self._last_entry_countdown: Optional[int] = None
        self._entry_raw_x: List[float] = []
        self._entry_z: List[float] = []
        self._entry_sh_w: List[float] = []
        self._entry_floor_y: List[float] = []
        self._entry_pitch_deg: List[float] = []
        self._entry_feet_vis: List[float] = []
        self._entry_knees_vis: List[float] = []
        self._entry_hips_vis: List[float] = []
        self.entry_ref_z_m: Optional[float] = None
        self.entry_ref_sh_w: Optional[float] = None

        self.target_index: int = 0
        self.hold_elapsed: float = 0.0
        self.completed: bool = False
        self._luma_samples: List[float] = []
        self._captured: Dict[str, Dict[str, List[float]]] = {
            t.key: {
                "raw_x": [],
                "mirror_x": [],
                "z_m": [],
                "floor_y": [],
                "pitch_deg": [],
                "sh_w": [],
                "world_x": [],
                "feet_vis": [],
                "knees_vis": [],
                "hips_vis": [],
            }
            for t in self.targets
        }
        self._last_sample: Optional[Dict[str, Optional[float]]] = None

    @property
    def current_target(self) -> SquareTarget:
        idx = min(self.target_index, len(self.targets) - 1)
        return self.targets[idx]

    @property
    def progress(self) -> float:
        if self.completed:
            return 1.0
        hold = max(0.1, float(self.current_target.hold_seconds))
        return max(0.0, min(1.0, self.hold_elapsed / hold))

    @staticmethod
    def _extract_body_metrics(
        pixel_joints: Optional[List[Tuple[float, float, float]]],
        kinect_joints: Optional[List[Tuple[float, float, float, float]]],
        frame_w: int,
        frame_h: int,
    ) -> Dict[str, Optional[float]]:
        """
        Extracts normalized raw/mirrored X, shoulder width, head/feet framing, and 3D (X, Z)
        from the 25 Kinect v2 joints (skalitz/kinematics/landmarks.py indices).
        """
        out: Dict[str, Optional[float]] = {
            "raw_x": None,
            "mirror_x": None,
            "head_y": None,
            "feet_y": None,
            "head_visible": 0.0,
            "hips_visible": 0.0,
            "knees_visible": 0.0,
            "feet_visible": 0.0,
            "sh_w": None,
            "z_mono_m": None,
            "z_m": None,
            "world_x": None,
        }
        if not pixel_joints or frame_w <= 0 or frame_h <= 0:
            return out

        def _pj(idx: int) -> Optional[Tuple[float, float, float]]:
            if idx < len(pixel_joints):
                px, py, conf = pixel_joints[idx]
                if math.isfinite(px) and math.isfinite(py) and conf > 0.25:
                    return (float(px) / float(frame_w), float(py) / float(frame_h), float(conf))
            return None

        hip = _pj(0)
        sh_c = _pj(2)
        head = _pj(3)
        sh_l = _pj(4)
        sh_r = _pj(8)
        knee_l = _pj(13)
        ank_l = _pj(14)
        foot_l = _pj(15)
        knee_r = _pj(17)
        ank_r = _pj(18)
        foot_r = _pj(19)

        if hip is not None and 0.0 <= hip[1] <= 0.96:
            raw_x = hip[0]
        elif sh_c is not None:
            raw_x = sh_c[0]
        elif sh_l is not None and sh_r is not None:
            raw_x = 0.5 * (sh_l[0] + sh_r[0])
        else:
            raw_x = None

        if raw_x is not None:
            raw_x = max(0.0, min(1.0, raw_x))
            out["raw_x"] = raw_x
            out["mirror_x"] = 1.0 - raw_x

        if sh_l is not None and sh_r is not None and min(sh_l[2], sh_r[2]) >= 0.45:
            sh_w = abs(sh_r[0] - sh_l[0])
            if 0.04 <= sh_w <= 0.95:
                out["sh_w"] = sh_w
                # True monocular physical distance from apparent angular shoulder width
                span_est = PlaySpaceCalibrator.NOMINAL_SHOULDER_WIDTH_M / sh_w
                tan_half = math.tan(math.radians(PlaySpaceCalibrator.WEBCAM_NOMINAL_HFOV_DEG * 0.5))
                out["z_mono_m"] = span_est / (2.0 * tan_half)

        if head is not None:
            out["head_y"] = head[1]
            out["head_visible"] = 1.0 if (0.02 <= head[1] <= 0.72) else 0.0

        hips_ok = bool(hip is not None and hip[2] >= 0.45 and 0.22 <= hip[1] <= 0.94)
        out["hips_visible"] = 1.0 if hips_ok else 0.0

        knee_ys = [
            k[1] for k in (knee_l, knee_r)
            if k is not None and k[2] >= 0.40 and 0.35 <= k[1] <= 0.965
        ]
        knees_ok = bool(hips_ok and len(knee_ys) >= 1)
        out["knees_visible"] = 1.0 if knees_ok else 0.0

        foot_ys = []
        for cand in (foot_l, foot_r, ank_l, ank_r):
            if cand is not None and cand[2] >= 0.35 and 0.45 <= cand[1] <= 0.985:
                foot_ys.append(cand[1])
        if hips_ok and len(foot_ys) >= 2:
            fy = max(foot_ys)
            out["feet_y"] = fy
            out["feet_visible"] = 1.0 if fy <= 0.965 else 0.0
        elif hips_ok and len(foot_ys) == 1:
            fy = foot_ys[0]
            out["feet_y"] = fy
            out["feet_visible"] = 1.0 if fy <= 0.955 else 0.0

        if kinect_joints and len(kinect_joints) > 20:
            zs = []
            for j_idx in (0, 1, 20, 3):   # SpineBase, SpineMid, SpineShoulder, Head
                jx, _jy, jz, jc = kinect_joints[j_idx]
                if math.isfinite(jz) and 0.35 <= jz <= 5.0 and jc > 0.25:
                    zs.append(float(jz))
            z_med = _median(zs)
            if z_med is not None:
                out["z_m"] = z_med
            hx, _hy, hz, hc = kinect_joints[0]
            if math.isfinite(hx) and math.isfinite(hz) and hc > 0.25:
                out["world_x"] = float(hx)

        return out

    def _resolve_physical_distance_m(
        self,
        m: Dict[str, Optional[float]],
        stereo_z_m: Optional[float],
    ) -> Optional[float]:
        """
        Resolves true physical camera-to-player distance (m):
        - When real depth is available (`stereo_z_m`), always use it.
        - On monocular webcams (`not is_pscam`), NEVER use `kinect_joints.z` because
          SkeletonCalibrator normalizes it to ~2.10 m for Just Dance; estimate real Z
          from apparent shoulder width (`z_mono_m`) instead!
        """
        if stereo_z_m is not None and 0.35 <= float(stereo_z_m) <= 5.0:
            return float(stereo_z_m)
        if not self.is_pscam and m.get("z_mono_m") is not None:
            return float(m["z_mono_m"])
        if m.get("z_m") is not None:
            return float(m["z_m"])
        return m.get("z_mono_m")

    # -------------------------------------------------------------- Stage 1
    def observe_check_frame(
        self,
        *,
        tracked: bool,
        lighting_luma: float,
        pixel_joints: Optional[List[Tuple[float, float, float]]],
        kinect_joints: Optional[List[Tuple[float, float, float, float]]],
        frame_w: int,
        frame_h: int,
        stereo_z_m: Optional[float] = None,
        floor_y_norm: Optional[float] = None,
        pitch_deg: float = 0.0,
    ) -> PlaySpaceLiveStatus:
        luma = max(0.0, min(255.0, float(lighting_luma)))
        self._luma_samples.append(luma)
        if len(self._luma_samples) > 120:
            self._luma_samples.pop(0)

        m = self._extract_body_metrics(pixel_joints, kinect_joints, frame_w, frame_h)
        dist_m = self._resolve_physical_distance_m(m, stereo_z_m)
        eff_floor = floor_y_norm if (floor_y_norm is not None and 0.55 <= floor_y_norm <= 0.99) else m["feet_y"]
        head_vis = bool(tracked and m["head_visible"] and m["head_visible"] > 0.5)
        feet_vis = bool(tracked and m["feet_visible"] and m["feet_visible"] > 0.5)
        mirror_x = float(m["mirror_x"]) if m["mirror_x"] is not None else 0.5
        compact_hint = bool(
            tracked and ((dist_m is not None and dist_m < 1.65) or not feet_vis)
        )
        return PlaySpaceLiveStatus(
            tracked=bool(tracked and m["raw_x"] is not None),
            lighting_luma=luma,
            lighting_ok=(luma >= self.MIN_LUMA_OK),
            head_visible=head_vis,
            feet_visible=feet_vis,
            distance_m=dist_m,
            floor_y_norm=eff_floor,
            pitch_deg=float(pitch_deg or 0.0),
            player_nx_mirror=mirror_x,
            player_z_m=dist_m,
            compact_hint=compact_hint,
        )

    # -------------------------------------------------------------- Stage 2
    def observe_clear_room_frame(
        self,
        *,
        dt: float,
        tracked: bool,
        empty_depth_median_m: Optional[float] = None,
    ) -> Dict[str, object]:
        """
        Stage 2: 'Step out of the room' 5-second countdown.
        Counts down while the room is empty (no dancer tracked) and collects empty-room
        background depth samples. Resets smoothly if a person walks back into view.
        """
        dt_s = max(0.004, min(0.20, float(dt)))
        just_ticked = False
        just_completed = False

        if self.clear_completed:
            return {
                "completed": True,
                "just_completed": False,
                "room_clear": True,
                "remaining_s": 0.0,
                "countdown_int": 0,
                "progress": 1.0,
                "just_ticked": False,
                "hint": "Empty room scanned!",
            }

        room_clear = not bool(tracked)
        if room_clear:
            self.clear_elapsed = min(self.clear_room_seconds, self.clear_elapsed + dt_s)
            if empty_depth_median_m is not None and 0.6 <= float(empty_depth_median_m) <= 6.0:
                self._empty_room_z_samples.append(float(empty_depth_median_m))
            remaining = max(0.0, self.clear_room_seconds - self.clear_elapsed)
            cd_int = int(math.ceil(remaining)) if remaining > 0.0 else 0
            if self._last_clear_countdown is None or cd_int < self._last_clear_countdown:
                if cd_int > 0:
                    just_ticked = True
                self._last_clear_countdown = cd_int
            if self.clear_elapsed >= self.clear_room_seconds:
                self.clear_completed = True
                just_completed = True
                self.adapt_grid_from_empty_room()
            hint = f"Room clear — scanning empty space ({cd_int}s)..." if cd_int > 0 else "Empty room scanned!"
        else:
            # Person still in frame: reset timer so the scan is genuinely empty
            self.clear_elapsed = 0.0
            self._last_clear_countdown = None
            remaining = self.clear_room_seconds
            cd_int = int(math.ceil(self.clear_room_seconds))
            hint = f"Step completely out of the camera's view ({cd_int}s scan)."

        progress = max(0.0, min(1.0, self.clear_elapsed / self.clear_room_seconds))
        return {
            "completed": self.clear_completed,
            "just_completed": just_completed,
            "room_clear": room_clear,
            "remaining_s": remaining,
            "countdown_int": cd_int,
            "progress": progress,
            "just_ticked": just_ticked,
            "hint": hint,
        }

    # -------------------------------------------------------------- Stage 3
    def _record_bucket(self, key: str, sample: Dict[str, Optional[float]]) -> None:
        bucket = self._captured[key]
        for field in (
            "raw_x", "mirror_x", "z_m", "floor_y", "pitch_deg",
            "sh_w", "world_x", "feet_vis", "knees_vis", "hips_vis",
        ):
            val = sample.get(field)
            if val is not None and math.isfinite(float(val)):
                bucket[field].append(float(val))

    def _compute_grid_z_norm(self, dist_m: Optional[float], sh_w: Optional[float]) -> float:
        """Maps live depth (or monocular shoulder scale relative to neutral entry) to floor row [0.1..0.9]."""
        if dist_m is not None and self.entry_ref_z_m is not None:
            # Negative delta (closer than neutral) -> larger v (towards row 2 = front)
            delta = float(self.entry_ref_z_m) - float(dist_m)
            return max(0.12, min(0.88, 0.50 + delta / 0.70))
        if sh_w is not None and self.entry_ref_sh_w is not None and self.entry_ref_sh_w > 0.05:
            ratio = float(sh_w) / float(self.entry_ref_sh_w)
            return max(0.12, min(0.88, 0.50 + (ratio - 1.0) * 2.2))
        if dist_m is not None and 0.8 <= dist_m <= 4.0:
            z_n = 1.0 - (float(dist_m) - 1.1) / 2.2
            return max(0.15, min(0.85, z_n))
        return 0.50

    def observe_square_frame(
        self,
        *,
        dt: float,
        tracked: bool,
        lighting_luma: float,
        pixel_joints: Optional[List[Tuple[float, float, float]]],
        kinect_joints: Optional[List[Tuple[float, float, float, float]]],
        frame_w: int,
        frame_h: int,
        stereo_z_m: Optional[float] = None,
        floor_y_norm: Optional[float] = None,
        pitch_deg: float = 0.0,
    ) -> Dict[str, object]:
        """
        Stage 3 controller:
          - Phase A (`entry_ready=False`): waits for the dancer to stand in the room for
            `entry_presence_seconds` (3.0 s) BEFORE lighting up the white beam & white target square.
            Learns neutral standing reference (`entry_ref_z_m`, `entry_ref_sh_w`, center X).
          - Phase B (`entry_ready=True`): guides Left -> Right -> Front -> Back white squares.
        """
        dt_s = max(0.004, min(0.20, float(dt)))
        luma = max(0.0, min(255.0, float(lighting_luma)))
        self._luma_samples.append(luma)
        if len(self._luma_samples) > 180:
            self._luma_samples.pop(0)

        m = self._extract_body_metrics(pixel_joints, kinect_joints, frame_w, frame_h)
        dist_m = self._resolve_physical_distance_m(m, stereo_z_m)
        eff_floor = floor_y_norm if (floor_y_norm is not None and 0.55 <= floor_y_norm <= 0.99) else m["feet_y"]
        sample: Dict[str, Optional[float]] = {
            "raw_x": m["raw_x"],
            "mirror_x": m["mirror_x"],
            "z_m": dist_m,
            "floor_y": eff_floor,
            "pitch_deg": float(pitch_deg or 0.0),
            "sh_w": m["sh_w"],
            "world_x": m["world_x"],
            "feet_vis": m["feet_visible"],
            "knees_vis": m["knees_visible"],
            "hips_vis": m["hips_visible"],
        }
        has_body = bool(tracked and m["mirror_x"] is not None)
        if has_body:
            self._last_sample = sample

        mirror_x = float(m["mirror_x"]) if has_body else 0.5
        grid_z_norm = self._compute_grid_z_norm(dist_m, m["sh_w"])
        target = self.current_target

        # ---- Phase A: 3-second presence gate before activating the white beam ----
        if not self.entry_ready:
            just_activated = False
            just_ticked = False
            if has_body:
                self.entry_elapsed = min(self.entry_presence_seconds, self.entry_elapsed + dt_s)
                if m["raw_x"] is not None:
                    self._entry_raw_x.append(float(m["raw_x"]))
                if dist_m is not None:
                    self._entry_z.append(float(dist_m))
                if m["sh_w"] is not None:
                    self._entry_sh_w.append(float(m["sh_w"]))
                if eff_floor is not None:
                    self._entry_floor_y.append(float(eff_floor))
                self._entry_pitch_deg.append(float(pitch_deg or 0.0))
                if m["feet_visible"] is not None:
                    self._entry_feet_vis.append(float(m["feet_visible"]))
                if m["knees_visible"] is not None:
                    self._entry_knees_vis.append(float(m["knees_visible"]))
                if m["hips_visible"] is not None:
                    self._entry_hips_vis.append(float(m["hips_visible"]))

                rem = max(0.0, self.entry_presence_seconds - self.entry_elapsed)
                cd = int(math.ceil(rem)) if rem > 0.0 else 0
                if self._last_entry_countdown is None or cd < self._last_entry_countdown:
                    if cd > 0:
                        just_ticked = True
                    self._last_entry_countdown = cd

                if self.entry_elapsed >= self.entry_presence_seconds:
                    self.entry_ready = True
                    just_activated = True
                    self.entry_ref_z_m = _median(self._entry_z)
                    self.entry_ref_sh_w = _median(self._entry_sh_w)
                hint = f"Player detected — hold steady ({cd}s)..." if cd > 0 else "Ready! Move to the white square."
            else:
                self.entry_elapsed = max(0.0, self.entry_elapsed - dt_s * 1.2)
                self._last_entry_countdown = None
                rem = max(0.0, self.entry_presence_seconds - self.entry_elapsed)
                hint = "Step back into the center of the play space."

            entry_prog = max(0.0, min(1.0, self.entry_elapsed / self.entry_presence_seconds))
            return {
                "phase": "entry_wait" if not self.entry_ready else "squares",
                "beam_active": self.entry_ready,
                "completed": False,
                "target": target,
                "target_index": 0,
                "total_targets": len(self.targets),
                "progress": entry_prog if not self.entry_ready else 0.0,
                "in_target": False,
                "tracked": has_body,
                "player_nx_mirror": mirror_x,
                "player_z_m": dist_m,
                "player_z_norm": 0.50,
                "hint": hint,
                "just_advanced": just_activated,
                "just_ticked": just_ticked,
            }

        # ---- Phase B: 4-square sequence (Left -> Right -> Front -> Back) ----
        if self.completed:
            return {
                "phase": "done",
                "beam_active": True,
                "completed": True,
                "target": target,
                "target_index": len(self.targets) - 1,
                "total_targets": len(self.targets),
                "progress": 1.0,
                "in_target": True,
                "tracked": has_body,
                "player_nx_mirror": mirror_x,
                "player_z_m": dist_m,
                "player_z_norm": grid_z_norm,
                "hint": "Play space calibration complete!",
                "just_advanced": False,
                "just_ticked": False,
            }

        in_target = False
        just_advanced = False
        direction_hint = target.instruction

        if has_body:
            err_x = mirror_x - target.nx_target
            x_ok = abs(err_x) <= target.nx_tol

            if target.axis == "x":
                in_target = x_ok
                if not x_ok:
                    direction_hint = "Move slightly to your right." if err_x < -target.nx_tol else "Move slightly to your left."
            elif target.axis == "z_front":
                z_ok = False
                if dist_m is not None and self.entry_ref_z_m is not None:
                    z_ok = float(dist_m) <= (float(self.entry_ref_z_m) - self.z_step_delta_m)
                elif m["sh_w"] is not None and self.entry_ref_sh_w is not None:
                    z_ok = float(m["sh_w"]) >= (float(self.entry_ref_sh_w) * self.SH_W_FRONT_RATIO)
                in_target = x_ok and z_ok
                if not x_ok:
                    direction_hint = "Move toward the center."
                elif not z_ok:
                    direction_hint = "Take a step closer to the camera."
            elif target.axis == "z_back":
                z_ok = False
                if dist_m is not None and self.entry_ref_z_m is not None:
                    z_ok = float(dist_m) >= (float(self.entry_ref_z_m) + self.z_step_delta_m)
                elif m["sh_w"] is not None and self.entry_ref_sh_w is not None:
                    z_ok = float(m["sh_w"]) <= (float(self.entry_ref_sh_w) * self.SH_W_BACK_RATIO)
                in_target = x_ok and z_ok
                if not x_ok:
                    direction_hint = "Move toward the center."
                elif not z_ok:
                    direction_hint = "Take a step back away from the camera."

            if in_target:
                self.hold_elapsed = min(target.hold_seconds, self.hold_elapsed + dt_s)
                self._record_bucket(target.key, sample)
                direction_hint = "Great — hold still..."
                if self.hold_elapsed >= target.hold_seconds:
                    just_advanced = True
                    self.target_index += 1
                    self.hold_elapsed = 0.0
                    if self.target_index >= len(self.targets):
                        self.completed = True
                        direction_hint = "Play space calibration complete!"
            else:
                self.hold_elapsed = max(0.0, self.hold_elapsed - dt_s * 0.65)
        else:
            self.hold_elapsed = max(0.0, self.hold_elapsed - dt_s * 0.8)
            direction_hint = "Step into view of the camera."

        return {
            "phase": "squares",
            "beam_active": True,
            "completed": self.completed,
            "target": self.current_target,
            "target_index": min(self.target_index, len(self.targets) - 1),
            "total_targets": len(self.targets),
            "progress": self.progress,
            "in_target": in_target,
            "tracked": has_body,
            "player_nx_mirror": mirror_x,
            "player_z_m": dist_m,
            "player_z_norm": grid_z_norm,
            "hint": direction_hint,
            "just_advanced": just_advanced,
            "just_ticked": False,
        }

    def accept_current_position(self) -> bool:
        """
        Manual fallback for narrow rooms where a wall/furniture limits how far the user can step.
        If still in the 3s entry gate, immediately activates the beam; otherwise locks the active target.
        """
        if not self.entry_ready:
            self.entry_ready = True
            self.entry_ref_z_m = _median(self._entry_z) or (
                self._last_sample.get("z_m") if self._last_sample else None
            )
            self.entry_ref_sh_w = _median(self._entry_sh_w) or (
                self._last_sample.get("sh_w") if self._last_sample else None
            )
            return False
        if self.completed:
            return True
        target = self.current_target
        if self._last_sample is not None:
            self._record_bucket(target.key, self._last_sample)
        self.target_index += 1
        self.hold_elapsed = 0.0
        if self.target_index >= len(self.targets):
            self.completed = True
        return self.completed

    # -------------------------------------------------------------- Stage 4
    def finalize(self) -> PlaySpaceResult:
        """Computes final robust room geometry metrics from all collected samples."""
        l_b = self._captured.get("left", {})
        r_b = self._captured.get("right", {})
        f_b = self._captured.get("front", {})
        b_b = self._captured.get("back", {})

        # 1. Center optical offset in raw image coordinates (entry center + front/back center)
        center_raw_samples = self._entry_raw_x + f_b.get("raw_x", []) + b_b.get("raw_x", [])
        raw_x_center = _median(center_raw_samples)
        if raw_x_center is None:
            lx = _median(l_b.get("raw_x", []))
            rx = _median(r_b.get("raw_x", []))
            if lx is not None and rx is not None:
                raw_x_center = 0.5 * (lx + rx)
        center_offset = 0.0 if raw_x_center is None else max(-0.20, min(0.20, raw_x_center - 0.50))

        # 2. Front / Back / Neutral standing distance (m)
        front_z = _median(f_b.get("z_m", []))
        back_z = _median(b_b.get("z_m", []))
        empty_z = _median(self._empty_room_z_samples)

        z_neutral = self._entry_z or (l_b.get("z_m", []) + r_b.get("z_m", []))
        baseline_z = _median(z_neutral)
        if baseline_z is None and front_z is not None and back_z is not None:
            baseline_z = 0.5 * (front_z + back_z)
        if baseline_z is None:
            baseline_z = front_z or back_z or 2.10
        baseline_z = max(0.35, min(4.50, float(baseline_z)))

        if front_z is not None:
            front_z = max(0.30, min(4.50, float(front_z)))
        if back_z is not None:
            back_z = max(0.35, min(5.00, float(back_z)))
        if empty_z is not None:
            empty_z = max(0.50, min(6.00, float(empty_z)))

        # 3. Horizontal visible span (m)
        sh_w_med = _median(self._entry_sh_w) or _median(l_b.get("sh_w", []) + r_b.get("sh_w", []))
        if self.is_pscam:
            span_x = 2.0 * baseline_z * math.tan(math.radians(self.PS4_HFOV_DEG * 0.5))
        elif sh_w_med is not None and 0.04 <= sh_w_med <= 0.95:
            span_x = self.NOMINAL_SHOULDER_WIDTH_M / sh_w_med
        else:
            wx_l = _median(l_b.get("world_x", []))
            wx_r = _median(r_b.get("world_x", []))
            mx_l = _median(l_b.get("mirror_x", []))
            mx_r = _median(r_b.get("mirror_x", []))
            if (
                wx_l is not None
                and wx_r is not None
                and mx_l is not None
                and mx_r is not None
                and abs(mx_r - mx_l) >= 0.15
            ):
                span_x = abs(wx_r - wx_l) / abs(mx_r - mx_l)
            else:
                span_x = self.WEBCAM_DEFAULT_SPAN_M
        span_x = max(0.35, min(4.20, float(span_x)))

        # 4. Body framing, floor line & camera pitch across all collected samples
        feet_flags = (
            self._entry_feet_vis
            + l_b.get("feet_vis", [])
            + r_b.get("feet_vis", [])
            + f_b.get("feet_vis", [])
            + b_b.get("feet_vis", [])
        )
        knees_flags = (
            self._entry_knees_vis
            + l_b.get("knees_vis", [])
            + r_b.get("knees_vis", [])
            + f_b.get("knees_vis", [])
            + b_b.get("knees_vis", [])
        )
        hips_flags = (
            self._entry_hips_vis
            + l_b.get("hips_vis", [])
            + r_b.get("hips_vis", [])
            + f_b.get("hips_vis", [])
            + b_b.get("hips_vis", [])
        )
        feet_visible = ((sum(feet_flags) / len(feet_flags)) >= 0.5) if feet_flags else False
        knees_visible = ((sum(knees_flags) / len(knees_flags)) >= 0.5) if knees_flags else False
        hips_visible = ((sum(hips_flags) / len(hips_flags)) >= 0.5) if hips_flags else False

        if feet_visible:
            body_framing = "full"
        elif knees_visible:
            body_framing = "knees"
        elif hips_visible:
            body_framing = "upper"
        else:
            body_framing = "bust"

        floor_candidates = (
            self._entry_floor_y
            + l_b.get("floor_y", [])
            + r_b.get("floor_y", [])
            + f_b.get("floor_y", [])
            + b_b.get("floor_y", [])
        )
        floor_y = _median(floor_candidates) if feet_visible else None
        if floor_y is not None:
            floor_y = max(0.55, min(0.99, float(floor_y)))

        pitch_all = (
            self._entry_pitch_deg
            + l_b.get("pitch_deg", [])
            + r_b.get("pitch_deg", [])
            + f_b.get("pitch_deg", [])
            + b_b.get("pitch_deg", [])
        )
        pitch_deg = _median(pitch_all)
        pitch_deg = max(-25.0, min(25.0, float(pitch_deg if pitch_deg is not None else 0.0)))

        # 5. Lighting & space classification
        luma_med = _median(self._luma_samples)
        luma_val = float(luma_med) if luma_med is not None else 100.0
        lighting_ok = luma_val >= self.MIN_LUMA_OK

        if baseline_z < 1.65 or (not feet_visible) or span_x < 1.75:
            tier = "compact"
            recommend_small = True
        elif baseline_z > 2.00 and span_x >= 2.40:
            tier = "wide"
            recommend_small = False
        else:
            tier = "standard"
            recommend_small = False

        total_samples = len(self._entry_raw_x) + sum(len(b.get("raw_x", [])) for b in self._captured.values())

        return PlaySpaceResult(
            baseline_z_m=round(baseline_z, 3),
            center_x_offset_norm=round(center_offset, 4),
            span_x_m=round(span_x, 3),
            floor_y_norm=(round(floor_y, 4) if floor_y is not None else None),
            pitch_deg=round(pitch_deg, 3),
            lighting_luma=round(luma_val, 1),
            lighting_ok=lighting_ok,
            feet_visible=feet_visible,
            play_space_tier=tier,
            recommend_small_space=recommend_small,
            samples_count=int(total_samples),
            front_z_m=(round(front_z, 3) if front_z is not None else None),
            back_z_m=(round(back_z, 3) if back_z is not None else None),
            empty_room_z_m=(round(empty_z, 3) if empty_z is not None else None),
            body_framing=body_framing,
            calibrated_via_wizard=True,
        )


@dataclass(frozen=True)
class PlaySpaceScoreReport:
    """User-friendly 0-100 room score and plain-language summary for UI display."""

    score: int
    rating: str
    headline: str
    distance_label: str
    space_label: str
    camera_label: str
    lighting_label: str
    tip: str


def compute_play_space_score(data: object) -> PlaySpaceScoreReport:
    """
    Converts a `PlaySpaceResult` or a cached `room_calibration_cache` dict into a
    0-100 Room Score and plain-language descriptions for non-technical users.
    """
    if isinstance(data, PlaySpaceResult):
        d: Dict[str, object] = data.to_cache_kwargs()
    elif isinstance(data, dict):
        d = data
    else:
        d = {}

    def _f(key: str) -> Optional[float]:
        v = d.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return float(v)
        return None

    dist_m = _f("baseline_z_m")
    front_m = _f("front_z_m")
    back_m = _f("back_z_m")
    span_m = _f("span_x_m")
    pitch_deg = _f("pitch_deg") or 0.0
    luma = _f("lighting_luma")
    feet_vis = bool(d.get("feet_visible", d.get("floor_y_norm") is not None))
    tier = str(d.get("play_space_tier", "") or "").strip().lower()
    raw_framing = str(d.get("body_framing", "") or "").strip().lower()
    if raw_framing in ("full", "knees", "upper", "bust"):
        body_framing = raw_framing
    else:
        body_framing = "full" if feet_vis else ("bust" if (dist_m is not None and dist_m < 1.15) else "upper")

    # 1. Distance & Depth (0-35 pts)
    if dist_m is None:
        dist_pts = 18.0
        dist_label = "Not measured yet"
    else:
        if 1.75 <= dist_m <= 2.60:
            dist_pts = 35.0
            dist_tag = "Ideal"
        elif 1.45 <= dist_m < 1.75:
            dist_pts = 22.0 + 13.0 * ((dist_m - 1.45) / 0.30)
            dist_tag = "Slightly close"
        elif 1.10 <= dist_m < 1.45:
            dist_pts = 10.0 + 12.0 * ((dist_m - 1.10) / 0.35)
            dist_tag = "Close"
        elif dist_m < 1.10:
            dist_pts = max(0.0, 10.0 * ((dist_m - 0.35) / 0.75))
            dist_tag = "Way too close"
        elif 2.60 < dist_m <= 3.30:
            dist_pts = 25.0 + 10.0 * (1.0 - (dist_m - 2.60) / 0.70)
            dist_tag = "A bit far"
        else:
            dist_pts = 15.0
            dist_tag = "Too far"

        dist_label = f"{dist_tag} ({dist_m:.1f} m)"
        if front_m is not None and back_m is not None and back_m > front_m + 0.15:
            dist_label += f"  •  Step range {front_m:.1f}–{back_m:.1f} m"

    # 2. Play Area Width (0-25 pts)
    if span_m is not None:
        if span_m >= 2.35:
            space_pts = 25.0
        elif span_m >= 1.75:
            space_pts = 17.0 + 8.0 * ((span_m - 1.75) / 0.60)
        elif span_m >= 1.20:
            space_pts = 8.0 + 9.0 * ((span_m - 1.20) / 0.55)
        else:
            space_pts = max(0.0, 8.0 * ((span_m - 0.35) / 0.85))
    elif tier == "wide":
        space_pts = 25.0
    elif tier == "standard":
        space_pts = 20.0
    elif tier == "compact":
        space_pts = 12.0
    else:
        space_pts = 16.0

    if span_m is not None and span_m < 1.20:
        space_label = "Too narrow — step back from camera"
    elif tier == "wide" or (not tier and span_m is not None and span_m >= 2.35):
        space_label = "Wide room — plenty of room to move"
    elif tier == "compact" or (not tier and ((span_m is not None and span_m < 1.75) or (dist_m is not None and dist_m < 1.65))):
        space_label = "Compact room — cozy play area"
    else:
        space_label = "Standard room — comfortable dance space"
    if span_m is not None:
        space_label += f" (~{span_m:.1f} m wide)"

    # 3. Framing & Camera Angle (0-20 pts)
    if body_framing == "full":
        cam_pts = 20.0
        body_str = "Full body visible"
    elif body_framing == "knees":
        cam_pts = 13.0
        body_str = "Most of body visible (feet cut off)"
    elif body_framing == "upper":
        cam_pts = 7.0
        body_str = "Upper body only (legs cut off)"
    else:
        cam_pts = 2.0
        body_str = "Too close — only shoulders/head visible"

    if abs(pitch_deg) > 10.0:
        cam_pts = max(1.0, cam_pts - min(6.0, (abs(pitch_deg) - 10.0) * 0.5))
    if abs(pitch_deg) <= 5.0:
        tilt_str = "camera level"
    elif pitch_deg < -5.0:
        tilt_str = "tilted slightly down"
    else:
        tilt_str = "tilted slightly up"
    camera_label = f"{body_str}  •  {tilt_str}"

    # 4. Lighting (0-20 pts)
    if luma is None:
        light_pts = 15.0
        lighting_label = "Not checked yet"
    elif luma >= 90.0:
        light_pts = 20.0
        lighting_label = "Well lit — crisp and clear"
    elif luma >= 55.0:
        light_pts = 14.0 + 6.0 * ((luma - 55.0) / 35.0)
        lighting_label = "Good lighting"
    elif luma >= 40.0:
        light_pts = 9.0 + 5.0 * ((luma - 40.0) / 15.0)
        lighting_label = "Slightly dim — more light helps"
    else:
        light_pts = max(4.0, 9.0 * (luma / 40.0))
        lighting_label = "Too dark — turn on a light"

    raw_score = dist_pts + space_pts + cam_pts + light_pts
    # Realism caps: bright monitor light must never turn a sitting/close-up view into 'Good'/'Excellent'
    too_close_or_bust = (
        body_framing == "bust"
        or (dist_m is not None and dist_m < 1.10)
        or (span_m is not None and span_m < 1.20)
    )
    if too_close_or_bust:
        raw_score = min(raw_score, 42.0)
    elif dist_m is not None and dist_m < 1.40:
        raw_score = min(raw_score, 64.0)
    elif not feet_vis:
        raw_score = min(raw_score, 74.0)

    score = int(max(0, min(100, round(raw_score))))

    if score >= 85:
        rating = "Excellent"
        headline = "Your play space is set up great for full-body dancing."
    elif score >= 68:
        rating = "Good"
        headline = "Ready to dance with solid, reliable tracking."
    elif score >= 50:
        rating = "Fair"
        headline = "Playable space — a small tweak or two will make it even better."
    else:
        rating = "Needs Adjustment"
        if too_close_or_bust:
            headline = "You're too close to the camera (or sitting down) — step back so it sees your whole body."
        else:
            headline = "Your camera has a tough view — try adjusting light or distance."

    tips: List[str] = []
    if too_close_or_bust:
        tips.append("Stand up and step back at least 1.5 m from the camera.")
    if luma is not None and luma < 48.0:
        tips.append("Turn on a room light so the camera sees your arms clearly.")
    if tier == "compact" or (dist_m is not None and dist_m < 1.65) or not feet_vis:
        tips.append("Enable Small Space Assist in Tracking for smoother moves in tighter rooms.")
    if abs(pitch_deg) > 12.0:
        tips.append("Aim the camera a little straighter toward your chest.")
    tip = " ".join(tips) if tips else "Everything looks well balanced — you're ready to dance!"

    return PlaySpaceScoreReport(
        score=score,
        rating=rating,
        headline=headline,
        distance_label=dist_label,
        space_label=space_label,
        camera_label=camera_label,
        lighting_label=lighting_label,
        tip=tip,
    )


# Guided Play Space Calibration (Skalitz Tuner: Calibration tab, 4-step wizard and the saved profile in the
# engine) is still in development and is off in releases. Developers turn it on with LEGACYPSCAM_DEV_PLAY_SPACE=1.
PLAY_SPACE_CALIBRATION_ENABLED = False


def play_space_calibration_enabled() -> bool:
    """True when the guided Play Space Calibration is available (release flag or developer override)."""
    return bool(PLAY_SPACE_CALIBRATION_ENABLED) or os.environ.get("LEGACYPSCAM_DEV_PLAY_SPACE", "").strip() == "1"


def is_room_calibration_usable(entry: object) -> bool:
    """
    Safety gate deciding whether a saved `room_calibration_cache` entry from the
    Skalitz Tuner is physically valid to apply to live tracking.
    Rejects close-up/desk calibrations (`body_framing == 'bust'`, `baseline_z_m < 1.10`,
    or `span_x_m < 1.20`) so a sitting test never degrades live dance tracking.
    """
    if not play_space_calibration_enabled():
        return False
    if not isinstance(entry, dict) or not bool(entry.get("calibrated_via_wizard")):
        return False
    framing = str(entry.get("body_framing", "") or "").strip().lower()
    if framing == "bust":
        return False
    bz = entry.get("baseline_z_m")
    if isinstance(bz, (int, float)) and not isinstance(bz, bool) and float(bz) < 1.10:
        return False
    sx = entry.get("span_x_m")
    if isinstance(sx, (int, float)) and not isinstance(sx, bool) and float(sx) < 1.20:
        return False
    return True


__all__ = [
    "SquareTarget",
    "DEFAULT_SQUARE_TARGETS",
    "build_adaptive_grid_layout",
    "PlaySpaceLiveStatus",
    "PlaySpaceResult",
    "PlaySpaceScoreReport",
    "PlaySpaceCalibrator",
    "compute_play_space_score",
    "is_room_calibration_usable",
    "PLAY_SPACE_CALIBRATION_ENABLED",
    "play_space_calibration_enabled",
]
