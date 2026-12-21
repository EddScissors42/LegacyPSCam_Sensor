"""
Play Space Calibration state machine and room-geometry math for Legacy PSCam Sensor.

Pure Python/NumPy module inside `skalitz/kinematics/` (strictly isolated: zero PySide6,
zero UI, zero sensor/hardware, zero MediaPipe, zero Win32). Guides a 3-point room setup
(Center -> Left -> Right) inspired by classic console floor calibration and produces
validated room metrics for persistence in `room_calibration_cache`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple


# Default 3-square calibration sequence on a 5x3 perspective floor grid (mirrored display coordinates:
# nx=0.0 is viewer's left, nx=1.0 is viewer's right).
@dataclass(frozen=True)
class SquareTarget:
    key: str
    title: str
    instruction: str
    grid_col: int        # 0..4 (left to right on the 5x3 grid)
    grid_row: int        # 0..2 (far to near)
    nx_target: float     # target horizontal position in mirrored view (0..1)
    nx_tol: float = 0.11
    hold_seconds: float = 1.4


DEFAULT_SQUARE_TARGETS: Tuple[SquareTarget, ...] = (
    SquareTarget(
        key="center",
        title="Center",
        instruction="Stand naturally in the middle of your play space.",
        grid_col=2,
        grid_row=1,
        nx_target=0.50,
        nx_tol=0.11,
        hold_seconds=1.4,
    ),
    SquareTarget(
        key="left",
        title="Left",
        instruction="Take a comfortable step left onto the white square.",
        grid_col=1,
        grid_row=1,
        nx_target=0.31,
        nx_tol=0.11,
        hold_seconds=1.4,
    ),
    SquareTarget(
        key="right",
        title="Right",
        instruction="Take a comfortable step right onto the white square.",
        grid_col=3,
        grid_row=1,
        nx_target=0.69,
        nx_tol=0.11,
        hold_seconds=1.4,
    ),
)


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
    calibrated_via_wizard: bool = True

    def to_cache_kwargs(self) -> Dict[str, object]:
        return {
            "pitch_deg": self.pitch_deg,
            "floor_y_norm": self.floor_y_norm,
            "baseline_z_m": self.baseline_z_m,
            "center_x_offset_norm": self.center_x_offset_norm,
            "span_x_m": self.span_x_m,
            "lighting_luma": self.lighting_luma,
            "feet_visible": self.feet_visible,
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
    Pure state machine and robust metric estimator for the 3-step Play Space Calibration Wizard.
    """

    MIN_LUMA_OK = 48.0
    NOMINAL_SHOULDER_WIDTH_M = 0.39
    PS4_HFOV_DEG = 76.3
    WEBCAM_DEFAULT_SPAN_M = 2.20

    def __init__(
        self,
        *,
        is_pscam: bool = False,
        targets: Tuple[SquareTarget, ...] = DEFAULT_SQUARE_TARGETS,
    ) -> None:
        self.is_pscam = bool(is_pscam)
        self.targets = targets
        self.reset()

    def reset(self) -> None:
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
        from Kinect-20 joints (skalitz/kinematics/landmarks.py indices).
        """
        out: Dict[str, Optional[float]] = {
            "raw_x": None,
            "mirror_x": None,
            "head_y": None,
            "feet_y": None,
            "head_visible": 0.0,
            "feet_visible": 0.0,
            "sh_w": None,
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

        # Kinect-20 indices: 0=HIP_CENTER, 2=SHOULDER_CENTER, 3=HEAD, 4=SH_L, 8=SH_R,
        # 14=ANKLE_L, 15=FOOT_L, 18=ANKLE_R, 19=FOOT_R
        hip = _pj(0)
        sh_c = _pj(2)
        head = _pj(3)
        sh_l = _pj(4)
        sh_r = _pj(8)
        ank_l = _pj(14)
        foot_l = _pj(15)
        ank_r = _pj(18)
        foot_r = _pj(19)

        if hip is not None:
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
            if 0.05 <= sh_w <= 0.65:
                out["sh_w"] = sh_w

        if head is not None:
            out["head_y"] = head[1]
            out["head_visible"] = 1.0 if (0.02 <= head[1] <= 0.70) else 0.0

        # Feet visibility requires at least one ankle/foot clearly inside the frame bottom
        foot_ys = []
        for cand in (foot_l, foot_r, ank_l, ank_r):
            if cand is not None and cand[2] >= 0.35 and 0.45 <= cand[1] <= 0.985:
                foot_ys.append(cand[1])
        if len(foot_ys) >= 2:
            fy = max(foot_ys)
            out["feet_y"] = fy
            out["feet_visible"] = 1.0 if fy <= 0.965 else 0.0
        elif len(foot_ys) == 1:
            fy = foot_ys[0]
            out["feet_y"] = fy
            out["feet_visible"] = 1.0 if fy <= 0.955 else 0.0

        if kinect_joints and len(kinect_joints) > 3:
            zs = []
            for j_idx in (0, 1, 2, 3):
                jx, _jy, jz, jc = kinect_joints[j_idx]
                if math.isfinite(jz) and 0.6 <= jz <= 5.0 and jc > 0.25:
                    zs.append(float(jz))
            z_med = _median(zs)
            if z_med is not None:
                out["z_m"] = z_med
            hx, _hy, hz, hc = kinect_joints[0]
            if math.isfinite(hx) and math.isfinite(hz) and hc > 0.25:
                out["world_x"] = float(hx)

        return out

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
        dist_m = stereo_z_m if (stereo_z_m is not None and 0.6 <= stereo_z_m <= 5.0) else m["z_m"]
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

    def _record_bucket(self, key: str, sample: Dict[str, Optional[float]]) -> None:
        bucket = self._captured[key]
        for field in ("raw_x", "mirror_x", "z_m", "floor_y", "pitch_deg", "sh_w", "world_x", "feet_vis"):
            val = sample.get(field)
            if val is not None and math.isfinite(float(val)):
                bucket[field].append(float(val))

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
        Advances the active 'Move to the white square' step and returns live UI state.
        """
        dt_s = max(0.004, min(0.20, float(dt)))
        luma = max(0.0, min(255.0, float(lighting_luma)))
        self._luma_samples.append(luma)
        if len(self._luma_samples) > 180:
            self._luma_samples.pop(0)

        m = self._extract_body_metrics(pixel_joints, kinect_joints, frame_w, frame_h)
        dist_m = stereo_z_m if (stereo_z_m is not None and 0.6 <= stereo_z_m <= 5.0) else m["z_m"]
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
        }
        has_body = bool(tracked and m["mirror_x"] is not None)
        if has_body:
            self._last_sample = sample

        target = self.current_target
        mirror_x = float(m["mirror_x"]) if has_body else 0.5
        in_target = False
        direction_hint = target.instruction

        if self.completed:
            return {
                "completed": True,
                "target": target,
                "target_index": len(self.targets) - 1,
                "total_targets": len(self.targets),
                "progress": 1.0,
                "in_target": True,
                "tracked": has_body,
                "player_nx_mirror": mirror_x,
                "player_z_m": dist_m,
                "hint": "Play space calibration complete!",
                "just_advanced": False,
            }

        just_advanced = False
        if has_body:
            err_x = mirror_x - target.nx_target
            in_target = abs(err_x) <= target.nx_tol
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
                # Gentle decay so brief wobbles never abruptly wipe progress
                self.hold_elapsed = max(0.0, self.hold_elapsed - dt_s * 0.65)
                if err_x < -target.nx_tol:
                    direction_hint = "Move slightly to your right."
                else:
                    direction_hint = "Move slightly to your left."
        else:
            self.hold_elapsed = max(0.0, self.hold_elapsed - dt_s * 0.8)
            direction_hint = "Step into view of the camera."

        return {
            "completed": self.completed,
            "target": self.current_target,
            "target_index": min(self.target_index, len(self.targets) - 1),
            "total_targets": len(self.targets),
            "progress": self.progress,
            "in_target": in_target,
            "tracked": has_body,
            "player_nx_mirror": mirror_x,
            "player_z_m": dist_m,
            "hint": direction_hint,
            "just_advanced": just_advanced,
        }

    def accept_current_position(self) -> bool:
        """
        Manual fallback for narrow rooms where a wall/furniture prevents stepping all the way
        to the target column. Records the latest tracked sample for the active target and advances.
        """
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

    def finalize(self) -> PlaySpaceResult:
        """Computes final robust room geometry metrics from all collected square samples."""
        c_b = self._captured.get("center", {})
        l_b = self._captured.get("left", {})
        r_b = self._captured.get("right", {})

        # 1. Center optical offset in raw image coordinates (raw_x - 0.50)
        raw_x_center = _median(c_b.get("raw_x", []))
        center_offset = 0.0 if raw_x_center is None else max(-0.20, min(0.20, raw_x_center - 0.50))

        # 2. Baseline distance (m)
        z_all = c_b.get("z_m", []) or (l_b.get("z_m", []) + r_b.get("z_m", []))
        baseline_z = _median(z_all)
        if baseline_z is None:
            baseline_z = 2.10
        baseline_z = max(0.90, min(4.50, float(baseline_z)))

        # 3. Horizontal visible span (m)
        sh_w_med = _median(c_b.get("sh_w", []))
        if self.is_pscam:
            span_x = 2.0 * baseline_z * math.tan(math.radians(self.PS4_HFOV_DEG * 0.5))
        elif sh_w_med is not None and 0.07 <= sh_w_med <= 0.45:
            span_x = self.NOMINAL_SHOULDER_WIDTH_M / sh_w_med
        else:
            # Estimate from left/right world_x spread if available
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
        span_x = max(1.40, min(3.60, float(span_x)))

        # 4. Floor line & camera pitch
        feet_flags = c_b.get("feet_vis", []) + l_b.get("feet_vis", []) + r_b.get("feet_vis", [])
        feet_vis_ratio = (sum(feet_flags) / len(feet_flags)) if feet_flags else 0.0
        feet_visible = feet_vis_ratio >= 0.5

        floor_candidates = (
            c_b.get("floor_y", []) + l_b.get("floor_y", []) + r_b.get("floor_y", [])
        )
        floor_y = _median(floor_candidates) if feet_visible else None
        if floor_y is not None:
            floor_y = max(0.55, min(0.99, float(floor_y)))

        pitch_all = c_b.get("pitch_deg", []) + l_b.get("pitch_deg", []) + r_b.get("pitch_deg", [])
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

        total_samples = sum(len(b.get("raw_x", [])) for b in self._captured.values())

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
            calibrated_via_wizard=True,
        )


__all__ = [
    "SquareTarget",
    "DEFAULT_SQUARE_TARGETS",
    "PlaySpaceLiveStatus",
    "PlaySpaceResult",
    "PlaySpaceCalibrator",
]
