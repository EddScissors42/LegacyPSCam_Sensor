"""
Skalitz Tracking Engine — Multi-Player Re-Identification (Anti-Swap Memory) & Pose NMS.

Extracted from `sensor/player_slot.py` for modularity while keeping
100% backwards-compatible re-exports in `sensor/player_slot.py`.

Solves the classic 2-player crossover / waltz identity swap problem using:
1. Multi-region appearance signatures (Torso HSV 16x8 + Value 8-bin profile + Lower-body Pants HSV 12x6 + Anthropometric ratio).
2. Frozen Permanent Anchor Signature (`anchor_sig`) vs. Slowly-Adapting Live Signature (`live_sig`).
3. Proximity / Waltz Guard (`is_crowded`): freezes appearance updates whenever bounding boxes overlap or torsos approach.
4. Kinematic Velocity Prediction during fast crossovers.
5. Post-Separation Re-Identification Audit: automatically restores P1 and P2 to their true slots if a swap occurred during occlusion.
6. Temporary Exit Re-Entry Memory (up to 15s).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from skalitz.kinematics.pose_filters import (
    NOSE,
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE,
    LEFT_ANKLE, RIGHT_ANKLE,
)

if TYPE_CHECKING:
    from skalitz.engine.player_slot import PlayerSlotState


@dataclass
class AppearanceSignature:
    """Multi-region visual and anthropometric signature of a dancer."""
    torso_hs_hist: Optional[np.ndarray] = None
    torso_v_hist: Optional[np.ndarray] = None
    lower_hs_hist: Optional[np.ndarray] = None
    lower_v_hist: Optional[np.ndarray] = None
    torso_aspect: float = 1.35
    sh_w: float = 0.20
    body_height: float = 0.60
    contrast_ratio: float = 1.0

    def copy(self) -> "AppearanceSignature":
        return AppearanceSignature(
            torso_hs_hist=self.torso_hs_hist.copy() if self.torso_hs_hist is not None else None,
            torso_v_hist=self.torso_v_hist.copy() if self.torso_v_hist is not None else None,
            lower_hs_hist=self.lower_hs_hist.copy() if self.lower_hs_hist is not None else None,
            lower_v_hist=self.lower_v_hist.copy() if self.lower_v_hist is not None else None,
            torso_aspect=float(self.torso_aspect),
            sh_w=float(self.sh_w),
            body_height=float(self.body_height),
            contrast_ratio=float(self.contrast_ratio),
        )


def _clamp(v: float, lo: float, hi: float) -> float:
    """Scalar `float(np.clip(v, lo, hi))` without NumPy's per-call overhead (~8 us -> ~0.2 us); NaN stays NaN."""
    v = float(v)
    if v != v:
        return v
    return lo if v < lo else (hi if v > hi else v)


def _compare_hist_01(h1: Optional[np.ndarray], h2: Optional[np.ndarray]) -> Optional[float]:
    """Compares two normalized histograms and maps correlation [-1..1] to similarity [0..1]."""
    if h1 is None or h2 is None:
        return None
    try:
        corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        if math.isnan(corr):
            return None
        return _clamp((corr + 1.0) * 0.5, 0.0, 1.0)
    except Exception:
        return None


def compute_signature_similarity(sig_a: Optional[AppearanceSignature], sig_b: Optional[AppearanceSignature]) -> float:
    """
    Computes weighted similarity in [0.0, 1.0] between two AppearanceSignatures.
    Combines shirt Hue-Sat (35%), shirt brightness V (20%), pants Hue-Sat (15%),
    pants brightness V (10%), upper-to-lower contrast ratio (10%), and relative height (10%).
    """
    if sig_a is None or sig_b is None:
        return 0.5

    total_w = 0.0
    score = 0.0

    sim_torso_hs = _compare_hist_01(sig_a.torso_hs_hist, sig_b.torso_hs_hist)
    if sim_torso_hs is not None:
        score += 0.35 * sim_torso_hs
        total_w += 0.35

    sim_torso_v = _compare_hist_01(sig_a.torso_v_hist, sig_b.torso_v_hist)
    if sim_torso_v is not None:
        score += 0.20 * sim_torso_v
        total_w += 0.20

    sim_lower_hs = _compare_hist_01(sig_a.lower_hs_hist, sig_b.lower_hs_hist)
    if sim_lower_hs is not None:
        score += 0.15 * sim_lower_hs
        total_w += 0.15

    sim_lower_v = _compare_hist_01(sig_a.lower_v_hist, sig_b.lower_v_hist)
    if sim_lower_v is not None:
        score += 0.10 * sim_lower_v
        total_w += 0.10

    if sig_a.contrast_ratio > 0.05 and sig_b.contrast_ratio > 0.05:
        c_ratio = max(sig_a.contrast_ratio, 0.05) / max(sig_b.contrast_ratio, 0.05)
        contrast_sim = math.exp(-abs(math.log(max(0.2, min(5.0, c_ratio)))) * 1.8)
        score += 0.10 * contrast_sim
        total_w += 0.10

    if sig_a.body_height > 0.10 and sig_b.body_height > 0.10:
        h_ratio = max(sig_a.body_height, 0.10) / max(sig_b.body_height, 0.10)
        h_sim = math.exp(-abs(math.log(max(0.3, min(3.0, h_ratio)))) * 2.2)
        score += 0.10 * h_sim
        total_w += 0.10

    if total_w <= 1e-5:
        return 0.5
    return _clamp(score / total_w, 0.0, 1.0)


_HEAD_FACE_INDICES = (0, 2, 5, 7, 8)  # NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR


def _torso_segmentation_human_ratio(norm_landmarks: Any, seg_mask_obj: Any) -> Optional[Tuple[float, float]]:
    """
    Samples MediaPipe's neural person segmentation mask over the candidate's inner torso box.
    Real human dancers typically score 0.65-0.98; inanimate hallucinations (bedsheets, spinning
    fans, curtains, chairs) usually score < 0.20. Returns `(mean_prob, coverage_gt_035)` or None.
    """
    if seg_mask_obj is None:
        return None
    try:
        arr = seg_mask_obj.numpy_view() if hasattr(seg_mask_obj, "numpy_view") else np.asarray(seg_mask_obj)
        if arr is None:
            return None
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.ndim != 2 or arr.size == 0:
            return None
        mh, mw = arr.shape[:2]
        sh_l = norm_landmarks[LEFT_SHOULDER]
        sh_r = norm_landmarks[RIGHT_SHOULDER]
        hip_l = norm_landmarks[LEFT_HIP]
        hip_r = norm_landmarks[RIGHT_HIP]

        sh_cx = 0.5 * (float(sh_l.x) + float(sh_r.x))
        sh_cy = 0.5 * (float(sh_l.y) + float(sh_r.y))
        sh_w = max(0.05, math.hypot(float(sh_r.x) - float(sh_l.x), float(sh_r.y) - float(sh_l.y)))
        hip_vis = max(float(getattr(hip_l, "visibility", 0.0)), float(getattr(hip_r, "visibility", 0.0)))
        if hip_vis >= 0.30:
            hip_cy = 0.5 * (float(hip_l.y) + float(hip_r.y))
            hip_cx = 0.5 * (float(hip_l.x) + float(hip_r.x))
        else:
            hip_cx = sh_cx
            hip_cy = min(0.96, sh_cy + sh_w * 1.15)

        cx = 0.5 * (sh_cx + hip_cx)
        y_top = max(0.0, min(sh_cy, hip_cy))
        y_bot = min(1.0, max(sh_cy, hip_cy))
        if (y_bot - y_top) < 0.04:
            y_bot = min(1.0, y_top + max(0.08, sh_w * 0.9))

        half_w = max(0.03, sh_w * 0.38)
        x0 = max(0, min(mw - 1, int(round((cx - half_w) * mw))))
        x1 = max(x0 + 1, min(mw, int(round((cx + half_w) * mw))))
        y0 = max(0, min(mh - 1, int(round(y_top * mh))))
        y1 = max(y0 + 1, min(mh, int(round(y_bot * mh))))

        patch = arr[y0:y1, x0:x1]
        if patch.size == 0:
            return None
        # Handle uint8 [0..255] or float [0..1]
        if patch.dtype == np.uint8:
            p_f = patch.astype(np.float32) * (1.0 / 255.0)
        else:
            p_f = patch
        mean_prob = float(np.mean(p_f))
        cov = float(np.mean(p_f >= 0.35))
        return mean_prob, cov
    except Exception:
        return None


def _evaluate_plausibility(
    norm_landmarks: Any,
    w: Optional[int] = None,
    h: Optional[int] = None,
    acquiring: bool = False,
    seg_mask_obj: Any = None,
) -> Tuple[bool, float, str]:
    """
    Unified plausibility validator shared by `is_plausible_human_dancer` and
    `explain_plausibility_rejection` so thresholds and diagnostic reasons never diverge.
    When `acquiring=True` (empty room -> locking onto a new dancer), enforces stricter human
    presence, head/face anatomy, body scale, and neural segmentation checks to reject inanimate
    false positives such as bedsheets, curtains, and spinning fans.
    Returns `(is_valid, score, reason)`.
    """
    if not norm_landmarks or len(norm_landmarks) < 25:
        return False, 0.0, "too_few_landmarks"

    sh_l = norm_landmarks[LEFT_SHOULDER]
    sh_r = norm_landmarks[RIGHT_SHOULDER]
    sh_l_vis = float(getattr(sh_l, "visibility", 1.0))
    sh_r_vis = float(getattr(sh_r, "visibility", 1.0))
    sh_min = min(sh_l_vis, sh_r_vis)
    sh_max = max(sh_l_vis, sh_r_vis)
    if sh_max < (0.50 if acquiring else 0.25):
        return False, 0.0, f"sh_max={sh_max:.2f}"

    hip_l = norm_landmarks[LEFT_HIP]
    hip_r = norm_landmarks[RIGHT_HIP]
    hip_vis = max(float(getattr(hip_l, "visibility", 1.0)), float(getattr(hip_r, "visibility", 1.0)))
    nose_vis = float(getattr(norm_landmarks[NOSE], "visibility", 1.0)) if len(norm_landmarks) > NOSE else 0.0

    # Allow temporary single-shoulder occlusion (e.g., 360° spins, sideways turns, or 2P arm contact)
    # during active tracking, while requiring clear bilateral shoulders when acquiring from an empty room.
    if acquiring:
        if sh_min < 0.36:
            return False, 0.0, f"acq_sh_min={sh_min:.2f}<0.36"
    elif sh_min < 0.18:
        if not (sh_min >= 0.04 and (hip_vis >= 0.25 or nose_vis >= 0.25)):
            return False, 0.0, f"sh_min={sh_min:.2f},hip={hip_vis:.2f},nose={nose_vis:.2f}"

    sh_y = (float(sh_l.y) + float(sh_r.y)) * 0.5
    sh_w = math.hypot(float(sh_r.x) - float(sh_l.x), float(sh_r.y) - float(sh_l.y))

    # Reject absurdly wide shoulder artifacts; during acquisition reject narrow fan/fabric hallucinations
    # (0.045 allows wide-angle 85-deg PS4 Camera dancers standing 3.0-3.5m back while blocking ~0.01-0.03 fans)
    if sh_w > 0.80:
        return False, 0.0, f"sh_w={sh_w:.2f}>0.80"
    if acquiring and sh_w < 0.045:
        return False, 0.0, f"acq_sh_w={sh_w:.3f}<0.045"

    # Check bounding box & visible point count early so active floor poses can be recognized cleanly
    xs = [float(lm.x) for lm in norm_landmarks if float(getattr(lm, "visibility", 1.0)) >= 0.15]
    ys = [float(lm.y) for lm in norm_landmarks if float(getattr(lm, "visibility", 1.0)) >= 0.15]
    if len(xs) < (8 if acquiring else 6):
        return False, 0.0, f"vis_pts={len(xs)}<{8 if acquiring else 6}"

    hip_y_est = (float(hip_l.y) + float(hip_r.y)) * 0.5 if hip_vis >= 0.30 else sh_y
    # Active floor posture (lying down, plank, splits, bridge, floor roll) with real human anatomy:
    # strictly disabled during empty-room acquisition (`acquiring=True`) and requires strong shoulders
    # plus hips/head + >=8 visible landmarks so flat furniture artifacts remain rejected.
    floor_human = (
        (not acquiring)
        and max(sh_y, hip_y_est) >= 0.50
        and sh_max >= 0.45
        and (hip_vis >= 0.45 or nose_vis >= 0.45)
        and len(xs) >= 8
    )

    # Allow deep crouches, floor sweeps & forward torso bends when already tracking.
    # During empty-room acquisition, reject upside-down/collapsed torso artifacts strictly.
    if hip_vis >= 0.30:
        hip_y = hip_y_est
        nose_y = float(norm_landmarks[NOSE].y) if len(norm_landmarks) > NOSE else sh_y
        if acquiring and hip_y < sh_y - 0.05:
            return False, 0.0, f"acq_inverted(hip_y={hip_y:.2f},sh_y={sh_y:.2f})"
        is_floor_bend = floor_human or (sh_y >= 0.42 and sh_max >= 0.35 and sh_w >= 0.04)
        if not is_floor_bend and hip_y < sh_y - 0.14 and hip_y < nose_y - 0.10:
            return False, 0.0, f"inverted(hip_y={hip_y:.2f},sh_y={sh_y:.2f})"

    bbox_w = max(xs) - min(xs)
    bbox_h = max(ys) - min(ys)

    # A crouching dancer occupies >= 12% height, while a horizontal floor plank/side-lie can compress
    # to ~8% height; a tall 90° sideways profile spin can narrow to ~0.8% width while >= 24% tall.
    min_bbox_h = 0.22 if acquiring else (0.08 if floor_human else 0.12)
    min_bbox_w = 0.06 if acquiring else (0.008 if bbox_h >= 0.24 else 0.05)
    if bbox_h < min_bbox_h:
        return False, 0.0, f"bbox_h={bbox_h:.2f}<{min_bbox_h:.2f}"
    if bbox_w < min_bbox_w:
        return False, 0.0, f"bbox_w={bbox_w:.3f}<{min_bbox_w:.3f}"

    if sh_w < 0.028 and bbox_h < 0.24 and not floor_human:
        return False, 0.0, f"narrow(sh_w={sh_w:.3f},bh={bbox_h:.2f})"
    if acquiring and (sh_w / max(0.22, bbox_h)) < 0.11:
        return False, 0.0, f"acq_stick_ratio(sh_w={sh_w:.3f},bh={bbox_h:.2f})"

    # During empty-room acquisition, require either a recognizable human head/face above the shoulders
    # OR a full tall upright silhouette (allowing a dancer entering with their back turned).
    if acquiring:
        face_vis_list = [
            (float(getattr(norm_landmarks[fi], "visibility", 0.0)), float(norm_landmarks[fi].y))
            for fi in _HEAD_FACE_INDICES
            if fi < len(norm_landmarks)
        ]
        strong_face_pts = [fy for fv, fy in face_vis_list if fv >= 0.45]
        has_head_above_sh = (
            len(strong_face_pts) >= 2
            and (sum(strong_face_pts) / len(strong_face_pts)) <= (sh_y + 0.06)
        )
        tall_upright_back = (bbox_h >= 0.42 and sh_w >= 0.08 and hip_vis >= 0.50)
        if not (has_head_above_sh or tall_upright_back):
            return False, 0.0, f"acq_no_head(face_pts={len(strong_face_pts)},bh={bbox_h:.2f},sh_w={sh_w:.2f})"

    # Aspect ratio check in physical pixels (accounts for 16:10 PS4 Camera 1280x800).
    # Wide arm extensions / desk framing with a clear human upper body can dip to ~0.22..0.28,
    # active floor poses (plank / lying sideways / rolling) can dip to ~0.11,
    # while flat horizontal furniture/artifacts without human anatomy sit below 0.28.
    strong_upper_body = (nose_vis >= 0.45 and sh_min >= 0.45 and sh_w >= 0.08)
    px_w = bbox_w * float(w) if (w and h) else bbox_w
    px_h = bbox_h * float(h) if (w and h) else bbox_h
    aspect = px_h / max(1e-3, px_w)
    if acquiring:
        min_aspect = 0.35
    elif floor_human:
        min_aspect = 0.08
    elif strong_upper_body:
        min_aspect = 0.22
    else:
        min_aspect = 0.28
    if aspect < min_aspect:
        return False, 0.0, f"aspect={aspect:.2f}<{min_aspect:.2f}"

    # Calculate anatomical completeness score across core joints.
    core_joints = (
        NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW,
        LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE,
        LEFT_ANKLE, RIGHT_ANKLE
    )
    score = 0.0
    for j_idx in core_joints:
        if j_idx < len(norm_landmarks):
            lm = norm_landmarks[j_idx]
            v = min(1.0, max(0.0, float(getattr(lm, "visibility", 1.0))))
            p = min(1.0, max(0.0, float(getattr(lm, "presence", 1.0))))
            score += 0.5 * (v + p)

    tall_profile_spin = (bbox_h >= 0.35 and sh_w >= 0.045)
    if acquiring:
        min_score = 4.6
    elif strong_upper_body:
        min_score = 1.75
    elif floor_human:
        min_score = 2.0
    elif tall_profile_spin:
        min_score = 2.6
    else:
        min_score = 3.2
    if score < min_score:
        return False, score, f"score={score:.2f}<{min_score:.2f}(sh_w={sh_w:.2f},bw={bbox_w:.2f},bh={bbox_h:.2f},asp={aspect:.2f})"

    # Neural person-segmentation cross-check during empty-room acquisition:
    # rejects bedsheets, curtains, and spinning fans where landmarks hallucinate over non-human pixels.
    if acquiring and seg_mask_obj is not None:
        seg_stats = _torso_segmentation_human_ratio(norm_landmarks, seg_mask_obj)
        if seg_stats is not None:
            mean_prob, cov = seg_stats
            if mean_prob < 0.28 and cov < 0.25:
                return False, score, f"non_human_seg(mean={mean_prob:.2f},cov={cov:.2f})"

    return True, score, "ok"


def is_plausible_human_dancer(
    norm_landmarks: Any,
    w: Optional[int] = None,
    h: Optional[int] = None,
    acquiring: bool = False,
    seg_mask_obj: Any = None,
) -> Tuple[bool, float]:
    """
    Validates whether a detected MediaPipe pose corresponds to a plausible human dancer,
    rejecting inanimate background objects (bedsheets, spinning fans, chairs, cushions, reflections)
    while fully supporting deep crouches, floor drops, forward bends, wide arm extensions,
    and transient single-shoulder occlusions during active tracking.
    Returns (is_valid: bool, score: float).
    """
    ok, score, _ = _evaluate_plausibility(
        norm_landmarks, w=w, h=h, acquiring=acquiring, seg_mask_obj=seg_mask_obj
    )
    return ok, score


def explain_plausibility_rejection(
    norm_landmarks: Any,
    w: Optional[int] = None,
    h: Optional[int] = None,
    acquiring: bool = False,
    seg_mask_obj: Any = None,
) -> str:
    """Returns a compact diagnostic reason string when `is_plausible_human_dancer` rejects a pose."""
    _, _, reason = _evaluate_plausibility(
        norm_landmarks, w=w, h=h, acquiring=acquiring, seg_mask_obj=seg_mask_obj
    )
    return reason


def _pose_torso_geometry(norm_landmarks: Any) -> Optional[Dict[str, Any]]:
    """Extracts lightweight torso geometry for Pose NMS duplicate suppression."""
    if not norm_landmarks or len(norm_landmarks) <= RIGHT_HIP:
        return None
    sh_l = norm_landmarks[LEFT_SHOULDER]
    sh_r = norm_landmarks[RIGHT_SHOULDER]
    hip_l = norm_landmarks[LEFT_HIP]
    hip_r = norm_landmarks[RIGHT_HIP]

    sh_cx = 0.5 * (float(sh_l.x) + float(sh_r.x))
    sh_cy = 0.5 * (float(sh_l.y) + float(sh_r.y))
    sh_w = max(0.04, math.hypot(float(sh_r.x) - float(sh_l.x), float(sh_r.y) - float(sh_l.y)))

    hip_vis = max(float(getattr(hip_l, "visibility", 1.0)), float(getattr(hip_r, "visibility", 1.0)))
    if hip_vis >= 0.20:
        hip_cx = 0.5 * (float(hip_l.x) + float(hip_r.x))
        hip_cy = 0.5 * (float(hip_l.y) + float(hip_r.y))
        txs = [float(sh_l.x), float(sh_r.x), float(hip_l.x), float(hip_r.x)]
        tys = [float(sh_l.y), float(sh_r.y), float(hip_l.y), float(hip_r.y)]
    else:
        hip_cx = sh_cx
        hip_cy = min(0.95, sh_cy + sh_w * 1.35)
        txs = [float(sh_l.x), float(sh_r.x)]
        tys = [float(sh_l.y), float(sh_r.y), hip_cy]

    pad_x = max(0.02, sh_w * 0.15)
    torso_bbox = (
        max(0.0, min(txs) - pad_x),
        max(0.0, min(tys) - 0.02),
        min(1.0, max(txs) + pad_x),
        min(1.0, max(tys) + 0.02),
    )

    core_pts: Dict[int, Tuple[float, float]] = {}
    for idx in (NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP):
        if idx < len(norm_landmarks):
            lm = norm_landmarks[idx]
            if float(getattr(lm, "visibility", 1.0)) >= 0.15:
                core_pts[idx] = (float(lm.x), float(lm.y))

    limb_pts: Dict[int, Tuple[float, float]] = dict(core_pts)
    for idx in (LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST):
        if idx < len(norm_landmarks):
            lm = norm_landmarks[idx]
            if float(getattr(lm, "visibility", 1.0)) >= 0.20:
                limb_pts[idx] = (float(lm.x), float(lm.y))

    return {
        "cx": 0.5 * (sh_cx + hip_cx),
        "cy": 0.5 * (sh_cy + hip_cy),
        "sh_cx": sh_cx,
        "sh_cy": sh_cy,
        "sh_w": sh_w,
        "torso_bbox": torso_bbox,
        "core_pts": core_pts,
        "limb_pts": limb_pts,
    }


def compute_bbox_iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    """Computes 2D Intersection-over-Union (IoU) between two normalized bounding boxes."""
    ix0 = max(b1[0], b2[0])
    iy0 = max(b1[1], b2[1])
    ix1 = min(b1[2], b2[2])
    iy1 = min(b1[3], b2[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(1e-5, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1e-5, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return float(inter / (a1 + a2 - inter))


def suppress_duplicate_poses(
    candidates: List[Tuple[float, Tuple[Any, Any, Any]]],
    max_players: int = 2,
    expected_players: Optional[int] = None,
) -> Tuple[List[Tuple[float, Tuple[Any, Any, Any]]], int]:
    """
    Pose-level Non-Maximum Suppression (NMS) using torso geometry & core landmark overlap.
    Prevents MediaPipe from emitting two overlapping detections on the same dancer (e.g., when
    Player 1 places an arm onto Player 2) and stealing the other player's slot.
    Expects `candidates` as `[(score, (world_lm, norm_lm, seg_obj)), ...]` sorted by score desc.
    More candidates than `expected_players` (default `max_players`) take the stricter same-torso test.
    Returns `(kept_candidates, suppressed_count)`.
    """
    if len(candidates) <= 1:
        return list(candidates), 0

    ordered = sorted(candidates, key=lambda c: c[0], reverse=True)
    extra_candidates = len(ordered) > (max_players if expected_players is None else max(1, int(expected_players)))
    kept: List[Tuple[float, Tuple[Any, Any, Any]]] = []
    kept_geoms: List[Optional[Dict[str, Any]]] = []
    suppressed = 0

    for cand in ordered:
        _, (_, n_lm, _) = cand
        g_cur = _pose_torso_geometry(n_lm)
        if g_cur is None:
            kept.append(cand)
            kept_geoms.append(None)
            continue

        is_dup = False
        for g_ref in kept_geoms:
            if g_ref is None:
                continue
            avg_sh_w = max(0.06, 0.5 * (g_cur["sh_w"] + g_ref["sh_w"]))
            torso_dist = math.hypot(g_cur["cx"] - g_ref["cx"], g_cur["cy"] - g_ref["cy"])
            sh_dist = math.hypot(g_cur["sh_cx"] - g_ref["sh_cx"], g_cur["sh_cy"] - g_ref["sh_cy"])
            torso_iou = compute_bbox_iou(g_cur["torso_bbox"], g_ref["torso_bbox"])

            shared_core = [
                math.hypot(g_cur["core_pts"][k][0] - g_ref["core_pts"][k][0],
                           g_cur["core_pts"][k][1] - g_ref["core_pts"][k][1])
                for k in g_cur["core_pts"]
                if k in g_ref["core_pts"]
            ]
            core_med = float(np.median(shared_core)) if shared_core else torso_dist

            if extra_candidates:
                # Extra detections beyond max_players: suppress secondary proposals on the same torso.
                # In 3P/4P frames dancers occupy smaller normalized shoulder widths (~0.07..0.11),
                # so lower the absolute floor to 0.042 to avoid suppressing an adjacent dancer.
                t_floor = 0.042 if max_players >= 3 else 0.060
                s_floor = 0.046 if max_players >= 3 else 0.065
                if (
                    (torso_dist < max(t_floor, 0.45 * avg_sh_w) and sh_dist < max(s_floor, 0.50 * avg_sh_w))
                    or (torso_iou > 0.55 and core_med < max(s_floor, 0.48 * avg_sh_w))
                ):
                    is_dup = True
                    break
            else:
                # Only 2 detections total: only suppress true near-identical duplicates so real close
                # waltz crossovers (distinct people passing in front of each other) are never merged.
                shared_limbs = [
                    math.hypot(g_cur["limb_pts"][k][0] - g_ref["limb_pts"][k][0],
                               g_cur["limb_pts"][k][1] - g_ref["limb_pts"][k][1])
                    for k in g_cur["limb_pts"]
                    if k in g_ref["limb_pts"]
                ]
                limb_med = float(np.median(shared_limbs)) if shared_limbs else core_med
                if (
                    torso_dist < 0.032
                    and sh_dist < 0.032
                    and torso_iou > 0.72
                    and limb_med < 0.042
                ):
                    is_dup = True
                    break

        if is_dup:
            suppressed += 1
        else:
            kept.append(cand)
            kept_geoms.append(g_cur)

    return kept, suppressed


def extract_detection_features(
    frame_bgr: Optional[np.ndarray], norm_landmarks: Any
) -> Optional[Tuple[float, float, float, Tuple[float, float, float, float], AppearanceSignature]]:
    """
    Extracts normalized center (cx, cy), shoulder width sh_w, full bounding box (x0, y0, x1, y1),
    and multi-region AppearanceSignature from a detected pose (< 0.08 ms).
    """
    if not norm_landmarks or len(norm_landmarks) <= RIGHT_HIP:
        return None

    sh_l = norm_landmarks[LEFT_SHOULDER]
    sh_r = norm_landmarks[RIGHT_SHOULDER]
    hip_l = norm_landmarks[LEFT_HIP]
    hip_r = norm_landmarks[RIGHT_HIP]

    sh_max = max(float(getattr(sh_l, "visibility", 1.0)), float(getattr(sh_r, "visibility", 1.0)))
    if sh_max < 0.18:
        return None

    sh_cx = (float(sh_l.x) + float(sh_r.x)) * 0.5
    sh_cy = (float(sh_l.y) + float(sh_r.y)) * 0.5
    sh_w = max(0.05, math.hypot(float(sh_r.x) - float(sh_l.x), float(sh_r.y) - float(sh_l.y)))

    hip_vis = min(float(getattr(hip_l, "visibility", 1.0)), float(getattr(hip_r, "visibility", 1.0)))
    if hip_vis >= 0.20:
        hip_cx = (float(hip_l.x) + float(hip_r.x)) * 0.5
        hip_cy = (float(hip_l.y) + float(hip_r.y)) * 0.5
    else:
        hip_cx = sh_cx
        hip_cy = min(0.95, sh_cy + sh_w * 1.35)

    cx = 0.5 * (sh_cx + hip_cx)
    cy = 0.5 * (sh_cy + hip_cy)
    torso_h = max(0.05, abs(hip_cy - sh_cy))
    torso_aspect = _clamp(torso_h / max(0.04, sh_w), 0.5, 3.0)

    xs = [sh_cx, hip_cx]
    ys = [sh_cy, hip_cy]
    for idx in (
        NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW,
        LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP, LEFT_ANKLE, RIGHT_ANKLE
    ):
        if idx < len(norm_landmarks):
            lm = norm_landmarks[idx]
            if float(getattr(lm, "visibility", 1.0)) >= 0.20:
                xs.append(float(lm.x))
                ys.append(float(lm.y))

    bbox = (
        _clamp(min(xs), 0.0, 1.0),
        _clamp(min(ys), 0.0, 1.0),
        _clamp(max(xs), 0.0, 1.0),
        _clamp(max(ys), 0.0, 1.0),
    )

    torso_hs_hist = None
    torso_v_hist = None
    lower_hs_hist = None
    lower_v_hist = None
    body_height = max(0.20, float(bbox[3] - bbox[1]))
    contrast_ratio = 1.0
    t_hsv = None
    l_hsv = None

    if frame_bgr is not None and frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3:
        fh, fw = frame_bgr.shape[:2]
        # 1. Inner torso patch (shirt color & brightness)
        pad_x = max(0.03, sh_w * 0.32)
        pad_y = max(0.04, torso_h * 0.35)
        tx0 = int(round(max(0.0, min(1.0, cx - pad_x)) * (fw - 1)))
        tx1 = int(round(max(0.0, min(1.0, cx + pad_x)) * (fw - 1)))
        ty0 = int(round(max(0.0, min(1.0, cy - pad_y)) * (fh - 1)))
        ty1 = int(round(max(0.0, min(1.0, cy + pad_y)) * (fh - 1)))

        if (tx1 - tx0) >= 6 and (ty1 - ty0) >= 6:
            t_patch = frame_bgr[ty0:ty1, tx0:tx1]
            t_hsv = cv2.cvtColor(t_patch, cv2.COLOR_BGR2HSV)
            hs = cv2.calcHist([t_hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
            cv2.normalize(hs, hs, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
            torso_hs_hist = hs

            vh = cv2.calcHist([t_hsv], [2], None, [8], [0, 256])
            cv2.normalize(vh, vh, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
            torso_v_hist = vh

        # 2. Lower body patch (hips to knees — pants/skirt color)
        if len(norm_landmarks) > RIGHT_KNEE and hip_vis >= 0.25:
            kl = norm_landmarks[LEFT_KNEE]
            kr = norm_landmarks[RIGHT_KNEE]
            k_vis = min(float(getattr(kl, "visibility", 1.0)), float(getattr(kr, "visibility", 1.0)))
            if k_vis >= 0.20:
                k_cx = (float(kl.x) + float(kr.x)) * 0.5
                k_cy = (float(kl.y) + float(kr.y)) * 0.5
                lcx = 0.5 * (hip_cx + k_cx)
                lcy = 0.5 * (hip_cy + k_cy)
                l_pad_x = max(0.03, sh_w * 0.28)
                l_pad_y = max(0.03, abs(k_cy - hip_cy) * 0.30)
                lx0 = int(round(max(0.0, min(1.0, lcx - l_pad_x)) * (fw - 1)))
                lx1 = int(round(max(0.0, min(1.0, lcx + l_pad_x)) * (fw - 1)))
                ly0 = int(round(max(0.0, min(1.0, lcy - l_pad_y)) * (fh - 1)))
                ly1 = int(round(max(0.0, min(1.0, lcy + l_pad_y)) * (fh - 1)))
                if (lx1 - lx0) >= 6 and (ly1 - ly0) >= 6:
                    l_patch = frame_bgr[ly0:ly1, lx0:lx1]
                    l_hsv = cv2.cvtColor(l_patch, cv2.COLOR_BGR2HSV)
                    lhs = cv2.calcHist([l_hsv], [0, 1], None, [12, 6], [0, 180, 0, 256])
                    cv2.normalize(lhs, lhs, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
                    lower_hs_hist = lhs

                    lvh = cv2.calcHist([l_hsv], [2], None, [8], [0, 256])
                    cv2.normalize(lvh, lvh, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
                    lower_v_hist = lvh

        torso_mean_v = float(np.mean(t_hsv[:, :, 2])) if t_hsv is not None and t_hsv.size > 0 else 128.0
        lower_mean_v = float(np.mean(l_hsv[:, :, 2])) if l_hsv is not None and l_hsv.size > 0 else 128.0
        contrast_ratio = _clamp(torso_mean_v / max(10.0, lower_mean_v), 0.1, 10.0)

    sig = AppearanceSignature(
        torso_hs_hist=torso_hs_hist,
        torso_v_hist=torso_v_hist,
        lower_hs_hist=lower_hs_hist,
        lower_v_hist=lower_v_hist,
        torso_aspect=torso_aspect,
        sh_w=sh_w,
        body_height=body_height,
        contrast_ratio=contrast_ratio,
    )
    return cx, cy, sh_w, bbox, sig


class LongTermIdentityProfile:
    """
    Long-Term Identity Memory for a Player Slot.
    Maintains a frozen/consolidated `anchor_sig` learned during clean separated frames
    and a slowly adapting `live_sig`, plus damped 2D velocity for crossover trajectory prediction.
    """
    ANCHOR_CONSOLIDATION_FRAMES = 25
    REENTRY_MEMORY_TTL_S = 15.0

    def __init__(self, slot_index: int):
        self.slot_index = int(slot_index)
        self.reset()

    def reset(self) -> None:
        self.is_enrolled: bool = False
        self.active: bool = False
        self.cx: float = 0.35 if self.slot_index == 0 else 0.65
        self.cy: float = 0.50
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.sh_w: float = 0.20
        self.bbox: Tuple[float, float, float, float] = (0.1, 0.1, 0.9, 0.9)
        self.anchor_sig: Optional[AppearanceSignature] = None
        self.live_sig: Optional[AppearanceSignature] = None
        self.clean_frames: int = 0
        self.last_seen_time: float = 0.0

    def has_valid_memory(self, now: Optional[float] = None) -> bool:
        if not self.is_enrolled or self.anchor_sig is None:
            return False
        if self.active:
            return True
        now_t = time.perf_counter() if now is None else now
        return (now_t - self.last_seen_time) <= self.REENTRY_MEMORY_TTL_S

    def predict_position(self, dt: Optional[float] = None) -> Tuple[float, float]:
        if not self.active:
            return self.cx, self.cy
        dt_s = min(0.10, max(0.0, float(dt))) if dt is not None else (1.0 / 30.0)
        px = _clamp(self.cx + self.vx * dt_s, 0.0, 1.0)
        py = _clamp(self.cy + self.vy * dt_s, 0.0, 1.0)
        return px, py

    def update(
        self,
        cx: float,
        cy: float,
        sh_w: float,
        bbox: Tuple[float, float, float, float],
        sig: AppearanceSignature,
        is_crowded: bool,
        dt: Optional[float] = None,
        now: Optional[float] = None,
    ) -> None:
        now_t = time.perf_counter() if now is None else now
        dt_s = min(0.10, max(0.004, float(dt))) if (dt is not None and dt > 0.0005) else (1.0 / 30.0)

        if self.active:
            inst_vx = (cx - self.cx) / dt_s
            inst_vy = (cy - self.cy) / dt_s
            max_v = 2.8  # normalized screen units/sec
            spd = math.hypot(inst_vx, inst_vy)
            if spd > max_v and spd > 1e-5:
                inst_vx *= max_v / spd
                inst_vy *= max_v / spd
            # Continuous-time dt-normalized EMA (exact match at 30 FPS, identical physical tau at 60 FPS)
            dt_ratio = dt_s * 30.0
            k_vel = 0.55 ** dt_ratio
            k_pos = 0.30 ** dt_ratio
            k_shw = 0.80 ** dt_ratio
            self.vx = k_vel * self.vx + (1.0 - k_vel) * inst_vx
            self.vy = k_vel * self.vy + (1.0 - k_vel) * inst_vy
            self.cx = k_pos * self.cx + (1.0 - k_pos) * cx
            self.cy = k_pos * self.cy + (1.0 - k_pos) * cy
            self.sh_w = k_shw * self.sh_w + (1.0 - k_shw) * sh_w
        else:
            self.cx = cx
            self.cy = cy
            self.vx = 0.0
            self.vy = 0.0
            self.sh_w = sh_w

        self.bbox = bbox
        self.active = True
        self.last_seen_time = now_t

        if not self.is_enrolled or self.anchor_sig is None:
            self.anchor_sig = sig.copy()
            self.live_sig = sig.copy()
            self.is_enrolled = True
            self.clean_frames = 1 if not is_crowded else 0
            return

        # Freeze appearance updates during waltz / crossover / overlap so P2 never contaminates P1
        if is_crowded:
            return

        self.clean_frames += 1
        # Consolidate permanent anchor signature during first ANCHOR_CONSOLIDATION_FRAMES clean frames
        if self.clean_frames <= self.ANCHOR_CONSOLIDATION_FRAMES:
            self._blend_signature(self.anchor_sig, sig, alpha=0.15)
        self._blend_signature(self.live_sig, sig, alpha=0.04)

    @staticmethod
    def _blend_signature(target: Optional[AppearanceSignature], src: AppearanceSignature, alpha: float) -> None:
        if target is None:
            return
        if src.torso_hs_hist is not None:
            if target.torso_hs_hist is None:
                target.torso_hs_hist = src.torso_hs_hist.copy()
            else:
                cv2.addWeighted(target.torso_hs_hist, 1.0 - alpha, src.torso_hs_hist, alpha, 0.0, dst=target.torso_hs_hist)
        if src.torso_v_hist is not None:
            if target.torso_v_hist is None:
                target.torso_v_hist = src.torso_v_hist.copy()
            else:
                cv2.addWeighted(target.torso_v_hist, 1.0 - alpha, src.torso_v_hist, alpha, 0.0, dst=target.torso_v_hist)
        if src.lower_hs_hist is not None:
            if target.lower_hs_hist is None:
                target.lower_hs_hist = src.lower_hs_hist.copy()
            else:
                cv2.addWeighted(target.lower_hs_hist, 1.0 - alpha, src.lower_hs_hist, alpha, 0.0, dst=target.lower_hs_hist)
        if src.lower_v_hist is not None:
            if target.lower_v_hist is None:
                target.lower_v_hist = src.lower_v_hist.copy()
            else:
                cv2.addWeighted(target.lower_v_hist, 1.0 - alpha, src.lower_v_hist, alpha, 0.0, dst=target.lower_v_hist)
        target.torso_aspect = (1.0 - alpha) * target.torso_aspect + alpha * src.torso_aspect
        target.sh_w = (1.0 - alpha) * target.sh_w + alpha * src.sh_w
        target.body_height = (1.0 - alpha) * target.body_height + alpha * src.body_height
        target.contrast_ratio = (1.0 - alpha) * target.contrast_ratio + alpha * src.contrast_ratio

    def mark_missing(self) -> None:
        self.active = False
        self.vx *= 0.7
        self.vy *= 0.7

    def similarity_to(self, sig: AppearanceSignature) -> float:
        """Evaluates visual similarity against both permanent anchor (70%) and live signature (30%)."""
        if not self.is_enrolled or self.anchor_sig is None:
            return 0.5
        s_anc = compute_signature_similarity(self.anchor_sig, sig)
        s_liv = compute_signature_similarity(self.live_sig, sig) if self.live_sig is not None else s_anc
        return 0.70 * s_anc + 0.30 * s_liv


def _solve_linear_assignment(cost_matrix: List[List[float]]) -> List[Tuple[int, int]]:
    """
    Pure-Python Hungarian (Kuhn-Munkres) minimum-cost bipartite assignment solver.
    Handles arbitrary rectangular R x C matrices in O(min(R,C)^2 * max(R,C)) (< 0.03 ms for 4x6)
    with zero external dependencies. Returns list of `(row_idx, col_idx)` pairs.
    """
    if not cost_matrix or not cost_matrix[0]:
        return []
    n_rows = len(cost_matrix)
    n_cols = len(cost_matrix[0])
    transposed = False
    if n_rows > n_cols:
        mat = [[cost_matrix[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
        transposed = True
    else:
        mat = cost_matrix

    # 1-indexed Jonker-Volgenant / Hungarian augmenting-path formulation
    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        row_i = mat[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_i0 = mat[i0 - 1] if i0 != i else row_i
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: List[Tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            r, c = p[j] - 1, j - 1
            pairs.append((c, r) if transposed else (r, c))
    pairs.sort()
    return pairs


class MultiPlayerAssociator:
    """
    Matches 1..N MediaPipe Pose detections to persistent Player Slots (1..4P)
    with Long-Term Identity Memory, Proximity/Waltz Freeze, Velocity Prediction, Multi-Candidate
    Optimal Pairing (Hungarian N x M), per-slot crowding flags, and Post-Separation Re-ID Audit.
    """
    CROWD_DIST_THRESH = 0.22
    CROWD_IOU_THRESH = 0.08
    AUDIT_SWAP_MARGIN = 0.10
    AUDIT_CONFIRM_FRAMES = 2
    # The appearance audit swaps identities only when the swapped pairing matches better for AUDIT_CONFIRM_S
    # in a row (two frames of a light change or a turn used to swap two dancers and swap them back ~3 s later),
    # never between dancers dressed so alike that their anchors match above AUDIT_MAX_ANCHOR_SIM, and for
    # AUDIT_REVERT_HOLD_S after a swap it needs twice the margin
    AUDIT_CONFIRM_S = 0.6
    AUDIT_MAX_ANCHOR_SIM = 0.85
    AUDIT_REVERT_HOLD_S = 5.0
    CURRENT_SLOT_INERTIA_BONUS = 0.22
    # 3P/4P: an empty slot must not take a pose that a dancer's slot plausibly owns (a fast move, a crouch or a
    # light change can raise that slot's cost past the empty slot's neutral 0.65, and a dancer coming back after
    # a short loss pays the appearance-heavy re-entry cost), or one person shows up as a second player. A lost
    # slot with memory must not take an active dancer's pose either. Same rules as the 2-slot single-pose case.
    UNTRACKED_STEAL_PENALTY = 2.0
    # How far to the side a dancer seen a moment ago is expected: LEAP_WIDTHS shoulder widths (what the pose itself
    # jumps) plus LEAP_SPEED per second. Further off a pose costs more and more, up to LEAP_PENALTY at LEAP_FULL times
    # as far: more than any likeness of clothes gives, less than an empty slot. After LEAP_S unseen they can be anywhere.
    LEAP_S = 0.30
    LEAP_WIDTHS = 0.3
    LEAP_SPEED = 3.75               # about 1.5 m/s
    LEAP_MIN = 0.025                # share of the picture
    LEAP_FULL = 3.0
    LEAP_PENALTY = 1.0

    def __init__(self, max_players: int = 2):
        self.max_players = max(1, min(4, int(max_players)))
        self.was_crowded: bool = False
        self.last_crowded_slots: List[bool] = [False] * self.max_players
        self.swap_audit_streak: int = 0
        self.last_assignments: Dict[int, int] = {}
        self.last_swap_audit_triggered: bool = False
        self._audit_since: Optional[float] = None
        self._last_audit_swap_t: float = -1e9

    def reset(self) -> None:
        self.was_crowded = False
        self.last_crowded_slots = [False] * self.max_players
        self.swap_audit_streak = 0
        self.last_assignments = {}
        self.last_swap_audit_triggered = False
        self._audit_since = None
        self._last_audit_swap_t = -1e9

    def _reset_audit(self) -> None:
        self.swap_audit_streak = 0
        self._audit_since = None

    def _audit_vote(self, gain: float, anchor_sim: float, now_t: float) -> bool:
        """One frame's vote for an identity swap; True once the swap is confirmed (see AUDIT_CONFIRM_S)."""
        recent = now_t - getattr(self, "_last_audit_swap_t", -1e9) < self.AUDIT_REVERT_HOLD_S
        margin = self.AUDIT_SWAP_MARGIN * (2.0 if recent else 1.0)
        if anchor_sim > self.AUDIT_MAX_ANCHOR_SIM or gain < margin:
            self._reset_audit()
            return False
        self.swap_audit_streak += 1
        if getattr(self, "_audit_since", None) is None:
            self._audit_since = now_t
        if self.swap_audit_streak >= self.AUDIT_CONFIRM_FRAMES and now_t - self._audit_since >= self.AUDIT_CONFIRM_S:
            self._reset_audit()
            self._last_audit_swap_t = now_t
            return True
        return False

    @staticmethod
    def _swap_slot_kinematics(slot_a: "PlayerSlotState", slot_b: "PlayerSlotState") -> None:
        """
        Swaps transient kinematic state (position, velocity, smoother, calibrator, camera_x_tracker, coasting)
        between two slots when the Post-Separation Re-ID Audit detects that P1 and P2 were inverted
        during a heavy waltz/crossover occlusion, while keeping each slot's permanent `anchor_sig` intact.
        Every filter that remembers the dancer (energy scale averages, root sway, hand orientations, Small
        Space limb memory) moves with it, so each slot continues as if it had followed its dancer all along.
        HandAnchorFilter keeps no per-dancer state and stays.
        """
        pa, pb = slot_a.identity_profile, slot_b.identity_profile
        pa.cx, pb.cx = pb.cx, pa.cx
        pa.cy, pb.cy = pb.cy, pa.cy
        pa.vx, pb.vx = pb.vx, pa.vx
        pa.vy, pb.vy = pb.vy, pa.vy
        pa.sh_w, pb.sh_w = pb.sh_w, pa.sh_w
        pa.bbox, pb.bbox = pb.bbox, pa.bbox
        pa.live_sig, pb.live_sig = pb.live_sig, pa.live_sig

        slot_a.smoother, slot_b.smoother = slot_b.smoother, slot_a.smoother
        slot_a.calibrator, slot_b.calibrator = slot_b.calibrator, slot_a.calibrator
        slot_a.body_cache, slot_b.body_cache = slot_b.body_cache, slot_a.body_cache
        slot_a.camera_x_tracker, slot_b.camera_x_tracker = slot_b.camera_x_tracker, slot_a.camera_x_tracker
        slot_a.camera_y_tracker, slot_b.camera_y_tracker = slot_b.camera_y_tracker, slot_a.camera_y_tracker
        slot_a.wrist_flow, slot_b.wrist_flow = slot_b.wrist_flow, slot_a.wrist_flow
        slot_a.arm_ik, slot_b.arm_ik = slot_b.arm_ik, slot_a.arm_ik
        slot_a.energy_scaler, slot_b.energy_scaler = slot_b.energy_scaler, slot_a.energy_scaler
        slot_a.root_sway, slot_b.root_sway = slot_b.root_sway, slot_a.root_sway
        slot_a.hand_quat_smoother, slot_b.hand_quat_smoother = slot_b.hand_quat_smoother, slot_a.hand_quat_smoother
        slot_a.conf_hold, slot_b.conf_hold = slot_b.conf_hold, slot_a.conf_hold
        slot_a.small_space, slot_b.small_space = slot_b.small_space, slot_a.small_space
        slot_a._last_leg_offsets, slot_b._last_leg_offsets = slot_b._last_leg_offsets, slot_a._last_leg_offsets
        slot_a._stereo_tick, slot_b._stereo_tick = slot_b._stereo_tick, slot_a._stereo_tick
        slot_a._cached_stereo_bg_mask, slot_b._cached_stereo_bg_mask = (
            slot_b._cached_stereo_bg_mask,
            slot_a._cached_stereo_bg_mask,
        )
        # Acquire both slots' mask locks in canonical index order so off-thread
        # AsyncBridgeImageWorker.execute_mask_job() never races on person_lock or the silhouette EMA.
        first, second = (slot_a, slot_b) if slot_a.slot_index <= slot_b.slot_index else (slot_b, slot_a)
        with first._mask_lock:
            with second._mask_lock:
                slot_a.person_lock, slot_b.person_lock = slot_b.person_lock, slot_a.person_lock
                # the silhouette's temporal EMA, with the key the silhouette child process keeps it under
                slot_a.mask_builder, slot_b.mask_builder = slot_b.mask_builder, slot_a.mask_builder
        slot_a.last_norm_landmarks, slot_b.last_norm_landmarks = slot_b.last_norm_landmarks, slot_a.last_norm_landmarks
        slot_a.last_world_landmarks, slot_b.last_world_landmarks = slot_b.last_world_landmarks, slot_a.last_world_landmarks

    def match(
        self,
        slots: List["PlayerSlotState"],
        detections_norm_lm: List[Any],
        sample_bgr: Optional[np.ndarray],
        dt: Optional[float] = None,
        now: Optional[float] = None,
    ) -> Tuple[Dict[int, int], bool]:
        """
        Assigns each slot_index in `0..len(slots)-1` to at most one detection index in `0..len(detections)-1`.
        Evaluates all NMS-filtered candidate detections (up to 4) against both slots' enrolled
        long-term identity memory so a noisy/background candidate never displaces an occluded dancer.
        Returns:
            assignments: dict mapping `slot_index -> detection_index`
            is_crowded: True if the two dancers are in close waltz/crossover/overlap proximity
        """
        self.last_swap_audit_triggered = False
        now_t = time.perf_counter() if now is None else now
        num_dets = len(detections_norm_lm)
        if num_dets == 0 or not slots:
            self.last_assignments = {}
            return {}, self.was_crowded

        if len(slots) == 1:
            self.last_crowded_slots = [False]
            self.last_assignments = {0: 0}
            return {0: 0}, False

        # Extract features for ALL plausible candidate detections (not prematurely sliced to 2)
        cand_limit = max(6, len(slots) + 2) if len(slots) >= 3 else 4
        det_feats = []
        for d_idx, nlm in enumerate(detections_norm_lm[:cand_limit]):
            feats = extract_detection_features(sample_bgr, nlm)
            if feats is not None:
                det_feats.append((d_idx, feats))

        if not det_feats:
            self.last_assignments = {}
            return {}, self.was_crowded

        def _pair_is_crowded(f_a, f_b) -> bool:
            p_dist = math.hypot(f_b[0] - f_a[0], f_b[1] - f_a[1])
            p_iou = compute_bbox_iou(f_a[3], f_b[3])
            return (p_dist < self.CROWD_DIST_THRESH) or (p_iou > self.CROWD_IOU_THRESH)

        # Helper cost function combining kinematic trajectory distance + long-term appearance dissimilarity + velocity alignment
        def pair_cost(
            slot_idx: int,
            feat_tuple: Tuple[float, float, float, Tuple[float, float, float, float], AppearanceSignature],
            crowded: bool = False,
        ) -> float:
            prof = slots[slot_idx].identity_profile
            cx, cy, sh_w, _, sig = feat_tuple
            if not prof.has_valid_memory(now=now_t):
                return 0.65  # Neutral unassigned slot cost

            pred_x, pred_y = prof.predict_position(dt=dt)
            # Anisotropic distance (dy weighted at 0.45): dropping rapidly to the floor stays in the
            # dancer's vertical column and must not split into a phantom P2 slot.
            dist = math.hypot(cx - pred_x, (cy - pred_y) * 0.45)
            sim = prof.similarity_to(sig)
            app_cost = 1.0 - sim
            scale_cost = abs(math.log(max(0.25, min(4.0, max(sh_w, 1e-3) / max(prof.sh_w, 1e-3)))))

            if prof.active:
                leap, ago = 0.0, max(0.0, now_t - prof.last_seen_time)
                if ago <= self.LEAP_S:
                    near = max(self.LEAP_MIN, (self.LEAP_WIDTHS + self.LEAP_SPEED * ago) * max(sh_w, prof.sh_w))
                    beyond = abs(cx - prof.cx) / near - 1.0   # not from the prediction: a wrong jump sets its speed
                    leap = self.LEAP_PENALTY * min(1.0, max(0.0, beyond / (self.LEAP_FULL - 1.0)))
                vel_len = math.hypot(prof.vx, prof.vy)
                disp_x = cx - prof.cx
                disp_y = cy - prof.cy
                disp_len = math.hypot(disp_x, disp_y)
                vel_align_bonus = 0.0
                if vel_len > 0.08 and disp_len > 0.02:
                    cos_theta = (prof.vx * disp_x + prof.vy * disp_y) / (vel_len * disp_len)
                    vel_align_bonus = -0.25 * float(cos_theta)
                if crowded:
                    # During close arm/body overlap, shirt color patches are partially occluded ->
                    # rely slightly more on predicted spatial trajectory and momentum.
                    return leap + max(0.0, 1.25 * dist + 0.60 * app_cost + 0.20 * scale_cost + vel_align_bonus)
                return leap + max(0.0, 1.05 * dist + 0.85 * app_cost + 0.20 * scale_cost + vel_align_bonus)
            else:
                # Re-entry after temporary exit: rely primarily on long-term visual appearance memory!
                return 0.25 * dist + 1.35 * app_cost + 0.30 * scale_cost

        # N-Player (3P/4P) general path using Hungarian N x M solver + per-slot crowding + N-way swap audit
        if len(slots) >= 3:
            return self._match_n_players(
                slots=slots,
                det_feats=det_feats,
                pair_cost_fn=pair_cost,
                pair_crowded_fn=_pair_is_crowded,
                dt=dt,
                now_t=now_t,
            )

        p0 = slots[0].identity_profile
        p1 = slots[1].identity_profile
        p0_mem = p0.has_valid_memory(now=now_t)
        p1_mem = p1.has_valid_memory(now=now_t)

        assignments: Dict[int, int] = {}

        # Case 1: Neither slot has been enrolled yet -> deterministic screen order
        if not p0_mem and not p1_mem:
            sorted_dets = sorted(det_feats[:2], key=lambda item: item[1][0])
            is_crowded = _pair_is_crowded(sorted_dets[0][1], sorted_dets[1][1]) if len(sorted_dets) >= 2 else False
            for s_idx, (d_idx, (cx, cy, sh_w, bbox, sig)) in enumerate(sorted_dets[:2]):
                assignments[s_idx] = d_idx
                slots[s_idx].identity_profile.update(cx, cy, sh_w, bbox, sig, is_crowded=is_crowded, dt=dt, now=now_t)
            self.was_crowded = is_crowded
            self.last_crowded_slots = [is_crowded, is_crowded]
            self.last_assignments = dict(assignments)
            return assignments, is_crowded

        # Case 2: Only 1 detection present in frame
        if len(det_feats) == 1:
            d_idx, feat = det_feats[0]
            cx, cy, sh_w, bbox, sig = feat
            if p0_mem and not p1_mem:
                dist0 = math.hypot(cx - p0.cx, (cy - p0.cy) * 0.45)
                sim0 = p0.similarity_to(sig)
                if p0.active and dist0 > 0.38 and sim0 < 0.42:
                    chosen_slot = 1
                else:
                    chosen_slot = 0
            elif p1_mem and not p0_mem:
                dist1 = math.hypot(cx - p1.cx, (cy - p1.cy) * 0.45)
                sim1 = p1.similarity_to(sig)
                if p1.active and dist1 > 0.38 and sim1 < 0.42:
                    chosen_slot = 0
                else:
                    chosen_slot = 1
            else:
                # Both slots have memory: prevent an inactive/distant slot with similar clothing
                # from stealing a surviving detection from an active nearby slot (stops 2P
                # alternating dropouts when MediaPipe momentarily drops to 1 pose), while still
                # allowing a visually distinct returning player (e.g. Orange vs Blue) to re-claim.
                p0_px, p0_py = p0.predict_position(dt=dt)
                p1_px, p1_py = p1.predict_position(dt=dt)
                d0_pred = math.hypot(cx - p0_px, (cy - p0_py) * 0.45)
                d1_pred = math.hypot(cx - p1_px, (cy - p1_py) * 0.45)
                sim0 = p0.similarity_to(sig)
                sim1 = p1.similarity_to(sig)
                if (
                    p0.active
                    and not p1.active
                    and d0_pred < 0.22
                    and d1_pred > (d0_pred + 0.12)
                    and (sim1 - sim0) < 0.18
                ):
                    chosen_slot = 0
                elif (
                    p1.active
                    and not p0.active
                    and d1_pred < 0.22
                    and d0_pred > (d1_pred + 0.12)
                    and (sim0 - sim1) < 0.18
                ):
                    chosen_slot = 1
                else:
                    c0 = pair_cost(0, feat, crowded=self.was_crowded)
                    c1 = pair_cost(1, feat, crowded=self.was_crowded)
                    if p0.active and p1.active:
                        if d0_pred + 0.08 < d1_pred:
                            c0 -= 0.18
                        elif d1_pred + 0.08 < d0_pred:
                            c1 -= 0.18
                    chosen_slot = 0 if c0 <= c1 else 1

            # Check if the missing slot was just overlapping with this surviving detection
            # (e.g., P1 placed an arm across P2 and MediaPipe momentarily collapsed to 1 pose).
            other_slot = 1 - chosen_slot
            other_prof = slots[other_slot].identity_profile
            is_crowded = False
            if other_prof.is_enrolled and (other_prof.active or (now_t - other_prof.last_seen_time) <= 0.85):
                d_other = math.hypot(cx - other_prof.cx, cy - other_prof.cy)
                iou_other = compute_bbox_iou(bbox, other_prof.bbox)
                if self.was_crowded or d_other < self.CROWD_DIST_THRESH * 1.35 or iou_other > 0.02:
                    is_crowded = True

            assignments[chosen_slot] = d_idx
            slots[chosen_slot].identity_profile.update(
                cx, cy, sh_w, bbox, sig, is_crowded=is_crowded, dt=dt, now=now_t
            )
            self.was_crowded = is_crowded
            self.last_crowded_slots = [is_crowded, is_crowded]
            self._reset_audit()
            self.last_assignments = dict(assignments)
            return assignments, is_crowded

        # Case 3: 2+ detections present in frame -> evaluate all ordered pairs (i != j)
        # Uses spatial continuity against each slot's predicted position (never raw array index)
        # so re-sorting candidates by MediaPipe plausibility score never induces a false swap.
        p0_pred = p0.predict_position(dt=dt) if p0.active else (p0.cx, p0.cy)
        p1_pred = p1.predict_position(dt=dt) if p1.active else (p1.cx, p1.cy)
        both_active = bool(p0.active and p1.active)

        best_cost = float("inf")
        best_pair: Optional[Tuple[int, int, Any, Any, bool]] = None

        n_cands = len(det_feats)
        for i in range(n_cands):
            di, fi = det_feats[i]
            for j in range(n_cands):
                if i == j:
                    continue
                dj, fj = det_feats[j]
                pair_crowded = _pair_is_crowded(fi, fj)
                cost = pair_cost(0, fi, crowded=pair_crowded) + pair_cost(1, fj, crowded=pair_crowded)

                # Spatial-continuity inertia: gently favor keeping each active slot on the closer body
                if both_active:
                    d_direct = (
                        math.hypot(fi[0] - p0_pred[0], fi[1] - p0_pred[1])
                        + math.hypot(fj[0] - p1_pred[0], fj[1] - p1_pred[1])
                    )
                    d_swapped = (
                        math.hypot(fj[0] - p0_pred[0], fj[1] - p0_pred[1])
                        + math.hypot(fi[0] - p1_pred[0], fi[1] - p1_pred[1])
                    )
                    if d_direct + 0.015 < d_swapped:
                        bonus_scale = 1.25 if pair_crowded else 0.55
                        cost -= self.CURRENT_SLOT_INERTIA_BONUS * bonus_scale

                if cost < best_cost:
                    best_cost = cost
                    best_pair = (di, dj, fi, fj, pair_crowded)

        if best_pair is None:
            self.last_assignments = {}
            return {}, False

        d_s0, d_s1, f_s0, f_s1, is_crowded = best_pair
        assignments[0] = d_s0
        assignments[1] = d_s1

        # Post-Separation Re-Identification Audit:
        # When both dancers are clearly separated (not crowded) and both have consolidated permanent anchors,
        # verify that their current appearance matches their permanent anchor better than the swapped pairing.
        if (
            not is_crowded
            and p0.is_enrolled
            and p1.is_enrolled
            and p0.anchor_sig is not None
            and p1.anchor_sig is not None
            and p0.clean_frames >= 10
            and p1.clean_frames >= 10
        ):
            sig_s0 = f_s0[4]
            sig_s1 = f_s1[4]
            sim_direct = compute_signature_similarity(p0.anchor_sig, sig_s0) + compute_signature_similarity(p1.anchor_sig, sig_s1)
            sim_swapped = compute_signature_similarity(p0.anchor_sig, sig_s1) + compute_signature_similarity(p1.anchor_sig, sig_s0)

            anchor_sim = compute_signature_similarity(p0.anchor_sig, p1.anchor_sig)
            if self._audit_vote(sim_swapped - sim_direct, anchor_sim, now_t):
                # Confirmed identity inversion after waltz/occlusion -> restore true identities!
                self._swap_slot_kinematics(slots[0], slots[1])
                assignments[0], assignments[1] = assignments[1], assignments[0]
                f_s0, f_s1 = f_s1, f_s0
                self.last_swap_audit_triggered = True
        else:
            self._reset_audit()

        slots[0].identity_profile.update(*f_s0, is_crowded=is_crowded, dt=dt, now=now_t)
        slots[1].identity_profile.update(*f_s1, is_crowded=is_crowded, dt=dt, now=now_t)
        self.was_crowded = is_crowded
        self.last_crowded_slots = [is_crowded, is_crowded]
        self.last_assignments = dict(assignments)
        return assignments, is_crowded

    def _match_n_players(
        self,
        *,
        slots: List["PlayerSlotState"],
        det_feats: List[Tuple[int, Any]],
        pair_cost_fn: Any,
        pair_crowded_fn: Any,
        dt: Optional[float],
        now_t: float,
    ) -> Tuple[Dict[int, int], bool]:
        """
        General N-player (3P/4P) association using Hungarian N x M minimum-cost assignment,
        per-slot crowding flags (`last_crowded_slots`), and N-way Post-Separation Re-ID Audit.
        """
        n_slots = len(slots)
        prev_crowded = (
            list(self.last_crowded_slots[:n_slots])
            if len(self.last_crowded_slots) >= n_slots
            else ([False] * n_slots)
        )
        has_any_mem = any(s.identity_profile.has_valid_memory(now=now_t) for s in slots)
        assignments: Dict[int, int] = {}
        assigned_feats: Dict[int, Any] = {}

        if not has_any_mem:
            sorted_dets = sorted(det_feats[:n_slots], key=lambda item: item[1][0])
            for s_idx, (d_idx, feat) in enumerate(sorted_dets):
                assignments[s_idx] = d_idx
                assigned_feats[s_idx] = feat
        else:
            # Build N_slots x N_dets cost matrix with spatial-continuity inertia bonus
            n_dets = len(det_feats)
            preds = [
                s.identity_profile.predict_position(dt=dt)
                if s.identity_profile.active
                else (s.identity_profile.cx, s.identity_profile.cy)
                for s in slots
            ]
            # For each detection, find the closest active slot to award gentle continuity inertia
            closest_active_for_det: List[Optional[int]] = [None] * n_dets
            for j, (_, feat) in enumerate(det_feats):
                best_d = float("inf")
                best_s: Optional[int] = None
                for s_idx, slot in enumerate(slots):
                    if not slot.identity_profile.active:
                        continue
                    d_s = math.hypot(feat[0] - preds[s_idx][0], feat[1] - preds[s_idx][1])
                    if d_s < best_d:
                        best_d = d_s
                        best_s = s_idx
                if best_s is not None and best_d < 0.25:
                    closest_active_for_det[j] = best_s

            # Per detection: the closest active slot (distance to its prediction, similarity), and whether any slot
            # with memory (active, or lost within its re-entry window) plausibly owns it
            active_claim: List[Optional[Tuple[float, float]]] = [None] * n_dets
            owned = [False] * n_dets
            for j, (_, feat) in enumerate(det_feats):
                for s_idx, slot in enumerate(slots):
                    prof = slot.identity_profile
                    if not prof.has_valid_memory(now=now_t):
                        continue
                    d_m = math.hypot(feat[0] - preds[s_idx][0], feat[1] - preds[s_idx][1])
                    sim_m = prof.similarity_to(feat[4])
                    owned[j] = owned[j] or d_m <= 0.38 or sim_m >= 0.42
                    if prof.active and (active_claim[j] is None or d_m < active_claim[j][0]):
                        active_claim[j] = (d_m, sim_m)

            cost_matrix: List[List[float]] = []
            for s_idx in range(n_slots):
                row: List[float] = []
                prof = slots[s_idx].identity_profile
                for j, (_, feat) in enumerate(det_feats):
                    c = float(pair_cost_fn(s_idx, feat, crowded=prev_crowded[s_idx]))
                    if closest_active_for_det[j] == s_idx:
                        bonus_scale = 1.0 if prev_crowded[s_idx] else 0.55
                        c = max(0.0, c - self.CURRENT_SLOT_INERTIA_BONUS * bonus_scale)
                    if not prof.has_valid_memory(now=now_t):
                        steals = owned[j]
                    elif not prof.active and active_claim[j] is not None:
                        d_a, sim_a = active_claim[j]
                        d_s = math.hypot(feat[0] - prof.cx, feat[1] - prof.cy)
                        steals = d_a < 0.22 and d_s > d_a + 0.12 and (prof.similarity_to(feat[4]) - sim_a) < 0.18
                    else:
                        steals = False
                    if steals:
                        c += self.UNTRACKED_STEAL_PENALTY
                    row.append(c)
                cost_matrix.append(row)

            for s_idx, det_pos in _solve_linear_assignment(cost_matrix):
                d_idx, feat = det_feats[det_pos]
                assignments[s_idx] = d_idx
                assigned_feats[s_idx] = feat

        # Compute per-slot crowding flags (so P1xP2 crossing on left never freezes P3/P4 on right!)
        crowded_slots = [False] * n_slots
        assigned_keys = sorted(assigned_feats.keys())
        for idx_a in range(len(assigned_keys)):
            sa = assigned_keys[idx_a]
            fa = assigned_feats[sa]
            for idx_b in range(idx_a + 1, len(assigned_keys)):
                sb = assigned_keys[idx_b]
                fb = assigned_feats[sb]
                if pair_crowded_fn(fa, fb):
                    crowded_slots[sa] = True
                    crowded_slots[sb] = True
            # Also check proximity to any recently-missing enrolled slot (momentary overlap occlusion)
            for s_other in range(n_slots):
                if s_other in assigned_feats:
                    continue
                op = slots[s_other].identity_profile
                if op.is_enrolled and (op.active or (now_t - op.last_seen_time) <= 0.85):
                    d_o = math.hypot(fa[0] - op.cx, fa[1] - op.cy)
                    iou_o = compute_bbox_iou(fa[3], op.bbox)
                    if d_o < self.CROWD_DIST_THRESH * 1.25 or iou_o > 0.03:
                        crowded_slots[sa] = True
                        crowded_slots[s_other] = True

        # N-way Post-Separation Re-ID Audit on all non-crowded, enrolled slots with mature anchors
        clean_slots = [
            s_idx
            for s_idx in assigned_keys
            if (
                not crowded_slots[s_idx]
                and slots[s_idx].identity_profile.is_enrolled
                and slots[s_idx].identity_profile.anchor_sig is not None
                and slots[s_idx].identity_profile.clean_frames >= 10
            )
        ]
        if len(clean_slots) >= 2:
            sim_direct = 0.0
            audit_cost: List[List[float]] = []
            for r_i, s_anchor in enumerate(clean_slots):
                a_sig = slots[s_anchor].identity_profile.anchor_sig
                row_a: List[float] = []
                for c_j, s_obs in enumerate(clean_slots):
                    sim = compute_signature_similarity(a_sig, assigned_feats[s_obs][4])
                    if r_i == c_j:
                        sim_direct += sim
                    row_a.append(1.0 - sim)
                audit_cost.append(row_a)
            opt_pairs = _solve_linear_assignment(audit_cost)
            sim_opt = sum(1.0 - audit_cost[r][c] for r, c in opt_pairs)
            is_perm_changed = any(r != c for r, c in opt_pairs)
            moved = [clean_slots[r] for r, c in opt_pairs if r != c]
            anchor_sim = max(
                (compute_signature_similarity(slots[a].identity_profile.anchor_sig, slots[b].identity_profile.anchor_sig)
                 for a in moved for b in moved if a < b),
                default=0.0,
            )
            if not is_perm_changed:
                self._reset_audit()
            elif self._audit_vote(sim_opt - sim_direct, anchor_sim, now_t):
                # Decompose target permutation into pairwise swaps
                perm = {clean_slots[r]: clean_slots[c] for r, c in opt_pairs}
                visited: set = set()
                for start_s in clean_slots:
                    if start_s in visited or perm[start_s] == start_s:
                        continue
                    cycle = []
                    cur = start_s
                    while cur not in visited:
                        visited.add(cur)
                        cycle.append(cur)
                        cur = perm[cur]
                    for ci in range(len(cycle) - 1):
                        sa, sb = cycle[ci], cycle[ci + 1]
                        self._swap_slot_kinematics(slots[sa], slots[sb])
                        assignments[sa], assignments[sb] = assignments[sb], assignments[sa]
                        assigned_feats[sa], assigned_feats[sb] = assigned_feats[sb], assigned_feats[sa]
                self.last_swap_audit_triggered = True
        else:
            self._reset_audit()

        for s_idx, feat in assigned_feats.items():
            slots[s_idx].identity_profile.update(*feat, is_crowded=crowded_slots[s_idx], dt=dt, now=now_t)

        any_crowded = any(crowded_slots)
        self.was_crowded = any_crowded
        self.last_crowded_slots = crowded_slots
        self.last_assignments = dict(assignments)
        return assignments, any_crowded


class _StaticZoneTrack:
    """Lightweight temporal tracker for a candidate bbox used to identify frozen TV/poster/mirror ghosts."""
    __slots__ = (
        "cx",
        "cy",
        "bw",
        "bh",
        "first_ts",
        "last_ts",
        "prev_pts",
        "motion_ema",
        "ever_moved",
        "hits",
        "is_locked_static",
    )

    def __init__(self, cx: float, cy: float, bw: float, bh: float, pts: Tuple[Tuple[float, float], ...], now_ts: float):
        self.cx = cx
        self.cy = cy
        self.bw = bw
        self.bh = bh
        self.first_ts = now_ts
        self.last_ts = now_ts
        self.prev_pts = pts
        self.motion_ema = 0.0
        self.ever_moved = False
        self.hits = 1
        self.is_locked_static = False


class StaticBackgroundRejector:
    """
    Skalitz Tracking Engine — Anti-Reflection / Anti-TV / Static Background Ghost Filter (< 0.05 ms/frame).

    Suppresses:
      1. Any candidate whose torso center falls inside a user-configured normalized `exclusion_zones` box.
      2. Secondary / extra detections (lower-scored than the primary dancer) whose normalized bbox and
         shoulder/wrist landmarks remain frozen in place with near-zero motion for >= `lock_duration_s`
         (e.g., background TV coach, mirror reflection, poster, or mannequin).

    Safety invariant: NEVER suppresses the sole primary candidate (`idx == 0`) via automatic static lock
    so a real human dancer standing still in the Just Dance menu is never dropped.
    """

    MAX_TRACKS = 16
    STALE_TIMEOUT_S = 8.0
    MATCH_CENTER_TOL = 0.035
    MATCH_SIZE_TOL = 0.045
    STATIC_MOTION_THRESH = 0.0016
    HUMAN_MOTION_THRESH = 0.009
    MIN_STATIC_HITS = 15

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = cfg if cfg is not None else {}
        self.tracks: List[_StaticZoneTrack] = []
        self.last_suppressed_count: int = 0

    def reset(self) -> None:
        self.tracks.clear()
        self.last_suppressed_count = 0

    @staticmethod
    def _parse_exclusion_zones(cfg: Dict[str, Any]) -> List[Tuple[float, float, float, float]]:
        raw = cfg.get("exclusion_zones", [])
        if not isinstance(raw, (list, tuple)):
            return []
        zones: List[Tuple[float, float, float, float]] = []
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) == 4:
                try:
                    x1, y1, x2, y2 = (float(item[0]), float(item[1]), float(item[2]), float(item[3]))
                    if all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                        lo_x, hi_x = min(x1, x2), max(x1, x2)
                        lo_y, hi_y = min(y1, y2), max(y1, y2)
                        if (hi_x - lo_x) > 0.01 and (hi_y - lo_y) > 0.01:
                            zones.append((lo_x, lo_y, hi_x, hi_y))
                except (TypeError, ValueError):
                    continue
        return zones

    @staticmethod
    def _summarize_candidate(norm_lm: Any) -> Optional[Tuple[float, float, float, float, Tuple[Tuple[float, float], ...]]]:
        if not norm_lm or len(norm_lm) <= RIGHT_HIP:
            return None
        sh_l = norm_lm[LEFT_SHOULDER]
        sh_r = norm_lm[RIGHT_SHOULDER]
        hp_l = norm_lm[LEFT_HIP]
        hp_r = norm_lm[RIGHT_HIP]
        xs = [float(sh_l.x), float(sh_r.x), float(hp_l.x), float(hp_r.x)]
        ys = [float(sh_l.y), float(sh_r.y), float(hp_l.y), float(hp_r.y)]
        cx = 0.25 * sum(xs)
        cy = 0.25 * sum(ys)
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        pts_list: List[Tuple[float, float]] = [
            (float(sh_l.x), float(sh_l.y)),
            (float(sh_r.x), float(sh_r.y)),
        ]
        if len(norm_lm) > RIGHT_WRIST:
            wr_l = norm_lm[LEFT_WRIST]
            wr_r = norm_lm[RIGHT_WRIST]
            pts_list.append((float(wr_l.x), float(wr_l.y)))
            pts_list.append((float(wr_r.x), float(wr_r.y)))
        return cx, cy, bw, bh, tuple(pts_list)

    def _update_track(
        self,
        cx: float,
        cy: float,
        bw: float,
        bh: float,
        pts: Tuple[Tuple[float, float], ...],
        now_ts: float,
        lock_duration_s: float,
    ) -> _StaticZoneTrack:
        best_tr: Optional[_StaticZoneTrack] = None
        best_dist = 999.0
        for tr in self.tracks:
            d = math.hypot(cx - tr.cx, cy - tr.cy)
            if d < self.MATCH_CENTER_TOL and abs(bh - tr.bh) < self.MATCH_SIZE_TOL and d < best_dist:
                best_dist = d
                best_tr = tr

        if best_tr is None:
            tr = _StaticZoneTrack(cx, cy, bw, bh, pts, now_ts)
            if len(self.tracks) >= self.MAX_TRACKS:
                self.tracks.sort(key=lambda t: t.last_ts)
                self.tracks.pop(0)
            self.tracks.append(tr)
            return tr

        n_pts = min(len(pts), len(best_tr.prev_pts))
        if n_pts > 0:
            step_sum = sum(
                math.hypot(pts[i][0] - best_tr.prev_pts[i][0], pts[i][1] - best_tr.prev_pts[i][1])
                for i in range(n_pts)
            )
            mean_step = step_sum / float(n_pts)
        else:
            mean_step = 0.0

        best_tr.motion_ema = 0.80 * best_tr.motion_ema + 0.20 * mean_step
        best_tr.cx = 0.85 * best_tr.cx + 0.15 * cx
        best_tr.cy = 0.85 * best_tr.cy + 0.15 * cy
        best_tr.bw = 0.85 * best_tr.bw + 0.15 * bw
        best_tr.bh = 0.85 * best_tr.bh + 0.15 * bh
        best_tr.prev_pts = pts
        best_tr.last_ts = now_ts
        best_tr.hits += 1

        if mean_step > self.HUMAN_MOTION_THRESH or best_tr.motion_ema > (self.STATIC_MOTION_THRESH * 2.0):
            best_tr.ever_moved = True
            best_tr.is_locked_static = False
        elif (
            not best_tr.ever_moved
            and best_tr.hits >= self.MIN_STATIC_HITS
            and (now_ts - best_tr.first_ts) >= lock_duration_s
            and best_tr.motion_ema < self.STATIC_MOTION_THRESH
        ):
            best_tr.is_locked_static = True

        return best_tr

    def filter_candidates(
        self,
        candidates: List[Tuple[float, Tuple[Any, Any, Any]]],
        now_ts: Optional[float] = None,
        max_players: int = 1,
    ) -> Tuple[List[Tuple[float, Tuple[Any, Any, Any]]], int]:
        """
        Filters sorted `(score, (w_lm, n_lm, seg_obj))` candidates through exclusion zones and
        secondary static-ghost rejection. Returns `(kept_candidates, suppressed_count)`.
        """
        zones = self._parse_exclusion_zones(self.cfg)
        lock_static = bool(self.cfg.get("static_ghost_filter_enabled", True)) or bool(self.cfg.get("small_space_assist_enabled", False))
        if not candidates or not (lock_static or zones):
            self.last_suppressed_count = 0
            return candidates, 0

        now_t = time.perf_counter() if now_ts is None else float(now_ts)
        self.tracks = [t for t in self.tracks if (now_t - t.last_ts) <= self.STALE_TIMEOUT_S]
        lock_duration_s = max(1.0, float(self.cfg.get("static_ghost_lock_s", 3.2)))

        kept: List[Tuple[float, Tuple[Any, Any, Any]]] = []
        suppressed = 0
        min_protected = max(1, int(max_players))
        primary_is_static = False

        for idx, cand in enumerate(candidates):
            score, (w_lm, n_lm, seg_obj) = cand
            summary = self._summarize_candidate(n_lm)
            if summary is None:
                kept.append(cand)
                continue
            cx, cy, bw, bh, pts = summary

            # 1. Explicit exclusion zones (e.g., background TV or mirror)
            in_zone = any((zx1 <= cx <= zx2 and zy1 <= cy <= zy2) for zx1, zy1, zx2, zy2 in zones)
            if in_zone:
                suppressed += 1
                continue

            tr = self._update_track(cx, cy, bw, bh, pts, now_t, lock_duration_s)
            if idx == 0:
                primary_is_static = bool(tr.is_locked_static)

            # 2. Automatic static ghost rejection:
            #    - Never drops sole P1 (idx == 0).
            #    - Always drops extra detections beyond max_players (idx >= max_players) when static-locked.
            #    - In 2P mode, only drops idx == 1 if it is sub-pixel frozen while P1 is actively moving
            #      (prevents two standing dancers in a menu from alternatingly suppressing each other).
            if lock_static and tr.is_locked_static:
                if idx >= min_protected:
                    suppressed += 1
                    continue
                if min_protected == 2 and idx >= 1 and not primary_is_static:
                    suppressed += 1
                    continue

            kept.append(cand)

        self.last_suppressed_count = suppressed
        return kept, suppressed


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
    "StaticBackgroundRejector",
]
