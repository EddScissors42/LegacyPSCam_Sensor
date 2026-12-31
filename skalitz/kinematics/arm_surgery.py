"""
Skalitz Tracking Engine — Surgical Arm Post-Processing Module.

Addresses the two structural weaknesses of single-pass 256x256 BlazePose arm inference
across all cameras (PS4 Camera, USB Webcams, Phone Camera) in < 0.6 ms/frame:

  1. WristOpticalFlowTracker (Surgery 1 — PyrLK Optical Flow with Forward-Backward Check):
     Tracks the real image pixels of Left & Right wrists on a lightweight 320px luminance buffer
     between consecutive frames (`~0.35 ms`). Uses direct pixel motion to:
       - Un-swap Left <-> Right arm cross-assignments during fast X-crossovers & spins.
       - Sustain XY wrist/hand trajectory during low-confidence motion blur dips (`conf < 0.50`)
         strictly when forward-backward optical error is tiny (`<= 2.2 px`).

  2. ArmTwoBoneIKSolver (Surgery 2 — Analytical 3D 2-Bone Arm IK with Continuous Pole Vector):
     Uses the dancer's learned `upper_arm` and `forearm` lengths from `SessionBodyCache` and the
     3D Law of Cosines (`~0.08 ms`, pure scalar math) to reconstruct collapsed, over-stretched,
     or backward-folded elbows while preserving the observed Wrist & Hand positions exactly.
     Healthy elbows are left 100% untouched.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

# MediaPipe normalized landmark indices for Left & Right wrists
_MP_LEFT_WRIST = 15
_MP_RIGHT_WRIST = 16


class WristOpticalFlowTracker:
    """
    Lightweight Pyramidal Lucas-Kanade (`PyrLK`) wrist tracker with strict forward-backward
    consistency verification (`~0.35 ms/frame` on a 320px green-channel luminance buffer).
    """

    FLOW_W = 320
    MAX_FB_ERR_SWAP_PX = 3.0
    MAX_FB_ERR_ASSIST_PX = 2.2
    MAX_ASSIST_STEP_M = 0.14
    LOW_CONF_ASSIST_THRESH = 0.50
    FAST_BLUR_ASSIST_THRESH = 0.58
    FAST_BLUR_MIN_STEP_PX = 4.0

    def __init__(self) -> None:
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_luma_snap: Optional[np.ndarray] = None
        self._prev_pts_norm: Optional[Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]] = None
        self._flow_h: int = 0
        self._flow_w: int = 0
        self._lk_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        self.last_optical_unswapped: bool = False
        self.last_assisted_sides: Tuple[str, ...] = ()
        self.last_flow_skipped: bool = False

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_luma_snap = None
        self._prev_pts_norm = None
        self._flow_h = 0
        self._flow_w = 0
        self.last_optical_unswapped = False
        self.last_assisted_sides = ()
        self.last_flow_skipped = False

    def _snapshot_luma_fast(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Ultra-fast (~0.04 ms) strided green-channel snapshot immune to camera ring-buffer reuse."""
        if frame_bgr is None or not hasattr(frame_bgr, "shape") or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        if w < 32 or h < 32:
            return None
        plane = frame_bgr[:, :, 1] if frame_bgr.ndim == 3 else frame_bgr
        step = max(1, w // self.FLOW_W)
        return np.ascontiguousarray(plane[::step, ::step])

    def _extract_luma_320(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if frame_bgr is None or not hasattr(frame_bgr, "shape") or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        if w < 32 or h < 32:
            return None
        # Green channel (index 1) is the sharpest low-noise luminance proxy (zero BGR->GRAY copy)
        plane = frame_bgr[:, :, 1] if frame_bgr.ndim == 3 else frame_bgr
        if w > self.FLOW_W:
            fw = self.FLOW_W
            fh = max(32, (int(round(h * (fw / float(w)))) // 2) * 2)
            return cv2.resize(plane, (fw, fh), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(plane)

    @staticmethod
    def _extract_wrist_norm(norm_lm: Any, mp_idx: int) -> Optional[Tuple[float, float, float]]:
        if norm_lm is None or len(norm_lm) <= mp_idx:
            return None
        lm = norm_lm[mp_idx]
        x = float(lm.x)
        y = float(lm.y)
        vis = float(getattr(lm, "visibility", 1.0))
        pres = float(getattr(lm, "presence", 1.0))
        conf = min(1.0, max(0.0, min(vis, pres)))
        if not (0.01 <= x <= 0.99 and 0.01 <= y <= 0.99):
            return None
        return (x, y, conf)

    def refine(
        self,
        frame_bgr: Optional[np.ndarray],
        norm_lm: Any,
        kinect_joints: List[Tuple[float, float, float, float]],
        appearance: Any = None,
        shared_luma_cache: Optional[Dict[str, Optional[np.ndarray]]] = None,
    ) -> List[Tuple[float, float, float, float]]:
        """
        Refines Left & Right wrists/arms in `kinect_joints` using forward-backward validated
        PyrLK optical flow from `frame_bgr` (and optional Skin/Shirt appearance verification).
        Returns updated 25-joint list.
        """
        self.last_optical_unswapped = False
        self.last_assisted_sides = ()
        self.last_flow_skipped = False
        if not kinect_joints or len(kinect_joints) < 12 or frame_bgr is None or norm_lm is None:
            return kinect_joints

        cur_l = self._extract_wrist_norm(norm_lm, _MP_LEFT_WRIST)
        cur_r = self._extract_wrist_norm(norm_lm, _MP_RIGHT_WRIST)

        # Conditional lazy PyrLK gate: when both wrists are high-confidence (>= 0.65),
        # well-separated (>= 0.18 norm), and not jumping abruptly (<= 0.10 norm/tick),
        # optical flow cannot trigger un-swap or low-conf assist — skip PyrLK completely
        # and store an ultra-fast strided luma snapshot so the next risky frame still has
        # a valid previous-frame reference.
        needs_flow = False
        if cur_l is None or cur_r is None:
            needs_flow = True
        else:
            w_conf_l = min(cur_l[2], float(kinect_joints[6][3]))
            w_conf_r = min(cur_r[2], float(kinect_joints[10][3]))
            sep_cur = math.hypot(cur_l[0] - cur_r[0], cur_l[1] - cur_r[1])
            sep_prev = 1.0
            jump_l = 0.0
            jump_r = 0.0
            if self._prev_pts_norm is not None:
                prev_l, prev_r = self._prev_pts_norm
                if prev_l is not None and prev_r is not None:
                    sep_prev = math.hypot(prev_l[0] - prev_r[0], prev_l[1] - prev_r[1])
                if prev_l is not None:
                    jump_l = math.hypot(cur_l[0] - prev_l[0], cur_l[1] - prev_l[1])
                if prev_r is not None:
                    jump_r = math.hypot(cur_r[0] - prev_r[0], cur_r[1] - prev_r[1])
            if (
                w_conf_l < 0.65
                or w_conf_r < 0.65
                or sep_cur < 0.18
                or sep_prev < 0.18
                or jump_l > 0.10
                or jump_r > 0.10
            ):
                needs_flow = True

        # Optional Shirt-Slip Check (only when wrist is inside torso box with conf < 0.62)
        shirt_slipped: set = set()
        if (
            appearance is not None
            and getattr(appearance, "skin_shirt_ready", False)
            and len(norm_lm) > 24
        ):
            sh_l_n, sh_r_n = norm_lm[11], norm_lm[12]
            hip_l_n, hip_r_n = norm_lm[23], norm_lm[24]
            t_x0 = min(float(sh_l_n.x), float(sh_r_n.x), float(hip_l_n.x), float(hip_r_n.x))
            t_x1 = max(float(sh_l_n.x), float(sh_r_n.x), float(hip_l_n.x), float(hip_r_n.x))
            t_y0 = min(float(sh_l_n.y), float(sh_r_n.y))
            t_y1 = max(float(hip_l_n.y), float(hip_r_n.y))
            for side, wi, cur_w in (("left", 6, cur_l), ("right", 10, cur_r)):
                if cur_w is None:
                    continue
                wc = min(cur_w[2], float(kinect_joints[wi][3]))
                if wc < 0.62 and t_x0 <= cur_w[0] <= t_x1 and t_y0 <= cur_w[1] <= t_y1:
                    sc = appearance.score_wrist_patch(frame_bgr, cur_w[0], cur_w[1])
                    if sc is not None and sc[1] < 0.35 and sc[0] > 0.58:
                        shirt_slipped.add(side)
                        needs_flow = True

        if not needs_flow:
            self.last_flow_skipped = True
            if shared_luma_cache is not None:
                snap = shared_luma_cache.get("snap")
                if snap is None:
                    snap = self._snapshot_luma_fast(frame_bgr)
                    shared_luma_cache["snap"] = snap
                self._prev_luma_snap = snap
            else:
                self._prev_luma_snap = self._snapshot_luma_fast(frame_bgr)
            self._prev_gray = None
            self._prev_pts_norm = (
                (cur_l[0], cur_l[1]) if cur_l is not None else None,
                (cur_r[0], cur_r[1]) if cur_r is not None else None,
            )
            return kinect_joints

        if shared_luma_cache is not None:
            gray = shared_luma_cache.get("gray")
            if gray is None:
                gray = self._extract_luma_320(frame_bgr)
                shared_luma_cache["gray"] = gray
        else:
            gray = self._extract_luma_320(frame_bgr)
        if gray is None:
            return kinect_joints
        fh, fw = gray.shape[:2]

        if self._prev_gray is None and self._prev_luma_snap is not None:
            prev_gray = self._extract_luma_320(self._prev_luma_snap)
            if prev_gray is not None:
                if prev_gray.shape != (fh, fw):
                    prev_gray = cv2.resize(prev_gray, (fw, fh), interpolation=cv2.INTER_LINEAR)
                self._prev_gray = prev_gray
                self._flow_h, self._flow_w = fh, fw
            self._prev_luma_snap = None

        out = list(kinect_joints)
        pred_l: Optional[Tuple[float, float, float, float]] = None  # (x_norm, y_norm, fb_err_px, step_px)
        pred_r: Optional[Tuple[float, float, float, float]] = None

        if (
            self._prev_gray is not None
            and self._prev_pts_norm is not None
            and self._flow_w == fw
            and self._flow_h == fh
        ):
            prev_l, prev_r = self._prev_pts_norm
            pts_list = []
            idx_map = []
            if prev_l is not None:
                pts_list.append([[prev_l[0] * fw, prev_l[1] * fh]])
                idx_map.append("left")
            if prev_r is not None:
                pts_list.append([[prev_r[0] * fw, prev_r[1] * fh]])
                idx_map.append("right")

            if pts_list:
                p0 = np.array(pts_list, dtype=np.float32)
                try:
                    p1, st_f, _ = cv2.calcOpticalFlowPyrLK(
                        self._prev_gray, gray, p0, None,
                        winSize=(15, 15), maxLevel=2, criteria=self._lk_criteria,
                    )
                    p0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(
                        gray, self._prev_gray, p1, None,
                        winSize=(15, 15), maxLevel=2, criteria=self._lk_criteria,
                    )
                    if p1 is not None and p0_back is not None and st_f is not None and st_b is not None:
                        for k, side in enumerate(idx_map):
                            if st_f[k][0] == 1 and st_b[k][0] == 1:
                                nx_px, ny_px = float(p1[k, 0, 0]), float(p1[k, 0, 1])
                                if 2.0 <= nx_px <= fw - 3.0 and 2.0 <= ny_px <= fh - 3.0:
                                    fb_err = math.hypot(
                                        float(p0_back[k, 0, 0]) - float(p0[k, 0, 0]),
                                        float(p0_back[k, 0, 1]) - float(p0[k, 0, 1]),
                                    )
                                    # Reject extreme optical jump (> 22% frame width in 1 tick)
                                    step_px = math.hypot(
                                        nx_px - float(p0[k, 0, 0]),
                                        ny_px - float(p0[k, 0, 1]),
                                    )
                                    if step_px <= fw * 0.22:
                                        tup = (nx_px / float(fw), ny_px / float(fh), fb_err, step_px)
                                        if side == "left":
                                            pred_l = tup
                                        else:
                                            pred_r = tup
                except Exception:
                    pass

        # 1A) Direct Image-Evidence Optical Un-Swap (Left <-> Right wrist cross-assignment)
        if (
            pred_l is not None and pred_r is not None
            and cur_l is not None and cur_r is not None
            and pred_l[2] <= self.MAX_FB_ERR_SWAP_PX
            and pred_r[2] <= self.MAX_FB_ERR_SWAP_PX
        ):
            sep_pred = math.hypot(pred_l[0] - pred_r[0], pred_l[1] - pred_r[1])
            sep_cur = math.hypot(cur_l[0] - cur_r[0], cur_l[1] - cur_r[1])
            if sep_pred >= 0.08 and sep_cur >= 0.08:
                straight_err = (
                    math.hypot(cur_l[0] - pred_l[0], cur_l[1] - pred_l[1])
                    + math.hypot(cur_r[0] - pred_r[0], cur_r[1] - pred_r[1])
                )
                swapped_err = (
                    math.hypot(cur_l[0] - pred_r[0], cur_l[1] - pred_r[1])
                    + math.hypot(cur_r[0] - pred_l[0], cur_r[1] - pred_l[1])
                )
                swap_ratio_lim = 0.55
                # If Left & Right wrists have distinct accessories/sleeves, reinforce borderline optical un-swap
                if appearance is not None and getattr(appearance, "lr_distinct_ready", False):
                    lr_sc = appearance.score_lr_match(frame_bgr, cur_l[0], cur_l[1], cur_r[0], cur_r[1])
                    if lr_sc is not None and lr_sc[1] < lr_sc[0] - 0.18:
                        swap_ratio_lim = 0.72
                # Arms that already fit their own shoulders clearly better than exchanged ones: the tracked points are on
                # the wrong side (labels corrected after a crossing), and un-swapping would hold the error for good
                fits_shoulders = (
                    math.dist(out[9][:3], out[4][:3]) + math.dist(out[5][:3], out[8][:3])
                    > math.dist(out[5][:3], out[4][:3]) + math.dist(out[9][:3], out[8][:3]) + 0.10
                )
                if straight_err >= 0.10 and swapped_err < straight_err * swap_ratio_lim and not fits_shoulders:
                    out[5], out[9] = out[9], out[5]
                    out[6], out[10] = out[10], out[6]
                    out[7], out[11] = out[11], out[7]
                    cur_l, cur_r = cur_r, cur_l
                    self.last_optical_unswapped = True

        # 1B) Low-Confidence / Motion-Blur / Shirt-Slip Optical XY Assist (strict FB error <= 2.2 px)
        # Estimate meters-per-normalized-unit from current shoulder width in Kinect space vs norm_lm
        m_per_norm_x = 1.80
        m_per_norm_y = 1.35
        if len(norm_lm) > 12:
            sh_l_n, sh_r_n = norm_lm[11], norm_lm[12]
            dn_x = abs(float(sh_r_n.x) - float(sh_l_n.x))
            dk_x = abs(out[8][0] - out[4][0])
            if dn_x >= 0.08 and 0.18 <= dk_x <= 0.65:
                m_per_norm_x = max(0.8, min(3.8, dk_x / dn_x))
                m_per_norm_y = m_per_norm_x * (fh / float(max(1, fw)))

        assisted: List[str] = []
        for side, wi, hi, cur_w, pred_w in (
            ("left", 6, 7, cur_l, pred_l),
            ("right", 10, 11, cur_r, pred_r),
        ):
            if cur_w is None:
                continue
            w_conf = min(cur_w[2], out[wi][3])
            is_slipped = side in shirt_slipped
            if is_slipped:
                w_conf = min(w_conf, 0.32)

            used_pyrlk = False
            pred_step_px = pred_w[3] if (pred_w is not None and len(pred_w) >= 4) else 0.0
            eff_assist_thresh = (
                self.FAST_BLUR_ASSIST_THRESH
                if pred_step_px >= self.FAST_BLUR_MIN_STEP_PX
                else self.LOW_CONF_ASSIST_THRESH
            )
            if pred_w is not None and pred_w[2] <= self.MAX_FB_ERR_ASSIST_PX and w_conf < eff_assist_thresh:
                # Delta in image-normalized space -> Kinect X (inverted from raw un-mirrored X) and Y (inverted)
                dnx = pred_w[0] - cur_w[0]
                dny = pred_w[1] - cur_w[1]
                dx_m = -dnx * m_per_norm_x
                dy_m = -dny * m_per_norm_y
                d_mag = math.hypot(dx_m, dy_m)
                if d_mag >= 0.008:
                    if d_mag > self.MAX_ASSIST_STEP_M:
                        sc = self.MAX_ASSIST_STEP_M / d_mag
                        dx_m *= sc
                        dy_m *= sc
                    blend = min(0.75, max(0.15, (eff_assist_thresh - w_conf) / eff_assist_thresh))
                    sx = dx_m * blend
                    sy = dy_m * blend
                    wj = out[wi]
                    hj = out[hi]
                    out[wi] = (wj[0] + sx, wj[1] + sy, wj[2], max(wj[3], 0.42))
                    # Propagate coherent wrist displacement to hand tip (full propagation when hand is also blurred)
                    h_scale = 1.12 if hj[3] < self.FAST_BLUR_ASSIST_THRESH else 1.0
                    out[hi] = (hj[0] + sx * h_scale, hj[1] + sy * h_scale, hj[2], max(hj[3], 0.40))
                    assisted.append(side)
                    used_pyrlk = True
                    new_nx = cur_w[0] + dnx * blend
                    new_ny = cur_w[1] + dny * blend
                    if side == "left":
                        cur_l = (new_nx, new_ny, cur_w[2])
                    else:
                        cur_r = (new_nx, new_ny, cur_w[2])

            # Fallback when wrist slipped onto shirt pixels and PyrLK had no valid track:
            # gently nudge toward the nearest local hand-colored centroid (+-18px, max 8cm step).
            if (not used_pyrlk) and is_slipped and appearance is not None:
                c_hand = appearance.find_local_hand_centroid(frame_bgr, cur_w[0], cur_w[1], radius_px=18)
                if c_hand is not None:
                    dnx = c_hand[0] - cur_w[0]
                    dny = c_hand[1] - cur_w[1]
                    dx_m = -dnx * m_per_norm_x
                    dy_m = -dny * m_per_norm_y
                    d_mag = math.hypot(dx_m, dy_m)
                    if 0.010 <= d_mag <= 0.22:
                        if d_mag > 0.08:
                            sc = 0.08 / d_mag
                            dx_m *= sc
                            dy_m *= sc
                        blend = 0.42
                        wj = out[wi]
                        hj = out[hi]
                        out[wi] = (wj[0] + dx_m * blend, wj[1] + dy_m * blend, wj[2], max(wj[3], 0.40))
                        out[hi] = (hj[0] + dx_m * blend, hj[1] + dy_m * blend, hj[2], max(hj[3], 0.38))
                        assisted.append(side)

        self.last_assisted_sides = tuple(assisted)
        self._prev_gray = gray
        self._prev_luma_snap = None
        self._flow_w = fw
        self._flow_h = fh
        self._prev_pts_norm = (
            (cur_l[0], cur_l[1]) if cur_l is not None else None,
            (cur_r[0], cur_r[1]) if cur_r is not None else None,
        )
        return out


class ArmTwoBoneIKSolver:
    """
    Analytical 3D 2-Bone Arm Inverse Kinematics Solver with Continuous Pole Vector (`< 0.08 ms/frame`).
    Reconstructs broken, collapsed, or backward-folded elbows along the exact Law-of-Cosines triangle
    using `SessionBodyCache` learned bone lengths (`upper_arm`, `forearm`) while leaving Wrist & Hand
    coordinates 100% untouched. Healthy elbows are never modified.
    """

    HEALTHY_ELBOW_CONF = 0.62
    ANOMALY_ELBOW_CONF = 0.58
    BONE_ERR_TRIGGER = 0.16
    POLE_FLIP_DOT_TRIGGER = 0.25  # ~75 deg 1-frame elbow-plane flip

    def __init__(self) -> None:
        self._prev_pole: Dict[str, Tuple[float, float, float]] = {}
        self._pole_flip_streak: Dict[str, int] = {}
        self.last_solved_sides: Tuple[str, ...] = ()

    def reset(self) -> None:
        self._prev_pole.clear()
        self._pole_flip_streak.clear()
        self.last_solved_sides = ()

    @staticmethod
    def _unit3(x: float, y: float, z: float) -> Optional[Tuple[float, float, float]]:
        n = math.sqrt(x * x + y * y + z * z)
        if n < 1e-5:
            return None
        inv = 1.0 / n
        return (x * inv, y * inv, z * inv)

    @classmethod
    def _orth_pole(
        cls,
        vx: float, vy: float, vz: float,
        ux: float, uy: float, uz: float,
    ) -> Optional[Tuple[float, float, float]]:
        """Projects vector `v` orthogonal to unit vector `u` and normalizes."""
        dot_vu = vx * ux + vy * uy + vz * uz
        return cls._unit3(vx - dot_vu * ux, vy - dot_vu * uy, vz - dot_vu * uz)

    def solve(
        self,
        kinect_joints: List[Tuple[float, float, float, float]],
        body_cache: Any,
    ) -> List[Tuple[float, float, float, float]]:
        """
        Inspects Left (4->5->6) and Right (8->9->10) arm triangles and applies analytical
        2-bone IK ONLY when an elbow is degraded, bone-violating, or flipped across its plane.
        """
        self.last_solved_sides = ()
        if not kinect_joints or len(kinect_joints) < 12 or body_cache is None:
            return kinect_joints

        l1 = body_cache.get_bone_length("upper_arm")
        l2 = body_cache.get_bone_length("forearm")
        if l1 is None or l2 is None or l1 < 0.15 or l2 < 0.15:
            return kinect_joints

        out = list(kinect_joints)
        solved: List[str] = []

        for side, si, ei, wi in (("left", 4, 5, 6), ("right", 8, 9, 10)):
            sh = out[si]
            el = out[ei]
            wr = out[wi]
            if sh[3] < 0.35 or wr[3] < 0.30:
                continue

            dx, dy, dz = wr[0] - sh[0], wr[1] - sh[1], wr[2] - sh[2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < 0.05:
                continue
            u = self._unit3(dx, dy, dz)
            if u is None:
                continue
            ux, uy, uz = u

            e1x, e1y, e1z = el[0] - sh[0], el[1] - sh[1], el[2] - sh[2]
            e2x, e2y, e2z = wr[0] - el[0], wr[1] - el[1], wr[2] - el[2]
            len1 = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
            len2 = math.sqrt(e2x * e2x + e2y * e2y + e2z * e2z)

            err1 = abs(len1 - l1) / l1
            err2 = abs(len2 - l2) / l2
            max_bone_err = max(err1, err2)
            ext_ratio = d / (l1 + l2)

            pole_obs = self._orth_pole(e1x, e1y, e1z, ux, uy, uz)
            prev_pole = self._prev_pole.get(side)
            pole_dot = (
                (pole_obs[0] * prev_pole[0] + pole_obs[1] * prev_pole[1] + pole_obs[2] * prev_pole[2])
                if (pole_obs is not None and prev_pole is not None)
                else 1.0
            )

            # Healthy frame: update continuous pole vector memory and leave elbow untouched!
            # IMPORTANT: Never treat a high-confidence elbow (el[3] >= 0.65) rotating in a circle
            # or flexing upward as a pole flip, and use a 2-frame flip streak so intentional fast
            # circular arm sweeps (`circle`) or flexes (`mugala`) can NEVER deadlock `prev_pole`!
            is_low_conf = el[3] < self.ANOMALY_ELBOW_CONF
            is_bone_broken = max_bone_err > self.BONE_ERR_TRIGGER
            raw_pole_flipped = (
                prev_pole is not None
                and pole_obs is not None
                and ext_ratio < 0.92
                and pole_dot < self.POLE_FLIP_DOT_TRIGGER
                and el[3] < 0.65
            )
            if raw_pole_flipped:
                streak = self._pole_flip_streak.get(side, 0) + 1
                self._pole_flip_streak[side] = streak
                # Only treat as a 1-2 frame glitch; on 3rd consecutive frame accept the new intentional plane
                is_pole_flipped = (streak <= 2)
                if not is_pole_flipped and pole_obs is not None:
                    self._prev_pole[side] = pole_obs
                    self._pole_flip_streak[side] = 0
            else:
                self._pole_flip_streak[side] = 0
                is_pole_flipped = False

            if not (is_low_conf or is_bone_broken or is_pole_flipped):
                if el[3] >= self.HEALTHY_ELBOW_CONF and pole_obs is not None and 0.18 <= ext_ratio <= 0.94:
                    if prev_pole is None:
                        self._prev_pole[side] = pole_obs
                    else:
                        # Responsive continuous pole tracking (0.55 new / 0.45 prev) for circular sweeps & fast flexes
                        blended = self._unit3(
                            prev_pole[0] * 0.45 + pole_obs[0] * 0.55,
                            prev_pole[1] * 0.45 + pole_obs[1] * 0.55,
                            prev_pole[2] * 0.45 + pole_obs[2] * 0.55,
                        )
                        if blended is not None:
                            self._prev_pole[side] = blended
                continue

            # Anomaly detected -> solve analytical 2-bone IK anchored to Shoulder(S) and Wrist(W)
            # Pick reliable pole vector: prefer prev_pole when flipped or low-conf, fallback to natural outward-down
            if prev_pole is not None:
                if pole_obs is not None and not is_pole_flipped and el[3] >= 0.45:
                    raw_px = prev_pole[0] * 0.65 + pole_obs[0] * 0.35
                    raw_py = prev_pole[1] * 0.65 + pole_obs[1] * 0.35
                    raw_pz = prev_pole[2] * 0.65 + pole_obs[2] * 0.35
                else:
                    raw_px, raw_py, raw_pz = prev_pole
            elif pole_obs is not None:
                raw_px, raw_py, raw_pz = pole_obs
            else:
                # Natural resting anatomical elbow direction: slightly outward, down, and behind
                lat = -0.6 if side == "left" else 0.6
                raw_px, raw_py, raw_pz = (lat, -0.75, 0.25)

            n_vec = self._orth_pole(raw_px, raw_py, raw_pz, ux, uy, uz)
            if n_vec is None:
                lat = -0.6 if side == "left" else 0.6
                n_vec = self._orth_pole(lat, -0.75, 0.25, ux, uy, uz)
                if n_vec is None:
                    continue

            d_min = max(0.08, abs(l1 - l2) + 0.02)
            d_max = (l1 + l2) * 0.992
            d_eff = max(d_min, min(d_max, d))

            # Law of cosines: projection `a` along S->W and perpendicular height `h` along `n_vec`
            a = (l1 * l1 - l2 * l2 + d_eff * d_eff) / (2.0 * d_eff)
            h_sq = max(0.0, l1 * l1 - a * a)
            h = math.sqrt(h_sq)

            ik_x = sh[0] + a * ux + h * n_vec[0]
            ik_y = sh[1] + a * uy + h * n_vec[1]
            ik_z = sh[2] + a * uz + h * n_vec[2]

            # Severity-proportional blend (C1-smooth, stronger on severe flips/collapses)
            severity = 0.0
            if is_pole_flipped:
                severity = max(severity, 0.85)
            if is_bone_broken:
                severity = max(severity, min(0.85, 0.45 + (max_bone_err - self.BONE_ERR_TRIGGER) * 1.6))
            if is_low_conf:
                severity = max(severity, min(0.80, 0.45 + (self.ANOMALY_ELBOW_CONF - el[3]) * 0.9))
            blend = max(0.45, min(0.85, severity))

            new_ex = el[0] + (ik_x - el[0]) * blend
            new_ey = el[1] + (ik_y - el[1]) * blend
            new_ez = el[2] + (ik_z - el[2]) * blend
            out[ei] = (new_ex, new_ey, new_ez, el[3])
            solved.append(side)

        self.last_solved_sides = tuple(solved)
        return out


__all__ = ["WristOpticalFlowTracker", "ArmTwoBoneIKSolver"]
