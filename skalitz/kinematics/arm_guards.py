"""
Skalitz Tracking Engine — Arm Occlusion, Entanglement & Kinematic Spike Guards.

Extracted mixin for `AdaptiveSmoother` containing the local torso/shoulder frame,
360-degree spin continuity tracker, arm entanglement guard, rear-arm occlusion
anchor, depth-layer crossover separation, and unconfirmed kinematic spike suppressor.
"""
from __future__ import annotations

import math

from skalitz.kinematics.landmarks import SPINE_SHOULDER, lerp


class _AdaptiveSmootherArmGuardsMixin:
    """Kinematic guard methods mixed into `AdaptiveSmoother`."""

    @staticmethod
    def _vec3_norm(v):
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if n < 1e-6:
            return None
        inv = 1.0 / n
        return (v[0] * inv, v[1] * inv, v[2] * inv)

    @staticmethod
    def _vec3_dot(a, b) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    @staticmethod
    def _vec3_cross(a, b):
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    def _update_torso_frame(self, joints, dt_sec: float) -> None:
        """
        Maintains a smooth right-handed orthonormal torso/shoulder frame `(u_right, u_up, u_back)`:
          - `u_up`: SpineBase(0) -> SpineShoulder(20)
          - `u_right`: ShoulderLeft(4) -> ShoulderRight(8) orthogonalized against `u_up`
          - `u_back`: `u_right x u_up` (+Z = behind the dancer when facing the camera)
        """
        if len(joints) <= SPINE_SHOULDER:
            return
        hip_c, sh_c, sh_l, sh_r = joints[0], joints[SPINE_SHOULDER], joints[4], joints[8]   # 20 = SpineShoulder
        raw_up = self._vec3_norm((sh_c[0] - hip_c[0], sh_c[1] - hip_c[1], sh_c[2] - hip_c[2]))
        if raw_up is None or math.sqrt(
            (sh_c[0] - hip_c[0]) ** 2 + (sh_c[1] - hip_c[1]) ** 2 + (sh_c[2] - hip_c[2]) ** 2
        ) < 0.15:
            raw_up = (0.0, 1.0, 0.0)

        sh_dx, sh_dy, sh_dz = sh_r[0] - sh_l[0], sh_r[1] - sh_l[1], sh_r[2] - sh_l[2]
        sh_3d = math.sqrt(sh_dx * sh_dx + sh_dy * sh_dy + sh_dz * sh_dz)
        raw_right = None
        if sh_3d >= 0.16 and min(sh_l[3], sh_r[3]) >= 0.45:
            d_ru = self._vec3_dot((sh_dx, sh_dy, sh_dz), raw_up)
            proj = (sh_dx - d_ru * raw_up[0], sh_dy - d_ru * raw_up[1], sh_dz - d_ru * raw_up[2])
            if math.sqrt(proj[0] ** 2 + proj[1] ** 2 + proj[2] ** 2) >= 0.10:
                raw_right = self._vec3_norm(proj)

        if raw_right is None:
            if self._torso_frame_ready:
                return
            raw_right = (1.0, 0.0, 0.0)

        if not self._torso_frame_ready:
            u_up = raw_up
            d_ru = self._vec3_dot(raw_right, u_up)
            u_right = self._vec3_norm(
                (raw_right[0] - d_ru * u_up[0], raw_right[1] - d_ru * u_up[1], raw_right[2] - d_ru * u_up[2])
            ) or (1.0, 0.0, 0.0)
            u_back = self._vec3_norm(self._vec3_cross(u_right, u_up)) or (0.0, 0.0, 1.0)
            self._torso_u_right = u_right
            self._torso_u_up = u_up
            self._torso_u_back = u_back
            self._torso_frame_ready = True
            return

        a_tf = self._dt_adjusted_alpha(0.50, dt_sec)
        blended_up = (
            self._torso_u_up[0] + a_tf * (raw_up[0] - self._torso_u_up[0]),
            self._torso_u_up[1] + a_tf * (raw_up[1] - self._torso_u_up[1]),
            self._torso_u_up[2] + a_tf * (raw_up[2] - self._torso_u_up[2]),
        )
        u_up = self._vec3_norm(blended_up) or self._torso_u_up
        blended_right = (
            self._torso_u_right[0] + a_tf * (raw_right[0] - self._torso_u_right[0]),
            self._torso_u_right[1] + a_tf * (raw_right[1] - self._torso_u_right[1]),
            self._torso_u_right[2] + a_tf * (raw_right[2] - self._torso_u_right[2]),
        )
        d_ru = self._vec3_dot(blended_right, u_up)
        u_right = self._vec3_norm(
            (blended_right[0] - d_ru * u_up[0], blended_right[1] - d_ru * u_up[1], blended_right[2] - d_ru * u_up[2])
        ) or self._torso_u_right
        u_back = self._vec3_norm(self._vec3_cross(u_right, u_up)) or self._torso_u_back
        self._torso_u_right = u_right
        self._torso_u_up = u_up
        self._torso_u_back = u_back

    def _world_to_torso(self, vec):
        return (
            self._vec3_dot(vec, self._torso_u_right),
            self._vec3_dot(vec, self._torso_u_up),
            self._vec3_dot(vec, self._torso_u_back),
        )

    def _torso_to_world(self, local):
        lr, lu, lb = local
        ur, uu, ub = self._torso_u_right, self._torso_u_up, self._torso_u_back
        return (
            lr * ur[0] + lu * uu[0] + lb * ub[0],
            lr * ur[1] + lu * uu[1] + lb * ub[1],
            lr * ur[2] + lu * uu[2] + lb * ub[2],
        )

    def _enforce_3d_spin_continuity(self, joints, dt_sec: float):
        """
        3D Spin Continuity Solver (Cirurgia #3):
        Detects sudden ~180-degree MediaPipe Left<->Right shoulder/arm flips during 360-degree
        spins or side-profile transitions and un-flips upper-body pairs (4<->8, 5<->9, 6<->10, 7<->11)
        to preserve continuous unwrapped yaw phase without teleporting arms across the torso.
        """
        if len(joints) < 12:
            return joints
        sh_l, sh_r = joints[4], joints[8]
        sh_dx = sh_r[0] - sh_l[0]
        sh_dy = sh_r[1] - sh_l[1]
        sh_dz = sh_r[2] - sh_l[2]
        sh_3d = math.sqrt(sh_dx * sh_dx + sh_dy * sh_dy + sh_dz * sh_dz)
        if sh_3d < 0.14 or min(sh_l[3], sh_r[3]) < 0.30:
            return joints

        prev_yaw = getattr(self, "_prev_shoulder_yaw", None)
        if prev_yaw is None:
            return joints

        yaw_obs = math.atan2(sh_dz, sh_dx)
        omega = float(getattr(self, "_yaw_vel_rps", 0.0))
        pred_yaw = prev_yaw + omega * min(0.08, max(0.004, dt_sec))

        def _wrap_pi(a: float) -> float:
            while a > math.pi:
                a -= 2.0 * math.pi
            while a < -math.pi:
                a += 2.0 * math.pi
            return a

        err_direct = abs(_wrap_pi(yaw_obs - pred_yaw))
        err_flipped = abs(_wrap_pi((yaw_obs + math.pi) - pred_yaw))
        flip_streak = int(getattr(self, "_spin_flip_streak", 0))

        # A sudden ~180-deg jump where the flipped yaw matches predicted phase much better
        # (and hasn't persisted stably for >= 8 frames outside a spin) is a MediaPipe L<->R flip!
        if err_direct > 1.85 and err_flipped + 0.55 < err_direct and flip_streak < 8:
            self._spin_flip_streak = flip_streak + 1
            self._last_spin_unflipped = True
            fixed = list(joints)
            for l_idx, r_idx in ((4, 8), (5, 9), (6, 10), (7, 11)):
                fixed[l_idx], fixed[r_idx] = fixed[r_idx], fixed[l_idx]
            # The network may flip the whole body or the shoulders alone: the legs follow only if the hip line turned too
            prev = self.prev_joints
            if prev is not None and len(prev) >= 20 and len(fixed) >= 20:
                now = [fixed[16][k] - fixed[12][k] for k in range(3)]
                was = [prev[16][k] - prev[12][k] for k in range(3)]
                if min(math.hypot(*now), math.hypot(*was)) >= 0.08 and sum(a * b for a, b in zip(now, was, strict=True)) < 0.0:
                    for l_idx in range(12, 16):
                        fixed[l_idx], fixed[l_idx + 4] = fixed[l_idx + 4], fixed[l_idx]
            return fixed

        self._spin_flip_streak = 0
        self._last_spin_unflipped = False
        return joints

    def _update_spin_state(self, joints, dt_sec: float) -> tuple[bool, bool]:
        """
        Tracks unwrapped shoulder yaw angular velocity to detect 360-degree spins & side profiles.
        Returns `(is_side_profile, spin_active)` in < 0.02 ms/frame.
        """
        is_side_profile = False
        if len(joints) >= 9:
            sh_l, sh_r = joints[4], joints[8]
            sh_dx = sh_r[0] - sh_l[0]
            sh_dy = sh_r[1] - sh_l[1]
            sh_dz = sh_r[2] - sh_l[2]
            sh_3d = math.sqrt(sh_dx * sh_dx + sh_dy * sh_dy + sh_dz * sh_dz)
            if sh_3d >= 0.18 and abs(sh_dx) < 0.15:
                is_side_profile = True
            if sh_3d >= 0.16 and min(sh_l[3], sh_r[3]) >= 0.35:
                yaw = math.atan2(sh_dz, sh_dx)
                if self._prev_shoulder_yaw is not None:
                    dyaw = yaw - self._prev_shoulder_yaw
                    # Wrap delta to [-pi, pi]
                    while dyaw > math.pi:
                        dyaw -= 2.0 * math.pi
                    while dyaw < -math.pi:
                        dyaw += 2.0 * math.pi
                    raw_omega = dyaw / max(1e-4, dt_sec)
                    # Reject single-frame 180-deg MediaPipe shoulder flip spikes from poisoning omega
                    if abs(dyaw) < 1.85:
                        a_w = self._cutoff_alpha(3.0, dt_sec)
                        self._yaw_vel_rps = self._yaw_vel_rps + a_w * (raw_omega - self._yaw_vel_rps)
                        self._unwrapped_yaw = float(getattr(self, "_unwrapped_yaw", yaw)) + dyaw
                else:
                    self._unwrapped_yaw = yaw
                self._prev_shoulder_yaw = yaw
            else:
                self._yaw_vel_rps *= 0.85

        if abs(self._yaw_vel_rps) >= self.SPIN_YAW_VEL_RPS or (is_side_profile and abs(self._yaw_vel_rps) >= 1.2):
            self._spin_hold_sec = self.SPIN_HOLD_MAX_S
        else:
            self._spin_hold_sec = max(0.0, self._spin_hold_sec - dt_sec)

        spin_active = (self._spin_hold_sec > 0.0) or is_side_profile
        self._last_spin_active = spin_active
        return is_side_profile, spin_active

    def _guard_arm_entanglement(self, joints, spin_active: bool = False):
        """
        Prevents MediaPipe Left/Right arm entanglement when one arm goes behind the back
        while the other arm moves actively in front of the torso (frontal or 3/4 view):
          1. Un-swaps sudden Left<->Right arm cross-assignments (even close to torso).
          2. 3D + XY Double-Overlap Guard: catches hidden arms collapsed onto the visible
             arm in camera XY even when MediaPipe fabricates 20-30cm Z separation or fooled
             0.85+ confidence (never triggers on claps/X-cross where elbows stay 35-55cm apart).
          3. Parallel-Forearm Fusion Guard: catches forearms stuck parallel in the same
             direction (`dot > 0.68`) with close wrists (`< 16cm XY`) and elbows (`< 28cm XY`).
          4. Gradual Low-Conf Theft Guard: catches slow multi-frame drift of an occluded back
             arm onto the visible front arm without requiring a single-frame teleport jump.
          5. Clean-Anchor Memory & 2-Frame Hysteresis Unlock: remembers the last genuinely
             separated arm pose per side and requires 2 clean separated frames to unlock so
             the occluded arm never flickers between behind-the-back and the front arm.
        """
        self._last_tick_swapped = False
        self._just_unlocked_arm = None
        prev = self.prev_joints
        if prev is None or len(joints) < 12 or len(prev) < 12:
            return joints

        def _d3(a, b):
            return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

        def _dxy(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        def _forearm_dot(el_l, wr_l, el_r, wr_r):
            lx, ly = wr_l[0] - el_l[0], wr_l[1] - el_l[1]
            rx, ry = wr_r[0] - el_r[0], wr_r[1] - el_r[1]
            ll = math.hypot(lx, ly)
            rl = math.hypot(rx, ry)
            if ll < 0.04 or rl < 0.04:
                return 0.0
            return (lx * rx + ly * ry) / (ll * rl)

        out = list(joints)

        # 1) Sudden Left<->Right cross-assignment un-swap (catches close-to-torso & 360-spin back-turn swaps)
        straight_cost = _d3(out[5], prev[5]) + _d3(out[6], prev[6]) + _d3(out[9], prev[9]) + _d3(out[10], prev[10])
        swapped_cost = _d3(out[5], prev[9]) + _d3(out[6], prev[10]) + _d3(out[9], prev[5]) + _d3(out[10], prev[6])
        swap_min_straight = 0.30 if spin_active else 0.38
        swap_ratio = 0.60 if spin_active else 0.48
        # If the raw arms already fit their own shoulders clearly better than the swapped ones, it is
        # `prev` that is wrong (e.g. acquired with flipped labels): un-swapping would lock the error in.
        raw_fits_shoulders = (
            _d3(out[9], out[4]) + _d3(out[5], out[8]) > _d3(out[5], out[4]) + _d3(out[9], out[8]) + 0.10
        )
        if (
            straight_cost > swap_min_straight
            and swapped_cost < straight_cost * swap_ratio
            and not raw_fits_shoulders
        ):
            out[5], out[9] = out[9], out[5]
            out[6], out[10] = out[10], out[6]
            out[7], out[11] = out[11], out[7]
            self._last_tick_swapped = True

        # 2) Compute 3D, camera-plane XY separations, forearm parallelism, and confidences
        wr_sep = _d3(out[6], out[10])
        el_sep = _d3(out[5], out[9])
        wr_sep_xy = _dxy(out[6], out[10])
        el_sep_xy = _dxy(out[5], out[9])
        f_dot = _forearm_dot(out[5], out[6], out[9], out[10])
        conf_l = min(out[5][3], out[6][3])
        conf_r = min(out[9][3], out[10][3])

        # Continuously cache clean separated arm offsets in local torso/shoulder frame (high-conf only)
        if self._entangled_arm is None and el_sep_xy >= 0.24 and wr_sep_xy >= 0.20:
            for side, sh_i, ids, c_val in (("left", 4, (5, 6, 7), conf_l), ("right", 8, (9, 10, 11), conf_r)):
                if c_val >= 0.70:
                    sh_p = out[sh_i]
                    self._last_clean_arm_offsets[side] = tuple(
                        self._world_to_torso((out[j_id][0] - sh_p[0], out[j_id][1] - sh_p[1], out[j_id][2] - sh_p[2]))
                        for j_id in ids
                    )

        def _apply_anchor(side: str, blend: float = 1.0):
            sh_i = 4 if side == "left" else 8
            ids = (5, 6, 7) if side == "left" else (9, 10, 11)
            sh = out[sh_i]
            for j_id, off in zip(ids, self._entangled_anchor, strict=False):
                dx, dy, dz = self._torso_to_world(off)
                anc = (sh[0] + dx, sh[1] + dy, sh[2] + dz, 0.28)
                if blend >= 0.99:
                    out[j_id] = anc
                else:
                    bl = lerp(out[j_id], anc, blend)
                    out[j_id] = (bl[0], bl[1], bl[2], max(out[j_id][3], 0.28))

        def _make_anchor(side: str):
            sh_i = 4 if side == "left" else 8
            ids = (5, 6, 7) if side == "left" else (9, 10, 11)
            psh = prev[sh_i]
            # Prefer prev arm pose ONLY if prev arms were cleanly separated in BOTH 3D and camera XY
            if (
                _d3(prev[5], prev[9]) >= 0.22
                and _d3(prev[6], prev[10]) >= 0.18
                and _dxy(prev[5], prev[9]) >= 0.22
                and _dxy(prev[6], prev[10]) >= 0.20
            ):
                return tuple(
                    self._world_to_torso((prev[j_id][0] - psh[0], prev[j_id][1] - psh[1], prev[j_id][2] - psh[2]))
                    for j_id in ids
                )
            # Fall back to last cached clean separated pose for this arm (handles gradual drift!)
            cached = self._last_clean_arm_offsets.get(side)
            if cached is not None:
                return cached
            sx = -1.0 if side == "left" else 1.0
            return (
                (sx * 0.08, -0.26, 0.10),   # Elbow behind/beside own shoulder (local torso frame)
                (sx * 0.02, -0.40, 0.16),   # Wrist behind lower back
                (-sx * 0.03, -0.44, 0.18),  # Hand behind lower back
            )

        def _pick_impostor_side() -> str:
            """Identifies which arm is the occluded impostor glued onto the visible front arm."""
            sh_l, sh_r = out[4], out[8]
            # Shoulder ownership (both 3D and XY): impostor is farther from own shoulder & closer to opposite
            own_l = (_d3(out[5], sh_l) - _d3(out[5], sh_r)) + 0.6 * (_dxy(out[5], sh_l) - _dxy(out[5], sh_r))
            own_r = (_d3(out[9], sh_r) - _d3(out[9], sh_l)) + 0.6 * (_dxy(out[9], sh_r) - _dxy(out[9], sh_l))
            # Confidence asymmetry + sudden jump from previous own position
            jump_l = _d3(out[6], prev[6])
            jump_r = _d3(out[10], prev[10])
            # Behind-torso Z cue: larger Z = farther behind camera/torso
            z_back_l = max(0.0, out[5][2] - out[9][2])
            z_back_r = max(0.0, out[9][2] - out[5][2])
            imp_l = own_l + 0.35 * (conf_r - conf_l) + 0.25 * (jump_l - jump_r) + 0.20 * z_back_l
            imp_r = own_r + 0.35 * (conf_l - conf_r) + 0.25 * (jump_r - jump_l) + 0.20 * z_back_r
            return "left" if imp_l >= imp_r else "right"

        sh_l, sh_r = out[4], out[8]
        torso_z_ref = out[0][2] if len(out) > 0 else 2.0
        # Frontal cross-body guard: when BOTH elbows (>6cm) and BOTH wrists (>8cm) are clearly in front
        # of the torso with solid confidence (>=0.55) — e.g. Thumbs cross-body digging/swimming
        # (`thumbs_swim_l`/`r`) — neither arm is occluded behind the back, so cross-midline elbow
        # reach is legitimate and must NEVER freeze the visible front arm.
        both_arms_frontal = (
            out[5][2] < torso_z_ref - 0.06
            and out[9][2] < torso_z_ref - 0.06
            and out[6][2] < torso_z_ref - 0.08
            and out[10][2] < torso_z_ref - 0.08
            and min(conf_l, conf_r) >= 0.55
        )
        # True cross-body elbow theft: an elbow moved closer to the OPPOSITE shoulder than its own shoulder
        if both_arms_frontal:
            el_l_stolen = False
            el_r_stolen = False
        else:
            el_l_stolen = (_d3(out[5], sh_r) < _d3(out[5], sh_l) - 0.04) or (_dxy(out[5], sh_r) < _dxy(out[5], sh_l) - 0.04)
            el_r_stolen = (_d3(out[9], sh_l) < _d3(out[9], sh_r) - 0.04) or (_dxy(out[9], sh_l) < _dxy(out[9], sh_r) - 0.04)
        either_elbow_stolen = el_l_stolen or el_r_stolen
        either_low_conf = min(conf_l, conf_r) < 0.70

        if self._entangled_arm is not None and self._entangled_anchor is not None:
            # Hysteresis unlock: stay anchored until arms cleanly separate in both XY and 3D
            # for 2 consecutive frames so occluded back arms never flicker onto the front arm.
            weak_conf = conf_l if self._entangled_arm == "left" else conf_r
            double_still_collapsed = (el_sep < 0.16 and wr_sep < 0.16) or (el_sep_xy < 0.14 and wr_sep_xy < 0.14)
            parallel_still_fused = (
                wr_sep_xy < 0.14
                and el_sep_xy < 0.18
                and f_dot > 0.70
                and (weak_conf < 0.72 or either_elbow_stolen)
            )
            low_conf_still_glued = (wr_sep < 0.16 or el_sep < 0.16 or wr_sep_xy < 0.14 or el_sep_xy < 0.14) and weak_conf < 0.70
            if (double_still_collapsed or parallel_still_fused or low_conf_still_glued) and not both_arms_frontal:
                self._entangle_unlock_streak = 0
                _apply_anchor(self._entangled_arm)
                return out
            self._entangle_unlock_streak += 1
            if self._entangle_unlock_streak < 2:
                # C1-smooth 50% halfway release on 1st clean frame to prevent 7 m/s unlock teleports
                _apply_anchor(self._entangled_arm, blend=0.50)
                return out
            self._just_unlocked_arm = self._entangled_arm
            self._entangled_arm = None
            self._entangled_anchor = None
            self._entangled_px_anchor = None
            self._entangle_unlock_streak = 0

        # Trigger A: Geometric Double-Overlap in 3D OR camera XY
        # Catches occluded back arms glued onto the visible front arm (even with fooled 0.85+ conf),
        # while NEVER freezing legitimate frontal two-hand chest poses (e.g. Thumbs chorus/open/swim,
        # where elbows are clearly in front of the torso with solid confidence).
        weak_side = None
        if both_arms_frontal:
            if el_sep < 0.09 and wr_sep < 0.09:
                weak_side = _pick_impostor_side()
        elif either_low_conf:
            if (el_sep < 0.20 and wr_sep < 0.18) or (el_sep_xy < 0.16 and wr_sep_xy < 0.16):
                weak_side = _pick_impostor_side()
        else:
            if (
                ((el_sep < 0.14 and wr_sep < 0.14) or (el_sep_xy < 0.12 and wr_sep_xy < 0.12))
                and (either_elbow_stolen or (el_sep < 0.09 and wr_sep < 0.09))
            ):
                weak_side = _pick_impostor_side()

        # Trigger B: Parallel-Forearm Fusion (occluded or stolen arm glued parallel onto visible arm)
        # Requires at least one occlusion/theft cue (low conf, elbow stolen across midline, or behind-torso
        # Z-split where one elbow is behind torso >= 14cm behind the front elbow) so legitimate visible
        # frontal parallel center-to-side sweeps (e.g. Thumbs pull / across / swim) are NEVER frozen.
        behind_torso_z_split = (
            abs(out[5][2] - out[9][2]) >= 0.14
            and max(out[5][2], out[9][2]) > torso_z_ref + 0.04
        )
        if (
            weak_side is None
            and not both_arms_frontal
            and wr_sep_xy < 0.15
            and el_sep_xy < 0.25
            and f_dot > 0.65
            and (either_low_conf or either_elbow_stolen or behind_torso_z_split)
        ):
            weak_side = _pick_impostor_side()

        if weak_side is None and not both_arms_frontal:
            # Trigger C: Low-conf wrist/elbow theft (both 1-frame snap AND gradual multi-frame drift)
            not_symmetric_clap = (el_sep_xy < 0.28 or f_dot > 0.35)
            close_hit = (wr_sep < 0.14 or el_sep < 0.14 or wr_sep_xy < 0.14 or el_sep_xy < 0.14)
            if close_hit and not_symmetric_clap:
                disp_l = _d3(out[6], prev[6])
                disp_r = _d3(out[10], prev[10])
                left_stole = (
                    (conf_l < 0.58 and (conf_r - conf_l) >= 0.14)
                    or (conf_l < 0.65 and disp_l > 0.20 and disp_r < 0.14)
                )
                right_stole = (
                    (conf_r < 0.58 and (conf_l - conf_r) >= 0.14)
                    or (conf_r < 0.65 and disp_r > 0.20 and disp_l < 0.14)
                )
                if left_stole and not right_stole:
                    weak_side = "left"
                elif right_stole and not left_stole:
                    weak_side = "right"

        if weak_side is not None:
            self._entangled_arm = weak_side
            self._entangled_anchor = _make_anchor(weak_side)
            self._entangle_unlock_streak = 0
            _apply_anchor(weak_side)
            return out

        return out

    def _guard_rear_arm_occlusion(self, joints, dt_sec: float):
        """
        Standalone Shoulder-Frame Occlusion Anchor for heavy rear-arm occlusions (e.g., arm held or
        swinging behind the lower back without colliding with the opposite arm):
          - Continuously caches each visible arm's (elbow, wrist, hand) pose & filtered velocity
            in the local orthonormal torso/shoulder frame `(u_right, u_up, u_back)`.
          - Activates ONLY on genuinely occluded arms (`wr_conf < 0.38 & el_conf < 0.52`, OR
            `wr_conf < 0.45` behind the torso silhouette), leaving all visible moves (`wr_conf >= 0.48`)
            100% untouched.
          - Applies short damped entry inertia (~120 ms) with rigid bone-length preservation, torso
            volume exclusion, confidence-proportional C1 blend, and 2-frame clean hysteresis unlock.
        """
        self._just_unlocked_occ_sides = set()
        if len(joints) <= SPINE_SHOULDER:
            return joints

        out = list(joints)
        sh_c = out[SPINE_SHOULDER]
        inv_dt = 1.0 / max(1e-4, dt_sec)

        def _v3_len(v) -> float:
            return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

        def _v3_sub(a, b):
            return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

        def _v3_add(a, b):
            return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

        def _clamp_speed(v, max_mps: float):
            s = _v3_len(v)
            if s > max_mps and s > 1e-6:
                sc = max_mps / s
                return (v[0] * sc, v[1] * sc, v[2] * sc)
            return v

        def _reproject_chain(el_l, wr_l, hd_l, lens):
            l_up, l_fo, l_ha = lens
            e_dir = self._vec3_norm(el_l)
            if e_dir is not None and l_up >= 0.10:
                el_l = (e_dir[0] * l_up, e_dir[1] * l_up, e_dir[2] * l_up)
            f_dir = self._vec3_norm(_v3_sub(wr_l, el_l))
            if f_dir is not None and l_fo >= 0.10:
                wr_l = (el_l[0] + f_dir[0] * l_fo, el_l[1] + f_dir[1] * l_fo, el_l[2] + f_dir[2] * l_fo)
            h_dir = self._vec3_norm(_v3_sub(hd_l, wr_l))
            if h_dir is not None and l_ha >= 0.04:
                hd_l = (wr_l[0] + h_dir[0] * l_ha, wr_l[1] + h_dir[1] * l_ha, wr_l[2] + h_dir[2] * l_ha)
            return (el_l, wr_l, hd_l)

        for side, sh_i, el_i, wr_i, hd_i in (("left", 4, 5, 6, 7), ("right", 8, 9, 10, 11)):
            if self._entangled_arm == side:
                self._rear_occ_anchor.pop(side, None)
                self._rear_occ_vel_local.pop(side, None)
                self._rear_occ_bone_lens.pop(side, None)
                self._rear_occ_age.pop(side, None)
                self._rear_occ_unlock_streak.pop(side, None)
                continue

            sh, el, wr, _hd = out[sh_i], out[el_i], out[wr_i], out[hd_i]
            el_conf, wr_conf = el[3], wr[3]
            cur_loc = tuple(
                self._world_to_torso((out[j][0] - sh[0], out[j][1] - sh[1], out[j][2] - sh[2]))
                for j in (el_i, wr_i, hd_i)
            )

            if side not in self._rear_occ_anchor:
                # Cache clean local pose & filtered entry velocity while arm is clearly visible
                if wr_conf >= 0.65 and el_conf >= 0.60 and sh[3] >= 0.45:
                    prev_clean = self._last_clean_arm_local.get(side)
                    if prev_clean is not None:
                        prev_v = self._last_clean_arm_vel_local.get(side, ((0.0, 0.0, 0.0),) * 3)
                        new_v = []
                        for k in range(3):
                            raw_v = (
                                (cur_loc[k][0] - prev_clean[k][0]) * inv_dt,
                                (cur_loc[k][1] - prev_clean[k][1]) * inv_dt,
                                (cur_loc[k][2] - prev_clean[k][2]) * inv_dt,
                            )
                            raw_v = _clamp_speed(raw_v, 1.20)
                            new_v.append((
                                prev_v[k][0] * 0.55 + raw_v[0] * 0.45,
                                prev_v[k][1] * 0.55 + raw_v[1] * 0.45,
                                prev_v[k][2] * 0.55 + raw_v[2] * 0.45,
                            ))
                        self._last_clean_arm_vel_local[side] = tuple(new_v)
                    self._last_clean_arm_local[side] = cur_loc
                    continue

                if sh[3] < 0.45 or wr_conf >= 0.48:
                    continue

                wr_spine_loc = self._world_to_torso((wr[0] - sh_c[0], wr[1] - sh_c[1], wr[2] - sh_c[2]))
                prev_clean = self._last_clean_arm_local.get(side)
                prev_lb = prev_clean[1][2] if prev_clean is not None else 0.0

                severe_drop = (wr_conf < 0.38 and el_conf < 0.52)
                behind_torso_drop = (
                    wr_conf < 0.45
                    and (wr_spine_loc[2] > 0.03 or prev_lb > 0.04)
                    and abs(wr_spine_loc[0]) < 0.18
                )
                if not (severe_drop or behind_torso_drop):
                    continue

                if prev_clean is not None:
                    entry_loc = prev_clean
                else:
                    sx = -1.0 if side == "left" else 1.0
                    entry_loc = (
                        (sx * 0.08, -0.26, 0.10),
                        (sx * 0.02, -0.40, 0.16),
                        (-sx * 0.03, -0.44, 0.18),
                    )
                l_up = _v3_len(entry_loc[0])
                l_fo = _v3_len(_v3_sub(entry_loc[1], entry_loc[0]))
                l_ha = _v3_len(_v3_sub(entry_loc[2], entry_loc[1]))
                self._rear_occ_anchor[side] = entry_loc
                self._rear_occ_bone_lens[side] = (l_up, l_fo, l_ha)
                self._rear_occ_vel_local[side] = self._last_clean_arm_vel_local.get(
                    side, ((0.0, 0.0, 0.0),) * 3
                )
                self._rear_occ_age[side] = 0.0
                self._rear_occ_unlock_streak[side] = 0

            # Active rear occlusion: check 2-frame clean hysteresis unlock
            if wr_conf >= 0.55 and el_conf >= 0.50:
                streak = self._rear_occ_unlock_streak.get(side, 0) + 1
                self._rear_occ_unlock_streak[side] = streak
                if streak >= 2:
                    self._rear_occ_anchor.pop(side, None)
                    self._rear_occ_vel_local.pop(side, None)
                    self._rear_occ_bone_lens.pop(side, None)
                    self._rear_occ_age.pop(side, None)
                    self._rear_occ_unlock_streak.pop(side, None)
                    self._just_unlocked_occ_sides.add(side)
                    self._last_clean_arm_local[side] = cur_loc
                    continue
            else:
                self._rear_occ_unlock_streak[side] = 0

            age = self._rear_occ_age.get(side, 0.0) + dt_sec
            self._rear_occ_age[side] = age
            el_l, wr_l, hd_l = self._rear_occ_anchor[side]
            vel_l = self._rear_occ_vel_local.get(side, ((0.0, 0.0, 0.0),) * 3)
            lens = self._rear_occ_bone_lens.get(side, (0.28, 0.25, 0.09))

            # Short damped entry inertia (~120 ms) with strict bone-length preservation
            if age <= 0.18:
                el_l = _v3_add(el_l, (vel_l[0][0] * dt_sec, vel_l[0][1] * dt_sec, vel_l[0][2] * dt_sec))
                wr_l = _v3_add(wr_l, (vel_l[1][0] * dt_sec, vel_l[1][1] * dt_sec, vel_l[1][2] * dt_sec))
                hd_l = _v3_add(hd_l, (vel_l[2][0] * dt_sec, vel_l[2][1] * dt_sec, vel_l[2][2] * dt_sec))
                decay = math.exp(-dt_sec / 0.075)
                self._rear_occ_vel_local[side] = tuple(
                    (v[0] * decay, v[1] * decay, v[2] * decay) for v in vel_l
                )
                el_l, wr_l, hd_l = _reproject_chain(el_l, wr_l, hd_l, lens)

            # Torso volume exclusion: prevent occluded wrist/hand from clipping forward through chest
            sh_from_spine = self._world_to_torso((sh[0] - sh_c[0], sh[1] - sh_c[1], sh[2] - sh_c[2]))
            wr_spine_r = sh_from_spine[0] + wr_l[0]
            if abs(wr_spine_r) < 0.15 and wr_l[2] < 0.08:
                push_b = 0.08 - wr_l[2]
                wr_l = (wr_l[0], wr_l[1], wr_l[2] + push_b)
                hd_l = (hd_l[0], hd_l[1], hd_l[2] + push_b)
                el_l, wr_l, hd_l = _reproject_chain(el_l, wr_l, hd_l, lens)

            self._rear_occ_anchor[side] = (el_l, wr_l, hd_l)

            # Confidence-proportional C1 blend (relaxes gently after 1.8 s so arm never locks forever).
            # On the 1st clean frame (unlock_streak == 1), blend 50% toward the newly visible arm for a
            # C1-smooth transition before full release on the 2nd consecutive clean frame.
            blend_cap = 0.90 if age <= 1.8 else max(0.45, 0.90 - (age - 1.8) * 0.20)
            if self._rear_occ_unlock_streak.get(side, 0) == 1:
                blend = min(blend_cap, 0.50)
            else:
                blend = min(blend_cap, max(0.0, ((0.55 - wr_conf) / 0.30) * 0.90))
            if blend > 0.01:
                for j_id, loc_j in ((el_i, el_l), (wr_i, wr_l), (hd_i, hd_l)):
                    dx, dy, dz = self._torso_to_world(loc_j)
                    anc = (sh[0] + dx, sh[1] + dy, sh[2] + dz, max(out[j_id][3], 0.32))
                    raw_j = out[j_id]
                    bl = lerp(raw_j, anc, blend)
                    out[j_id] = (bl[0], bl[1], bl[2], max(raw_j[3], 0.32))

        return out

    def _guard_cross_arm_trajectory(self, joints, dt_sec: float):
        """
        Cross-Arm Trajectory Continuity Resolver (< 0.02 ms/frame):
        Prevents silent Left<->Right wrist bounces during fast X-crossovers in front of the
        chest, where pure static position (`prev[6]` vs `prev[10]`) becomes ambiguous because
        both wrists occupy nearly the same XY point. Tracks pre-crossing entry velocities when
        separated (`>= 18 cm`) and requires converging trajectories to pass through rather than
        reversing both wrists simultaneously at the crossing apex.
        """
        self._last_cross_unswapped = False
        self._last_cross_elbows_swapped = False
        prev = self.prev_joints
        if prev is None or len(joints) < 12 or len(prev) < 12:
            return joints
        if self._entangled_arm is not None or self._rear_occ_anchor:
            self._cross_window_s = 0.0
            return joints

        dt_eff = max(0.004, min(0.10, float(dt_sec)))
        inv_dt = 1.0 / dt_eff
        out = list(joints)

        pl_x, pl_y = prev[6][0], prev[6][1]
        pr_x, pr_y = prev[10][0], prev[10][1]
        cl_x, cl_y = out[6][0], out[6][1]
        cr_x, cr_y = out[10][0], out[10][1]

        wr_sep_xy = math.hypot(cl_x - cr_x, cl_y - cr_y)
        el_sep_xy = math.hypot(out[5][0] - out[9][0], out[5][1] - out[9][1])

        vl_ema = getattr(self, "_cross_vel_l", (0.0, 0.0))
        vr_ema = getattr(self, "_cross_vel_r", (0.0, 0.0))
        win_s = float(getattr(self, "_cross_window_s", 0.0))

        # 1. Track clean pre-crossing wrist velocities when wrists are clearly separated
        if win_s <= 0.0 and wr_sep_xy >= 0.18:
            raw_vl = ((cl_x - pl_x) * inv_dt, (cl_y - pl_y) * inv_dt)
            raw_vr = ((cr_x - pr_x) * inv_dt, (cr_y - pr_y) * inv_dt)
            a_v = self._cutoff_alpha(5.0, dt_eff)
            self._cross_vel_l = (vl_ema[0] + a_v * (raw_vl[0] - vl_ema[0]), vl_ema[1] + a_v * (raw_vl[1] - vl_ema[1]))
            self._cross_vel_r = (vr_ema[0] + a_v * (raw_vr[0] - vr_ema[0]), vr_ema[1] + a_v * (raw_vr[1] - vr_ema[1]))
            return out

        # 2. Enter X-crossing window only when wrists converge rapidly with elbows still apart
        if win_s <= 0.0 and wr_sep_xy < 0.16 and el_sep_xy >= 0.20:
            dvx = vl_ema[0] - vr_ema[0]
            dvy = vl_ema[1] - vr_ema[1]
            rel_speed = math.hypot(dvx, dvy)
            # Converging check: relative velocity points from prev_l toward prev_r
            rx, ry = pr_x - pl_x, pr_y - pl_y
            converging = (dvx * rx + dvy * ry) > 0.01
            if rel_speed >= 0.35 and converging:
                self._cross_window_s = 0.22
                self._cross_entry_v_l = vl_ema
                self._cross_entry_v_r = vr_ema
                win_s = 0.22

        if win_s <= 0.0:
            return out

        # 3. Active X-crossing continuity check: predict ballistic pass-through vs observed wrists
        self._cross_window_s = max(0.0, win_s - dt_eff)
        evl = getattr(self, "_cross_entry_v_l", (0.0, 0.0))
        evr = getattr(self, "_cross_entry_v_r", (0.0, 0.0))

        pred_lx, pred_ly = pl_x + evl[0] * dt_eff, pl_y + evl[1] * dt_eff
        pred_rx, pred_ry = pr_x + evr[0] * dt_eff, pr_y + evr[1] * dt_eff

        err_straight = math.hypot(cl_x - pred_lx, cl_y - pred_ly) + math.hypot(cr_x - pred_rx, cr_y - pred_ry)
        err_swapped = math.hypot(cl_x - pred_rx, cl_y - pred_ry) + math.hypot(cr_x - pred_lx, cr_y - pred_ly)

        step_lx, step_ly = cl_x - pl_x, cl_y - pl_y
        step_rx, step_ry = cr_x - pr_x, cr_y - pr_y
        both_bounced = (
            (step_lx * evl[0] + step_ly * evl[1]) < -0.004
            and (step_rx * evr[0] + step_ry * evr[1]) < -0.004
        )

        if (
            err_swapped < err_straight * 0.68
            and (err_straight - err_swapped) >= 0.035
            and (both_bounced or err_swapped < err_straight * 0.55)
        ):
            out[6], out[10] = out[10], out[6]
            out[7], out[11] = out[11], out[7]
            # Swap elbows too only if swapped elbows match previous elbows more closely
            el_straight = math.hypot(out[5][0] - prev[5][0], out[5][1] - prev[5][1]) + math.hypot(out[9][0] - prev[9][0], out[9][1] - prev[9][1])
            el_swapped = math.hypot(out[5][0] - prev[9][0], out[5][1] - prev[9][1]) + math.hypot(out[9][0] - prev[5][0], out[9][1] - prev[5][1])
            if el_swapped < el_straight * 0.75:
                out[5], out[9] = out[9], out[5]
                self._last_cross_elbows_swapped = True
            self._last_cross_unswapped = True

        if wr_sep_xy >= 0.22:
            self._cross_window_s = 0.0
        return out

    def _guard_arm_crossover_layers(self, joints, dt_sec: float):
        """
        Soft Depth-Layer Z Separation for frontal arm overlaps (< 0.02 ms/frame):
        When two wrists overlap tightly in camera XY (`< 12 cm`) in front of the torso,
        NEVER hijack or tangent-coast XY (which overshoots circular moves like `thumbs_swim`
        and breaks fast claps / hands-together poses). Instead, preserve ONLY a gentle Z-layer
        separation (`>= 6 cm`) when the two arms had distinct pre-overlap depth layers so
        MediaPipe does not collapse both wrists onto the exact same Z plane.
        """
        prev = self.prev_joints
        if prev is None or len(joints) < 12 or len(prev) < 12:
            return joints
        if self._entangled_arm is not None or self._rear_occ_anchor:
            self._layer_back_side = None
            return joints

        out = list(joints)
        torso_z_ref = out[0][2]
        wr_sep_xy = math.hypot(out[6][0] - out[10][0], out[6][1] - out[10][1])

        if wr_sep_xy >= 0.12:
            self._layer_back_side = None
            self._layer_age = 0.0
            return out

        # Only act when both wrists are clearly in front of the torso
        if out[6][2] >= torso_z_ref - 0.04 or out[10][2] >= torso_z_ref - 0.04:
            self._layer_back_side = None
            return out

        # Require pre-overlap Z-layer distinction (>= 5 cm) so symmetric claps at equal Z stay untouched
        prev_dz = prev[6][2] - prev[10][2]
        if self._layer_back_side is None:
            if abs(prev_dz) < 0.05:
                return out
            self._layer_back_side = "left" if prev_dz > 0.0 else "right"
            self._layer_age = 0.0

        self._layer_age += dt_sec
        if self._layer_age > 0.25:
            self._layer_back_side = None
            return out

        back_side = self._layer_back_side
        b_wr, b_hd = (6, 7) if back_side == "left" else (10, 11)
        f_wr = 10 if back_side == "left" else 6

        # Gentle Z-only separation: keep Back Layer wrist >= 6 cm behind Front Layer wrist (max 5cm nudge/tick).
        # Keep conf >= 0.42 (TRACKED) so Durango's `rejecting inferred joints` filter never drops live X-crosses.
        min_back_z = min(torso_z_ref + 0.02, out[f_wr][2] + 0.06)
        cur_bz = out[b_wr][2]
        nudge_z = min(0.05, (min_back_z - cur_bz) * 0.65) if cur_bz < min_back_z else 0.0
        out[b_wr] = (out[b_wr][0], out[b_wr][1], cur_bz + nudge_z, max(0.42, min(out[b_wr][3], 0.65)))
        out[b_hd] = (out[b_hd][0], out[b_hd][1], out[b_hd][2] + nudge_z, max(0.42, min(out[b_hd][3], 0.65)))

        return out

    def _suppress_unconfirmed_kinematic_spikes(self, joints, dt_sec):
        """Keep one-frame landmark teleports out of the velocity/filter state (with separate Z-flip guard)."""
        self._kinematic_spike_joints = set()
        self._kinematic_spike_z_joints = set()
        prev_probe = self._spike_probe_vel
        self._spike_probe_vel = {}
        if not self.prev_raw_joints or len(self.prev_raw_joints) != len(joints):
            return joints

        prev_vel = self.prev_raw_vel or [(0.0, 0.0, 0.0)] * len(joints)
        unlocked_ids = set()
        if self._just_unlocked_arm == "left" or "left" in self._just_unlocked_occ_sides:
            unlocked_ids.update((5, 6, 7))
        if self._just_unlocked_arm == "right" or "right" in self._just_unlocked_occ_sides:
            unlocked_ids.update((9, 10, 11))
        guarded = list(joints)
        for i, curr in enumerate(joints):
            # Whole-body translations are handled by the existing torso/calibrator
            # path.  Energy spikes are produced by a limb changing independently.
            if i not in self.OCCLUDABLE_LIMB_JOINTS or i in unlocked_ids:
                continue
            prev = self.prev_raw_joints[i]
            dx, dy, dz = curr[0] - prev[0], curr[1] - prev[1], curr[2] - prev[2]
            displacement = math.sqrt(dx * dx + dy * dy + dz * dz)
            speed = displacement / max(1e-6, dt_sec)
            if speed <= 1e-6:
                continue

            pv = prev_vel[i] if i < len(prev_vel) else (0.0, 0.0, 0.0)
            prev_speed = math.sqrt(pv[0] * pv[0] + pv[1] * pv[1] + pv[2] * pv[2])
            if prev_speed <= 0.85 and i in prev_probe:
                # Recall the clamped velocity vector from a 1st-frame spike so a genuinely
                # coherent 2nd-frame punch/kick can confirm and unlock CONFIRMED_LIMB_SPEED_MPS.
                pv = prev_probe[i]
                prev_speed = math.sqrt(pv[0] * pv[0] + pv[1] * pv[1] + pv[2] * pv[2])

            coherent = False
            if prev_speed > 0.85:
                dot = (dx * pv[0] + dy * pv[1] + dz * pv[2]) / (displacement * prev_speed)
                coherent = dot > 0.55

            limit = self.CONFIRMED_LIMB_SPEED_MPS if coherent else self.UNCONFIRMED_LIMB_SPEED_MPS
            z_coherent = (abs(pv[2]) > 0.85 and (dz * pv[2]) > 0.0)
            limit_z = self.CONFIRMED_LIMB_Z_MPS if (coherent or z_coherent) else self.UNCONFIRMED_LIMB_Z_MPS
            speed_xy = math.hypot(dx, dy) / max(1e-6, dt_sec)
            speed_z = abs(dz) / max(1e-6, dt_sec)
            # Bidirectional Soft/Medium-Move Z Confirmation Gate:
            # When XY hand motion is soft/moderate (< 1.35 m/s), unconfirmed 1-frame monocular Z snaps
            # (both forward -Z and backward +Z, e.g. hand near head/hair/hips in Maneater) would otherwise
            # inject 9..16.7 cm depth jumps and BoneLengthChanges. Cap 1st-frame Z velocity AND absolute
            # single-tick step (<= 5.5 cm even when dt rises) while preserving 2nd-frame confirmed jabs.
            soft_z_step_cap = None
            if i in (5, 6, 7, 9, 10, 11) and speed_xy < 1.35 and not z_coherent:
                if speed_xy < 0.35:
                    light_z_cap = 1.05
                elif speed_xy < 0.85:
                    light_z_cap = 1.35
                else:
                    light_z_cap = 1.55
                limit_z = min(limit_z, light_z_cap)
                soft_z_step_cap = 0.055

            # Stationary-XY monocular Z-flip brake: a limb held nearly still in XY (< 0.50 m/s)
            # cannot physically flip backward PAST the shoulder/torso plane (+Z depth-sign inversion),
            # while genuine frontal jabs & pull-backs in front of the chest stay 100% full-energy.
            if speed_xy < 0.50 and dz > 0.0 and i in (5, 6, 7, 9, 10, 11):
                sh_ref_z = joints[4][2] if i in (5, 6, 7) else joints[8][2]
                if curr[2] > sh_ref_z + 0.03 or (prev[2] < sh_ref_z - 0.15 and curr[2] > prev[2] + 0.14):
                    limit_z = min(limit_z, 1.65)
            elif i in (5, 6, 7, 9, 10, 11) and len(joints) >= 9:
                # Horizontal cross-chest Z-belly guard: during fast lateral X-crosses in front
                # of the torso (dominant horizontal sweep), monocular Z often balloons +/-10-12 cm
                # in 1 frame; cap spurious cross-chest Z bursts without touching frontal jabs.
                vx_abs = abs(dx) / max(1e-6, dt_sec)
                vy_abs = abs(dy) / max(1e-6, dt_sec)
                sh_ref_z = joints[4][2] if i in (5, 6, 7) else joints[8][2]
                if vx_abs >= 1.60 and vx_abs > 1.35 * vy_abs and speed_z > 1.85:
                    sh_l_x, sh_r_x = joints[4][0], joints[8][0]
                    x_lo = min(sh_l_x, sh_r_x) - 0.25
                    x_hi = max(sh_l_x, sh_r_x) + 0.25
                    if x_lo <= curr[0] <= x_hi and curr[2] < sh_ref_z - 0.04:
                        limit_z = min(limit_z, 1.85)
                elif dy > 0.0 and vy_abs >= 1.50 and vy_abs > 1.35 * vx_abs and dz < 0.0 and speed_z > 1.65:
                    # Vertical upward-throw Z-balloon guard (e.g. floor-pickup to overhead Gold Moves):
                    # stops monocular Z from pushing raised hands -45..-50 cm forward while rising.
                    if curr[2] < sh_ref_z - 0.28:
                        limit_z = min(limit_z, 1.65)

            clamped_dx, clamped_dy, clamped_dz = dx, dy, dz
            clamped_z = False
            clamped_xy = False
            if speed_z > limit_z and abs(dz) > 1e-6:
                clamped_dz = math.copysign(limit_z * dt_sec, dz)
                clamped_z = True
            if soft_z_step_cap is not None and abs(clamped_dz) > soft_z_step_cap:
                clamped_dz = math.copysign(soft_z_step_cap, clamped_dz)
                clamped_z = True

            eff_disp = math.sqrt(clamped_dx * clamped_dx + clamped_dy * clamped_dy + clamped_dz * clamped_dz)
            eff_speed = eff_disp / max(1e-6, dt_sec)
            if eff_speed > limit and eff_disp > 1e-6:
                scale = (limit * dt_sec) / eff_disp
                clamped_dx *= scale
                clamped_dy *= scale
                clamped_dz *= scale
                clamped_xy = True

            if clamped_xy or clamped_z:
                if clamped_xy:
                    self._kinematic_spike_joints.add(i)
                if clamped_z:
                    self._kinematic_spike_z_joints.add(i)
                inv_dt_safe = 1.0 / max(1e-6, dt_sec)
                self._spike_probe_vel[i] = (
                    clamped_dx * inv_dt_safe,
                    clamped_dy * inv_dt_safe,
                    clamped_dz * inv_dt_safe,
                )
                guarded[i] = (
                    prev[0] + clamped_dx,
                    prev[1] + clamped_dy,
                    prev[2] + clamped_dz,
                    min(curr[3], 0.55) if clamped_xy else curr[3],
                )
        return guarded


__all__ = ["_AdaptiveSmootherArmGuardsMixin"]
