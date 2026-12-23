"""
Skalitz Tracking Engine — PS4 Camera Stereo Vision Module.
Implements epipolar rectification, fast sparse landmark 3D triangulation (<0.3ms),
and lazy dense depth map generation (StereoSGBM at 160x100 / 320x200)
for the PlayStation 4 Camera (dual OmniVision OV9713 sensors + OV580 ISP bridge).
"""
import math
import time
import threading
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

# =============================================================================
# 1. PS4 Camera Optical & Geometric Constants (CUH-ZEY1 & CUH-ZEY2)
# =============================================================================
# Calibrated 2026-12-20 on CUH-ZEY2 (1280x800 @ 60 FPS) across 3 measured distances
# (1.10 m, 1.59 m, 2.29 m) against a 200x275 mm textured target (< 2% error, d0 ~ 0):
#   f = 815.0 px (HFOV ~ 76.3 deg), effective B = 80.4 mm -> f * B = 65.53 px*m
PS4_STEREO_BASELINE_M = 0.0804  # 80.4 mm effective calibrated baseline

# Calibrated sensor characteristics for OmniVision OV9713 (1/4" color CMOS)
NOMINAL_FOCAL_AT_1280 = 815.0
NOMINAL_REF_W = 1280
NOMINAL_REF_H = 800

# Stereo Engine Modes
STEREO_MODE_DISABLED = "disabled"
STEREO_MODE_SPARSE_METRIC = "sparse_metric"
STEREO_MODE_FULL_DEPTH = "full_depth"

STEREO_MODES = (
    STEREO_MODE_DISABLED,
    STEREO_MODE_SPARSE_METRIC,
    STEREO_MODE_FULL_DEPTH,
)


def geometric_stereo_eye(eye_label: str, orientation: int = 0) -> Optional[str]:
    """
    Maps the PS4 Camera eye name to its place in the stereo pair, the meaning the stereo code uses ("left" = the
    camera whose image shows the scene shifted right). The PS4 Camera names its eyes from the point of view of
    the person facing it, so its "right" eye is the left camera of the pair. Turning the camera upside down
    swaps them again, and at 90/270 degrees the lenses are stacked vertically, so there is no usable pair (None).
    """
    rot = int(orientation or 0) % 360
    if rot in (90, 270):
        return None
    is_left = str(eye_label or "right").strip().lower() != "left"
    if rot == 180:
        is_left = not is_left
    return "left" if is_left else "right"


def _patch_std(patch: np.ndarray) -> float:
    """Population standard deviation of a small patch (same value as `patch.std()`, ~50x faster on 13x13)."""
    return float(cv2.meanStdDev(patch)[1][0, 0])


class StereoCalibrator:
    """
    Manages camera intrinsic/extrinsic parameters and computes epipolar
    rectification look-up tables via cv2.stereoRectify & cv2.initUndistortRectifyMap.
    Provides sub-millisecond cv2.remap rectification for Left and Right frames.
    """

    def __init__(
        self,
        baseline_m: float = PS4_STEREO_BASELINE_M,
        custom_calibration: Optional[dict] = None,
    ):
        self.baseline_m = float(baseline_m)
        self.custom_calib = custom_calibration
        self.is_identity = (custom_calibration is None)

        self.current_w = 0
        self.current_h = 0
        self._map_l_x = None
        self._map_l_y = None
        self._map_r_x = None
        self._map_r_y = None
        self.fx = NOMINAL_FOCAL_AT_1280
        self.fy = NOMINAL_FOCAL_AT_1280
        self.cx = NOMINAL_REF_W / 2.0
        self.cy = NOMINAL_REF_H / 2.0
        self._Q = None

    @property
    def map_l_x(self):
        if self._map_l_x is None and self.current_w > 0 and self.current_h > 0:
            self._ensure_remap_maps(self.current_w, self.current_h)
        return self._map_l_x

    @property
    def map_l_y(self):
        if self._map_l_y is None and self.current_w > 0 and self.current_h > 0:
            self._ensure_remap_maps(self.current_w, self.current_h)
        return self._map_l_y

    @property
    def map_r_x(self):
        if self._map_r_x is None and self.current_w > 0 and self.current_h > 0:
            self._ensure_remap_maps(self.current_w, self.current_h)
        return self._map_r_x

    @property
    def map_r_y(self):
        if self._map_r_y is None and self.current_w > 0 and self.current_h > 0:
            self._ensure_remap_maps(self.current_w, self.current_h)
        return self._map_r_y

    @property
    def Q(self):
        if self._Q is None and self.current_w > 0 and self.current_h > 0:
            self._ensure_remap_maps(self.current_w, self.current_h)
        return self._Q

    def update_resolution(self, width: int, height: int) -> None:
        """
        Recomputes intrinsics (and rectification maps when custom calibration is active)
        when frame dimensions change. On factory identity geometry, remap LUTs (~16 MB)
        are materialized lazily only if explicitly requested.
        """
        if width == self.current_w and height == self.current_h and (self.is_identity or self._map_l_x is not None):
            return

        w, h = int(width), int(height)
        self.current_w = w
        self.current_h = h

        scale_x = w / float(NOMINAL_REF_W)
        scale_y = h / float(NOMINAL_REF_H)
        self.fx = NOMINAL_FOCAL_AT_1280 * scale_x
        self.fy = NOMINAL_FOCAL_AT_1280 * scale_y
        self.cx = w / 2.0
        self.cy = h / 2.0

        if self.custom_calib:
            self.is_identity = False
            k1 = np.array(self.custom_calib["K1"], dtype=np.float64)
            d1 = np.array(self.custom_calib["D1"], dtype=np.float64)
            k2 = np.array(self.custom_calib["K2"], dtype=np.float64)
            d2 = np.array(self.custom_calib["D2"], dtype=np.float64)
            r = np.array(self.custom_calib["R"], dtype=np.float64)
            t = np.array(self.custom_calib["T"], dtype=np.float64).reshape(3, 1)
        else:
            self.is_identity = True
            self._Q = None
            self._map_l_x = self._map_l_y = None
            self._map_r_x = self._map_r_y = None
            return

        r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
            k1, d1, k2, d2, (w, h), r, t,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
            newImageSize=(w, h)
        )
        self._Q = q

        self._map_l_x, self._map_l_y = cv2.initUndistortRectifyMap(
            k1, d1, r1, p1, (w, h), cv2.CV_32FC1
        )
        self._map_r_x, self._map_r_y = cv2.initUndistortRectifyMap(
            k2, d2, r2, p2, (w, h), cv2.CV_32FC1
        )

    def _ensure_remap_maps(self, w: int, h: int) -> None:
        if self._map_l_x is not None and self._map_r_x is not None:
            return
        k = np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        d = np.zeros(5, dtype=np.float64)
        r = np.eye(3, dtype=np.float64)
        t = np.array([-self.baseline_m, 0.0, 0.0], dtype=np.float64).reshape(3, 1)
        r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
            k, d, k, d, (w, h), r, t,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
            newImageSize=(w, h),
        )
        self._Q = q
        self._map_l_x, self._map_l_y = cv2.initUndistortRectifyMap(k, d, r1, p1, (w, h), cv2.CV_32FC1)
        self._map_r_x, self._map_r_y = cv2.initUndistortRectifyMap(k, d, r2, p2, (w, h), cv2.CV_32FC1)

    def rectify(
        self, left_frame: np.ndarray, right_frame: np.ndarray, force_remap: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Applies precomputed epipolar rectification maps.
        When running on factory geometry without custom distortion matrices (is_identity=True),
        returns input frames directly with zero-copy/identity (<0.001 ms).
        When custom calibration is active or force_remap=True, applies cv2.remap.
        """
        h, w = right_frame.shape[:2]
        self.update_resolution(w, h)
        if self.is_identity and not force_remap:
            return left_frame, right_frame
        self._ensure_remap_maps(w, h)

        from skalitz.engine.gpu_accelerator import get_gpu_accelerator
        gpu_acc = get_gpu_accelerator()
        rect_left = gpu_acc.remap_stereo(left_frame, self._map_l_x, self._map_l_y, cache_key="stereo_left", interpolation=cv2.INTER_LINEAR)
        rect_right = gpu_acc.remap_stereo(right_frame, self._map_r_x, self._map_r_y, cache_key="stereo_right", interpolation=cv2.INTER_LINEAR)
        return rect_left, rect_right


class StereoDepthEngine:
    """
    High-performance Stereo Vision Processing Engine.
    Provides:
      1. Sub-Pixel PyrLK + 2D Epipolar Band Joint Triangulation (<0.5 ms):
         Extracts sub-pixel metric (X, Y, Z) in meters for MediaPipe joints with automatic
         vertical lens misalignment compensation (Dynamic Epipolar Auto-Calibration).
      2. Legacy Dense Disparity helpers (preserved for API compatibility).
    """

    # A joint matched in the last NARROW_PRIOR_MAX_AGE_S is first searched only within
    # +-NARROW_SEARCH_HALF_PX of its predicted disparity; a peak below NARROW_ACCEPT_NCC or on the
    # narrow band's edge sends it to the whole band as before.
    NARROW_PRIOR_MAX_AGE_S = 0.12
    NARROW_SEARCH_HALF_PX = 16
    NARROW_ACCEPT_NCC = 0.60

    def __init__(
        self,
        baseline_m: float = PS4_STEREO_BASELINE_M,
        custom_calibration: Optional[dict] = None,
    ):
        self.calibrator = StereoCalibrator(baseline_m=baseline_m, custom_calibration=custom_calibration)
        self.baseline_m = float(baseline_m)
        # Dynamic epipolar vertical offset (vL - vR in pixels) auto-calibrated at runtime
        self.vertical_offset_px = 0.0

        # Lazy-initialized StereoSGBM matchers (zero init/RAM cost on webcams and Phone Camera)
        self._sgbm = None
        self._sgbm_fast = None

        # Morphological kernels for depth mask cleanup
        self._morph_kernel = np.ones((5, 5), np.uint8)
        self._morph_kernel_3x3 = np.ones((3, 3), np.uint8)
        self._lk_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03)
        self.narrow_hits = 0
        self.narrow_misses = 0
        # Cadenced confirmed-background depth mask cache (10 Hz async worker -> < 0.1 ms on 60 FPS main loop)
        self._bg_mask_cache: Optional[np.ndarray] = None
        self._bg_depth_cache: Optional[np.ndarray] = None
        self._bg_depth_gen: int = 0
        self._bg_depth_align_right: Optional[bool] = None
        self._bg_derived_masks: Dict[Tuple[int, int, int, int, bool], np.ndarray] = {}
        self._bg_mask_tick: int = 0
        self._bg_last_frame_token: Optional[int] = None
        self._bg_mask_ref_z: Optional[float] = None
        self._bg_lock = threading.Lock()
        self._bg_event = threading.Event()
        self._bg_done_event = threading.Event()
        self._bg_done_event.set()
        self._bg_stop = threading.Event()
        self._bg_pending_job: Optional[tuple] = None
        self._bg_worker_thread: Optional[threading.Thread] = None
        self._bg_worker_completed: int = 0
        self._sgbm_lock = threading.Lock()
        self._depth_ema: Optional[np.ndarray] = None
        self._supports_slot_index = True
        self._supports_skip_non_arm_lk = True
        # Clean un-occluded arm patch memory keyed by (slot_index, joint_id) for 2P-safe arm rescue
        self._arm_patch_cache: Dict[Any, Tuple[np.ndarray, float]] = {}
        # Velocity-guided disparity prior cache keyed by (slot_index, joint_id): (disp_px, vel_disp_px_s, ts)
        self._disp_prior_cache: Dict[Any, Tuple[float, float, float]] = {}

    def _get_sgbm(self):
        if self._sgbm is None:
            self._sgbm = cv2.StereoSGBM_create(
                minDisparity=0,
                numDisparities=48,
                blockSize=5,
                P1=8 * 1 * 5 * 5,
                P2=32 * 1 * 5 * 5,
                disp12MaxDiff=1,
                uniquenessRatio=10,
                speckleWindowSize=50,
                speckleRange=2,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
            )
        return self._sgbm

    def _get_sgbm_fast(self):
        if self._sgbm_fast is None:
            self._sgbm_fast = cv2.StereoSGBM_create(
                minDisparity=0,
                numDisparities=32,
                blockSize=5,
                P1=8 * 1 * 5 * 5,
                P2=32 * 1 * 5 * 5,
                disp12MaxDiff=1,
                uniquenessRatio=10,
                speckleWindowSize=25,
                speckleRange=2,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
            )
        return self._sgbm_fast

    @staticmethod
    def _sgbm_full_width(matcher, num_disparities: int, mono_l: np.ndarray, mono_r: np.ndarray) -> np.ndarray:
        """
        Runs SGBM on a black border as wide as the disparity range, so the left edge of the frame gets depth too.
        Without it the first `num_disparities` columns (15-20% of the frame) never have a value.
        """
        n = int(num_disparities)
        pad_l = cv2.copyMakeBorder(mono_l, 0, 0, n, 0, cv2.BORDER_CONSTANT, value=0)
        pad_r = cv2.copyMakeBorder(mono_r, 0, 0, n, 0, cv2.BORDER_CONSTANT, value=0)
        return matcher.compute(pad_l, pad_r)[:, n:]

    def reset_calibration(self) -> None:
        """Resets the learned vertical epipolar offset, arm template cache, and depth mask cache."""
        self.vertical_offset_px = 0.0
        self._arm_patch_cache.clear()
        self._disp_prior_cache.clear()
        with self._sgbm_lock:
            self._depth_ema = None
        with self._bg_lock:
            self._bg_mask_cache = None
            self._bg_depth_cache = None
            self._bg_depth_gen += 1
            self._bg_depth_align_right = None
            self._bg_derived_masks.clear()
            self._bg_mask_tick = 0
            self._bg_last_frame_token = None
            self._bg_mask_ref_z = None
            self._bg_pending_job = None

    def close(self) -> None:
        """Cleanly stops the background SGBM worker thread (if started)."""
        self._bg_stop.set()
        self._bg_event.set()
        worker = self._bg_worker_thread
        if worker is not None and worker.is_alive():
            try:
                worker.join(timeout=0.5)
            except Exception:
                pass
        self._bg_worker_thread = None

    def _ensure_bg_worker(self) -> None:
        if self._bg_worker_thread is not None and self._bg_worker_thread.is_alive():
            return
        self._bg_stop.clear()
        self._bg_worker_thread = threading.Thread(
            target=self._bg_worker_loop,
            name="SkalitzStereoSGBMWorker",
            daemon=True,
        )
        self._bg_worker_thread.start()

    def _bg_worker_loop(self) -> None:
        while not self._bg_stop.is_set():
            self._bg_event.wait(timeout=0.25)
            self._bg_event.clear()
            if self._bg_stop.is_set():
                break
            with self._bg_lock:
                job = self._bg_pending_job
                self._bg_pending_job = None
            if job is None:
                continue
            try:
                mono_l, mono_r, fx_small, align_to_right = job
                depth_map = self._compute_depth_map_from_small(
                    mono_l,
                    mono_r,
                    fx_small=fx_small,
                    align_to_right=align_to_right,
                )
                with self._bg_lock:
                    self._bg_depth_cache = depth_map
                    self._bg_depth_gen += 1
                    self._bg_depth_align_right = bool(align_to_right)
                    self._bg_derived_masks.clear()
                    self._bg_worker_completed += 1
            except Exception as exc:
                try:
                    from skalitz.logging_bridge import log_throttled
                    log_throttled("stereo_bg_worker_err", "WARN", "STEREO", f"Stereo SGBM background worker error: {exc}", interval_s=5.0)
                except Exception:
                    pass
            finally:
                with self._bg_lock:
                    if self._bg_pending_job is None:
                        self._bg_done_event.set()

    def wait_bg_worker(self, timeout: float = 0.5) -> bool:
        """Waits for any in-flight async SGBM job to finish (useful for deterministic tests)."""
        return bool(self._bg_done_event.wait(timeout=max(0.01, float(timeout))))

    def triangulate_sparse_joints(
        self,
        rect_left: np.ndarray,
        rect_right: np.ndarray,
        joints_2d: Dict[int, Tuple[float, float, float]],
        search_radius_px: int = 48,
        patch_half_size: int = 6,
        vertical_tol_px: int = 4,
        primary_eye: str = "right",
        slot_index: int = 0,
        skip_non_arm_lk: bool = False,
    ) -> Dict[int, Tuple[float, float, float, float]]:
        """
        Sub-Pixel Stereo Triangulator for MediaPipe Landmarks (Coarse 2D Epipolar Band + PyrLK Refinement).
        Supports either Right Eye (default) or Left Eye as the primary tracking lens:
        1. Searches a 2D epipolar band around the matched vertical offset (±vertical_tol_px) to tolerate
           physical lens tilt between Left and Right OV9713 sensors without a checkerboard.
        2. Refines the disparity to sub-pixel precision via parabolic interpolation + Pyramidal Lucas-Kanade
           (cv2.calcOpticalFlowPyrLK with OPTFLOW_USE_INITIAL_FLOW).
        3. Updates `self.vertical_offset_px` (vL - vR) dynamically from high-confidence matches.

        Returns:
            Dict[joint_id, (X_meters, Y_meters, Z_meters, confidence)]
        """
        is_left_primary = str(primary_eye or "right").strip().lower() == "left"
        primary_img = rect_left if is_left_primary else rect_right
        h, w = primary_img.shape[:2]
        self.calibrator.update_resolution(w, h)

        # Use Green channel (channel index 1) view directly from BGR without copying full frames
        mono_r = rect_right[:, :, 1] if rect_right.ndim == 3 else rect_right
        mono_l = rect_left[:, :, 1] if rect_left.ndim == 3 else rect_left
        mono_pri = mono_l if is_left_primary else mono_r
        mono_sec = mono_r if is_left_primary else mono_l

        fx = self.calibrator.fx
        fy = self.calibrator.fy
        cx = self.calibrator.cx
        cy = self.calibrator.cy
        baseline = self.baseline_m

        p_sz = patch_half_size
        v_tol = max(1, int(vertical_tol_px))
        # Scale horizontal disparity search window with resolution so close dancers (~0.65m) match at 1280x800
        min_z_disp = int(math.ceil((fx * baseline) / 0.65)) if (fx > 0 and baseline > 0) else int(search_radius_px)
        max_d = max(int(search_radius_px), min(max(int(search_radius_px), w // 3), min_z_disp))
        v_off_int = int(round(self.vertical_offset_px))

        results = {}
        vertical_residuals = []

        for j_id, (u_p_f, v_p_f, conf) in joints_2d.items():
            if conf < 0.25:
                continue

            u_p = int(round(u_p_f))
            v_p = int(round(v_p_f))
            is_arm_joint = j_id in (5, 6, 9, 10)
            eff_p_sz = p_sz

            # Boundary safety check for patch
            if u_p < eff_p_sz or u_p >= w - eff_p_sz or v_p < eff_p_sz or v_p >= h - eff_p_sz:
                continue

            patch = mono_pri[v_p - eff_p_sz : v_p + eff_p_sz + 1, u_p - eff_p_sz : u_p + eff_p_sz + 1]
            # Texture / contrast gate: reject flat untextured surfaces (plain walls / solid shirts).
            # For elbows & wrists, fall back to a wider 19x19 patch to capture the skin<->shirt/edge border.
            if _patch_std(patch) < 8.0:
                if is_arm_joint:
                    wide_p_sz = max(eff_p_sz + 3, 9)
                    if u_p >= wide_p_sz and u_p < w - wide_p_sz and v_p >= wide_p_sz and v_p < h - wide_p_sz:
                        wide_patch = mono_pri[v_p - wide_p_sz : v_p + wide_p_sz + 1, u_p - wide_p_sz : u_p + wide_p_sz + 1]
                        if _patch_std(wide_patch) >= 6.5:
                            patch = wide_patch
                            eff_p_sz = wide_p_sz
                        else:
                            continue
                    else:
                        continue
                else:
                    continue

            # 2D Epipolar Search Band:
            # Right primary -> match in Left eye at u_l >= u_r, v_l = v_r + v_off
            # Left primary  -> match in Right eye at u_r <= u_l, v_r = v_l - v_off
            if is_left_primary:
                v_s_center = v_p - v_off_int
            else:
                v_s_center = v_p + v_off_int
            v_s_start = max(0, v_s_center - eff_p_sz - v_tol)
            v_s_end = min(h, v_s_center + eff_p_sz + v_tol + 1)

            prior_key = (int(slot_index), j_id)
            now_tri = time.perf_counter()
            # Disparity range: the whole band, or only around this joint's recent disparity (narrow
            # band first, the whole one again if the match there is weak)
            d_ranges: List[Tuple[int, int]] = []
            prior = self._disp_prior_cache.get(prior_key)
            if prior is not None and 0.0 <= now_tri - prior[2] <= self.NARROW_PRIOR_MAX_AGE_S:
                pred = prior[0] + max(-40.0, min(40.0, prior[1] * (now_tri - prior[2])))
                lo = max(0, int(pred) - self.NARROW_SEARCH_HALF_PX)
                hi = min(max_d, int(pred) + self.NARROW_SEARCH_HALF_PX + 1)
                if hi - lo >= 4 and hi - lo < max_d:
                    d_ranges.append((lo, hi))
            d_ranges.append((0, max_d))

            corr = None
            for r_i, (d_lo, d_hi) in enumerate(d_ranges):
                if is_left_primary:
                    u_s_start = max(0, u_p - d_hi - eff_p_sz)
                    u_s_end = min(w, u_p - d_lo + eff_p_sz + 1)
                else:
                    u_s_start = max(0, u_p + d_lo - eff_p_sz)
                    u_s_end = min(w, u_p + d_hi + eff_p_sz + 1)
                if (u_s_end - u_s_start) < patch.shape[1] or (v_s_end - v_s_start) < patch.shape[0]:
                    corr = None
                    continue
                search_strip = mono_sec[v_s_start:v_s_end, u_s_start:u_s_end]
                # Normalized Cross-Correlation matching across the 2D epipolar band
                corr = cv2.matchTemplate(search_strip, patch, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(corr)
                # A narrow-band peak must be clear and away from the band's ends, else search the whole band
                if r_i < len(d_ranges) - 1:
                    if max_val >= self.NARROW_ACCEPT_NCC and 0 < max_loc[0] < corr.shape[1] - 1:
                        self.narrow_hits += 1
                        break
                    self.narrow_misses += 1
            if corr is None:
                continue

            # Velocity-Guided Disparity Prior (PS4 stereo enhancement):
            # During fast arm punches where motion blur lowers NCC slightly (0.38..0.50),
            # verify consistency against the velocity-extrapolated disparity before dropping to mono Z.
            if max_val < 0.50:
                prior_ok = False
                if is_arm_joint and max_val >= 0.38 and prior_key in self._disp_prior_cache:
                    prev_d, prev_vd, prev_ts = self._disp_prior_cache[prior_key]
                    dt_p = now_tri - prev_ts
                    if 0.004 <= dt_p <= 0.12:
                        pred_d = prev_d + max(-40.0, min(40.0, prev_vd * dt_p))
                        cand_u_s = float(u_s_start + max_loc[0] + eff_p_sz)
                        cand_d = (float(u_p) - cand_u_s) if is_left_primary else (cand_u_s - float(u_p))
                        if abs(cand_d - pred_d) <= 6.5:
                            prior_ok = True
                if not prior_ok:
                    continue

            mx, my = max_loc[0], max_loc[1]

            # 2D Parabolic Sub-Pixel Interpolation along horizontal (X) and vertical (Y) axes
            sub_dx = 0.0
            if 0 < mx < (corr.shape[1] - 1):
                c_left = float(corr[my, mx - 1])
                c_mid = float(corr[my, mx])
                c_right = float(corr[my, mx + 1])
                denom_x = 2.0 * (c_left - 2.0 * c_mid + c_right)
                if abs(denom_x) > 1e-5:
                    sub_dx = max(-0.5, min(0.5, (c_left - c_right) / denom_x))

            sub_dy = 0.0
            if 0 < my < (corr.shape[0] - 1):
                c_up = float(corr[my - 1, mx])
                c_mid = float(corr[my, mx])
                c_down = float(corr[my + 1, mx])
                denom_y = 2.0 * (c_up - 2.0 * c_mid + c_down)
                if abs(denom_y) > 1e-5:
                    sub_dy = max(-0.5, min(0.5, (c_up - c_down) / denom_y))

            u_s_final = float(u_s_start + mx + eff_p_sz) + sub_dx
            v_s_final = float(v_s_start + my + eff_p_sz) + sub_dy

            # Local ROI Pyramidal Lucas-Kanade sub-pixel refinement (avoids full-frame pyramid cost).
            # When `skip_non_arm_lk=True` (multi-player), torso/leg joints keep 2D parabolic sub-pixel
            # (~0.1 px accuracy) while PyrLK focuses strictly on high-speed arm joints (elbows/wrists).
            u_s_int = int(round(u_s_final))
            v_s_int = int(round(v_s_final))
            lk_r = eff_p_sz + 2
            if (
                (not skip_non_arm_lk or is_arm_joint)
                and u_p >= lk_r and u_p < w - lk_r and v_p >= lk_r and v_p < h - lk_r
                and u_s_int >= lk_r and u_s_int < w - lk_r and v_s_int >= lk_r and v_s_int < h - lk_r
            ):
                roi_p = np.ascontiguousarray(mono_pri[v_p - lk_r : v_p + lk_r + 1, u_p - lk_r : u_p + lk_r + 1])
                roi_s = np.ascontiguousarray(mono_sec[v_s_int - lk_r : v_s_int + lk_r + 1, u_s_int - lk_r : u_s_int + lk_r + 1])
                pt_center = np.array([[[float(lk_r), float(lk_r)]]], dtype=np.float32)
                pt_init = np.array([[[float(lk_r) + (u_s_final - u_s_int), float(lk_r) + (v_s_final - v_s_int)]]], dtype=np.float32)
                try:
                    pt_lk, st, _ = cv2.calcOpticalFlowPyrLK(
                        roi_p, roi_s, pt_center, pt_init,
                        winSize=(eff_p_sz * 2 + 1, eff_p_sz * 2 + 1),
                        maxLevel=1,
                        criteria=self._lk_criteria,
                        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                    )
                    if st is not None and st[0][0] == 1:
                        dlk_x = float(pt_lk[0, 0, 0]) - float(lk_r)
                        dlk_y = float(pt_lk[0, 0, 1]) - float(lk_r)
                        if abs(dlk_x) <= 1.5 and abs(dlk_y) <= 1.5:
                            u_s_final = float(u_s_int) + dlk_x
                            v_s_final = float(v_s_int) + dlk_y
                except Exception:
                    pass

            # Bidirectional Left<->Right consistency check on arm joints to reject false wall/background locks
            if is_arm_joint:
                u_s_chk = int(round(u_s_final))
                v_s_chk = int(round(v_s_final))
                if (
                    u_s_chk >= eff_p_sz and u_s_chk < w - eff_p_sz
                    and v_s_chk >= eff_p_sz and v_s_chk < h - eff_p_sz
                ):
                    rev_patch = mono_sec[
                        v_s_chk - eff_p_sz : v_s_chk + eff_p_sz + 1,
                        u_s_chk - eff_p_sz : u_s_chk + eff_p_sz + 1,
                    ]
                    rev_half_x = max(24, min(max_d // 2, 48))
                    bu0 = max(0, u_p - rev_half_x - eff_p_sz)
                    bu1 = min(w, u_p + rev_half_x + eff_p_sz + 1)
                    bv0 = max(0, v_p - 2 - eff_p_sz)
                    bv1 = min(h, v_p + 2 + eff_p_sz + 1)
                    if (bu1 - bu0) >= rev_patch.shape[1] and (bv1 - bv0) >= rev_patch.shape[0]:
                        corr_b = cv2.matchTemplate(mono_pri[bv0:bv1, bu0:bu1], rev_patch, cv2.TM_CCOEFF_NORMED)
                        _, max_b, _, loc_b = cv2.minMaxLoc(corr_b)
                        u_back = float(bu0 + loc_b[0] + eff_p_sz)
                        if max_b < 0.45 or abs(u_back - float(u_p)) > 2.0:
                            continue

            # Patch and PyrLK reference were centered on integer pixel (u_p, v_p), so compute
            # disparity and vertical epipolar residual against (float(u_p), float(v_p)) to avoid +-0.5 px bias.
            disparity = (float(u_p) - u_s_final) if is_left_primary else (u_s_final - float(u_p))
            if disparity < 2.0:
                continue

            z_m = (fx * baseline) / disparity
            if z_m < 0.6 or z_m > 5.0:
                continue

            if max_val >= 0.55:
                v_res = (float(v_p) - v_s_final) if is_left_primary else (v_s_final - float(v_p))
                vertical_residuals.append(v_res)

            x_m = ((float(u_p_f) - cx) * z_m) / fx
            y_m = -((float(v_p_f) - cy) * z_m) / fy

            results[j_id] = (x_m, y_m, z_m, float(conf) * float(max_val))
            # Update velocity-guided disparity prior for next frame
            prev_prior = self._disp_prior_cache.get(prior_key)
            if prev_prior is not None:
                pd0, pv0, pt0 = prev_prior
                dt_u = now_tri - pt0
                if 0.004 <= dt_u <= 0.25:
                    inst_v = (disparity - pd0) / dt_u
                    sm_v = 0.65 * pv0 + 0.35 * max(-240.0, min(240.0, inst_v))
                    self._disp_prior_cache[prior_key] = (float(disparity), float(sm_v), now_tri)
                else:
                    self._disp_prior_cache[prior_key] = (float(disparity), 0.0, now_tri)
            else:
                self._disp_prior_cache[prior_key] = (float(disparity), 0.0, now_tri)
            # Cache clean, high-confidence arm patch before any occlusion occurs
            if (
                is_arm_joint
                and conf >= 0.72
                and max_val >= 0.62
                and patch.shape == (p_sz * 2 + 1, p_sz * 2 + 1)
                and _patch_std(patch) >= 10.0
            ):
                self._arm_patch_cache[(int(slot_index), j_id)] = (patch.copy(), time.perf_counter())

        # Update dynamic epipolar vertical alignment offset (auto-calibrates lens tilt)
        if vertical_residuals:
            med_dy = float(np.median(vertical_residuals))
            clamped_dy = max(-8.0, min(8.0, med_dy))
            self.vertical_offset_px = 0.85 * self.vertical_offset_px + 0.15 * clamped_dy

        return results

    def extract_depth_foreground_mask(
        self,
        target_w: int = 320,
        target_h: int = 240,
        ref_z_m: float = 2.0,
        *,
        z_margin_m: float = 0.65,
        pixelated_grid: Optional[Tuple[int, int]] = None,
    ) -> Optional[np.ndarray]:
        """
        Extracts a real PS4 Camera stereo foreground mask from the cached async SGBM depth map
        around `ref_z_m` for stereo foreground segmentation / depth-gated masking.
        no segmentation tensor). Optionally renders directly at `pixelated_grid` (e.g. 80x60)
        upscaled with INTER_NEAREST for retro PS Camera aesthetics.
        """
        with self._bg_lock:
            depth_map = self._bg_depth_cache
        if depth_map is None or depth_map.size == 0:
            return None
        z_lo = max(0.55, float(ref_z_m) - float(z_margin_m))
        z_hi = min(4.5, float(ref_z_m) + float(z_margin_m))
        fg = np.where((depth_map >= z_lo) & (depth_map <= z_hi), np.uint8(255), np.uint8(0))
        if int(np.count_nonzero(fg)) < 25:
            return None
        if pixelated_grid is not None:
            gw, gh = int(pixelated_grid[0]), int(pixelated_grid[1])
            low = cv2.resize(fg, (gw, gh), interpolation=cv2.INTER_AREA)
            low_bin = np.where(low >= 96, np.uint8(255), np.uint8(0))
            return cv2.resize(low_bin, (int(target_w), int(target_h)), interpolation=cv2.INTER_NEAREST)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._morph_kernel_3x3)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._morph_kernel_3x3)
        return cv2.resize(fg, (int(target_w), int(target_h)), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _warp_disp_left_to_right(disp: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        """
        Z-buffered Left->Right disparity warp (<0.05 ms at 160x100).
        Uses `np.maximum.at` so larger disparities (closer foreground dancer pixels) ALWAYS
        win over smaller disparities (farther background clutter) at overlapping x_r pixels.
        """
        h, w = disp.shape[:2]
        disp_r = np.zeros((h, w), dtype=np.float32)
        y_idx, x_l_idx = np.where(valid_mask)
        if len(y_idx) > 0:
            d_vals = disp[y_idx, x_l_idx]
            x_r_idx = np.clip(x_l_idx - np.rint(d_vals).astype(np.int32), 0, w - 1)
            np.maximum.at(disp_r, (y_idx, x_r_idx), d_vals)
        return disp_r

    def compute_dense_depth_mask(
        self,
        rect_left: np.ndarray,
        rect_right: np.ndarray,
        target_w: int = 320,
        target_h: int = 240,
        min_z_m: float = 0.8,
        max_z_m: float = 2.8,
        align_to_right: bool = True,
    ) -> np.ndarray:
        """
        Computes downscaled disparity map (320x200) and extracts depth-gated
        binary player mask (255 = player zone, 0 = background clutter).
        Runtime cost: ~2.5 ms on modern CPU, guaranteeing stable 60 FPS.
        """
        # Downscale to 320x200 for fast SGBM calculation
        self.calibrator.update_resolution(rect_left.shape[1], rect_left.shape[0])
        inter_w, inter_h = 320, 200
        small_l = cv2.resize(rect_left, (inter_w, inter_h), interpolation=cv2.INTER_LINEAR)
        small_r = cv2.resize(rect_right, (inter_w, inter_h), interpolation=cv2.INTER_LINEAR)

        mono_l = small_l[:, :, 1] if small_l.ndim == 3 else small_l
        mono_r = small_r[:, :, 1] if small_r.ndim == 3 else small_r

        # SGBM Disparity (scaled by 16 in OpenCV) — serialized for thread safety
        with self._sgbm_lock:
            disp16 = self._sgbm_full_width(self._get_sgbm(), 48, mono_l, mono_r)
        disp = disp16.astype(np.float32) / 16.0

        # Scale focal length to 320x200
        fx_small = self.calibrator.fx * (inter_w / float(self.calibrator.current_w or NOMINAL_REF_W))

        # Depth formula: Z = (fx * B) / disparity
        valid_disp = disp > 1.5
        if align_to_right:
            disp_eff = self._warp_disp_left_to_right(disp, valid_disp)
            valid_eff = disp_eff > 1.5
        else:
            disp_eff = disp
            valid_eff = valid_disp

        tex_mask = self._horizontal_texture_mask(mono_r if align_to_right else mono_l)
        valid_eff = valid_eff & tex_mask

        depth_m = np.zeros_like(disp_eff)
        depth_m[valid_eff] = (fx_small * self.baseline_m) / disp_eff[valid_eff]

        # Depth-Gated Player Mask
        player_zone = valid_eff & (depth_m >= min_z_m) & (depth_m <= max_z_m)
        mask = np.zeros((inter_h, inter_w), dtype=np.uint8)
        mask[player_zone] = 255

        # Morphological filtering to eliminate speckle noise and fill hollows
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_kernel)

        # Upscale to target Kinect mask resolution (typically 320x240)
        if (inter_w, inter_h) != (target_w, target_h):
            mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        return mask

    def compute_confirmed_background_mask(
        self,
        rect_left: np.ndarray,
        rect_right: np.ndarray,
        target_w: int = 320,
        target_h: int = 240,
        min_z_m: float = 0.8,
        max_z_m: float = 2.8,
        align_to_right: bool = True,
    ) -> np.ndarray:
        """
        Computes regions positively confirmed to be outside the dancer's depth envelope (Z > max_z_m or Z < min_z_m).
        Returns a binary mask where 255 = confirmed background/clutter, 0 = dancer zone or ambiguous untextured fabric.
        When align_to_right=True, projects coordinates into Right-Eye frame using Z-buffered disparity warping
        so closer foreground dancer pixels can never be overwritten by farther background clutter.
        """
        self.calibrator.update_resolution(rect_left.shape[1], rect_left.shape[0])
        inter_w, inter_h = 320, 200
        small_l = cv2.resize(rect_left, (inter_w, inter_h), interpolation=cv2.INTER_LINEAR)
        small_r = cv2.resize(rect_right, (inter_w, inter_h), interpolation=cv2.INTER_LINEAR)

        mono_l = small_l[:, :, 1] if small_l.ndim == 3 else small_l
        mono_r = small_r[:, :, 1] if small_r.ndim == 3 else small_r

        with self._sgbm_lock:
            disp16 = self._sgbm_full_width(self._get_sgbm(), 48, mono_l, mono_r)
        disp = disp16.astype(np.float32) / 16.0

        fx_small = self.calibrator.fx * (inter_w / float(self.calibrator.current_w or NOMINAL_REF_W))

        valid_disp = disp > 1.5
        if align_to_right:
            disp_eff = self._warp_disp_left_to_right(disp, valid_disp)
            valid_eff = disp_eff > 1.5
        else:
            disp_eff = disp
            valid_eff = valid_disp

        tex_mask = self._horizontal_texture_mask(mono_r if align_to_right else mono_l)
        valid_eff = valid_eff & tex_mask

        depth_m = np.zeros_like(disp_eff)
        depth_m[valid_eff] = (fx_small * self.baseline_m) / disp_eff[valid_eff]

        # Background = valid stereo match that is definitely farther than max_z_m (or right on the lens < min_z_m)
        is_bg = valid_eff & ((depth_m > max_z_m) | (depth_m < min_z_m))
        bg_mask = is_bg.astype(np.uint8) * 255

        # Morphological opening to eliminate isolated 1-pixel false matches, then dilation
        bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_OPEN, self._morph_kernel_3x3)
        bg_mask = cv2.dilate(bg_mask, self._morph_kernel_3x3, iterations=1)

        if (inter_w, inter_h) != (target_w, target_h):
            bg_mask = cv2.resize(bg_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        return bg_mask

    @staticmethod
    def _horizontal_texture_mask(mono_ref: np.ndarray, tex_thr: float = 16.0) -> np.ndarray:
        """
        Horizontal gradient texture confidence gate for SGBM dense depth maps.
        Rejects untextured flat walls/mirrors where stereo matching locks onto thermal sensor noise.
        """
        gx = np.abs(cv2.Sobel(mono_ref, cv2.CV_32F, 1, 0, ksize=3))
        k = 5 if mono_ref.shape[1] <= 200 else 9
        tex = cv2.boxFilter(gx, -1, (k, k))
        return tex >= float(tex_thr)

    def _stabilize_depth_map(
        self,
        depth_m: np.ndarray,
        alpha: float = 0.28,
        jump_thr_m: float = 0.18,
    ) -> np.ndarray:
        """
        Motion-aware temporal EMA filter for dense stereo depth maps.
        Smooths static frame-to-frame jitter (<= jump_thr_m) while snapping immediately on real depth changes
        (> jump_thr_m) and clearing invalid pixels with zero ghosting trails.
        Caller must hold self._sgbm_lock.
        """
        if self._depth_ema is None or self._depth_ema.shape != depth_m.shape:
            self._depth_ema = depth_m.copy()
            return depth_m.copy()
        ema = self._depth_ema
        valid_now = depth_m > 0.0
        valid_prev = ema > 0.0
        smooth_mask = valid_now & valid_prev & (np.abs(depth_m - ema) <= jump_thr_m)
        snap_mask = valid_now & ~smooth_mask
        out = np.zeros_like(depth_m)
        out[smooth_mask] = (1.0 - alpha) * ema[smooth_mask] + alpha * depth_m[smooth_mask]
        out[snap_mask] = depth_m[snap_mask]
        self._depth_ema = out
        return out.copy()

    def _compute_depth_map_from_small(
        self,
        mono_l: np.ndarray,
        mono_r: np.ndarray,
        fx_small: float,
        align_to_right: bool,
    ) -> np.ndarray:
        """Computes a shared 160x100 metric depth map (meters, 0.0 = invalid) with texture gate and temporal EMA."""
        with self._sgbm_lock:
            disp16 = self._sgbm_full_width(self._get_sgbm_fast(), 32, mono_l, mono_r)
            disp = disp16.astype(np.float32) / 16.0
            valid_disp = disp > 1.0
            if align_to_right:
                disp_eff = self._warp_disp_left_to_right(disp, valid_disp)
                valid_eff = disp_eff > 1.0
            else:
                disp_eff = disp
                valid_eff = valid_disp
            tex_mask = self._horizontal_texture_mask(mono_r if align_to_right else mono_l)
            valid_eff = valid_eff & tex_mask
            depth_m = np.zeros_like(disp_eff)
            depth_m[valid_eff] = (fx_small * self.baseline_m) / disp_eff[valid_eff]
            return self._stabilize_depth_map(depth_m)

    def _threshold_depth_map_to_bg_mask(
        self,
        depth_m: np.ndarray,
        pz: float,
        target_w: int,
        target_h: int,
        margin_m: float,
    ) -> np.ndarray:
        inter_h, inter_w = depth_m.shape[:2]
        min_z = max(0.55, pz - margin_m)
        max_z = min(4.20, pz + margin_m)
        is_bg = (depth_m > 0.0) & ((depth_m > max_z) | (depth_m < min_z))
        bg_mask = is_bg.astype(np.uint8) * 255
        bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_OPEN, self._morph_kernel)
        if (inter_w, inter_h) != (target_w, target_h):
            bg_mask = cv2.resize(bg_mask, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            bg_mask = np.where(bg_mask >= 128, np.uint8(255), np.uint8(0))
        return bg_mask

    def _compute_bg_mask_from_small(
        self,
        mono_l: np.ndarray,
        mono_r: np.ndarray,
        pz: float,
        fx_small: float,
        target_w: int,
        target_h: int,
        margin_m: float,
        align_to_right: bool,
    ) -> np.ndarray:
        depth_m = self._compute_depth_map_from_small(
            mono_l, mono_r, fx_small=fx_small, align_to_right=align_to_right
        )
        return self._threshold_depth_map_to_bg_mask(
            depth_m, pz=pz, target_w=target_w, target_h=target_h, margin_m=margin_m
        )

    def compute_confirmed_background_mask_cached(
        self,
        rect_left: np.ndarray,
        rect_right: np.ndarray,
        player_z_m: float,
        target_w: int = 320,
        target_h: int = 240,
        margin_m: float = 0.65,
        cadence: int = 6,
        align_to_right: bool = True,
        async_mode: bool = True,
        frame_token: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """
        Cadenced Depth-Gated Background Mask for PlayStation 4 Camera (10 Hz @ 60 FPS).
        Caches the raw 160x100 Z-buffered SGBM metric depth map on a dedicated daemon thread so
        multiple players at different depths (e.g., P1 @ 2.0m, P2 @ 2.8m) share ONE SGBM pass
        while each thresholds independently against their own `player_z_m ± margin_m` (<0.04 ms).
        """
        pz = float(max(0.85, min(3.80, player_z_m)))
        step = max(1, int(cadence))
        align_flag = bool(align_to_right)
        with self._bg_lock:
            depth_cache = self._bg_depth_cache
            depth_gen = self._bg_depth_gen
            depth_align = self._bg_depth_align_right
            same_stereo_frame = (frame_token is not None and self._bg_last_frame_token == frame_token)
            tick = self._bg_mask_tick
            if not same_stereo_frame:
                if frame_token is not None:
                    self._bg_last_frame_token = frame_token
                self._bg_mask_tick = tick + 1

        need_refresh = (
            depth_cache is None
            or depth_align != align_flag
            or (not same_stereo_frame and (tick % step == 0))
        )
        if need_refresh:
            self.calibrator.update_resolution(rect_left.shape[1], rect_left.shape[0])
            inter_w, inter_h = 160, 100
            small_l = cv2.resize(rect_left, (inter_w, inter_h), interpolation=cv2.INTER_AREA)
            small_r = cv2.resize(rect_right, (inter_w, inter_h), interpolation=cv2.INTER_AREA)
            mono_l = np.ascontiguousarray(small_l[:, :, 1] if small_l.ndim == 3 else small_l)
            mono_r = np.ascontiguousarray(small_r[:, :, 1] if small_r.ndim == 3 else small_r)
            fx_small = self.calibrator.fx * (inter_w / float(self.calibrator.current_w or NOMINAL_REF_W))

            # Run synchronously on cold first frame (or when async_mode=False) so caller gets immediate mask;
            # all subsequent steady-state refreshes execute off the 60 FPS hot thread.
            if (not async_mode) or (depth_cache is None) or (depth_align != align_flag):
                depth_cache = self._compute_depth_map_from_small(
                    mono_l, mono_r, fx_small=fx_small, align_to_right=align_flag
                )
                with self._bg_lock:
                    self._bg_depth_cache = depth_cache
                    self._bg_depth_gen += 1
                    depth_gen = self._bg_depth_gen
                    self._bg_depth_align_right = align_flag
                    self._bg_derived_masks.clear()
            else:
                self._ensure_bg_worker()
                with self._bg_lock:
                    self._bg_pending_job = (mono_l, mono_r, fx_small, align_flag)
                    self._bg_done_event.clear()
                self._bg_event.set()

        if depth_cache is None:
            return None

        # Derive per-player mask cleanly from shared raw depth map (cached per 5cm Z bucket)
        mask_key = (int(round(pz * 20.0)), int(target_w), int(target_h), int(round(margin_m * 100.0)), align_flag)
        with self._bg_lock:
            if self._bg_depth_gen == depth_gen:
                derived = self._bg_derived_masks.get(mask_key)
                if derived is not None:
                    return derived

        bg_mask = self._threshold_depth_map_to_bg_mask(
            depth_cache, pz=pz, target_w=target_w, target_h=target_h, margin_m=margin_m
        )
        with self._bg_lock:
            # Only cache derived mask if the underlying SGBM depth generation has not advanced
            if self._bg_depth_gen == depth_gen:
                self._bg_derived_masks[mask_key] = bg_mask
            self._bg_mask_cache = bg_mask
            self._bg_mask_ref_z = pz
        return bg_mask

    def rescue_occluded_arm_depth(
        self,
        rect_left: np.ndarray,
        rect_right: np.ndarray,
        joints_2d: Dict[int, Tuple[float, float, float]],
        existing_depths: Dict[int, Tuple[float, float, float, float]],
        parent_z_m: float,
        primary_eye: str = "right",
        z_window_m: float = 0.45,
        patch_half_size: int = 6,
        vertical_tol_px: int = 5,
        slot_index: int = 0,
    ) -> Dict[int, Tuple[float, float, float, float]]:
        """
        Dual-Eye Occluded Arm Rescue (< 0.35 ms, runs ONLY when an elbow/wrist visibility dips in primary eye):
        Searches a narrow epipolar disparity band in the secondary eye bounded by `parent_z_m ± z_window_m`
        so a semi-occluded arm during side turns cannot accidentally lock onto the background wall.
        Returns a dict of rescued `{joint_id: (x_m, y_m, z_m, rescue_conf)}` entries.
        """
        if not joints_2d or not (0.65 <= parent_z_m <= 4.2):
            return {}
        is_left_primary = str(primary_eye or "right").strip().lower() == "left"
        primary_img = rect_left if is_left_primary else rect_right
        h, w = primary_img.shape[:2]
        self.calibrator.update_resolution(w, h)
        fx = self.calibrator.fx
        fy = self.calibrator.fy
        cx = self.calibrator.cx
        cy = self.calibrator.cy
        baseline = self.baseline_m
        if fx <= 0 or baseline <= 0:
            return {}

        mono_r = rect_right[:, :, 1] if rect_right.ndim == 3 else rect_right
        mono_l = rect_left[:, :, 1] if rect_left.ndim == 3 else rect_left
        mono_pri = mono_l if is_left_primary else mono_r
        mono_sec = mono_r if is_left_primary else mono_l

        z_min = max(0.60, parent_z_m - z_window_m)
        z_max = min(4.50, parent_z_m + z_window_m)
        disp_min = max(2, int(math.floor((fx * baseline) / z_max)))
        disp_max = min(w // 3, int(math.ceil((fx * baseline) / z_min)))
        if disp_max <= disp_min + 2:
            return {}

        p_sz = int(patch_half_size)
        v_tol = max(1, int(vertical_tol_px))
        v_off_int = int(round(self.vertical_offset_px))
        rescued: Dict[int, Tuple[float, float, float, float]] = {}

        now_perf = time.perf_counter()
        expected_patch_shape = (p_sz * 2 + 1, p_sz * 2 + 1)

        for j_id in (5, 6, 9, 10):
            if j_id not in joints_2d:
                continue
            u_p_f, v_p_f, conf = joints_2d[j_id]
            # Rescue joints whose primary-eye visibility is degraded (0.12..0.52) and missing strong stereo
            if not (0.12 <= conf < 0.52):
                continue
            if j_id in existing_depths and existing_depths[j_id][3] >= 0.72:
                continue

            u_p = int(round(u_p_f))
            v_p = int(round(v_p_f))
            if u_p < p_sz or u_p >= w - p_sz or v_p < p_sz or v_p >= h - p_sz:
                continue

            # Prefer the last clean, un-occluded arm template from cache (avoids matching torso pixels
            # when the arm is already occluded behind the torso in the primary eye)
            using_cached_template = False
            cached_entry = self._arm_patch_cache.get((int(slot_index), j_id))
            if cached_entry is None and int(slot_index) == 0:
                cached_entry = self._arm_patch_cache.get(j_id)
            if (
                cached_entry is not None
                and (now_perf - cached_entry[1]) <= 0.65
                and cached_entry[0].shape == expected_patch_shape
            ):
                patch = cached_entry[0]
                using_cached_template = True
            else:
                patch = mono_pri[v_p - p_sz : v_p + p_sz + 1, u_p - p_sz : u_p + p_sz + 1]
                if _patch_std(patch) < 8.5:
                    continue

            if is_left_primary:
                u_s_start = max(0, u_p - disp_max - p_sz)
                u_s_end = min(w, u_p - disp_min + p_sz + 1)
                v_s_center = v_p - v_off_int
            else:
                u_s_start = max(0, u_p + disp_min - p_sz)
                u_s_end = min(w, u_p + disp_max + p_sz + 1)
                v_s_center = v_p + v_off_int

            v_s_start = max(0, v_s_center - p_sz - v_tol)
            v_s_end = min(h, v_s_center + p_sz + v_tol + 1)
            if (u_s_end - u_s_start) < patch.shape[1] or (v_s_end - v_s_start) < patch.shape[0]:
                continue

            search_strip = mono_sec[v_s_start:v_s_end, u_s_start:u_s_end]
            corr = cv2.matchTemplate(search_strip, patch, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(corr)
            if max_val < 0.56:
                continue

            mx, my = max_loc[0], max_loc[1]
            # When falling back to the degraded primary-eye patch, require a distinct peak
            # so uniform/repetitive torso fabric cannot trigger a false stereo lock
            if not using_cached_template and corr.shape[1] >= 9:
                corr_supp = corr.copy()
                sx0 = max(0, mx - 3)
                sx1 = min(corr.shape[1], mx + 4)
                sy0 = max(0, my - 3)
                sy1 = min(corr.shape[0], my + 4)
                corr_supp[sy0:sy1, sx0:sx1] = -1.0
                second_max = float(corr_supp.max())
                if (float(max_val) - second_max) < 0.05:
                    continue
            sub_dx = 0.0
            if 0 < mx < (corr.shape[1] - 1):
                c_l, c_m, c_r = float(corr[my, mx - 1]), float(corr[my, mx]), float(corr[my, mx + 1])
                denom_x = 2.0 * (c_l - 2.0 * c_m + c_r)
                if abs(denom_x) > 1e-5:
                    sub_dx = max(-0.5, min(0.5, (c_l - c_r) / denom_x))

            u_s_final = float(u_s_start + mx + p_sz) + sub_dx
            disparity = (float(u_p) - u_s_final) if is_left_primary else (u_s_final - float(u_p))
            if disparity < 2.0:
                continue
            z_m = (fx * baseline) / disparity
            if not (z_min <= z_m <= z_max):
                continue

            x_m = ((float(u_p_f) - cx) * z_m) / fx
            y_m = -((float(v_p_f) - cy) * z_m) / fy
            # Rescue confidence reflects stereo correlation quality directly (decoupled from degraded mono vis)
            rescue_conf = min(0.85, float(max_val) * 0.92)
            rescued[j_id] = (x_m, y_m, z_m, rescue_conf)

        return rescued
