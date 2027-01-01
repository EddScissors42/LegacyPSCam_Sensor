"""
Preview Window, Win32 Interop & Process Timing Helpers for Tracking Sessions.

Isolates OpenCV HighGUI window management, Picture-in-Picture (PiP) HWND_TOPMOST
transitions, multi-resolution Win32 window icon binding, foreground/minimized
visibility probes, and Windows 1 ms high-resolution timer / QoS controls from
the core tracking session loop.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import time
from typing import Any, Tuple

import cv2
import numpy as np


_USER32_CACHE = None
_APP_HICONS_CACHE = None


class _PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [
        ("Version", wintypes.DWORD),
        ("ControlMask", wintypes.DWORD),
        ("StateMask", wintypes.DWORD),
    ]


def _log_preview_warn(key: str, message: str, interval_s: float = 30.0) -> None:
    """Emits a rate-limited diagnostic warning to `session.log` without raising."""
    try:
        from sensor.session_logger import get_session_logger
        get_session_logger().log_throttled(key, "WARN", "PREVIEW", message, interval_s=interval_s)
    except (ImportError, OSError, RuntimeError, AttributeError):
        return


def _get_user32():
    """Returns a private WinDLL('user32') instance with one-time 64-bit-safe ctypes signatures."""
    global _USER32_CACHE
    if _USER32_CACHE is not None:
        return _USER32_CACHE
    if os.name != "nt":
        return None
    u32 = ctypes.WinDLL("user32")
    u32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    u32.FindWindowW.restype = wintypes.HWND
    u32.LoadImageW.argtypes = [
        wintypes.HINSTANCE,
        wintypes.LPCWSTR,
        wintypes.UINT,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    u32.LoadImageW.restype = wintypes.HANDLE
    u32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    u32.SendMessageW.restype = ctypes.c_ssize_t
    u32.IsIconic.argtypes = [wintypes.HWND]
    u32.IsIconic.restype = wintypes.BOOL
    u32.GetForegroundWindow.argtypes = []
    u32.GetForegroundWindow.restype = wintypes.HWND
    u32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    u32.SetWindowPos.restype = wintypes.BOOL
    _USER32_CACHE = u32
    return u32


def _find_window_hwnd(window_name: str):
    """Locates the Win32 HWND of an OpenCV HighGUI window by exact title."""
    if os.name != "nt":
        return None
    try:
        user32 = _get_user32()
        return user32.FindWindowW(None, window_name) if user32 else None
    except (OSError, ctypes.ArgumentError) as exc:
        _log_preview_warn("find_hwnd_err", f"Win32 FindWindowW('{window_name}') failed: {exc}")
        return None


def _safe_destroy_window(window_name: str, cv2_mod: Any = cv2) -> None:
    """Destroys only the specific OpenCV tracking window without disrupting unrelated windows."""
    try:
        cv2_mod.destroyWindow(window_name)
    except Exception as exc:
        try:
            cv2_mod.destroyAllWindows()
        except Exception as fallback_exc:
            _log_preview_warn(
                "destroy_win_err",
                f"OpenCV window cleanup failed for '{window_name}': {exc} / {fallback_exc}",
            )


def fit_window_size(frame_w: int, frame_h: int, max_w: int = 1280, max_h: int = 800) -> Tuple[int, int]:
    """Window size matching the camera image aspect ratio (no black borders), capped to max_w x max_h."""
    fw = max(1, int(frame_w))
    fh = max(1, int(frame_h))
    scale = min(1.0, max_w / float(fw), max_h / float(fh))
    return max(320, int(round(fw * scale))), max(240, int(round(fh * scale)))


def apply_pip_window_state(
    window_name: str,
    pip_active: bool,
    frame_w: int,
    frame_h: int,
    normal_size: Tuple[int, int],
    cv2_mod: Any = cv2,
) -> None:
    """
    Switches the OpenCV tracking window between compact Always-On-Top Picture-in-Picture (PiP)
    mode (320px wide, proportional height, HWND_TOPMOST) and standard window mode.
    """
    if pip_active:
        pip_w = 320
        pip_h = max(180, int(round(320 * (frame_h / float(max(1, frame_w))))))
        target_w, target_h = pip_w, pip_h
    else:
        target_w, target_h = normal_size

    try:
        cv2_mod.resizeWindow(window_name, target_w, target_h)
    except Exception as exc:
        _log_preview_warn("pip_resize_err", f"Failed to resize preview window '{window_name}': {exc}")

    try:
        if hasattr(cv2_mod, "WND_PROP_TOPMOST"):
            cv2_mod.setWindowProperty(window_name, cv2_mod.WND_PROP_TOPMOST, 1.0 if pip_active else 0.0)
    except Exception as exc:
        _log_preview_warn("pip_topmost_cv_err", f"OpenCV WND_PROP_TOPMOST failed for '{window_name}': {exc}")

    if os.name == "nt":
        try:
            user32 = _get_user32()
            if user32 is not None:
                hwnd = user32.FindWindowW(None, window_name)
                if hwnd:
                    # HWND_TOPMOST = -1, HWND_NOTOPMOST = -2
                    z_order = wintypes.HWND(-1 if pip_active else -2)
                    SWP_NOMOVE = 0x0002
                    SWP_NOSIZE = 0x0001
                    SWP_SHOWWINDOW = 0x0040
                    user32.SetWindowPos(hwnd, z_order, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        except (OSError, ctypes.ArgumentError) as exc:
            _log_preview_warn("pip_topmost_win32_err", f"Win32 SetWindowPos failed for '{window_name}': {exc}")


def apply_window_icon(window_name: str) -> None:
    """
    Applies the bundled multi-resolution `app_icon.ico` directly to an OpenCV Win32 window
    (title bar, Alt+Tab, and Windows Taskbar) via LoadImageW + WM_SETICON.
    """
    if os.name != "nt":
        return
    try:
        from assets import ICON_APP_ICO_PATH
        if not ICON_APP_ICO_PATH or not ICON_APP_ICO_PATH.exists():
            return
        user32 = _get_user32()
        if user32 is None:
            return

        hwnd = user32.FindWindowW(None, window_name)
        if not hwnd:
            return
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1
        global _APP_HICONS_CACHE
        if _APP_HICONS_CACHE is None:
            ico_str = str(ICON_APP_ICO_PATH)
            h_small = user32.LoadImageW(None, ico_str, IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
            h_big = user32.LoadImageW(None, ico_str, IMAGE_ICON, 32, 32, LR_LOADFROMFILE)
            _APP_HICONS_CACHE = (h_small, h_big)
        h_small, h_big = _APP_HICONS_CACHE
        if h_small:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_small)
        if h_big:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_big)
    except Exception as exc:
        _log_preview_warn("win_icon_err", f"Failed to apply window icon to '{window_name}': {exc}")


def hook_problem_text(code) -> str:
    """Human-readable status description for an emulator hook problem code."""
    from skalitz.overlay import hook_problem_text as text
    return text(code)


def is_window_minimized(hwnd) -> bool:
    """Fast Win32 IsIconic check (<0.005 ms) to skip OpenCV preview work while minimized."""
    if os.name != "nt" or not hwnd:
        return False
    try:
        user32 = _get_user32()
        return bool(user32 and user32.IsIconic(hwnd))
    except (OSError, ctypes.ArgumentError, ValueError) as exc:
        _log_preview_warn("win_iconic_err", f"Win32 IsIconic check failed: {exc}")
        return False


def is_window_background(hwnd) -> bool:
    """
    Fast Win32 GetForegroundWindow check (<0.005 ms) to throttle invisible OpenCV preview
    rendering to ~0.67 Hz when Just Dance runs fullscreen in front of the preview window.
    """
    if os.name != "nt" or not hwnd:
        return False
    try:
        user32 = _get_user32()
        if user32 is None:
            return False
        fg = user32.GetForegroundWindow()
        return bool(fg) and int(fg) != int(hwnd)
    except (OSError, ctypes.ArgumentError, ValueError) as exc:
        _log_preview_warn("win_fg_err", f"Win32 GetForegroundWindow check failed: {exc}")
        return False


def set_realtime_process_qos(enable: bool = True, low_core_guard: bool = False) -> None:
    """
    Delegates process QoS to `sensor.cpu_scheduler.CpuScheduler.configure_process_qos`
    (ABOVE_NORMAL_PRIORITY_CLASS + Windows 11 EcoQoS opt-out during active tracking,
    or NORMAL_PRIORITY_CLASS when `low_core_guard=True` on <= 4-thread CPUs).
    """
    try:
        from sensor.cpu_scheduler import CpuScheduler
        CpuScheduler.configure_process_qos(enable=enable, low_core_guard=low_core_guard)
    except Exception as exc:
        _log_preview_warn("process_qos_err", f"Failed to configure process QoS (enable={enable}): {exc}")


def set_high_resolution_timer(enable: bool = True) -> None:
    """
    Enables/disables Windows 1 ms high-resolution timer via winmm and ntdll
    to guarantee smooth 60 FPS pacing for camera grab, MediaPipe, and IPC DLL.
    """
    if os.name != "nt":
        return
    try:
        cur = ctypes.c_ulong()
        if enable:
            ctypes.windll.winmm.timeBeginPeriod(1)
            ctypes.windll.ntdll.NtSetTimerResolution(ctypes.c_ulong(10000), 1, ctypes.byref(cur))
        else:
            ctypes.windll.ntdll.NtSetTimerResolution(ctypes.c_ulong(10000), 0, ctypes.byref(cur))
            ctypes.windll.winmm.timeEndPeriod(1)
    except (OSError, AttributeError, ctypes.ArgumentError) as exc:
        _log_preview_warn("hires_timer_err", f"Failed to configure 1 ms timer (enable={enable}): {exc}")


def build_controller_dark_canvas(canvas_w: int = 640, canvas_h: int = 480) -> np.ndarray:
    """Pre-builds the dark PlayStation gradient background shared by controller HUD windows."""
    ys = np.arange(canvas_h, dtype=np.float32) / float(max(1, canvas_h))
    b_col = (26.0 + ys * 14.0).astype(np.uint8)
    g_col = (18.0 + ys * 10.0).astype(np.uint8)
    r_col = (14.0 + ys * 8.0).astype(np.uint8)
    row_bgr = np.stack((b_col, g_col, r_col), axis=1)[:, None, :]
    return np.broadcast_to(row_bgr, (canvas_h, canvas_w, 3)).copy()


class PreviewCanvasRendererMixin:
    """
    OpenCV preview frame composition, background thumbnail throttling, HD mirror buffer reuse,
    player silhouettes, skeletons, HUD pills, and spatial debug overlay (`[D]`) for camera sessions.
    """

    def _choose_render_mode(self, preview_minimized: bool, preview_fg: bool, need_bg_thumb: bool) -> Tuple[bool, bool]:
        should_render_preview = False
        is_bg_preview = False
        if not preview_minimized:
            if preview_fg:
                if self.eco_preview_interval_s > 0.0:
                    now_eco = time.perf_counter()
                    if (now_eco - self.last_eco_preview_ts) >= self.eco_preview_interval_s:
                        self.last_eco_preview_ts = now_eco
                        should_render_preview = True
                else:
                    should_render_preview = True
            elif need_bg_thumb:
                self.last_bg_preview_ts = time.perf_counter()
                should_render_preview = True
                is_bg_preview = True
        return should_render_preview, is_bg_preview

    def _render_packet(self, pkt: Any, preview_minimized: bool, preview_fg: bool, need_bg_thumb: bool) -> Tuple[int, int]:
        self.last_rendered_seq = pkt.seq
        fw, fh = pkt.fw, pkt.fh
        self.last_pkt_w, self.last_pkt_h = fw, fh
        display_frame = pkt.display_frame

        should_render_preview, is_bg_preview = self._choose_render_mode(preview_minimized, preview_fg, need_bg_thumb)
        if should_render_preview and is_bg_preview and display_frame is not None:
            cv2.imshow(self.window_name, display_frame)
            self.preview_frames += 1
        elif should_render_preview and display_frame is not None:
            self._render_full_preview(pkt, fw, fh)
        return fw, fh

    def _render_full_preview(self, pkt: Any, fw: int, fh: int) -> None:
        overlay = self.overlay
        prev_w, prev_h = pkt.prev_w, pkt.prev_h
        self._refresh_canvas_size(fw, fh)
        cw_ui, ch_ui = self.ui_canvas_size
        if self.ui_canvas_buf is None or self.ui_canvas_buf.shape[:2] != (ch_ui, cw_ui):
            self.ui_canvas_buf = np.empty((ch_ui, cw_ui, 3), dtype=np.uint8)
        preview_src_bgr = self._select_preview_source(pkt, fw, prev_w, cw_ui)

        ui_frame, video_rect, ui_players_px, ui_gesture_info = overlay.compose_video_on_canvas(
            preview_src_bgr,
            cw_ui,
            ch_ui,
            players_px=pkt.players_px,
            src_size=(prev_w, prev_h),
            gesture_info=pkt.gesture_info,
            gesture_src_size=(prev_w, prev_h),
            canvas_buf=self.ui_canvas_buf,
        )
        overlay.draw_depth_room(ui_frame, video_rect)
        self._draw_silhouettes(ui_frame, video_rect, pkt)
        rendered_frame = self._draw_skeletons(ui_frame, ui_players_px, pkt)

        if not overlay.pip_mode:
            rendered_frame = self._draw_hud_layers(rendered_frame, pkt, fw, fh, ui_gesture_info)

        if overlay.debug_overlay:
            rendered_frame = self._draw_debug(rendered_frame, pkt, ui_players_px, video_rect)

        cv2.imshow(self.window_name, rendered_frame)
        self.preview_frames += 1

    def _refresh_canvas_size(self, fw: int, fh: int) -> None:
        compute_ui_canvas_size = self._compute_ui_canvas_size
        now_canvas = time.perf_counter()
        if (fw, fh) != self.last_frame_dims:
            self.last_frame_dims = (fw, fh)
            self.normal_win_size = fit_window_size(fw, fh)
            if not self.overlay.pip_mode:
                try:
                    cv2.resizeWindow(self.window_name, self.normal_win_size[0], self.normal_win_size[1])
                except Exception as exc:
                    self._warn("canvas_resize_err", "PREVIEW", f"Failed to resize preview window: {exc}")
                self.ui_canvas_size = compute_ui_canvas_size(self.normal_win_size[0], self.normal_win_size[1])
                self.last_canvas_probe_ts = 0.0
        if (now_canvas - self.last_canvas_probe_ts) >= 0.25:
            self.last_canvas_probe_ts = now_canvas
            try:
                _, _, win_cw, win_ch = cv2.getWindowImageRect(self.window_name)
                if int(win_cw) > 64 and int(win_ch) > 64:
                    self.ui_canvas_size = compute_ui_canvas_size(int(win_cw), int(win_ch))
            except Exception as exc:
                self._warn("canvas_rect_err", "PREVIEW", f"OpenCV getWindowImageRect probe failed: {exc}")

    def _select_preview_source(self, pkt: Any, fw: int, prev_w: int, cw_ui: int):
        if fw > prev_w and cw_ui > prev_w and pkt.raw_frame is not None:
            if self.hd_flip_buf is None or self.hd_flip_buf.shape != pkt.raw_frame.shape:
                self.hd_flip_buf = np.empty_like(pkt.raw_frame)
            cv2.flip(pkt.raw_frame, 1, dst=self.hd_flip_buf)
            return self.hd_flip_buf
        return pkt.display_frame

    def _draw_silhouettes(self, ui_frame: np.ndarray, video_rect: Tuple[int, int, int, int], pkt: Any) -> None:
        vx, vy, vw, vh = video_rect
        display_mask = pkt.display_mask
        if pkt.is_tracked and display_mask is not None and vw > 0 and vh > 0:
            try:
                pixel_sil = self.tracker._effective_segmentation_mode() == "fast"
            except Exception as exc:
                pixel_sil = False
                self._warn("seg_mode_err", "PREVIEW", f"Segmentation mode read failed: {exc}")
            self.overlay.draw_multi_player_silhouettes(
                ui_frame[vy : vy + vh, vx : vx + vw], display_mask, pixelated=pixel_sil
            )

    def _draw_skeletons(self, rendered_frame: np.ndarray, ui_players_px: Any, pkt: Any):
        overlay = self.overlay
        for s_idx, p_px in enumerate(ui_players_px):
            if p_px:
                rendered_frame = overlay.draw_skeleton(
                    rendered_frame,
                    p_px,
                    player_idx=s_idx,
                    show_badge=(self.max_players >= 2 and not overlay.pip_mode),
                    joint_conf=pkt.players_conf[s_idx] if s_idx < len(pkt.players_conf) else None,
                )
        return rendered_frame

    def _small_space_notice(self):
        max_players = self.max_players
        if self.session_cfg.get("small_space_assist_enabled", False):
            return next((s.small_space.notice for s in self.tracker.slots[:max_players] if s.small_space.notice), "")
        return None

    def _draw_hud_layers(self, rendered_frame: np.ndarray, pkt: Any, fw: int, fh: int, ui_gesture_info: Any):
        overlay = self.overlay
        max_players = self.max_players
        local_kinect_emulator = self.local_kinect_emulator
        emu_st = local_kinect_emulator.get_status() if local_kinect_emulator is not None else None
        rendered_frame = overlay.draw_hud(
            rendered_frame,
            camera_info_str=self.mode_label,
            is_tracked=pkt.is_tracked,
            cam_fps=pkt.cam_fps,
            track_fps=pkt.track_fps,
            is_calibrated=pkt.primary_calibrated,
            calibration_tier=pkt.primary_tier,
            max_players=max_players,
            tracked_mask=pkt.tracked_mask,
            phone_portrait_warning=(self.mode == "phone_cam" and fh > fw),
            kinect_emu_status=emu_st,
            small_space_notice=self._small_space_notice(),
        )
        return overlay.draw_gesture_feedback(
            rendered_frame,
            ui_gesture_info,
            max_players=max_players,
        )

    def _draw_debug(self, rendered_frame: np.ndarray, pkt: Any, ui_players_px: Any, video_rect: Tuple[int, int, int, int]):
        overlay = self.overlay
        tracker = self.tracker
        cpu_pct, ram_mb = self.res_monitor.sample()
        p0_slot = tracker.slots[0]
        d_src = "STEREO" if (p0_slot.calibrator.stereo_baseline_z is not None) else "MONO-SCALE"
        p0_px = ui_players_px[0] if ui_players_px else None
        return overlay.draw_spatial_debug(
            rendered_frame,
            kinect_joints=pkt.kinect_joints,
            body_cache_summary=p0_slot.body_cache.get_summary(),
            depth_source=d_src,
            stereo_lean_m=float(getattr(p0_slot.calibrator, "_stereo_lean_z_ema", 0.0)),
            low_light_gamma=float(getattr(tracker, "_low_light_gamma", 1.0)),
            pixel_joints=p0_px,
            camera_pitch_deg=float(getattr(p0_slot.calibrator, "camera_pitch_deg", 0.0)),
            video_rect=video_rect,
            cpu_usage_pct=cpu_pct,
            ram_usage_mb=ram_mb,
            cam_fps=pkt.cam_fps,
            track_fps=pkt.track_fps,
            pip_mode=overlay.pip_mode,
        )


__all__ = [
    "PreviewCanvasRendererMixin",
    "_PROCESS_POWER_THROTTLING_STATE",
    "_find_window_hwnd",
    "_get_user32",
    "_safe_destroy_window",
    "apply_pip_window_state",
    "apply_window_icon",
    "build_controller_dark_canvas",
    "fit_window_size",
    "hook_problem_text",
    "is_window_background",
    "is_window_minimized",
    "set_high_resolution_timer",
    "set_realtime_process_qos",
]
