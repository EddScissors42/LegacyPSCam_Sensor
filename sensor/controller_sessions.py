"""
Motion Controller Tracking Sessions (DualShock 4 HID & Smartphone Wi-Fi IMU -> PS Move ZCM2).

Extracted from `sensor.tracking_session` so non-optical PlayStation Move ZCM2
controller loops, auto-reconnect backoff, and controller HUD windows remain
decoupled from the multi-core camera/pose pipeline.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Optional

import cv2

from sensor.preview_window import (
    _safe_destroy_window,
    apply_window_icon,
    build_controller_dark_canvas,
    hook_problem_text,
    set_high_resolution_timer,
    set_realtime_process_qos,
)
from sensor.session_telemetry import _note_failure, _safe_log_throttled


class _DS4AutoReconnect:
    """Reconnects a dropped DualShock 4 during a session, off-thread, with 1-8 s backoff."""

    def __init__(self, ds4, clock=time.monotonic) -> None:
        self._ds4 = ds4
        self._clock = clock
        self._thread: Optional[threading.Thread] = None
        self._backoff_s = 1.0
        self._next_ts = 0.0
        self._closed = threading.Event()

    def poll(self) -> bool:
        """Call once per loop. Returns True when a reconnect attempt was started."""
        if self._ds4.is_connected:
            self._backoff_s = 1.0
            self._next_ts = 0.0
            return False
        now = self._clock()
        if self._closed.is_set() or now < self._next_ts or (self._thread is not None and self._thread.is_alive()):
            return False
        self._next_ts = now + self._backoff_s
        self._backoff_s = min(8.0, self._backoff_s * 2.0)
        self._thread = threading.Thread(target=self._attempt, daemon=True, name="DS4AutoReconnect")
        self._thread.start()
        return True

    def _attempt(self) -> None:
        try:
            if self._ds4.connect(permissive=self._ds4.permissive_mode) and not self._closed.is_set():
                self._ds4.set_psmove_streaming(True)
                print("[INFO] DualShock 4 reconnected automatically.")
        except Exception as exc:
            print(f"[WARN] DualShock 4 auto-reconnect failed: {exc}")
            _safe_log_throttled(
                None, "ds4_autoreconnect_err", "WARN", "DS4", f"DualShock 4 auto-reconnect failed: {exc}"
            )

    def close(self) -> None:
        self._closed.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


def _stop_controller_telemetry(
    session_logger: Any,
    t_start: float,
    samples_count: int,
    rumble_samples: int,
    peak_rumble_game: int,
    peak_rumble_ctrl: int,
    source_key: str,
) -> None:
    """Flushes controller session telemetry CSV with summary stats, logging any failure safely."""
    try:
        dur = round(time.time() - t_start, 2)
        session_logger.stop_telemetry_tracking({
            "duration_s": dur,
            "samples_count": samples_count,
            "avg_hz": round(samples_count / max(1.0, dur), 1),
            "rumble_samples": rumble_samples,
            "rumble_peak_game": peak_rumble_game,
            "rumble_peak_ctrl": peak_rumble_ctrl,
        })
    except Exception as exc:
        _safe_log_throttled(
            session_logger,
            f"telemetry_stop_{source_key}_err",
            "WARN",
            "TELEMETRY",
            f"Failed to stop {source_key} telemetry tracking: {exc}",
        )


def run_ds4_tracking_session(
    config: dict,
    on_close_callback: Optional[Callable[[], None]] = None,
    stop_event: Optional[threading.Event] = None,
    headless: bool = False,
) -> bool:
    """
    Dedicated motion tracking loop for the Sony DualShock 4 controller over Bluetooth/USB.
    Streams 6-axis physical IMU (accelerometer + gyroscope) and button inputs directly into
    Just Dance PC via the in-memory PlayStation Move (ZCM2) HID emulator, syncs sphere RGB
    color & rumble back to the DualShock 4 Light Bar, and handles hotkeys ([Q] Quit, [R] Reconnect).
    """
    from sensor.ds4_controller import get_ds4_controller
    from sensor.kinect_emulator import get_kinect_emulator
    from sensor.psmove_shared_memory import get_psmove_bridge
    from sensor.session_logger import get_session_logger
    from skalitz.engine.gpu_accelerator import get_gpu_accelerator
    from skalitz.overlay import TrackingOverlay

    ds4 = get_ds4_controller()
    ds4.permissive_mode = bool(config.get("ds4_permissive_mode", True))
    ds4.sync_lightbar = bool(config.get("ds4_sync_lightbar", True))
    if not ds4.is_connected:
        ds4.connect(permissive=ds4.permissive_mode)

    hand = str(config.get("ds4_hand", "right")).lower()
    sens = float(config.get("ds4_sensitivity", 1.0))
    ds4.hand = hand
    ds4.sensitivity = sens

    # Ensure in-memory emulator daemon is running so LegacyMove.dll / LegacyMove_x64.dll attaches
    local_emulator = get_kinect_emulator(config)
    started_emulator_locally = not bool(getattr(local_emulator, "_running", False))
    local_emulator.enabled = True
    local_emulator.start()

    session_logger = get_session_logger()
    gpu_accel = get_gpu_accelerator()
    gpu_accel.configure(bool(config.get("gpu_acceleration_enabled", False)))
    gpu_accel.reset_session_stats()
    session_logger.log_gpu_diagnostics(
        gpu_accel.get_telemetry_snapshot(),
        event_label="Tracking Session GPU Init",
    )

    psmove_bridge = get_psmove_bridge()
    ds4.set_psmove_streaming(True)

    set_high_resolution_timer(True)
    set_realtime_process_qos(True)

    overlay = TrackingOverlay(show_hud=True)

    window_name = "Legacy PSCam Sensor — DualShock 4 (PS Move)"
    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
        cv2.resizeWindow(window_name, 720, 480)
        apply_window_icon(window_name)

    print("\n==========================================")
    print("  STARTING DUALSHOCK 4 -> PS MOVE (ZCM2) SESSION")
    print(f"  Hand: {hand.upper()} | Sensitivity: {sens:.2f}x | LightBar Sync: {ds4.sync_lightbar}")
    print(
        f"  Connected: {ds4.is_connected} | Polling: {ds4.state.sample_rate_hz:.0f} Hz | "
        f"Battery: {ds4.state.battery_pct}%"
    )
    print("==========================================\n")

    dark_bg = build_controller_dark_canvas(640, 480)
    action_toast = ""
    toast_until = 0.0

    t_start_ds4 = time.time()
    ds4_samples_count = 0
    ds4_rumble_samples = 0
    ds4_peak_rumble_game = 0
    ds4_peak_rumble_ctrl = 0
    auto_reconnect = _DS4AutoReconnect(ds4)

    try:
        conn_str = "USB" if ds4.is_usb else "Bluetooth"
        ds4_summary = f"{ds4.state.controller_name} ({conn_str}), PS Move ZCM2, Hand: {hand}, Sens: {sens}x"
        session_logger.map_active_controller(
            controller_type="ds4",
            name=ds4.state.controller_name,
            details=ds4_summary,
        )
        session_logger.start_telemetry_tracking(
            source="ds4",
            song_name="DanceSession",
            coach_id=0,
            config_summary=ds4_summary,
        )
    except Exception as exc:
        _safe_log_throttled(
            session_logger, "telemetry_ds4_start_err", "WARN", "TELEMETRY", f"DS4 telemetry init error: {exc}"
        )

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break

            auto_reconnect.poll()
            st = ds4.state
            ax, ay, az = st.accel_g
            tot_g = math.sqrt(ax * ax + ay * ay + az * az)

            emu_st = local_emulator.get_status()
            attached_game_name = str(emu_st.get("game_name") or "").strip().lower()
            is_legacy_2018 = bool(attached_game_name) and ("lab" not in attached_game_name)
            ds4.set_psmove_legacy2018_buttons(is_legacy_2018)
            if st.psmove_game_connected:
                game_lbl = emu_st.get("game_name") or "Just Dance"
                psmove_status = f"Linked ({game_lbl})"
                psmove_connected = True
            elif emu_st.get("psmove_hooked"):
                psmove_status = "Ready (Waiting Slot)"
                psmove_connected = False
            elif emu_st.get("connected"):
                psmove_status = "Game Hooked"
                psmove_connected = False
            else:
                psmove_status = hook_problem_text(emu_st.get("last_error_code")) or "Waiting for Game..."
                psmove_connected = False

            ds4_samples_count += 1
            rumble_game = int(getattr(st, "psmove_rumble", 0))
            rumble_ctrl = int(getattr(st, "psmove_rumble_applied", 0))
            if rumble_game > 0 or rumble_ctrl > 0:
                ds4_rumble_samples += 1
                if rumble_game > ds4_peak_rumble_game:
                    ds4_peak_rumble_game = rumble_game
                if rumble_ctrl > ds4_peak_rumble_ctrl:
                    ds4_peak_rumble_ctrl = rumble_ctrl
            ds4_fb_str = f"rumble={rumble_game}/{rumble_ctrl}" if (rumble_game > 0 or rumble_ctrl > 0) else ""
            ds4_active_btns = [k for k, v in st.buttons.items() if v]
            ds4_btn_csv = "+".join(ds4_active_btns) if ds4_active_btns else ""
            try:
                session_logger.record_telemetry_sample(
                    ts_ms=int(time.time() * 1000),
                    source="ds4",
                    song_name=None,
                    coach_id=0,
                    is_tracked=ds4.is_connected,
                    ax=ax,
                    ay=ay,
                    az=az,
                    speed_mps=0.0,
                    cam_fps=st.sample_rate_hz,
                    game_feedback=ds4_fb_str,
                    btn_override=ds4_btn_csv,
                    rumble_game=rumble_game,
                    rumble_ctrl=rumble_ctrl,
                )
            except Exception as exc:
                _safe_log_throttled(
                    session_logger, "telemetry_ds4_err", "WARN", "TELEMETRY", f"DS4 telemetry sample error: {exc}"
                )

            if headless:
                if stop_event is not None:
                    stop_event.wait(0.016)
                else:
                    time.sleep(0.016)
                continue

            frame = dark_bg.copy()
            now_ts = time.time()
            current_toast = action_toast if now_ts < toast_until else None

            frame = overlay.draw_controller_hud(
                frame=frame,
                controller_name=st.controller_name,
                conn_type="USB" if ds4.is_usb else "Bluetooth",
                hand=hand,
                sens=sens,
                sample_rate_hz=st.sample_rate_hz,
                battery_pct=st.battery_pct,
                is_charging=st.is_charging,
                is_connected=ds4.is_connected,
                imu_frozen=st.imu_frozen,
                psmove_status=psmove_status,
                psmove_connected=psmove_connected,
                sphere_rgb=st.psmove_sphere_rgb,
                tot_g=tot_g,
                action_toast=current_toast,
                accel_axes=(ax, ay, az),
                gyro_axes=st.gyro,
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(16) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                print("[INFO] DualShock 4 tracking session terminated by user ([Q] key).")
                break
            elif key in (ord("h"), ord("H")):
                overlay.toggle_hud()
            elif key in (ord("d"), ord("D")):
                dbg_on = overlay.toggle_debug()
                print(f"[INFO] Spatial debug overlay toggled to: {dbg_on}")
            elif key in (ord("r"), ord("R")):
                print("[INFO] Reconnecting DualShock 4 controller ([R] key)...")
                action_toast = "Reconnecting DualShock 4..."
                toast_until = time.time() + 2.0
                ds4.disconnect()
                time.sleep(0.15)
                success = ds4.connect(permissive=ds4.permissive_mode)
                if success:
                    ds4.set_psmove_streaming(True)
                    ds4.trigger_rumble(small=160, large=100, duration_sec=0.25)
                    action_toast = "DualShock 4 Reconnected"
                    toast_until = time.time() + 1.8
                    print("[INFO] DualShock 4 reconnected successfully!")
                else:
                    action_toast = "[!] Reconnect Failed — Check Bluetooth/USB"
                    toast_until = time.time() + 2.0
                    print("[WARN] Failed to reconnect DualShock 4.")

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    except Exception as exc:
        _note_failure("DS4", "Exception in DualShock 4 tracking loop", exc)
    finally:
        auto_reconnect.close()
        ds4.set_psmove_legacy2018_buttons(False)
        ds4.set_psmove_streaming(False)
        psmove_bridge.write_inactive()
        set_realtime_process_qos(False)
        set_high_resolution_timer(False)
        _stop_controller_telemetry(
            session_logger,
            t_start_ds4,
            ds4_samples_count,
            ds4_rumble_samples,
            ds4_peak_rumble_game,
            ds4_peak_rumble_ctrl,
            "ds4",
        )
        if local_emulator is not None and started_emulator_locally:
            local_emulator.stop()
        _safe_destroy_window(window_name)
        print("[INFO] DualShock 4 tracking session ended.")
        if on_close_callback:
            on_close_callback()

    return True


def run_phone_controller_session(
    config: dict,
    on_close_callback: Optional[Callable[[], None]] = None,
    stop_event: Optional[threading.Event] = None,
    headless: bool = False,
) -> bool:
    """
    Dedicated motion controller session for iPhone (Safari) / Android (Chrome) Phone Controller.
    Streams 6-axis smartphone IMU + virtual buttons over HTTPS/WSS directly into Just Dance PC
    via the native PlayStation Move (ZCM2) HID emulator (`LegacyMove.dll` / `LegacyMove_x64.dll`),
    syncing live Player Color RGB & vibration feedback back to the phone screen.
    """
    from sensor.kinect_emulator import get_kinect_emulator
    from sensor.phone_controller import get_phone_controller_server
    from sensor.session_logger import get_session_logger

    port = int(config.get("phone_ctrl_port", 8444))
    sens = float(config.get("phone_ctrl_sensitivity", 1.0))
    sync_fb = bool(config.get("phone_ctrl_sync_feedback", True))

    srv = get_phone_controller_server(port=port)
    srv.sensitivity = sens
    srv.sync_feedback = sync_fb
    if not srv.running:
        srv.start()

    local_emulator = get_kinect_emulator(config)
    started_emulator_locally = not bool(getattr(local_emulator, "_running", False))
    local_emulator.enabled = True
    local_emulator.start()

    srv.start_psmove_streaming()

    set_high_resolution_timer(True)
    set_realtime_process_qos(True)

    window_name = "Legacy PSCam Sensor — Phone Controller (PS Move)"
    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
        cv2.resizeWindow(window_name, 720, 480)
        apply_window_icon(window_name)

    dark_bg = build_controller_dark_canvas(640, 480)
    session_logger = get_session_logger()
    t_start = time.time()
    samples_count = 0
    phone_rumble_samples = 0
    phone_peak_rumble_game = 0
    phone_peak_rumble_ctrl = 0

    try:
        st0 = srv.get_status()
        summary = (
            f"Phone Controller ({st0.get('device_name', 'Smartphone')}, "
            f"{st0.get('platform', 'mobile')}), PS Move ZCM2, Sens: {sens}x"
        )
        session_logger.map_active_controller(
            controller_type="phone_ctrl",
            name=f"Phone Controller ({st0.get('device_name', 'Smartphone')})",
            details=summary,
        )
        session_logger.start_telemetry_tracking(
            source="phone_ctrl",
            song_name="DanceSession",
            coach_id=0,
            config_summary=summary,
        )
    except Exception as exc:
        _safe_log_throttled(
            session_logger,
            "telemetry_phone_ctrl_start_err",
            "WARN",
            "TELEMETRY",
            f"Phone Controller telemetry init error: {exc}",
        )

    print("\n==========================================")
    print("  STARTING PHONE CONTROLLER -> PS MOVE (ZCM2) SESSION")
    print(f"  Sensitivity: {sens:.2f}x | Color/Rumble Sync: {sync_fb}")
    print("==========================================\n")

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break

            st = srv.get_status()
            ax, ay, az = st.get("accel_g", (0.0, 1.0, 0.0))

            emu_st = local_emulator.get_status()
            if emu_st.get("psmove_hooked"):
                game_lbl = emu_st.get("game_name") or "Just Dance"
                psmove_status = f"Linked ({game_lbl})"
            elif emu_st.get("connected"):
                psmove_status = "Game Hooked"
            else:
                psmove_status = hook_problem_text(emu_st.get("last_error_code")) or "Waiting for Game..."

            samples_count += 1
            active_btns = st.get("buttons", [])
            btn_csv = "+".join(active_btns) if active_btns else ""
            is_active_trk = bool((st["connected"] and st["sensors_active"]) or st.get("recently_active", False))
            rumble_game = int(st.get("rumble_game", st.get("rumble", 0)))
            rumble_ctrl = int(st.get("rumble_ctrl", 0))
            if rumble_game > 0 or rumble_ctrl > 0:
                phone_rumble_samples += 1
                if rumble_game > phone_peak_rumble_game:
                    phone_peak_rumble_game = rumble_game
                if rumble_ctrl > phone_peak_rumble_ctrl:
                    phone_peak_rumble_ctrl = rumble_ctrl
            phone_fb_parts = []
            if st.get("in_song"):
                phone_fb_parts.append("in_song=1")
            if rumble_game > 0 or rumble_ctrl > 0:
                phone_fb_parts.append(f"rumble={rumble_game}/{rumble_ctrl}")
            phone_fb_str = ";".join(phone_fb_parts)
            try:
                session_logger.record_telemetry_sample(
                    ts_ms=int(time.time() * 1000),
                    source="phone_ctrl",
                    song_name=None,
                    coach_id=0,
                    is_tracked=is_active_trk,
                    ax=ax,
                    ay=ay,
                    az=az,
                    speed_mps=0.0,
                    cam_fps=float(st["hz"]),
                    game_feedback=phone_fb_str,
                    btn_override=btn_csv,
                    rumble_game=rumble_game,
                    rumble_ctrl=rumble_ctrl,
                )
            except Exception as exc:
                _safe_log_throttled(
                    session_logger,
                    "telemetry_phone_ctrl_err",
                    "WARN",
                    "TELEMETRY",
                    f"Phone Controller telemetry error: {exc}",
                )

            if headless:
                if stop_event is not None:
                    stop_event.wait(0.016)
                else:
                    time.sleep(0.016)
                continue

            canvas = dark_bg.copy()
            slots_st = st.get("slots") or []
            conn_cnt = int(st.get("connected_count", 0))
            cv2.putText(
                canvas,
                f"PHONE CONTROLLER ({conn_cnt}/4 PLAYERS)",
                (125, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (240, 244, 250),
                2,
                cv2.LINE_AA,
            )

            xs = (100, 246, 394, 540)
            for idx, cx in enumerate(xs):
                sst = slots_st[idx] if idx < len(slots_st) else {}
                is_c = bool(sst.get("connected"))
                is_r = bool(sst.get("reconnecting"))
                r_c, g_c, b_c = sst.get("rgb", (0, 112, 209)) if (is_c or is_r) else (52, 62, 82)
                cv2.circle(canvas, (cx, 175), 38, (b_c, g_c, r_c), -1 if is_c else 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, 175), 40, (235, 240, 248) if is_c else (90, 102, 124), 2, cv2.LINE_AA)
                lbl = f"P{idx + 1}"
                cv2.putText(
                    canvas,
                    lbl,
                    (cx - 16, 183),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (255, 255, 255) if is_c else (150, 162, 180),
                    2,
                    cv2.LINE_AA,
                )
                sub_lbl = (
                    f"{sst.get('hz', 0):.0f} Hz"
                    if is_c and sst.get("sensors_active")
                    else ("Reconn..." if is_r else ("Allow..." if is_c else "Empty"))
                )
                cv2.putText(
                    canvas,
                    sub_lbl,
                    (cx - 28, 242),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (140, 225, 165) if is_c else (130, 144, 166),
                    1,
                    cv2.LINE_AA,
                )

            cv2.putText(
                canvas,
                f"Game Link: {psmove_status}",
                (175, 315),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (200, 212, 228),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "Press [Q] or [ESC] to stop controller session",
                (150, 440),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (140, 154, 175),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(16) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    except Exception as exc:
        _note_failure("PHONE", "Exception in Phone Controller loop", exc)
    finally:
        srv.stop_psmove_streaming()
        set_realtime_process_qos(False)
        set_high_resolution_timer(False)
        _stop_controller_telemetry(
            session_logger,
            t_start,
            samples_count,
            phone_rumble_samples,
            phone_peak_rumble_game,
            phone_peak_rumble_ctrl,
            "phone_ctrl",
        )
        if local_emulator is not None and started_emulator_locally:
            local_emulator.stop()
        if not headless:
            _safe_destroy_window(window_name)
        print("[INFO] Phone Controller session ended.")
        if on_close_callback:
            on_close_callback()

    return True


__all__ = [
    "_DS4AutoReconnect",
    "run_ds4_tracking_session",
    "run_phone_controller_session",
]
