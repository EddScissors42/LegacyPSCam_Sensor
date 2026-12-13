"""
Smartphone Motion Controller WebApp Server (PlayStation Move ZCM2 Bridge) for Legacy PSCam Sensor.

Allows any iPhone (iOS Safari) or Android (Chrome) smartphone on the local Wi-Fi network
to act as a wireless 6-axis motion controller for Just Dance PC (Legacy Lab & Legacy 2018)
without installing any app or dealing with iOS 7-day sideloading renewals.

Architecture:
  1. Single-port auto-detecting HTTP/HTTPS + RFC 6455 WS/WSS server (reuses SelfSignedTLSManager
     & QRCodeGenerator so iOS Safari's mandatory HTTPS DeviceMotionEvent.requestPermission() works).
  2. Receives 60-100 Hz 6-axis IMU packets (`ax, ay, az` in G, `gx, gy, gz` in rad/s) and virtual
     controller buttons (`r1/move, r2/trigger, cross, circle, triangle, square, options, share, ps`).
  3. Applies resting gyro zero-bias calibration + 22 Hz anti-aliasing LPF and streams directly into
     `Local\\LegacyPSMoveState` (PSMoveSharedMemory, PSM1 128B) for `LegacyMove.dll` / `LegacyMove_x64.dll`.
  4. Pushes live Just Dance Player Color RGB & Gold Move vibration feedback back to the phone over WSS.
"""
from __future__ import annotations

import base64
from collections import deque
import hashlib
import json
import math
import secrets
import socket
import ssl
import struct
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

from sensor.phone_camera import PhoneCameraServer, load_webapp_html
from sensor.psmove_shared_memory import (
    PSMOVE_ACCEL_COUNTS_PER_G,
    PSMOVE_BTN_CIRCLE,
    PSMOVE_BTN_CROSS,
    PSMOVE_BTN_MOVE,
    PSMOVE_BTN_SQUARE,
    PSMOVE_BTN_START,
    PSMOVE_BTN_TRIANGLE,
    PSMOVE_BTN_TRIGGER,
    PSMOVE_GYRO_COUNTS_PER_RAD_S,
    PSMoveSharedMemory,
    buttons_dict_to_psmove_mask,
    encode_psmove_battery,
)
from sensor.qr_encoder import QRCodeGenerator
from sensor.tls_manager import SelfSignedTLSManager


_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_PHONE_CTRL_FIREWALL_RULE_NAME = "Legacy PSCam Sensor (Phone Controller)"
_VALID_CONTROLLER_BUTTONS = frozenset(
    ("r1", "r2", "cross", "circle", "triangle", "square", "share", "options", "ps", "select", "start", "l1")
)
_FLICK_DIRECTIONS = frozenset(("up", "down", "left", "right"))
_NATIVE_ACTION_BUTTON_MASKS: Dict[str, int] = {
    "select": PSMOVE_BTN_CROSS | PSMOVE_BTN_MOVE,
    "enter": PSMOVE_BTN_CROSS | PSMOVE_BTN_MOVE,
    "back": PSMOVE_BTN_CIRCLE,
    "backspace": PSMOVE_BTN_CIRCLE,
    "filters": PSMOVE_BTN_TRIANGLE,
    "shift": PSMOVE_BTN_TRIANGLE,
    "triangle": PSMOVE_BTN_TRIANGLE,
    "friends": PSMOVE_BTN_SQUARE,
    "square": PSMOVE_BTN_SQUARE,
    "start": PSMOVE_BTN_START,
    "pause": PSMOVE_BTN_START,
}
_VALID_NAV_ACTIONS = _FLICK_DIRECTIONS | frozenset(_NATIVE_ACTION_BUTTON_MASKS.keys())

# Empirically calibrated 1-step synthetic PS Move ZCM2 Hold-T + Flick parameters
# Uses high-precision timing so Windows' 15.6 ms sleep quantum never stretches latency.
_FLICK_PRE_HOLD_S = 0.010
_FLICK_SWEEP_S = 0.048
_FLICK_ANGLE_RAD = 0.48
_FLICK_POST_IDLE_S = 0.020
_ACTION_TAP_HOLD_S = 0.090
_ACTION_TAP_IDLE_S = 0.020


def _precise_wait(seconds: float) -> None:
    """Short high-precision wait avoiding Windows 15.6 ms timer quantization during flicks."""
    target = time.perf_counter() + float(seconds)
    while True:
        rem = target - time.perf_counter()
        if rem <= 0.0:
            return
        if rem > 0.016:
            time.sleep(0.001)
        else:
            time.sleep(0)

_FALLBACK_PHONE_CTRL_HTML = (
    "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
    "<title>Legacy PSCam Sensor — Phone Controller</title></head>"
    "<body><h1>Legacy PSCam — Phone Controller</h1>"
    "<button id='btnEnable'>Enable Motion Sensors</button>"
    "</body></html>"
)

_FALLBACK_EXPIRED_HTML = (
    "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
    "<title>Legacy PSCam Sensor — Session Expired</title></head>"
    "<body><h1>Pairing Session Expired</h1>"
    "<p>Please scan the current QR Code on your PC to connect your phone controller.</p></body></html>"
)


def _clamp_i16(val: float) -> int:
    iv = int(round(val))
    if iv > 32767:
        return 32767
    if iv < -32767:
        return -32767
    return iv


def phone_imu_to_psmove_counts(
    accel_g: Tuple[float, float, float],
    gyro_rad_s: Tuple[float, float, float],
    sensitivity: float = 1.0,
    tilt_pitch_rad: float = 0.0,
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Converts normalized upright-portrait smartphone IMU readings (G and rad/s) directly into
    PlayStation Move ZCM2 16-bit sensor counts (4400 counts/G, 1015 counts/(rad/s)).

    Expected normalized smartphone convention (enforced in phone_controller.html for both iOS & Android):
      - +X: right across screen
      - +Y: up along top edge of phone (resting upright gravity = +1.0 G)
      - +Z: out of screen toward the dancer

    When `tilt_pitch_rad` is non-zero (latched on Hold-T menu navigation when the user tilts
    the phone face-up to read the screen), applies an exact proper 3D rotation (-tilt_pitch_rad
    around +X, det = +1) so the user's comfortable holding angle aligns with the upright
    PS Move ZCM2 reference (+Y = +1.0 G) while preserving all subsequent left/right/up/down flicks.
    """
    sens = max(0.25, min(2.5, float(sensitivity)))
    ax, ay, az = float(accel_g[0]), float(accel_g[1]), float(accel_g[2])
    gx, gy, gz = float(gyro_rad_s[0]) * sens, float(gyro_rad_s[1]) * sens, float(gyro_rad_s[2]) * sens

    if abs(tilt_pitch_rad) > 1e-4:
        c = math.cos(tilt_pitch_rad)
        s = math.sin(tilt_pitch_rad)
        ay, az = (ay * c + az * s), (-ay * s + az * c)
        gy, gz = (gy * c + gz * s), (-gy * s + gz * c)

    # Apply sensitivity to dynamic linear acceleration while preserving 1G static gravity vector
    g_norm = math.sqrt(ax * ax + ay * ay + az * az)
    if g_norm > 0.15 and abs(sens - 1.0) > 1e-3:
        # Scale excess above 1G gently so gravity orientation stays accurate while energetic swings pop
        scale = 1.0 + (sens - 1.0) * 0.65
        ax *= scale
        ay *= scale
        az *= scale

    acc_counts = (
        _clamp_i16(ax * PSMOVE_ACCEL_COUNTS_PER_G),
        _clamp_i16(ay * PSMOVE_ACCEL_COUNTS_PER_G),
        _clamp_i16(az * PSMOVE_ACCEL_COUNTS_PER_G),
    )
    gyro_counts = (
        _clamp_i16(gx * PSMOVE_GYRO_COUNTS_PER_RAD_S),
        _clamp_i16(gy * PSMOVE_GYRO_COUNTS_PER_RAD_S),
        _clamp_i16(gz * PSMOVE_GYRO_COUNTS_PER_RAD_S),
    )
    return acc_counts, gyro_counts


def compute_synthetic_flick_frame(
    direction: str,
    progress: float,
    angle_rad: float = _FLICK_ANGLE_RAD,
    dur_s: float = _FLICK_SWEEP_S,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """
    Computes a physically consistent 3D (accel_g, gyro_rad_s) sample for a pure PS Move ZCM2
    synthetic `Hold T + Flick` menu navigation impulse at normalized progress `u` in [0, 1].

    Empirically verified axes for Just Dance PC (Legacy Lab & Legacy 2018):
      - up    : +gx pitch (ay = cos(theta), az = -sin(theta))
      - down  : -gx pitch (ay = cos(theta), az = +sin(theta))
      - left  : +gz roll  (ax = +sin(theta), ay = cos(theta))
      - right : -gz roll  (ax = -sin(theta), ay = cos(theta))
    """
    u = max(0.0, min(1.0, float(progress)))
    dur = max(0.01, float(dur_s))
    omega_peak = (math.pi * 0.5) * float(angle_rad) / dur
    d = str(direction).strip().lower()

    sign = 1.0 if d in ("up", "left") else -1.0
    omega = sign * omega_peak * math.sin(math.pi * u)
    theta = sign * float(angle_rad) * 0.5 * (1.0 - math.cos(math.pi * u))

    if d in ("up", "down"):
        return (0.0, math.cos(theta), -math.sin(theta)), (omega, 0.0, 0.0)
    if d in ("left", "right"):
        return (math.sin(theta), math.cos(theta), 0.0), (0.0, 0.0, omega)
    return (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)


def normalize_player_rgb(
    rgb: Tuple[int, int, int],
    fallback: Tuple[int, int, int] = (0, 112, 209),
) -> Tuple[int, int, int]:
    """
    Normalizes a dimmed PS Move sphere RGB color (e.g. menu 25% `(63, 45, 0)` or beat-low 10%
    `(25, 18, 0)`) to full-brightness player hue `(255, 180, 0)` for crisp UI outlines.
    """
    r = max(0, min(255, int(rgb[0])))
    g = max(0, min(255, int(rgb[1])))
    b = max(0, min(255, int(rgb[2])))
    peak = max(r, g, b)
    if peak < 12:
        return fallback
    scale = 255.0 / float(peak)
    return (
        min(255, int(round(r * scale))),
        min(255, int(round(g * scale))),
        min(255, int(round(b * scale))),
    )


class _SongBeatDetector:
    """
    Detects active song playback in Just Dance PC purely from the PS Move sphere RGB feedback
    channel (`Local\\LegacyPSMoveState`).

    Observed hardware/game contract in Legacy Lab:
      - Menu / Pause / Results: static dim player color (~25% brightness, e.g. `(63, 45, 0)`).
      - Active song playback: rhythmic BPM LED flashing alternating between ~100% brightness
        (e.g. `(255, 180, 0)` for ~120 ms) and ~10% brightness (`(25, 18, 0)`) on every beat.
      - Song pause/exit: returns immediately to static ~25% menu brightness.
    """

    DEFAULT_PLAYER_RGB: Tuple[int, int, int] = (0, 112, 209)

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.in_song: bool = False
        self.player_rgb: Tuple[int, int, int] = self.DEFAULT_PLAYER_RGB
        self._last_lum: int = -1
        self._min_since_peak: int = 255
        self._last_change_t: float = 0.0
        self._last_beat_t: float = 0.0
        self._consec_beats: int = 0

    def update(
        self,
        rgb: Tuple[int, int, int],
        now_s: float,
    ) -> Tuple[bool, bool, Tuple[int, int, int]]:
        """
        Feeds a new `(r, g, b)` sample at timestamp `now_s`.
        Returns `(in_song, beat_hit, normalized_player_rgb)`.
        """
        r = max(0, min(255, int(rgb[0])))
        g = max(0, min(255, int(rgb[1])))
        b = max(0, min(255, int(rgb[2])))
        lum = max(r, g, b)
        if lum >= 12:
            self.player_rgb = normalize_player_rgb((r, g, b), fallback=self.player_rgb)

        if self._last_lum < 0:
            self._last_lum = lum
            self._min_since_peak = lum
            self._last_change_t = now_s
            return self.in_song, False, self.player_rgb

        if abs(lum - self._last_lum) >= 6:
            self._last_change_t = now_s
        self._last_lum = lum

        if lum < self._min_since_peak:
            self._min_since_peak = lum

        beat_hit = False
        if (
            lum >= 145
            and (lum - self._min_since_peak) >= 85
            and (self._last_beat_t <= 0.0 or (now_s - self._last_beat_t) >= 0.18)
        ):
            beat_hit = True
            dt = (now_s - self._last_beat_t) if self._last_beat_t > 0.0 else 0.0
            if 0.20 <= dt <= 1.55:
                self._consec_beats += 1
            else:
                self._consec_beats = 1
            self._last_beat_t = now_s
            self._min_since_peak = lum
            if self._consec_beats >= 2:
                self.in_song = True

        if self.in_song:
            since_beat = now_s - self._last_beat_t
            since_change = now_s - self._last_change_t
            # Fast unlock when LED jumps back to static ~25% menu level (e.g. pressing Pause)
            if 38 <= lum <= 135 and since_change >= 0.65 and since_beat >= 0.65:
                self.in_song = False
                self._consec_beats = 0
            # Fallback unlock when no beat flash arrives for 1.65s (song ended / faded out)
            elif since_beat >= 1.65:
                self.in_song = False
                self._consec_beats = 0
        elif self._last_beat_t > 0.0 and (now_s - self._last_beat_t) >= 1.65:
            self._consec_beats = 0

        return self.in_song, beat_hit, self.player_rgb


class _PhoneIMULowPass:
    """Lightweight 1st-order anti-aliasing low-pass filter (~22 Hz) for phone 6-axis IMU."""

    def __init__(self, fc_accel: float = 22.0, fc_gyro: float = 24.0) -> None:
        self.fc_accel = float(fc_accel)
        self.fc_gyro = float(fc_gyro)
        self.reset()

    def reset(self) -> None:
        self._ax = 0.0
        self._ay = 1.0
        self._az = 0.0
        self._gx = 0.0
        self._gy = 0.0
        self._gz = 0.0
        self._last_t: Optional[float] = None

    def update(
        self,
        accel_g: Tuple[float, float, float],
        gyro_rad_s: Tuple[float, float, float],
        now_s: float,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        if self._last_t is None:
            self._ax, self._ay, self._az = accel_g
            self._gx, self._gy, self._gz = gyro_rad_s
            self._last_t = now_s
            return accel_g, gyro_rad_s
        dt = max(0.002, min(0.10, now_s - self._last_t))
        self._last_t = now_s

        rc_a = 1.0 / (2.0 * math.pi * self.fc_accel)
        alpha_a = dt / (rc_a + dt)
        self._ax += alpha_a * (accel_g[0] - self._ax)
        self._ay += alpha_a * (accel_g[1] - self._ay)
        self._az += alpha_a * (accel_g[2] - self._az)

        rc_g = 1.0 / (2.0 * math.pi * self.fc_gyro)
        alpha_g = dt / (rc_g + dt)
        self._gx += alpha_g * (gyro_rad_s[0] - self._gx)
        self._gy += alpha_g * (gyro_rad_s[1] - self._gy)
        self._gz += alpha_g * (gyro_rad_s[2] - self._gz)

        return (self._ax, self._ay, self._az), (self._gx, self._gy, self._gz)


class PhoneControllerServer:
    """
    Single-port auto-detecting HTTP/HTTPS & RFC 6455 WebSocket daemon server
    that turns any iOS/Android smartphone into a PlayStation Move ZCM2 motion controller.
    """

    def __init__(self, port: int = 8444) -> None:
        self.preferred_port = int(port)
        self.actual_port = int(port)
        self.selected_ip: Optional[str] = None
        self._tls_san_ips: List[str] = []
        self.running = False
        self._server_sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._feedback_thread: Optional[threading.Thread] = None
        self._macro_thread: Optional[threading.Thread] = None
        self._ssl_ctx: Optional[ssl.SSLContext] = None
        self._lock = threading.RLock()
        self._ws_send_lock = threading.Lock()
        self._conn_sem = threading.Semaphore(8)
        self._auth_fail_log: Dict[str, List[float]] = {}
        self._macro_queue: Deque[str] = deque(maxlen=6)
        self._macro_event = threading.Event()
        self._macro_active: bool = False

        # Pairing & connection state
        self.session_token: str = secrets.token_urlsafe(12)
        self._client_sock: Optional[socket.socket] = None
        self.is_client_connected: bool = False
        self.sensors_active: bool = False
        self.client_ip: str = ""
        self.client_device_name: str = "Smartphone"
        self.client_platform: str = "unknown"  # "ios", "android", "other"
        self.battery_pct: Optional[int] = None
        self.is_charging: bool = False

        # Controller settings
        self.sensitivity: float = 1.0
        self.sync_feedback: bool = True
        self.dark_mode: bool = False
        self._last_nav_key_ts: float = 0.0

        # Live IMU & button state
        self.latest_accel_g: Tuple[float, float, float] = (0.0, 1.0, 0.0)
        self.latest_gyro_rad_s: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.latest_buttons: Dict[str, bool] = {}
        self.latest_trigger: int = 0
        self.measured_hz: float = 0.0
        self._hz_counter: int = 0
        self._hz_last_time: float = time.perf_counter()
        self.last_packet_time: float = 0.0
        self.total_packets: int = 0

        # Resting gyro zero-bias & anti-aliasing LPF
        self._lpf = _PhoneIMULowPass()
        self._gyro_bias: List[float] = [0.0, 0.0, 0.0]
        self._gyro_bias_samples: List[Tuple[float, float, float]] = []
        self._gyro_bias_locked: bool = False

        # PlayStation Move ZCM2 Shared Memory bridge (active during controller session)
        self._psmove_streaming: bool = False
        self._psmove_shm: Optional[PSMoveSharedMemory] = None
        self._beat_detector = _SongBeatDetector()
        self.in_song: bool = False
        self._last_feedback_rgb: Tuple[int, int, int] = _SongBeatDetector.DEFAULT_PLAYER_RGB
        self._last_feedback_rumble: int = 0

    # --- LAN & Firewall helpers (reused from PhoneCameraServer) ---
    @classmethod
    def list_local_lan_ips(cls) -> List[Dict[str, Any]]:
        return PhoneCameraServer.list_local_lan_ips()

    @classmethod
    def check_windows_firewall_rule(cls, port: int) -> Dict[str, Any]:
        return PhoneCameraServer.check_windows_firewall_rule(
            port, rule_name=_PHONE_CTRL_FIREWALL_RULE_NAME
        )

    @classmethod
    def ensure_windows_firewall_rule(cls, port: int) -> Tuple[bool, str]:
        return PhoneCameraServer.ensure_windows_firewall_rule(
            port, rule_name=_PHONE_CTRL_FIREWALL_RULE_NAME
        )

    @classmethod
    def add_windows_firewall_rule(cls, port: int) -> Tuple[bool, str]:
        return cls.ensure_windows_firewall_rule(port)

    def set_preferred_ip(self, ip: Optional[str]) -> str:
        cleaned = str(ip or "").strip()
        with self._lock:
            self.selected_ip = cleaned if cleaned else None
        active_ip = self.get_active_ip()
        if self.running and active_ip and active_ip not in self._tls_san_ips:
            self._rebuild_ssl_context(active_ip)
        return active_ip

    def set_dark_mode(self, enabled: bool) -> None:
        """Synchronizes PC Light/Dark theme to the connected Phone Controller WebApp."""
        val = bool(enabled)
        with self._lock:
            self.dark_mode = val
        self.send_command({"cmd": "theme", "dark_mode": val})

    def get_active_ip(self) -> str:
        ranked = self.list_local_lan_ips()
        available_ips = [item["ip"] for item in ranked]
        with self._lock:
            pref = self.selected_ip
        if pref and pref in available_ips:
            return pref
        return available_ips[0] if available_ips else "127.0.0.1"

    def _rebuild_ssl_context(self, primary_ip: str, extra_ips: Optional[List[str]] = None) -> None:
        all_ips: List[str] = [primary_ip]
        if extra_ips:
            for ip in extra_ips:
                if ip and ip not in all_ips:
                    all_ips.append(ip)
        try:
            ctx = SelfSignedTLSManager.create_ssl_context(
                primary_ip, extra_ips=all_ips, service_name="phone_ctrl"
            )
            with self._lock:
                self._ssl_ctx = ctx
                self._tls_san_ips = list(all_ips)
        except Exception as e:
            print(f"[PHONE-CTRL] TLS initialization error (LAN cleartext disabled): {e}")
            with self._lock:
                self._ssl_ctx = None
                self._tls_san_ips = []

    def get_url(self) -> str:
        ip = self.get_active_ip()
        with self._lock:
            scheme = "https" if self._ssl_ctx is not None else "http"
            token = self.session_token
        return f"{scheme}://{ip}:{self.actual_port}/?t={token}"

    def generate_qr_matrix(self) -> List[List[bool]]:
        return QRCodeGenerator.encode_matrix(self.get_url())

    def regenerate_token(self) -> str:
        with self._lock:
            self.session_token = secrets.token_urlsafe(12)
            sock = self._client_sock
            self._client_sock = None
            self.is_client_connected = False
            self.sensors_active = False
        if sock is not None:
            try:
                # Notify client with custom close code 4401 so browser stops reconnecting
                self._ws_send_frame(sock, 0x08, struct.pack("!H", 4401) + b"Session expired")
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
        return self.get_url()

    # --- PlayStation Move ZCM2 Streaming Control ---
    def start_psmove_streaming(self, shm: Optional[PSMoveSharedMemory] = None) -> bool:
        """Starts writing incoming phone IMU + buttons into Local\\LegacyPSMoveState."""
        with self._lock:
            if shm is not None:
                self._psmove_shm = shm
            elif self._psmove_shm is None:
                self._psmove_shm = PSMoveSharedMemory()
            self._psmove_streaming = True
            self._lpf.reset()
            self._gyro_bias = [0.0, 0.0, 0.0]
            self._gyro_bias_samples.clear()
            self._gyro_bias_locked = False
            self._beat_detector.reset()
            self.in_song = False
            self._macro_queue.clear()
            self._macro_active = False
        if self._feedback_thread is None or not self._feedback_thread.is_alive():
            self._feedback_thread = threading.Thread(
                target=self._feedback_poll_loop, daemon=True, name="PhoneCtrlFeedbackThread"
            )
            self._feedback_thread.start()
        if self._macro_thread is None or not self._macro_thread.is_alive():
            self._macro_thread = threading.Thread(
                target=self._macro_worker_loop, daemon=True, name="PhoneCtrlMacroThread"
            )
            self._macro_thread.start()
        self.send_command({"cmd": "session", "active": True, "in_song": False})
        return True

    def stop_psmove_streaming(self) -> None:
        """Stops streaming to Local\\LegacyPSMoveState and marks controller disconnected."""
        with self._lock:
            self._psmove_streaming = False
            self.in_song = False
            self._macro_queue.clear()
            self._macro_active = False
            shm = self._psmove_shm
        self._macro_event.set()
        if shm is not None:
            try:
                shm.write_inactive()
            except Exception:
                pass
        self.send_command({"cmd": "session", "active": False, "in_song": False})

    def _enqueue_psmove_action(self, action: str) -> bool:
        """Queues a pure native PS Move ZCM2 flick or button macro (zero keyboard injection)."""
        act = str(action or "").strip().lower()
        if act not in _VALID_NAV_ACTIONS:
            return False
        with self._lock:
            if not self._psmove_streaming or self._psmove_shm is None:
                return False
            self._macro_queue.append(act)
            if self._macro_thread is None or not self._macro_thread.is_alive():
                self._macro_thread = threading.Thread(
                    target=self._macro_worker_loop, daemon=True, name="PhoneCtrlMacroThread"
                )
                self._macro_thread.start()
        self._macro_event.set()
        return True

    def _execute_psmove_action(self, action: str) -> None:
        """Executes one native PS Move synthetic Hold-T+Flick or button tap directly into SHM."""
        with self._lock:
            shm = self._psmove_shm
            streaming = self._psmove_streaming
            batt_code = encode_psmove_battery(
                self.battery_pct if self.battery_pct is not None else 100,
                is_charging=self.is_charging,
            )
            sens = self.sensitivity
        if not streaming or shm is None:
            return

        with self._lock:
            self._macro_active = True
        try:
            if action in _FLICK_DIRECTIONS:
                # Phase 1: Press T still in upright neutral pose (10 ms = 1 HID report to latch reference)
                neutral_acc = (0, int(round(PSMOVE_ACCEL_COUNTS_PER_G)), 0)
                t_end = time.perf_counter() + _FLICK_PRE_HOLD_S
                while self._psmove_streaming and time.perf_counter() < t_end:
                    shm.write_state(
                        active=True,
                        accel_counts=neutral_acc,
                        gyro_counts=(0, 0, 0),
                        buttons_mask=PSMOVE_BTN_TRIGGER,
                        trigger_analog=255,
                        battery_code=batt_code,
                    )
                    _precise_wait(0.004)

                # Phase 2: Fast 48 ms half-sine flick (accel + gyro consistent) with T held
                t0 = time.perf_counter()
                while self._psmove_streaming:
                    el = time.perf_counter() - t0
                    if el >= _FLICK_SWEEP_S:
                        break
                    acc_g, gyro_r = compute_synthetic_flick_frame(
                        action, el / _FLICK_SWEEP_S, angle_rad=_FLICK_ANGLE_RAD, dur_s=_FLICK_SWEEP_S
                    )
                    acc_c, gyro_c = phone_imu_to_psmove_counts(acc_g, gyro_r, sensitivity=1.0)
                    shm.write_state(
                        active=True,
                        accel_counts=acc_c,
                        gyro_counts=gyro_c,
                        buttons_mask=PSMOVE_BTN_TRIGGER,
                        trigger_analog=255,
                        battery_code=batt_code,
                    )
                    _precise_wait(0.004)

                # Phase 3: Instant T release + brief neutral rest so queued swipes never merge
                t_end = time.perf_counter() + _FLICK_POST_IDLE_S
                while self._psmove_streaming and time.perf_counter() < t_end:
                    shm.write_state(
                        active=True,
                        accel_counts=neutral_acc,
                        gyro_counts=(0, 0, 0),
                        buttons_mask=0,
                        trigger_analog=0,
                        battery_code=batt_code,
                    )
                    _precise_wait(0.004)
                return

            btn_bit = _NATIVE_ACTION_BUTTON_MASKS.get(action, 0)
            if btn_bit:
                t_end = time.perf_counter() + _ACTION_TAP_HOLD_S
                while self._psmove_streaming and time.perf_counter() < t_end:
                    with self._lock:
                        filt_accel = self.latest_accel_g
                        filt_gyro = self.latest_gyro_rad_s
                        base_btns = dict(self.latest_buttons)
                        trig = self.latest_trigger
                    acc_c, gyro_c = phone_imu_to_psmove_counts(filt_accel, filt_gyro, sensitivity=sens)
                    base_mask = buttons_dict_to_psmove_mask(
                        base_btns, trigger_analog=trig, include_menu_face_buttons=True
                    )
                    shm.write_state(
                        active=True,
                        accel_counts=acc_c,
                        gyro_counts=gyro_c,
                        buttons_mask=base_mask | btn_bit,
                        trigger_analog=trig,
                        battery_code=batt_code,
                    )
                    _precise_wait(0.006)

                t_end = time.perf_counter() + _ACTION_TAP_IDLE_S
                while self._psmove_streaming and time.perf_counter() < t_end:
                    with self._lock:
                        filt_accel = self.latest_accel_g
                        filt_gyro = self.latest_gyro_rad_s
                        base_btns = dict(self.latest_buttons)
                        trig = self.latest_trigger
                    acc_c, gyro_c = phone_imu_to_psmove_counts(filt_accel, filt_gyro, sensitivity=sens)
                    base_mask = buttons_dict_to_psmove_mask(
                        base_btns, trigger_analog=trig, include_menu_face_buttons=True
                    )
                    shm.write_state(
                        active=True,
                        accel_counts=acc_c,
                        gyro_counts=gyro_c,
                        buttons_mask=base_mask,
                        trigger_analog=trig,
                        battery_code=batt_code,
                    )
                    _precise_wait(0.006)
        finally:
            with self._lock:
                self._macro_active = False

    def _macro_worker_loop(self) -> None:
        """Executes queued native PS Move flicks and button taps sequentially without IMU races."""
        while self._psmove_streaming:
            act: Optional[str] = None
            with self._lock:
                if self._macro_queue:
                    act = self._macro_queue.popleft()
                else:
                    self._macro_event.clear()
            if act is None:
                self._macro_event.wait(timeout=0.25)
                continue
            try:
                self._execute_psmove_action(act)
            except Exception:
                pass

    def _feedback_poll_loop(self) -> None:
        """
        Polls Just Dance RGB Player Color, BPM song-beat state, & Gold Move rumble from
        PSMoveSharedMemory (~50 Hz) and keeps `Local\\LegacyPSMoveState` fresh during brief
        Wi-Fi hiccups or idle sensor pauses (up to 2.5 s reconnect grace).
        """
        last_sent_rgb = (-1, -1, -1)
        last_sent_rumble = -1
        last_sent_in_song: Optional[bool] = None
        last_push_t = 0.0
        while self.running and self._psmove_streaming:
            try:
                now = time.perf_counter()
                with self._lock:
                    shm = self._psmove_shm
                    connected = self.is_client_connected
                    sensors_on = self.sensors_active
                    last_pkt = self.last_packet_time
                    filt_accel = self.latest_accel_g
                    filt_gyro = self.latest_gyro_rad_s
                    btns = dict(self.latest_buttons)
                    trig = self.latest_trigger
                    sens = self.sensitivity
                    batt = self.battery_pct
                    chg = self.is_charging
                    sync_fb = self.sync_feedback
                    macro_busy = self._macro_active

                if shm is not None:
                    # Keep PS Move ZCM2 alive during brief Wi-Fi jitter or idle Safari devicemotion pauses
                    recently_active = (last_pkt > 0.0) and ((now - last_pkt) <= 2.5)
                    if not macro_busy:
                        if connected or recently_active:
                            if (now - last_pkt) >= 0.045 and (sensors_on or recently_active):
                                acc_counts, gyro_counts = phone_imu_to_psmove_counts(
                                    filt_accel, filt_gyro, sensitivity=sens
                                )
                                btn_mask = buttons_dict_to_psmove_mask(
                                    btns, trigger_analog=trig, include_menu_face_buttons=True
                                )
                                batt_code = encode_psmove_battery(batt if batt is not None else 100, is_charging=chg)
                                shm.write_state(
                                    active=True,
                                    accel_counts=acc_counts,
                                    gyro_counts=gyro_counts,
                                    buttons_mask=btn_mask,
                                    trigger_analog=trig,
                                    battery_code=batt_code,
                                )
                        elif last_pkt > 0.0 and (now - last_pkt) > 2.5:
                            shm.write_inactive()

                    fb = shm.read_feedback()
                    led_rgb = fb.get("led_rgb")
                    if isinstance(led_rgb, (tuple, list)) and len(led_rgb) == 3:
                        raw_rgb = (int(led_rgb[0]), int(led_rgb[1]), int(led_rgb[2]))
                    else:
                        raw_rgb = (
                            int(fb.get("led_r", 0)),
                            int(fb.get("led_g", 0)),
                            int(fb.get("led_b", 0)),
                        )
                    rumble = int(fb.get("rumble", 0))
                    if fb.get("game_connected", False):
                        in_song, beat_hit, player_rgb = self._beat_detector.update(raw_rgb, now)
                    else:
                        if self._beat_detector.in_song:
                            self._beat_detector.reset()
                        in_song = False
                        beat_hit = False
                        player_rgb = self._beat_detector.player_rgb
                    with self._lock:
                        self.in_song = in_song
                        self._last_feedback_rgb = player_rgb
                        self._last_feedback_rumble = rumble

                    if connected:
                        if last_sent_in_song is None or in_song != last_sent_in_song:
                            last_sent_in_song = in_song
                            self.send_command({"cmd": "song_state", "in_song": bool(in_song)})

                        if sync_fb and (
                            player_rgb != last_sent_rgb
                            or beat_hit
                            or abs(rumble - last_sent_rumble) >= 20
                            or (now - last_push_t) >= 2.0
                        ):
                            last_sent_rgb = player_rgb
                            last_sent_rumble = rumble
                            last_push_t = now
                            self.send_command({
                                "cmd": "feedback",
                                "r": player_rgb[0],
                                "g": player_rgb[1],
                                "b": player_rgb[2],
                                "rumble": rumble,
                                "beat": bool(beat_hit),
                            })
            except Exception:
                pass
            time.sleep(0.012)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            now = time.perf_counter()
            if self.last_packet_time > 0 and (now - self.last_packet_time) > 1.5:
                hz = 0.0
            else:
                hz = self.measured_hz
            recently_active = (self.last_packet_time > 0.0) and ((now - self.last_packet_time) <= 2.5)
            ax, ay, az = self.latest_accel_g
            tot_g = math.sqrt(ax * ax + ay * ay + az * az)
            active_btns = [k for k, v in self.latest_buttons.items() if v]
            return {
                "running": self.running,
                "connected": self.is_client_connected,
                "sensors_active": self.sensors_active,
                "recently_active": recently_active,
                "streaming": self._psmove_streaming,
                "client_ip": self.client_ip,
                "device_name": self.client_device_name,
                "platform": self.client_platform,
                "hz": round(float(hz), 1),
                "battery": self.battery_pct,
                "is_charging": self.is_charging,
                "accel_g": (round(ax, 3), round(ay, 3), round(az, 3)),
                "total_g": round(tot_g, 2),
                "buttons": active_btns,
                "url": self.get_url() if self.running else "",
                "port": self.actual_port,
                "tls": self._ssl_ctx is not None,
                "rgb": self._last_feedback_rgb,
                "rumble": self._last_feedback_rumble,
                "in_song": self.in_song,
                "total_packets": self.total_packets,
            }

    # --- Server Lifecycle ---
    def start(self) -> bool:
        if self.running:
            return True
        with self._lock:
            self.session_token = secrets.token_urlsafe(12)
            self._auth_fail_log.clear()
        ranked = self.list_local_lan_ips()
        primary_ip = self.get_active_ip()
        extra_ips = [item["ip"] for item in ranked if item["ip"] != primary_ip]
        self._rebuild_ssl_context(primary_ip, extra_ips=extra_ips)

        ports_to_try = [self.preferred_port] if self.preferred_port > 0 else [0]
        if self.preferred_port > 0:
            ports_to_try.extend([self.preferred_port + 1, self.preferred_port + 2, 0])

        srv = None
        for p in ports_to_try:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("0.0.0.0", p))
                s.listen(6)
                s.settimeout(0.5)
                self.actual_port = s.getsockname()[1]
                srv = s
                break
            except OSError:
                try:
                    s.close()
                except Exception:
                    pass

        if srv is None:
            print("[PHONE-CTRL] Failed to bind TCP port.")
            return False

        self._server_sock = srv
        self.running = True
        self._accept_thread = threading.Thread(
            target=self._accept_loop, daemon=True, name="PhoneCtrlAcceptThread"
        )
        self._accept_thread.start()
        print(f"[PHONE-CTRL] Server listening on {self.get_url().split('?')[0]}?t=<redacted>")
        return True

    def stop(self) -> None:
        self.running = False
        self.stop_psmove_streaming()
        fb_thread = self._feedback_thread
        if fb_thread is not None and fb_thread.is_alive():
            fb_thread.join(timeout=1.5)
        self._feedback_thread = None
        macro_thread = self._macro_thread
        if macro_thread is not None and macro_thread.is_alive():
            macro_thread.join(timeout=1.0)
        self._macro_thread = None
        with self._lock:
            sock = self._client_sock
            self._client_sock = None
            self.is_client_connected = False
            self.sensors_active = False
            srv = self._server_sock
            self._server_sock = None
            shm = self._psmove_shm
            self._psmove_shm = None
        for s in (sock, srv):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
        if self._accept_thread is not None and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.0)
        self._accept_thread = None

    def _accept_loop(self) -> None:
        while self.running and self._server_sock is not None:
            try:
                client_sock, addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if not self._conn_sem.acquire(blocking=False):
                try:
                    client_sock.close()
                except Exception:
                    pass
                continue
            try:
                t = threading.Thread(
                    target=self._handle_connection_wrapper,
                    args=(client_sock, addr),
                    daemon=True,
                    name="PhoneCtrlClientThread",
                )
                t.start()
            except Exception:
                self._conn_sem.release()
                try:
                    client_sock.close()
                except Exception:
                    pass

    def _handle_connection_wrapper(self, client_sock: socket.socket, addr: Tuple[str, int]) -> None:
        try:
            self._handle_connection(client_sock, addr)
        finally:
            self._conn_sem.release()

    def _handle_connection(self, raw_sock: socket.socket, addr: Tuple[str, int]) -> None:
        conn: socket.socket = raw_sock
        try:
            raw_sock.settimeout(4.0)
            try:
                raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass

            # Peek first byte to auto-detect TLS ClientHello (0x16) vs plain HTTP
            first = raw_sock.recv(1, socket.MSG_PEEK)
            if not first:
                return
            with self._lock:
                ssl_ctx = self._ssl_ctx
            is_tls = False
            if first[0] == 0x16 and ssl_ctx is not None:
                conn = ssl_ctx.wrap_socket(raw_sock, server_side=True)
                is_tls = True

            req_data = b""
            hdr_deadline = time.monotonic() + 4.0
            while b"\r\n\r\n" not in req_data and len(req_data) < 16384:
                rem = hdr_deadline - time.monotonic()
                if rem <= 0.0:
                    return
                conn.settimeout(min(4.0, rem))
                chunk = conn.recv(4096)
                if not chunk:
                    return
                req_data += chunk

            if b"\r\n\r\n" not in req_data:
                conn.sendall(
                    b"HTTP/1.1 431 Request Header Fields Too Large\r\n"
                    b"Content-Length: 0\r\nConnection: close\r\n\r\n"
                )
                return

            head_bytes, _, leftover = req_data.partition(b"\r\n\r\n")
            header_text = head_bytes.decode("iso-8859-1", errors="replace")
            lines = header_text.split("\r\n")
            if not lines:
                return
            parts = lines[0].split(" ")
            if len(parts) < 2:
                return
            raw_path = parts[1]
            if not raw_path.startswith("/") or raw_path.startswith("//"):
                raw_path = "/"
            parsed = urlsplit(raw_path)
            path = parsed.path or "/"
            qs = parse_qs(parsed.query)
            token = (qs.get("t") or [""])[0]

            # Never serve LAN clients over plaintext HTTP/WS (protects bearer token & enables iOS sensors)
            if not is_tls and addr[0] not in ("127.0.0.1", "::1"):
                if ssl_ctx is not None:
                    local_ip = self.get_active_ip()
                    safe_loc = f"https://{local_ip}:{self.actual_port}{raw_path}".replace("\r", "").replace("\n", "")
                    redir = (
                        "HTTP/1.1 302 Found\r\n"
                        f"Location: {safe_loc}\r\n"
                        "Cache-Control: no-store\r\n"
                        "Content-Length: 0\r\nConnection: close\r\n\r\n"
                    )
                    conn.sendall(redir.encode("ascii"))
                else:
                    conn.sendall(
                        b"HTTP/1.1 426 Upgrade Required\r\n"
                        b"Content-Length: 0\r\nConnection: close\r\n\r\n"
                    )
                return

            with self._lock:
                cur_token = self.session_token
            token_valid = bool(token and secrets.compare_digest(token, cur_token))
            if not token_valid:
                now_ts = time.monotonic()
                peer_ip = addr[0]
                with self._lock:
                    if len(self._auth_fail_log) > 256:
                        self._auth_fail_log = {
                            k: [t for t in v if now_ts - t < 30.0]
                            for k, v in self._auth_fail_log.items()
                        }
                        self._auth_fail_log = {k: v for k, v in self._auth_fail_log.items() if v}
                    hist = [t for t in self._auth_fail_log.get(peer_ip, []) if now_ts - t < 30.0]
                    hist.append(now_ts)
                    self._auth_fail_log[peer_ip] = hist
                    too_many = len(hist) > 15
                if too_many:
                    conn.sendall(
                        b"HTTP/1.1 429 Too Many Requests\r\n"
                        b"Retry-After: 30\r\n"
                        b"Content-Length: 0\r\nConnection: close\r\n\r\n"
                    )
                    return

            headers: Dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            sec_headers = (
                "Cache-Control: no-store\r\n"
                "Referrer-Policy: no-referrer\r\n"
                "X-Content-Type-Options: nosniff\r\n"
                "X-Frame-Options: DENY\r\n"
            )

            # WebSocket upgrade on /ws
            if path == "/ws" and headers.get("upgrade", "").lower() == "websocket":
                if not token_valid:
                    conn.sendall(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
                    return
                ws_key = headers.get("sec-websocket-key", "")
                if not ws_key:
                    conn.sendall(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
                    return
                accept_val = base64.b64encode(
                    hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()
                ).decode("ascii")
                resp = (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept_val}\r\n\r\n"
                )
                conn.sendall(resp.encode("ascii"))
                self._serve_websocket(conn, addr[0], initial_buf=leftover)
                return

            # Serve HTML WebApp on GET /
            if path in ("/", "/index.html"):
                if not token_valid:
                    html = load_webapp_html("expired_session.html", _FALLBACK_EXPIRED_HTML)
                    body = html.encode("utf-8")
                    hdr = (
                        "HTTP/1.1 403 Forbidden\r\n"
                        "Content-Type: text/html; charset=utf-8\r\n"
                        f"Content-Length: {len(body)}\r\n"
                        f"{sec_headers}"
                        "Connection: close\r\n\r\n"
                    )
                    conn.sendall(hdr.encode("ascii") + body)
                    return

                html = load_webapp_html("phone_controller.html", _FALLBACK_PHONE_CTRL_HTML)
                body = html.encode("utf-8")
                hdr = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/html; charset=utf-8\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"{sec_headers}"
                    "Connection: close\r\n\r\n"
                )
                conn.sendall(hdr.encode("ascii") + body)
                return

            conn.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    # --- RFC 6455 WebSocket Framing ---
    @staticmethod
    def _recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _ws_send_frame(self, conn: socket.socket, opcode: int, payload: bytes) -> bool:
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(length)
        elif length < 65536:
            header.append(126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(127)
            header.extend(struct.pack("!Q", length))
        with self._ws_send_lock:
            try:
                conn.sendall(bytes(header) + payload)
                return True
            except Exception:
                return False

    def send_command(self, payload: Dict[str, Any]) -> bool:
        with self._lock:
            sock = self._client_sock
        if sock is None:
            return False
        try:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            return self._ws_send_frame(sock, 0x01, raw)
        except Exception:
            return False

    def _serve_websocket(self, conn: socket.socket, client_ip: str, initial_buf: bytes = b"") -> None:
        conn.settimeout(8.0)
        read_buf = bytearray(initial_buf)

        def _recv_exact_buf(n: int) -> Optional[bytes]:
            while len(read_buf) < n:
                chunk = conn.recv(max(4096, n - len(read_buf)))
                if not chunk:
                    return None
                read_buf.extend(chunk)
            out = bytes(read_buf[:n])
            del read_buf[:n]
            return out

        with self._lock:
            prev = self._client_sock
            self._client_sock = conn
            self.is_client_connected = True
            self.client_ip = client_ip
            self._lpf.reset()
            self._gyro_bias = [0.0, 0.0, 0.0]
            self._gyro_bias_samples.clear()
            self._gyro_bias_locked = False
        if prev is not None and prev is not conn:
            try:
                prev.close()
            except Exception:
                pass

        # Send initial session state, song lock state, theme & player color immediately
        self.send_command({
            "cmd": "welcome",
            "session_active": self._psmove_streaming,
            "in_song": bool(self.in_song),
            "dark_mode": bool(self.dark_mode),
            "r": self._last_feedback_rgb[0],
            "g": self._last_feedback_rgb[1],
            "b": self._last_feedback_rgb[2],
        })

        missed_pings = 0
        frag_buf = bytearray()
        frag_opcode: Optional[int] = None
        try:
            while self.running:
                try:
                    hdr = _recv_exact_buf(2)
                except socket.timeout:
                    # Send WebSocket Ping keepalive instead of dropping idle connections
                    missed_pings += 1
                    if missed_pings > 2:
                        break
                    if not self._ws_send_frame(conn, 0x09, b"hb"):
                        break
                    continue
                if hdr is None:
                    break
                missed_pings = 0
                b0, b1 = hdr[0], hdr[1]
                fin = bool(b0 & 0x80)
                opcode = b0 & 0x0F
                masked = bool(b1 & 0x80)
                # RFC 6455 §5.1: client-to-server frames MUST be masked
                if not masked:
                    self._ws_send_frame(conn, 0x08, struct.pack("!H", 1002))
                    break
                length = b1 & 0x7F
                if length == 126:
                    ext = _recv_exact_buf(2)
                    if ext is None:
                        break
                    length = struct.unpack("!H", ext)[0]
                elif length == 127:
                    ext = _recv_exact_buf(8)
                    if ext is None:
                        break
                    length = struct.unpack("!Q", ext)[0]
                if length > 65536:
                    break

                mask_key = _recv_exact_buf(4)
                if mask_key is None:
                    break
                payload = _recv_exact_buf(length) if length > 0 else b""
                if payload is None:
                    break
                if length > 0:
                    payload = bytes(payload[i] ^ mask_key[i & 3] for i in range(length))

                if opcode == 0x08:  # Close
                    break
                if opcode == 0x09:  # Ping
                    self._ws_send_frame(conn, 0x0A, payload)
                    continue
                if opcode == 0x0A:  # Pong
                    continue

                if opcode == 0x01:  # Text JSON (may be fragmented)
                    if not fin:
                        frag_buf = bytearray(payload)
                        frag_opcode = 0x01
                        continue
                    frag_buf.clear()
                    frag_opcode = None
                    full_payload = payload
                elif opcode == 0x00 and frag_opcode == 0x01:  # Continuation
                    if len(frag_buf) + len(payload) > 65536:
                        break
                    frag_buf.extend(payload)
                    if not fin:
                        continue
                    full_payload = bytes(frag_buf)
                    frag_buf.clear()
                    frag_opcode = None
                else:
                    continue

                try:
                    msg = json.loads(full_payload.decode("utf-8", errors="ignore"))
                    if isinstance(msg, dict):
                        self._process_client_message(msg)
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            with self._lock:
                if self._client_sock is conn:
                    self._client_sock = None
                    self.is_client_connected = False
                    self.sensors_active = False
                    self.measured_hz = 0.0
            # Note: _feedback_poll_loop preserves active PS Move state for 2.5 s reconnect grace
            # before calling write_inactive(), preventing instant controller drop/reconnect blinks.

    def _process_client_message(self, msg: Dict[str, Any]) -> None:
        mtype = str(msg.get("t", "")).strip().lower()
        if mtype == "ping":
            return
        if mtype == "hello":
            with self._lock:
                dev = str(msg.get("device") or "Smartphone")[:48]
                plat = str(msg.get("platform") or "other").strip().lower()
                if plat not in ("ios", "android"):
                    plat = "other"
                self.client_device_name = dev
                self.client_platform = plat
                if "battery" in msg:
                    raw_b = msg["battery"]
                    if raw_b is None:
                        self.battery_pct = None
                    else:
                        try:
                            self.battery_pct = max(0, min(100, int(raw_b)))
                        except Exception:
                            pass
                if "charging" in msg:
                    self.is_charging = bool(msg["charging"])
            return

        if mtype == "battery":
            with self._lock:
                raw_b = msg.get("battery")
                if raw_b is None:
                    self.battery_pct = None
                else:
                    try:
                        self.battery_pct = max(0, min(100, int(raw_b)))
                    except Exception:
                        pass
                if "charging" in msg:
                    self.is_charging = bool(msg["charging"])
            return

        if mtype == "imu":
            now = time.perf_counter()
            try:
                ax = float(msg.get("ax", 0.0))
                ay = float(msg.get("ay", 1.0))
                az = float(msg.get("az", 0.0))
                gx = float(msg.get("gx", 0.0))
                gy = float(msg.get("gy", 0.0))
                gz = float(msg.get("gz", 0.0))
            except (TypeError, ValueError):
                return

            if not all(math.isfinite(v) for v in (ax, ay, az, gx, gy, gz)):
                return

            btns_raw = msg.get("b")
            with self._lock:
                # Resting gyroscope zero-bias calibration (auto-locks after 30 still samples)
                if not self._gyro_bias_locked:
                    if abs(gx) < 0.25 and abs(gy) < 0.25 and abs(gz) < 0.25:
                        self._gyro_bias_samples.append((gx, gy, gz))
                        if len(self._gyro_bias_samples) >= 30:
                            n_b = float(len(self._gyro_bias_samples))
                            self._gyro_bias[0] = sum(s[0] for s in self._gyro_bias_samples) / n_b
                            self._gyro_bias[1] = sum(s[1] for s in self._gyro_bias_samples) / n_b
                            self._gyro_bias[2] = sum(s[2] for s in self._gyro_bias_samples) / n_b
                            self._gyro_bias_locked = True
                    else:
                        self._gyro_bias_samples.clear()

                gx_c = gx - self._gyro_bias[0]
                gy_c = gy - self._gyro_bias[1]
                gz_c = gz - self._gyro_bias[2]

                filt_accel, filt_gyro = self._lpf.update((ax, ay, az), (gx_c, gy_c, gz_c), now)

                if isinstance(btns_raw, dict):
                    btns = {
                        str(k): bool(v)
                        for k, v in btns_raw.items()
                        if str(k) in _VALID_CONTROLLER_BUTTONS
                    }
                else:
                    btns = dict(self.latest_buttons)

                trig = 255 if btns.get("r2") else 0

                self.sensors_active = True
                self.latest_accel_g = filt_accel
                self.latest_gyro_rad_s = filt_gyro
                self.latest_buttons = dict(btns)
                self.latest_trigger = trig
                self.last_packet_time = now
                self.total_packets += 1
                self._hz_counter += 1
                elapsed = now - self._hz_last_time
                if elapsed >= 0.5:
                    self.measured_hz = self._hz_counter / elapsed
                    self._hz_counter = 0
                    self._hz_last_time = now
                streaming = self._psmove_streaming
                shm = self._psmove_shm
                sens = self.sensitivity
                batt = self.battery_pct
                chg = self.is_charging
                macro_busy = self._macro_active

            if streaming and shm is not None and not macro_busy:
                acc_counts, gyro_counts = phone_imu_to_psmove_counts(
                    filt_accel, filt_gyro, sensitivity=sens
                )
                # Phone Controller is virtual-only (never read natively by Legacy Lab's gamepad
                # driver), so full face & menu buttons are safely enabled for both Legacy Lab & 2018!
                btn_mask = buttons_dict_to_psmove_mask(
                    btns, trigger_analog=trig, include_menu_face_buttons=True
                )
                batt_code = encode_psmove_battery(batt if batt is not None else 100, is_charging=chg)
                shm.write_state(
                    active=True,
                    accel_counts=acc_counts,
                    gyro_counts=gyro_counts,
                    buttons_mask=btn_mask,
                    trigger_analog=trig,
                    battery_code=batt_code,
                )
            return

        if mtype in ("nav", "key"):
            # Pure PS Move ZCM2 navigation & actions (synthetic Hold-T+Flick & native buttons, zero keyboard)
            act_name = str(msg.get("k") or "").strip().lower()
            if act_name not in _VALID_NAV_ACTIONS:
                return
            now_key = time.perf_counter()
            with self._lock:
                if (now_key - self._last_nav_key_ts) < 0.022:
                    return
                self._last_nav_key_ts = now_key
            self._enqueue_psmove_action(act_name)
            return

        if mtype == "btn":
            # Immediate 0-ms latency button edge update even between IMU ticks
            btns_raw = msg.get("b")
            if not isinstance(btns_raw, dict):
                return
            btns = {
                str(k): bool(v)
                for k, v in btns_raw.items()
                if str(k) in _VALID_CONTROLLER_BUTTONS
            }
            trig = 255 if btns.get("r2") else 0
            with self._lock:
                self.latest_buttons = dict(btns)
                self.latest_trigger = trig
                streaming = self._psmove_streaming
                shm = self._psmove_shm
                filt_accel = self.latest_accel_g
                filt_gyro = self.latest_gyro_rad_s
                sens = self.sensitivity
                batt = self.battery_pct
                chg = self.is_charging
                macro_busy = self._macro_active
            if streaming and shm is not None and not macro_busy:
                acc_counts, gyro_counts = phone_imu_to_psmove_counts(
                    filt_accel, filt_gyro, sensitivity=sens
                )
                btn_mask = buttons_dict_to_psmove_mask(
                    btns, trigger_analog=trig, include_menu_face_buttons=True
                )
                batt_code = encode_psmove_battery(batt if batt is not None else 100, is_charging=chg)
                shm.write_state(
                    active=True,
                    accel_counts=acc_counts,
                    gyro_counts=gyro_counts,
                    buttons_mask=btn_mask,
                    trigger_analog=trig,
                    battery_code=batt_code,
                )


_GLOBAL_PHONE_CTRL_SERVER: Optional[PhoneControllerServer] = None
_GLOBAL_PHONE_CTRL_LOCK = threading.Lock()


def get_phone_controller_server(port: int = 8444) -> PhoneControllerServer:
    global _GLOBAL_PHONE_CTRL_SERVER
    with _GLOBAL_PHONE_CTRL_LOCK:
        if _GLOBAL_PHONE_CTRL_SERVER is None:
            _GLOBAL_PHONE_CTRL_SERVER = PhoneControllerServer(port=port)
        return _GLOBAL_PHONE_CTRL_SERVER


__all__ = [
    "PhoneControllerServer",
    "compute_synthetic_flick_frame",
    "get_phone_controller_server",
    "normalize_player_rgb",
    "phone_imu_to_psmove_counts",
]
