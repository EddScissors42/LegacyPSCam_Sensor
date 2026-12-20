"""
Smartphone Motion Controller WebApp Server (PlayStation Move ZCM2 Bridge, 1P-4P) for Legacy PSCam Sensor.

Allows up to 4 iPhones (iOS Safari) or Android (Chrome) smartphones on the local Wi-Fi network
to act as independent wireless 6-axis PlayStation Move ZCM2 controllers for Just Dance PC
(Legacy Lab & Legacy 2018) without installing any app or iOS sideloading.

Architecture:
  1. Single-port auto-detecting HTTP/HTTPS & RFC 6455 WebSocket daemon server (:8444) supporting
     up to 4 simultaneous player slots (P1..P4).
  2. Slot allocation automatically fills the next empty slot for new phones while keeping a
     disconnected slot exclusively reserved by persistent client ID (`cid`) so locking the phone
     screen or briefly leaving the browser reconnects back to the exact same player slot until
     explicitly removed from the desktop UI.
  3. Each slot streams independently into its dedicated 128-byte seqlock shared memory channel
     (`Local\\LegacyPSMoveState`, `_1`, `_2`, `_3`) consumed by `LegacyMove.dll` / `LegacyMove_x64.dll`.
  4. Translates touchpad swipes into calibrated 3D synthetic `Hold T + Flick` impulses and action
     buttons into native PS Move bits (zero Win32 keyboard injection), with per-slot BPM LED
     Auto Dance Lock and normalized player color feedback.
"""
from __future__ import annotations

import base64
from collections import deque
import hashlib
import json
import math
import secrets
import select
import socket
import ssl
import struct
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from sensor.phone_camera import PhoneCameraServer, load_webapp_html
from sensor.psmove_shared_memory import (
    PSMOVE_ACCEL_COUNTS_PER_G,
    PSMOVE_BTN_CIRCLE,
    PSMOVE_BTN_CROSS,
    PSMOVE_BTN_MOVE,
    PSMOVE_BTN_PS,
    PSMOVE_BTN_SELECT,
    PSMOVE_BTN_SQUARE,
    PSMOVE_BTN_START,
    PSMOVE_BTN_TRIANGLE,
    PSMOVE_BTN_TRIGGER,
    PSMOVE_GYRO_COUNTS_PER_RAD_S,
    PSMOVE_MAX_SLOTS,
    PSMoveSharedMemory,
    buttons_dict_to_psmove_mask,
    encode_psmove_battery,
    get_psmove_slot_bridge,
)
from sensor.qr_encoder import QRCodeGenerator
from sensor.tls_manager import SelfSignedTLSManager


_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_PHONE_CTRL_FIREWALL_RULE_NAME = "Legacy PSCam Sensor (Phone Controller)"
# Empirically calibrated from Just Dance PS Move ZCM2 telemetry:
#   - Normal feedback / star rumble: 52 (~187 ms)
#   - Gold Move ("YEAH!") rumble:   127 (~466–499 ms)
GOLD_MOVE_RUMBLE_THRESHOLD: int = 100
GOLD_MOVE_SFX_OFFSET_S: float = 2.3  # Skip 2.3s pre-warm so "YEAH!" aligns right on the Gold Move rumble
_GOLD_SFX_MAX_BYTES: int = 512 * 1024  # Cap at 512 KB for instant LAN decode on iOS Safari


def load_gold_move_sfx_bytes() -> Optional[bytes]:
    """
    Loads the short Gold Move ("YEAH!") MP3 SFX bytes for the Phone Controller WebApp.
    Checks user override in `<AppData>/sfx/gold_move.mp3` first, then bundled `assets/sfx/gold_move.mp3`.
    """
    candidates: List[Path] = []
    try:
        from sensor.config_manager import get_app_data_dir
        candidates.append(get_app_data_dir() / "sfx" / "gold_move.mp3")
    except Exception:
        pass
    try:
        from assets import SFX_GOLD_MOVE_PATH
        candidates.append(SFX_GOLD_MOVE_PATH)
    except Exception:
        pass
    for p in candidates:
        try:
            if p.is_file() and 0 < p.stat().st_size <= _GOLD_SFX_MAX_BYTES:
                return p.read_bytes()
        except OSError:
            continue
    return None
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
    "ps_select": PSMOVE_BTN_SELECT,
    "share": PSMOVE_BTN_SELECT,
    "ps": PSMOVE_BTN_PS,
}
_VALID_NAV_ACTIONS = _FLICK_DIRECTIONS | frozenset(_NATIVE_ACTION_BUTTON_MASKS.keys())

DEFAULT_SLOT_RGBS: Tuple[Tuple[int, int, int], ...] = (
    (0, 112, 209),   # P1 — PlayStation Blue
    (249, 115, 22),  # P2 — Vivid Orange
    (22, 163, 74),   # P3 — Emerald Green
    (168, 85, 247),  # P4 — Violet
)

# Empirically calibrated 1-step synthetic PS Move ZCM2 Hold-T + Flick parameters
# Uses high-precision timing so Windows' 15.6 ms sleep quantum never stretches latency.
_FLICK_PRE_HOLD_S = 0.014
_FLICK_SWEEP_S = 0.044
_FLICK_ANGLE_RAD = 0.50
_FLICK_POST_IDLE_S = 0.022
_ACTION_TAP_HOLD_S = 0.090
_ACTION_TAP_IDLE_S = 0.020

_FALLBACK_PHONE_CTRL_HTML = (
    "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
    "<title>Legacy PSCam Sensor — Phone Controller</title></head>"
    "<body><h1>Legacy PSCam — Phone Controller</h1>"
    "<p>Phone Controller WebApp template missing.</p>"
    "</body></html>"
)

_FALLBACK_EXPIRED_HTML = (
    "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
    "<title>Legacy PSCam Sensor — Session Expired</title></head>"
    "<body><h1>Pairing Session Expired</h1>"
    "<p>Please scan the current QR Code on your PC to connect your phone controller.</p></body></html>"
)


def build_silent_nosleep_mp4() -> bytes:
    """
    Generates a minimal, spec-compliant 16x16 4-second H.264 Constrained Baseline (`avc1.42C00A`)
    silent MP4 (zero audio track) in pure Python (~2.2 KB).
    Played muted+inline in iOS Safari (`<video playsinline muted loop>`) to engage WebKit's
    hardware idle-timer lock so the iPhone screen never dims or auto-locks while connected.
    """
    sps = bytes.fromhex("6742c00adde4")
    pps = bytes.fromhex("68ce3880")
    idr = bytes.fromhex("6588848680") + bytes([16] * 256 + [128] * 128) + b"\x80"

    def _box(btype: bytes, payload: bytes) -> bytes:
        return struct.pack(">I4s", 8 + len(payload), btype) + payload

    def _fullbox(btype: bytes, ver: int, flags: int, payload: bytes) -> bytes:
        return _box(btype, struct.pack(">I", (ver << 24) | flags) + payload)

    sample = struct.pack(">I", len(idr)) + idr
    num_frames = 4
    mdat_payload = sample * num_frames
    avcc = (
        bytes([1, sps[1], sps[2], sps[3], 0xFF, 0xE1])
        + struct.pack(">H", len(sps))
        + sps
        + bytes([1])
        + struct.pack(">H", len(pps))
        + pps
    )
    avc1_hdr = (
        b"\x00" * 6
        + struct.pack(">H", 1)
        + b"\x00" * 16
        + struct.pack(">HHIIIH", 16, 16, 0x00480000, 0x00480000, 0, 1)
        + b"\x00" * 32
        + struct.pack(">HH", 0x0018, 0xFFFF)
    )
    stsd = _fullbox(b"stsd", 0, 0, struct.pack(">I", 1) + _box(b"avc1", avc1_hdr + _box(b"avcC", avcc)))
    stts = _fullbox(b"stts", 0, 0, struct.pack(">III", 1, num_frames, 1000))
    stss = _fullbox(
        b"stss", 0, 0, struct.pack(">I", num_frames) + b"".join(struct.pack(">I", i + 1) for i in range(num_frames))
    )
    stsc = _fullbox(b"stsc", 0, 0, struct.pack(">IIII", 1, 1, num_frames, 1))
    stsz = _fullbox(b"stsz", 0, 0, struct.pack(">II", len(sample), num_frames))
    ftyp = _box(b"ftyp", b"isom" + struct.pack(">I", 512) + b"isomiso2avc1mp41")

    def _build_moov(mdat_off: int) -> bytes:
        stco = _fullbox(b"stco", 0, 0, struct.pack(">II", 1, mdat_off))
        stbl = _box(b"stbl", stsd + stts + stss + stsc + stsz + stco)
        vmhd = _fullbox(b"vmhd", 0, 1, b"\x00" * 8)
        dinf = _box(b"dinf", _fullbox(b"dref", 0, 0, struct.pack(">I", 1) + _fullbox(b"url ", 0, 1, b"")))
        minf = _box(b"minf", vmhd + dinf + stbl)
        mdhd = _fullbox(b"mdhd", 0, 0, struct.pack(">IIIIHH", 0, 0, 1000, num_frames * 1000, 0x55C4, 0))
        hdlr = _fullbox(b"hdlr", 0, 0, struct.pack(">I4sIII", 0, b"vide", 0, 0, 0) + b"VideoHandler\x00")
        mdia = _box(b"mdia", mdhd + hdlr + minf)
        matrix = struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
        tkhd = _fullbox(
            b"tkhd",
            0,
            3,
            struct.pack(">IIIII8sHHHH", 0, 0, 1, 0, num_frames * 1000, b"\x00" * 8, 0, 0, 0, 0)
            + matrix
            + struct.pack(">II", 16 << 16, 16 << 16),
        )
        trak = _box(b"trak", tkhd + mdia)
        mvhd = _fullbox(
            b"mvhd",
            0,
            0,
            struct.pack(">IIIIIIH10s", 0, 0, 1000, num_frames * 1000, 0x00010000, 0x0100, 0, b"\x00" * 10)
            + matrix
            + b"\x00" * 24
            + struct.pack(">I", 2),
        )
        return _box(b"moov", mvhd + trak)

    moov0 = _build_moov(0)
    return ftyp + _build_moov(len(ftyp) + len(moov0) + 8) + _box(b"mdat", mdat_payload)


_NOSLEEP_MP4_B64: str = base64.b64encode(build_silent_nosleep_mp4()).decode("ascii")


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
    """
    sens = max(0.25, min(2.5, float(sensitivity)))
    ax, ay, az = float(accel_g[0]), float(accel_g[1]), float(accel_g[2])
    gx, gy, gz = float(gyro_rad_s[0]) * sens, float(gyro_rad_s[1]) * sens, float(gyro_rad_s[2]) * sens

    if abs(tilt_pitch_rad) > 1e-4:
        c = math.cos(tilt_pitch_rad)
        s = math.sin(tilt_pitch_rad)
        ay, az = (ay * c + az * s), (-ay * s + az * c)
        gy, gz = (gy * c + gz * s), (-gy * s + gz * c)

    g_norm = math.sqrt(ax * ax + ay * ay + az * az)
    if g_norm > 0.15 and abs(sens - 1.0) > 1e-3:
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
    Detects active song playback in Just Dance PC purely from a slot's PS Move sphere RGB
    feedback channel (`Local\\LegacyPSMoveState[_N]`).
    """

    DEFAULT_PLAYER_RGB: Tuple[int, int, int] = (0, 112, 209)

    def __init__(self, default_rgb: Optional[Tuple[int, int, int]] = None) -> None:
        self._default_rgb: Tuple[int, int, int] = default_rgb or self.DEFAULT_PLAYER_RGB
        self.reset()

    def reset(self) -> None:
        self.in_song: bool = False
        self.player_rgb: Tuple[int, int, int] = self._default_rgb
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


class PhoneControllerSlot:
    """Isolated per-player state for one of the 4 virtual PS Move ZCM2 phone controller slots."""

    def __init__(self, slot_idx: int) -> None:
        self.slot_idx: int = int(slot_idx)
        self.default_rgb: Tuple[int, int, int] = DEFAULT_SLOT_RGBS[self.slot_idx % len(DEFAULT_SLOT_RGBS)]
        self.ws_send_lock = threading.Lock()
        self._ws_outbox: Deque[bytes] = deque(maxlen=64)
        self._ws_owner_sock: Optional[socket.socket] = None
        self._ws_close_frame: Optional[bytes] = None
        self._ws_close_requested: bool = False

        # Ownership & connection reservation
        self.reserved: bool = False
        self.client_id: str = ""
        self.client_sock: Optional[socket.socket] = None
        self.is_client_connected: bool = False
        self.sensors_active: bool = False
        self.client_ip: str = ""
        self.client_device_name: str = "Smartphone"
        self.client_platform: str = "unknown"
        self.battery_pct: Optional[int] = None
        self.is_charging: bool = False

        # Live IMU & buttons
        self.latest_accel_g: Tuple[float, float, float] = (0.0, 1.0, 0.0)
        self.latest_gyro_rad_s: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.latest_buttons: Dict[str, bool] = {}
        self.latest_trigger: int = 0
        self.measured_hz: float = 0.0
        self._hz_counter: int = 0
        self._hz_last_time: float = time.perf_counter()
        self.last_packet_time: float = 0.0
        self.total_packets: int = 0
        self._last_nav_key_ts: float = 0.0

        # Per-slot signal processing
        self._lpf = _PhoneIMULowPass()
        self._gyro_bias: List[float] = [0.0, 0.0, 0.0]
        self._gyro_bias_samples: List[Tuple[float, float, float]] = []
        self._gyro_bias_locked: bool = False

        # Per-slot PS Move IPC & BPM Auto Dance Lock
        self._psmove_shm: Optional[PSMoveSharedMemory] = None
        self._owns_shm: bool = False
        self._beat_detector = _SongBeatDetector(default_rgb=self.default_rgb)
        self.in_song: bool = False
        self._last_feedback_rgb: Tuple[int, int, int] = self.default_rgb
        self._last_feedback_rumble: int = 0
        self._last_applied_rumble: int = 0
        self._last_sent_rgb: Tuple[int, int, int] = (-1, -1, -1)
        self._last_sent_rumble: int = -1
        self._last_sent_in_song: Optional[bool] = None
        self._last_push_t: float = 0.0
        self._rumble_prev_game: int = 0
        self._rumble_prev_ctrl: int = 0
        self._rumble_pulse_start_t: float = 0.0
        self._rumble_peak_game: int = 0
        self._rumble_peak_ctrl: int = 0

        # Per-slot synthetic PS Move macro runner
        self._macro_queue: Deque[str] = deque(maxlen=8)
        self._macro_event = threading.Event()
        self._macro_thread: Optional[threading.Thread] = None
        self._macro_active: bool = False

    def reset_filters(self) -> None:
        self._lpf.reset()
        self._gyro_bias = [0.0, 0.0, 0.0]
        self._gyro_bias_samples.clear()
        self._gyro_bias_locked = False

    def reset_feedback_sync(self) -> None:
        self._last_sent_rgb = (-1, -1, -1)
        self._last_sent_rumble = -1
        self._last_applied_rumble = 0
        self._last_sent_in_song = None
        self._last_push_t = 0.0
        self._rumble_prev_game = 0
        self._rumble_prev_ctrl = 0
        self._rumble_pulse_start_t = 0.0
        self._rumble_peak_game = 0
        self._rumble_peak_ctrl = 0

    def clear_reservation(self) -> None:
        self.reserved = False
        self.client_id = ""
        self.is_client_connected = False
        self.sensors_active = False
        self.client_ip = ""
        self.client_device_name = "Smartphone"
        self.client_platform = "unknown"
        self.battery_pct = None
        self.is_charging = False
        self.measured_hz = 0.0
        self.last_packet_time = 0.0
        self.total_packets = 0
        self.latest_buttons.clear()
        self.latest_trigger = 0
        self.in_song = False
        self._beat_detector.reset()
        self._last_feedback_rgb = self.default_rgb
        self._last_feedback_rumble = 0
        self._macro_queue.clear()
        self._macro_active = False
        with self.ws_send_lock:
            self._ws_outbox.clear()
        self.reset_filters()
        self.reset_feedback_sync()


class PhoneControllerServer:
    """
    Single-port auto-detecting HTTP/HTTPS & RFC 6455 WebSocket daemon server (:8444)
    supporting up to 4 simultaneous smartphones as independent PlayStation Move ZCM2 controllers.
    """

    MAX_SLOTS: int = PSMOVE_MAX_SLOTS

    def __init__(self, port: int = 8444) -> None:
        self.preferred_port = int(port)
        self.actual_port = int(port)
        self.selected_ip: Optional[str] = None
        self._tls_san_ips: List[str] = []
        self.running = False
        self._server_sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._feedback_thread: Optional[threading.Thread] = None
        self._ssl_ctx: Optional[ssl.SSLContext] = None
        self._lock = threading.RLock()
        self._conn_sem = threading.Semaphore(16)
        self._auth_fail_log: Dict[str, List[float]] = {}

        # Pairing session token (shared across all 4 slots)
        self.session_token: str = secrets.token_urlsafe(12)

        # Global controller settings
        self.sensitivity: float = 1.0
        self.sync_feedback: bool = True
        self.dark_mode: bool = False
        self._psmove_streaming: bool = False
        self._imu_observer: Optional[Any] = None

        # 4 independent player slots (0..3 -> P1..P4)
        self.slots: List[PhoneControllerSlot] = [PhoneControllerSlot(i) for i in range(self.MAX_SLOTS)]

    def set_imu_observer(self, callback: Optional[Any]) -> None:
        """Registers (or clears) a passive IMU callback invoked on every packet even without PS Move streaming."""
        with self._lock:
            self._imu_observer = callback

    # --- Backward-compatible Slot 0 convenience properties ---
    @property
    def is_client_connected(self) -> bool:
        with self._lock:
            return any(s.is_client_connected for s in self.slots)

    @is_client_connected.setter
    def is_client_connected(self, val: bool) -> None:
        with self._lock:
            self.slots[0].is_client_connected = bool(val)
            if val:
                self.slots[0].reserved = True

    @property
    def sensors_active(self) -> bool:
        with self._lock:
            return any(s.sensors_active for s in self.slots)

    @sensors_active.setter
    def sensors_active(self, val: bool) -> None:
        with self._lock:
            self.slots[0].sensors_active = bool(val)

    @property
    def connected_count(self) -> int:
        with self._lock:
            return sum(1 for s in self.slots if s.is_client_connected)

    @property
    def reserved_count(self) -> int:
        with self._lock:
            return sum(1 for s in self.slots if s.reserved)

    @property
    def in_song(self) -> bool:
        with self._lock:
            return any(s.in_song for s in self.slots)

    @in_song.setter
    def in_song(self, val: bool) -> None:
        with self._lock:
            self.slots[0].in_song = bool(val)

    @property
    def _last_feedback_rgb(self) -> Tuple[int, int, int]:
        return self.slots[0]._last_feedback_rgb

    @_last_feedback_rgb.setter
    def _last_feedback_rgb(self, val: Tuple[int, int, int]) -> None:
        self.slots[0]._last_feedback_rgb = val

    @property
    def _psmove_shm(self) -> Optional[PSMoveSharedMemory]:
        return self.slots[0]._psmove_shm

    @_psmove_shm.setter
    def _psmove_shm(self, val: Optional[PSMoveSharedMemory]) -> None:
        self.slots[0]._psmove_shm = val

    @property
    def _macro_event(self) -> threading.Event:
        return self.slots[0]._macro_event

    @property
    def _macro_thread(self) -> Optional[threading.Thread]:
        return self.slots[0]._macro_thread

    @_macro_thread.setter
    def _macro_thread(self, val: Optional[threading.Thread]) -> None:
        self.slots[0]._macro_thread = val

    @property
    def _last_nav_key_ts(self) -> float:
        return self.slots[0]._last_nav_key_ts

    @_last_nav_key_ts.setter
    def _last_nav_key_ts(self, val: float) -> None:
        self.slots[0]._last_nav_key_ts = float(val)

    @property
    def latest_buttons(self) -> Dict[str, bool]:
        return self.slots[0].latest_buttons

    @property
    def latest_accel_g(self) -> Tuple[float, float, float]:
        return self.slots[0].latest_accel_g

    @property
    def latest_gyro_rad_s(self) -> Tuple[float, float, float]:
        return self.slots[0].latest_gyro_rad_s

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
        """Synchronizes PC Light/Dark theme to all connected Phone Controller WebApps."""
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

    def remove_slot(self, slot_idx: int) -> bool:
        """
        Explicitly removes a player from `slot_idx` (0..3), closing its WebSocket with 4401,
        releasing its exclusive reconnect reservation, and deactivating its virtual PS Move slot.
        """
        if slot_idx < 0 or slot_idx >= self.MAX_SLOTS:
            return False
        slot = self.slots[slot_idx]
        with self._lock:
            sock = slot.client_sock
            slot.client_sock = None
            shm = slot._psmove_shm
            slot.clear_reservation()
        slot._macro_event.set()
        if sock is not None:
            close_fr = self._build_ws_frame(0x08, struct.pack("!H", 4401) + b"Removed from player slot")
            owned_by_ws_loop = False
            with slot.ws_send_lock:
                if slot._ws_owner_sock is sock:
                    owned_by_ws_loop = True
                    slot._ws_close_frame = close_fr
                    slot._ws_close_requested = True
            if not owned_by_ws_loop:
                try:
                    sock.sendall(close_fr)
                except Exception:
                    pass
                try:
                    sock.close()
                except Exception:
                    pass
        if shm is not None:
            try:
                shm.write_inactive()
            except Exception:
                pass
        return True

    def regenerate_token(self) -> str:
        """Rotates pairing token and removes all connected/reserved player slots."""
        with self._lock:
            self.session_token = secrets.token_urlsafe(12)
        for i in range(self.MAX_SLOTS):
            self.remove_slot(i)
        return self.get_url()

    # --- PlayStation Move ZCM2 Streaming Control (4 Independent Slots) ---
    def start_psmove_streaming(
        self,
        shm: Optional[PSMoveSharedMemory] = None,
        shm_map: Optional[Dict[int, PSMoveSharedMemory]] = None,
    ) -> bool:
        """Starts streaming all active phone slots into Local\\LegacyPSMoveState[_1.._3]."""
        with self._lock:
            if shm is not None:
                self.slots[0]._psmove_shm = shm
                self.slots[0]._owns_shm = False
            elif shm_map is not None:
                for idx, s in enumerate(self.slots):
                    if idx in shm_map:
                        s._psmove_shm = shm_map[idx]
                        s._owns_shm = False
            else:
                for idx, s in enumerate(self.slots):
                    if s._psmove_shm is None or s._psmove_shm.shm is None:
                        s._psmove_shm = get_psmove_slot_bridge(idx)
                        s._owns_shm = False

            self._psmove_streaming = True
            for s in self.slots:
                s.reset_filters()
                s._beat_detector.reset()
                s.in_song = False
                s._macro_queue.clear()
                s._macro_active = False
                s.reset_feedback_sync()

        if self._feedback_thread is None or not self._feedback_thread.is_alive():
            self._feedback_thread = threading.Thread(
                target=self._feedback_poll_loop, daemon=True, name="PhoneCtrlFeedbackThread"
            )
            self._feedback_thread.start()

        for s in self.slots:
            if s._macro_thread is None or not s._macro_thread.is_alive():
                s._macro_thread = threading.Thread(
                    target=self._macro_worker_loop,
                    args=(s.slot_idx,),
                    daemon=True,
                    name=f"PhoneCtrlMacroP{s.slot_idx + 1}",
                )
                s._macro_thread.start()

        self.send_command({"cmd": "session", "active": True, "in_song": False})
        return True

    def stop_psmove_streaming(self) -> None:
        """Stops streaming on all 4 slots and marks all virtual PS Move channels inactive."""
        shms: List[PSMoveSharedMemory] = []
        with self._lock:
            self._psmove_streaming = False
            for s in self.slots:
                s.in_song = False
                s._macro_queue.clear()
                s._macro_active = False
                s._macro_event.set()
                if s._psmove_shm is not None:
                    shms.append(s._psmove_shm)
        for shm in shms:
            try:
                shm.write_inactive()
            except Exception:
                pass
        self.send_command({"cmd": "session", "active": False, "in_song": False})

    def _enqueue_psmove_action(self, action: str, slot_idx: int = 0) -> bool:
        """Queues a pure native PS Move ZCM2 flick or button macro for one specific player slot."""
        act = str(action or "").strip().lower()
        if act not in _VALID_NAV_ACTIONS or slot_idx < 0 or slot_idx >= self.MAX_SLOTS:
            return False
        slot = self.slots[slot_idx]
        with self._lock:
            if not self._psmove_streaming or slot._psmove_shm is None:
                return False
            slot._macro_queue.append(act)
            if slot._macro_thread is None or not slot._macro_thread.is_alive():
                slot._macro_thread = threading.Thread(
                    target=self._macro_worker_loop,
                    args=(slot_idx,),
                    daemon=True,
                    name=f"PhoneCtrlMacroP{slot_idx + 1}",
                )
                slot._macro_thread.start()
        slot._macro_event.set()
        return True

    def _execute_psmove_action(self, action: str, slot_idx: int = 0) -> None:
        """Executes one native PS Move synthetic Hold-T+Flick or button tap into slot_idx's SHM."""
        if slot_idx < 0 or slot_idx >= self.MAX_SLOTS:
            return
        slot = self.slots[slot_idx]
        with self._lock:
            shm = slot._psmove_shm
            streaming = self._psmove_streaming
            batt_code = encode_psmove_battery(
                slot.battery_pct if slot.battery_pct is not None else 100,
                is_charging=slot.is_charging,
            )
            sens = self.sensitivity
        if not streaming or shm is None:
            return

        with self._lock:
            slot._macro_active = True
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
                        filt_accel = slot.latest_accel_g
                        filt_gyro = slot.latest_gyro_rad_s
                        base_btns = dict(slot.latest_buttons)
                        trig = slot.latest_trigger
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
                        filt_accel = slot.latest_accel_g
                        filt_gyro = slot.latest_gyro_rad_s
                        base_btns = dict(slot.latest_buttons)
                        trig = slot.latest_trigger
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
                slot._macro_active = False

    def _macro_worker_loop(self, slot_idx: int) -> None:
        """Executes queued native PS Move flicks and button taps for one player slot sequentially."""
        slot = self.slots[slot_idx]
        while self._psmove_streaming:
            act: Optional[str] = None
            with self._lock:
                if slot._macro_queue:
                    act = slot._macro_queue.popleft()
                else:
                    slot._macro_event.clear()
            if act is None:
                slot._macro_event.wait(timeout=0.25)
                continue
            try:
                self._execute_psmove_action(act, slot_idx=slot_idx)
            except Exception:
                pass

    # Phones stream IMU at ~60 Hz; beyond this age the last gyro sample is no longer motion
    STALE_GYRO_S = 0.15

    def _feedback_poll_loop(self) -> None:
        """
        Polls Just Dance RGB Player Color, BPM song-beat Auto Dance Lock state, & Gold Move rumble
        for all 4 independent PS Move slots (~60 Hz) and keeps active slots alive during brief
        Wi-Fi hiccups (2.5 s reconnect grace).
        """
        while self.running and self._psmove_streaming:
            try:
                now = time.perf_counter()
                sens = self.sensitivity
                sync_fb = self.sync_feedback

                for slot in self.slots:
                    with self._lock:
                        shm = slot._psmove_shm
                        connected = slot.is_client_connected
                        sensors_on = slot.sensors_active
                        last_pkt = slot.last_packet_time
                        filt_accel = slot.latest_accel_g
                        filt_gyro = slot.latest_gyro_rad_s
                        btns = dict(slot.latest_buttons)
                        trig = slot.latest_trigger
                        batt = slot.battery_pct
                        chg = slot.is_charging
                        macro_busy = slot._macro_active

                    if shm is None:
                        continue

                    recently_active = (last_pkt > 0.0) and ((now - last_pkt) <= 2.5)
                    if not macro_busy:
                        if connected or recently_active:
                            if (now - last_pkt) >= 0.045 and (sensors_on or recently_active):
                                # Keep the slot alive, but never replay a stale swing as endless rotation
                                if (now - last_pkt) > self.STALE_GYRO_S:
                                    filt_gyro = (0.0, 0.0, 0.0)
                                if not recently_active:
                                    btns, trig = {}, 0
                                acc_counts, gyro_counts = phone_imu_to_psmove_counts(
                                    filt_accel, filt_gyro, sensitivity=sens
                                )
                                btn_mask = buttons_dict_to_psmove_mask(
                                    btns, trigger_analog=trig, include_menu_face_buttons=True
                                )
                                batt_code = encode_psmove_battery(
                                    batt if batt is not None else 100, is_charging=chg
                                )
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
                    game_conn = bool(fb.get("game_connected", False))
                    fb_seq = int(fb.get("fb_seq", 0))
                    out_reports = int(fb.get("output_reports", 0))
                    game_rumble_now = rumble if game_conn else 0
                    if game_conn:
                        in_song, beat_hit, player_rgb = slot._beat_detector.update(raw_rgb, now)
                    else:
                        if slot._beat_detector.in_song:
                            slot._beat_detector.reset()
                        in_song = False
                        beat_hit = False
                        player_rgb = slot._beat_detector.player_rgb

                    ctrl_rumble_now = 0
                    if connected:
                        if slot._last_sent_in_song is None or in_song != slot._last_sent_in_song:
                            slot._last_sent_in_song = in_song
                            self.send_command({"cmd": "song_state", "in_song": bool(in_song)}, slot_idx=slot.slot_idx)

                        rumble_edge = (
                            (game_rumble_now > 0 and slot._last_sent_rumble <= 0)
                            or (game_rumble_now == 0 and slot._last_sent_rumble > 0)
                            or abs(game_rumble_now - slot._last_sent_rumble) >= 20
                        )
                        if sync_fb and (
                            player_rgb != slot._last_sent_rgb
                            or beat_hit
                            or rumble_edge
                            or (now - slot._last_push_t) >= 2.0
                        ):
                            slot._last_sent_rgb = player_rgb
                            slot._last_sent_rumble = game_rumble_now
                            slot._last_push_t = now
                            self.send_command(
                                {
                                    "cmd": "feedback",
                                    "r": player_rgb[0],
                                    "g": player_rgb[1],
                                    "b": player_rgb[2],
                                    "rumble": game_rumble_now,
                                    "beat": bool(beat_hit),
                                },
                                slot_idx=slot.slot_idx,
                            )
                        ctrl_rumble_now = max(0, slot._last_sent_rumble) if sync_fb else 0

                    with self._lock:
                        slot.in_song = in_song
                        slot._last_feedback_rgb = player_rgb
                        slot._last_feedback_rumble = game_rumble_now
                        slot._last_applied_rumble = ctrl_rumble_now

                    if (
                        game_rumble_now != slot._rumble_prev_game
                        or ctrl_rumble_now != slot._rumble_prev_ctrl
                    ):
                        pulse_dur_ms = None
                        peak_g = None
                        peak_c = None
                        was_active = slot._rumble_prev_game > 0 or slot._rumble_prev_ctrl > 0
                        is_active = game_rumble_now > 0 or ctrl_rumble_now > 0
                        if not was_active and is_active:
                            slot._rumble_pulse_start_t = now
                            slot._rumble_peak_game = game_rumble_now
                            slot._rumble_peak_ctrl = ctrl_rumble_now
                        elif was_active and is_active:
                            if game_rumble_now > slot._rumble_peak_game:
                                slot._rumble_peak_game = game_rumble_now
                            if ctrl_rumble_now > slot._rumble_peak_ctrl:
                                slot._rumble_peak_ctrl = ctrl_rumble_now
                        elif was_active and not is_active:
                            pulse_dur_ms = (
                                (now - slot._rumble_pulse_start_t) * 1000.0
                                if slot._rumble_pulse_start_t > 0.0
                                else 0.0
                            )
                            peak_g = slot._rumble_peak_game
                            peak_c = slot._rumble_peak_ctrl
                            slot._rumble_pulse_start_t = 0.0
                            slot._rumble_peak_game = 0
                            slot._rumble_peak_ctrl = 0
                        try:
                            from sensor.session_logger import get_session_logger
                            get_session_logger().log_rumble_event(
                                source="phone_ctrl",
                                game_rumble=game_rumble_now,
                                ctrl_rumble=ctrl_rumble_now,
                                prev_game_rumble=slot._rumble_prev_game,
                                prev_ctrl_rumble=slot._rumble_prev_ctrl,
                                duration_ms=pulse_dur_ms,
                                peak_game=peak_g,
                                peak_ctrl=peak_c,
                                rgb=player_rgb,
                                slot=slot.slot_idx + 1,
                                in_song=in_song,
                                fb_seq=fb_seq,
                                output_reports=out_reports,
                            )
                        except Exception:
                            pass
                        slot._rumble_prev_game = game_rumble_now
                        slot._rumble_prev_ctrl = ctrl_rumble_now
            except Exception:
                pass
            time.sleep(0.012)

    def _slot_status_locked(self, slot: PhoneControllerSlot, now: float) -> Dict[str, Any]:
        if slot.last_packet_time > 0 and (now - slot.last_packet_time) > 1.5:
            hz = 0.0
        else:
            hz = slot.measured_hz
        recently_active = (slot.last_packet_time > 0.0) and ((now - slot.last_packet_time) <= 2.5)
        ax, ay, az = slot.latest_accel_g
        tot_g = math.sqrt(ax * ax + ay * ay + az * az)
        active_btns = [k for k, v in slot.latest_buttons.items() if v]
        return {
            "slot_idx": slot.slot_idx,
            "slot": slot.slot_idx + 1,
            "reserved": slot.reserved,
            "connected": slot.is_client_connected,
            "reconnecting": bool(slot.reserved and not slot.is_client_connected),
            "sensors_active": slot.sensors_active,
            "recently_active": recently_active,
            "streaming": bool(self._psmove_streaming and (slot.is_client_connected or recently_active)),
            "client_ip": slot.client_ip,
            "device_name": slot.client_device_name,
            "platform": slot.client_platform,
            "hz": round(float(hz), 1),
            "battery": slot.battery_pct,
            "is_charging": slot.is_charging,
            "accel_g": (round(ax, 3), round(ay, 3), round(az, 3)),
            "total_g": round(tot_g, 2),
            "buttons": active_btns,
            "rgb": slot._last_feedback_rgb,
            "rumble": slot._last_feedback_rumble,
            "rumble_game": slot._last_feedback_rumble,
            "rumble_ctrl": slot._last_applied_rumble,
            "in_song": slot.in_song,
            "total_packets": slot.total_packets,
        }

    def get_slots_status(self) -> List[Dict[str, Any]]:
        with self._lock:
            now = time.perf_counter()
            return [self._slot_status_locked(s, now) for s in self.slots]

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            now = time.perf_counter()
            slots_st = [self._slot_status_locked(s, now) for s in self.slots]
            connected_cnt = sum(1 for st in slots_st if st["connected"])
            reserved_cnt = sum(1 for st in slots_st if st["reserved"])
            primary = next((st for st in slots_st if st["connected"]), None)
            if primary is None:
                primary = next((st for st in slots_st if st["reserved"]), slots_st[0])
            return {
                "running": self.running,
                "connected": connected_cnt > 0,
                "connected_count": connected_cnt,
                "reserved_count": reserved_cnt,
                "max_slots": self.MAX_SLOTS,
                "slots": slots_st,
                "sensors_active": any(st["sensors_active"] for st in slots_st),
                "recently_active": any(st["recently_active"] for st in slots_st),
                "streaming": self._psmove_streaming,
                "client_ip": primary["client_ip"],
                "device_name": primary["device_name"],
                "platform": primary["platform"],
                "hz": primary["hz"],
                "battery": primary["battery"],
                "is_charging": primary["is_charging"],
                "accel_g": primary["accel_g"],
                "total_g": primary["total_g"],
                "buttons": primary["buttons"],
                "url": self.get_url() if self.running else "",
                "port": self.actual_port,
                "tls": self._ssl_ctx is not None,
                "rgb": primary["rgb"],
                "rumble": primary["rumble"],
                "rumble_game": primary["rumble_game"],
                "rumble_ctrl": primary["rumble_ctrl"],
                "in_song": any(st["in_song"] for st in slots_st),
                "total_packets": sum(st["total_packets"] for st in slots_st),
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
                s.listen(16)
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

        for s in self.slots:
            mt = s._macro_thread
            if mt is not None and mt.is_alive():
                mt.join(timeout=1.0)
            s._macro_thread = None

        socks_to_close: List[socket.socket] = []
        shms_to_close: List[PSMoveSharedMemory] = []
        with self._lock:
            for s in self.slots:
                if s.client_sock is not None:
                    socks_to_close.append(s.client_sock)
                    s.client_sock = None
                if s._psmove_shm is not None and s._owns_shm:
                    shms_to_close.append(s._psmove_shm)
                s._psmove_shm = None
                s.clear_reservation()
            if self._server_sock is not None:
                socks_to_close.append(self._server_sock)
                self._server_sock = None

        for sock in socks_to_close:
            try:
                sock.close()
            except Exception:
                pass
        for shm in shms_to_close:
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
            client_id = str((qs.get("cid") or [""])[0]).strip()[:64]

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
                self._serve_websocket(conn, addr[0], client_id=client_id, initial_buf=leftover)
                return

            if path == "/sfx/gold-move.mp3":
                if not token_valid:
                    conn.sendall(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
                    return
                sfx_bytes = load_gold_move_sfx_bytes()
                if not sfx_bytes:
                    conn.sendall(b"HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n")
                    return
                hdr = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: audio/mpeg\r\n"
                    f"Content-Length: {len(sfx_bytes)}\r\n"
                    "Cache-Control: private, max-age=3600\r\n"
                    "Referrer-Policy: no-referrer\r\n"
                    "X-Content-Type-Options: nosniff\r\n"
                    "Connection: close\r\n\r\n"
                )
                conn.sendall(hdr.encode("ascii") + sfx_bytes)
                return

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
                if "__NOSLEEP_MP4_B64__" in html:
                    html = html.replace("__NOSLEEP_MP4_B64__", _NOSLEEP_MP4_B64)
                if "__GOLD_SFX_MP3_B64__" in html:
                    sfx_raw = load_gold_move_sfx_bytes()
                    sfx_b64 = base64.b64encode(sfx_raw).decode("ascii") if sfx_raw else ""
                    html = html.replace("__GOLD_SFX_MP3_B64__", sfx_b64)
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
    def _build_ws_frame(opcode: int, payload: bytes) -> bytes:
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
        return bytes(header) + payload

    def _ws_send_frame(self, slot: Optional[PhoneControllerSlot], conn: socket.socket, opcode: int, payload: bytes) -> bool:
        frame = self._build_ws_frame(opcode, payload)
        # Queue ALL frames (including Close 0x08) into the slot's single-owner outbox so SSLSocket
        # recv() and sendall() never race across threads (OpenSSL SSL* is NOT thread-safe for concurrent R+W).
        if slot is not None:
            with slot.ws_send_lock:
                if slot._ws_owner_sock is conn or slot.client_sock is conn:
                    if opcode == 0x08:
                        slot._ws_close_frame = frame
                        slot._ws_close_requested = True
                    else:
                        slot._ws_outbox.append(frame)
                    return True
            return False
        with self._lock:
            try:
                conn.sendall(frame)
                return True
            except Exception:
                return False

    def send_command(self, payload: Dict[str, Any], slot_idx: Optional[int] = None) -> bool:
        try:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        except Exception:
            return False

        targets: List[Tuple[PhoneControllerSlot, socket.socket]] = []
        with self._lock:
            if slot_idx is not None:
                if 0 <= slot_idx < self.MAX_SLOTS:
                    s = self.slots[slot_idx]
                    if s.client_sock is not None:
                        targets.append((s, s.client_sock))
            else:
                for s in self.slots:
                    if s.client_sock is not None:
                        targets.append((s, s.client_sock))
        if not targets:
            return False
        any_ok = False
        for s, sock in targets:
            if self._ws_send_frame(s, sock, 0x01, raw):
                any_ok = True
        return any_ok

    def _allocate_or_reclaim_slot(
        self,
        conn: socket.socket,
        client_ip: str,
        client_id: str,
    ) -> Tuple[Optional[PhoneControllerSlot], Optional[socket.socket]]:
        """
        Slot allocation policy:
          1. If `client_id` matches an already reserved slot, reclaim that exact slot exclusively
             (handles phone screen lock / temporary browser switch seamlessly).
          2. Else if `client_id` is empty, reclaim any disconnected reserved slot with the same IP.
          3. Otherwise assign the next empty (unreserved) slot in order (P1 -> P2 -> P3 -> P4).
          4. Return `(None, None)` if all 4 slots are occupied/reserved.
        """
        cid = str(client_id or "").strip()
        with self._lock:
            chosen: Optional[PhoneControllerSlot] = None
            if cid:
                for s in self.slots:
                    if s.reserved and s.client_id == cid:
                        chosen = s
                        break
            else:
                for s in self.slots:
                    if s.reserved and not s.is_client_connected and s.client_ip == client_ip:
                        chosen = s
                        break

            if chosen is None:
                for s in self.slots:
                    if not s.reserved:
                        chosen = s
                        break

            if chosen is None:
                return None, None

            prev_sock = chosen.client_sock
            chosen.reserved = True
            chosen.client_id = cid or f"ip:{client_ip}"
            chosen.client_sock = conn
            chosen.is_client_connected = True
            chosen.client_ip = client_ip
            chosen.reset_filters()
            chosen.reset_feedback_sync()
            return chosen, prev_sock

    def _serve_websocket(
        self,
        conn: socket.socket,
        client_ip: str,
        client_id: str = "",
        initial_buf: bytes = b"",
    ) -> None:
        conn.settimeout(8.0)
        read_buf = bytearray(initial_buf)

        slot, prev_sock = self._allocate_or_reclaim_slot(conn, client_ip, client_id)
        if slot is None:
            try:
                self._ws_send_frame(None, conn, 0x08, struct.pack("!H", 4409) + b"All 4 player slots are full")
            except Exception:
                pass
            return

        with slot.ws_send_lock:
            slot._ws_owner_sock = conn
            slot._ws_close_requested = False
            slot._ws_close_frame = None
            slot._ws_outbox.clear()

        if prev_sock is not None and prev_sock is not conn:
            try:
                prev_sock.close()
            except Exception:
                pass

        def _drain_outbox() -> bool:
            pending_frames: List[bytes] = []
            close_frame: Optional[bytes] = None
            close_after = False
            with slot.ws_send_lock:
                if slot._ws_owner_sock is not conn:
                    return False
                if slot._ws_outbox:
                    pending_frames = list(slot._ws_outbox)
                    slot._ws_outbox.clear()
                if slot._ws_close_requested:
                    close_after = True
                    close_frame = slot._ws_close_frame
                    slot._ws_close_frame = None
            for fr in pending_frames:
                try:
                    conn.sendall(fr)
                except Exception:
                    return False
            if close_after:
                if close_frame is not None:
                    try:
                        conn.sendall(close_frame)
                    except Exception:
                        pass
                return False
            return True

        def _recv_exact_buf(n: int) -> Optional[bytes]:
            deadline = time.perf_counter() + 8.0
            while len(read_buf) < n:
                if not _drain_outbox():
                    return None
                has_ssl_pending = bool(getattr(conn, "pending", lambda: 0)())
                if not has_ssl_pending:
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        raise socket.timeout("ws recv idle")
                    try:
                        rlist, _, _ = select.select([conn], [], [], min(0.012, rem))
                    except (OSError, ValueError):
                        return None
                    if not rlist:
                        continue
                chunk = conn.recv(max(4096, n - len(read_buf)))
                if not chunk:
                    return None
                read_buf.extend(chunk)
            out = bytes(read_buf[:n])
            del read_buf[:n]
            return out

        # Send initial slot assignment, session state, lock state, theme & player color immediately
        self.send_command(
            {
                "cmd": "welcome",
                "slot": slot.slot_idx + 1,
                "session_active": self._psmove_streaming,
                "in_song": bool(slot.in_song),
                "dark_mode": bool(self.dark_mode),
                "gold_rumble_threshold": int(GOLD_MOVE_RUMBLE_THRESHOLD),
                "gold_sfx_offset_s": float(GOLD_MOVE_SFX_OFFSET_S),
                "r": slot._last_feedback_rgb[0],
                "g": slot._last_feedback_rgb[1],
                "b": slot._last_feedback_rgb[2],
            },
            slot_idx=slot.slot_idx,
        )

        missed_pings = 0
        frag_buf = bytearray()
        frag_opcode: Optional[int] = None
        try:
            while self.running:
                try:
                    hdr = _recv_exact_buf(2)
                except socket.timeout:
                    missed_pings += 1
                    if missed_pings > 2:
                        break
                    if not self._ws_send_frame(slot, conn, 0x09, b"hb"):
                        break
                    continue
                if hdr is None:
                    break
                missed_pings = 0
                b0, b1 = hdr[0], hdr[1]
                fin = bool(b0 & 0x80)
                opcode = b0 & 0x0F
                masked = bool(b1 & 0x80)
                if not masked:
                    break
                plen = b1 & 0x7F
                if plen == 126:
                    ext = _recv_exact_buf(2)
                    if ext is None:
                        break
                    plen = struct.unpack("!H", ext)[0]
                elif plen == 127:
                    ext = _recv_exact_buf(8)
                    if ext is None:
                        break
                    plen = struct.unpack("!Q", ext)[0]
                if plen > 65536:
                    break
                mask_key = _recv_exact_buf(4)
                if mask_key is None:
                    break
                payload = _recv_exact_buf(plen) if plen > 0 else b""
                if payload is None:
                    break
                if plen > 0:
                    payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

                if opcode == 0x08:  # Close
                    break
                if opcode == 0x09:  # Ping
                    self._ws_send_frame(slot, conn, 0x0A, payload)
                    continue
                if opcode == 0x0A:  # Pong
                    continue

                if opcode == 0x01:
                    if not fin:
                        frag_buf = bytearray(payload)
                        frag_opcode = 0x01
                        continue
                    frag_buf.clear()
                    frag_opcode = None
                    full_payload = payload
                elif opcode == 0x00 and frag_opcode == 0x01:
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
                        self._process_client_message(msg, slot_idx=slot.slot_idx)
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            with slot.ws_send_lock:
                if slot._ws_owner_sock is conn:
                    slot._ws_owner_sock = None
                    slot._ws_close_requested = False
                    slot._ws_close_frame = None
            with self._lock:
                if slot.client_sock is conn:
                    slot.client_sock = None
                    slot.is_client_connected = False
                    slot.sensors_active = False
                    slot.measured_hz = 0.0
                    # Intentionally keep `slot.reserved = True` and `slot.client_id` so the same
                    # phone reclaims its exact player slot after screen lock or browser switch.

    def _process_client_message(self, msg: Dict[str, Any], slot_idx: int = 0) -> None:
        if slot_idx < 0 or slot_idx >= self.MAX_SLOTS:
            return
        slot = self.slots[slot_idx]
        mtype = str(msg.get("t", "")).strip().lower()
        if mtype == "ping":
            return
        if mtype == "hello":
            with self._lock:
                dev = str(msg.get("device") or "Smartphone")[:48]
                plat = str(msg.get("platform") or "other").strip().lower()
                if plat not in ("ios", "android"):
                    plat = "other"
                slot.client_device_name = dev
                slot.client_platform = plat
                if "battery" in msg:
                    raw_b = msg["battery"]
                    if raw_b is None:
                        slot.battery_pct = None
                    else:
                        try:
                            slot.battery_pct = max(0, min(100, int(raw_b)))
                        except Exception:
                            pass
                if "charging" in msg:
                    slot.is_charging = bool(msg["charging"])
            return

        if mtype == "battery":
            with self._lock:
                raw_b = msg.get("battery")
                if raw_b is None:
                    slot.battery_pct = None
                else:
                    try:
                        slot.battery_pct = max(0, min(100, int(raw_b)))
                    except Exception:
                        pass
                if "charging" in msg:
                    slot.is_charging = bool(msg["charging"])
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
                if not slot._gyro_bias_locked:
                    if abs(gx) < 0.25 and abs(gy) < 0.25 and abs(gz) < 0.25:
                        slot._gyro_bias_samples.append((gx, gy, gz))
                        if len(slot._gyro_bias_samples) >= 30:
                            n_b = float(len(slot._gyro_bias_samples))
                            slot._gyro_bias[0] = sum(s[0] for s in slot._gyro_bias_samples) / n_b
                            slot._gyro_bias[1] = sum(s[1] for s in slot._gyro_bias_samples) / n_b
                            slot._gyro_bias[2] = sum(s[2] for s in slot._gyro_bias_samples) / n_b
                            slot._gyro_bias_locked = True
                    else:
                        slot._gyro_bias_samples.clear()

                gx_c = gx - slot._gyro_bias[0]
                gy_c = gy - slot._gyro_bias[1]
                gz_c = gz - slot._gyro_bias[2]

                filt_accel, filt_gyro = slot._lpf.update((ax, ay, az), (gx_c, gy_c, gz_c), now)

                if isinstance(btns_raw, dict):
                    btns = {
                        str(k): bool(v)
                        for k, v in btns_raw.items()
                        if str(k) in _VALID_CONTROLLER_BUTTONS
                    }
                else:
                    btns = dict(slot.latest_buttons)

                trig = 255 if btns.get("r2") else 0

                slot.sensors_active = True
                slot.latest_accel_g = filt_accel
                slot.latest_gyro_rad_s = filt_gyro
                slot.latest_buttons = dict(btns)
                slot.latest_trigger = trig
                slot.last_packet_time = now
                slot.total_packets += 1
                slot._hz_counter += 1
                elapsed = now - slot._hz_last_time
                if elapsed >= 0.5:
                    slot.measured_hz = slot._hz_counter / elapsed
                    slot._hz_counter = 0
                    slot._hz_last_time = now
                streaming = self._psmove_streaming
                shm = slot._psmove_shm
                sens = self.sensitivity
                batt = slot.battery_pct
                chg = slot.is_charging
                macro_busy = slot._macro_active
                imu_obs = self._imu_observer
                obs_dev = slot.client_device_name
                obs_hz = slot.measured_hz

            if imu_obs is not None:
                try:
                    imu_obs(slot.slot_idx, obs_dev, filt_accel, filt_gyro, obs_hz, btns)
                except Exception:
                    pass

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
            return

        if mtype in ("nav", "key"):
            act_name = str(msg.get("k") or "").strip().lower()
            if act_name not in _VALID_NAV_ACTIONS:
                return
            now_key = time.perf_counter()
            with self._lock:
                if (now_key - slot._last_nav_key_ts) < 0.015:
                    return
                slot._last_nav_key_ts = now_key
            self._enqueue_psmove_action(act_name, slot_idx=slot_idx)
            return

        if mtype == "btn":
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
                slot.latest_buttons = dict(btns)
                slot.latest_trigger = trig
                streaming = self._psmove_streaming
                shm = slot._psmove_shm
                filt_accel = slot.latest_accel_g
                filt_gyro = slot.latest_gyro_rad_s
                sens = self.sensitivity
                batt = slot.battery_pct
                chg = slot.is_charging
                macro_busy = slot._macro_active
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
    "DEFAULT_SLOT_RGBS",
    "PhoneControllerServer",
    "PhoneControllerSlot",
    "build_silent_nosleep_mp4",
    "compute_synthetic_flick_frame",
    "get_phone_controller_server",
    "normalize_player_rgb",
    "phone_imu_to_psmove_counts",
]
