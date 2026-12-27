"""
Experimental Unified Phone WebApp Server (`WebApp Controller`, HTTPS/WSS :8445).

Serves `webapp/static/phone_webapp.html` (with Skalitz JS inlined) to iPhone (Safari) and Android (Chrome)
browsers over self-signed HTTPS/WSS and bridges each connected phone natively to `Legacy Lab.exe`'s built-in
WebSocket protocol (`webapp/legacylab_bridge.py`, zero DLL injection!):
  - Hand Tracking: native `JD_PhoneScoringData` accel stream, exact `JD_InputCollectionPhoneData`
    navigation, live `JD_ProfilePhoneUiData` (name/color/avatar), `JD_PhoneContext`, exact
    `JD_EnableAccelValuesSending` Auto Dance Lock, and `JD_Vibrate_ConsoleCommandData`.
  - Game-Driven Mode Selection: forwards `JD_CameraScoringSelection_ConsoleCommandData` (`open=1`),
    `JD_CalibrateCameraScoring_ConsoleCommandData`, and `JD_DisableCameraScoring_ConsoleCommandData`
    so the user can select **Hand Tracking** or **Camera Tracking** right on the phone when
    entering a song lobby (sending `JD_ScoringModeChange_PhoneCommandData` back to Legacy Lab).
"""
from __future__ import annotations

import base64
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import secrets
import select
import socket
import ssl
import struct
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

from webapp import load_static
from webapp.legacylab_bridge import (
    LEGACYLAB_DEFAULT_WS_PORT,
    LegacyLabPhoneClient,
    discover_legacylab_server,
    fetch_legacylab_resource,
)
from sensor.phone_camera import PhoneCameraServer, load_webapp_html
from sensor.tls_manager import SelfSignedTLSManager


_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_PHONE_WEBAPP_FIREWALL_RULE_NAME = "Legacy PSCam Sensor (Phone WebApp)"
_DEFAULT_PORT = 8445


def _resolve_pose_model_full_path() -> Optional[Path]:
    """Resolves the bundled offline `models/pose_landmarker_full.task` path for LAN serving."""
    try:
        from pose_backends.mediapipe.model_manager import get_model_path
        p = Path(get_model_path("full"))
        if p.is_file():
            return p
    except Exception:
        pass
    local_p = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"
    if local_p.is_file():
        return local_p
    return None


def _resolve_pose_model_lite_path() -> Optional[Path]:
    """Resolves the bundled offline `models/pose_landmarker_lite.task` for fast mobile CPU fallback."""
    try:
        from pose_backends.mediapipe.model_manager import ModelManager
        p = ModelManager.resolve_optional_lite_crop_model()
        if p is not None and p.is_file():
            return p
    except Exception:
        pass
    local_p = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_lite.task"
    if local_p.is_file():
        return local_p
    return None


class _WebAppPoseFilter:
    """
    33-landmark 3D One-Euro filter with one-frame spike confirmation for Phone WebApp on-device
    BlazePose worldLandmarks (`w`, 99 floats) before Legacy Lab scoring.

    A jump faster than a human limb is held for a single frame: if the next reading agrees with it,
    the motion was real and the filter catches up at once; otherwise it was a glitch and is dropped.
    """

    _RESET_GAP_S = 0.45
    _MAX_SPEED_M_S = 6.0      # Faster steps need confirmation by the next frame
    _JUMP_MARGIN_M = 0.12     # Landmark noise allowance on top of the speed limit
    _Z_JUMP_M = 0.30          # Monocular depth flips: mostly-Z jump that needs confirmation
    _MIN_CUTOFF_XY_HZ = 1.6
    _MIN_CUTOFF_Z_HZ = 1.0
    _BETA_XY = 9.0
    _BETA_Z = 6.0
    _DEADZONE_XY_M_S = 0.35   # Speeds below this are landmark noise, not motion
    _DEADZONE_Z_M_S = 0.90
    _SPEED_CUTOFF_HZ = 6.0

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._pos: Optional[List[float]] = None
        self._raw: List[float] = []
        self._vel: List[float] = []
        self._held: List[bool] = []
        self._last_ts: float = 0.0

    @staticmethod
    def _alpha(cutoff_hz: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff_hz)
        return dt / (dt + tau)

    def apply(self, world_99: List[float], vis_33: List[float], now_ts: float) -> List[float]:
        """Filters one frame. `now_ts` is the capture time in seconds (a clock restart resets the state)."""
        if len(world_99) != 99 or len(vis_33) != 33:
            return world_99
        elapsed = now_ts - self._last_ts
        self._last_ts = now_ts
        if self._pos is None or elapsed <= 0.0 or elapsed > self._RESET_GAP_S:
            self._pos = [float(x) for x in world_99]
            self._raw = list(self._pos)
            self._vel = [0.0] * 99
            self._held = [False] * 33
            return list(self._pos)

        dt = max(0.008, elapsed)
        a_speed = self._alpha(self._SPEED_CUTOFF_HZ, dt)
        max_jump = self._MAX_SPEED_M_S * dt + self._JUMP_MARGIN_M
        pos, raw, vel = self._pos, self._raw, self._vel

        for i in range(33):
            b = i * 3
            cur = [float(world_99[b + k]) for k in range(3)]
            d = [cur[k] - raw[b + k] for k in range(3)]
            raw[b : b + 3] = cur
            d_xy = math.hypot(d[0], d[1])
            is_jump = math.hypot(d_xy, d[2]) > max_jump or (
                abs(d[2]) > self._Z_JUMP_M and abs(d[2]) > 2.2 * d_xy
            )
            if is_jump and not self._held[i]:
                # First suspicious frame: keep the last position and wait for the next reading
                self._held[i] = True
                continue
            if self._held[i]:
                # Either a confirmed move or the return from a glitch. The raw step says nothing
                # about the real speed here, so measure it from the last trusted position.
                d = [(cur[k] - pos[b + k]) * 0.5 for k in range(3)]
                self._held[i] = False

            for k in range(3):
                vel[b + k] += a_speed * (d[k] / dt - vel[b + k])
            speed_xy = math.hypot(vel[b], vel[b + 1])
            speed_z = abs(vel[b + 2])
            a_xy = self._alpha(
                self._MIN_CUTOFF_XY_HZ + self._BETA_XY * max(0.0, speed_xy - self._DEADZONE_XY_M_S), dt
            )
            a_z = self._alpha(
                self._MIN_CUTOFF_Z_HZ + self._BETA_Z * max(0.0, speed_z - self._DEADZONE_Z_M_S), dt
            )
            if float(vis_33[i]) < 0.25:  # Occluded landmark: BlazePose is guessing
                a_xy *= 0.4
                a_z *= 0.4
            pos[b] += a_xy * (cur[0] - pos[b])
            pos[b + 1] += a_xy * (cur[1] - pos[b + 1])
            pos[b + 2] += a_z * (cur[2] - pos[b + 2])

        return list(pos)


# Default Just Dance Legacy Lab player colors (P1 Orange, P2 Blue, P3 Pink, P4 Green, P5 Purple, P6 Yellow)
SLOT_DEFAULT_RGB: List[List[int]] = [
    [255, 118, 20],   # P1 Orange
    [0, 140, 255],    # P2 Blue
    [236, 72, 153],   # P3 Pink
    [34, 197, 94],    # P4 Green
    [168, 85, 247],   # P5 Purple
    [234, 179, 8],    # P6 Yellow
]


SKALITZ_JS_PLACEHOLDER = "<!--__SKALITZ_JS__-->"
SKALITZ_JS_FILES = ("core.js", "imm.js", "body.js", "guards.js", "engine.js")


def skalitz_js_bundle() -> str:
    """The Skalitz JS (Lite) modules (webapp/static/skalitz_js/), in order, as one inline <script>."""
    parts = []
    for name in SKALITZ_JS_FILES:
        src = load_static(f"skalitz_js/{name}")
        if not src:
            return ""
        parts.append(src.replace("</script", "<\\/script"))
    return "<script>\n" + "\n".join(parts) + "\n</script>"


def _ws_encode_server_frame(opcode: int, payload: bytes) -> bytes:
    hdr = bytearray([0x80 | (opcode & 0x0F)])
    n = len(payload)
    if n < 126:
        hdr.append(n)
    elif n < 65536:
        hdr.append(126)
        hdr.extend(struct.pack("!H", n))
    else:
        hdr.append(127)
        hdr.extend(struct.pack("!Q", n))
    return bytes(hdr) + payload


class PhoneWebAppSlot:
    """Per-player connection slot (P1..P4) bridging one smartphone WSS to one Legacy Lab WS."""

    def __init__(self, slot_idx: int) -> None:
        self.slot_idx = int(slot_idx)
        self.reserved: bool = False
        self.client_id: str = ""
        self.client_sock: Optional[socket.socket] = None
        self.ws_send_lock = threading.Lock()
        self._ws_outbox: Deque[bytes] = deque(maxlen=128)
        self._ws_owner_sock: Optional[socket.socket] = None
        self._ws_close_frames: List[bytes] = []
        self._ws_close_requested: bool = False
        self.is_client_connected: bool = False
        self.client_ip: str = ""
        self.client_device_name: str = "Smartphone"
        self.client_platform: str = "other"
        self.sensors_active: bool = False
        self.measured_hz: float = 0.0
        self._hz_counter: int = 0
        self._hz_last_time: float = time.perf_counter()
        self.ll_client: Optional[LegacyLabPhoneClient] = None
        self._accel_batch: List[Tuple[float, float, float]] = []
        self._last_accel_flush: float = time.perf_counter()
        self.pose_filter = _WebAppPoseFilter()

    def enqueue_json(self, payload: Dict[str, Any]) -> bool:
        try:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        except Exception:
            return False
        fr = _ws_encode_server_frame(0x01, raw)
        with self.ws_send_lock:
            if self.client_sock is None:
                return False
            self._ws_outbox.append(fr)
            return True

    def stop_legacylab(self) -> None:
        cli = self.ll_client
        self.ll_client = None
        if cli is not None:
            try:
                cli.stop(wait=False)
            except Exception:
                pass

    def clear(self) -> None:
        self.stop_legacylab()
        self.reserved = False
        self.client_id = ""
        self.is_client_connected = False
        self.sensors_active = False
        self.client_ip = ""
        self.client_device_name = "Smartphone"
        self.client_platform = "other"
        self.measured_hz = 0.0
        self._accel_batch.clear()
        self.pose_filter.reset()
        with self.ws_send_lock:
            self._ws_outbox.clear()


class PhoneWebAppServer:
    """
    HTTPS/WSS daemon server (:8445) for the experimental Unified Phone WebApp (`WebApp Controller`).
    Supports up to 6 phones simultaneously bridged natively to `Legacy Lab.exe`.
    """

    MAX_SLOTS: int = 6

    def __init__(self, port: int = _DEFAULT_PORT) -> None:
        self.preferred_port = int(port)
        self.actual_port = int(port)
        self.selected_ip: Optional[str] = None
        self._tls_san_ips: List[str] = []
        self.running: bool = False
        self.dark_mode: bool = False
        # Skalitz JS (Lite) refines the pose on the phone (cfg `webapp_skalitz_js`); `pose_record` writes the
        # points the phone sends to logs/webapp_pose_<date>.jsonl (cfg `webapp_pose_record`, points only)
        self.skalitz_js: bool = True
        self.pose_record: bool = False
        self._pose_rec_lock = threading.Lock()
        self._pose_rec_path: Optional[Path] = None
        self._server_sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._ssl_ctx: Optional[ssl.SSLContext] = None
        self._lock = threading.RLock()
        self._conn_sem = threading.Semaphore(16)
        self._auth_fail_log: Dict[str, List[float]] = {}
        self.session_token: str = secrets.token_urlsafe(12)
        self.slots: List[PhoneWebAppSlot] = [PhoneWebAppSlot(i) for i in range(self.MAX_SLOTS)]

        # Cached Legacy Lab discovery status (polled lazily, non-blocking)
        self._ll_info: Optional[Dict[str, Any]] = None
        self._ll_probe_ts: float = 0.0

    # --- LAN IP & Firewall helpers (reusing PhoneCameraServer utilities) ---
    @staticmethod
    def list_local_lan_ips() -> List[Dict[str, Any]]:
        return PhoneCameraServer.list_local_lan_ips()

    def get_active_ip(self) -> str:
        ranked = self.list_local_lan_ips()
        if self.selected_ip and any(r["ip"] == self.selected_ip for r in ranked):
            return self.selected_ip
        return ranked[0]["ip"] if ranked else "127.0.0.1"

    def set_preferred_ip(self, ip: str) -> str:
        ip = str(ip or "").strip()
        with self._lock:
            self.selected_ip = ip or None
            if self.running and ip and ip not in self._tls_san_ips:
                self._rebuild_tls_context()
        return self.get_active_ip()

    @property
    def is_client_connected(self) -> bool:
        """Returns True if at least one smartphone slot is currently connected."""
        return any(s.is_client_connected for s in self.slots)

    def get_url(self) -> str:
        scheme = "https" if self._ssl_ctx is not None else "http"
        return f"{scheme}://{self.get_active_ip()}:{self.actual_port}/?t={self.session_token}"

    def regenerate_token(self) -> str:
        with self._lock:
            self.session_token = secrets.token_urlsafe(12)
            return self.session_token

    def set_dark_mode(self, enabled: bool) -> None:
        self.dark_mode = bool(enabled)
        for s in self.slots:
            if s.is_client_connected:
                s.enqueue_json({"t": "theme", "dark": self.dark_mode})

    def _record_pose(self, slot_idx: int, msg: Dict[str, Any]) -> None:
        """Appends one `cam_pose` (points only: seq, ts, procMs, w, raw wr, v, sk) to the day's JSONL file."""
        try:
            line = json.dumps({
                "slot": int(slot_idx), "seq": msg.get("seq"), "ts": msg.get("ts"), "procMs": msg.get("procMs"),
                "sk": 1 if msg.get("sk") else 0, "w": msg.get("w"), "wr": msg.get("wr"), "v": msg.get("v"),
            }, separators=(",", ":"))
            with self._pose_rec_lock:
                if self._pose_rec_path is None:
                    from sensor.config_manager import get_logs_dir
                    self._pose_rec_path = Path(get_logs_dir()) / time.strftime("webapp_pose_%Y%m%d_%H%M%S.jsonl")
                with self._pose_rec_path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:
            pass

    @staticmethod
    def check_windows_firewall_rule(port: int) -> Dict[str, Any]:
        return PhoneCameraServer.check_windows_firewall_rule(port, rule_name=_PHONE_WEBAPP_FIREWALL_RULE_NAME)

    @staticmethod
    def add_windows_firewall_rule(port: int) -> Tuple[bool, str]:
        return PhoneCameraServer.ensure_windows_firewall_rule(port, rule_name=_PHONE_WEBAPP_FIREWALL_RULE_NAME)

    def _rebuild_tls_context(self) -> None:
        ranked = self.list_local_lan_ips()
        ips = [r["ip"] for r in ranked[:8]]
        if self.selected_ip and self.selected_ip not in ips:
            ips.insert(0, self.selected_ip)
        if "127.0.0.1" not in ips:
            ips.append("127.0.0.1")
        try:
            primary_ip = ips[0] if ips else "127.0.0.1"
            ctx = SelfSignedTLSManager.create_ssl_context(primary_ip, extra_ips=ips, service_name="phone_webapp")
            self._ssl_ctx = ctx
            self._tls_san_ips = list(ips)
        except Exception:
            self._ssl_ctx = None
            self._tls_san_ips = []

    def start(self) -> bool:
        with self._lock:
            if self.running:
                return True
            self._auth_fail_log.clear()
            self._rebuild_tls_context()

            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            bound_port = self.preferred_port
            try:
                srv.bind(("0.0.0.0", bound_port))
            except OSError:
                srv.bind(("0.0.0.0", 0))
            bound_port = srv.getsockname()[1]
            srv.listen(16)
            srv.settimeout(0.5)
            self._server_sock = srv
            self.actual_port = int(bound_port)
            self.running = True

            self._accept_thread = threading.Thread(
                target=self._accept_loop,
                name="PhoneWebAppAccept",
                daemon=True,
            )
            self._accept_thread.start()
            scheme = "https" if self._ssl_ctx is not None else "http"
            print(f"[PHONE-WEBAPP] Server listening on {scheme}://{self.get_active_ip()}:{self.actual_port}/?t=<redacted>")
            return True

    def stop(self) -> None:
        with self._lock:
            self.running = False
            srv = self._server_sock
            self._server_sock = None
        if srv is not None:
            try:
                srv.close()
            except Exception:
                pass
        self.disconnect_all(rotate_token=False)
        thr = self._accept_thread
        if thr is not None and thr.is_alive() and thr is not threading.current_thread():
            thr.join(timeout=1.5)
        self._accept_thread = None

    def disconnect_slot(self, slot_idx: int) -> bool:
        """Disconnects and clears a single player slot (0..MAX_SLOTS-1) without affecting other players."""
        idx = int(slot_idx)
        if idx < 0 or idx >= len(self.slots):
            return False
        sock: Optional[socket.socket] = None
        owned_by_ws_loop = False
        with self._lock:
            slot = self.slots[idx]
            if not (slot.reserved or slot.is_client_connected or slot.client_sock is not None):
                return False
            sock = slot.client_sock
            slot.client_sock = None
            slot.clear()
        if sock is not None:
            kick_fr = _ws_encode_server_frame(0x01, b'{"t":"kicked"}')
            close_fr = _ws_encode_server_frame(0x08, struct.pack("!H", 4401) + b"Removed from player slot")
            with slot.ws_send_lock:
                if slot._ws_owner_sock is sock:
                    owned_by_ws_loop = True
                    slot._ws_close_frames = [kick_fr, close_fr]
                    slot._ws_close_requested = True
            if not owned_by_ws_loop:
                try:
                    sock.sendall(kick_fr)
                    sock.sendall(close_fr)
                except Exception:
                    pass
                try:
                    sock.close()
                except Exception:
                    pass
        return True

    def disconnect_all(self, rotate_token: bool = True) -> None:
        direct_close_socks: List[socket.socket] = []
        close_fr = _ws_encode_server_frame(0x08, struct.pack("!H", 4401) + b"Disconnected")
        with self._lock:
            for s in self.slots:
                sock = s.client_sock
                s.client_sock = None
                s.clear()
                if sock is not None:
                    with s.ws_send_lock:
                        if s._ws_owner_sock is sock:
                            s._ws_close_frames = [close_fr]
                            s._ws_close_requested = True
                        else:
                            direct_close_socks.append(sock)
            if rotate_token:
                self.session_token = secrets.token_urlsafe(12)
        for sk in direct_close_socks:
            try:
                sk.close()
            except Exception:
                pass

    def probe_legacylab(self, max_age_s: float = 2.0) -> Optional[Dict[str, Any]]:
        now = time.perf_counter()
        if (now - self._ll_probe_ts) >= max_age_s:
            self._ll_probe_ts = now
            self._ll_info = discover_legacylab_server("127.0.0.1", timeout_s=0.18)
        return self._ll_info

    def get_status(self) -> Dict[str, Any]:
        ll_info = self.probe_legacylab(max_age_s=2.5)
        slots_out = []
        conn_cnt = 0
        with self._lock:
            for s in self.slots:
                ll_snap = s.ll_client.get_snapshot() if s.ll_client is not None else {}
                if s.is_client_connected:
                    conn_cnt += 1
                slots_out.append({
                    "slot": s.slot_idx,
                    "reserved": s.reserved,
                    "connected": s.is_client_connected,
                    "device_name": s.client_device_name,
                    "platform": s.client_platform,
                    "sensors_active": s.sensors_active,
                    "hz": round(s.measured_hz, 1),
                    "ll_connected": bool(ll_snap.get("handshake_done", False)),
                    "scoring_mode": str(ll_snap.get("scoring_mode") or "hand"),
                    "in_song": bool(ll_snap.get("accel_enabled", False)),
                    "profile_name": str((ll_snap.get("profile") or {}).get("name") or ""),
                    "rgb": (ll_snap.get("profile") or {}).get("rgb")
                    or list(SLOT_DEFAULT_RGB[s.slot_idx % len(SLOT_DEFAULT_RGB)]),
                })
        return {
            "running": self.running,
            "port": self.actual_port,
            "connected_count": conn_cnt,
            "max_slots": self.MAX_SLOTS,
            "slots": slots_out,
            "legacylab_detected": ll_info is not None,
            "legacylab_console": str((ll_info or {}).get("consoleName") or ""),
            "legacylab_port": int((ll_info or {}).get("port") or LEGACYLAB_DEFAULT_WS_PORT),
        }

    def _accept_loop(self) -> None:
        while self.running:
            srv = self._server_sock
            if srv is None:
                break
            try:
                raw_conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if not self._conn_sem.acquire(blocking=False):
                try:
                    raw_conn.close()
                except Exception:
                    pass
                continue
            try:
                threading.Thread(
                    target=self._handle_connection_guarded,
                    args=(raw_conn, addr[0]),
                    daemon=True,
                    name="PhoneWebAppConn",
                ).start()
            except Exception:
                try:
                    raw_conn.close()
                except Exception:
                    pass
                self._conn_sem.release()

    def _is_auth_rate_limited(self, client_ip: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hist = [t for t in self._auth_fail_log.get(client_ip, []) if (now - t) < 60.0]
            if hist:
                self._auth_fail_log[client_ip] = hist
            else:
                self._auth_fail_log.pop(client_ip, None)
            return len(hist) >= 10

    def _record_auth_failure(self, client_ip: str) -> None:
        now = time.monotonic()
        with self._lock:
            if len(self._auth_fail_log) > 256:
                self._auth_fail_log = {
                    k: v
                    for k, times in self._auth_fail_log.items()
                    if (v := [t for t in times if (now - t) < 60.0])
                }
                while len(self._auth_fail_log) > 256:
                    oldest_ip = min(self._auth_fail_log, key=lambda ip: self._auth_fail_log[ip][-1])
                    self._auth_fail_log.pop(oldest_ip, None)
            hist = [t for t in self._auth_fail_log.get(client_ip, []) if (now - t) < 60.0]
            hist.append(now)
            self._auth_fail_log[client_ip] = hist

    def _handle_connection_guarded(self, raw_conn: socket.socket, client_ip: str) -> None:
        try:
            self._handle_connection(raw_conn, client_ip)
        finally:
            try:
                raw_conn.close()
            except Exception:
                pass
            self._conn_sem.release()

    def _handle_connection(self, raw_conn: socket.socket, client_ip: str) -> None:
        raw_conn.settimeout(5.0)
        try:
            raw_conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass
        conn: socket.socket = raw_conn
        is_tls = False
        try:
            try:
                first_byte = raw_conn.recv(1, socket.MSG_PEEK)
                if not first_byte:
                    return
                if first_byte[0] == 0x16 and self._ssl_ctx is not None:
                    conn = self._ssl_ctx.wrap_socket(raw_conn, server_side=True)
                    conn.settimeout(5.0)
                    is_tls = True
            except Exception:
                return

            req_buf = bytearray()
            hdr_deadline = time.perf_counter() + 5.0
            try:
                while b"\r\n\r\n" not in req_buf and len(req_buf) < 16384:
                    rem = hdr_deadline - time.perf_counter()
                    if rem <= 0.0:
                        return
                    conn.settimeout(min(2.0, rem))
                    chunk = conn.recv(4096)
                    if not chunk:
                        return
                    req_buf.extend(chunk)
            except Exception:
                return

            sep = req_buf.find(b"\r\n\r\n")
            if sep < 0:
                return
            head_bytes = bytes(req_buf[:sep])
            leftover = bytes(req_buf[sep + 4 :])

            lines = head_bytes.decode("utf-8", errors="ignore").split("\r\n")
            if not lines:
                return
            parts = lines[0].split(" ")
            if len(parts) < 2:
                return
            target = parts[1]
            if not target.startswith("/") or target.startswith("//"):
                target = "/"
            parsed = urlsplit(target)
            path = parsed.path or "/"
            qs = parse_qs(parsed.query)
            token = (qs.get("t") or [""])[0]
            cid = (qs.get("cid") or [""])[0]

            headers: Dict[str, str] = {}
            for ln in lines[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            # Enforce HTTPS on LAN whenever TLS is active (redirect plain HTTP to our own LAN IP;
            # never reflect untrusted Host headers, preventing Open Redirect / Host Header Injection)
            if self._ssl_ctx is not None and not is_tls:
                if path == "/ws" or headers.get("upgrade", "").lower() == "websocket":
                    self._send_http(conn, 426, "Upgrade Required", "text/plain", b"TLS Required (use wss://)")
                    return
                local_ip = self.get_active_ip()
                loc = f"https://{local_ip}:{self.actual_port}{target}".replace("\r", "").replace("\n", "")
                redir = (
                    "HTTP/1.1 302 Found\r\n"
                    f"Location: {loc}\r\n"
                    "Cache-Control: no-store\r\n"
                    "Content-Length: 0\r\n"
                    "Connection: close\r\n"
                    "\r\n"
                ).encode("ascii", errors="ignore")
                try:
                    conn.sendall(redir)
                except Exception:
                    pass
                return

            if path == "/favicon.ico":
                self._send_http(conn, 404, "Not Found", "text/plain", b"Not Found")
                return

            with self._lock:
                expected_token = self.session_token
            if not token or not secrets.compare_digest(token.encode("utf-8"), expected_token.encode("utf-8")):
                # Only bad tokens are limited: an old tab retrying must not lock out a fresh QR code
                if self._is_auth_rate_limited(client_ip):
                    self._send_http(conn, 429, "Too Many Requests", "text/plain", b"Too many authentication failures")
                    return
                self._record_auth_failure(client_ip)
                ws_key = headers.get("sec-websocket-key", "")
                if path == "/ws" and ws_key:
                    # A 403 reaches page JavaScript as a generic 1006 and it would retry forever;
                    # close code 4403 tells it the session is over. No slot or data is exposed.
                    accept = base64.b64encode(hashlib.sha1((ws_key + _WS_GUID).encode("ascii", "ignore")).digest())
                    conn.sendall(
                        b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        b"Sec-WebSocket-Accept: " + accept + b"\r\n\r\n"
                        + _ws_encode_server_frame(0x08, struct.pack("!H", 4403) + b"Session expired")
                    )
                    return
                body = load_webapp_html("expired_session.html").encode("utf-8")
                self._send_http(conn, 403, "Forbidden", "text/html; charset=utf-8", body)
                return

            # 1. WebSocket upgrade (/ws)
            if path == "/ws" and headers.get("upgrade", "").lower() == "websocket":
                ws_key = headers.get("sec-websocket-key", "")
                if not ws_key:
                    self._send_http(conn, 400, "Bad Request", "text/plain", b"Missing Sec-WebSocket-Key")
                    return
                accept = base64.b64encode(hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
                resp = (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n"
                    "\r\n"
                ).encode("ascii")
                conn.sendall(resp)
                self._serve_websocket(conn, client_ip, cid, leftover)
                return

            # 2. Local LAN MediaPipe Pose Full / Lite models (.task) streamed in 64KB chunks
            if path in ("/models/pose_landmarker_full.task", "/models/pose_landmarker_lite.task"):
                model_path = (
                    _resolve_pose_model_lite_path()
                    if path.endswith("_lite.task")
                    else _resolve_pose_model_full_path()
                )
                if model_path is None and path.endswith("_lite.task"):
                    model_path = _resolve_pose_model_full_path()
                if model_path is not None:
                    try:
                        file_size = model_path.stat().st_size
                        conn.settimeout(30.0)
                        hdr = (
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: application/octet-stream\r\n"
                            f"Content-Length: {file_size}\r\n"
                            "Cache-Control: public, max-age=86400\r\n"
                            "X-Content-Type-Options: nosniff\r\n"
                            "Connection: close\r\n"
                            "\r\n"
                        ).encode("ascii")
                        conn.sendall(hdr)
                        with model_path.open("rb") as mf:
                            while True:
                                chunk = mf.read(65536)
                                if not chunk:
                                    break
                                conn.sendall(chunk)
                        return
                    except Exception:
                        return
                self._send_http(conn, 404, "Not Found", "text/plain", b"Model Not Found")
                return

            # 3. Authenticated Legacy Lab resource image proxy (/ll-asset/resources/...)
            if path.startswith("/ll-asset/"):
                rel = path[len("/ll-asset") :]
                ll_info = self._ll_info or {}
                ll_port = int(ll_info.get("port") or LEGACYLAB_DEFAULT_WS_PORT)
                data, ctype = fetch_legacylab_resource(rel, host="127.0.0.1", port=ll_port)
                if data:
                    self._send_http(conn, 200, "OK", ctype, data)
                else:
                    self._send_http(conn, 404, "Not Found", "text/plain", b"Not Found")
                return

            # 4. Unified Phone WebApp HTML
            html = load_static("phone_webapp.html")
            html = (
                html.replace("__TOKEN__", expected_token)
                .replace("__DARK_MODE__", "true" if self.dark_mode else "false")
                .replace(SKALITZ_JS_PLACEHOLDER, skalitz_js_bundle())
            )
            self._send_http(conn, 200, "OK", "text/html; charset=utf-8", html.encode("utf-8"))
        finally:
            if conn is not raw_conn:
                try:
                    conn.close()
                except Exception:
                    pass

    @staticmethod
    def _send_http(conn: socket.socket, status: int, reason: str, ctype: str, body: bytes) -> None:
        safe_ctype = str(ctype or "application/octet-stream").replace("\r", "").replace("\n", "")
        hdr = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {safe_ctype}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Cache-Control: no-store\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "X-Frame-Options: DENY\r\n"
            "Referrer-Policy: no-referrer\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("ascii", errors="ignore")
        try:
            conn.sendall(hdr + body)
        except Exception:
            pass

    def _allocate_slot(self, conn: socket.socket, client_ip: str, cid: str) -> Tuple[Optional[PhoneWebAppSlot], Optional[socket.socket]]:
        clean_cid = str(cid or "").strip()
        with self._lock:
            chosen: Optional[PhoneWebAppSlot] = None
            if clean_cid:
                for s in self.slots:
                    if s.reserved and s.client_id == clean_cid:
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
            chosen.client_id = clean_cid or f"ip:{client_ip}"
            chosen.client_sock = conn
            chosen.is_client_connected = True
            chosen.client_ip = client_ip
            return chosen, prev_sock

    def _rewrite_asset_url(self, raw_path: Any) -> str:
        img = str(raw_path or "").strip()
        if img.startswith("/resources/"):
            return f"/ll-asset{img}?t={self.session_token}"
        if img.startswith("https://"):
            return img
        return ""

    def _rewrite_snapshot_assets(self, snap: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(snap or {})
        prof = dict(out.get("profile") or {})
        if prof:
            url = self._rewrite_asset_url(prof.get("image"))
            if url:
                prof["image_url"] = url
            out["profile"] = prof
        coach_url = self._rewrite_asset_url(out.get("coach_image"))
        if coach_url:
            out["coach_image_url"] = coach_url
        bg_url = self._rewrite_asset_url(out.get("song_bg"))
        if bg_url:
            out["song_bg_url"] = bg_url
        return out

    def _ensure_legacylab_client(self, slot: PhoneWebAppSlot) -> LegacyLabPhoneClient:
        if slot.ll_client is not None:
            return slot.ll_client

        def _rewrite_profile_image(prof: Dict[str, Any]) -> Dict[str, Any]:
            out = dict(prof or {})
            url = self._rewrite_asset_url(out.get("image"))
            if url:
                out["image_url"] = url
            return out

        def _on_ll_event(ev: Dict[str, Any]) -> None:
            # Rewrite Legacy Lab relative `/resources/...` asset paths through our HTTPS proxy
            et = ev.get("t")
            if et == "ll_profile":
                ev = {"t": "ll_profile", "profile": _rewrite_profile_image(ev.get("profile") or {})}
            elif et == "ll_coach":
                ev = {
                    "t": "ll_coach",
                    "coach_image_url": self._rewrite_asset_url(ev.get("coach_image")),
                    "song_bg_url": self._rewrite_asset_url(ev.get("song_bg")),
                }
            elif et == "ll_connected":
                ev = {"t": "ll_connected", "snapshot": self._rewrite_snapshot_assets(ev.get("snapshot") or {})}
            slot.enqueue_json(ev)

        ll_info = self.probe_legacylab(max_age_s=1.0) or {}
        ll_port = int(ll_info.get("port") or LEGACYLAB_DEFAULT_WS_PORT)
        cli = LegacyLabPhoneClient(
            phone_name=slot.client_device_name,
            phone_uuid=slot.client_id or f"webapp-p{slot.slot_idx + 1}",
            host="127.0.0.1",
            port=ll_port,
            on_event=_on_ll_event,
        )
        slot.ll_client = cli
        cli.start()
        return cli

    def _serve_websocket(self, conn: socket.socket, client_ip: str, cid: str, initial_buf: bytes) -> None:
        conn.settimeout(8.0)
        read_buf = bytearray(initial_buf)
        slot, prev_sock = self._allocate_slot(conn, client_ip, cid)
        if slot is None:
            try:
                conn.sendall(_ws_encode_server_frame(0x08, struct.pack("!H", 4409) + b"All 6 slots full"))
            except Exception:
                pass
            return

        with slot.ws_send_lock:
            slot._ws_owner_sock = conn
            slot._ws_close_requested = False
            slot._ws_close_frames = []
            slot._ws_outbox.clear()
        if prev_sock is not None and prev_sock is not conn:
            try:
                prev_sock.close()
            except Exception:
                pass

        # Connect (or reuse) native Legacy Lab WebSocket client for this phone slot
        ll_cli = self._ensure_legacylab_client(slot)
        snap = self._rewrite_snapshot_assets(ll_cli.get_snapshot())
        slot.enqueue_json({
            "t": "welcome",
            "slot": slot.slot_idx,
            "dark": self.dark_mode,
            "default_rgb": list(SLOT_DEFAULT_RGB[slot.slot_idx % len(SLOT_DEFAULT_RGB)]),
            "ll": snap,
            "skalitz": bool(self.skalitz_js),
            "rec": bool(self.pose_record),
        })

        def _drain_outbox() -> bool:
            pending: List[bytes] = []
            close_frames: List[bytes] = []
            close_after = False
            with slot.ws_send_lock:
                if slot._ws_owner_sock is not conn:
                    return False
                if slot._ws_outbox:
                    pending = list(slot._ws_outbox)
                    slot._ws_outbox.clear()
                if slot._ws_close_requested:
                    close_after = True
                    close_frames = list(slot._ws_close_frames)
                    slot._ws_close_frames = []
            for fr in pending:
                try:
                    conn.sendall(fr)
                except Exception:
                    return False
            if close_after:
                for cfr in close_frames:
                    try:
                        conn.sendall(cfr)
                    except Exception:
                        break
                return False
            return True

        def _recv_exact(n: int) -> Optional[bytes]:
            deadline = time.perf_counter() + 8.0
            while len(read_buf) < n:
                if not _drain_outbox():
                    return None
                has_ssl_pending = bool(getattr(conn, "pending", lambda: 0)())
                if not has_ssl_pending:
                    fast_poll = (
                        slot.ll_client is not None
                        and (
                            slot.ll_client.accel_enabled
                            or slot.ll_client.scoring_mode == "camera"
                            or slot.ll_client.camera_calibrating
                        )
                    )
                    wait_s = 0.004 if fast_poll else 0.015
                    rlist, _, _ = select.select([conn], [], [], wait_s)
                    if not rlist:
                        if time.perf_counter() > deadline:
                            return None
                        continue
                chunk = conn.recv(max(4096, n - len(read_buf)))
                if not chunk:
                    return None
                read_buf.extend(chunk)
                deadline = time.perf_counter() + 8.0
            out = bytes(read_buf[:n])
            del read_buf[:n]
            return out

        max_msg_bytes = 262144
        frag_op: Optional[int] = None
        frag_buf = bytearray()

        try:
            while self.running:
                hdr = _recv_exact(2)
                if not hdr:
                    break
                fin = bool(hdr[0] & 0x80)
                op = hdr[0] & 0x0F
                masked = bool(hdr[1] & 0x80)
                ln = hdr[1] & 0x7F
                if ln == 126:
                    ext = _recv_exact(2)
                    if not ext:
                        break
                    ln = struct.unpack("!H", ext)[0]
                elif ln == 127:
                    ext = _recv_exact(8)
                    if not ext:
                        break
                    ln = struct.unpack("!Q", ext)[0]
                if ln > max_msg_bytes or not masked:
                    # RFC 6455 §5.1: client-to-server frames MUST be masked and within size limit
                    break
                mask_key = _recv_exact(4)
                if not mask_key:
                    break
                payload = _recv_exact(ln) if ln > 0 else b""
                if payload is None:
                    break
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

                if op == 0x08:
                    break
                if op == 0x09:
                    with slot.ws_send_lock:
                        slot._ws_outbox.append(_ws_encode_server_frame(0x0A, payload[:125]))
                    _drain_outbox()
                    continue
                if op == 0x0A:
                    continue

                if op in (0x01, 0x02):
                    if not fin:
                        frag_op = op
                        frag_buf = bytearray(payload)
                        continue
                    msg_op = op
                    frag_op = None
                    frag_buf.clear()
                elif op == 0x00:
                    if frag_op is None or len(frag_buf) + len(payload) > max_msg_bytes:
                        break
                    frag_buf.extend(payload)
                    if not fin:
                        continue
                    msg_op = frag_op
                    payload = bytes(frag_buf)
                    frag_op = None
                    frag_buf.clear()
                else:
                    continue

                if msg_op == 0x01:
                    try:
                        msg = json.loads(payload.decode("utf-8", errors="ignore"))
                        if isinstance(msg, dict):
                            self._process_phone_message(slot, msg)
                    except Exception:
                        pass
                _drain_outbox()
        except Exception:
            pass
        finally:
            with slot.ws_send_lock:
                if slot._ws_owner_sock is conn:
                    slot._ws_owner_sock = None
                    slot._ws_close_requested = False
                    slot._ws_close_frames = []
            with self._lock:
                if slot.client_sock is conn:
                    slot.client_sock = None
                    slot.is_client_connected = False
                    slot.sensors_active = False
                    slot.measured_hz = 0.0

    def _process_phone_message(self, slot: PhoneWebAppSlot, msg: Dict[str, Any]) -> None:
        mtype = str(msg.get("t") or "").strip().lower()
        if mtype == "ping":
            return
        if mtype == "hello":
            dev = str(msg.get("device") or "Smartphone")[:48]
            plat = str(msg.get("platform") or "other").strip().lower()
            slot.client_device_name = dev
            slot.client_platform = plat if plat in ("ios", "android") else "other"
            if slot.ll_client is not None:
                slot.ll_client.phone_name = dev
            return

        ll = slot.ll_client
        if ll is None:
            return

        if mtype == "nav":
            action = str(msg.get("a") or "").strip()
            if action:
                ll.send_nav_action(action)
            return

        if mtype == "scoring_mode":
            want_cam = bool(msg.get("camera", False))
            ll.send_scoring_mode_change(want_cam)
            return

        if mtype == "cam_calib":
            stage = str(msg.get("stage") or "").strip().lower()
            if stage == "started":
                slot.pose_filter.reset()
                ll.send_camera_calibration_started()
            elif stage == "done":
                ll.send_camera_calibration_done()
            return

        if mtype == "coach":
            try:
                ll.send_change_coach(int(msg.get("id", 0)))
            except Exception:
                pass
            return

        if mtype == "cam_pose":
            now = time.perf_counter()
            w = msg.get("w")
            v = msg.get("v")
            n = msg.get("n")
            if (
                not isinstance(w, list)
                or not isinstance(v, list)
                or not isinstance(n, list)
                or len(w) != 99
                or len(v) != 33
                or len(n) != 66
            ):
                return
            try:
                seq = int(msg.get("seq", 0))
                proc_ms = float(msg.get("procMs", 0.0))
            except (TypeError, ValueError):
                return
            slot.sensors_active = True
            slot._hz_counter += 1
            el = now - slot._hz_last_time
            if el >= 0.5:
                slot.measured_hz = slot._hz_counter / el
                slot._hz_counter = 0
                slot._hz_last_time = now
            # Capture time measured on the phone: arrival time carries Wi-Fi jitter into the speeds
            capture_ts = now
            ts_ms = msg.get("ts")
            if isinstance(ts_ms, (int, float)) and math.isfinite(ts_ms):
                capture_ts = float(ts_ms) / 1000.0
            refined = bool(msg.get("sk"))
            if self.pose_record:
                self._record_pose(slot.slot_idx, msg)
            # Skalitz JS already refined the pose on the phone: a second filter would only add lag
            w_out = w if refined else slot.pose_filter.apply(w, v, capture_ts)
            ll.send_camera_pose(seq, proc_ms, w_out, v, n)
            return

        if mtype == "imu":
            now = time.perf_counter()
            try:
                ax = float(msg.get("ax", 0.0))
                ay = float(msg.get("ay", 1.0))
                az = float(msg.get("az", 0.0))
            except (TypeError, ValueError):
                return
            if not all(math.isfinite(v) for v in (ax, ay, az)):
                return
            slot.sensors_active = True
            slot._hz_counter += 1
            el = now - slot._hz_last_time
            if el >= 0.5:
                slot.measured_hz = slot._hz_counter / el
                slot._hz_counter = 0
                slot._hz_last_time = now

            if ll.accel_enabled:
                ll.send_accel_sample(ax, ay, az)


_GLOBAL_PHONE_WEBAPP_SERVER: Optional[PhoneWebAppServer] = None
_GLOBAL_LOCK = threading.Lock()


def get_phone_webapp_server(port: int = _DEFAULT_PORT) -> PhoneWebAppServer:
    global _GLOBAL_PHONE_WEBAPP_SERVER
    with _GLOBAL_LOCK:
        if _GLOBAL_PHONE_WEBAPP_SERVER is None:
            _GLOBAL_PHONE_WEBAPP_SERVER = PhoneWebAppServer(port=port)
        return _GLOBAL_PHONE_WEBAPP_SERVER


__all__ = [
    "PhoneWebAppSlot",
    "PhoneWebAppServer",
    "get_phone_webapp_server",
]
