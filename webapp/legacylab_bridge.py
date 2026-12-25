"""
Native Just Dance Legacy Lab WebSocket Controller Bridge (`v1.phonescoring.jd.ubisoft.com`).

Connects directly to `Legacy Lab.exe`'s built-in smartphone server (discovered via UDP :6000
and connected via TCP ws://127.0.0.1:<port>/legacylab/11bebfa47fc6888d5ebd4254) with ZERO
DLL injection:
  - Full handshake (`JD_PhoneDataCmdHandshakeHello` -> `HandshakeContinue` -> `SyncStart`/`Sync`/`SyncEnd`)
  - Automatic RFC 6455 `PING` (`PING_MSG#N`) -> `PONG` keepalive
  - Live game state forwarding:
      * `JD_ProfilePhoneUiData` / `JD_PhoneDancerCard_ConsoleCommandData` (name, RGB, avatar)
      * `JD_PhoneContext_ConsoleCommandData` (screen, back, sweat, stickers, group, songsoptions)
      * `JD_InputCollectionPhoneData` (exact menu navigation payloads: UP/DOWN/LEFT/RIGHT/VALID/BACK/TOUCH)
      * `JD_EnableAccelValuesSending_ConsoleCommandData` / `JD_DisableAccelValuesSending_ConsoleCommandData`
      * `JD_Vibrate_ConsoleCommandData` (pattern, intensity, durationMs, delayMs)
      * `JD_CameraScoringSelection_ConsoleCommandData` (game-driven Hand vs Camera prompt!)
      * `JD_CalibrateCameraScoring_ConsoleCommandData` / `JD_DisableCameraScoring_ConsoleCommandData`
  - Client -> Game commands:
      * `JD_PhoneScoringData` (`accelData`)
      * Cached `JD_Input_PhoneCommandData` / `JD_TouchFeedback_PhoneCommandData`
      * `JD_Pause_PhoneCommandData` / `JD_Unpause_PhoneCommandData` / `JD_StartGame_PhoneCommandData`
      * `JD_ScoringModeChange_PhoneCommandData` (`camera` / `cameraMode`)
      * `JD_CameraCalibrationStarted_PhoneCommandData` / `JD_CameraCalibrationDone_PhoneCommandData`
"""
from __future__ import annotations

import base64
from collections import deque
import json
import os
import select
import socket
import struct
import threading
import time
import urllib.request
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple


LEGACYLAB_UDP_PORT = 6000
LEGACYLAB_DEFAULT_WS_PORT = 8080
LEGACYLAB_WS_PATH = "/legacylab/11bebfa47fc6888d5ebd4254"
LEGACYLAB_WS_PROTOCOL = "v1.phonescoring.jd.ubisoft.com"
LEGACYLAB_DISCOVERY_QUERY = b"phonescoring.jd.ubisoft.com"

# Official Just Dance Next / Legacy Lab 6-player color palette (P1 Orange, P2 Blue, ...)
LEGACYLAB_PLAYER_PALETTE: List[List[int]] = [
    [255, 118, 20],   # P1 Orange
    [0, 140, 255],    # P2 Blue
    [236, 72, 153],   # P3 Pink
    [34, 197, 94],    # P4 Green
    [168, 85, 247],   # P5 Purple
    [234, 179, 8],    # P6 Yellow
]

# Native Legacy Lab UbiArt Action StringIDs accepted by `JD_Input_PhoneCommandData` (`input` uint32).
# `JD_InputCollectionPhoneData` only populates directional + VALID + TOUCH payloads, whereas
# menu shortcuts (Back, Sweat, Group/Friends, Stickers/Emoji) are dispatched via these exact IDs.
LEGACYLAB_INPUT_ACTION_IDS: Dict[str, int] = {
    "VALID": 0x40A15156,      # 1084313942
    "SELECT": 0x40A15156,
    "ENTER": 0x40A15156,
    "UP": 0xDBFA04FA,         # 3690595578
    "DOWN": 0x93164A9F,       # 2467711647
    "RIGHT": 0x418FAF9A,      # 1099935642
    "LEFT": 0xD9B1E95C,       # 3652315484
    "BACK": 0x93ACE78C,       # 2477582220
    "SWEAT": 0xF7B9CB96,      # 4156148630 -> [SWEAT] toggle
    "GROUP": 0x8252D95F,      # 2186467679 -> [WDFHOME]/[NEXTGROUP] friends & group panel
    "FRIENDS": 0x8252D95F,
    "STICKERS": 0x7DC950B2,   # 2110345394 -> fig_qc_open / stickers & emoji wheel
    "EMOJI": 0x7DC950B2,
    "FILTERS": 0x3D7BA1DF,    # 1031512543 -> StringID("MENU_REWARD_FULLSCREEN") -> OptionsPanel / Filters
    "SONGSOPTIONS": 0x3D7BA1DF,
    "QUICKSWITCH": 0x3D7BA1DF,  # 1031512543 -> StringID("MENU_REWARD_FULLSCREEN") -> [QUICKSWITCH] in Coach Lobby
    "DANCERCARD": 0x3D7BA1DF,
}


def discover_legacylab_server(host: str = "127.0.0.1", timeout_s: float = 0.6) -> Optional[Dict[str, Any]]:
    """
    Queries `Legacy Lab.exe`'s UDP :6000 discovery server.
    Returns dict `{platform, titleId, protocol, consoleName, port, host}` if running, else None.
    """
    sock: Optional[socket.socket] = None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(float(timeout_s))
        sock.sendto(LEGACYLAB_DISCOVERY_QUERY, (host, LEGACYLAB_UDP_PORT))
        raw, _ = sock.recvfrom(4096)
        data = json.loads(raw.decode("utf-8", errors="ignore"))
        if isinstance(data, dict) and "port" in data:
            data["host"] = host
            return data
    except Exception:
        return None
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
    return None


def fetch_legacylab_resource(path: str, host: str = "127.0.0.1", port: int = LEGACYLAB_DEFAULT_WS_PORT) -> Tuple[Optional[bytes], str]:
    """
    Fetches an image resource (e.g. `/resources/images/.../avatar_phone.png`) from Legacy Lab's
    local HTTP server so the HTTPS Phone WebApp can display it without mixed-content blocking.
    """
    from urllib.parse import unquote
    import posixpath

    raw_decoded = unquote(str(path or ""))
    if "\x00" in raw_decoded or "\\" in raw_decoded or "\r" in raw_decoded or "\n" in raw_decoded:
        return None, "application/octet-stream"
    norm_path = posixpath.normpath("/" + raw_decoded.lstrip("/"))
    if not norm_path.startswith("/resources/") or ".." in norm_path.split("/"):
        return None, "application/octet-stream"
    max_bytes = 4 * 1024 * 1024
    url = f"http://{host}:{int(port)}{norm_path}"
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            raw_ctype = str(resp.headers.get("Content-Type") or "image/png")
            ctype = raw_ctype.replace("\r", "").replace("\n", "").split(";")[0].strip() or "image/png"
            if not ctype.lower().startswith("image/"):
                ctype = "application/octet-stream"
            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                return None, "application/octet-stream"
            return data, ctype
    except Exception:
        return None, "application/octet-stream"


def _ws_encode_client_frame(opcode: int, payload: bytes) -> bytes:
    """Encodes a masked RFC 6455 client-to-server WebSocket frame."""
    mask = os.urandom(4)
    hdr = bytearray([0x80 | (opcode & 0x0F)])
    n = len(payload)
    if n < 126:
        hdr.append(0x80 | n)
    elif n < 65536:
        hdr.append(0x80 | 126)
        hdr.extend(struct.pack("!H", n))
    else:
        hdr.append(0x80 | 127)
        hdr.extend(struct.pack("!Q", n))
    hdr.extend(mask)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return bytes(hdr) + masked


class LegacyLabPhoneClient:
    """
    Maintains one persistent native WebSocket session with `Legacy Lab.exe` for a single
    smartphone player slot, translating game console commands into clean event dicts.
    """

    def __init__(
        self,
        *,
        phone_name: str = "LegacyPSCam Phone",
        phone_uuid: str = "",
        host: str = "127.0.0.1",
        port: int = LEGACYLAB_DEFAULT_WS_PORT,
        ws_path: str = LEGACYLAB_WS_PATH,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.phone_name = str(phone_name or "LegacyPSCam Phone")[:48]
        self.phone_uuid = str(phone_uuid or f"lpscam-{os.urandom(6).hex()}")
        self.host = str(host)
        self.port = int(port)
        self.ws_path = str(ws_path)
        self._on_event = on_event

        self._lock = threading.RLock()
        self._outbox_lock = threading.Lock()
        self._outbox: Deque[bytes] = deque(maxlen=256)
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._stop_event = threading.Event()

        # Live session state reported by Legacy Lab
        self.connected: bool = False
        self.handshake_done: bool = False
        self.phone_id: int = 0
        self.console_name: str = ""
        self.jd_version: str = ""
        self.accel_enabled: bool = False
        self.camera_selection_open: bool = False
        self.camera_availability: int = 0
        self.camera_calibrating: bool = False
        self.scoring_mode: str = "hand"  # "hand" | "camera"
        self.profile: Dict[str, Any] = {}
        self.coach_image: str = ""
        self.song_bg: str = ""
        self.context: Dict[str, Any] = {}
        self.available_inputs: Dict[str, str] = {}
        self.last_error: str = ""

    def start(self) -> bool:
        with self._lock:
            if self._running:
                return True
            self._running = True
            self._stop_event.clear()
            self.last_error = ""
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"LegacyLabWS-{self.phone_uuid[:8]}",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self, wait: bool = True) -> None:
        """
        Stops the session. With `wait=False` only signals the owning thread, which sends the close
        frame and closes its own socket (for callers on the UI thread or holding server locks).
        """
        with self._lock:
            self._running = False
        self._stop_event.set()
        # Enqueue close frame for the owning loop thread (never call sendall() cross-thread)
        try:
            with self._outbox_lock:
                self._outbox.append(_ws_encode_client_frame(0x08, struct.pack("!H", 1000)))
        except Exception:
            pass
        if not wait:
            return
        thr = self._thread
        if thr is not None and thr.is_alive() and thr is not threading.current_thread():
            thr.join(timeout=1.5)
        self._thread = None
        with self._lock:
            sock = self._sock
            self._sock = None
            self.connected = False
            self.handshake_done = False
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def _emit(self, ev: Dict[str, Any]) -> None:
        cb = self._on_event
        if cb is not None:
            try:
                cb(ev)
            except Exception:
                pass

    def _enqueue_frame(self, opcode: int, payload: bytes) -> bool:
        if not self._running:
            return False
        fr = _ws_encode_client_frame(opcode, payload)
        with self._outbox_lock:
            self._outbox.append(fr)
        return True

    def send_root_command(self, cmd_class: str, fields: Optional[Dict[str, Any]] = None) -> bool:
        """Sends a standard UbiArt `{"root": {"__class": cmd_class, ...}}` JSON text frame."""
        body: Dict[str, Any] = {"__class": str(cmd_class)}
        if fields:
            body.update(fields)
        raw = json.dumps({"root": body}, separators=(",", ":")).encode("utf-8")
        return self._enqueue_frame(0x01, raw)

    def send_raw_json(self, raw_json_str: str) -> bool:
        """Sends an exact pre-formatted JSON command string (e.g. from `JD_InputCollectionPhoneData`)."""
        return self._enqueue_frame(0x01, str(raw_json_str).encode("utf-8"))

    def send_nav_action(self, action: str) -> bool:
        """
        Dispatches a native menu navigation or control action to Legacy Lab using the exact
        JSON payloads received in `JD_InputCollectionPhoneData`, falling back to standard commands.
        """
        act = str(action or "").strip().upper()
        if act in ("PAUSE",):
            return self.send_root_command("JD_Pause_PhoneCommandData")
        if act in ("UNPAUSE", "RESUME"):
            return self.send_root_command("JD_Unpause_PhoneCommandData")
        if act in ("START", "START_GAME"):
            return self.send_root_command("JD_StartGame_PhoneCommandData")

        # Map friendly UI names to Legacy Lab's `availableInput` keys
        aliases = {
            "SELECT": ("VALID", "VALIDATE", "CONFIRM", "ENTER", "ACCEPT"),
            "ENTER": ("VALID", "VALIDATE", "CONFIRM", "ENTER", "ACCEPT"),
            "BACK": ("BACK", "CANCEL", "RETURN"),
            "UP": ("UP",),
            "DOWN": ("DOWN",),
            "LEFT": ("LEFT",),
            "RIGHT": ("RIGHT",),
            "TOUCH_ON": ("TOUCH_ON",),
            "TOUCH_OFF": ("TOUCH_OFF",),
            "SWEAT": ("SWEAT", "SHORTCUT_SWEAT"),
            "STICKERS": ("STICKERS", "SHORTCUT_STICKERS"),
            "GROUP": ("GROUP", "SHORTCUT_GROUP"),
            "FILTERS": ("SONGSOPTIONS", "FILTERS", "SHORTCUT_FILTERS"),
        }
        with self._lock:
            avail = dict(self.available_inputs)
        for key in aliases.get(act, (act,)):
            if key in avail and avail[key]:
                return self.send_raw_json(avail[key])

        action_id = LEGACYLAB_INPUT_ACTION_IDS.get(act)
        if action_id is not None:
            return self.send_root_command("JD_Input_PhoneCommandData", {"input": int(action_id)})
        return False

    def send_accel_sample(self, ax: float, ay: float, az: float) -> bool:
        """Sends one 3-axis accelerometer sample inside Vector<Vec3d> (`JD_PhoneScoringData`)."""
        if not self.accel_enabled:
            return False
        return self.send_root_command(
            "JD_PhoneScoringData",
            {"accelData": [[round(float(ax), 4), round(float(ay), 4), round(float(az), 4)]]},
        )

    def send_accel_samples(self, samples: List[Tuple[float, float, float]]) -> bool:
        """Sends a batch of 3-axis accelerometer samples (`Vector<Vec3d>`) when scoring is active."""
        if not samples or not self.accel_enabled:
            return False
        payload = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in samples]
        return self.send_root_command("JD_PhoneScoringData", {"accelData": payload})

    def send_scoring_mode_change(self, camera_enabled: bool) -> bool:
        """Responds to `JD_CameraScoringSelection_ConsoleCommandData` with Hand (0) or Camera (1)."""
        cam_int = 1 if camera_enabled else 0
        with self._lock:
            self.scoring_mode = "camera" if camera_enabled else "hand"
            self.camera_selection_open = False
        return self.send_root_command(
            "JD_ScoringModeChange_PhoneCommandData",
            {"camera": cam_int, "cameraMode": cam_int},
        )

    def send_camera_calibration_started(self) -> bool:
        return self.send_root_command("JD_CameraCalibrationStarted_PhoneCommandData")

    def send_camera_calibration_done(self) -> bool:
        return self.send_root_command("JD_CameraCalibrationDone_PhoneCommandData")

    def send_camera_pose(
        self,
        seq: int,
        proc_ms: float,
        world_99: List[float],
        vis_33: List[float],
        norm_66: List[float],
    ) -> bool:
        """
        Streams one on-device BlazePose 33-landmark frame (`JD_PhoneCameraData`) directly to Legacy Lab:
          - `seq`: strictly increasing frame sequence number (uint32)
          - `procMs`: on-device MediaPipe inference time in milliseconds (float)
          - `w`: 99 floats (33 x [x, y, z] metric worldLandmarks)
          - `v`: 33 floats (33 x visibility [0..1])
          - `n`: 66 floats (33 x [nx, ny] normalized image landmarks [0..1])
        """
        if len(world_99) != 99 or len(vis_33) != 33 or len(norm_66) != 66:
            return False
        return self.send_root_command(
            "JD_PhoneCameraData",
            {
                "seq": int(seq) & 0xFFFFFFFF,
                "procMs": round(float(proc_ms), 2),
                "w": [round(float(x), 4) for x in world_99],
                "v": [round(float(x), 4) for x in vis_33],
                "n": [round(float(x), 4) for x in norm_66],
            },
        )

    def send_change_coach(self, coach_id: int) -> bool:
        return self.send_root_command("JD_ChangeCoach_PhoneCommandData", {"coachId": int(coach_id)})

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "connected": self.connected,
                "handshake_done": self.handshake_done,
                "phone_id": self.phone_id,
                "console_name": self.console_name,
                "jd_version": self.jd_version,
                "port": self.port,
                "accel_enabled": self.accel_enabled,
                "scoring_mode": self.scoring_mode,
                "camera_selection_open": self.camera_selection_open,
                "camera_availability": self.camera_availability,
                "camera_calibrating": self.camera_calibrating,
                "profile": dict(self.profile),
                "coach_image": self.coach_image,
                "song_bg": self.song_bg,
                "context": dict(self.context),
                "available_inputs": sorted(self.available_inputs.keys()),
                "last_error": self.last_error,
            }

    def _connect_and_upgrade(self) -> Tuple[socket.socket, bytes]:
        info = discover_legacylab_server(self.host, timeout_s=0.35)
        if info and info.get("port"):
            self.port = int(info["port"])
            if info.get("consoleName"):
                self.console_name = str(info["consoleName"])

        sock = socket.create_connection((self.host, self.port), timeout=3.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {self.ws_path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            f"Sec-WebSocket-Protocol: {LEGACYLAB_WS_PROTOCOL}\r\n"
            "\r\n"
        ).encode("ascii")
        sock.sendall(req)

        buf = bytearray()
        deadline = time.perf_counter() + 3.0
        while b"\r\n\r\n" not in buf:
            if time.perf_counter() > deadline:
                sock.close()
                raise TimeoutError("Legacy Lab WS upgrade timed out")
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise ConnectionError("Legacy Lab closed during WS upgrade")
            buf.extend(chunk)

        sep = buf.index(b"\r\n\r\n") + 4
        hdr_text = bytes(buf[:sep]).decode("utf-8", errors="ignore")
        first_line = hdr_text.splitlines()[0] if hdr_text else ""
        if "101" not in first_line:
            sock.close()
            raise ConnectionError(f"Legacy Lab WS rejected: {first_line}")
        return sock, bytes(buf[sep:])

    @staticmethod
    def _is_valid_asset_ref(val: Any) -> bool:
        if not isinstance(val, str):
            return False
        s = val.strip()
        return bool(s) and (s.startswith("/resources/") or s.startswith("https://"))

    @classmethod
    def _extract_media_paths(cls, obj: Dict[str, Any]) -> Tuple[str, str]:
        """Extracts optional coach portrait and song background asset paths from a Legacy Lab payload."""
        coach_img = ""
        song_bg = ""

        for k in ("coachImage", "coach_image", "coachUrl", "coachPortrait", "selectedCoachImage", "coachAvatar"):
            v = obj.get(k)
            if cls._is_valid_asset_ref(v):
                coach_img = str(v).strip()
                break

        if not coach_img:
            focused_raw = obj.get("focused", obj.get("coachId", obj.get("selectedCoach", 0)))
            try:
                idx = max(0, int(focused_raw or 0))
            except (TypeError, ValueError):
                idx = 0
            for list_key in ("coachImages", "coachPortraits", "coaches"):
                items = obj.get(list_key)
                if isinstance(items, list) and items:
                    chosen = items[idx] if idx < len(items) else items[0]
                    if cls._is_valid_asset_ref(chosen):
                        coach_img = str(chosen).strip()
                        break
                    if isinstance(chosen, dict):
                        for sub_k in ("image", "coachImage", "portrait", "url", "avatar"):
                            sv = chosen.get(sub_k)
                            if cls._is_valid_asset_ref(sv):
                                coach_img = str(sv).strip()
                                break
                        if coach_img:
                            break

        for k in ("background", "backgroundImage", "bgImage", "songBackground", "mapUrl", "cover", "coverImage", "banner"):
            v = obj.get(k)
            if cls._is_valid_asset_ref(v):
                song_bg = str(v).strip()
                break

        return coach_img, song_bg

    def _update_media(self, coach_img: str = "", song_bg: str = "") -> None:
        changed = False
        with self._lock:
            if coach_img and coach_img != self.coach_image:
                self.coach_image = coach_img
                changed = True
            if song_bg and song_bg != self.song_bg:
                self.song_bg = song_bg
                changed = True
            cur_coach = self.coach_image
            cur_bg = self.song_bg
        if changed:
            self._emit({
                "t": "ll_coach",
                "coach_image": cur_coach,
                "song_bg": cur_bg,
            })

    def _handle_console_message(self, obj: Dict[str, Any]) -> None:
        cls = str(obj.get("__class") or "")
        if not cls:
            return

        if cls == "JD_PhoneDataCmdHandshakeContinue":
            with self._lock:
                self.phone_id = int(obj.get("phoneID", 0))
                self.console_name = str(obj.get("consoleName") or self.console_name)
                self.jd_version = str(obj.get("jdVersion") or "")
                self.handshake_done = True
            self.send_root_command("JD_PhoneDataCmdSync", {"phoneID": self.phone_id})
            self._emit({"t": "ll_connected", "snapshot": self.get_snapshot()})
            return

        if cls == "JD_PhoneDataCmdSyncStart":
            pid = int(obj.get("phoneID", self.phone_id))
            self.send_root_command("JD_PhoneDataCmdSyncEnd", {"phoneID": pid})
            return

        if cls == "JD_PhoneDataCmdSyncEnd":
            return

        if cls == "JD_ProfilePhoneUiData":
            pid = int(obj.get("playerId", 0) or 0)
            rgb = list(LEGACYLAB_PLAYER_PALETTE[pid % len(LEGACYLAB_PLAYER_PALETTE)])
            raw_img = str(obj.get("image") or "").strip()
            with self._lock:
                has_dancer_card = bool(self.profile.get("_from_dancer_card"))
                prof = dict(self.profile)
                prof["player_id"] = pid
                if not has_dancer_card:
                    prof["name"] = str(obj.get("name") or self.phone_name)
                    prof["rgb"] = rgb
                    if raw_img:
                        prof["image"] = raw_img
                else:
                    prof.setdefault("rgb", rgb)
                if obj.get("aliasName"):
                    prof["alias"] = str(obj.get("aliasName"))
                self.profile = prof
                prof_copy = dict(prof)
            self._emit({"t": "ll_profile", "profile": prof_copy})
            extra_coach, extra_bg = self._extract_media_paths(obj)
            coach_candidate = raw_img if (self._is_valid_asset_ref(raw_img) and "coach" in raw_img.lower()) else ""
            if extra_coach or coach_candidate or extra_bg:
                self._update_media(extra_coach or coach_candidate, extra_bg)
            return

        if cls == "JD_PhoneUiSetupData":
            setup_data = obj.get("setupData")
            if isinstance(setup_data, dict):
                gameplay = setup_data.get("gameplaySetup")
                if isinstance(gameplay, dict):
                    coach_img, song_bg = self._extract_media_paths(gameplay)
                    if coach_img or song_bg:
                        self._update_media(coach_img, song_bg)
                else:
                    # Check any nested setup sub-dicts (e.g. coachSelectionSetup / lobbySetup)
                    for sub in setup_data.values():
                        if isinstance(sub, dict):
                            coach_img, song_bg = self._extract_media_paths(sub)
                            if coach_img or song_bg:
                                self._update_media(coach_img, song_bg)
            return

        if cls == "JD_PhoneDancerCard_ConsoleCommandData":
            # Legacy Lab Next Dancer Card is authoritative for real avatar, nickname, and player color
            with self._lock:
                prof = dict(self.profile)
                prof["_from_dancer_card"] = True
                if obj.get("name"):
                    prof["name"] = str(obj.get("name"))
                if obj.get("avatar"):
                    prof["image"] = str(obj.get("avatar"))
                pcol = obj.get("playerColor")
                if isinstance(pcol, int):
                    if 0 <= pcol < len(LEGACYLAB_PLAYER_PALETTE):
                        prof["rgb"] = list(LEGACYLAB_PLAYER_PALETTE[pcol])
                    elif pcol > 0xFF:
                        prof["rgb"] = [
                            (pcol >> 16) & 0xFF,
                            (pcol >> 8) & 0xFF,
                            pcol & 0xFF,
                        ]
                self.profile = prof
                prof_copy = dict(prof)
            self._emit({"t": "ll_profile", "profile": prof_copy})
            return

        if cls == "JD_PhoneContext_ConsoleCommandData":
            ctx = {
                "screen": str(obj.get("screen") or ""),
                "back": bool(obj.get("back", 0)),
                "sweat": bool(obj.get("sweat", 0)),
                "stickers": bool(obj.get("stickers", 0)),
                "group": bool(obj.get("group", 0)),
                "quickswitch": bool(obj.get("quickswitch", 0)),
                "songsoptions": bool(obj.get("songsoptions", 0)),
            }
            with self._lock:
                self.context = ctx
            self._emit({"t": "ll_context", "context": ctx})
            return

        if cls == "JD_InputCollectionPhoneData":
            avail = obj.get("availableInput")
            if isinstance(avail, dict):
                with self._lock:
                    self.available_inputs = {str(k).upper(): str(v) for k, v in avail.items() if v}
                self._emit({"t": "ll_inputs", "keys": sorted(self.available_inputs.keys())})
            return

        if cls == "JD_EnableAccelValuesSending_ConsoleCommandData":
            with self._lock:
                self.accel_enabled = True
            self._emit({"t": "ll_dance_lock", "active": True, "mode": self.scoring_mode})
            return

        if cls == "JD_DisableAccelValuesSending_ConsoleCommandData":
            with self._lock:
                self.accel_enabled = False
            self._emit({"t": "ll_dance_lock", "active": False, "mode": self.scoring_mode})
            return

        if cls == "JD_Vibrate_ConsoleCommandData":
            self._emit({
                "t": "ll_vibrate",
                "pattern": obj.get("pattern"),
                "intensity": float(obj.get("intensity", 1.0) or 1.0),
                "duration_ms": int(obj.get("durationMs", 150) or 150),
                "delay_ms": int(obj.get("delayMs", 0) or 0),
            })
            return

        if cls == "JD_CameraScoringSelection_ConsoleCommandData":
            is_open = bool(obj.get("open", 0))
            avail = int(obj.get("availability", 0) or 0)
            with self._lock:
                self.camera_selection_open = is_open
                self.camera_availability = avail
            self._emit({
                "t": "ll_camera_selection",
                "open": is_open,
                "availability": avail,
            })
            return

        if cls == "JD_CalibrateCameraScoring_ConsoleCommandData":
            start = bool(obj.get("start", 0))
            with self._lock:
                self.camera_calibrating = start
            self._emit({"t": "ll_camera_calibration", "start": start})
            return

        if cls == "JD_DisableCameraScoring_ConsoleCommandData":
            reason = str(obj.get("reason") or "")
            with self._lock:
                self.scoring_mode = "hand"
                self.camera_selection_open = False
                self.camera_calibrating = False
            self._emit({"t": "ll_camera_disabled", "reason": reason})
            return

        if cls == "JD_PhoneLobby_ConsoleCommandData":
            self._emit({
                "t": "ll_lobby",
                "coach_names": obj.get("coachNames") or [],
                "focused": obj.get("focused", 0),
                "validated": bool(obj.get("validated", False)),
            })
            coach_img, song_bg = self._extract_media_paths(obj)
            self._update_media(coach_img, song_bg)
            return

        # Generic fallback: capture coach portrait / song background from any other song/coach command
        coach_img, song_bg = self._extract_media_paths(obj)
        if coach_img or song_bg:
            self._update_media(coach_img, song_bg)

    def _run_loop(self) -> None:
        while self._running:
            sock: Optional[socket.socket] = None
            try:
                sock, initial = self._connect_and_upgrade()
                with self._lock:
                    self._sock = sock
                    self.connected = True
                    self.handshake_done = False
                    self.last_error = ""
                with self._outbox_lock:
                    self._outbox.clear()

                # Immediately send native HandshakeHello
                self.send_root_command(
                    "JD_PhoneDataCmdHandshakeHello",
                    {
                        "clientVersion": "2.0",
                        "phoneName": self.phone_name,
                        "accelAcquisitionLatency": 0.0,
                        "accelMaxRange": 8.0,
                        "jmcsToken": "",
                        "phoneUuid": self.phone_uuid,
                        "cameraMode": 0,
                    },
                )

                read_buf = bytearray(initial)
                write_buf = bytearray()
                frag_op: Optional[int] = None
                frag_buf = bytearray()
                max_ws_frame_bytes = 4 * 1024 * 1024
                sock.setblocking(False)
                while self._running:
                    # 1. Pull pending frames from outbox into non-blocking write_buf
                    with self._outbox_lock:
                        while self._outbox:
                            write_buf.extend(self._outbox.popleft())

                    # 2. Wait briefly for readable (and writable when write_buf is non-empty) socket
                    fast_poll = (
                        self.accel_enabled
                        or self.scoring_mode == "camera"
                        or self.camera_calibrating
                    )
                    wait_s = 0.002 if fast_poll else 0.015
                    wlist = [sock] if write_buf else []
                    rlist, writable, _ = select.select([sock], wlist, [], wait_s)

                    if writable and write_buf:
                        try:
                            sent = sock.send(write_buf)
                            if sent > 0:
                                del write_buf[:sent]
                        except BlockingIOError:
                            pass

                    if rlist:
                        try:
                            chunk = sock.recv(16384)
                        except BlockingIOError:
                            chunk = b""
                        else:
                            if not chunk:
                                break
                            read_buf.extend(chunk)

                    # 3. Parse complete RFC 6455 frames in read_buf (with size cap & fragmentation)
                    while len(read_buf) >= 2:
                        b0, b1 = read_buf[0], read_buf[1]
                        fin = bool(b0 & 0x80)
                        op = b0 & 0x0F
                        masked = bool(b1 & 0x80)
                        ln = b1 & 0x7F
                        pos = 2
                        if ln == 126:
                            if len(read_buf) < 4:
                                break
                            ln = struct.unpack("!H", read_buf[2:4])[0]
                            pos = 4
                        elif ln == 127:
                            if len(read_buf) < 10:
                                break
                            ln = struct.unpack("!Q", read_buf[2:10])[0]
                            pos = 10
                        if ln > max_ws_frame_bytes:
                            raise ConnectionError(f"Legacy Lab WS frame exceeded limit ({ln} bytes)")
                        need = pos + (4 if masked else 0) + ln
                        if len(read_buf) < need:
                            break
                        if masked:
                            m = bytes(read_buf[pos : pos + 4])
                            pos += 4
                            raw_p = bytes(read_buf[pos : pos + ln])
                            payload = bytes(b ^ m[i & 3] for i, b in enumerate(raw_p))
                        else:
                            payload = bytes(read_buf[pos : pos + ln])
                        del read_buf[:need]

                        if op == 0x08:  # CLOSE
                            raise ConnectionError("Legacy Lab closed WebSocket")
                        if op == 0x09:  # PING -> queue PONG via non-blocking write_buf
                            write_buf.extend(_ws_encode_client_frame(0x0A, payload[:125]))
                            continue
                        if op == 0x0A:  # PONG
                            continue

                        if op in (0x01, 0x02):
                            if not fin:
                                frag_op = op
                                frag_buf = bytearray(payload)
                                continue
                            msg_op = op
                            frag_op = None
                            frag_buf.clear()
                        elif op == 0x00:  # Continuation
                            if frag_op is None:
                                raise ConnectionError("Unexpected WS continuation frame")
                            if len(frag_buf) + len(payload) > max_ws_frame_bytes:
                                raise ConnectionError("Fragmented WS message exceeded limit")
                            frag_buf.extend(payload)
                            if not fin:
                                continue
                            msg_op = frag_op
                            payload = bytes(frag_buf)
                            frag_op = None
                            frag_buf.clear()
                        else:
                            continue

                        if msg_op == 0x01:  # TEXT JSON
                            try:
                                msg = json.loads(payload.decode("utf-8", errors="ignore"))
                                if isinstance(msg, dict):
                                    self._handle_console_message(msg)
                            except Exception:
                                pass

                # Best-effort non-blocking close flush on graceful stop()
                if not self._running:
                    with self._outbox_lock:
                        while self._outbox:
                            write_buf.extend(self._outbox.popleft())
                    if write_buf:
                        try:
                            _, writable, _ = select.select([], [sock], [], 0.05)
                            if writable:
                                sock.send(write_buf)
                        except Exception:
                            pass
            except Exception as exc:
                with self._lock:
                    self.last_error = str(exc)
            finally:
                was_conn = self.connected
                with self._lock:
                    self.connected = False
                    self.handshake_done = False
                    self.accel_enabled = False
                    self.camera_selection_open = False
                    self.camera_calibrating = False
                    self.coach_image = ""
                    self.song_bg = ""
                    if self._sock is sock:
                        self._sock = None
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
                if was_conn:
                    self._emit({"t": "ll_disconnected"})
            if self._running:
                self._stop_event.wait(1.5)


__all__ = [
    "LEGACYLAB_UDP_PORT",
    "LEGACYLAB_DEFAULT_WS_PORT",
    "LEGACYLAB_WS_PATH",
    "LEGACYLAB_WS_PROTOCOL",
    "discover_legacylab_server",
    "fetch_legacylab_resource",
    "LegacyLabPhoneClient",
]
