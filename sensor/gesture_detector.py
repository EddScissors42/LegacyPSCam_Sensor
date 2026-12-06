"""
Gesture Detection Subsystem for Legacy PSCam Sensor.
Provides real-time body gesture recognition (such as holding an arm raised)
to trigger game actions (such as sending an ENTER keystroke).
Supports both 1-Player and 2-Player modes (any active player raising an arm triggers ENTER).
"""
import os
import time
import threading
import ctypes
from typing import Callable, List, Tuple, Optional, Dict, Any

# Exact executable names for Just Dance Legacy Lab (64-bit) which has built-in arm-raise ENTER.
# Kept strictly separate from Legacy 2018 (`legacy.exe`, `justdance2017.exe`, etc.) and launchers
# (`legacylab-launcher.exe`).
LEGACY_LAB_PROCESS_NAMES = frozenset({
    "legacy lab.exe",
    "legacylab.exe",
    "legacylab_offline.exe",
    "legacy lab offline.exe",
    "legacylaboffline.exe",
})

# Exact executable names for Just Dance Legacy 2018 (32-bit) that actually need virtual ENTER.
# Used as a strict foreground-window whitelist so arm-raise ENTER NEVER types into PowerShell,
# VS Code, browsers, Desktop, or Legacy Lab.
LEGACY_2018_PROCESS_NAMES = frozenset({
    "legacy.exe",
    "justdance.exe",
    "justdance2017.exe",
    "justdance2018.exe",
    "jdlegacy.exe",
})


def get_foreground_process_name() -> str:
    """
    Fast (< 0.1 ms) Win32 lookup of the lowercase executable filename (e.g. 'legacy.exe')
    owning the currently focused foreground window. Returns '' on failure or non-Windows.
    """
    if os.name != "nt":
        return ""
    try:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return ""
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h_proc = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not h_proc:
            return ""
        try:
            buf_len = wintypes.DWORD(512)
            buf = ctypes.create_unicode_buffer(buf_len.value)
            if k32.QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(buf_len)):
                return os.path.basename(buf.value).strip().lower()
        finally:
            k32.CloseHandle(h_proc)
    except Exception:
        return ""
    return ""


def is_legacy_2018_foreground() -> bool:
    """Returns True ONLY when a Just Dance Legacy 2018 game window is currently focused."""
    exe = get_foreground_process_name()
    return bool(exe and exe in LEGACY_2018_PROCESS_NAMES)


if os.name == "nt":
    from ctypes import wintypes as _wintypes

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", _wintypes.DWORD),
            ("cntUsage", _wintypes.DWORD),
            ("th32ProcessID", _wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", _wintypes.DWORD),
            ("cntThreads", _wintypes.DWORD),
            ("th32ParentProcessID", _wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", _wintypes.DWORD),
            ("szExeFile", _wintypes.WCHAR * 260),
        ]
else:
    _PROCESSENTRY32W = None


def is_legacy_lab_running() -> bool:
    """
    Fast (< 1 ms) Win32 Toolhelp32 exact-name check for whether Just Dance Legacy Lab is running.
    Returns False on non-Windows platforms or if only Legacy 2018 / launchers are running.
    """
    if os.name != "nt" or _PROCESSENTRY32W is None:
        return False
    try:
        TH32CS_SNAPPROCESS = 0x00000002
        k32 = ctypes.windll.kernel32
        h_snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        invalid = ctypes.c_void_p(-1).value
        if not h_snap or h_snap == -1 or h_snap == invalid:
            return False
        pe = _PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        try:
            if k32.Process32FirstW(h_snap, ctypes.byref(pe)):
                while True:
                    exe_name = pe.szExeFile.strip().lower()
                    if exe_name in LEGACY_LAB_PROCESS_NAMES:
                        return True
                    if not k32.Process32NextW(h_snap, ctypes.byref(pe)):
                        break
        finally:
            k32.CloseHandle(h_snap)
    except Exception:
        return False
    return False


def dispatch_enter_keystroke(dry_run: bool = False):
    """
    Simulates a physical Enter key press via Windows keybd_event in a non-blocking thread.
    VK_RETURN = 0x0D, SCAN_RETURN = 0x1C.
    When dry_run=True (e.g. automated tests), skips injecting OS keystrokes into the active window.
    """
    if dry_run:
        return

    def _worker():
        try:
            VK_RETURN = 0x0D
            SCAN_RETURN = 0x1C
            KEYEVENTF_KEYUP = 0x0002
            ctypes.windll.user32.keybd_event(VK_RETURN, SCAN_RETURN, 0, 0)
            time.sleep(0.04)
            ctypes.windll.user32.keybd_event(VK_RETURN, SCAN_RETURN, KEYEVENTF_KEYUP, 0)
            print("[GESTURE] Virtual ENTER keystroke dispatched to active window.")
        except Exception as e:
            print(f"[WARN] Failed to dispatch Enter key: {e}")

    threading.Thread(target=_worker, daemon=True, name="GestureEnterKeyThread").start()


def check_arm_raised(px_joints: Optional[List[Tuple[float, float, float]]]) -> bool:
    """
    Detects if either the left or right arm is held raised upwards.
    px_joints: list of 20 2D pixel tuples (px, py, conf) from PoseTracker.
               Joint order:
               2: ShoulderCenter, 3: Head, 4: ShoulderLeft, 6: WristLeft, 7: HandLeft,
               8: ShoulderRight, 10: WristRight, 11: HandRight.
    Note in pixel coordinates: lower Y is higher on screen.
    """
    if not px_joints or len(px_joints) < 12:
        return False

    head = px_joints[3]
    sh_l, sh_r = px_joints[4], px_joints[8]
    wrist_l, wrist_r = px_joints[6], px_joints[10]
    hand_l, hand_r = px_joints[7], px_joints[11]

    ref_y = head[1] if (len(head) > 2 and head[2] > 0.3) else min(sh_l[1], sh_r[1]) - 20

    r_up = (hand_r[2] > 0.3 and (hand_r[1] < ref_y or (hand_r[1] < sh_r[1] - 25 and wrist_r[1] < sh_r[1])))
    l_up = (hand_l[2] > 0.3 and (hand_l[1] < ref_y or (hand_l[1] < sh_l[1] - 25 and wrist_l[1] < sh_l[1])))

    return bool(r_up or l_up)


def get_raised_hand_coords(px_joints: Optional[List[Tuple[float, float, float]]]) -> Optional[Tuple[int, int]]:
    """Returns the (x, y) coordinates of the active raised hand, or None if neither hand is up."""
    if not px_joints or len(px_joints) < 12:
        return None

    head = px_joints[3]
    sh_l, sh_r = px_joints[4], px_joints[8]
    wrist_l, wrist_r = px_joints[6], px_joints[10]
    hand_l, hand_r = px_joints[7], px_joints[11]

    ref_y = head[1] if (len(head) > 2 and head[2] > 0.3) else min(sh_l[1], sh_r[1]) - 20

    r_up = (hand_r[2] > 0.3 and (hand_r[1] < ref_y or (hand_r[1] < sh_r[1] - 25 and wrist_r[1] < sh_r[1])))
    l_up = (hand_l[2] > 0.3 and (hand_l[1] < ref_y or (hand_l[1] < sh_l[1] - 25 and wrist_l[1] < sh_l[1])))

    if r_up and l_up:
        return (int(hand_r[0]), int(hand_r[1])) if hand_r[1] < hand_l[1] else (int(hand_l[0]), int(hand_l[1]))
    elif r_up:
        return (int(hand_r[0]), int(hand_r[1]))
    elif l_up:
        return (int(hand_l[0]), int(hand_l[1]))
    return None


class ArmRaiseGestureDetector:
    """
    Modular state machine that detects an arm held raised for a specified duration,
    triggers keyboard/virtual phone events, and reports progress for HUD rendering.
    In 2-player mode, accepts an arm raise from either Player 1 or Player 2.
    """
    def __init__(
        self,
        enabled: bool = True,
        hold_seconds: float = 2.0,
        cooldown_seconds: float = 2.5,
        dispatch_keystroke: bool = True,
        auto_disable_on_legacy_lab: bool = False,
        legacy_lab_check_interval: float = 1.5,
        legacy_lab_checker: Optional[Callable[[], bool]] = None,
        require_legacy_2018_foreground: bool = False,
        foreground_check_interval: float = 0.25,
        foreground_checker: Optional[Callable[[], bool]] = None,
    ):
        self.enabled = bool(enabled)
        self.hold_seconds = max(0.5, float(hold_seconds))
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self.dispatch_keystroke = bool(dispatch_keystroke)
        self.auto_disable_on_legacy_lab = bool(auto_disable_on_legacy_lab)
        self._legacy_lab_check_interval = max(0.25, float(legacy_lab_check_interval))
        self._legacy_lab_checker = legacy_lab_checker or is_legacy_lab_running
        self._last_lab_check_time: float = -1e9
        self._legacy_lab_active: bool = False
        self.require_legacy_2018_foreground = bool(require_legacy_2018_foreground)
        self._fg_check_interval = max(0.10, float(foreground_check_interval))
        self._fg_checker = foreground_checker or is_legacy_2018_foreground
        self._last_fg_check_time: float = -1e9
        self._legacy_2018_focused: bool = False

        self.start_time: Optional[float] = None
        self.triggered: bool = False
        self.last_trigger_time: float = 0.0
        self.feedback_duration: float = 1.4
        self.active_player_idx: Optional[int] = None
        self.last_hand_pos: Optional[Tuple[int, int]] = None

    def _is_legacy_2018_focused(self, now: float, force: bool = False) -> bool:
        if not self.require_legacy_2018_foreground:
            return True
        if force or (now - self._last_fg_check_time) >= self._fg_check_interval:
            self._last_fg_check_time = now
            try:
                self._legacy_2018_focused = bool(self._fg_checker())
            except Exception:
                self._legacy_2018_focused = False
        return self._legacy_2018_focused

    def _is_suppressed_by_legacy_lab(self, now: float) -> bool:
        if not self.auto_disable_on_legacy_lab:
            return False
        if (now - self._last_lab_check_time) >= self._legacy_lab_check_interval:
            self._last_lab_check_time = now
            try:
                active = bool(self._legacy_lab_checker())
            except Exception:
                active = False
            if active != self._legacy_lab_active:
                self._legacy_lab_active = active
                if active:
                    print("[GESTURE] Legacy Lab detected — arm-raise ENTER auto-disabled (built-in game feature).")
                else:
                    print("[GESTURE] Legacy Lab not running — arm-raise ENTER active (Legacy 2018).")
        return self._legacy_lab_active

    def reset(self):
        self.start_time = None
        self.triggered = False
        self.active_player_idx = None
        self.last_hand_pos = None

    def update(
        self,
        px_joints: Optional[List[Tuple[float, float, float]]],
        is_tracked: bool,
        now: Optional[float] = None
    ) -> Dict[str, Any]:
        """Single-player update wrapper."""
        players_list = [px_joints] if (is_tracked and px_joints) else []
        return self.update_multi(players_list, is_tracked=bool(is_tracked and px_joints), now=now)

    def update_multi(
        self,
        players_px_joints: List[Optional[List[Tuple[float, float, float]]]],
        is_tracked: bool = True,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Updates detector state across 1 or 2 players.
        If either Player 1 or Player 2 holds an arm raised for `hold_seconds`, dispatches ENTER.
        """
        if now is None:
            now = time.time()

        valid_players = [
            (idx, px)
            for idx, px in enumerate(players_px_joints or [])
            if px is not None and len(px) >= 12
        ]

        suppressed_lab = self._is_suppressed_by_legacy_lab(now)
        fg_allowed = self._is_legacy_2018_focused(now)
        if not self.enabled or suppressed_lab or not fg_allowed or not is_tracked or not valid_players:
            self.reset()
            return {
                "enabled": self.enabled and not suppressed_lab and fg_allowed,
                "suppressed_by_legacy_lab": suppressed_lab,
                "suppressed_by_foreground": not fg_allowed,
                "holding": False,
                "progress": 0.0,
                "elapsed": 0.0,
                "target": self.hold_seconds,
                "triggered": False,
                "player_idx": None,
                "feedback_active": (not suppressed_lab and fg_allowed) and (now - self.last_trigger_time < self.feedback_duration),
                "hand_pos": None,
            }

        in_cooldown = (now - self.last_trigger_time < self.cooldown_seconds)
        raising_player = None
        current_hand_pos = None
        for idx, px in valid_players:
            if check_arm_raised(px):
                raising_player = idx
                current_hand_pos = get_raised_hand_coords(px)
                break

        arm_up = (raising_player is not None)
        just_triggered = False
        holding = False
        elapsed = 0.0
        progress = 0.0

        if arm_up and not in_cooldown:
            player_switched = (
                self.active_player_idx is not None
                and self.active_player_idx != raising_player
            )
            self.active_player_idx = raising_player
            if current_hand_pos:
                self.last_hand_pos = current_hand_pos
            if self.start_time is None or player_switched:
                self.start_time = now
                self.triggered = False
            else:
                elapsed = now - self.start_time
                progress = min(1.0, elapsed / self.hold_seconds)
                holding = True

                if elapsed >= self.hold_seconds and not self.triggered:
                    # Final live foreground re-check right before keystroke injection so Alt-Tabbing
                    # away during the hold window can never leak an ENTER into PowerShell/other apps.
                    if not self._is_legacy_2018_focused(now, force=True):
                        self.reset()
                        return {
                            "enabled": False,
                            "suppressed_by_legacy_lab": False,
                            "suppressed_by_foreground": True,
                            "holding": False,
                            "progress": 0.0,
                            "elapsed": 0.0,
                            "target": self.hold_seconds,
                            "triggered": False,
                            "player_idx": None,
                            "feedback_active": False,
                            "hand_pos": None,
                        }
                    self.triggered = True
                    just_triggered = True
                    self.last_trigger_time = now

                    if self.dispatch_keystroke:
                        dispatch_enter_keystroke()

                    p_label = f"P{raising_player + 1}"
                    print(f"\n[GESTURE] >>> {p_label} ARM RAISED >= {self.hold_seconds:.1f}s: ENTER COMMAND DISPATCHED! <<<\n")
                    try:
                        from sensor.session_logger import get_session_logger
                        get_session_logger().log(
                            "GESTURE",
                            f"{p_label} arm raised hold >= {self.hold_seconds:.1f}s: ENTER command dispatched.",
                        )
                    except Exception:
                        pass
        else:
            self.start_time = None
            self.triggered = False
            self.active_player_idx = None

        feedback_active = (now - self.last_trigger_time < self.feedback_duration)

        return {
            "enabled": self.enabled,
            "suppressed_by_legacy_lab": False,
            "suppressed_by_foreground": False,
            "holding": holding and not self.triggered,
            "progress": progress,
            "elapsed": elapsed,
            "target": self.hold_seconds,
            "triggered": just_triggered,
            "player_idx": self.active_player_idx,
            "feedback_active": feedback_active,
            "hand_pos": current_hand_pos if holding else self.last_hand_pos,
        }
