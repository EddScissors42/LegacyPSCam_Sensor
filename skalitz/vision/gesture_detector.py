"""
Skalitz Tracking Engine — Pure Gesture Detection State Machine.

OS-agnostic body gesture recognition (e.g. holding an arm raised in 1P/2P mode)
with injectable platform callbacks (`keystroke_dispatcher`, `legacy_lab_checker`,
`foreground_checker`) so `skalitz/` has zero Win32 / `ctypes.windll` dependencies.
"""
import time
from typing import Callable, List, Tuple, Optional, Dict, Any

from skalitz.logging_bridge import log_event


def check_arm_raised(px_joints: Optional[List[Tuple[float, float, float]]]) -> bool:
    """
    Detects if either the left or right arm is held raised upwards.
    px_joints: list of 25 2D pixel tuples (px, py, conf) from PoseTracker.
               Joint order (Kinect v2):
               3: Head, 4: ShoulderLeft, 6: WristLeft, 7: HandLeft,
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
    DIP_GRACE_S = 0.25  # a hand lost for less than this does not restart the hold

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
        keystroke_dispatcher: Optional[Callable[[], None]] = None,
    ):
        self.enabled = bool(enabled)
        self.hold_seconds = max(0.5, float(hold_seconds))
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self.dispatch_keystroke = bool(dispatch_keystroke)
        self.auto_disable_on_legacy_lab = bool(auto_disable_on_legacy_lab)
        self._legacy_lab_check_interval = max(0.25, float(legacy_lab_check_interval))
        self._legacy_lab_checker = legacy_lab_checker or (lambda: False)
        self._last_lab_check_time: float = -1e9
        self._legacy_lab_active: bool = False
        self.require_legacy_2018_foreground = bool(require_legacy_2018_foreground)
        self._fg_check_interval = max(0.10, float(foreground_check_interval))
        self._fg_checker = foreground_checker or (lambda: True)
        self._keystroke_dispatcher = keystroke_dispatcher
        self._last_fg_check_time: float = -1e9
        self._legacy_2018_focused: bool = False

        self.start_time: Optional[float] = None
        self.triggered: bool = False
        self._must_lower = False      # an ENTER went out and the arm is still up
        self._last_up = 0.0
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
        self._must_lower = False
        self._last_up = 0.0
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

        if arm_up:
            self._last_up = now
        elif now - self._last_up > self.DIP_GRACE_S:
            self._must_lower = False
        dipped = not arm_up and self.start_time is not None and now - self._last_up <= self.DIP_GRACE_S

        if self._must_lower:  # one ENTER per raise: the arm comes down before the next hold counts
            self.start_time = None
            self.triggered = False
            self.active_player_idx = None
        elif dipped:  # a frame or two without the hand does not restart the hold
            elapsed = now - self.start_time
            progress = min(1.0, elapsed / self.hold_seconds)
            holding = True
        elif arm_up and not in_cooldown:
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
                    self._must_lower = True
                    just_triggered = True
                    self.last_trigger_time = now

                    if self.dispatch_keystroke and self._keystroke_dispatcher is not None:
                        self._keystroke_dispatcher()

                    p_label = f"P{raising_player + 1}"
                    print(f"\n[GESTURE] >>> {p_label} ARM RAISED >= {self.hold_seconds:.1f}s: ENTER COMMAND DISPATCHED! <<<\n")
                    log_event(
                        "INFO",
                        "GESTURE",
                        f"{p_label} arm raised hold >= {self.hold_seconds:.1f}s: ENTER command dispatched.",
                    )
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
