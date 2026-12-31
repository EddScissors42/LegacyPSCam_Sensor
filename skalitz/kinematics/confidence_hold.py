"""
Skalitz Tracking Engine — hold of the joint confidence that is published to the game.

Legacy20*.dll turns each joint's confidence into a Kinect v2 TrackingState (Tracked at >= 0.38). The game zeroes a
joint's velocity and acceleration while it is not Tracked, and the Kinect gesture features have a mode that rejects
inferred joints. The network's visibility dips for a few frames on fast or blurred limbs, mostly the legs, where a
Kinect v2 keeps the joint. Same rules and constants as LPSCam_SDK `native/skalitz_cpp/confidence_hold.hpp`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skalitz.kinematics.landmarks import (
    JOINT_COUNT,
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_FOOT_INDEX,
    LEFT_HEEL,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_KNEE,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_THUMB,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_FOOT_INDEX,
    RIGHT_HEEL,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_KNEE,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_THUMB,
    RIGHT_WRIST,
)

Joint = Tuple[float, float, float, float]

_SHOULDERS = (LEFT_SHOULDER, RIGHT_SHOULDER)
_HIPS = (LEFT_HIP, RIGHT_HIP)
_HEAD = (NOSE, LEFT_EAR, RIGHT_EAR)
_HAND_L = (LEFT_WRIST, LEFT_INDEX, LEFT_PINKY)
_HAND_R = (RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY)

# The network landmarks behind each Kinect v2 joint (JointType order)
JOINT_SOURCES: Tuple[Tuple[int, ...], ...] = (
    _HIPS, _SHOULDERS + _HIPS, _SHOULDERS + _HEAD, _HEAD,
    (LEFT_SHOULDER,), (LEFT_ELBOW,), (LEFT_WRIST,), _HAND_L,
    (RIGHT_SHOULDER,), (RIGHT_ELBOW,), (RIGHT_WRIST,), _HAND_R,
    (LEFT_HIP,), (LEFT_KNEE,), (LEFT_ANKLE,), (LEFT_FOOT_INDEX, LEFT_HEEL),
    (RIGHT_HIP,), (RIGHT_KNEE,), (RIGHT_ANKLE,), (RIGHT_FOOT_INDEX, RIGHT_HEEL),
    _SHOULDERS, _HAND_L, (LEFT_THUMB,) + _HAND_L, _HAND_R, (RIGHT_THUMB,) + _HAND_R,
)


# Left/right pairs that a label un-swap exchanges: the hand group (with the derived HandTip / Thumb) and the elbows
_HAND_PAIRS = ((6, 10), (7, 11), (21, 23), (22, 24))
_ELBOW_PAIRS = ((5, 9),)


class JointConfidenceHold:
    """
    Fast attack, held release of each published joint confidence, per dancer slot:
      - a value at or above the held one is published at once;
      - below it, the held value stays for HOLD_S, then decays to the raw value (RELEASE_TAU_S);
      - a joint the camera really lost (every source landmark outside the picture or below LOST_CONF) publishes the
        raw value at once.
    Never below the raw value; positions are untouched. Config key `confidence_hold_enabled`.
    """

    HOLD_S = 0.25
    RELEASE_TAU_S = 0.12
    LOST_CONF = 0.10
    FRAME_MARGIN = 0.05
    GUESSED_CONF = 0.35  # a joint the engine invented reads as Inferred once the hold is over
    MAX_DT_S = 0.25

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._held: List[float] = [0.0] * JOINT_COUNT
        self._left_s: List[float] = [0.0] * JOINT_COUNT
        self._shown: List[float] = [0.0] * JOINT_COUNT  # what was published, with the floor of the guessed joints

    @classmethod
    def _seen(cls, landmark: Any) -> bool:
        lo, hi = -cls.FRAME_MARGIN, 1.0 + cls.FRAME_MARGIN
        # Comparisons are written so that NaN reads as "not seen"
        return (
            lo <= float(landmark.x) <= hi
            and lo <= float(landmark.y) <= hi
            and float(getattr(landmark, "visibility", 1.0)) >= cls.LOST_CONF
            and float(getattr(landmark, "presence", 1.0)) >= cls.LOST_CONF
        )

    @classmethod
    def _lost_joints(cls, norm_lm: Optional[Sequence[Any]], elbows_swapped: bool, hands_swapped: bool) -> List[bool]:
        if norm_lm is None or len(norm_lm) <= RIGHT_FOOT_INDEX:
            return [False] * JOINT_COUNT
        seen = [cls._seen(lm) for lm in norm_lm]
        lost = [not any(seen[i] for i in sources) for sources in JOINT_SOURCES]
        for swapped, pairs in ((elbows_swapped, _ELBOW_PAIRS), (hands_swapped, _HAND_PAIRS)):
            for a, b in pairs if swapped else ():
                lost[a], lost[b] = lost[b], lost[a]
        return lost

    def apply(
        self,
        joints: Sequence[Joint],
        dt: Optional[float],
        norm_lm: Optional[Sequence[Any]] = None,
        *,
        elbows_swapped: bool = False,
        hands_swapped: bool = False,
        guessed: Optional[Dict[int, float]] = None,
    ) -> List[Joint]:
        """
        `joints` with the held confidences.

        norm_lm: landmarks the network saw in this frame, with its own left/right labels. None while coasting: no
            detection, so time passes but the coasting's confidence floor never raises a joint.
        elbows_swapped / hands_swapped: the engine exchanged these joints' sides relative to `norm_lm`.
        guessed: {joint: network confidence} of joints the engine invented (unseen legs). The hold follows the
            network, not the invented confidence.
        """
        dt_s = 1.0 / 30.0 if dt is None or not math.isfinite(dt) else max(0.0, min(self.MAX_DT_S, float(dt)))
        keep = math.exp(-dt_s / self.RELEASE_TAU_S)
        lost = self._lost_joints(norm_lm, elbows_swapped, hands_swapped)
        guessed = guessed or {}
        out: List[Joint] = list(joints)
        for j in range(min(JOINT_COUNT, len(out))):
            x, y, z, conf = out[j]
            given = max(0.0, min(1.0, float(conf))) if math.isfinite(conf) else 0.0
            raw = min(given, float(guessed[j])) if j in guessed else given
            if norm_lm is None:
                raw = min(raw, self._held[j])
            if lost[j]:
                self._held[j], self._left_s[j] = raw, 0.0
            elif raw >= self._held[j]:
                self._held[j], self._left_s[j] = raw, self.HOLD_S
            elif self._left_s[j] > 0.0:
                self._left_s[j] -= dt_s
            else:
                self._held[j] = raw + (self._held[j] - raw) * keep
            floor = min(given, self.GUESSED_CONF) if j in guessed else 0.0
            self._shown[j] = max(self._held[j], floor)
            out[j] = (x, y, z, self._shown[j])
        return out

    def peek(self, joints: Sequence[Joint]) -> List[Joint]:
        """The last published confidences, no time spent: a staggered 3P/4P tick has no new observation."""
        return [(*j[:3], self._shown[i]) if i < JOINT_COUNT else j for i, j in enumerate(joints)]
