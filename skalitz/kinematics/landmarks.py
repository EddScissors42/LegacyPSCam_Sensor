"""
Skalitz Tracking Engine — Canonical Pose Landmark Indices & Geometry Helpers.

Single source of truth for MediaPipe 33-landmark indices, the Kinect v2 25-joint skeleton
(JointType indices, bone connections, derived and extremity joint sets) and joint interpolation helpers.
"""
from __future__ import annotations

# MediaPipe 33 Landmark Constants
NOSE = 0
LEFT_EYE_INNER = 1
LEFT_EYE = 2
LEFT_EYE_OUTER = 3
RIGHT_EYE_INNER = 4
RIGHT_EYE = 5
RIGHT_EYE_OUTER = 6
LEFT_EAR = 7
RIGHT_EAR = 8
MOUTH_LEFT = 9
MOUTH_RIGHT = 10
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_PINKY = 17
RIGHT_PINKY = 18
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_THUMB = 21
RIGHT_THUMB = 22
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

# Kinect v2 (Xbox One / Durango) JointType indices: the 25-joint skeleton every engine stage works on
SPINE_BASE = 0
SPINE_MID = 1
NECK = 2
HEAD = 3
SHOULDER_LEFT = 4
ELBOW_LEFT = 5
WRIST_LEFT = 6
HAND_LEFT = 7
SHOULDER_RIGHT = 8
ELBOW_RIGHT = 9
WRIST_RIGHT = 10
HAND_RIGHT = 11
HIP_LEFT = 12
KNEE_LEFT = 13
ANKLE_LEFT = 14
FOOT_LEFT = 15
HIP_RIGHT = 16
KNEE_RIGHT = 17
ANKLE_RIGHT = 18
FOOT_RIGHT = 19
SPINE_SHOULDER = 20
HAND_TIP_LEFT = 21
THUMB_LEFT = 22
HAND_TIP_RIGHT = 23
THUMB_RIGHT = 24
JOINT_COUNT = 25

KINECT25_JOINT_NAMES = (
    "SpineBase", "SpineMid", "Neck", "Head",
    "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft",
    "ShoulderRight", "ElbowRight", "WristRight", "HandRight",
    "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
    "HipRight", "KneeRight", "AnkleRight", "FootRight",
    "SpineShoulder", "HandTipLeft", "ThumbLeft", "HandTipRight", "ThumbRight",
)

# Joints rebuilt from their parents (and the MediaPipe fingers) after every engine stage instead of being
# filtered on their own: Neck sits on the SpineShoulder->Head segment, hand tips and thumbs on the hand.
DERIVED_JOINTS = frozenset({NECK, HAND_TIP_LEFT, THUMB_LEFT, HAND_TIP_RIGHT, THUMB_RIGHT})

# Fraction of the SpineShoulder->Head segment where the Neck sits (measured on a Kinect v2)
NECK_FRACTION = 0.315

# Kinect v2 bone pairs (parent, child), for drawing and kinematic checks
KINECT_CONNECTIONS = [
    # Torso & Head
    (SPINE_BASE, SPINE_MID),
    (SPINE_MID, SPINE_SHOULDER),
    (SPINE_SHOULDER, NECK),
    (NECK, HEAD),
    # Left Arm
    (SPINE_SHOULDER, SHOULDER_LEFT),
    (SHOULDER_LEFT, ELBOW_LEFT),
    (ELBOW_LEFT, WRIST_LEFT),
    (WRIST_LEFT, HAND_LEFT),
    (HAND_LEFT, HAND_TIP_LEFT),
    (WRIST_LEFT, THUMB_LEFT),
    # Right Arm
    (SPINE_SHOULDER, SHOULDER_RIGHT),
    (SHOULDER_RIGHT, ELBOW_RIGHT),
    (ELBOW_RIGHT, WRIST_RIGHT),
    (WRIST_RIGHT, HAND_RIGHT),
    (HAND_RIGHT, HAND_TIP_RIGHT),
    (WRIST_RIGHT, THUMB_RIGHT),
    # Left Leg
    (SPINE_BASE, HIP_LEFT),
    (HIP_LEFT, KNEE_LEFT),
    (KNEE_LEFT, ANKLE_LEFT),
    (ANKLE_LEFT, FOOT_LEFT),
    # Right Leg
    (SPINE_BASE, HIP_RIGHT),
    (HIP_RIGHT, KNEE_RIGHT),
    (KNEE_RIGHT, ANKLE_RIGHT),
    (ANKLE_RIGHT, FOOT_RIGHT),
]

# Extremity joints get higher responsiveness
EXTREMITY_JOINTS = {
    WRIST_LEFT, HAND_LEFT, WRIST_RIGHT, HAND_RIGHT, ANKLE_LEFT, FOOT_LEFT, ANKLE_RIGHT, FOOT_RIGHT,
    HAND_TIP_LEFT, THUMB_LEFT, HAND_TIP_RIGHT, THUMB_RIGHT,
}


def neck_between(spine_shoulder, head):
    """Neck on the SpineShoulder->Head segment (works on (x, y, z, conf) joints and (x, y, conf) pixels)."""
    pt = [spine_shoulder[k] + NECK_FRACTION * (head[k] - spine_shoulder[k]) for k in range(len(spine_shoulder) - 1)]
    return tuple(pt) + (min(spine_shoulder[-1], head[-1]),)


def avg(a, b):
    return tuple((a[i] + b[i]) * 0.5 for i in range(4))


def lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(4))


__all__ = [
    "NOSE",
    "LEFT_EYE_INNER",
    "LEFT_EYE",
    "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER",
    "RIGHT_EYE",
    "RIGHT_EYE_OUTER",
    "LEFT_EAR",
    "RIGHT_EAR",
    "MOUTH_LEFT",
    "MOUTH_RIGHT",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_PINKY",
    "RIGHT_PINKY",
    "LEFT_INDEX",
    "RIGHT_INDEX",
    "LEFT_THUMB",
    "RIGHT_THUMB",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX",
    "KINECT_CONNECTIONS",
    "EXTREMITY_JOINTS",
    "SPINE_BASE",
    "SPINE_MID",
    "NECK",
    "HEAD",
    "SHOULDER_LEFT",
    "ELBOW_LEFT",
    "WRIST_LEFT",
    "HAND_LEFT",
    "SHOULDER_RIGHT",
    "ELBOW_RIGHT",
    "WRIST_RIGHT",
    "HAND_RIGHT",
    "HIP_LEFT",
    "KNEE_LEFT",
    "ANKLE_LEFT",
    "FOOT_LEFT",
    "HIP_RIGHT",
    "KNEE_RIGHT",
    "ANKLE_RIGHT",
    "FOOT_RIGHT",
    "SPINE_SHOULDER",
    "HAND_TIP_LEFT",
    "THUMB_LEFT",
    "HAND_TIP_RIGHT",
    "THUMB_RIGHT",
    "JOINT_COUNT",
    "KINECT25_JOINT_NAMES",
    "DERIVED_JOINTS",
    "NECK_FRACTION",
    "neck_between",
    "avg",
    "lerp",
]
